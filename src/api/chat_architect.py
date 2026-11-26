"""HTTP handlers for C1 Chat-to-Architect integration."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.chat_architect import ChatArchitectService
from programs.seats import SeatStore
from programs.store import ProgramError

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_CONV = re.compile(r"^conv-[a-z0-9]{8,32}\Z")

CHAT_ARCHITECT_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/chat/architect",
    "GET /projects/{name}/programs/{program_id}/chat/architect/operations/{operation_id}",
    "POST /projects/{name}/programs/{program_id}/conversations/{conversation_id}/architect-turn",
)


class ArchitectTurnBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=20_000)
    conversation_id: str | None = Field(default=None, max_length=64)
    plan_id: str | None = Field(default=None, max_length=64)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    persist_messages: bool = True


def _service(application: Any, name: str) -> ChatArchitectService:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_project", "project name is invalid")
    application.open_project(name)
    programs = application.program_store(name)
    attempts = AttemptStore(programs, workspace=name)
    seats = SeatStore(programs, workspace=name, attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace=name, seats=seats, attempts=attempts
    )
    from conversations.store import ConversationStore

    conversations = ConversationStore(application.workspace_root / name)
                                                                                    
    provider = None
    try:
        from api.architect import _planning_provider

        provider = _planning_provider(application, name)
    except Exception:  # noqa: BLE001
        provider = None
    return ChatArchitectService(
        programs,
        architect=architect,
        provider=provider,
        conversations=conversations,
    )


def dispatch_chat_architect_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
) -> Any | None:
    if len(parts) < 6 or parts[0] != "projects" or parts[2] != "programs":
        return None
    name = parts[1]
    program_id = parts[3]
    if _PROG.fullmatch(program_id) is None:
        return None

                           
    if len(parts) == 6 and parts[4] == "chat" and parts[5] == "architect" and method == "POST":
        payload = _model(ArchitectTurnBody, body)
        service = _service(application, name)
        return _run_turn(
            service,
            application,
            name,
            program_id,
            payload,
            idempotency_key=idempotency_key,
        )

                                            
    if (
        len(parts) == 8
        and parts[4] == "chat"
        and parts[5] == "architect"
        and parts[6] == "operations"
        and method == "GET"
    ):
        service = _service(application, name)
        try:
            return service.get_operation(program_id, parts[7])
        except ProgramError as exc:
            raise _err(exc) from exc

                                                
    if (
        len(parts) == 7
        and parts[4] == "conversations"
        and parts[6] == "architect-turn"
        and method == "POST"
    ):
        conversation_id = parts[5]
        if _CONV.fullmatch(conversation_id) is None:
            raise ApiError(
                400, "invalid_conversation_id", "conversation id is invalid"
            )
        raw = body if isinstance(body, dict) else {}
        raw = {**raw, "conversation_id": conversation_id}
        payload = _model(ArchitectTurnBody, raw)
        service = _service(application, name)
        return _run_turn(
            service,
            application,
            name,
            program_id,
            payload,
            idempotency_key=idempotency_key,
        )

    return None


def _run_turn(
    service: ChatArchitectService,
    application: Any,
    name: str,
    program_id: str,
    payload: ArchitectTurnBody,
    *,
    idempotency_key: str | None,
) -> dict[str, Any]:
    from conversations.store import ConversationError, ConversationStore

    conversations = ConversationStore(application.workspace_root / name)
    conversation_id = payload.conversation_id
    user_msg = None
    try:
        if conversation_id:
            conversations.bind_program(conversation_id, program_id)
            if payload.persist_messages:
                user_msg = conversations.append_message(
                    conversation_id,
                    role="user",
                    text=payload.text,
                    metadata={"c1": True, "program_id": program_id},
                )
        result = service.handle_turn(
            program_id,
            text=payload.text,
            conversation_id=conversation_id,
            message_id=(user_msg or {}).get("message_id"),
            plan_id=payload.plan_id,
            actor=payload.actor,
            idempotency_key=idempotency_key or payload.idempotency_key,
        )
        assistant_msg = None
        if conversation_id and payload.persist_messages:
            assistant_msg = conversations.append_message(
                conversation_id,
                role="assistant",
                text=str(result.get("reply") or ""),
                metadata={
                    "c1": True,
                    "operation_id": result.get("operation_id"),
                    "intent": (result.get("intent") or {}).get("intent"),
                    "plan_id": result.get("plan_id"),
                    "status": result.get("status"),
                },
            )
        out = dict(result)
        out["project"] = name
        out["user_message"] = user_msg
        out["assistant_message"] = assistant_msg
        if conversation_id:
            out["conversation"] = conversations.get(conversation_id)
        return out
    except ConversationError as exc:
        raise ApiError(404 if exc.code == "unknown_conversation" else 400, exc.code, str(exc)) from exc
    except ProgramError as exc:
        raise _err(exc) from exc


def _model(kind: type[BaseModel], raw: object) -> Any:
    try:
        return kind.model_validate(raw if raw is not None else {})
    except ValidationError as exc:
        names = []
        for item in exc.errors():
            location = item.get("loc") or ()
            names.append(".".join(str(part) for part in location) or "body")
        raise ApiError(
            400,
            "invalid_request",
            "request body is invalid",
            fields=names or ["body"],
        ) from exc


def _err(exc: ProgramError) -> ApiError:
    mapping = {
        "unknown_chat_architect_operation": 404,
        "unknown_program": 404,
        "unknown_plan": 404,
        "invalid_plan_reference": 400,
        "unsupported_plan_refinement_state": 409,
        "missing_planning_provider": 503,
        "program_ownership_mismatch": 409,
        "idempotency_conflict": 409,
        "invalid_request": 400,
        "invalid_program_id": 400,
    }
    return ApiError(
        mapping.get(exc.code, 409),
        exc.code,
        str(exc),
        fields=list(exc.fields or []),
    )
