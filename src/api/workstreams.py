"""HTTP handlers for M5 Workstream persistence and binding recovery."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.attempts import AttemptStore
from programs.architect import ArchitectStore
from programs.seats import SeatStore
from programs.store import ProgramError
from programs.workstreams import WorkstreamStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")

WORKSTREAM_ROUTE_CATALOG = (
    "GET /projects/{name}/programs/{program_id}/workstreams",
    "GET /projects/{name}/programs/{program_id}/workstreams/{workstream_id}",
    "POST /projects/{name}/programs/{program_id}/workstreams/{workstream_id}/close",
    "POST /projects/{name}/programs/{program_id}/workstreams/{workstream_id}/abandon",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/workstreams/recover",
)


class WorkstreamCloseBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    rationale: str | None = Field(default=None, max_length=4000)


class WorkstreamAbandonBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    rationale: str = Field(min_length=1, max_length=4000)


def dispatch_workstream_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    status: str | None = None,
    plan_id: str | None = None,
    strategy_proposal_id: str | None = None,
    hypothesis_id: str | None = None,
    limit: str | None = None,
    refresh: str | None = None,
) -> Any | None:
    """Handle Workstream routes (and plan binding recovery)."""
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)

                                                                 
    if (
        len(parts) == 9
        and parts[4] == "architect"
        and parts[5] == "plans"
        and parts[7] == "workstreams"
        and parts[8] == "recover"
    ):
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        plan = parts[6]
        if _PLAN.fullmatch(plan) is None:
            raise ApiError(
                400, "invalid_plan_id", "plan id is invalid", fields=["plan_id"]
            )
        store = _workstream_store(application, name)
        try:
            return store.recover_binding(program_id, plan)
        except ProgramError as exc:
            raise _workstream_error(exc) from exc

    if parts[4] != "workstreams":
        return None

    store = _workstream_store(application, name)

    if len(parts) == 5:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        lim = 100
        if limit is not None and str(limit).strip():
            try:
                lim = int(limit)
            except ValueError as exc:
                raise ApiError(
                    400, "invalid_request", "limit must be an integer", fields=["limit"]
                ) from exc
        do_refresh = (refresh or "").lower() in {"1", "true", "yes"}
        try:
            return store.list_workstreams(
                program_id,
                status=status or None,
                plan_id=plan_id or None,
                strategy_proposal_id=strategy_proposal_id or None,
                hypothesis_id=hypothesis_id or None,
                refresh=do_refresh,
                limit=lim,
            )
        except ProgramError as exc:
            raise _workstream_error(exc) from exc

    if len(parts) == 6:
        workstream_id = parts[5]
        if _WS.fullmatch(workstream_id) is None:
            raise ApiError(
                404, "unknown_workstream", "workstream was not found", fields=["workstream_id"]
            )
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        do_refresh = (refresh or "true").lower() not in {"0", "false", "no"}
        try:
            return store.get_workstream(
                program_id, workstream_id, refresh=do_refresh
            )
        except ProgramError as exc:
            raise _workstream_error(exc) from exc

    if len(parts) == 7:
        workstream_id = parts[5]
        action = parts[6]
        if _WS.fullmatch(workstream_id) is None:
            raise ApiError(
                404, "unknown_workstream", "workstream was not found", fields=["workstream_id"]
            )
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        if action == "close":
            payload = _model(WorkstreamCloseBody, body if body is not None else {})
            try:
                return store.close_workstream(
                    program_id,
                    workstream_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                )
            except ProgramError as exc:
                raise _workstream_error(exc) from exc
        if action == "abandon":
            payload = _model(WorkstreamAbandonBody, body if body is not None else {})
            try:
                return store.abandon_workstream(
                    program_id,
                    workstream_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                )
            except ProgramError as exc:
                raise _workstream_error(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    raise ApiError(404, "unknown_route", "the route was not found")


def _workstream_store(application: Any, name: str) -> WorkstreamStore:
    application.open_project(name)
    programs = application.program_store(name)
    seats = SeatStore(programs, workspace=name)
    attempts = AttemptStore(programs, workspace=name)
    seats.bind_attempts(attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace=name, seats=seats, attempts=attempts
    )
    store = WorkstreamStore(
        programs,
        architect=architect,
        attempts=attempts,
    )
    architect.bind_workstreams(store)
    return store


def _validate_scope(name: str, program_id: str) -> None:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_project", "project name is invalid", fields=["name"])
    if _PROG.fullmatch(program_id) is None:
        raise ApiError(
            400, "invalid_program_id", "program id is invalid", fields=["program_id"]
        )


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


def _workstream_error(exc: ProgramError) -> ApiError:
    code = exc.code
    mapping = {
        "unknown_workstream": 404,
        "workstream_binding_incomplete": 409,
        "workstream_binding_conflict": 409,
        "workstream_not_armed": 409,
        "invalid_workstream_status": 400,
        "workstream_transition_conflict": 409,
        "arm_recovery_required": 409,
        "workstream_recovery_required": 409,
        "stale_workstream_binding": 409,
        "corrupt_workstream": 500,
        "unauthorized": 403,
        "invalid_request": 400,
        "invalid_program_id": 400,
        "invalid_plan_id": 400,
        "unknown_program": 404,
    }
    status = mapping.get(code, 409)
    return ApiError(status, code, str(exc), fields=list(exc.fields or []))
