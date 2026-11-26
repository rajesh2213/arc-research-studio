"""HTTP handlers for O3 bounded autonomy policy."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.autonomy import AutonomyStore
from programs.hypotheses import HypothesisStore
from programs.replanning import ReplanStore
from programs.seats import SeatStore
from programs.store import ProgramError
from programs.synthesis import SynthesisStore
from programs.workstreams import WorkstreamStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.experiments import ExperimentStore
from programs.shared_evidence import SharedEvidenceService

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

AUTONOMY_ROUTE_CATALOG = (
    "GET /projects/{name}/programs/{program_id}/autonomy/policy",
    "POST /projects/{name}/programs/{program_id}/autonomy/policy",
    "PUT /projects/{name}/programs/{program_id}/autonomy/policy",
    "POST /projects/{name}/programs/{program_id}/autonomy/pause",
    "POST /projects/{name}/programs/{program_id}/autonomy/resume",
    "POST /projects/{name}/programs/{program_id}/autonomy/disable",
    "POST /projects/{name}/programs/{program_id}/autonomy/emergency-stop",
    "POST /projects/{name}/programs/{program_id}/autonomy/clear-emergency-stop",
    "GET /projects/{name}/programs/{program_id}/autonomy/history",
    "GET /projects/{name}/programs/{program_id}/autonomy/decisions",
    "GET /projects/{name}/programs/{program_id}/autonomy/decisions/{decision_id}",
    "GET /projects/{name}/programs/{program_id}/autonomy/usage",
    "POST /projects/{name}/programs/{program_id}/autonomy/authorize",
    "POST /projects/{name}/programs/{program_id}/autonomy/m9/{round_id}/accept",
    "POST /projects/{name}/programs/{program_id}/autonomy/plans/{plan_id}/approve",
    "POST /projects/{name}/programs/{program_id}/autonomy/plans/{plan_id}/arm",
)


class EnsureBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class UpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: str | None = Field(default=None, max_length=64)
    permissions: dict[str, bool] | None = None
    limits: dict[str, int] | None = None
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ControlBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    rationale: str | None = Field(default=None, max_length=4000)


class AuthorizeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1, max_length=64)
    target: dict[str, Any] | None = None
    resource_usage: dict[str, int] | None = None


class AutoActionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


def dispatch_autonomy_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
    limit: str | None = None,
) -> Any | None:
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if parts[4] != "autonomy":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    store = _store(application, name)

    if len(parts) == 6 and parts[5] == "policy":
        if method == "GET":
            try:
                return store.get_policy(program_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        if method == "POST":
            payload = _model(EnsureBody, body if body is not None else {})
            try:
                return store.ensure_policy(
                    program_id,
                    actor=payload.actor,
                    idempotency_key=idempotency_key or payload.idempotency_key,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if method == "PUT":
            payload = _model(UpdateBody, body)
            try:
                return store.update_policy(
                    program_id,
                    mode=payload.mode,
                    permissions=payload.permissions,
                    limits=payload.limits,
                    actor=payload.actor,
                    idempotency_key=idempotency_key or payload.idempotency_key,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

    if len(parts) == 6 and method == "POST":
        action = parts[5]
        try:
            if action == "authorize":
                ab = _model(AuthorizeBody, body)
                return store.authorize(
                    program_id,
                    action=ab.action,
                    target=ab.target,
                    resource_usage=ab.resource_usage,
                )
            payload = _model(ControlBody, body if body is not None else {})
            if action == "pause":
                return store.pause(program_id, actor=payload.actor)
            if action == "resume":
                return store.resume(program_id, actor=payload.actor)
            if action == "disable":
                return store.disable(program_id, actor=payload.actor)
            if action == "emergency-stop":
                return store.emergency_stop(
                    program_id, actor=payload.actor, rationale=payload.rationale
                )
            if action == "clear-emergency-stop":
                return store.clear_emergency_stop(program_id, actor=payload.actor)
        except ProgramError as exc:
            raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    if len(parts) == 6 and method == "GET":
        try:
            if parts[5] == "history":
                lim = _limit(limit)
                return store.list_history(program_id, limit=lim)
            if parts[5] == "decisions":
                lim = _limit(limit)
                return store.list_decisions(program_id, limit=lim)
            if parts[5] == "usage":
                return store.usage_snapshot(program_id)
        except ProgramError as exc:
            raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    if len(parts) == 7 and parts[5] == "decisions" and method == "GET":
        try:
            return store.get_decision(program_id, parts[6])
        except ProgramError as exc:
            raise _err(exc) from exc

    if len(parts) == 8 and parts[5] == "m9" and parts[7] == "accept" and method == "POST":
        payload = _model(AutoActionBody, body if body is not None else {})
        key = idempotency_key or payload.idempotency_key
        if not key:
            raise ApiError(
                400, "invalid_request", "idempotency key is required", fields=["idempotency_key"]
            )
        try:
            return store.autonomous_accept_m9(
                program_id, parts[6], idempotency_key=key
            )
        except ProgramError as exc:
            raise _err(exc) from exc

    if len(parts) == 8 and parts[5] == "plans" and method == "POST":
        payload = _model(AutoActionBody, body if body is not None else {})
        key = idempotency_key or payload.idempotency_key
        if not key:
            raise ApiError(
                400, "invalid_request", "idempotency key is required", fields=["idempotency_key"]
            )
        plan_id = parts[6]
        action = parts[7]
        try:
            if action == "approve":
                return store.autonomous_approve_plan(
                    program_id, plan_id, idempotency_key=key
                )
            if action == "arm":
                return store.autonomous_arm_plan(
                    program_id, plan_id, idempotency_key=key
                )
        except ProgramError as exc:
            raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    raise ApiError(404, "unknown_route", "the route was not found")


def _store(application: Any, name: str) -> AutonomyStore:
    application.open_project(name)
    programs = application.program_store(name)
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs, workspace=name)
    seats = SeatStore(programs, workspace=name, attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace=name, seats=seats, attempts=attempts
    )
    workstreams = WorkstreamStore(
        programs, architect=architect, attempts=attempts
    )
    architect.bind_workstreams(workstreams)
    hypotheses = HypothesisStore(programs)
    shared = SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
    )
    experiments = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )
    synthesis = SynthesisStore(
        programs,
        workstreams=workstreams,
        hypotheses=hypotheses,
        experiments=experiments,
        evidence=evidence,
        shared_evidence=shared,
        claims=claims,
        provider=None,
    )
    replanning = ReplanStore(programs, architect=architect, synthesis=synthesis)
    return AutonomyStore(
        programs,
        architect=architect,
        replanning=replanning,
        workstreams=workstreams,
    )


def _limit(limit: str | None) -> int:
    if not limit or not str(limit).strip():
        return 50
    try:
        return int(limit)
    except ValueError as exc:
        raise ApiError(
            400, "invalid_request", "limit must be an integer", fields=["limit"]
        ) from exc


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


def _err(exc: ProgramError) -> ApiError:
    code = exc.code
    mapping = {
        "missing_autonomy_policy": 404,
        "unknown_autonomy_decision": 404,
        "unknown_program": 404,
        "corrupt_autonomy": 500,
        "autonomy_emergency_stopped": 409,
        "autonomy_paused": 409,
        "autonomy_disabled": 409,
        "permission_denied": 403,
        "stale_autonomy_authorization": 409,
        "invalid_autonomy_policy": 400,
        "unsupported_autonomy_action": 422,
        "invalid_plan_status": 409,
        "invalid_replan_status": 409,
        "unsupported_recommendation": 422,
        "idempotency_conflict": 409,
        "invalid_request": 400,
        "invalid_program_id": 400,
        "invalid_execution_mode": 400,
    }
    return ApiError(mapping.get(code, 409), code, str(exc), fields=list(exc.fields or []))
