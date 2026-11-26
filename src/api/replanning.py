"""HTTP handlers for M9 adaptive replanning."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.experiments import ExperimentStore
from programs.hypotheses import HypothesisStore
from programs.replanning import ReplanStore
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError
from programs.synthesis import SynthesisStore
from programs.workstreams import WorkstreamStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

REPLAN_ROUTE_CATALOG = (
    "GET /projects/{name}/programs/{program_id}/replan/policy",
    "PUT /projects/{name}/programs/{program_id}/replan/policy",
    "POST /projects/{name}/programs/{program_id}/replan/chains",
    "GET /projects/{name}/programs/{program_id}/replan/chains",
    "GET /projects/{name}/programs/{program_id}/replan/chains/{chain_id}",
    "POST /projects/{name}/programs/{program_id}/replan/chains/{chain_id}/close",
    "POST /projects/{name}/programs/{program_id}/replan/chains/{chain_id}/rounds",
    "GET /projects/{name}/programs/{program_id}/replan/chains/{chain_id}/rounds",
    "GET /projects/{name}/programs/{program_id}/replan/rounds/{round_id}",
    "POST /projects/{name}/programs/{program_id}/replan/rounds/{round_id}/accept",
    "POST /projects/{name}/programs/{program_id}/replan/rounds/{round_id}/reject",
    "POST /projects/{name}/programs/{program_id}/replan/rounds/{round_id}/materialize",
)


class PolicyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_rounds: int = Field(ge=1, le=10)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)


class CreateChainBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_plan_id: str = Field(min_length=1, max_length=64)
    research_objective: str | None = Field(default=None, max_length=8000)
    max_rounds: int | None = Field(default=None, ge=1, le=10)
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    allow_m9_child_as_new_objective: bool = False


class ProposeRoundBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    synthesis_id: str = Field(min_length=1, max_length=64)
    synthesis_version_id: str = Field(min_length=1, max_length=64)
    selected_recommendation_ids: list[str] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class DecisionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class CloseBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)


def dispatch_replan_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
    status: str | None = None,
    limit: str | None = None,
) -> Any | None:
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if parts[4] != "replan":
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
        if method == "PUT":
            payload = _model(PolicyBody, body)
            try:
                return store.set_policy(
                    program_id, max_rounds=payload.max_rounds, actor=payload.actor
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

                     
    if len(parts) == 6 and parts[5] == "chains":
        if method == "POST":
            payload = _model(CreateChainBody, body)
            try:
                return store.create_chain(
                    program_id,
                    baseline_plan_id=payload.baseline_plan_id,
                    research_objective=payload.research_objective,
                    max_rounds=payload.max_rounds,
                    created_by=payload.created_by,
                    idempotency_key=idempotency_key or payload.idempotency_key,
                    allow_m9_child_as_new_objective=payload.allow_m9_child_as_new_objective,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if method == "GET":
            lim = 100
            if limit and str(limit).strip():
                try:
                    lim = int(limit)
                except ValueError as exc:
                    raise ApiError(
                        400, "invalid_request", "limit must be an integer", fields=["limit"]
                    ) from exc
            try:
                return store.list_chains(program_id, status=status, limit=lim)
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

                                
    if len(parts) == 7 and parts[5] == "chains":
        chain_id = parts[6]
        if method == "GET":
            try:
                return store.get_chain(program_id, chain_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

                                             
    if len(parts) == 8 and parts[5] == "chains":
        chain_id = parts[6]
        action = parts[7]
        if action == "close" and method == "POST":
            payload = _model(CloseBody, body if body is not None else {})
            try:
                return store.close_chain(
                    program_id,
                    chain_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "rounds":
            if method == "POST":
                payload = _model(ProposeRoundBody, body)
                key = idempotency_key or payload.idempotency_key
                if not key:
                    raise ApiError(
                        400,
                        "invalid_request",
                        "idempotency key is required",
                        fields=["idempotency_key"],
                    )
                try:
                    return store.propose_round(
                        program_id,
                        chain_id,
                        synthesis_id=payload.synthesis_id,
                        synthesis_version_id=payload.synthesis_version_id,
                        selected_recommendation_ids=payload.selected_recommendation_ids,
                        created_by=payload.created_by,
                        idempotency_key=key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
            if method == "GET":
                try:
                    return store.list_rounds(program_id, chain_id)
                except ProgramError as exc:
                    raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

                                
    if len(parts) == 7 and parts[5] == "rounds":
        round_id = parts[6]
        if method == "GET":
            try:
                return store.get_round(program_id, round_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

                                                          
    if len(parts) == 8 and parts[5] == "rounds":
        round_id = parts[6]
        action = parts[7]
        if action == "accept" and method == "POST":
            payload = _model(DecisionBody, body if body is not None else {})
            try:
                return store.accept_round(
                    program_id,
                    round_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                    idempotency_key=idempotency_key or payload.idempotency_key,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "reject" and method == "POST":
            payload = _model(DecisionBody, body if body is not None else {})
            if not payload.rationale or not str(payload.rationale).strip():
                raise ApiError(
                    400,
                    "invalid_request",
                    "reject requires rationale",
                    fields=["rationale"],
                )
            try:
                return store.reject_round(
                    program_id,
                    round_id,
                    actor=payload.actor,
                    rationale=str(payload.rationale),
                    idempotency_key=idempotency_key or payload.idempotency_key,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "materialize" and method == "POST":
            payload = _model(DecisionBody, body if body is not None else {})
            try:
                return store.materialize_round(
                    program_id,
                    round_id,
                    actor=payload.actor,
                    idempotency_key=idempotency_key or payload.idempotency_key,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    raise ApiError(404, "unknown_route", "the route was not found")


def _store(application: Any, name: str) -> ReplanStore:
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
    return ReplanStore(programs, architect=architect, synthesis=synthesis)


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
        "unknown_replan_chain": 404,
        "unknown_replan_round": 404,
        "unknown_program": 404,
        "invalid_plan_id": 400,
        "invalid_synthesis_reference": 400,
        "corrupt_synthesis": 500,
        "corrupt_replan": 500,
        "replan_limit_reached": 409,
        "replan_chain_reset_forbidden": 409,
        "invalid_replan_status": 409,
        "invalid_replan_policy": 400,
        "idempotency_conflict": 409,
        "program_ownership_mismatch": 409,
        "unsupported_recommendation": 422,
        "invalid_recommendation": 400,
        "architect_required": 503,
        "architect_not_enabled": 409,
        "architect_not_active": 409,
        "plan_authority_violation": 409,
        "replan_plan_conflict": 409,
        "invalid_request": 400,
        "invalid_program_id": 400,
    }
    return ApiError(mapping.get(code, 409), code, str(exc), fields=list(exc.fields or []))
