"""HTTP handlers for F3b Autonomous Research Architect.

Mounted under ``/projects/{name}/programs/{program_id}/architect…``.
Operator approval gates (enable → plan approve → arm) are enforced in
``programs.architect.ArchitectStore``. No Verified / Fleet / native-provider
routes live here.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.attempts import _attempt_store, _program_error as _attempt_program_error
from api.errors import ApiError
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.seats import SeatStore
from programs.store import ProgramError

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")

ARCHITECT_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/architect/enable",
    "GET /projects/{name}/programs/{program_id}/architect",
    "POST /projects/{name}/programs/{program_id}/architect/plans",
    "POST /projects/{name}/programs/{program_id}/architect/plans/propose-from-objective",
    "GET /projects/{name}/programs/{program_id}/architect/plans",
    "GET /projects/{name}/programs/{program_id}/architect/plans/{plan_id}",
    "PATCH /projects/{name}/programs/{program_id}/architect/plans/{plan_id}",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/approve",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/reject",
    "POST /projects/{name}/programs/{program_id}/architect/arm",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/prepare-attempt",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/prepare-fleet",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/authorize-fleet-run",
    "GET /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/fleet-graph",
    "POST /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/execution-results",
    "GET /projects/{name}/programs/{program_id}/architect/plans/{plan_id}/attempts",
    "POST /projects/{name}/programs/{program_id}/architect/disarm",
    "POST /projects/{name}/programs/{program_id}/architect/terminate",
    "GET /projects/{name}/programs/{program_id}/architect/synthesis",
    "POST /projects/{name}/programs/{program_id}/architect/portfolio/generate",
    "POST /projects/{name}/programs/{program_id}/architect/portfolio/reconcile",
    "POST /projects/{name}/programs/{program_id}/architect/portfolio/plan",
    "GET /projects/{name}/programs/{program_id}/strategies",
    "GET /projects/{name}/programs/{program_id}/strategies/{strategy_proposal_id}",
    "GET /projects/{name}/programs/{program_id}/reconciliation",
    "GET /projects/{name}/programs/{program_id}/reconciliation/{decision_id}",
    "POST /projects/{name}/programs/{program_id}/reconciliation/{decision_id}/accept",
    "POST /projects/{name}/programs/{program_id}/reconciliation/{decision_id}/reject",
)


class ArchitectEnableBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mandate: str = Field(min_length=1, max_length=8000)
    title: str = Field(default="Research Architect", min_length=1, max_length=200)
    approval_required_for_plan: bool = True
    execution_mode: str | None = Field(default=None, max_length=64)


class ArchitectPlanBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1, max_length=4000)
    seat_intents: list[dict[str, Any]] = Field(min_length=1, max_length=16)
    coordination_pattern: str | None = None
    revision_of: str | None = None
    metadata: dict[str, Any] | None = None


class ArchitectProposeFromObjectiveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=8000)
    proposal_idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    revision_of: str | None = None


class ArchitectPortfolioGenerateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    generation_idempotency_key: str | None = Field(
        default=None, min_length=1, max_length=128
    )
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    max_hypotheses: int | None = Field(default=None, ge=1, le=12)


class ArchitectPortfolioReconcileBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reconciliation_idempotency_key: str | None = Field(
        default=None, min_length=1, max_length=128
    )
    hypothesis_ids: list[str] | None = None
    include_semantic: bool = True
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)


class ArchitectPortfolioPlanBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy_idempotency_key: str | None = Field(
        default=None, min_length=1, max_length=128
    )
    scope_kind: str = Field(default="full_portfolio", max_length=32)
    hypothesis_ids: list[str] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)


class ReconciliationActionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    reason: str | None = Field(default=None, max_length=4000)


class ArchitectPlanUpdateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str | None = Field(default=None, min_length=1, max_length=4000)
    seat_intents: list[dict[str, Any]] | None = None
    coordination_pattern: str | None = None
    metadata: dict[str, Any] | None = None


class ArchitectApproveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved_by: str = Field(default="operator.local", min_length=1, max_length=200)


class ArchitectRejectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str | None = Field(default=None, max_length=500)


class ArchitectArmBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str | None = None
    start_attempts: bool = False


class ArchitectPrepareAttemptBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=64)
    seat_id: str | None = Field(default=None, max_length=64)
    workstream_id: str | None = Field(default=None, max_length=64)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    metadata: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ArchitectPrepareFleetBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    fleet_idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ArchitectAuthorizeFleetRunBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    fleet_idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    problem: dict[str, Any] | None = None
    execution: dict[str, Any] | None = None


class ArchitectExecutionResultsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force: bool = False


class ArchitectDisarmBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="operator_disarm", max_length=200)


class ArchitectTerminateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: str = Field(default="operator_terminate", max_length=200)


def dispatch_architect_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
) -> Any | None:
    """Handle Architect routes. Returns ``None`` if path is not Architect."""
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if parts[4] != "architect":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    store = _architect_store(application, name)

                          
    if len(parts) == 5:
        if method == "GET":
            try:
                return store.get_session(program_id)
            except ProgramError as exc:
                raise _architect_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    action = parts[5]

    if action == "enable" and len(parts) == 6:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        payload = _model(ArchitectEnableBody, body)
        try:
            return store.enable(
                program_id,
                mandate=payload.mandate,
                title=payload.title,
                approval_required_for_plan=payload.approval_required_for_plan,
                execution_mode=payload.execution_mode,
            )
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if action == "arm" and len(parts) == 6:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        payload = _model(ArchitectArmBody, body if body is not None else {})
        # Arm never creates/starts Attempts. Bind AttemptStore for downstream use.
                                                                              
        attempts = _attempt_store(application, name)
        store.bind_attempts(attempts)
        try:
            return store.arm(
                program_id,
                plan_id=payload.plan_id,
                start_attempts=payload.start_attempts,
                attempt_starter=None,
            )
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if action == "disarm" and len(parts) == 6:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        payload = _model(ArchitectDisarmBody, body if body is not None else {})
        try:
            return store.disarm(program_id, reason=payload.reason)
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if action == "terminate" and len(parts) == 6:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        payload = _model(ArchitectTerminateBody, body if body is not None else {})
        try:
            return store.terminate(program_id, reason=payload.reason)
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if action == "synthesis" and len(parts) == 6:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        try:
            return {"program_id": program_id, "synthesis": store.list_synthesis(program_id)}
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if action == "plans":
        return _dispatch_plans(
            method,
            parts,
            body,
            store,
            program_id,
            application=application,
            name=name,
            idempotency_key=idempotency_key,
        )

                                         
    if action == "portfolio" and len(parts) == 7 and parts[6] == "generate":
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _generate_portfolio(
            application,
            name,
            program_id,
            body,
            idempotency_key=idempotency_key,
        )

                                          
    if action == "portfolio" and len(parts) == 7 and parts[6] == "reconcile":
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _reconcile_portfolio(
            application,
            name,
            program_id,
            body,
            idempotency_key=idempotency_key,
        )

                                     
    if action == "portfolio" and len(parts) == 7 and parts[6] == "plan":
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _plan_from_portfolio(
            application,
            name,
            store,
            program_id,
            body,
            idempotency_key=idempotency_key,
        )

    raise ApiError(404, "unknown_route", "the route was not found")


def _dispatch_plans(
    method: str,
    parts: list[str],
    body: Any,
    store: ArchitectStore,
    program_id: str,
    *,
    application: Any,
    name: str,
    idempotency_key: str | None = None,
) -> Any:
                       
    if len(parts) == 6:
        if method == "GET":
            try:
                return {"program_id": program_id, "plans": store.list_plans(program_id)}
            except ProgramError as exc:
                raise _architect_error(exc) from exc
        if method == "POST":
            payload = _model(ArchitectPlanBody, body)
            try:
                return store.propose_plan(
                    program_id,
                    summary=payload.summary,
                    seat_intents=payload.seat_intents,
                    coordination_pattern=payload.coordination_pattern,
                    revision_of=payload.revision_of,
                    metadata=payload.metadata,
                )
            except ProgramError as exc:
                raise _architect_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    plan_id = parts[6]

                                                   
    if plan_id == "propose-from-objective" and len(parts) == 7:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _propose_from_objective(
            application,
            name,
            store,
            program_id,
            body,
            idempotency_key=idempotency_key,
        )

    if _PLAN.fullmatch(plan_id) is None:
        raise ApiError(400, "invalid_plan_id", "plan id is invalid", fields=["plan_id"])

                                 
    if len(parts) == 7:
        if method == "GET":
            try:
                return store.get_plan(program_id, plan_id)
            except ProgramError as exc:
                raise _architect_error(exc) from exc
        if method == "PATCH":
            payload = _model(ArchitectPlanUpdateBody, body)
            patch = payload.model_dump(exclude_none=True)
            try:
                return store.update_plan(program_id, plan_id, patch)
            except ProgramError as exc:
                raise _architect_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if len(parts) == 8 and parts[7] == "approve" and method == "POST":
        payload = _model(ArchitectApproveBody, body if body is not None else {})
        try:
            return store.approve_plan(
                program_id, plan_id, approved_by=payload.approved_by
            )
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if len(parts) == 8 and parts[7] == "reject" and method == "POST":
        payload = _model(ArchitectRejectBody, body if body is not None else {})
        try:
            return store.reject_plan(program_id, plan_id, reason=payload.reason)
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if len(parts) == 8 and parts[7] == "prepare-attempt" and method == "POST":
        payload = _model(ArchitectPrepareAttemptBody, body if body is not None else {})
        key = idempotency_key or payload.idempotency_key
        if not key:
            raise ApiError(
                400,
                "invalid_request",
                "idempotency key is required",
                fields=["idempotency_key"],
            )
        attempts = _attempt_store(application, name)
        store.bind_attempts_bidirectional(attempts)
        try:
            return store.prepare_attempt(
                program_id,
                plan_id=plan_id,
                task_id=payload.task_id,
                seat_id=payload.seat_id,
                workstream_id=payload.workstream_id,
                idempotency_key=key,
                actor=payload.actor,
                metadata=payload.metadata,
            )
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if len(parts) == 8 and parts[7] == "prepare-fleet" and method == "POST":
        payload = _model(ArchitectPrepareFleetBody, body if body is not None else {})
        key = idempotency_key or payload.fleet_idempotency_key
        if not key:
            raise ApiError(
                400,
                "invalid_request",
                "fleet_idempotency_key is required",
                fields=["fleet_idempotency_key"],
            )
        attempts = _attempt_store(application, name)
        store.bind_attempts_bidirectional(attempts)
        try:
            return store.prepare_fleet(
                program_id,
                plan_id=plan_id,
                fleet_idempotency_key=key,
                actor=payload.actor,
            )
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if len(parts) == 8 and parts[7] == "authorize-fleet-run" and method == "POST":
        payload = _model(
            ArchitectAuthorizeFleetRunBody, body if body is not None else {}
        )
        key = idempotency_key or payload.fleet_idempotency_key
        if not key:
            raise ApiError(
                400,
                "invalid_request",
                "fleet_idempotency_key is required",
                fields=["fleet_idempotency_key"],
            )
        return _authorize_fleet_run(
            application,
            name,
            store,
            program_id=program_id,
            plan_id=plan_id,
            fleet_idempotency_key=key,
            actor=payload.actor,
            problem=payload.problem,
            execution=payload.execution,
        )

    if len(parts) == 8 and parts[7] == "fleet-graph" and method == "GET":
        return _fleet_graph(application, name, store, program_id=program_id, plan_id=plan_id)

    if len(parts) == 8 and parts[7] == "execution-results" and method == "POST":
        payload = _model(
            ArchitectExecutionResultsBody, body if body is not None else {}
        )
        attempts = _attempt_store(application, name)
        store.bind_attempts_bidirectional(attempts)
        try:
            return store.draft_execution_results(
                program_id, plan_id=plan_id, force=payload.force
            )
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    if len(parts) == 8 and parts[7] == "attempts" and method == "GET":
        attempts = _attempt_store(application, name)
        store.bind_attempts(attempts)
        try:
            return store.list_prepared_attempts(program_id, plan_id=plan_id)
        except ProgramError as exc:
            raise _architect_error(exc) from exc

    raise ApiError(404, "unknown_route", "the route was not found")


def notify_program_status_change(
    application: Any,
    name: str,
    program_id: str,
    *,
    new_status: str | None,
) -> None:
    """Best-effort human override hook when program is paused/archived."""
    if new_status not in {"paused", "archived"}:
        return
    try:
        store = _architect_store(application, name)
        if new_status == "paused":
            store.on_program_paused(program_id)
        elif new_status == "archived":
            store.terminate(program_id, reason="program_archived")
    except ProgramError:
        return


def notify_architect_seat_deactivated(
    application: Any, name: str, program_id: str, seat: dict[str, Any]
) -> None:
    if seat.get("role") != "architect":
        return
    try:
        store = _architect_store(application, name)
        store.on_architect_seat_deactivated(program_id)
    except ProgramError:
        return


def _propose_from_objective(
    application: Any,
    name: str,
    store: ArchitectStore,
    program_id: str,
    body: Any,
    *,
    idempotency_key: str | None,
) -> dict[str, Any]:
    """O1 — LLM plan proposal. Never approves, arms, or starts Attempts."""
    from programs.architect_planning import ArchitectPlanProposer

    payload = _model(ArchitectProposeFromObjectiveBody, body)
    key = (idempotency_key or payload.proposal_idempotency_key or "").strip()
    if not key:
        raise ApiError(
            400,
            "invalid_request",
            "idempotency key is required (Idempotency-Key header or proposal_idempotency_key)",
            fields=["idempotency_key"],
        )
    try:
        provider = _planning_provider(application, name)
        proposer = ArchitectPlanProposer(store, provider=provider)
        return proposer.propose_plan_from_objective(
            program_id,
            objective=payload.objective,
            idempotency_key=key,
            revision_of=payload.revision_of,
        )
    except ProgramError as exc:
        raise _architect_error(exc) from exc


def _generate_portfolio(
    application: Any,
    name: str,
    program_id: str,
    body: Any,
    *,
    idempotency_key: str | None,
) -> dict[str, Any]:
    """M2 — LLM hypothesis portfolio generation. No Seats/Tasks/Attempts/plans."""
    from programs.hypotheses import HypothesisStore
    from programs.portfolio_planning import (
        MAX_HYPOTHESES_PER_GENERATION,
        PortfolioHypothesisGenerator,
    )

    payload = _model(
        ArchitectPortfolioGenerateBody, body if body is not None else {}
    )
    key = (idempotency_key or payload.generation_idempotency_key or "").strip()
    if not key:
        raise ApiError(
            400,
            "invalid_request",
            "idempotency key is required (Idempotency-Key header or generation_idempotency_key)",
            fields=["idempotency_key"],
        )
    try:
        provider = _planning_provider(application, name)
        programs = application.program_store(name)
        hypotheses = HypothesisStore(programs)
        generator = PortfolioHypothesisGenerator(hypotheses, provider=provider)
        kwargs: dict[str, Any] = {
            "idempotency_key": key,
            "created_by": payload.created_by,
        }
        if payload.max_hypotheses is not None:
            kwargs["max_hypotheses"] = payload.max_hypotheses
        else:
            kwargs["max_hypotheses"] = MAX_HYPOTHESES_PER_GENERATION
        return generator.generate_portfolio(program_id, **kwargs)
    except ProgramError as exc:
        raise _architect_error(exc) from exc


def _reconcile_portfolio(
    application: Any,
    name: str,
    program_id: str,
    body: Any,
    *,
    idempotency_key: str | None,
) -> dict[str, Any]:
    """M3 — analyze portfolio and create durable reconciliation suggestions."""
    from programs.hypotheses import HypothesisStore
    from programs.reconciliation import ReconciliationService

    payload = _model(
        ArchitectPortfolioReconcileBody, body if body is not None else {}
    )
    key = (idempotency_key or payload.reconciliation_idempotency_key or "").strip()
    if not key:
        raise ApiError(
            400,
            "invalid_request",
            "idempotency key is required (Idempotency-Key header or reconciliation_idempotency_key)",
            fields=["idempotency_key"],
        )
    try:
        provider = None
        if payload.include_semantic:
            provider = _planning_provider(application, name)
        programs = application.program_store(name)
        hypotheses = HypothesisStore(programs)
        service = ReconciliationService(hypotheses, provider=provider)
        return service.analyze_portfolio(
            program_id,
            idempotency_key=key,
            hypothesis_ids=payload.hypothesis_ids,
            include_semantic=payload.include_semantic,
            created_by=payload.created_by,
        )
    except ProgramError as exc:
        raise _architect_error(exc) from exc


def _plan_from_portfolio(
    application: Any,
    name: str,
    store: ArchitectStore,
    program_id: str,
    body: Any,
    *,
    idempotency_key: str | None,
) -> dict[str, Any]:
    """M4 — research strategy from portfolio; propose Architect plan when multi-agent."""
    from programs.hypotheses import HypothesisStore
    from programs.research_strategy import ResearchStrategyPlanner

    payload = _model(ArchitectPortfolioPlanBody, body if body is not None else {})
    key = (idempotency_key or payload.strategy_idempotency_key or "").strip()
    if not key:
        raise ApiError(
            400,
            "invalid_request",
            "idempotency key is required (Idempotency-Key header or strategy_idempotency_key)",
            fields=["idempotency_key"],
        )
    try:
        provider = _planning_provider(application, name)
        programs = application.program_store(name)
        hypotheses = HypothesisStore(programs)
        planner = ResearchStrategyPlanner(
            hypotheses, store, provider=provider
        )
        return planner.plan_from_portfolio(
            program_id,
            idempotency_key=key,
            scope_kind=payload.scope_kind,
            hypothesis_ids=payload.hypothesis_ids,
            created_by=payload.created_by,
        )
    except ProgramError as exc:
        raise _architect_error(exc) from exc


def _planning_provider(application: Any, name: str) -> Any:
    """Resolve the workspace planner/default model via existing runtime composition."""
    import uuid

    from providers.routing import RoutingFailed

    try:
        runtime = application._runtime(name)
        prepared = runtime.prepare_run(run_id=f"run-{uuid.uuid4().hex[:16]}")
    except ApiError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ApiError(
            409,
            "provider_unavailable",
            "planning provider could not be composed",
        ) from exc

    try:
        route, _source = prepared.router.route_for("planner")
    except RoutingFailed as exc:
        raise ApiError(
            409,
            "provider_unavailable",
            str(exc),
            fields=["routing"],
        ) from exc
    key = (route.provider, route.model)
    provider = prepared.providers.get(key)
    if provider is None:
        raise ApiError(
            409,
            "provider_unavailable",
            "no planning provider is available for this workspace",
            fields=["routing"],
        )
                                                                                   
    provider._arc_prepared_run = prepared  # type: ignore[attr-defined]
    return provider


def _architect_store(application: Any, name: str) -> ArchitectStore:
    application.open_project(name)
    programs = application.program_store(name)
    seats = SeatStore(programs, workspace=name)
    attempts = AttemptStore(programs, workspace=name)
    seats.bind_attempts(attempts)
    attempts.bind_seats(seats)
    store = ArchitectStore(programs, workspace=name, seats=seats, attempts=attempts)
                                                                   
    from programs.workstreams import WorkstreamStore

    workstreams = WorkstreamStore(
        programs, architect=store, attempts=attempts
    )
    store.bind_workstreams(workstreams)
    return store


def _validate_scope(name: str, program_id: str) -> None:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_project", "project name is invalid", fields=["name"])
    if _PROG.fullmatch(program_id) is None:
        raise ApiError(
            400, "invalid_program_id", "program id is invalid", fields=["program_id"]
        )


def _fleet_graph(
    application: Any,
    name: str,
    store: ArchitectStore,
    *,
    program_id: str,
    plan_id: str,
) -> dict[str, Any]:
    from programs.events import ProgramEventStore
    from programs.fleet_graph import build_fleet_graph, list_events_for_graph

    attempts = _attempt_store(application, name)
    store.bind_attempts(attempts)
    try:
        plan = store.get_plan(program_id, plan_id)
        session = store.get_session(program_id)
    except ProgramError as exc:
        raise _architect_error(exc) from exc
    seats = list(store.seats.list_seats(program_id) or [])
    events = list_events_for_graph(ProgramEventStore(store.programs), program_id)
    attempts_by_id: dict[str, dict[str, Any]] = {}
    for unit in plan.get("spawned") or []:
        aid = unit.get("attempt_id")
        tid = unit.get("task_id")
        if isinstance(aid, str) and isinstance(tid, str):
            try:
                attempts_by_id[aid] = attempts.get_attempt(
                    aid, program_id=program_id, task_id=tid
                )
            except ProgramError:
                continue
    graph = build_fleet_graph(
        program_id=program_id,
        plan=plan,
        session=session if isinstance(session, dict) else None,
        seats=seats if isinstance(seats, list) else [],
        events=events,
        attempts_by_id=attempts_by_id,
    )
    graph["project"] = name
    return graph


def _authorize_fleet_run(
    application: Any,
    name: str,
    store: ArchitectStore,
    *,
    program_id: str,
    plan_id: str,
    fleet_idempotency_key: str,
    actor: str,
    problem: dict[str, Any] | None,
    execution: dict[str, Any] | None,
) -> dict[str, Any]:
    """Operator-explicit fleet authorize: prepare → per-Attempt grant → start.

    Never issues a fleet-wide grant. Never retries completed Attempts.
    Never reuses consumed grants. Partial failures are reported.
    """
    from api.attempts import _adapter, _start_existing
    from programs.attempt_grants import AttemptGrantStore
    from programs.orchestration import record_concurrency_refused
    from runtime.adapter import RuntimeAdapterError

    attempts = _attempt_store(application, name)
    store.bind_attempts_bidirectional(attempts)
    try:
        prepared_fleet = store.prepare_fleet(
            program_id,
            plan_id=plan_id,
            fleet_idempotency_key=fleet_idempotency_key,
            actor=actor,
        )
    except ProgramError as exc:
        raise _architect_error(exc) from exc

    grants = AttemptGrantStore(
        store.programs, attempts=attempts, architect=store
    )
    adapter = _adapter(application, name, attempts)
    started: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for row in prepared_fleet.get("prepared") or []:
        attempt = row.get("attempt") if isinstance(row.get("attempt"), dict) else {}
        attempt_id = attempt.get("attempt_id")
        task_id = row.get("task_id") or attempt.get("task_id")
        seat_id = row.get("seat_id") or attempt.get("seat_id")
        status = str(attempt.get("status") or "")
        if not isinstance(attempt_id, str) or not isinstance(task_id, str):
            failed.append(
                {
                    "seat_id": seat_id,
                    "task_id": task_id,
                    "code": "invalid_attempt",
                    "message": "prepared row missing attempt_id or task_id",
                }
            )
            continue
        if status == "completed":
            skipped.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "reason": "already_completed",
                }
            )
            continue
        if status in {"running", "starting"}:
            skipped.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "reason": "already_active",
                    "status": status,
                }
            )
            continue
        if status != "queued":
            failed.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "code": "not_queued",
                    "message": f"attempt status {status!r} cannot be authorized",
                    "status": status,
                }
            )
            continue
        grant_key = f"{fleet_idempotency_key}:grant:{attempt_id}"
        if len(grant_key) > 128:
            grant_key = f"grant-{attempt_id}"
        try:
            grant = grants.issue(
                program_id,
                attempt_id,
                issuer=actor,
                idempotency_key=grant_key,
                rationale="operator authorize-fleet-run",
            )
        except ProgramError as exc:
            failed.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "code": exc.code,
                    "message": str(exc),
                    "phase": "grant",
                }
            )
            continue
        start_key = f"{fleet_idempotency_key}:start:{attempt_id}:{grant.get('grant_id')}"
        if len(start_key) > 128:
            start_key = f"start-{attempt_id}"
        try:
            result = _start_existing(
                application,
                name,
                attempts,
                adapter,
                program_id,
                task_id,
                attempt_id,
                grant_id=str(grant.get("grant_id")),
                problem=problem,
                execution=execution,
                idempotency_key=start_key,
            )
            started.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "grant_id": grant.get("grant_id"),
                    "attempt": result.get("attempt") if isinstance(result, dict) else result,
                }
            )
        except ApiError as exc:
            if exc.code in {
                "program_concurrency_exceeded",
                "capacity",
                "concurrency_limit",
            }:
                audit = record_concurrency_refused(
                    code=exc.code,
                    program_id=program_id,
                    task_id=task_id,
                    attempt_id=attempt_id,
                    seat_id=seat_id if isinstance(seat_id, str) else None,
                )
                try:
                    store.events.append(
                        program_id,
                        "concurrency_refused",
                        seat_id=audit.get("seat_id"),
                        task_id=audit.get("task_id"),
                        attempt_id=audit.get("attempt_id"),
                        payload=audit.get("payload") or {"code": exc.code},
                    )
                except ProgramError:
                    pass
            failed.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "grant_id": grant.get("grant_id"),
                    "code": exc.code,
                    "message": str(exc),
                    "phase": "start",
                }
            )
        except (ProgramError, RuntimeAdapterError) as exc:
            code = getattr(exc, "code", "start_failed")
            failed.append(
                {
                    "attempt_id": attempt_id,
                    "task_id": task_id,
                    "seat_id": seat_id,
                    "grant_id": grant.get("grant_id"),
                    "code": code,
                    "message": str(exc),
                    "phase": "start",
                }
            )

    for row in prepared_fleet.get("failed") or []:
        failed.append({**row, "phase": "prepare"})

    return {
        "plan_id": plan_id,
        "program_id": program_id,
        "fleet_idempotency_key": fleet_idempotency_key,
        "prepared": prepared_fleet,
        "started": started,
        "skipped": skipped,
        "failed": failed,
        "started_count": len(started),
        "failed_count": len(failed),
        "skipped_count": len(skipped),
        "partial": bool(started) and bool(failed),
        "authorization_granted": bool(started),
        "execution_started": bool(started),
        "note": (
            "Operator-authorized fleet run issued distinct per-Attempt grants. "
            "No fleet-wide grant. Completed Attempts were not retried."
        ),
    }


def _model(kind: type[BaseModel], raw: object) -> Any:
    try:
        return kind.model_validate(raw if raw is not None else {})
    except ValidationError as exc:
        names = []
        for item in exc.errors():
            location = item.get("loc") or ()
            names.append(".".join(str(part) for part in location) or "body")
        raise ApiError(
            400, "invalid_request", "the request is invalid", fields=sorted(set(names))
        ) from exc


def _architect_error(exc: ProgramError) -> ApiError:
    code = exc.code
    if code in {
        "unknown_program",
        "unknown_plan",
        "unknown_seat",
        "unknown_task",
        "unknown_attempt",
        "unknown_reconciliation_decision",
    }:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code in {
        "architect_already_exists",
        "architect_not_enabled",
        "architect_not_active",
        "architect_terminated",
        "architect_recursion_forbidden",
        "plan_approval_required",
        "invalid_plan_status",
        "plan_not_armed",
        "unsupported_arm_execution",
        "task_not_in_plan",
        "seat_plan_mismatch",
        "workstream_plan_mismatch",
        "workstream_task_mismatch",
        "workstream_seat_mismatch",
        "prepare_in_progress",
        "idempotency_conflict",
        "max_rounds_exceeded",
        "seat_cap_exceeded",
        "program_concurrency_exceeded",
        "seat_active_attempt_exists",
        "capacity",
        "isolation_unsafe",
        "isolation_violation",
        "program_not_active",
        "program_archived",
        "active_attempt_exists",
        "attempt_cap_exceeded",
        "idempotency_conflict",
        "proposal_in_progress",
        "provider_unavailable",
        "generation_in_progress",
        "objective_changed",
        "hypothesis_persistence_conflict",
        "generation_recovery_required",
        "portfolio_snapshot_conflict",
        "reconciliation_in_progress",
        "stale_reconciliation_decision",
        "reconciliation_already_resolved",
        "reconciliation_recovery_required",
        "stale_strategy_proposal",
        "strategy_in_progress",
        "strategy_plan_conflict",
        "strategy_recovery_required",
        "architect_not_enabled",
        "infeasible_plan",
    }:
        return ApiError(409, code, str(exc), fields=exc.fields or None)
    if code in {
        "invalid_plan",
        "invalid_plan_id",
        "invalid_coordination_pattern",
        "invalid_request",
        "invalid_program_id",
        "secrets_forbidden",
        "corrupt_architect_session",
        "corrupt_plan",
        "role_reserved",
        "invalid_execution_mode",
        "malformed_structured_output",
        "model_invocation_failed",
        "plan_authority_violation",
        "proposal_failed",
        "corrupt_llm_proposal",
        "objective_missing",
        "invalid_hypothesis_batch",
        "corrupt_portfolio",
        "corrupt_portfolio_generation",
        "invalid_reconciliation_decision",
        "invalid_merge_successor",
        "invalid_split_children",
        "corrupt_reconciliation",
    }:
        return ApiError(400, code, str(exc), fields=exc.fields or None)
    return _attempt_program_error(exc)
