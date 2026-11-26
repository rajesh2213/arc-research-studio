"""HTTP handlers for M1 hypothesis portfolio persistence."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.hypotheses import HypothesisStore
from programs.store import ProgramError

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")

HYPOTHESIS_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/hypotheses",
    "GET /projects/{name}/programs/{program_id}/hypotheses",
    "GET /projects/{name}/programs/{program_id}/hypotheses/{hypothesis_id}",
    "POST /projects/{name}/programs/{program_id}/hypotheses/{hypothesis_id}/revisions",
    "POST /projects/{name}/programs/{program_id}/hypotheses/{hypothesis_id}/transition",
    "POST /projects/{name}/programs/{program_id}/hypotheses/relationships",
    "GET /projects/{name}/programs/{program_id}/hypotheses/relationships",
    "GET /projects/{name}/programs/{program_id}/portfolio",
    "POST /projects/{name}/programs/{program_id}/portfolio",
    "GET /projects/{name}/programs/{program_id}/reconciliation",
    "GET /projects/{name}/programs/{program_id}/reconciliation/{decision_id}",
    "POST /projects/{name}/programs/{program_id}/reconciliation/{decision_id}/accept",
    "POST /projects/{name}/programs/{program_id}/reconciliation/{decision_id}/reject",
    "GET /projects/{name}/programs/{program_id}/strategies",
    "GET /projects/{name}/programs/{program_id}/strategies/{strategy_proposal_id}",
)

_RDEC = re.compile(r"^rdec-[a-z0-9]{8,32}\Z")
_STRAT = re.compile(r"^strat-[a-z0-9]{8,32}\Z")


class ReconciliationActionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    reason: str | None = Field(default=None, max_length=4000)


class HypothesisCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=8000)
    rationale: str = Field(min_length=1, max_length=8000)
    assumptions: list[str] | None = None
    success_criteria: list[str] | None = None
    failure_criteria: list[str] | None = None
    expected_information_gain_band: str | None = None
    information_gain_rationale: str | None = None
    uncertainty_notes: str | None = None
    resource_estimate: dict[str, Any] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    metadata: dict[str, Any] | None = None


class HypothesisRevisionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=8000)
    rationale: str = Field(min_length=1, max_length=8000)
    assumptions: list[str] | None = None
    success_criteria: list[str] | None = None
    failure_criteria: list[str] | None = None
    expected_information_gain_band: str | None = None
    information_gain_rationale: str | None = None
    uncertainty_notes: str | None = None
    resource_estimate: dict[str, Any] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)


class HypothesisTransitionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str = Field(min_length=1, max_length=32)
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)


class HypothesisRelationshipBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relation_kind: str = Field(min_length=1, max_length=64)
    source_hypothesis_id: str = Field(min_length=1)
    target_hypothesis_id: str = Field(min_length=1)
    source_version_id: str | None = None
    target_version_id: str | None = None
    rationale: str = Field(min_length=1, max_length=4000)
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    provenance: dict[str, Any] | None = None


class PortfolioEnsureBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_by: str = Field(default="operator.local", min_length=1, max_length=200)


def dispatch_hypothesis_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    include_versions: bool = False,
) -> Any | None:
    """Handle hypothesis and portfolio routes."""
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    segment = parts[4]
    if segment not in {"hypotheses", "portfolio", "reconciliation", "strategies"}:
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    store = _hypothesis_store(application, name)

    if segment == "strategies":
        return _dispatch_strategies(method, parts, store, program_id, application, name)

    if segment == "reconciliation":
        return _dispatch_reconciliation(method, parts, body, store, program_id)

    if segment == "portfolio":
        if len(parts) != 5:
            raise ApiError(404, "unknown_route", "the route was not found")
        if method == "GET":
            try:
                return store.get_portfolio(program_id)
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        if method == "POST":
            payload = _model(PortfolioEnsureBody, body if body is not None else {})
            try:
                return store.ensure_portfolio(program_id, created_by=payload.created_by)
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

                                                                               
    if len(parts) == 5:
        if method == "GET":
            try:
                return store.list_hypotheses(program_id)
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        if method == "POST":
            payload = _model(HypothesisCreateBody, body)
            try:
                return store.create_hypothesis(
                    program_id,
                    statement=payload.statement,
                    rationale=payload.rationale,
                    assumptions=payload.assumptions,
                    success_criteria=payload.success_criteria,
                    failure_criteria=payload.failure_criteria,
                    expected_information_gain_band=payload.expected_information_gain_band,
                    information_gain_rationale=payload.information_gain_rationale,
                    uncertainty_notes=payload.uncertainty_notes,
                    resource_estimate=payload.resource_estimate,
                    created_by=payload.created_by,
                    metadata=payload.metadata,
                )
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    action = parts[5]

    if action == "relationships" and len(parts) == 6:
        if method == "GET":
            try:
                return store.list_relationships(program_id)
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        if method == "POST":
            payload = _model(HypothesisRelationshipBody, body)
            try:
                return store.record_relationship(
                    program_id,
                    relation_kind=payload.relation_kind,
                    source_hypothesis_id=payload.source_hypothesis_id,
                    target_hypothesis_id=payload.target_hypothesis_id,
                    source_version_id=payload.source_version_id,
                    target_version_id=payload.target_version_id,
                    rationale=payload.rationale,
                    created_by=payload.created_by,
                    provenance=payload.provenance,
                )
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if len(parts) == 6:
        hypothesis_id = action
        if _HYP.fullmatch(hypothesis_id) is None:
            raise ApiError(
                400,
                "invalid_hypothesis_id",
                "hypothesis id is invalid",
                fields=["hypothesis_id"],
            )
        if method == "GET":
            try:
                return store.get_hypothesis(
                    hypothesis_id, include_versions=include_versions
                )
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if len(parts) == 7:
        hypothesis_id = action
        if _HYP.fullmatch(hypothesis_id) is None:
            raise ApiError(
                400,
                "invalid_hypothesis_id",
                "hypothesis id is invalid",
                fields=["hypothesis_id"],
            )
        sub = parts[6]
        if sub == "revisions" and method == "POST":
            payload = _model(HypothesisRevisionBody, body)
            try:
                return store.add_revision(
                    hypothesis_id,
                    statement=payload.statement,
                    rationale=payload.rationale,
                    assumptions=payload.assumptions,
                    success_criteria=payload.success_criteria,
                    failure_criteria=payload.failure_criteria,
                    expected_information_gain_band=payload.expected_information_gain_band,
                    information_gain_rationale=payload.information_gain_rationale,
                    uncertainty_notes=payload.uncertainty_notes,
                    resource_estimate=payload.resource_estimate,
                    created_by=payload.created_by,
                )
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        if sub == "transition" and method == "POST":
            payload = _model(HypothesisTransitionBody, body)
            try:
                return store.transition_status(
                    hypothesis_id,
                    status=payload.status,
                    created_by=payload.created_by,
                )
            except ProgramError as exc:
                raise _hypothesis_error(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    raise ApiError(404, "unknown_route", "the route was not found")


def _dispatch_strategies(
    method: str,
    parts: list[str],
    store: HypothesisStore,
    program_id: str,
    application: Any,
    name: str,
) -> Any:
    from programs.architect import ArchitectStore
    from programs.attempts import AttemptStore
    from programs.research_strategy import ResearchStrategyPlanner
    from programs.seats import SeatStore
    from providers.scripted import ScriptedModelProvider

    programs = store.programs
    seats = SeatStore(programs, workspace=name)
    attempts = AttemptStore(programs, workspace=name)
    seats.bind_attempts(attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace=name, seats=seats, attempts=attempts
    )
    # Read APIs do not invoke the model; placeholder provider is unused.
    planner = ResearchStrategyPlanner(
        store, architect, provider=ScriptedModelProvider([])
    )
    if len(parts) == 5:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        try:
            return planner.list_proposals(program_id)
        except ProgramError as exc:
            raise _hypothesis_error(exc) from exc
    strategy_id = parts[5]
    if _STRAT.fullmatch(strategy_id) is None:
        raise ApiError(
            400,
            "invalid_request",
            "strategy_proposal_id is invalid",
            fields=["strategy_proposal_id"],
        )
    if len(parts) == 6 and method == "GET":
        try:
            return planner.get_proposal(program_id, strategy_id)
        except ProgramError as exc:
            raise _hypothesis_error(exc) from exc
    raise ApiError(404, "unknown_route", "the route was not found")


def _dispatch_reconciliation(
    method: str,
    parts: list[str],
    body: Any,
    store: HypothesisStore,
    program_id: str,
) -> Any:
    from programs.reconciliation import ReconciliationService

    service = ReconciliationService(store)
    if len(parts) == 5:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        status = None
        decision_type = None
                                                                                
        try:
            return service.list_decisions(
                program_id, status=status, decision_type=decision_type
            )
        except ProgramError as exc:
            raise _hypothesis_error(exc) from exc

    decision_id = parts[5]
    if _RDEC.fullmatch(decision_id) is None:
        raise ApiError(
            400,
            "invalid_reconciliation_decision",
            "decision id is invalid",
            fields=["decision_id"],
        )

    if len(parts) == 6:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        try:
            return service.get_decision(program_id, decision_id)
        except ProgramError as exc:
            raise _hypothesis_error(exc) from exc

    if len(parts) == 7 and parts[6] == "accept" and method == "POST":
        payload = _model(ReconciliationActionBody, body if body is not None else {})
        try:
            return service.accept_decision(
                program_id, decision_id, accepted_by=payload.actor
            )
        except ProgramError as exc:
            raise _hypothesis_error(exc) from exc

    if len(parts) == 7 and parts[6] == "reject" and method == "POST":
        payload = _model(ReconciliationActionBody, body if body is not None else {})
        try:
            return service.reject_decision(
                program_id,
                decision_id,
                rejected_by=payload.actor,
                reason=payload.reason,
            )
        except ProgramError as exc:
            raise _hypothesis_error(exc) from exc

    raise ApiError(404, "unknown_route", "the route was not found")


def _hypothesis_store(application: Any, name: str) -> HypothesisStore:
    application.open_project(name)
    programs = application.program_store(name)
    return HypothesisStore(programs, workspace=name)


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
            400, "invalid_request", "the request is invalid", fields=sorted(set(names))
        ) from exc


def _hypothesis_error(exc: ProgramError) -> ApiError:
    code = exc.code
    if code in {
        "unknown_hypothesis",
        "unknown_hypothesis_version",
        "unknown_portfolio",
        "unknown_program",
        "unknown_reconciliation_decision",
        "unknown_strategy_proposal",
    }:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code in {
        "relationship_exists",
        "program_archived",
        "program_mismatch",
        "idempotency_conflict",
        "reconciliation_in_progress",
        "stale_reconciliation_decision",
        "reconciliation_already_resolved",
        "hypothesis_persistence_conflict",
        "portfolio_snapshot_conflict",
        "reconciliation_recovery_required",
    }:
        return ApiError(409, code, str(exc), fields=exc.fields or None)
    if code in {
        "invalid_hypothesis_status",
        "invalid_hypothesis_id",
        "hypothesis_relationship_invalid",
        "invalid_request",
        "invalid_program_id",
        "secrets_forbidden",
        "successor_required",
        "corrupt_hypothesis",
        "corrupt_hypothesis_version",
        "corrupt_hypothesis_relationship",
        "corrupt_portfolio",
        "invalid_reconciliation_decision",
        "invalid_merge_successor",
        "invalid_split_children",
        "corrupt_reconciliation",
    }:
        return ApiError(400, code, str(exc), fields=exc.fields or None)
    return ApiError(400, code, str(exc), fields=exc.fields or None)