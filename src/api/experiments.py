"""HTTP handlers for M7 experiment registry."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.evaluations import EvaluationStore
from programs.experiments import ClosedLoopCycleProjector, ExperimentStore
from programs.replanning import ReplanStore
from programs.synthesis import SynthesisStore
from programs.hypotheses import HypothesisStore
from programs.reconciliation import ReconciliationService
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError
from programs.workstreams import WorkstreamStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_EXR = re.compile(r"^exr-[a-z0-9]{8,32}\Z")

EXPERIMENT_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/experiments",
    "GET /projects/{name}/programs/{program_id}/experiments",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/designs",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/designs",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/designs/{design_version_id}",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/readiness",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/hypotheses",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/workstreams",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions/{execution_link_id}/outcome",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions/{execution_link_id}/extract-measurements",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/evidence",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/observations",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/observations",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/observations/{observation_id}",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/close",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/abandon",
    "POST /projects/{name}/programs/{program_id}/experiments/from-reconciliation/{decision_id}",
)

RESEARCH_CYCLE_ROUTE_CATALOG = (
    "GET /projects/{name}/programs/{program_id}/research-cycle",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/cycle",
)


class ProposeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    research_question: str = Field(min_length=1, max_length=8000)
    rationale: str = Field(default="", max_length=8000)
    hypothesis_ids: list[str] | None = None
    hypothesis_version_ids: list[str] | None = None
    workstream_ids: list[str] | None = None
    provenance: dict[str, Any] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class DesignBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    design: dict[str, Any]
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class LinkHypothesesBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_version_ids: list[str] = Field(min_length=1, max_length=32)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)


class LinkWorkstreamBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workstream_id: str = Field(min_length=1, max_length=64)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)


class LinkExecutionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    design_version_id: str = Field(min_length=1, max_length=64)
    execution_kind: str = Field(min_length=1, max_length=32)
    execution_id: str = Field(min_length=1, max_length=128)
    workstream_id: str | None = Field(default=None, max_length=64)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class LinkEvidenceBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1, max_length=64)
    role: str = Field(min_length=1, max_length=64)
    design_version_id: str | None = Field(default=None, max_length=64)
    execution_link_id: str | None = Field(default=None, max_length=64)
    occurrence_id: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class CloseBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)


class ConvertBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class OperatorObservationBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    measurement_definition_id: str = Field(min_length=1, max_length=64)
    design_version_id: str = Field(min_length=1, max_length=64)
    execution_link_id: str = Field(min_length=1, max_length=64)
    value: Any
    unit: str | None = Field(default=None, max_length=32)
    sample_index: int = Field(default=0, ge=0, le=10_000)
    source_artifact_ref: str | None = Field(default=None, max_length=512)
    capture_method: str | None = Field(default=None, max_length=200)
    observed_at: str | None = Field(default=None, max_length=64)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ExtractMeasurementsBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="system.e3.1", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


def dispatch_research_cycle_routes(
    method: str,
    parts: list[str],
    application: Any,
    *,
    experiment_id: str | None = None,
    limit: str | None = None,
) -> Any | None:
    """W7 closed-loop read model (integrator: call from http handler before M7)."""
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if method != "GET":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    stack = _cycle_stack(application, name)
    projector = ClosedLoopCycleProjector(
        stack["experiments"],
        evaluations=stack["evaluations"],
        replan=stack["replan"],
        hypotheses=stack["hypotheses"],
    )

    if len(parts) == 5 and parts[4] == "research-cycle":
        lim = 12
        if limit and str(limit).strip():
            try:
                lim = int(limit)
            except ValueError as exc:
                raise ApiError(
                    400, "invalid_request", "limit must be an integer", fields=["limit"]
                ) from exc
        try:
            return projector.project_program(
                program_id, experiment_id=experiment_id, limit=lim
            )
        except ProgramError as exc:
            raise _err(exc) from exc

    if (
        len(parts) == 7
        and parts[4] == "experiments"
        and parts[6] == "cycle"
        and _EXR.fullmatch(parts[5]) is not None
    ):
        try:
            return projector.project_experiment(program_id, parts[5])
        except ProgramError as exc:
            raise _err(exc) from exc

    return None


def dispatch_experiment_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
    status: str | None = None,
    hypothesis_id: str | None = None,
    workstream_id: str | None = None,
    role: str | None = None,
    execution_link_id: str | None = None,
    limit: str | None = None,
) -> Any | None:
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if parts[4] != "experiments":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    store = _store(application, name)

                                                          
    if (
        len(parts) == 7
        and parts[5] == "from-reconciliation"
        and method == "POST"
    ):
        payload = _model(ConvertBody, body)
        key = idempotency_key or payload.idempotency_key
        if not key:
            raise ApiError(
                400,
                "invalid_request",
                "idempotency key is required",
                fields=["idempotency_key"],
            )
        try:
            return store.convert_from_reconciliation(
                program_id,
                parts[6],
                idempotency_key=key,
                created_by=payload.created_by,
            )
        except ProgramError as exc:
            raise _err(exc) from exc

                               
    if len(parts) == 5:
        if method == "POST":
            payload = _model(ProposeBody, body)
            try:
                return store.propose_experiment(
                    program_id,
                    title=payload.title,
                    research_question=payload.research_question,
                    rationale=payload.rationale,
                    hypothesis_ids=payload.hypothesis_ids,
                    hypothesis_version_ids=payload.hypothesis_version_ids,
                    workstream_ids=payload.workstream_ids,
                    provenance=payload.provenance,
                    created_by=payload.created_by,
                    idempotency_key=idempotency_key or payload.idempotency_key,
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
                return store.list_experiments(
                    program_id,
                    status=status,
                    hypothesis_id=hypothesis_id,
                    workstream_id=workstream_id,
                    limit=lim,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

    experiment_id = parts[5]
    if len(parts) == 6:
        if method == "GET":
            try:
                return store.get_experiment(program_id, experiment_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

    action = parts[6]
    if len(parts) == 7:
        if action == "designs":
            if method == "POST":
                payload = _model(DesignBody, body)
                try:
                    return store.create_design_version(
                        program_id,
                        experiment_id,
                        design=payload.design,
                        created_by=payload.created_by,
                        idempotency_key=idempotency_key or payload.idempotency_key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
            if method == "GET":
                try:
                    return store.list_design_versions(program_id, experiment_id)
                except ProgramError as exc:
                    raise _err(exc) from exc
        if action == "readiness" and method == "POST":
            try:
                return store.assess_readiness(program_id, experiment_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "hypotheses" and method == "POST":
            payload = _model(LinkHypothesesBody, body)
            try:
                return store.link_hypothesis_versions(
                    program_id,
                    experiment_id,
                    hypothesis_version_ids=payload.hypothesis_version_ids,
                    actor=payload.actor,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "workstreams" and method == "POST":
            payload = _model(LinkWorkstreamBody, body)
            try:
                return store.link_workstream(
                    program_id,
                    experiment_id,
                    workstream_id=payload.workstream_id,
                    actor=payload.actor,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "executions":
            if method == "POST":
                payload = _model(LinkExecutionBody, body)
                try:
                    return store.link_execution(
                        program_id,
                        experiment_id,
                        design_version_id=payload.design_version_id,
                        execution_kind=payload.execution_kind,
                        execution_id=payload.execution_id,
                        workstream_id=payload.workstream_id,
                        actor=payload.actor,
                        idempotency_key=idempotency_key or payload.idempotency_key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
            if method == "GET":
                try:
                    return store.list_executions(program_id, experiment_id)
                except ProgramError as exc:
                    raise _err(exc) from exc
        if action == "evidence":
            if method == "POST":
                payload = _model(LinkEvidenceBody, body)
                try:
                    return store.link_evidence(
                        program_id,
                        experiment_id,
                        evidence_id=payload.evidence_id,
                        role=payload.role,
                        design_version_id=payload.design_version_id,
                        execution_link_id=payload.execution_link_id,
                        occurrence_id=payload.occurrence_id,
                        note=payload.note,
                        actor=payload.actor,
                        idempotency_key=idempotency_key or payload.idempotency_key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
            if method == "GET":
                try:
                    return store.list_evidence_links(
                        program_id,
                        experiment_id,
                        role=role,
                        execution_link_id=execution_link_id,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
        if action == "observations":
            if method == "POST":
                payload = _model(OperatorObservationBody, body)
                try:
                    return store.record_observation(
                        program_id,
                        experiment_id,
                        measurement_definition_id=payload.measurement_definition_id,
                        design_version_id=payload.design_version_id,
                        execution_link_id=payload.execution_link_id,
                        raw_value=payload.value,
                        unit=payload.unit,
                        source_type="operator_observation",
                        source_artifact_ref=payload.source_artifact_ref,
                        sample_index=payload.sample_index,
                        capture_method=payload.capture_method,
                        actor=payload.actor,
                        observed_at=payload.observed_at,
                        idempotency_key=idempotency_key or payload.idempotency_key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
            if method == "GET":
                try:
                    return store.list_observations(
                        program_id,
                        experiment_id,
                        design_version_id=None,
                        measurement_definition_id=None,
                        execution_link_id=execution_link_id,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
        if action == "close" and method == "POST":
            payload = _model(CloseBody, body if body is not None else {})
            try:
                return store.close_experiment(
                    program_id,
                    experiment_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                    abandon=False,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "abandon" and method == "POST":
            payload = _model(CloseBody, body if body is not None else {})
            try:
                return store.close_experiment(
                    program_id,
                    experiment_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                    abandon=True,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    if len(parts) == 8 and parts[6] == "designs" and method == "GET":
        try:
            return store.get_design_version(program_id, experiment_id, parts[7])
        except ProgramError as exc:
            raise _err(exc) from exc

    if len(parts) == 8 and parts[6] == "observations" and method == "GET":
        try:
            return store.get_observation(program_id, experiment_id, parts[7])
        except ProgramError as exc:
            raise _err(exc) from exc

    if (
        len(parts) == 9
        and parts[6] == "executions"
        and parts[8] == "outcome"
        and method == "GET"
    ):
        try:
            return store.get_execution_outcome(program_id, experiment_id, parts[7])
        except ProgramError as exc:
            raise _err(exc) from exc

    if (
        len(parts) == 9
        and parts[6] == "executions"
        and parts[8] == "extract-measurements"
        and method == "POST"
    ):
        payload = _model(ExtractMeasurementsBody, body if body is not None else {})
        try:
            return store.extract_attempt_measurements(
                program_id,
                experiment_id,
                execution_link_id=parts[7],
                actor=payload.actor,
                idempotency_key=idempotency_key or payload.idempotency_key,
            )
        except ProgramError as exc:
            raise _err(exc) from exc

    raise ApiError(404, "unknown_route", "the route was not found")


def _store(application: Any, name: str) -> ExperimentStore:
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
    reconciliation = ReconciliationService(hypotheses, provider=None)
    store = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
        reconciliation=reconciliation,
    )
    return store


def _cycle_stack(application: Any, name: str) -> dict[str, Any]:
    """Bind M7 + E3 + M9 stores for closed-loop projection."""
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
    workstreams = WorkstreamStore(programs, architect=architect, attempts=attempts)
    architect.bind_workstreams(workstreams)
    hypotheses = HypothesisStore(programs)
    shared = SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
    )
    reconciliation = ReconciliationService(hypotheses, provider=None)
    experiments = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
        reconciliation=reconciliation,
    )
    evaluations = EvaluationStore(
        programs,
        experiments=experiments,
        hypotheses=hypotheses,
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
        evaluations=evaluations,
        provider=None,
    )
    replan = ReplanStore(programs, architect=architect, synthesis=synthesis)
    return {
        "experiments": experiments,
        "evaluations": evaluations,
        "replan": replan,
        "hypotheses": hypotheses,
    }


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
        "unknown_experiment": 404,
        "unknown_experiment_design": 404,
        "unknown_execution_link": 404,
        "unknown_observation": 404,
        "missing_execution_record": 404,
        "ineligible_attempt_state": 409,
        "invalid_measurement_definition": 400,
        "unknown_unit": 400,
        "incompatible_dimension": 400,
        "unsupported_conversion": 400,
        "invalid_numeric_value": 400,
        "non_finite_number": 400,
        "missing_required_unit": 400,
        "invalid_source_provenance": 400,
        "conflicting_idempotency_key": 409,
        "design_version_mismatch": 409,
        "invalid_evidence_reference": 404,
        "evidence_not_found": 404,
        "unknown_attempt": 404,
        "unknown_workstream": 404,
        "unknown_program": 404,
        "program_ownership_mismatch": 409,
        "idempotency_conflict": 409,
        "stale_experiment_binding": 409,
        "invalid_experiment_status": 409,
        "unsupported_execution_source": 400,
        "unsupported_reconciliation_decision": 409,
        "invalid_reconciliation_decision": 400,
        "invalid_experiment_design": 400,
        "invalid_hypothesis_version": 400,
        "invalid_workstream": 400,
        "corrupt_experiment": 500,
        "invalid_request": 400,
        "invalid_program_id": 400,
    }
    return ApiError(mapping.get(code, 409), code, str(exc), fields=list(exc.fields or []))
