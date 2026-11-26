"""HTTP handlers for E3.2 authoritative runtime measurement capture."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evaluations import EvaluationStore
from programs.evidence import EvidenceStore
from programs.experiments import ExperimentStore
from programs.hypotheses import HypothesisStore
from programs.measurement_capture import MeasurementCaptureService
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError
from programs.workstreams import WorkstreamStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

MEASUREMENT_CAPTURE_ROUTE_CATALOG = (
    "GET /projects/{name}/programs/{program_id}/measurement-capture/capabilities",
    "GET /projects/{name}/programs/{program_id}/measurement-captures/{capture_operation_id}",
    "POST /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions/{execution_link_id}/capture-measurements",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/measurement-captures",
    "GET /projects/{name}/programs/{program_id}/experiments/{experiment_id}/executions/{execution_link_id}/evaluation-currency",
)


class CaptureBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    actor: str = Field(default="system.e3.2", min_length=1, max_length=200)
    evaluate: bool = False
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


def _stores(application: Any, name: str) -> tuple[MeasurementCaptureService, EvaluationStore]:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_project", "project name is invalid")
    application.open_project(name)
    programs = application.program_store(name)
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs, workspace=name)
    workstreams = WorkstreamStore(programs, attempts=attempts)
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
    evaluations = EvaluationStore(
        programs,
        experiments=experiments,
        hypotheses=hypotheses,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )
    capture = MeasurementCaptureService(
        programs, experiments=experiments, evaluations=evaluations
    )
    return capture, evaluations


def dispatch_measurement_capture_routes(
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
    name = parts[1]
    program_id = parts[3]
    if _PROG.fullmatch(program_id) is None:
        return None

                                            
    if (
        len(parts) == 6
        and parts[4] == "measurement-capture"
        and parts[5] == "capabilities"
        and method == "GET"
    ):
        capture, _ = _stores(application, name)
        return capture.capabilities()

                                         
    if len(parts) == 6 and parts[4] == "measurement-captures" and method == "GET":
        capture, _ = _stores(application, name)
        try:
            return capture.get_capture(program_id, parts[5])
        except ProgramError as exc:
            raise _err(exc) from exc

    if len(parts) < 6 or parts[4] != "experiments":
        return None

    experiment_id = parts[5]

                                                  
    if len(parts) == 7 and parts[6] == "measurement-captures" and method == "GET":
        capture, _ = _stores(application, name)
        lim = 100
        if limit and str(limit).strip():
            try:
                lim = int(limit)
            except ValueError as exc:
                raise ApiError(
                    400, "invalid_request", "limit must be an integer", fields=["limit"]
                ) from exc
        try:
            return capture.list_captures(
                program_id, experiment_id=experiment_id, limit=lim
            )
        except ProgramError as exc:
            raise _err(exc) from exc

    if len(parts) < 8 or parts[6] != "executions":
        return None
    execution_link_id = parts[7]

                                                   
    if len(parts) == 9 and parts[8] == "capture-measurements" and method == "POST":
        payload = _model(CaptureBody, body)
        capture, _ = _stores(application, name)
        try:
            return capture.capture_execution(
                program_id,
                experiment_id,
                execution_link_id=execution_link_id,
                actor=payload.actor,
                idempotency_key=idempotency_key or payload.idempotency_key,
                evaluate=payload.evaluate,
            )
        except ProgramError as exc:
            raise _err(exc) from exc

                                                 
    if len(parts) == 9 and parts[8] == "evaluation-currency" and method == "GET":
        capture, _ = _stores(application, name)
        try:
            return capture.evaluation_currency(
                program_id,
                experiment_id,
                execution_link_id=execution_link_id,
            )
        except ProgramError as exc:
            raise _err(exc) from exc

    return None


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
        "unknown_capture_operation": 404,
        "unknown_experiment": 404,
        "unknown_execution_link": 404,
        "unknown_attempt": 404,
        "program_ownership_mismatch": 409,
        "idempotency_conflict": 409,
        "measurement_provenance_mismatch": 409,
        "unresolved_provenance": 409,
        "ineligible_attempt_state": 409,
        "invalid_measurement_output": 400,
        "invalid_measurement_definition": 400,
        "corrupt_capture": 500,
        "invalid_request": 400,
        "invalid_program_id": 400,
    }
    return ApiError(
        mapping.get(exc.code, 409),
        exc.code,
        str(exc),
        fields=list(exc.fields or []),
    )
