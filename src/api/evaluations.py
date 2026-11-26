"""HTTP handlers for E3 research evaluation."""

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
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError
from programs.workstreams import WorkstreamStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

EVALUATION_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/evaluations/experiments",
    "POST /projects/{name}/programs/{program_id}/evaluations/hypotheses",
    "POST /projects/{name}/programs/{program_id}/evaluations/replication",
    "GET /projects/{name}/programs/{program_id}/evaluations",
    "GET /projects/{name}/programs/{program_id}/evaluations/{evaluation_id}",
    "GET /projects/{name}/programs/{program_id}/evaluations/{evaluation_id}/versions",
    "GET /projects/{name}/programs/{program_id}/evaluations/{evaluation_id}/versions/{version_id}",
)


class ExperimentEvalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str = Field(min_length=1, max_length=64)
    execution_link_id: str = Field(min_length=1, max_length=64)
    design_version_id: str | None = Field(default=None, max_length=64)
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class HypothesisEvalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(min_length=1, max_length=64)
    hypothesis_version_id: str = Field(min_length=1, max_length=64)
    experiment_ids: list[str] | None = None
    evidence_ids: list[str] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ReplicationBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    execution_link_ids: list[str] = Field(min_length=2, max_length=32)
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


def _store(application: Any, name: str) -> EvaluationStore:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_project", "project name is invalid")
    workspace = application.workspace_root / name
    if not workspace.is_dir():
        raise ApiError(404, "unknown_project", "project was not found")
    from programs.store import ProgramStore

    programs = ProgramStore(workspace)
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
    return EvaluationStore(
        programs,
        experiments=experiments,
        hypotheses=hypotheses,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )


def _map_error(exc: ProgramError) -> ApiError:
    code = exc.code
    status = 400
    if code in {
        "unknown_evaluation",
        "unknown_evaluation_version",
        "unknown_experiment",
        "unknown_execution_link",
        "invalid_hypothesis_version",
    }:
        status = 404
    if code in {"idempotency_conflict", "design_version_mismatch"}:
        status = 409
    if code in {"corrupt_evaluation"}:
        status = 500
    return ApiError(status, code, exc.message, fields=list(exc.fields or []))


def dispatch_evaluation_routes(
    method: str,
    parts: list[str],
    body: object,
    application: Any,
    *,
    idempotency_key: str | None = None,
    evaluation_type: str | None = None,
    limit: str | None = None,
) -> dict[str, Any] | None:
    """Return a response dict, or None when the path is not an evaluation route."""
    if len(parts) < 4 or parts[0] != "projects" or parts[2] != "programs":
        return None
    name = parts[1]
    program_id = parts[3]
    if _PROG.fullmatch(program_id) is None:
        return None
    if len(parts) < 5 or parts[4] != "evaluations":
        return None

    try:
        store = _store(application, name)
        if method == "POST" and len(parts) == 6 and parts[5] == "experiments":
            raw = body if isinstance(body, dict) else {}
            if idempotency_key and "idempotency_key" not in raw:
                raw = {**raw, "idempotency_key": idempotency_key}
            parsed = ExperimentEvalBody.model_validate(raw)
            return store.evaluate_experiment_execution(
                program_id,
                experiment_id=parsed.experiment_id,
                execution_link_id=parsed.execution_link_id,
                design_version_id=parsed.design_version_id,
                actor=parsed.created_by,
                idempotency_key=parsed.idempotency_key,
            )
        if method == "POST" and len(parts) == 6 and parts[5] == "hypotheses":
            raw = body if isinstance(body, dict) else {}
            if idempotency_key and "idempotency_key" not in raw:
                raw = {**raw, "idempotency_key": idempotency_key}
            parsed = HypothesisEvalBody.model_validate(raw)
            return store.evaluate_hypothesis_version(
                program_id,
                hypothesis_id=parsed.hypothesis_id,
                hypothesis_version_id=parsed.hypothesis_version_id,
                experiment_ids=parsed.experiment_ids,
                evidence_ids=parsed.evidence_ids,
                actor=parsed.created_by,
                idempotency_key=parsed.idempotency_key,
            )
        if method == "POST" and len(parts) == 6 and parts[5] == "replication":
            raw = body if isinstance(body, dict) else {}
            if idempotency_key and "idempotency_key" not in raw:
                raw = {**raw, "idempotency_key": idempotency_key}
            parsed = ReplicationBody.model_validate(raw)
            return store.compare_executions(
                program_id,
                execution_link_ids=parsed.execution_link_ids,
                actor=parsed.created_by,
                idempotency_key=parsed.idempotency_key,
            )
        if method == "GET" and len(parts) == 5:
            return store.list_evaluations(
                program_id,
                evaluation_type=evaluation_type,
                limit=int(limit or 100),
            )
        if method == "GET" and len(parts) == 6:
            return store.get_evaluation(program_id, parts[5])
        if method == "GET" and len(parts) == 7 and parts[6] == "versions":
            return store.list_versions(program_id, parts[5])
        if method == "GET" and len(parts) == 8 and parts[6] == "versions":
            return store.get_version(program_id, parts[5], parts[7])
    except ValidationError as exc:
        raise ApiError(400, "invalid_request", "request body is invalid") from exc
    except ProgramError as exc:
        raise _map_error(exc) from exc
    return None
