"""HTTP handlers for M8 cross-Workstream synthesis."""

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
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError
from programs.synthesis import SynthesisStore
from programs.workstreams import WorkstreamStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

SYNTHESIS_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/syntheses",
    "GET /projects/{name}/programs/{program_id}/syntheses",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}",
    "POST /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/generate",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/versions",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/versions/{version_id}",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/manifest",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/assessments",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/comparison",
    "GET /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/actions",
    "POST /projects/{name}/programs/{program_id}/syntheses/{synthesis_id}/archive",
)


class CreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    research_objective: str = Field(min_length=1, max_length=8000)
    workstream_ids: list[str] = Field(min_length=2, max_length=32)
    hypothesis_ids: list[str] | None = None
    hypothesis_version_ids: list[str] | None = None
    experiment_ids: list[str] | None = None
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class GenerateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    use_llm: bool = True
    created_by: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ArchiveBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rationale: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)


def dispatch_synthesis_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
    status: str | None = None,
    limit: str | None = None,
    version_id: str | None = None,
) -> Any | None:
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if parts[4] != "syntheses":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    store = _store(application, name)

    if len(parts) == 5:
        if method == "POST":
            payload = _model(CreateBody, body)
            try:
                return store.create_synthesis(
                    program_id,
                    title=payload.title,
                    research_objective=payload.research_objective,
                    workstream_ids=payload.workstream_ids,
                    hypothesis_ids=payload.hypothesis_ids,
                    hypothesis_version_ids=payload.hypothesis_version_ids,
                    experiment_ids=payload.experiment_ids,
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
                return store.list_syntheses(program_id, status=status, limit=lim)
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

    synthesis_id = parts[5]
    if len(parts) == 6:
        if method == "GET":
            try:
                return store.get_synthesis(program_id, synthesis_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(405, "method_not_allowed", "method not allowed")

    action = parts[6]
    if len(parts) == 7:
        if action == "generate" and method == "POST":
            payload = _model(GenerateBody, body if body is not None else {})
            key = idempotency_key or payload.idempotency_key
            if not key:
                raise ApiError(
                    400,
                    "invalid_request",
                    "idempotency key is required",
                    fields=["idempotency_key"],
                )
            if payload.use_llm:
                store.provider = _planning_provider(application, name)
            try:
                return store.generate(
                    program_id,
                    synthesis_id,
                    idempotency_key=key,
                    created_by=payload.created_by,
                    use_llm=payload.use_llm,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "versions" and method == "GET":
            try:
                return store.list_versions(program_id, synthesis_id)
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "manifest" and method == "GET":
            try:
                return store.get_manifest(
                    program_id, synthesis_id, version_id=version_id
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "assessments" and method == "GET":
            try:
                syn = store.get_synthesis(program_id, synthesis_id)
                version = syn.get("current_version") or {}
                return {
                    "synthesis_id": synthesis_id,
                    "version_id": version.get("version_id"),
                    "assessments": version.get("hypothesis_assessments") or [],
                    "verified": False,
                }
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "comparison" and method == "GET":
            try:
                syn = store.get_synthesis(program_id, synthesis_id)
                version = syn.get("current_version") or {}
                return {
                    "synthesis_id": synthesis_id,
                    "version_id": version.get("version_id"),
                    "agreements": version.get("agreements") or [],
                    "contradictions": version.get("contradictions") or [],
                    "complementary_findings": version.get("complementary_findings")
                    or [],
                    "unresolved_questions": version.get("unresolved_questions") or [],
                    "reuse_classifications": version.get("reuse_classifications") or [],
                    "verified": False,
                }
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "actions" and method == "GET":
            try:
                syn = store.get_synthesis(program_id, synthesis_id)
                version = syn.get("current_version") or {}
                return {
                    "synthesis_id": synthesis_id,
                    "version_id": version.get("version_id"),
                    "suggested_actions": version.get("suggested_actions") or [],
                    "verified": False,
                    "note": "Recommendations only; M8 does not auto-create plans or experiments.",
                }
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "archive" and method == "POST":
            payload = _model(ArchiveBody, body if body is not None else {})
            try:
                return store.archive(
                    program_id,
                    synthesis_id,
                    actor=payload.actor,
                    rationale=payload.rationale,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        raise ApiError(404, "unknown_route", "the route was not found")

    if len(parts) == 8 and parts[6] == "versions" and method == "GET":
        try:
            return store.get_version(program_id, synthesis_id, parts[7])
        except ProgramError as exc:
            raise _err(exc) from exc

    raise ApiError(404, "unknown_route", "the route was not found")


def _planning_provider(application: Any, name: str) -> Any:
    """Reuse Architect planning provider composition (M2/M4 path)."""
    from api.architect import _planning_provider as architect_planning_provider

    return architect_planning_provider(application, name)


def _store(application: Any, name: str) -> SynthesisStore:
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
    return SynthesisStore(
        programs,
        workstreams=workstreams,
        hypotheses=hypotheses,
        experiments=experiments,
        evidence=evidence,
        shared_evidence=shared,
        claims=claims,
        provider=None,
    )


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
        "unknown_synthesis": 404,
        "unknown_synthesis_version": 404,
        "unknown_workstream": 404,
        "unknown_program": 404,
        "insufficient_workstream_count": 400,
        "duplicate_workstream_selection": 400,
        "program_ownership_mismatch": 409,
        "idempotency_conflict": 409,
        "stale_synthesis_scope": 409,
        "invalid_synthesis_status": 409,
        "provider_unavailable": 503,
        "malformed_structured_output": 422,
        "model_invocation_failed": 502,
        "invalid_evidence_citation": 422,
        "invalid_replication_classification": 422,
        "invalid_hypothesis_version": 400,
        "invalid_experiment_reference": 400,
        "invalid_workstream": 400,
        "invalid_synthesis_output": 422,
        "corrupt_synthesis": 500,
        "invalid_request": 400,
        "invalid_program_id": 400,
    }
    return ApiError(mapping.get(code, 409), code, str(exc), fields=list(exc.fields or []))
