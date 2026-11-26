"""HTTP handlers for M6 shared evidence harvest and attachments."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.hypotheses import HypothesisStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError
from programs.workstreams import WorkstreamStore
from programs.architect import ArchitectStore
from programs.seats import SeatStore

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_ATT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_HVER = re.compile(r"^hver-[a-z0-9]{8,32}\Z")

SHARED_EVIDENCE_ROUTE_CATALOG = (
    "GET /projects/{name}/programs/{program_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/evidence/{evidence_id}/bundle",
    "GET /projects/{name}/programs/{program_id}/evidence/attachments",
    "GET /projects/{name}/programs/{program_id}/evidence/occurrences",
    "POST /projects/{name}/programs/{program_id}/evidence/harvest",
    "POST /projects/{name}/programs/{program_id}/evidence/{evidence_id}/attach/workstream",
    "POST /projects/{name}/programs/{program_id}/evidence/{evidence_id}/attach/hypothesis-version",
)


class HarvestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_id: str = Field(min_length=1, max_length=64)
    workstream_id: str | None = Field(default=None, max_length=64)
    hypothesis_version_ids: list[str] | None = None
    attach_workstream: bool = True
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AttachWorkstreamBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    workstream_id: str = Field(min_length=1, max_length=64)
    occurrence_id: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class AttachHypothesisBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(min_length=1, max_length=64)
    hypothesis_version_id: str = Field(min_length=1, max_length=64)
    occurrence_id: str | None = Field(default=None, max_length=64)
    note: str | None = Field(default=None, max_length=4000)
    actor: str = Field(default="operator.local", min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


def dispatch_shared_evidence_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    idempotency_key: str | None = None,
    workstream_id: str | None = None,
    hypothesis_version_id: str | None = None,
    attempt_id: str | None = None,
    evidence_id: str | None = None,
    limit: str | None = None,
) -> Any | None:
    """Handle M6 evidence list/harvest/attach routes.

    Returns None when the path is not an M6 shared-evidence route (so the
    existing verification claim evidence create/get handlers can continue).
    """
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    if parts[4] != "evidence":
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    service = _service(application, name)

                                                                     
    if len(parts) == 5:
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
                return service.list_program_evidence(
                    program_id,
                    workstream_id=workstream_id,
                    hypothesis_version_id=hypothesis_version_id,
                    attempt_id=attempt_id,
                    limit=lim,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
                                                                        
        return None

                                                        
    if len(parts) == 6:
        action = parts[5]
        if action == "attachments" and method == "GET":
            try:
                return service.list_attachments(
                    program_id,
                    evidence_id=evidence_id,
                    workstream_id=workstream_id,
                    hypothesis_version_id=hypothesis_version_id,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "occurrences" and method == "GET":
            try:
                return service.list_occurrences(
                    program_id, evidence_id=evidence_id, attempt_id=attempt_id
                )
            except ProgramError as exc:
                raise _err(exc) from exc
        if action == "harvest" and method == "POST":
            payload = _model(HarvestBody, body if body is not None else {})
            key = (idempotency_key or payload.idempotency_key or "").strip()
            if not key:
                raise ApiError(
                    400,
                    "invalid_request",
                    "idempotency key is required",
                    fields=["idempotency_key"],
                )
            if _ATT.fullmatch(payload.attempt_id) is None:
                raise ApiError(
                    400, "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
                )
            try:
                return service.harvest_attempt(
                    program_id,
                    payload.attempt_id,
                    idempotency_key=key,
                    workstream_id=payload.workstream_id,
                    hypothesis_version_ids=payload.hypothesis_version_ids,
                    actor=payload.actor,
                    attach_workstream=payload.attach_workstream,
                )
            except ProgramError as exc:
                raise _err(exc) from exc
                                           
        return None

                                
                                                               
    if len(parts) >= 6 and _EVID.fullmatch(parts[5]):
        eid = parts[5]
        if len(parts) == 7 and parts[6] == "bundle" and method == "GET":
            try:
                return service.get_evidence_bundle(program_id, eid)
            except ProgramError as exc:
                raise _err(exc) from exc
        if len(parts) == 8 and parts[6] == "attach" and method == "POST":
            target = parts[7]
            if target == "workstream":
                payload = _model(AttachWorkstreamBody, body if body is not None else {})
                if _WS.fullmatch(payload.workstream_id) is None:
                    raise ApiError(
                        400,
                        "workstream_ownership_mismatch",
                        "workstream id is invalid",
                        fields=["workstream_id"],
                    )
                try:
                    return service.attach_to_workstream(
                        program_id,
                        evidence_id=eid,
                        workstream_id=payload.workstream_id,
                        occurrence_id=payload.occurrence_id,
                        note=payload.note,
                        actor=payload.actor,
                        idempotency_key=idempotency_key or payload.idempotency_key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
            if target == "hypothesis-version":
                payload = _model(AttachHypothesisBody, body if body is not None else {})
                if _HYP.fullmatch(payload.hypothesis_id) is None:
                    raise ApiError(
                        400,
                        "hypothesis_version_ownership_mismatch",
                        "hypothesis id is invalid",
                        fields=["hypothesis_id"],
                    )
                if _HVER.fullmatch(payload.hypothesis_version_id) is None:
                    raise ApiError(
                        400,
                        "hypothesis_version_ownership_mismatch",
                        "hypothesis version id is invalid",
                        fields=["hypothesis_version_id"],
                    )
                try:
                    return service.attach_to_hypothesis_version(
                        program_id,
                        evidence_id=eid,
                        hypothesis_id=payload.hypothesis_id,
                        hypothesis_version_id=payload.hypothesis_version_id,
                        occurrence_id=payload.occurrence_id,
                        note=payload.note,
                        actor=payload.actor,
                        idempotency_key=idempotency_key or payload.idempotency_key,
                    )
                except ProgramError as exc:
                    raise _err(exc) from exc
        return None

    return None


def _service(application: Any, name: str) -> SharedEvidenceService:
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
    return SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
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
        "unsupported_source_type": 400,
        "missing_execution_result": 404,
        "program_ownership_mismatch": 409,
        "workstream_ownership_mismatch": 409,
        "hypothesis_version_ownership_mismatch": 409,
        "invalid_evidence_reference": 404,
        "idempotency_conflict": 409,
        "duplicate_attachment_conflict": 409,
        "corrupt_evidence_state": 500,
        "invalid_request": 400,
        "invalid_attempt_id": 400,
        "invalid_program_id": 400,
        "evidence_not_found": 404,
        "unknown_attempt": 404,
        "unknown_workstream": 404,
    }
    return ApiError(mapping.get(code, 409), code, str(exc), fields=list(exc.fields or []))
