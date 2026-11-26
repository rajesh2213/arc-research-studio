"""HTTP handlers for the verification claim ledger and Architect claim facade.

Mounted from ``api.http`` before Architect and program catch-alls.
Trust terminals go through ``VerificationDecisionService.apply`` only.
This module never calls ``ClaimStore.apply_verification_decision``.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from api.errors import ApiError
from programs.store import ProgramError
from programs.verification_task import VERIFICATION_MODES, is_verification_task

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_CLAIM = re.compile(r"^claim-[a-z0-9]{8,32}\Z")
_CVER = re.compile(r"^cver-[a-z0-9]{8,32}\Z")
_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")

_HISTORY_TYPES = frozenset(
    {
        "claim_proposed",
        "claim_version_created",
        "claim_updated",
        "claim_supported",
        "claim_verification_requested",
        "verification_started",
        "verification_completed",
        "verification_failed",
        "verification_independence_assessed",
        "claim_verified",
        "claim_refuted",
        "claim_contested",
        "claim_inconclusive",
        "claim_relation_added",
        "claim_relation_withdrawn",
        "evidence_linked",
        "evidence_unlinked",
    }
)

_KNOWN_MECHANISMS = frozenset(
    {
        "citation_or_source_check",
        "mechanical_only",
        "human_attestation",
        "second_provider",
        "same_model_critique",
        "same_model_self_critique",
    }
)

_ROLE_TO_POLARITY = {
    "supports": "supports",
    "contradicts": "contradicts",
    "contextual": "cited_only",
    "unresolved": "unresolved",
    "cited_only": "cited_only",
}

_ARCHITECT_SORT = {
    "Contested": 0,
    "Verification pending": 1,
    "Supported": 2,
    "Proposed": 3,
    "Inconclusive": 4,
    "Refuted": 5,
    "Verified": 6,
}

CLAIM_ROUTE_CATALOG = (
    "POST /projects/{name}/programs/{program_id}/claims",
    "GET /projects/{name}/programs/{program_id}/claims",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/versions",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/versions",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/versions/{claim_version_id}",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/relationships",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/history",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/evidence",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/verify",
    "GET /projects/{name}/programs/{program_id}/claims/{claim_id}/verification",
    "POST /projects/{name}/programs/{program_id}/claims/{claim_id}/attest",
    "POST /projects/{name}/programs/{program_id}/evidence",
    "GET /projects/{name}/programs/{program_id}/evidence/{evidence_id}",
    "GET /projects/{name}/programs/{program_id}/architect/claims",
    "POST /projects/{name}/programs/{program_id}/architect/claims/{claim_id}/request-verification",
)


class SourceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str | None = None
    seat_id: str | None = None
    attempt_id: str | None = None
    run_id: str | None = None


class ClaimProposeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=8000)
    predicate: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    source: SourceRef | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    correlation_id: str | None = Field(default=None, max_length=128)
    domain_tags: list[str] | None = None
    notes: str | None = Field(default=None, max_length=4000)


class ClaimVersionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=8000)
    predicate: dict[str, Any] | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    domain_tags: list[str] | None = None
    notes: str | None = Field(default=None, max_length=4000)
    expect_entity_version: int | None = Field(default=None, ge=1)


class SourceInlineBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin_kind: str = Field(min_length=1, max_length=64)
    canonical_key: str = Field(min_length=1, max_length=1024)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    uri: str | None = Field(default=None, max_length=2000)
    doi: str | None = Field(default=None, max_length=256)


class EvidenceCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(min_length=1, max_length=64)
    role_class: str = "original"
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    statement: str | None = Field(default=None, max_length=8000)
    polarity_default: str = "supports"
    source_ids: list[str] | None = None
    source: SourceInlineBody | None = None
    content_ref: dict[str, Any] | None = None
    spans: list[dict[str, Any]] | None = None


class EvidenceLinkBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str | None = None
    evidence: EvidenceCreateBody | None = None
    polarity: str | None = None
    role: str | None = None
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    claim_version_id: str | None = None
    span_ids: list[str] | None = None


class VerifyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim_version_id: str | None = None
    mode: str | None = None
    verification_mode: str | None = None
    seat_id: str | None = None
    allowed_evidence_source_ids: list[str] | None = None
    allowed_mechanism_ids: list[str] | None = None
    mechanism_hint: str | None = None
    instructions: str | None = Field(default=None, max_length=20000)
    start: bool = False
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    correlation_id: str | None = Field(default=None, max_length=128)


class AttestBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=8000)
    claim_version_id: str | None = None
    result_ids: list[str] = Field(min_length=1, max_length=16)
    expect_entity_version: int | None = Field(default=None, ge=1)


def dispatch_claim_routes(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    status: str | None = None,
    cursor: str | None = None,
    limit: str | None = None,
    idempotency_key: str | None = None,
) -> Any | None:
    """Handle claim, evidence, and architect-claim routes.

    Returns ``None`` when the path belongs to another dispatcher.
    """
    if len(parts) < 5 or parts[0] != "projects" or parts[2] != "programs":
        return None
    kind = parts[4]
    if kind == "architect":
        if len(parts) < 6 or parts[5] != "claims":
            return None
        return _architect_claims(
            method,
            parts,
            body,
            application,
            status=status,
            cursor=cursor,
            limit=limit,
            idempotency_key=idempotency_key,
        )
    if kind not in {"claims", "evidence"}:
        return None

    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    if kind == "evidence":
        return _evidence_collection(
            method,
            parts,
            body,
            application,
            name,
            program_id,
            idempotency_key=idempotency_key,
        )
    return _claims(
        method,
        parts,
        body,
        application,
        name,
        program_id,
        status=status,
        cursor=cursor,
        limit=limit,
        idempotency_key=idempotency_key,
    )


def select_verification_task(
    tasks: list[dict[str, Any]],
    claim: dict[str, Any],
) -> tuple[dict[str, Any] | None, bool]:
    """Active verification task, otherwise the latest by creation order."""
    claim_id = claim.get("claim_id")
    matching = [
        task
        for task in tasks
        if is_verification_task(task)
        and isinstance(task.get("metadata"), dict)
        and task["metadata"].get("claim_id") == claim_id
    ]
    if not matching:
        return None, False
    active_id = claim.get("active_verification_task_id")
    if isinstance(active_id, str) and active_id:
        for task in matching:
            if task.get("task_id") == active_id:
                return task, True

    def _order(task: dict[str, Any]) -> tuple[str, str]:
        return (str(task.get("created_at") or ""), str(task.get("task_id") or ""))

    matching.sort(key=_order)
    return matching[-1], False


def resolve_server_operator_identity(application: Any) -> dict[str, str] | None:
    """Server-side operator principal. Never reads a request body.

    ``LocalApplication.server_operator_identity`` may be a dict or a zero-arg
    callable returning one. Unset means attestation must fail closed.
    """
    raw = getattr(application, "server_operator_identity", None)
    if callable(raw):
        raw = raw()
    if not isinstance(raw, dict):
        return None
    kind = raw.get("actor_kind")
    ident = raw.get("id")
    if not isinstance(kind, str) or not isinstance(ident, str) or not ident.strip():
        return None
    if kind not in {"operator", "architect"}:
        return None
    return {"actor_kind": kind, "id": ident.strip()}


def _claims(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    name: str,
    program_id: str,
    *,
    status: str | None,
    cursor: str | None,
    limit: str | None,
    idempotency_key: str | None,
) -> Any:
    claims = application.claim_store(name)
    if len(parts) == 5:
        if method == "GET":
            return _list_claims(
                claims, name, program_id, status=status, cursor=cursor, limit=limit
            )
        if method == "POST":
            return _propose(claims, name, program_id, body, idempotency_key)
        raise ApiError(405, "method_not_allowed", "this method is not available")

    claim_id = parts[5]
    _require_claim_id(claim_id)
    if len(parts) == 6:
        if method == "GET":
            return _get_claim(claims, name, program_id, claim_id)
        if method == "PATCH":
            raise ApiError(405, "method_not_allowed", "claim status cannot be patched")
        raise ApiError(405, "method_not_allowed", "this method is not available")

    action = parts[6]
    if action in {"verifications", "status"}:
        raise ApiError(404, "unknown_route", "the route was not found")

    if action == "versions":
        return _versions(
            method,
            parts,
            body,
            claims,
            name,
            program_id,
            claim_id,
            idempotency_key=idempotency_key,
        )
    if action == "relationships" and len(parts) == 7:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "relationships are read-only")
        return _relationships(claims, name, program_id, claim_id)
    if action == "history" and len(parts) == 7:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _history(
            application, claims, name, program_id, claim_id, cursor=cursor, limit=limit
        )
    if action == "evidence" and len(parts) == 7:
        return _claim_evidence(
            method,
            body,
            application,
            claims,
            name,
            program_id,
            claim_id,
            idempotency_key=idempotency_key,
        )
    if action == "verify" and len(parts) == 7:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _verify(
            application,
            name,
            program_id,
            claim_id,
            body,
            idempotency_key=idempotency_key,
            requested_by={"kind": "operator", "id": "operator.local"},
        )
    if action == "verification" and len(parts) == 7:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _verification_view(application, claims, name, program_id, claim_id)
    if action == "attest" and len(parts) == 7:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        return _attest(application, claims, name, program_id, claim_id, body)
    raise ApiError(404, "unknown_route", "the route was not found")


def _architect_claims(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    *,
    status: str | None,
    cursor: str | None,
    limit: str | None,
    idempotency_key: str | None,
) -> Any:
    name = parts[1]
    program_id = parts[3]
    _validate_scope(name, program_id)
    if len(parts) >= 7 and parts[6] == "discover":
        raise ApiError(404, "unknown_route", "the route was not found")
    _require_architect_enabled(application, name, program_id)

    if len(parts) == 6:
        if method != "GET":
            raise ApiError(405, "method_not_allowed", "architect claim discovery is read-only")
        claims = application.claim_store(name)
        return _architect_claim_page(
            claims,
            name,
            program_id,
            status=status,
            cursor=cursor,
            limit=limit,
        )

    if len(parts) == 8 and parts[7] == "request-verification":
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "this method is not available")
        claim_id = parts[6]
        _require_claim_id(claim_id)
        return _verify(
            application,
            name,
            program_id,
            claim_id,
            body,
            idempotency_key=idempotency_key,
            requested_by={"kind": "architect", "id": "architect"},
        )
    raise ApiError(404, "unknown_route", "the route was not found")


def _evidence_collection(
    method: str,
    parts: list[str],
    body: Any,
    application: Any,
    name: str,
    program_id: str,
    *,
    idempotency_key: str | None,
) -> Any:
    evidence = application.evidence_store(name)
    if len(parts) == 5:
        if method != "POST":
            raise ApiError(405, "method_not_allowed", "evidence collection is create-only")
        return _create_evidence(
            evidence, name, program_id, body, idempotency_key=idempotency_key
        )
    if len(parts) == 6 and method == "GET":
        evidence_id = parts[5]
        _require_evidence_id(evidence_id)
        try:
            row = evidence.get_evidence(program_id, evidence_id)
        except ProgramError as exc:
            raise _program_error(exc) from exc
        if row.get("program_id") != program_id:
            raise ApiError(404, "unknown_evidence", "evidence was not found", fields=["evidence_id"])
        return {"project": name, "program_id": program_id, "evidence": row}
    raise ApiError(404, "unknown_route", "the route was not found")


def _propose(
    claims: Any,
    name: str,
    program_id: str,
    raw: object,
    header_key: str | None,
) -> dict[str, Any]:
    payload = _model(ClaimProposeBody, raw)
    key = _merge_key(payload.idempotency_key, header_key)
    prior = _find_claim_by_key(claims, program_id, key)
    attribution = None
    if payload.source is not None:
        attribution = payload.source.model_dump(exclude_none=True)
    meta = dict(payload.metadata or {})
    if payload.correlation_id and "correlation_id" not in meta:
        meta["correlation_id"] = payload.correlation_id
    try:
        claim = claims.propose_claim(
            program_id,
            statement=payload.statement,
            idempotency_key=key,
            predicate=payload.predicate,
            domain_tags=payload.domain_tags,
            created_by=_operator_actor(),
            source_attribution=attribution,
            metadata=meta or None,
            notes=payload.notes,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    version = claim.get("head_version")
    return {
        "project": name,
        "program_id": program_id,
        "claim": claim,
        "claim_version": version,
        "replayed": prior is not None and prior.get("claim_id") == claim.get("claim_id"),
    }


def _list_claims(
    claims: Any,
    name: str,
    program_id: str,
    *,
    status: str | None,
    cursor: str | None,
    limit: str | None,
) -> dict[str, Any]:
    parsed_limit = _parse_limit(limit)
    try:
        page = claims.list_claims(
            program_id,
            status=status,
            limit=parsed_limit,
            cursor=cursor,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    page["project"] = name
    return page


def _get_claim(claims: Any, name: str, program_id: str, claim_id: str) -> dict[str, Any]:
    claim = _load_claim(claims, program_id, claim_id)
    return {
        "project": name,
        "program_id": program_id,
        "claim": claim,
        "claim_version": claim.get("head_version"),
    }


def _versions(
    method: str,
    parts: list[str],
    body: Any,
    claims: Any,
    name: str,
    program_id: str,
    claim_id: str,
    *,
    idempotency_key: str | None,
) -> Any:
    _load_claim(claims, program_id, claim_id)
    if len(parts) == 7:
        if method == "GET":
            try:
                rows = claims.list_claim_versions(claim_id)
            except ProgramError as exc:
                raise _program_error(exc) from exc
            rows = [row for row in rows if row.get("program_id") == program_id]
            return {
                "project": name,
                "program_id": program_id,
                "claim_id": claim_id,
                "versions": rows,
            }
        if method == "POST":
            payload = _model(ClaimVersionBody, body)
            key = _merge_key(payload.idempotency_key, idempotency_key)
            before = _load_claim(claims, program_id, claim_id)
            try:
                created = claims.add_claim_version(
                    claim_id,
                    statement=payload.statement,
                    idempotency_key=key,
                    predicate=payload.predicate,
                    domain_tags=payload.domain_tags,
                    created_by=_operator_actor(),
                    notes=payload.notes,
                    expect_entity_version=payload.expect_entity_version,
                )
            except ProgramError as exc:
                raise _program_error(exc) from exc
            claim = created.get("claim") or {}
            if claim.get("program_id") != program_id:
                raise ApiError(404, "unknown_claim", "claim was not found", fields=["claim_id"])
            replayed = claim.get("entity_version") == before.get("entity_version")
            return {
                "project": name,
                "program_id": program_id,
                "claim": claim,
                "claim_version": created.get("version"),
                "replayed": replayed,
            }
        raise ApiError(405, "method_not_allowed", "this method is not available")

    if len(parts) == 8 and method == "GET":
        version_id = parts[7]
        _require_version_id(version_id)
        try:
            version = claims.get_claim_version(version_id)
        except ProgramError as exc:
            raise _program_error(exc) from exc
        if version.get("claim_id") != claim_id or version.get("program_id") != program_id:
            raise ApiError(
                404,
                "claim_version_not_found",
                "claim version was not found",
                fields=["claim_version_id"],
            )
        return {
            "project": name,
            "program_id": program_id,
            "claim_id": claim_id,
            "claim_version": version,
        }
    raise ApiError(404, "unknown_route", "the route was not found")


def _relationships(claims: Any, name: str, program_id: str, claim_id: str) -> dict[str, Any]:
    _load_claim(claims, program_id, claim_id)
    try:
        rows = claims.list_relations(claim_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    relationships = []
    for row in rows:
        if row.get("program_id") != program_id:
            continue
        other = row.get("to_claim_id")
        if other == claim_id:
            other = row.get("from_claim_id")
        relationships.append(
            {
                "relation_id": row.get("relation_id"),
                "type": row.get("relation_kind"),
                "other_claim_id": other,
                "from_claim_id": row.get("from_claim_id"),
                "to_claim_id": row.get("to_claim_id"),
                "created_at": row.get("created_at"),
                "actor": row.get("created_by") or {},
            }
        )
    return {
        "project": name,
        "program_id": program_id,
        "claim_id": claim_id,
        "relationships": relationships,
    }


def _history(
    application: Any,
    claims: Any,
    name: str,
    program_id: str,
    claim_id: str,
    *,
    cursor: str | None,
    limit: str | None,
) -> dict[str, Any]:
    claim = _load_claim(claims, program_id, claim_id)
    parsed_limit = _parse_limit(limit)
    after = _parse_history_cursor(cursor)
    events: list[dict[str, Any]] = []
    next_cursor = after
    guard = 0
    while len(events) < parsed_limit and guard < 20:
        guard += 1
        try:
            page = claims.events.list_events(program_id, cursor=next_cursor, limit=500)
        except ProgramError as exc:
            raise _program_error(exc) from exc
        batch = page.get("events") or []
        if not batch:
            break
        for event in batch:
            next_cursor = int(event.get("sequence") or next_cursor)
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            if event.get("event_type") not in _HISTORY_TYPES:
                continue
            if payload.get("claim_id") != claim_id:
                continue
            events.append(event)
            if len(events) >= parsed_limit:
                break
        if not page.get("has_more"):
            break
    results = _result_summaries(application, name, claim_id)
    decisions = _decision_summaries(application, name, claim, events)
    independence_assessments = _independence_summaries(application, name, events)
    return {
        "project": name,
        "program_id": program_id,
        "claim_id": claim_id,
        "events": events,
        "results": results,
        "decisions": decisions,
        "independence_assessments": independence_assessments,
        "next_cursor": next_cursor if events else after,
    }


def _claim_evidence(
    method: str,
    raw: object,
    application: Any,
    claims: Any,
    name: str,
    program_id: str,
    claim_id: str,
    *,
    idempotency_key: str | None,
) -> Any:
    evidence = application.evidence_store(name)
    if method == "GET":
        _load_claim(claims, program_id, claim_id)
        try:
            links = evidence.list_links_for_claim(program_id, claim_id)
        except ProgramError as exc:
            raise _program_error(exc) from exc
        return {
            "project": name,
            "program_id": program_id,
            "claim_id": claim_id,
            "evidence": links,
        }
    if method != "POST":
        raise ApiError(405, "method_not_allowed", "this method is not available")
    payload = _model(EvidenceLinkBody, raw if raw is not None else {})
    key = _merge_key(payload.idempotency_key, idempotency_key)
    claim = _load_claim(claims, program_id, claim_id)
    version_id = payload.claim_version_id or claim.get("head_version_id")
    if not isinstance(version_id, str):
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["claim_version_id"])
    _require_version_id(version_id)
    polarity = _polarity(payload.polarity, payload.role)
    if payload.evidence_id and payload.evidence is not None:
        raise ApiError(
            400,
            "invalid_request",
            "the request is invalid",
            fields=["evidence_id", "evidence"],
        )
    if payload.evidence_id:
        evidence_id = payload.evidence_id
        _require_evidence_id(evidence_id)
    elif payload.evidence is not None:
        created = _create_evidence_row(
            evidence,
            program_id,
            payload.evidence,
            idempotency_key=payload.evidence.idempotency_key or f"{key}:evidence",
        )
        evidence_id = str(created["evidence"]["evidence_id"])
    else:
        raise ApiError(
            400,
            "invalid_request",
            "the request is invalid",
            fields=["evidence_id"],
        )

    try:
        links = evidence.list_links_for_claim(program_id, claim_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    prior = next((row for row in links if row.get("idempotency_key") == key), None)
    if prior is not None:
        if (
            prior.get("evidence_id") != evidence_id
            or prior.get("polarity") != polarity
            or prior.get("claim_version_id") != version_id
        ):
            raise ApiError(
                409,
                "idempotency_conflict",
                "idempotency key already bound to a different evidence link",
                fields=["idempotency_key"],
            )
        return {
            "project": name,
            "program_id": program_id,
            "claim_id": claim_id,
            "link": prior,
            "replayed": True,
        }
    try:
        link = evidence.link_evidence(
            program_id,
            claim_id=claim_id,
            claim_version_id=version_id,
            evidence_id=evidence_id,
            polarity=polarity,
            idempotency_key=key,
            span_ids=payload.span_ids,
            attached_by={"actor_type": "operator", "actor_id": "operator.local"},
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    refreshed = _load_claim(claims, program_id, claim_id)
    return {
        "project": name,
        "program_id": program_id,
        "claim_id": claim_id,
        "claim": refreshed,
        "link": link,
        "replayed": False,
    }


def _create_evidence(
    evidence: Any,
    name: str,
    program_id: str,
    raw: object,
    *,
    idempotency_key: str | None,
) -> dict[str, Any]:
    payload = _model(EvidenceCreateBody, raw)
    key = _merge_key(payload.idempotency_key, idempotency_key)
    return _create_evidence_row(
        evidence,
        program_id,
        payload,
        idempotency_key=key,
        project=name,
    )


def _create_evidence_row(
    evidence: Any,
    program_id: str,
    payload: EvidenceCreateBody,
    *,
    idempotency_key: str,
    project: str | None = None,
) -> dict[str, Any]:
    prior = _find_evidence_by_key(evidence, program_id, idempotency_key)
    source_ids = list(payload.source_ids or [])
    if payload.source is not None:
        source_key = payload.source.idempotency_key or f"src:{idempotency_key}"[:128]
        try:
            source = evidence.create_source(
                program_id,
                origin_kind=payload.source.origin_kind,
                canonical_key=payload.source.canonical_key,
                idempotency_key=source_key,
                uri=payload.source.uri,
                doi=payload.source.doi,
                created_by={"actor_type": "operator", "actor_id": "operator.local"},
            )
        except ProgramError as exc:
            raise _program_error(exc) from exc
        source_ids.append(str(source["source_id"]))
    content_ref = payload.content_ref
    if content_ref is None and payload.statement:
        content_ref = {"storage": "inline", "inline_text": payload.statement}
    try:
        row = evidence.create_evidence(
            program_id,
            kind=payload.kind,
            role_class=payload.role_class,
            idempotency_key=idempotency_key,
            source_ids=source_ids,
            spans=payload.spans,
            content_ref=content_ref,
            polarity_default=payload.polarity_default,
            statement=payload.statement,
            created_by={"actor_type": "operator", "actor_id": "operator.local"},
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    body = {
        "program_id": program_id,
        "evidence": row,
        "replayed": prior is not None,
    }
    if project is not None:
        body["project"] = project
    return body


def _verify(
    application: Any,
    name: str,
    program_id: str,
    claim_id: str,
    raw: object,
    *,
    idempotency_key: str | None,
    requested_by: dict[str, str],
) -> dict[str, Any]:
    payload = _model(VerifyBody, raw if raw is not None else {})
    key = _merge_key(payload.idempotency_key, idempotency_key)
    mode = _verification_mode(payload)
    mechanisms = _mechanisms(payload)
    if payload.seat_id is not None and _SEAT.fullmatch(payload.seat_id) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["seat_id"])
    if payload.claim_version_id is not None:
        _require_version_id(payload.claim_version_id)

    programs = application.program_store(name)
    claims = application.claim_store(name)
    _load_claim(claims, program_id, claim_id)
    try:
        tasks = programs.list_tasks(program_id, include_archived=True)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    prior = _find_verification_task(tasks, claim_id, key)
    if prior is not None and _verification_conflict(prior, payload, mode, mechanisms):
        raise ApiError(
            409,
            "idempotency_conflict",
            "idempotency key already bound to a different verification request",
            fields=["idempotency_key"],
        )
    claim_row = _load_claim(claims, program_id, claim_id)
    if (
        prior is None
        and claim_row.get("status") == "Verification pending"
        and claim_row.get("active_verification_task_id")
    ):
        raise ApiError(
            409,
            "verification_already_pending",
            "claim already has an active verification task",
            fields=["active_verification_task_id"],
        )

    service = application.verification_task_service(name)
    try:
        created = service.request_verification(
            program_id,
            claim_id,
            claim_version_id=payload.claim_version_id,
            verification_mode=mode or "support_check",
            allowed_evidence_source_ids=payload.allowed_evidence_source_ids,
            allowed_mechanism_ids=mechanisms,
            requested_by=requested_by,
            idempotency_key=key,
            seat_id=payload.seat_id,
            create_attempt=False,
            correlation_id=payload.correlation_id,
            instructions=payload.instructions,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc

    task = created["verification_task"]
    task_id = str(task["task_id"])
    attempt = _queued_or_latest_attempt(service, program_id, task_id)
    if attempt is None:
        try:
            attempt = service.bind_attempt(program_id, task_id, seat_id=payload.seat_id)
        except ProgramError as exc:
            raise _program_error(exc) from exc
    if payload.start and isinstance(attempt, dict) and attempt.get("status") == "queued":
        attempt = _start_attempt(application, name, program_id, task_id, str(attempt["attempt_id"]))

    claim = created.get("claim") or _load_claim(claims, program_id, claim_id)
    return {
        "project": name,
        "program_id": program_id,
        "claim_id": claim_id,
        "claim": claim,
        "verification_task": task,
        "attempt": _attempt_summary(attempt) if isinstance(attempt, dict) else None,
        "replayed": prior is not None,
    }


def _verification_view(
    application: Any,
    claims: Any,
    name: str,
    program_id: str,
    claim_id: str,
) -> dict[str, Any]:
    claim = _load_claim(claims, program_id, claim_id)
    programs = application.program_store(name)
    try:
        tasks = programs.list_tasks(program_id, include_archived=True)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    task, active = select_verification_task(tasks, claim)
    verification = None
    independence_assessments: list[dict[str, Any]] = []
    if task is not None:
        service = application.verification_task_service(name)
        attempts = _attempt_rows(service, program_id, str(task["task_id"]))
        verification = {
            "task": task,
            "active": active,
            "attempts": [_attempt_summary(row) for row in attempts],
            "results": _result_summaries(application, name, claim_id),
        }
        store = application.independence_assessment_store(name)
        for row in attempts:
            attempt_id = row.get("attempt_id")
            if not isinstance(attempt_id, str):
                continue
            try:
                for assessment in store.list_for_attempt(attempt_id):
                    independence_assessments.append(_independence_public(assessment))
            except ProgramError:
                continue
    return {
        "project": name,
        "program_id": program_id,
        "claim_id": claim_id,
        "claim": claim,
        "verification": verification,
        "independence_assessments": independence_assessments,
    }


def _attest(
    application: Any,
    claims: Any,
    name: str,
    program_id: str,
    claim_id: str,
    raw: object,
) -> dict[str, Any]:
    payload = _model(AttestBody, raw)
    identity = resolve_server_operator_identity(application)
    if identity is None:
        raise ApiError(
            409,
            "attest_operator_identity_unavailable",
            "server operator identity is not configured",
            fields=["operator"],
        )
    if identity["actor_kind"] != "operator":
        raise ApiError(
            409,
            "architect_verified_forbidden",
            "architect cannot attest or mark Verified",
            fields=["actor"],
        )
    claim = _load_claim(claims, program_id, claim_id)
    if payload.expect_entity_version is not None:
        current = claim.get("entity_version")
        if not isinstance(current, int) or current != payload.expect_entity_version:
            raise ApiError(
                409,
                "concurrent_modification",
                "entity_version conflict",
                fields=["expect_entity_version"],
            )
    version_id = payload.claim_version_id or claim.get("head_version_id")
    if not isinstance(version_id, str):
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["claim_version_id"])
    _require_version_id(version_id)
    decisions = application.verification_decision_service(name)
    attestation = {
        "mechanism_id": "human_attestation",
        "statement": payload.statement,
        "operator_id": identity["id"],
        "actor_kind": "operator",
    }
    try:
        decision = decisions.apply(
            claim_id=claim_id,
            claim_version_id=version_id,
            result_ids=list(payload.result_ids),
            attestation=attestation,
        )
    except ProgramError as exc:
        raise _program_error(exc) from exc
    refreshed = _load_claim(claims, program_id, claim_id)
    return {
        "project": name,
        "program_id": program_id,
        "claim_id": claim_id,
        "claim": refreshed,
        "decision": decision,
    }


def _start_attempt(
    application: Any,
    name: str,
    program_id: str,
    task_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    from api.attempts import _adapter, _attempt_store, _start_existing

    attempts = _attempt_store(application, name)
    adapter = _adapter(application, name, attempts)
    return _start_existing(
        application,
        name,
        attempts,
        adapter,
        program_id,
        task_id,
        attempt_id,
        problem=None,
        execution=None,
    )


def _require_architect_enabled(application: Any, name: str, program_id: str) -> None:
    from api.architect import _architect_store

    store = _architect_store(application, name)
    try:
        session = store.get_session(program_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    if not isinstance(session, dict) or not session.get("enabled"):
        raise ApiError(
            409,
            "architect_not_enabled",
            "architect is not enabled",
            fields=["program_id"],
        )


def _load_claim(claims: Any, program_id: str, claim_id: str) -> dict[str, Any]:
    try:
        claim = claims.get_claim(claim_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    if claim.get("program_id") != program_id:
        raise ApiError(404, "unknown_claim", "claim was not found", fields=["claim_id"])
    return claim


def _find_claim_by_key(claims: Any, program_id: str, key: str) -> dict[str, Any] | None:
    cursor = None
    while True:
        try:
            page = claims.list_claims(program_id, limit=500, cursor=cursor)
        except ProgramError as exc:
            raise _program_error(exc) from exc
        for row in page.get("claims") or []:
            if row.get("idempotency_key") == key:
                return row
        cursor = page.get("next_cursor")
        if not cursor:
            return None


def _find_evidence_by_key(evidence: Any, program_id: str, key: str) -> dict[str, Any] | None:
    try:
        rows = evidence.list_evidence(program_id, limit=500)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    for row in rows:
        if row.get("idempotency_key") == key:
            return row
    return None


def _find_verification_task(
    tasks: list[dict[str, Any]],
    claim_id: str,
    key: str,
) -> dict[str, Any] | None:
    for task in tasks:
        if not is_verification_task(task):
            continue
        meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        if meta.get("claim_id") == claim_id and meta.get("idempotency_key") == key:
            return task
    return None


def _verification_conflict(
    prior: dict[str, Any],
    payload: VerifyBody,
    mode: str | None,
    mechanisms: list[str] | None,
) -> bool:
    meta = prior.get("metadata") if isinstance(prior.get("metadata"), dict) else {}
    if payload.claim_version_id and payload.claim_version_id != meta.get("claim_version_id"):
        return True
    if mode and mode != meta.get("verification_mode"):
        return True
    if payload.seat_id and payload.seat_id != prior.get("seat_id"):
        return True
    if payload.allowed_evidence_source_ids is not None:
        stored = list(meta.get("allowed_evidence_source_ids") or [])
        if list(payload.allowed_evidence_source_ids) != stored:
            return True
    if mechanisms is not None and list(mechanisms) != list(meta.get("allowed_mechanism_ids") or []):
        return True
    return False


def _verification_mode(payload: VerifyBody) -> str | None:
    mode = payload.verification_mode or payload.mode
    if payload.mode and payload.verification_mode and payload.mode != payload.verification_mode:
        raise ApiError(
            400,
            "invalid_request",
            "the request is invalid",
            fields=["mode", "verification_mode"],
        )
    if mode is not None and mode not in VERIFICATION_MODES:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["mode"])
    return mode


def _mechanisms(payload: VerifyBody) -> list[str] | None:
    chosen: list[str] | None = None
    if payload.allowed_mechanism_ids is not None:
        chosen = list(payload.allowed_mechanism_ids)
    if payload.mechanism_hint:
        if payload.mechanism_hint not in _KNOWN_MECHANISMS:
            raise ApiError(
                400,
                "invalid_request",
                "the request is invalid",
                fields=["mechanism_hint"],
            )
        hinted = [payload.mechanism_hint]
        if chosen is not None and chosen != hinted:
            raise ApiError(
                400,
                "invalid_request",
                "the request is invalid",
                fields=["mechanism_hint", "allowed_mechanism_ids"],
            )
        chosen = hinted
    if chosen is not None:
        if not chosen or any(item not in _KNOWN_MECHANISMS for item in chosen):
            raise ApiError(
                400,
                "invalid_request",
                "the request is invalid",
                fields=["allowed_mechanism_ids"],
            )
    return chosen


def _queued_or_latest_attempt(service: Any, program_id: str, task_id: str) -> dict[str, Any] | None:
    rows = _attempt_rows(service, program_id, task_id)
    queued = [row for row in rows if row.get("status") == "queued"]
    if queued:
        return queued[-1]
    return rows[-1] if rows else None


def _attempt_rows(service: Any, program_id: str, task_id: str) -> list[dict[str, Any]]:
    try:
        return list(service.attempts.list_attempts(program_id, task_id))
    except ProgramError as exc:
        raise _program_error(exc) from exc


def _attempt_summary(attempt: dict[str, Any]) -> dict[str, Any]:
    return {
        "attempt_id": attempt.get("attempt_id"),
        "task_id": attempt.get("task_id"),
        "status": attempt.get("status"),
        "run_id": attempt.get("run_id"),
        "seat_id": attempt.get("seat_id"),
    }


def _result_summaries(application: Any, name: str, claim_id: str) -> list[dict[str, Any]]:
    store = application.verification_result_store(name)
    try:
        rows = store.list_for_claim(claim_id)
    except ProgramError as exc:
        raise _program_error(exc) from exc
    summaries = []
    for row in rows:
        summaries.append(
            {
                "verification_result_id": row.get("verification_result_id"),
                "claim_id": row.get("claim_id"),
                "claim_version_id": row.get("claim_version_id"),
                "finding": row.get("finding"),
                "mechanism_id": row.get("mechanism_id"),
                "verification_attempt_id": row.get("verification_attempt_id"),
                "created_at": row.get("created_at"),
            }
        )
    return summaries


def _independence_public(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "independence_assessment_id": row.get("independence_assessment_id"),
        "overall": row.get("overall"),
        "verification_attempt_id": row.get("verification_attempt_id"),
        "verification_result_id": row.get("verification_result_id"),
        "policy_id": row.get("policy_id"),
        "policy_version": row.get("policy_version"),
        "honesty_mechanism": row.get("honesty_mechanism"),
        "assessed_at": row.get("assessed_at"),
    }


def _independence_summaries(
    application: Any,
    name: str,
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Resolved assessments for independence events on this claim (read-only)."""
    store = application.independence_assessment_store(name)
    seen: set[str] = set()
    summaries: list[dict[str, Any]] = []
    for event in events:
        if event.get("event_type") != "verification_independence_assessed":
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        assessment_id = payload.get("assessment_id")
        if not isinstance(assessment_id, str) or assessment_id in seen:
            continue
        seen.add(assessment_id)
        try:
            row = store.get_assessment(assessment_id)
        except ProgramError:
            summaries.append(
                {
                    "independence_assessment_id": assessment_id,
                    "overall": payload.get("overall"),
                    "verification_attempt_id": event.get("attempt_id") or payload.get("verification_attempt_id"),
                    "assessed_at": payload.get("assessed_at"),
                }
            )
            continue
        summaries.append(_independence_public(row))
    return summaries


def _decision_summaries(
    application: Any,
    name: str,
    claim: dict[str, Any],
    events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    ids: list[str] = []
    last = claim.get("last_decision_id")
    if isinstance(last, str) and last:
        ids.append(last)
    for event in events:
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        decision_id = payload.get("decision_id")
        if isinstance(decision_id, str) and decision_id not in ids:
            ids.append(decision_id)
    if not ids:
        return []
    service = application.verification_decision_service(name)
    summaries = []
    for decision_id in ids:
        try:
            row = service.get_decision(decision_id)
        except ProgramError:
            continue
        summaries.append(
            {
                "verification_decision_id": row.get("verification_decision_id"),
                "decision_id": row.get("verification_decision_id"),
                "claim_id": row.get("claim_id"),
                "claim_version_id": row.get("claim_version_id"),
                "from_status": row.get("from_status"),
                "to_status": row.get("to_status"),
                "outcome": row.get("to_status"),
                "actor": row.get("actor"),
                "created_at": row.get("created_at"),
            }
        )
    return summaries


def _polarity(polarity: str | None, role: str | None) -> str:
    chosen = polarity
    if role is not None:
        mapped = _ROLE_TO_POLARITY.get(role)
        if mapped is None:
            raise ApiError(400, "invalid_request", "the request is invalid", fields=["role"])
        if chosen is not None and chosen != mapped:
            raise ApiError(
                400,
                "invalid_request",
                "the request is invalid",
                fields=["polarity", "role"],
            )
        chosen = mapped
    if chosen is None:
        chosen = "supports"
    if chosen not in _ROLE_TO_POLARITY.values() and chosen not in {"supports", "contradicts", "unresolved", "cited_only"}:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["polarity"])
    return chosen


def _operator_actor() -> dict[str, Any]:
    return {
        "actor_kind": "operator",
        "seat_id": None,
        "task_id": None,
        "attempt_id": None,
        "run_id": None,
    }


def _merge_key(body_key: str | None, header_key: str | None) -> str:
    if body_key and header_key and body_key != header_key:
        raise ApiError(
            400,
            "invalid_request",
            "the request is invalid",
            fields=["idempotency_key"],
        )
    key = body_key or header_key
    if not key:
        raise ApiError(
            400,
            "idempotency_key_required",
            "idempotency_key is required",
            fields=["idempotency_key"],
        )
    return key


def _parse_limit(raw: str | None) -> int:
    if raw is None or raw == "":
        return 100
    if not raw.isdigit():
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["limit"])
    value = int(raw)
    if value < 1 or value > 500:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["limit"])
    return value


def _parse_history_cursor(raw: str | None) -> int:
    if raw is None or raw == "":
        return 0
    if not raw.isdigit():
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["cursor"])
    return int(raw)


def _validate_scope(name: str, program_id: str) -> None:
    if _NAME.fullmatch(name) is None:
        raise ApiError(400, "invalid_request", "the request is invalid", fields=["project"])
    if _PROG.fullmatch(program_id) is None:
        raise ApiError(400, "invalid_program_id", "program id is invalid", fields=["program_id"])


def _require_claim_id(claim_id: str) -> None:
    if _CLAIM.fullmatch(claim_id) is None:
        raise ApiError(400, "invalid_claim_id", "claim id is invalid", fields=["claim_id"])


def _require_version_id(version_id: str) -> None:
    if _CVER.fullmatch(version_id) is None:
        raise ApiError(
            400,
            "invalid_claim_version_id",
            "claim version id is invalid",
            fields=["claim_version_id"],
        )


def _require_evidence_id(evidence_id: str) -> None:
    if _EVID.fullmatch(evidence_id) is None:
        raise ApiError(400, "invalid_evidence_id", "evidence id is invalid", fields=["evidence_id"])


def _architect_claim_page(
    claims: Any,
    name: str,
    program_id: str,
    *,
    status: str | None,
    cursor: str | None,
    limit: str | None,
) -> dict[str, Any]:
    """List claims for synthesis: contested first, then creation order."""
    rows: list[dict[str, Any]] = []
    scan: str | None = None
    while True:
        try:
            page = claims.list_claims(program_id, status=status, limit=500, cursor=scan)
        except ProgramError as exc:
            raise _program_error(exc) from exc
        rows.extend(page.get("claims") or [])
        scan = page.get("next_cursor")
        if not scan:
            break
    rows.sort(
        key=lambda row: (
            _ARCHITECT_SORT.get(str(row.get("status")), 9),
            str(row.get("created_at") or ""),
            str(row.get("claim_id") or ""),
        )
    )
    parsed = _parse_limit(limit)
    start = 0
    if cursor:
        for index, row in enumerate(rows):
            if row.get("claim_id") == cursor:
                start = index + 1
                break
    selected = rows[start : start + parsed]
    next_cursor = (
        selected[-1]["claim_id"] if selected and start + parsed < len(rows) else None
    )
    return {
        "project": name,
        "program_id": program_id,
        "claims": selected,
        "next_cursor": next_cursor,
        "read_only": True,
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


def _program_error(exc: ProgramError) -> ApiError:
    code = exc.code
    if code == "claim_not_found":
        code = "unknown_claim"
    elif code == "evidence_not_found":
        code = "unknown_evidence"
    if code in {
        "unknown_claim",
        "unknown_evidence",
        "unknown_program",
        "unknown_task",
        "unknown_attempt",
        "unknown_seat",
        "unknown_plan",
        "claim_version_not_found",
        "program_mismatch",
    }:
        return ApiError(404, code, str(exc), fields=exc.fields or None)
    if code in {
        "idempotency_conflict",
        "concurrent_modification",
        "invalid_status_transition",
        "verification_already_pending",
        "program_archived",
        "verified_forbidden",
        "architect_verified_forbidden",
        "architect_not_enabled",
        "architect_not_active",
        "architect_terminated",
        "architect_already_exists",
        "capacity",
        "active_attempt_exists",
        "attempt_cap_exceeded",
        "seat_active_attempt_exists",
        "program_concurrency_exceeded",
        "seat_cap_exceeded",
        "isolation_violation",
        "isolation_unsafe",
        "program_not_active",
        "evidence_invalidated",
        "verification_incomplete",
        "independence_not_passed",
        "not_archived",
    }:
        return ApiError(409, code, str(exc), fields=exc.fields or None)
    return ApiError(400, code, str(exc), fields=exc.fields or None)
