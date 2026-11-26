"""Evidence + EvidenceSource + ClaimEvidenceLink + Provenance (F4-2).

Mutations hold ``ProgramStore._lock``, use ``json_io`` atomic writes + outbox,
and validate claim targets via the Claim lookup interface (real ClaimStore in
production; test double allowed only at the constructor boundary).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any, Protocol

from programs.events import ProgramEventStore
from programs.json_io import (
    bump_entity_version,
    draft_pending_event,
    mutate_with_outbox,
    read_json_object,
    recover_pending_if_needed,
    require_entity_version,
)
from programs.store import ProgramError, ProgramStore

_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_ESRC = re.compile(r"^esrc-[a-z0-9]{8,32}\Z")
_CEL = re.compile(r"^cel-[a-z0-9]{8,32}\Z")
_PROV = re.compile(r"^prov-[a-z0-9]{8,32}\Z")
_ESPAN = re.compile(r"^espan-[a-z0-9]{8,32}\Z")
_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

EVIDENCE_KIND_DOC = "evidence"
SOURCE_KIND_DOC = "evidence_source"
LINK_KIND_DOC = "claim_evidence_link"
PROVENANCE_KIND_DOC = "provenance_record"
SCHEMA_VERSION = 1

EVIDENCE_KINDS = frozenset(
    {
        "passage_quote",
        "document_metadata",
        "metric_table",
        "code_digest",
        "log_span",
        "connector_hit",
        "operator_upload",
        "derived_finding",
    }
)
ROLE_CLASSES = frozenset({"original", "derived"})
POLARITIES = frozenset({"supports", "contradicts", "unresolved", "cited_only"})
ORIGIN_KINDS = frozenset(
    {"uri", "doi", "arxiv", "artifact", "run_retrieval", "operator_blob", "log"}
)
PROVENANCE_ACTIONS = frozenset(
    {
        "retrieved",
        "uploaded",
        "linked",
        "snapshot_captured",
        "accessibility_changed",
        "superseded",
        "flagged",
        "invalidated",
    }
)
ACTOR_TYPES = frozenset({"attempt", "operator", "system", "architect"})

_INLINE_MAX = 32_768
_IDEM_MAX = 512


class ClaimLookup(Protocol):
    def require_claim_version_unlocked(
        self,
        program_id: str,
        claim_id: str,
        claim_version_id: str,
        *,
        expect_entity_version: int | None = None,
    ) -> dict[str, Any]: ...

    def refresh_evidence_ids_cache_unlocked(
        self, claim_id: str, evidence_ids: list[str]
    ) -> dict[str, Any]: ...


class EvidenceStore:
    """Evidence ledger under a workspace ProgramStore lock."""

    def __init__(
        self,
        workspace_root: Path | ProgramStore,
        *,
        claim_lookup: ClaimLookup | None = None,
    ) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.root = self.programs.root / "evidence"
        self.claims_root = self.programs.root / "claims"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self._claim_lookup = claim_lookup

    def bind_claim_lookup(self, claim_lookup: ClaimLookup) -> None:
        self._claim_lookup = claim_lookup


    def create_source(
        self,
        program_id: str,
        *,
        origin_kind: str,
        canonical_key: str,
        idempotency_key: str,
        uri: str | None = None,
        doi: str | None = None,
        arxiv_id: str | None = None,
        artifact_id: str | None = None,
        snapshot: dict[str, Any] | None = None,
        connector_id: str | None = None,
        created_by: dict[str, Any] | None = None,
        identity_keys: list[str] | None = None,
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        if origin_kind not in ORIGIN_KINDS:
            raise ProgramError(
                "unsupported_source", "origin_kind is not recognised", fields=["origin_kind"]
            )
        key = _require_text(idempotency_key, "idempotency_key", max_len=_IDEM_MAX)
        canonical = _require_text(canonical_key, "canonical_key", max_len=1_024)
        actor = _normalise_actor(created_by)
        snap = _normalise_snapshot(snapshot)
        identities = identity_keys or [canonical]

        with self.programs._lock:
            self.programs._read_program(program_id)
            existing = self._lookup_idem_unlocked(program_id, "source", key)
            if existing is not None:
                body = self._read_source_unlocked(program_id, existing)
                if body.get("canonical_key") != canonical or (
                    snap and (body.get("snapshot") or {}).get("digest") != snap.get("digest")
                ):
                    raise ProgramError(
                        "idempotency_conflict",
                        "source idempotency key bound to different body",
                        fields=["idempotency_key"],
                    )
                return dict(body)

            source_id = f"esrc-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "schema_version": SCHEMA_VERSION,
                "kind_doc": SOURCE_KIND_DOC,
                "source_id": source_id,
                "program_id": program_id,
                "origin_kind": origin_kind,
                "canonical_key": canonical,
                "uri": uri,
                "doi": doi,
                "arxiv_id": arxiv_id,
                "artifact_id": artifact_id,
                "run_retrieval_id": None,
                "snapshot": snap,
                "live": {
                    "uri": uri,
                    "last_checked_at": None,
                    "last_status": "unchecked",
                    "etag": None,
                    "last_modified": None,
                },
                "locator_defaults": {"page": None, "span_hint": None},
                "retrieved_at": now,
                "connector_id": connector_id,
                "licence": {
                    "spdx_id": None,
                    "publisher_statement": None,
                    "redistributable": None,
                },
                "identity_keys": list(identities),
                "mirror_of_source_id": None,
                "accessibility": "available",
                "staleness_class": "current",
                "idempotency_key": key,
                "created_at": now,
                "created_by": actor,
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            pending = [
                draft_pending_event(
                    event_type="evidence_source_recorded",
                    program_id=program_id,
                    payload={
                        "source_id": source_id,
                        "canonical_key": canonical,
                        "snapshot_digest": (snap or {}).get("digest"),
                        "entity_version": 1,
                        "correlation_id": key,
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._source_path(program_id, source_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            self._index_idem_unlocked(program_id, "source", key, source_id)
            self._index_canonical_unlocked(program_id, canonical, source_id)
            return dict(body)

    def get_source(self, program_id: str, source_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return dict(self._recover_source_unlocked(program_id, source_id))


    def create_evidence(
        self,
        program_id: str,
        *,
        kind: str,
        role_class: str,
        idempotency_key: str,
        source_ids: list[str] | None = None,
        primary_source_id: str | None = None,
        spans: list[dict[str, Any]] | None = None,
        content_ref: dict[str, Any] | None = None,
        polarity_default: str = "supports",
        statement: str | None = None,
        derived_from_evidence_ids: list[str] | None = None,
        produced_by: dict[str, Any] | None = None,
        created_by: dict[str, Any] | None = None,
        content_media_type: str = "text/plain",
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        if kind not in EVIDENCE_KINDS:
            raise ProgramError("invalid_request", "evidence kind is invalid", fields=["kind"])
        if role_class not in ROLE_CLASSES:
            raise ProgramError("invalid_request", "role_class is invalid", fields=["role_class"])
        if kind == "derived_finding" and role_class != "derived":
            raise ProgramError(
                "role_class_promotion_forbidden",
                "derived_finding implies role_class derived",
                fields=["role_class"],
            )
        if polarity_default not in POLARITIES:
            raise ProgramError(
                "invalid_request", "polarity_default is invalid", fields=["polarity_default"]
            )
        key = _require_text(idempotency_key, "idempotency_key", max_len=_IDEM_MAX)
        src_ids = list(source_ids or [])
        for sid in src_ids:
            if _ESRC.fullmatch(sid) is None:
                raise ProgramError(
                    "evidence_not_found", "source_id is invalid", fields=["source_ids"]
                )
        derived_ids = list(derived_from_evidence_ids or [])
        actor = _normalise_actor(created_by)
        produced = _normalise_produced_by(produced_by)
        span_rows = _normalise_spans(spans, source_ids=src_ids)
        cref = _normalise_content_ref(content_ref)
        content_digest = _evidence_content_digest(span_rows, cref)
        if cref.get("digest") and cref["digest"] != content_digest and cref.get("storage") == "inline":
            cref["digest"] = content_digest

        security_flags: list[str] = []
        if role_class == "derived" and not derived_ids:
            security_flags.append("ungrounded_derived")

        with self.programs._lock:
            self.programs._read_program(program_id)
            existing = self._lookup_idem_unlocked(program_id, "evidence", key)
            if existing is not None:
                body = self._read_evidence_unlocked(program_id, existing)
                if body.get("content_digest") != content_digest or body.get("role_class") != role_class:
                    raise ProgramError(
                        "idempotency_conflict",
                        "evidence idempotency key bound to different body",
                        fields=["idempotency_key"],
                    )
                return dict(body)

            for sid in src_ids:
                self._read_source_unlocked(program_id, sid)
            if primary_source_id:
                if primary_source_id not in src_ids:
                    raise ProgramError(
                        "invalid_request",
                        "primary_source_id must be in source_ids",
                        fields=["primary_source_id"],
                    )
            elif src_ids:
                primary_source_id = src_ids[0]

            # F4 §13 / M6: same content_digest + primary canonical_key → reuse.
            if primary_source_id:
                primary_ck = self._read_source_unlocked(
                    program_id, primary_source_id
                ).get("canonical_key")
                reused = self._find_by_digest_and_canonical_unlocked(
                    program_id, content_digest, str(primary_ck or "")
                )
                if reused is not None:
                    if reused.get("role_class") != role_class:
                        raise ProgramError(
                            "idempotency_conflict",
                            "digest reuse conflicts with role_class",
                            fields=["role_class"],
                        )
                    self._index_idem_unlocked(
                        program_id, "evidence", key, reused["evidence_id"]
                    )
                    return dict(reused)

            for did in derived_ids:
                self._read_evidence_unlocked(program_id, did)
            if derived_ids:
                self._assert_no_cycle_unlocked(program_id, None, derived_ids)

            evidence_id = f"evid-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "schema_version": SCHEMA_VERSION,
                "kind_doc": EVIDENCE_KIND_DOC,
                "evidence_id": evidence_id,
                "program_id": program_id,
                "kind": kind,
                "role_class": role_class,
                "polarity_default": polarity_default,
                "statement": statement,
                "content_digest": content_digest,
                "content_media_type": content_media_type,
                "content_ref": cref,
                "source_ids": src_ids,
                "primary_source_id": primary_source_id,
                "spans": span_rows,
                "derived_from_evidence_ids": derived_ids,
                "accessibility": "available",
                "freshness": {
                    "retrieved_at": now,
                    "source_revision_key": None,
                    "staleness_class": "current",
                },
                "licence": {"spdx_id": None, "note": None, "redistributable": None},
                "produced_by": produced,
                "idempotency_key": key,
                "created_at": now,
                "created_by": actor,
                "superseded_by": None,
                "invalidated": False,
                "invalidation": None,
                "security_flags": security_flags,
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            pending = [
                draft_pending_event(
                    event_type="evidence_created",
                    program_id=program_id,
                    attempt_id=produced.get("attempt_id"),
                    payload={
                        "evidence_id": evidence_id,
                        "content_digest": content_digest,
                        "source_ids": src_ids,
                        "kind": kind,
                        "role_class": role_class,
                        "entity_version": 1,
                        "correlation_id": key,
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._evidence_path(program_id, evidence_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            # Provenance create record
            self._append_provenance_unlocked(
                program_id,
                evidence_id=evidence_id,
                source_id=primary_source_id,
                action="retrieved" if originish(src_ids) else "uploaded",
                actor=actor,
                method="evidence_create",
                payload_digest=content_digest,
                idempotency_key=f"prov_create:{evidence_id}",
            )
            self._index_idem_unlocked(program_id, "evidence", key, evidence_id)
            self._index_digest_unlocked(program_id, content_digest, evidence_id)
            return dict(body)

    def get_evidence(self, program_id: str, evidence_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return dict(self._recover_evidence_unlocked(program_id, evidence_id))

    def list_evidence(self, program_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        _require_program_id(program_id)
        with self.programs._lock:
            self.programs._read_program(program_id)
            root = self._program_evidence_root(program_id)
            rows: list[dict[str, Any]] = []
            if not root.is_dir():
                return []
            for path in sorted(root.glob("evid-*.json")):
                try:
                    data = read_json_object(path, corrupt_code="corrupt_evidence")
                except ProgramError:
                    continue
                if data.get("kind_doc") != EVIDENCE_KIND_DOC:
                    continue
                rows.append(dict(self._recover_evidence_unlocked(program_id, str(data["evidence_id"]))))
                if len(rows) >= limit:
                    break
            return rows

    def promote_role_class(self, program_id: str, evidence_id: str, role_class: str) -> None:
        """Always forbidden for derived → original (and any in-place role flip)."""
        raise ProgramError(
            "role_class_promotion_forbidden",
            "role_class cannot be changed in place; create a new Evidence row",
            fields=["role_class"],
        )

    def invalidate_evidence(
        self,
        program_id: str,
        evidence_id: str,
        *,
        reason_code: str,
        note: str | None = None,
        actor_type: str = "operator",
        expect_entity_version: int | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._recover_evidence_unlocked(program_id, evidence_id)
            require_entity_version(body, expect_entity_version)
            bump_entity_version(body)
            body["invalidated"] = True
            body["invalidation"] = {
                "at": _now(),
                "reason_code": reason_code,
                "note": note,
                "actor_type": actor_type,
            }
            pending = [
                draft_pending_event(
                    event_type="evidence_invalidated",
                    program_id=program_id,
                    payload={
                        "evidence_id": evidence_id,
                        "reason_code": reason_code,
                        "entity_version": body["entity_version"],
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._evidence_path(program_id, evidence_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            self._append_provenance_unlocked(
                program_id,
                evidence_id=evidence_id,
                source_id=body.get("primary_source_id"),
                action="invalidated",
                actor={"actor_type": actor_type, "actor_id": None},
                method="invalidate",
                payload_digest=body.get("content_digest"),
                idempotency_key=f"prov_invalidate:{evidence_id}:{reason_code}",
            )
            return dict(body)


    def link_evidence(
        self,
        program_id: str,
        *,
        claim_id: str,
        claim_version_id: str,
        evidence_id: str,
        polarity: str,
        idempotency_key: str | None = None,
        span_ids: list[str] | None = None,
        attached_by: dict[str, Any] | None = None,
        auto_local_support: bool = True,
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        if polarity not in POLARITIES:
            raise ProgramError("invalid_request", "polarity is invalid", fields=["polarity"])
        key = idempotency_key or f"evidence_link:{claim_version_id}:{evidence_id}:{polarity}"
        key = _require_text(key, "idempotency_key", max_len=_IDEM_MAX)
        actor = _normalise_link_actor(attached_by)

        with self.programs._lock:
            self.programs._read_program(program_id)
            if self._claim_lookup is None:
                raise ProgramError(
                    "invalid_request",
                    "claim_lookup is required to link evidence",
                    fields=["claim_lookup"],
                )
            self._claim_lookup.require_claim_version_unlocked(
                program_id, claim_id, claim_version_id
            )
            evidence = self._recover_evidence_unlocked(program_id, evidence_id)
            if evidence.get("program_id") != program_id:
                raise ProgramError(
                    "program_mismatch",
                    "evidence does not belong to program",
                    fields=["program_id"],
                )
            if evidence.get("invalidated") and polarity == "supports":
                raise ProgramError(
                    "evidence_invalidated",
                    "invalidated evidence cannot be attached as supports",
                    fields=["evidence_id"],
                )
            if evidence.get("role_class") == "derived" and polarity == "supports":
                # Allowed for local Supported under citation mechanisms rules are
                # stricter for Verified (F4-3). F4-2 still records the link.
                pass

            existing = self._lookup_idem_unlocked(program_id, "link", key)
            if existing is not None:
                return dict(self._read_link_unlocked(program_id, existing))

            evid_span_ids = {
                str(s.get("span_id"))
                for s in (evidence.get("spans") or [])
                if isinstance(s, dict)
            }
            chosen = list(span_ids or [])
            for sid in chosen:
                if sid not in evid_span_ids:
                    raise ProgramError(
                        "invalid_request",
                        "span_id not on evidence",
                        fields=["span_ids"],
                    )

            link_id = f"cel-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "schema_version": SCHEMA_VERSION,
                "kind_doc": LINK_KIND_DOC,
                "link_id": link_id,
                "program_id": program_id,
                "claim_id": claim_id,
                "claim_version_id": claim_version_id,
                "evidence_id": evidence_id,
                "polarity": polarity,
                "span_ids": chosen,
                "attached_by": actor,
                "attached_at": now,
                "idempotency_key": key,
                "verification_task_ids": [],
                "active": True,
                "inactive_reason": None,
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            pending = [
                draft_pending_event(
                    event_type="evidence_linked",
                    program_id=program_id,
                    attempt_id=actor.get("attempt_id"),
                    payload={
                        "link_id": link_id,
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "evidence_id": evidence_id,
                        "polarity": polarity,
                        "entity_version": 1,
                        "correlation_id": key,
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._link_path(program_id, link_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            self._index_idem_unlocked(program_id, "link", key, link_id)
            self._update_claim_index_unlocked(program_id, claim_id, link_id, evidence_id)
            # Refresh Claim evidence_ids cache (links remain SoT).
            evidence_ids = self._evidence_ids_for_claim_unlocked(program_id, claim_id)
            self._claim_lookup.refresh_evidence_ids_cache_unlocked(claim_id, evidence_ids)

            if (
                auto_local_support
                and polarity == "supports"
                and hasattr(self._claim_lookup, "transition_local_support")
            ):
                # Best-effort local support; ignore if already Supported / wrong state.
                try:
                    # transition_local_support acquires lock — deadlock if nested.
                    # Use unlocked path if available; else skip auto (caller may call).
                    transition = getattr(self._claim_lookup, "transition_local_support_unlocked", None)
                    if callable(transition):
                        transition(
                            claim_id,
                            supporting_link_ids=[link_id],
                            actor={
                                "actor_kind": "system",
                                "seat_id": None,
                                "task_id": None,
                                "attempt_id": actor.get("attempt_id"),
                                "run_id": None,
                            },
                        )
                except ProgramError:
                    pass

            self._append_provenance_unlocked(
                program_id,
                evidence_id=evidence_id,
                source_id=evidence.get("primary_source_id"),
                action="linked",
                actor=actor,
                method="evidence_link",
                payload_digest=evidence.get("content_digest"),
                idempotency_key=f"prov_link:{link_id}",
            )
            return dict(body)

    def unlink_evidence(
        self,
        program_id: str,
        link_id: str,
        *,
        reason: str | None = None,
        expect_entity_version: int | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._read_link_unlocked(program_id, link_id)
            body = recover_pending_if_needed(
                path=self._link_path(program_id, link_id),
                body=body,
                events_store=self.events,
                program_id=program_id,
            )
            require_entity_version(body, expect_entity_version)
            if body.get("active") is False:
                return dict(body)
            bump_entity_version(body)
            body["active"] = False
            body["inactive_reason"] = reason
            pending = [
                draft_pending_event(
                    event_type="evidence_unlinked",
                    program_id=program_id,
                    payload={
                        "link_id": link_id,
                        "reason": reason,
                        "claim_id": body.get("claim_id"),
                        "evidence_id": body.get("evidence_id"),
                        "entity_version": body["entity_version"],
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._link_path(program_id, link_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            claim_id = body.get("claim_id")
            if isinstance(claim_id, str) and claim_id:
                rebuild = getattr(
                    self._claim_lookup, "rebuild_evidence_ids_cache_from_links_unlocked", None
                )
                if callable(rebuild):
                    rebuild(claim_id)
                else:
                    evidence_ids = self._evidence_ids_for_claim_unlocked(program_id, claim_id)
                    self._claim_lookup.refresh_evidence_ids_cache_unlocked(
                        claim_id, evidence_ids
                    )
            return dict(body)

    def list_links_for_claim(self, program_id: str, claim_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            root = self._links_root(program_id)
            if not root.is_dir():
                return []
            rows: list[dict[str, Any]] = []
            for path in sorted(root.glob("cel-*.json")):
                try:
                    data = read_json_object(path, corrupt_code="corrupt_evidence")
                except ProgramError:
                    continue
                if data.get("claim_id") != claim_id:
                    continue
                rows.append(dict(data))
            return rows

    def get_provenance(self, program_id: str, prov_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return dict(self._read_provenance_unlocked(program_id, prov_id))


    def _program_evidence_root(self, program_id: str) -> Path:
        return self.root / program_id

    def _evidence_path(self, program_id: str, evidence_id: str) -> Path:
        if _EVID.fullmatch(evidence_id) is None:
            raise ProgramError(
                "evidence_not_found", "evidence id is invalid", fields=["evidence_id"]
            )
        return self._program_evidence_root(program_id) / f"{evidence_id}.json"

    def _source_path(self, program_id: str, source_id: str) -> Path:
        if _ESRC.fullmatch(source_id) is None:
            raise ProgramError(
                "evidence_not_found", "source id is invalid", fields=["source_id"]
            )
        return self._program_evidence_root(program_id) / "sources" / f"{source_id}.json"

    def _links_root(self, program_id: str) -> Path:
        return self.claims_root / program_id / "links"

    def _link_path(self, program_id: str, link_id: str) -> Path:
        if _CEL.fullmatch(link_id) is None:
            raise ProgramError(
                "evidence_not_found", "link id is invalid", fields=["link_id"]
            )
        return self._links_root(program_id) / f"{link_id}.json"

    def _provenance_path(self, program_id: str, prov_id: str) -> Path:
        if _PROV.fullmatch(prov_id) is None:
            raise ProgramError(
                "evidence_not_found", "provenance id is invalid", fields=["prov_id"]
            )
        return self._program_evidence_root(program_id) / "provenance" / f"{prov_id}.json"

    def _read_evidence_unlocked(self, program_id: str, evidence_id: str) -> dict[str, Any]:
        path = self._evidence_path(program_id, evidence_id)
        if not path.is_file():
            raise ProgramError(
                "evidence_not_found", "evidence was not found", fields=["evidence_id"]
            )
        data = read_json_object(path, corrupt_code="corrupt_evidence")
        if data.get("kind_doc") != EVIDENCE_KIND_DOC or data.get("evidence_id") != evidence_id:
            raise ProgramError("corrupt_evidence", "evidence payload is invalid")
        return data

    def _recover_evidence_unlocked(self, program_id: str, evidence_id: str) -> dict[str, Any]:
        body = self._read_evidence_unlocked(program_id, evidence_id)
        return recover_pending_if_needed(
            path=self._evidence_path(program_id, evidence_id),
            body=body,
            events_store=self.events,
            program_id=program_id,
        )

    def _read_source_unlocked(self, program_id: str, source_id: str) -> dict[str, Any]:
        path = self._source_path(program_id, source_id)
        if not path.is_file():
            raise ProgramError(
                "evidence_not_found", "source was not found", fields=["source_id"]
            )
        data = read_json_object(path, corrupt_code="corrupt_evidence")
        if data.get("kind_doc") != SOURCE_KIND_DOC or data.get("source_id") != source_id:
            raise ProgramError("corrupt_evidence", "source payload is invalid")
        return data

    def _recover_source_unlocked(self, program_id: str, source_id: str) -> dict[str, Any]:
        body = self._read_source_unlocked(program_id, source_id)
        return recover_pending_if_needed(
            path=self._source_path(program_id, source_id),
            body=body,
            events_store=self.events,
            program_id=program_id,
        )

    def _read_link_unlocked(self, program_id: str, link_id: str) -> dict[str, Any]:
        path = self._link_path(program_id, link_id)
        if not path.is_file():
            raise ProgramError(
                "evidence_not_found", "link was not found", fields=["link_id"]
            )
        data = read_json_object(path, corrupt_code="corrupt_evidence")
        if data.get("kind_doc") != LINK_KIND_DOC:
            raise ProgramError("corrupt_evidence", "link payload is invalid")
        return data

    def _read_provenance_unlocked(self, program_id: str, prov_id: str) -> dict[str, Any]:
        path = self._provenance_path(program_id, prov_id)
        if not path.is_file():
            raise ProgramError(
                "evidence_not_found", "provenance was not found", fields=["prov_id"]
            )
        return read_json_object(path, corrupt_code="corrupt_evidence")

    def _append_provenance_unlocked(
        self,
        program_id: str,
        *,
        evidence_id: str | None,
        source_id: str | None,
        action: str,
        actor: dict[str, Any],
        method: str,
        payload_digest: str | None,
        idempotency_key: str,
        notes: str | None = None,
    ) -> dict[str, Any]:
        if action not in PROVENANCE_ACTIONS:
            raise ProgramError("invalid_request", "provenance action invalid", fields=["action"])
        existing = self._lookup_idem_unlocked(program_id, "prov", idempotency_key)
        if existing is not None:
            return self._read_provenance_unlocked(program_id, existing)
        # sequence = count existing for evidence + 1
        sequence = 1
        prov_root = self._program_evidence_root(program_id) / "provenance"
        if prov_root.is_dir() and evidence_id:
            for path in prov_root.glob("prov-*.json"):
                try:
                    row = read_json_object(path, corrupt_code="corrupt_evidence")
                except ProgramError:
                    continue
                if row.get("evidence_id") == evidence_id:
                    sequence = max(sequence, int(row.get("sequence") or 0) + 1)
        prov_id = f"prov-{uuid.uuid4().hex[:16]}"
        body = {
            "schema_version": SCHEMA_VERSION,
            "kind_doc": PROVENANCE_KIND_DOC,
            "prov_id": prov_id,
            "program_id": program_id,
            "evidence_id": evidence_id,
            "source_id": source_id,
            "sequence": sequence,
            "action": action,
            "origin": {
                "origin_kind": None,
                "canonical_key": None,
                "uri": None,
                "snapshot_digest": payload_digest,
            },
            "actor": actor,
            "method": method,
            "idempotency_key": idempotency_key,
            "payload_digest": payload_digest,
            "prior_prov_id": None,
            "notes": notes,
            "created_at": _now(),
            "entity_version": 1,
            "pending_events": [],
            "audit_pending": False,
        }
        pending = [
            draft_pending_event(
                event_type="provenance_appended",
                program_id=program_id,
                payload={
                    "prov_id": prov_id,
                    "evidence_id": evidence_id,
                    "action": action,
                    "payload_digest": payload_digest,
                    "entity_version": 1,
                    "correlation_id": idempotency_key,
                },
            )
        ]
        body = mutate_with_outbox(
            path=self._provenance_path(program_id, prov_id),
            body=body,
            pending=pending,
            events_store=self.events,
            program_id=program_id,
        )
        self._index_idem_unlocked(program_id, "prov", idempotency_key, prov_id)
        return body

    def _assert_no_cycle_unlocked(
        self, program_id: str, new_id: str | None, derived_from: list[str]
    ) -> None:
        seen: set[str] = set()
        stack = list(derived_from)
        while stack:
            current = stack.pop()
            if new_id and current == new_id:
                raise ProgramError(
                    "circular_citation",
                    "derived_from_evidence_ids forms a cycle",
                    fields=["derived_from_evidence_ids"],
                )
            if current in seen:
                continue
            seen.add(current)
            try:
                row = self._read_evidence_unlocked(program_id, current)
            except ProgramError:
                continue
            for parent in row.get("derived_from_evidence_ids") or []:
                if isinstance(parent, str):
                    stack.append(parent)

    def _update_claim_index_unlocked(
        self, program_id: str, claim_id: str, link_id: str, evidence_id: str
    ) -> None:
        from programs.json_io import atomic_write_json

        path = (
            self._program_evidence_root(program_id)
            / "indexes"
            / "by_claim"
            / f"{claim_id}.json"
        )
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_evidence")
            except ProgramError:
                data = {"claim_id": claim_id, "link_ids": [], "evidence_ids": []}
        else:
            data = {"claim_id": claim_id, "link_ids": [], "evidence_ids": []}
        links = [str(x) for x in (data.get("link_ids") or []) if isinstance(x, str)]
        evids = [str(x) for x in (data.get("evidence_ids") or []) if isinstance(x, str)]
        if link_id not in links:
            links.append(link_id)
        if evidence_id not in evids:
            evids.append(evidence_id)
        data["link_ids"] = links
        data["evidence_ids"] = evids
        atomic_write_json(path, data)

    def _evidence_ids_for_claim_unlocked(self, program_id: str, claim_id: str) -> list[str]:
        # Inline scan (already under lock — do not call list_links which re-locks).
        ids: set[str] = set()
        root = self._links_root(program_id)
        if root.is_dir():
            for path in root.glob("cel-*.json"):
                try:
                    data = read_json_object(path, corrupt_code="corrupt_evidence")
                except ProgramError:
                    continue
                if data.get("claim_id") != claim_id:
                    continue
                if data.get("active") is False:
                    continue
                if data.get("evidence_id"):
                    ids.add(str(data["evidence_id"]))
        return sorted(ids)

    def _index_path(self, program_id: str) -> Path:
        return self._program_evidence_root(program_id) / "indexes" / "_idempotency.json"

    def _load_idem_unlocked(self, program_id: str) -> dict[str, Any]:
        path = self._index_path(program_id)
        if not path.is_file():
            return {"source": {}, "evidence": {}, "link": {}, "prov": {}}
        try:
            data = read_json_object(path, corrupt_code="corrupt_evidence")
        except ProgramError:
            return {"source": {}, "evidence": {}, "link": {}, "prov": {}}
        for key in ("source", "evidence", "link", "prov"):
            if not isinstance(data.get(key), dict):
                data[key] = {}
        return data

    def _save_idem_unlocked(self, program_id: str, data: dict[str, Any]) -> None:
        from programs.json_io import atomic_write_json

        atomic_write_json(self._index_path(program_id), data)

    def _lookup_idem_unlocked(self, program_id: str, kind: str, key: str) -> str | None:
        data = self._load_idem_unlocked(program_id)
        val = data.get(kind, {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(self, program_id: str, kind: str, key: str, entity_id: str) -> None:
        data = self._load_idem_unlocked(program_id)
        bucket = data.setdefault(kind, {})
        bucket[key] = entity_id
        self._save_idem_unlocked(program_id, data)

    def _index_digest_unlocked(self, program_id: str, digest: str, evidence_id: str) -> None:
        from programs.json_io import atomic_write_json

        path = self._program_evidence_root(program_id) / "indexes" / "by_digest.json"
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_evidence")
            except ProgramError:
                data = {}
        # First writer wins for digest → canonical evidence_id (M6 occurrences
        # record distinct observations against this content identity).
        if digest not in data:
            data[digest] = evidence_id
        atomic_write_json(path, data)

    def find_by_content_digest(
        self, program_id: str, content_digest: str
    ) -> dict[str, Any] | None:
        """Return the canonical Evidence for ``content_digest``, if indexed."""
        _require_program_id(program_id)
        if not isinstance(content_digest, str) or not content_digest.startswith("sha256:"):
            raise ProgramError(
                "invalid_request",
                "content_digest must be sha256:…",
                fields=["content_digest"],
            )
        with self.programs._lock:
            self.programs._read_program(program_id)
            eid = self._lookup_digest_unlocked(program_id, content_digest)
            if eid is None:
                return None
            try:
                return dict(self._read_evidence_unlocked(program_id, eid))
            except ProgramError:
                return None

    def _lookup_digest_unlocked(self, program_id: str, digest: str) -> str | None:
        path = self._program_evidence_root(program_id) / "indexes" / "by_digest.json"
        if not path.is_file():
            return None
        try:
            data = read_json_object(path, corrupt_code="corrupt_evidence")
        except ProgramError:
            return None
        val = data.get(digest)
        return val if isinstance(val, str) else None

    def _find_by_digest_and_canonical_unlocked(
        self, program_id: str, digest: str, canonical_key: str
    ) -> dict[str, Any] | None:
        eid = self._lookup_digest_unlocked(program_id, digest)
        if eid is None:
            return None
        body = self._read_evidence_unlocked(program_id, eid)
        primary = body.get("primary_source_id")
        if not primary:
            return None
        source = self._read_source_unlocked(program_id, str(primary))
        if source.get("canonical_key") != canonical_key:
            return None
        return body

    def _index_canonical_unlocked(self, program_id: str, canonical_key: str, source_id: str) -> None:
        from programs.json_io import atomic_write_json

        path = self._program_evidence_root(program_id) / "indexes" / "by_canonical_key.json"
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_evidence")
            except ProgramError:
                data = {}
        bucket = data.setdefault(canonical_key, [])
        if not isinstance(bucket, list):
            bucket = []
        if source_id not in bucket:
            bucket.append(source_id)
        data[canonical_key] = bucket
        atomic_write_json(path, data)


def originish(source_ids: list[str]) -> bool:
    return bool(source_ids)


def _require_program_id(program_id: str) -> None:
    if _PROGRAM.fullmatch(program_id) is None:
        raise ProgramError("invalid_program_id", "program id is invalid", fields=["program_id"])


def _require_text(value: object, field: str, *, max_len: int) -> str:
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    clean = value.strip()
    if not clean:
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _sha256_text(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalise_snapshot(raw: object) -> dict[str, Any] | None:
    if raw is None:
        return {
            "digest": None,
            "captured_at": None,
            "capture_method": "unavailable",
            "artifact_id": None,
            "byte_size": None,
            "media_type": None,
        }
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "snapshot must be an object", fields=["snapshot"])
    return {
        "digest": raw.get("digest"),
        "captured_at": raw.get("captured_at"),
        "capture_method": raw.get("capture_method") or "unavailable",
        "artifact_id": raw.get("artifact_id"),
        "byte_size": raw.get("byte_size"),
        "media_type": raw.get("media_type"),
    }


def _normalise_actor(raw: object) -> dict[str, Any]:
    if raw is None:
        return {"actor_type": "system", "actor_id": None}
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "created_by must be an object", fields=["created_by"])
    atype = raw.get("actor_type", "system")
    if atype not in ACTOR_TYPES:
        raise ProgramError("invalid_request", "actor_type is invalid", fields=["created_by"])
    return {"actor_type": atype, "actor_id": raw.get("actor_id")}


def _normalise_link_actor(raw: object) -> dict[str, Any]:
    base = _normalise_actor(raw)
    if isinstance(raw, dict):
        base["attempt_id"] = raw.get("attempt_id")
    else:
        base["attempt_id"] = None
    return base


def _normalise_produced_by(raw: object) -> dict[str, Any]:
    if raw is None:
        return {"seat_id": None, "task_id": None, "attempt_id": None, "run_id": None}
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request", "produced_by must be an object", fields=["produced_by"]
        )
    return {
        "seat_id": raw.get("seat_id"),
        "task_id": raw.get("task_id"),
        "attempt_id": raw.get("attempt_id"),
        "run_id": raw.get("run_id"),
    }


def _normalise_content_ref(raw: object) -> dict[str, Any]:
    if raw is None:
        return {
            "storage": "inline",
            "inline_text": "",
            "artifact_id": None,
            "digest": _sha256_text(""),
        }
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request", "content_ref must be an object", fields=["content_ref"]
        )
    storage = raw.get("storage", "inline")
    if storage not in {"inline", "artifact"}:
        raise ProgramError("invalid_request", "content_ref.storage invalid", fields=["content_ref"])
    inline = raw.get("inline_text")
    if storage == "inline":
        if inline is None:
            inline = ""
        if not isinstance(inline, str):
            raise ProgramError(
                "invalid_request", "inline_text must be a string", fields=["content_ref"]
            )
        if len(inline) > _INLINE_MAX:
            raise ProgramError("payload_too_large", "inline content exceeds cap", fields=["content_ref"])
        digest = raw.get("digest") or _sha256_text(inline)
        return {
            "storage": "inline",
            "inline_text": inline,
            "artifact_id": None,
            "digest": digest,
        }
    return {
        "storage": "artifact",
        "inline_text": None,
        "artifact_id": raw.get("artifact_id"),
        "digest": raw.get("digest"),
    }


def _normalise_spans(
    raw: object, *, source_ids: list[str]
) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProgramError("invalid_request", "spans must be a list", fields=["spans"])
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ProgramError("invalid_request", "span must be an object", fields=["spans"])
        quote = item.get("quote")
        if not isinstance(quote, str) or not quote:
            raise ProgramError("invalid_request", "span.quote is required", fields=["spans"])
        source_id = item.get("source_id")
        if source_id is not None and source_ids and source_id not in source_ids:
            raise ProgramError(
                "fabricated_citation",
                "span.source_id not in evidence source_ids",
                fields=["spans"],
            )
        span_id = item.get("span_id") or f"espan-{uuid.uuid4().hex[:16]}"
        if _ESPAN.fullmatch(str(span_id)) is None:
            raise ProgramError("invalid_request", "span_id is invalid", fields=["spans"])
        alignment = item.get("alignment") or "exact_quote"
        if alignment not in {"exact_quote", "normalised_whitespace", "paraphrase_disallowed"}:
            raise ProgramError("invalid_request", "alignment invalid", fields=["spans"])
        out.append(
            {
                "span_id": span_id,
                "source_id": source_id,
                "quote": quote,
                "quote_digest": _sha256_text(quote),
                "locator": dict(item.get("locator") or {}),
                "alignment": alignment,
            }
        )
    return out


def _evidence_content_digest(spans: list[dict[str, Any]], content_ref: dict[str, Any]) -> str:
    if spans:
        joined = "".join(str(s.get("quote") or "") for s in spans)
        return _sha256_text(joined)
    if content_ref.get("storage") == "inline":
        return _sha256_text(str(content_ref.get("inline_text") or ""))
    digest = content_ref.get("digest")
    if isinstance(digest, str) and digest.startswith("sha256:"):
        return digest
    return _sha256_text(json.dumps(content_ref, sort_keys=True, separators=(",", ":")))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
