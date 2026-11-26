"""Fleet Claim + ClaimVersion + ClaimRelation persistence (F4-1 / F4-3).

All mutations hold ``ProgramStore._lock``, use ``json_io.atomic_write_json``,
and publish ClaimEvents via the Gate-3 ``pending_events`` outbox into
``ProgramEventStore``.

Writable paths:
- propose → Proposed; versions; relations; local Supported (F4-1)
- ``request_verification`` → Verification pending (F4-3)
- ``apply_verification_decision`` → trust terminals (F4-3; DecisionService only)

Generic status writes remain forbidden. No ``set_status`` / force flags.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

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

_CLAIM = re.compile(r"^claim-[a-z0-9]{8,32}\Z")
_CVER = re.compile(r"^cver-[a-z0-9]{8,32}\Z")
_CREL = re.compile(r"^crel-[a-z0-9]{8,32}\Z")
_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")

CLAIM_KIND = "fleet_claim"
CLAIM_VERSION_KIND = "claim_version"
CLAIM_RELATION_KIND = "claim_relation"
CLAIM_SCHEMA_VERSION = 1

CLAIM_STATUSES = frozenset(
    {
        "Proposed",
        "Supported",
        "Verification pending",
        "Verified",
        "Refuted",
        "Contested",
        "Inconclusive",
    }
)

_TRUST_TERMINALS = frozenset({"Verified", "Refuted", "Contested", "Inconclusive"})
_VERIFY_REQUEST_FROM = frozenset(
    {"Proposed", "Supported", "Contested", "Inconclusive", "Verification pending"}
)
_DECISION_SERVICE_ACTOR_KIND = "decision_service"
_DECISION_SERVICE_ACTOR_ID = "verification_decision_service"
_VDEC = re.compile(r"^vdec-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")

_STATUS_EVENT = {
    "Verified": "claim_verified",
    "Refuted": "claim_refuted",
    "Contested": "claim_contested",
    "Inconclusive": "claim_inconclusive",
}

RELATION_KINDS = frozenset({"equivalent_to", "contradicts", "supersedes", "refines"})

ACTOR_KINDS = frozenset({"seat", "operator", "architect", "system"})

_STATEMENT_MAX = 16_000
_NOTES_MAX = 4_000
_REASON_MAX = 2_000
_IDEM_MAX = 512


class ClaimStore:
    """Claim ledger under a workspace ProgramStore lock."""

    def __init__(self, workspace_root: Path | ProgramStore) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.root = self.programs.root / "claims"
        self.versions_root = self.root / "versions"
        self.relations_root = self.root / "relations"
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions_root.mkdir(parents=True, exist_ok=True)
        self.relations_root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self._idempotency_index_path = self.root / "_idempotency_index.json"


    def propose_claim(
        self,
        program_id: str,
        *,
        statement: str,
        idempotency_key: str,
        predicate: dict[str, Any] | None = None,
        domain_tags: list[str] | None = None,
        created_by: dict[str, Any] | None = None,
        source_attribution: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        force_new: bool = False,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Create Claim + first ClaimVersion (status Proposed). Idempotent by key."""
        _require_program_id(program_id)
        statement_clean = _require_text(statement, "statement", max_len=_STATEMENT_MAX)
        key = _require_text(idempotency_key, "idempotency_key", max_len=_IDEM_MAX)
        pred = _normalise_predicate(predicate)
        tags = _normalise_string_list(domain_tags, "domain_tags")
        actor = _normalise_actor(created_by)
        attribution = _normalise_attribution(source_attribution, program_id=program_id, actor=actor)
        meta = _normalise_metadata(metadata)
        notes_clean = _optional_text(notes, "notes", max_len=_NOTES_MAX)
        content_hash = claim_content_hash(statement_clean, pred)
        normalized = _normalise_statement(statement_clean)

        with self.programs._lock:
            self.programs._read_program(program_id)
            existing = self._lookup_idempotency_unlocked(program_id, key)
            if existing is not None:
                claim = self._read_claim_unlocked(existing)
                if claim.get("program_id") != program_id:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to another program",
                        fields=["idempotency_key"],
                    )
                head = self._read_version_unlocked(str(claim["head_version_id"]))
                # Same key + different body → conflict (force_new does not bypass key).
                if head.get("content_hash") != content_hash:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key already bound to different claim content",
                        fields=["idempotency_key"],
                    )
                claim = self._recover_claim_unlocked(claim)
                return _public_claim(claim, head_version=head)

            # Soft content-hash dedup is disabled in v1 (F4-5). Content hash is indexed for integrity only.

            claim_id = f"claim-{uuid.uuid4().hex[:16]}"
            claim_version_id = f"cver-{uuid.uuid4().hex[:16]}"
            now = _now()
            version = {
                "kind": CLAIM_VERSION_KIND,
                "schema_version": CLAIM_SCHEMA_VERSION,
                "claim_version_id": claim_version_id,
                "claim_id": claim_id,
                "program_id": program_id,
                "sequence": 1,
                "statement": statement_clean,
                "normalized_statement": normalized,
                "content_hash": content_hash,
                "domain_tags": tags,
                "predicate": pred,
                "created_at": now,
                "created_by": actor,
                "supersedes_version_id": None,
                "notes": notes_clean,
            }
            claim = {
                "kind": CLAIM_KIND,
                "schema_version": CLAIM_SCHEMA_VERSION,
                "claim_id": claim_id,
                "program_id": program_id,
                "status": "Proposed",
                "head_version_id": claim_version_id,
                "created_at": now,
                "updated_at": now,
                "created_by": actor,
                "source_attribution": attribution,
                "evidence_ids": [],
                "relation_ids": [],
                "active_verification_task_id": None,
                "last_decision_id": None,
                "idempotency_key": key,
                "metadata": meta,
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            # Version is immutable — write once without outbox on version file.
            self._write_version_unlocked(claim_version_id, version)

            pending = [
                draft_pending_event(
                    event_type="claim_proposed",
                    program_id=program_id,
                    seat_id=actor.get("seat_id"),
                    task_id=actor.get("task_id"),
                    attempt_id=actor.get("attempt_id"),
                    payload={
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "prev_claim_version_id": None,
                        "new_claim_version_id": claim_version_id,
                        "prev_status": None,
                        "new_status": "Proposed",
                        "actor_kind": actor.get("actor_kind"),
                        "correlation_id": key,
                        "content_hash": content_hash,
                        "entity_version": 1,
                    },
                ),
                draft_pending_event(
                    event_type="claim_version_created",
                    program_id=program_id,
                    seat_id=actor.get("seat_id"),
                    task_id=actor.get("task_id"),
                    attempt_id=actor.get("attempt_id"),
                    payload={
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "prev_claim_version_id": None,
                        "new_claim_version_id": claim_version_id,
                        "content_hash": content_hash,
                        "entity_version": 1,
                        "correlation_id": key,
                    },
                ),
            ]
            claim = mutate_with_outbox(
                path=self._claim_path(claim_id),
                body=claim,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            self._index_idempotency_unlocked(program_id, key, claim_id)
            self._index_content_hash_unlocked(program_id, content_hash, claim_id)
            return _public_claim(claim, head_version=version)

    def get_claim(self, claim_id: str, *, include_head: bool = True) -> dict[str, Any]:
        with self.programs._lock:
            claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
            head = None
            if include_head:
                head = self._read_version_unlocked(str(claim["head_version_id"]))
            return _public_claim(claim, head_version=head)

    def list_claims(
        self,
        program_id: str,
        *,
        status: str | None = None,
        limit: int = 100,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        if status is not None and status not in CLAIM_STATUSES:
            raise ProgramError("invalid_status", "claim status is not recognised", fields=["status"])
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError("invalid_request", "limit must be an integer 1..500", fields=["limit"])
        with self.programs._lock:
            self.programs._read_program(program_id)
            rows: list[dict[str, Any]] = []
            for path in sorted(self.root.glob("claim-*.json")):
                try:
                    data = read_json_object(path, corrupt_code="corrupt_claim")
                except ProgramError:
                    continue
                if data.get("kind") != CLAIM_KIND:
                    continue
                if data.get("program_id") != program_id:
                    continue
                data = self._recover_claim_unlocked(data)
                if status is not None and data.get("status") != status:
                    continue
                rows.append(_public_claim(data, head_version=None))
            rows.sort(key=lambda item: str(item.get("created_at") or ""))
            start = 0
            if cursor:
                for idx, row in enumerate(rows):
                    if row.get("claim_id") == cursor:
                        start = idx + 1
                        break
            selected = rows[start : start + limit]
            next_cursor = selected[-1]["claim_id"] if selected and start + limit < len(rows) else None
            return {
                "program_id": program_id,
                "claims": selected,
                "next_cursor": next_cursor,
            }

    def get_claim_version(self, claim_version_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return dict(self._read_version_unlocked(claim_version_id))

    def list_claim_versions(self, claim_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            claim = self._read_claim_unlocked(claim_id)
            rows: list[dict[str, Any]] = []
            for path in sorted(self.versions_root.glob("cver-*.json")):
                try:
                    data = read_json_object(path, corrupt_code="corrupt_claim")
                except ProgramError:
                    continue
                if data.get("claim_id") != claim_id:
                    continue
                if data.get("program_id") != claim.get("program_id"):
                    continue
                rows.append(dict(data))
            rows.sort(key=lambda item: int(item.get("sequence") or 0))
            return rows

    def add_claim_version(
        self,
        claim_id: str,
        *,
        statement: str,
        idempotency_key: str,
        predicate: dict[str, Any] | None = None,
        domain_tags: list[str] | None = None,
        created_by: dict[str, Any] | None = None,
        notes: str | None = None,
        expect_entity_version: int | None = None,
    ) -> dict[str, Any]:
        statement_clean = _require_text(statement, "statement", max_len=_STATEMENT_MAX)
        key = _require_text(idempotency_key, "idempotency_key", max_len=_IDEM_MAX)
        pred = _normalise_predicate(predicate)
        tags = _normalise_string_list(domain_tags, "domain_tags")
        actor = _normalise_actor(created_by)
        notes_clean = _optional_text(notes, "notes", max_len=_NOTES_MAX)
        content_hash = claim_content_hash(statement_clean, pred)

        with self.programs._lock:
            claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
            require_entity_version(claim, expect_entity_version)
            program_id = str(claim["program_id"])

            # Version idempotency scoped by (claim_id, key) in claim metadata index.
            prior = (claim.get("metadata") or {}).get("_version_idempotency") or {}
            if isinstance(prior, dict) and key in prior:
                existing_vid = str(prior[key])
                version = self._read_version_unlocked(existing_vid)
                if version.get("content_hash") != content_hash:
                    raise ProgramError(
                        "idempotency_conflict",
                        "version idempotency key bound to different content",
                        fields=["idempotency_key"],
                    )
                return {"claim": _public_claim(claim, head_version=version), "version": dict(version)}

            prev_head = str(claim["head_version_id"])
            prev_version = self._read_version_unlocked(prev_head)
            sequence = int(prev_version.get("sequence") or 0) + 1
            claim_version_id = f"cver-{uuid.uuid4().hex[:16]}"
            now = _now()
            version = {
                "kind": CLAIM_VERSION_KIND,
                "schema_version": CLAIM_SCHEMA_VERSION,
                "claim_version_id": claim_version_id,
                "claim_id": claim_id,
                "program_id": program_id,
                "sequence": sequence,
                "statement": statement_clean,
                "normalized_statement": _normalise_statement(statement_clean),
                "content_hash": content_hash,
                "domain_tags": tags,
                "predicate": pred,
                "created_at": now,
                "created_by": actor,
                "supersedes_version_id": prev_head,
                "notes": notes_clean,
            }
            self._write_version_unlocked(claim_version_id, version)

            bump_entity_version(claim)
            claim["head_version_id"] = claim_version_id
            claim["updated_at"] = now
            meta = dict(claim.get("metadata") or {})
            vindex = dict(meta.get("_version_idempotency") or {})
            vindex[key] = claim_version_id
            meta["_version_idempotency"] = vindex
            claim["metadata"] = meta

            pending = [
                draft_pending_event(
                    event_type="claim_version_created",
                    program_id=program_id,
                    seat_id=actor.get("seat_id"),
                    task_id=actor.get("task_id"),
                    attempt_id=actor.get("attempt_id"),
                    payload={
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "prev_claim_version_id": prev_head,
                        "new_claim_version_id": claim_version_id,
                        "content_hash": content_hash,
                        "entity_version": claim["entity_version"],
                        "correlation_id": key,
                    },
                ),
                draft_pending_event(
                    event_type="claim_updated",
                    program_id=program_id,
                    seat_id=actor.get("seat_id"),
                    task_id=actor.get("task_id"),
                    attempt_id=actor.get("attempt_id"),
                    payload={
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "prev_claim_version_id": prev_head,
                        "new_claim_version_id": claim_version_id,
                        "entity_version": claim["entity_version"],
                        "correlation_id": key,
                    },
                ),
            ]
            claim = mutate_with_outbox(
                path=self._claim_path(claim_id),
                body=claim,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            return {"claim": _public_claim(claim, head_version=version), "version": dict(version)}

    def create_relation(
        self,
        program_id: str,
        *,
        relation_kind: str,
        from_claim_id: str,
        to_claim_id: str,
        from_claim_version_id: str | None = None,
        to_claim_version_id: str | None = None,
        created_by: dict[str, Any] | None = None,
        reason: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        if relation_kind not in RELATION_KINDS:
            raise ProgramError(
                "invalid_relation_kind",
                "relation_kind is not recognised",
                fields=["relation_kind"],
            )
        if from_claim_id == to_claim_id:
            raise ProgramError(
                "relation_same_claim",
                "from_claim_id and to_claim_id must differ",
                fields=["from_claim_id", "to_claim_id"],
            )
        actor = _normalise_actor(created_by)
        reason_clean = _optional_text(reason, "reason", max_len=_REASON_MAX)
        meta = _normalise_metadata(metadata)

        with self.programs._lock:
            self.programs._read_program(program_id)
            left = self._recover_claim_unlocked(self._read_claim_unlocked(from_claim_id))
            right = self._recover_claim_unlocked(self._read_claim_unlocked(to_claim_id))
            if left.get("program_id") != program_id or right.get("program_id") != program_id:
                raise ProgramError(
                    "program_mismatch",
                    "claims must belong to the request program",
                    fields=["program_id"],
                )
            if from_claim_version_id:
                fv = self._read_version_unlocked(from_claim_version_id)
                if fv.get("claim_id") != from_claim_id:
                    raise ProgramError(
                        "claim_version_not_found",
                        "from_claim_version_id does not belong to from_claim_id",
                        fields=["from_claim_version_id"],
                    )
            if to_claim_version_id:
                tv = self._read_version_unlocked(to_claim_version_id)
                if tv.get("claim_id") != to_claim_id:
                    raise ProgramError(
                        "claim_version_not_found",
                        "to_claim_version_id does not belong to to_claim_id",
                        fields=["to_claim_version_id"],
                    )

            relation_id = f"crel-{uuid.uuid4().hex[:16]}"
            now = _now()
            relation = {
                "kind": CLAIM_RELATION_KIND,
                "schema_version": CLAIM_SCHEMA_VERSION,
                "relation_id": relation_id,
                "program_id": program_id,
                "relation_kind": relation_kind,
                "from_claim_id": from_claim_id,
                "to_claim_id": to_claim_id,
                "from_claim_version_id": from_claim_version_id,
                "to_claim_version_id": to_claim_version_id,
                "created_at": now,
                "created_by": actor,
                "reason": reason_clean,
                "metadata": meta,
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            pending = [
                draft_pending_event(
                    event_type="claim_relation_added",
                    program_id=program_id,
                    seat_id=actor.get("seat_id"),
                    task_id=actor.get("task_id"),
                    attempt_id=actor.get("attempt_id"),
                    payload={
                        "claim_id": from_claim_id,
                        "relation_id": relation_id,
                        "relation_kind": relation_kind,
                        "to_claim_id": to_claim_id,
                        "entity_version": 1,
                    },
                )
            ]
            # Persist relation file first, then update both claims' relation_ids.
            relation = mutate_with_outbox(
                path=self._relation_path(relation_id),
                body=relation,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            for claim in (left, right):
                bump_entity_version(claim)
                ids = [
                    str(x)
                    for x in (claim.get("relation_ids") or [])
                    if isinstance(x, str)
                ]
                if relation_id not in ids:
                    ids.append(relation_id)
                claim["relation_ids"] = ids
                claim["updated_at"] = now
                mutate_with_outbox(
                    path=self._claim_path(str(claim["claim_id"])),
                    body=claim,
                    pending=[],
                    events_store=self.events,
                    program_id=program_id,
                )
            return dict(relation)

    def list_relations(self, claim_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            claim = self._read_claim_unlocked(claim_id)
            rows: list[dict[str, Any]] = []
            for rid in claim.get("relation_ids") or []:
                if not isinstance(rid, str):
                    continue
                try:
                    rows.append(dict(self._read_relation_unlocked(rid)))
                except ProgramError:
                    continue
            return rows

    def transition_local_support(
        self,
        claim_id: str,
        *,
        actor: dict[str, Any] | None = None,
        expect_entity_version: int | None = None,
        supporting_link_ids: list[str] | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Proposed → Supported when ≥1 supporting ClaimEvidenceLink is resolvable.

        ``supporting_link_ids`` may be supplied by EvidenceStore after link create;
        otherwise ClaimStore scans ``claims/{program_id}/links/`` for active
        ``supports`` links on the head version.
        """
        with self.programs._lock:
            return self.transition_local_support_unlocked(
                claim_id,
                actor=actor,
                expect_entity_version=expect_entity_version,
                supporting_link_ids=supporting_link_ids,
                reason=reason,
            )

    def transition_local_support_unlocked(
        self,
        claim_id: str,
        *,
        actor: dict[str, Any] | None = None,
        expect_entity_version: int | None = None,
        supporting_link_ids: list[str] | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Same as ``transition_local_support`` while caller already holds the lock."""
        actor_body = _normalise_actor(actor)
        reason_clean = _optional_text(reason, "reason", max_len=_REASON_MAX)

        claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
        require_entity_version(claim, expect_entity_version)
        status = claim.get("status")
        if status == "Supported":
            return _public_claim(claim)
        if status != "Proposed":
            raise ProgramError(
                "invalid_status_transition",
                f"cannot local-support from {status}",
                fields=["status"],
            )
        program_id = str(claim["program_id"])
        head = str(claim["head_version_id"])
        links = supporting_link_ids
        if links is None:
            links = self._find_supporting_links_unlocked(program_id, claim_id, head)
        if not links:
            raise ProgramError(
                "evidence_link_required",
                "local Supported requires at least one supporting ClaimEvidenceLink",
                fields=["evidence"],
            )

        bump_entity_version(claim)
        now = _now()
        claim["status"] = "Supported"
        claim["updated_at"] = now
        pending = [
            draft_pending_event(
                event_type="claim_supported",
                program_id=program_id,
                seat_id=actor_body.get("seat_id"),
                task_id=actor_body.get("task_id"),
                attempt_id=actor_body.get("attempt_id"),
                payload={
                    "claim_id": claim_id,
                    "claim_version_id": head,
                    "prev_status": "Proposed",
                    "new_status": "Supported",
                    "actor_kind": actor_body.get("actor_kind"),
                    "entity_version": claim["entity_version"],
                    "reason": reason_clean,
                    "link_id": links[0],
                },
            )
        ]
        claim = mutate_with_outbox(
            path=self._claim_path(claim_id),
            body=claim,
            pending=pending,
            events_store=self.events,
            program_id=program_id,
        )
        return _public_claim(claim)

    def require_claim_version(
        self,
        program_id: str,
        claim_id: str,
        claim_version_id: str,
        *,
        expect_entity_version: int | None = None,
    ) -> dict[str, Any]:
        """Claim lookup boundary for EvidenceStore linking."""
        with self.programs._lock:
            return self.require_claim_version_unlocked(
                program_id,
                claim_id,
                claim_version_id,
                expect_entity_version=expect_entity_version,
            )

    def require_claim_version_unlocked(
        self,
        program_id: str,
        claim_id: str,
        claim_version_id: str,
        *,
        expect_entity_version: int | None = None,
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
        if claim.get("program_id") != program_id:
            raise ProgramError(
                "program_mismatch",
                "claim does not belong to program",
                fields=["program_id"],
            )
        require_entity_version(claim, expect_entity_version)
        version = self._read_version_unlocked(claim_version_id)
        if version.get("claim_id") != claim_id:
            raise ProgramError(
                "claim_version_not_found",
                "claim_version_id does not belong to claim",
                fields=["claim_version_id"],
            )
        if version.get("program_id") != program_id:
            raise ProgramError(
                "program_mismatch",
                "claim version program mismatch",
                fields=["program_id"],
            )
        return _public_claim(claim, head_version=version)

    def rebuild_evidence_ids_cache_from_links_unlocked(self, claim_id: str) -> dict[str, Any]:
        """Rebuild ``evidence_ids`` from active ClaimEvidenceLink rows (links are SoT)."""
        claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
        program_id = str(claim["program_id"])
        ids: set[str] = set()
        links_root = self.root / program_id / "links"
        if links_root.is_dir():
            for path in links_root.glob("cel-*.json"):
                try:
                    data = read_json_object(path, corrupt_code="corrupt_evidence")
                except ProgramError:
                    continue
                if data.get("claim_id") != claim_id:
                    continue
                if data.get("active") is False:
                    continue
                eid = data.get("evidence_id")
                if isinstance(eid, str) and eid:
                    ids.add(eid)
        return self.refresh_evidence_ids_cache_unlocked(claim_id, sorted(ids))

    def rebuild_evidence_ids_cache_from_links(self, claim_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return self.rebuild_evidence_ids_cache_from_links_unlocked(claim_id)

    def refresh_evidence_ids_cache_unlocked(self, claim_id: str, evidence_ids: list[str]) -> dict[str, Any]:
        """Update denormalized evidence_ids cache. Caller holds program lock."""
        claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
        program_id = str(claim["program_id"])
        bump_entity_version(claim)
        claim["evidence_ids"] = sorted({str(x) for x in evidence_ids if isinstance(x, str)})
        claim["updated_at"] = _now()
        return mutate_with_outbox(
            path=self._claim_path(claim_id),
            body=claim,
            pending=[],
            events_store=self.events,
            program_id=program_id,
        )

    def request_verification(
        self,
        claim_id: str,
        *,
        verification_task_id: str,
        claim_version_id: str,
        actor: dict[str, Any] | None = None,
        expect_entity_version: int | None = None,
        idempotency_key: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        """Transition to ``Verification pending`` and bind active verification task."""
        with self.programs._lock:
            return self.request_verification_unlocked(
                claim_id,
                verification_task_id=verification_task_id,
                claim_version_id=claim_version_id,
                actor=actor,
                expect_entity_version=expect_entity_version,
                idempotency_key=idempotency_key,
                reason=reason,
            )

    def request_verification_unlocked(
        self,
        claim_id: str,
        *,
        verification_task_id: str,
        claim_version_id: str,
        actor: dict[str, Any] | None = None,
        expect_entity_version: int | None = None,
        idempotency_key: str | None = None,
        reason: str | None = None,
    ) -> dict[str, Any]:
        if _TASK.fullmatch(verification_task_id) is None:
            raise ProgramError(
                "invalid_request",
                "verification_task_id is invalid",
                fields=["verification_task_id"],
            )
        actor_body = _normalise_actor(actor)
        reason_clean = _optional_text(reason, "reason", max_len=_REASON_MAX)
        claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
        require_entity_version(claim, expect_entity_version)
        program_id = str(claim["program_id"])
        version = self._read_version_unlocked(claim_version_id)
        if version.get("claim_id") != claim_id:
            raise ProgramError(
                "claim_version_mismatch",
                "claim_version_id does not belong to claim",
                fields=["claim_version_id"],
            )

        status = claim.get("status")
        if status == "Verification pending":
            active = claim.get("active_verification_task_id")
            if active == verification_task_id:
                return _public_claim(claim, head_version=version)
            if active and idempotency_key:
                # Same pin + key while pending → return existing binding.
                meta = claim.get("metadata") if isinstance(claim.get("metadata"), dict) else {}
                if meta.get("verification_idempotency_key") == idempotency_key:
                    return _public_claim(claim, head_version=version)
            if active and active != verification_task_id and not idempotency_key:
                raise ProgramError(
                    "verification_already_pending",
                    "claim already has an active verification task",
                    fields=["active_verification_task_id"],
                )

        if status not in _VERIFY_REQUEST_FROM:
            raise ProgramError(
                "invalid_status_transition",
                f"cannot request verification from {status}",
                fields=["status"],
            )

        prev = status
        bump_entity_version(claim)
        now = _now()
        claim["status"] = "Verification pending"
        claim["active_verification_task_id"] = verification_task_id
        claim["updated_at"] = now
        meta = dict(claim.get("metadata") or {})
        if idempotency_key:
            meta["verification_idempotency_key"] = idempotency_key
        meta["pinned_verification_claim_version_id"] = claim_version_id
        claim["metadata"] = meta
        pending = [
            draft_pending_event(
                event_type="claim_verification_requested",
                program_id=program_id,
                seat_id=actor_body.get("seat_id"),
                task_id=verification_task_id,
                attempt_id=actor_body.get("attempt_id"),
                payload={
                    "claim_id": claim_id,
                    "claim_version_id": claim_version_id,
                    "prev_status": prev,
                    "new_status": "Verification pending",
                    "from_status": prev,
                    "to_status": "Verification pending",
                    "actor_kind": actor_body.get("actor_kind"),
                    "entity_version": claim["entity_version"],
                    "correlation_id": idempotency_key,
                    "reason": reason_clean,
                    "verification_task_id": verification_task_id,
                },
            )
        ]
        claim = mutate_with_outbox(
            path=self._claim_path(claim_id),
            body=claim,
            pending=pending,
            events_store=self.events,
            program_id=program_id,
        )
        return _public_claim(claim, head_version=version)

    def apply_verification_decision(self, decision: dict[str, Any] | Any) -> dict[str, Any]:
        """Apply a VerificationDecision trust transition (DecisionService path only)."""
        with self.programs._lock:
            return self.apply_verification_decision_unlocked(decision)

    def apply_verification_decision_unlocked(
        self, decision: dict[str, Any] | Any
    ) -> dict[str, Any]:
        """Authorize Claim trust transition from a validated VerificationDecision.

        Never accepts ``force_status`` / ``allow_terminal`` / ``authorized`` flags.
        Decision identity + actor fields are the sole authorization evidence.
        """
        if not isinstance(decision, dict):
            raise ProgramError(
                "verified_forbidden",
                "VerificationDecision document required",
                fields=["decision"],
            )
        # Reject any caller-supplied bypass flags if present on a wrapper.
        for banned in ("force_status", "allow_terminal", "authorized"):
            if banned in decision and decision.get(banned) is True:
                raise ProgramError(
                    "verified_forbidden",
                    f"{banned} is not an authorization mechanism",
                    fields=[banned],
                )

        decision_id = decision.get("verification_decision_id")
        if not isinstance(decision_id, str) or _VDEC.fullmatch(decision_id) is None:
            raise ProgramError(
                "verified_forbidden",
                "verification_decision_id is invalid",
                fields=["verification_decision_id"],
            )
        actor = decision.get("actor")
        if not isinstance(actor, dict):
            raise ProgramError(
                "verified_forbidden",
                "decision actor is required",
                fields=["actor"],
            )
        actor_kind = actor.get("kind") or actor.get("actor_kind")
        actor_id = actor.get("id") or actor.get("actor_id")
        if actor_kind != _DECISION_SERVICE_ACTOR_KIND or actor_id != _DECISION_SERVICE_ACTOR_ID:
            if actor_kind == "architect" or actor.get("actor_kind") == "architect":
                raise ProgramError(
                    "architect_verified_forbidden",
                    "Architect cannot apply verification decisions",
                    fields=["actor"],
                )
            raise ProgramError(
                "verified_forbidden",
                "only VerificationDecisionService may apply trust transitions",
                fields=["actor"],
            )

        claim_id = decision.get("claim_id")
        claim_version_id = decision.get("claim_version_id")
        from_status = decision.get("from_status")
        to_status = decision.get("to_status")
        if not isinstance(claim_id, str) or not isinstance(claim_version_id, str):
            raise ProgramError(
                "verified_forbidden",
                "decision claim pin is incomplete",
                fields=["claim_id", "claim_version_id"],
            )
        if to_status not in _TRUST_TERMINALS:
            raise ProgramError(
                "invalid_status_transition",
                "decision to_status is not a trust terminal",
                fields=["to_status"],
            )
        if from_status not in CLAIM_STATUSES:
            raise ProgramError(
                "invalid_status",
                "decision from_status is invalid",
                fields=["from_status"],
            )

        claim = self._recover_claim_unlocked(self._read_claim_unlocked(claim_id))
        program_id = str(claim["program_id"])
        if decision.get("program_id") not in (None, program_id):
            raise ProgramError(
                "program_mismatch",
                "decision program_id mismatch",
                fields=["program_id"],
            )
        version = self._read_version_unlocked(claim_version_id)
        if version.get("claim_id") != claim_id:
            raise ProgramError(
                "claim_version_mismatch",
                "decision claim_version_id does not belong to claim",
                fields=["claim_version_id"],
            )

        # Idempotent replay: same decision already applied.
        if claim.get("last_decision_id") == decision_id and claim.get("status") == to_status:
            return _public_claim(claim, head_version=version)

        if claim.get("status") != from_status:
            raise ProgramError(
                "invalid_status_transition",
                f"claim status is {claim.get('status')!r}, decision expects {from_status!r}",
                fields=["from_status"],
            )

        # Verified may only leave Verification pending (or Contested under re-verify
        # that re-entered pending). from_status already checked against claim.
        if to_status == "Verified" and from_status != "Verification pending":
            raise ProgramError(
                "invalid_status_transition",
                "Verified requires from_status Verification pending",
                fields=["from_status"],
            )

        event_type = _STATUS_EVENT[to_status]
        bump_entity_version(claim)
        now = _now()
        claim["status"] = to_status
        claim["last_decision_id"] = decision_id
        claim["updated_at"] = now
        if to_status != "Verification pending":
            claim["active_verification_task_id"] = None
        pending = [
            draft_pending_event(
                event_type=event_type,
                program_id=program_id,
                task_id=None,
                payload={
                    "claim_id": claim_id,
                    "claim_version_id": claim_version_id,
                    "prev_status": from_status,
                    "new_status": to_status,
                    "from_status": from_status,
                    "to_status": to_status,
                    "actor_kind": _DECISION_SERVICE_ACTOR_KIND,
                    "entity_version": claim["entity_version"],
                    "decision_id": decision_id,
                    "reason": (decision.get("rationale") or [None])[0]
                    if isinstance(decision.get("rationale"), list)
                    else decision.get("rationale"),
                },
            )
        ]
        claim = mutate_with_outbox(
            path=self._claim_path(claim_id),
            body=claim,
            pending=pending,
            events_store=self.events,
            program_id=program_id,
        )
        return _public_claim(claim, head_version=version)

    def reject_status_write(
        self,
        claim_id: str,
        status: str,
        *,
        actor: dict[str, Any] | None = None,
    ) -> None:
        """Explicit rejection path for forbidden status writes (test + API guard)."""
        if status not in CLAIM_STATUSES:
            raise ProgramError("invalid_status", "claim status is not recognised", fields=["status"])
        actor_body = _normalise_actor(actor)
        if status == "Verified":
            if actor_body.get("actor_kind") == "architect":
                raise ProgramError(
                    "architect_verified_forbidden",
                    "Architect cannot mark Verified",
                    fields=["status"],
                )
            raise ProgramError(
                "verified_forbidden",
                "only VerificationDecisionService may mark Verified",
                fields=["status"],
            )
        if status in _TRUST_TERMINALS or status == "Verification pending":
            raise ProgramError(
                "invalid_status_transition",
                f"status {status!r} requires request_verification or apply_verification_decision",
                fields=["status"],
            )
        # Even Proposed/Supported must not go through a generic setter.
        raise ProgramError(
            "invalid_status_transition",
            "generic status writes are forbidden; use propose / transition_local_support",
            fields=["status"],
        )


    def _claim_path(self, claim_id: str) -> Path:
        if _CLAIM.fullmatch(claim_id) is None:
            raise ProgramError("invalid_claim_id", "claim id is invalid", fields=["claim_id"])
        return self.root / f"{claim_id}.json"

    def _version_path(self, claim_version_id: str) -> Path:
        if _CVER.fullmatch(claim_version_id) is None:
            raise ProgramError(
                "invalid_claim_version_id",
                "claim version id is invalid",
                fields=["claim_version_id"],
            )
        return self.versions_root / f"{claim_version_id}.json"

    def _relation_path(self, relation_id: str) -> Path:
        if _CREL.fullmatch(relation_id) is None:
            raise ProgramError(
                "invalid_relation_id", "relation id is invalid", fields=["relation_id"]
            )
        return self.relations_root / f"{relation_id}.json"

    def _read_claim_unlocked(self, claim_id: str) -> dict[str, Any]:
        path = self._claim_path(claim_id)
        if not path.is_file():
            raise ProgramError("claim_not_found", "claim was not found", fields=["claim_id"])
        data = read_json_object(path, corrupt_code="corrupt_claim")
        if data.get("kind") != CLAIM_KIND or data.get("claim_id") != claim_id:
            raise ProgramError("corrupt_claim", "claim payload is invalid")
        return data

    def _read_version_unlocked(self, claim_version_id: str) -> dict[str, Any]:
        path = self._version_path(claim_version_id)
        if not path.is_file():
            raise ProgramError(
                "claim_version_not_found",
                "claim version was not found",
                fields=["claim_version_id"],
            )
        data = read_json_object(path, corrupt_code="corrupt_claim")
        if data.get("kind") != CLAIM_VERSION_KIND or data.get("claim_version_id") != claim_version_id:
            raise ProgramError("corrupt_claim", "claim version payload is invalid")
        return data

    def _read_relation_unlocked(self, relation_id: str) -> dict[str, Any]:
        path = self._relation_path(relation_id)
        if not path.is_file():
            raise ProgramError(
                "invalid_relation_id", "relation was not found", fields=["relation_id"]
            )
        data = read_json_object(path, corrupt_code="corrupt_claim")
        if data.get("kind") != CLAIM_RELATION_KIND:
            raise ProgramError("corrupt_claim", "relation payload is invalid")
        return data

    def _write_version_unlocked(self, claim_version_id: str, body: dict[str, Any]) -> None:
        from programs.json_io import atomic_write_json

        path = self._version_path(claim_version_id)
        if path.is_file():
            raise ProgramError(
                "immutable_claim_version",
                "claim versions cannot be overwritten",
                fields=["claim_version_id"],
            )
        atomic_write_json(path, body)

    def _recover_claim_unlocked(self, claim: dict[str, Any]) -> dict[str, Any]:
        path = self._claim_path(str(claim["claim_id"]))
        return recover_pending_if_needed(
            path=path,
            body=claim,
            events_store=self.events,
            program_id=str(claim["program_id"]),
        )

    def _find_supporting_links_unlocked(
        self, program_id: str, claim_id: str, claim_version_id: str
    ) -> list[str]:
        links_root = self.root / program_id / "links"
        if not links_root.is_dir():
            return []
        found: list[str] = []
        for path in sorted(links_root.glob("cel-*.json")):
            try:
                data = read_json_object(path, corrupt_code="corrupt_evidence")
            except ProgramError:
                continue
            if data.get("kind_doc") != "claim_evidence_link":
                continue
            if data.get("claim_id") != claim_id:
                continue
            if data.get("claim_version_id") != claim_version_id:
                continue
            if data.get("polarity") != "supports":
                continue
            if data.get("active") is False:
                continue
            if data.get("link_id"):
                found.append(str(data["link_id"]))
        return found

    def _idempotency_path(self) -> Path:
        return self._idempotency_index_path

    def _load_idem_index_unlocked(self) -> dict[str, Any]:
        path = self._idempotency_path()
        if not path.is_file():
            return {"by_key": {}, "by_hash": {}}
        try:
            data = read_json_object(path, corrupt_code="corrupt_claim")
        except ProgramError:
            return {"by_key": {}, "by_hash": {}}
        if not isinstance(data.get("by_key"), dict):
            data["by_key"] = {}
        if not isinstance(data.get("by_hash"), dict):
            data["by_hash"] = {}
        return data

    def _save_idem_index_unlocked(self, data: dict[str, Any]) -> None:
        from programs.json_io import atomic_write_json

        atomic_write_json(self._idempotency_path(), data)

    def _lookup_idempotency_unlocked(self, program_id: str, key: str) -> str | None:
        index = self._load_idem_index_unlocked()
        entry = index["by_key"].get(f"{program_id}:{key}")
        if isinstance(entry, str):
            return entry
        return None

    def _index_idempotency_unlocked(self, program_id: str, key: str, claim_id: str) -> None:
        index = self._load_idem_index_unlocked()
        index["by_key"][f"{program_id}:{key}"] = claim_id
        self._save_idem_index_unlocked(index)

    def _index_content_hash_unlocked(self, program_id: str, content_hash: str, claim_id: str) -> None:
        index = self._load_idem_index_unlocked()
        index["by_hash"][f"{program_id}:{content_hash}"] = claim_id
        self._save_idem_index_unlocked(index)

    def _find_by_content_hash_unlocked(self, program_id: str, content_hash: str) -> str | None:
        index = self._load_idem_index_unlocked()
        entry = index["by_hash"].get(f"{program_id}:{content_hash}")
        return entry if isinstance(entry, str) else None


def claim_content_hash(statement: str, predicate: dict[str, Any]) -> str:
    obj = {"statement": statement, "predicate": predicate}
    canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _public_claim(
    body: dict[str, Any], *, head_version: dict[str, Any] | None = None
) -> dict[str, Any]:
    out = {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "claim_id": body.get("claim_id"),
        "program_id": body.get("program_id"),
        "status": body.get("status"),
        "head_version_id": body.get("head_version_id"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "created_by": dict(body.get("created_by") or {}),
        "source_attribution": dict(body.get("source_attribution") or {}),
        "evidence_ids": list(body.get("evidence_ids") or []),
        "relation_ids": list(body.get("relation_ids") or []),
        "active_verification_task_id": body.get("active_verification_task_id"),
        "last_decision_id": body.get("last_decision_id"),
        "idempotency_key": body.get("idempotency_key"),
        "metadata": {
            k: v
            for k, v in dict(body.get("metadata") or {}).items()
            if not str(k).startswith("_")
        },
        "entity_version": body.get("entity_version"),
        "audit_pending": bool(body.get("audit_pending")),
    }
    if head_version is not None:
        out["head_version"] = dict(head_version)
    return out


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


def _optional_text(value: object, field: str, *, max_len: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} must be a string", fields=[field])
    clean = value.strip()
    if not clean:
        return None
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _normalise_statement(statement: str) -> str:
    return " ".join(statement.casefold().split())


def _normalise_predicate(raw: object) -> dict[str, Any]:
    if raw is None:
        return {"type": "free_text", "fields": {}}
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "predicate must be an object", fields=["predicate"])
    ptype = raw.get("type", "free_text")
    if ptype not in {"free_text", "structured"}:
        raise ProgramError("invalid_request", "predicate.type is invalid", fields=["predicate"])
    fields = raw.get("fields", {})
    if not isinstance(fields, dict):
        raise ProgramError("invalid_request", "predicate.fields must be an object", fields=["predicate"])
    return {"type": ptype, "fields": dict(fields)}


def _normalise_string_list(raw: object, field: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProgramError("invalid_request", f"{field} must be a list", fields=[field])
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ProgramError("invalid_request", f"{field} entries must be strings", fields=[field])
        out.append(item.strip())
    return out


def _normalise_actor(raw: object) -> dict[str, Any]:
    if raw is None:
        return {
            "actor_kind": "system",
            "seat_id": None,
            "task_id": None,
            "attempt_id": None,
            "run_id": None,
        }
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "created_by must be an object", fields=["created_by"])
    kind = raw.get("actor_kind", "system")
    if kind not in ACTOR_KINDS:
        raise ProgramError("invalid_request", "actor_kind is invalid", fields=["created_by"])
    return {
        "actor_kind": kind,
        "seat_id": raw.get("seat_id"),
        "task_id": raw.get("task_id"),
        "attempt_id": raw.get("attempt_id"),
        "run_id": raw.get("run_id"),
    }


def _normalise_attribution(
    raw: object, *, program_id: str, actor: dict[str, Any]
) -> dict[str, Any]:
    base = {
        "program_id": program_id,
        "task_id": actor.get("task_id"),
        "seat_id": actor.get("seat_id"),
        "attempt_id": actor.get("attempt_id"),
        "run_id": actor.get("run_id"),
        "harvest_from_run_claim_id": None,
    }
    if raw is None:
        return base
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request",
            "source_attribution must be an object",
            fields=["source_attribution"],
        )
    out = dict(base)
    for key in (
        "task_id",
        "seat_id",
        "attempt_id",
        "run_id",
        "harvest_from_run_claim_id",
    ):
        if key in raw:
            out[key] = raw[key]
    out["program_id"] = program_id
    return out


def _normalise_metadata(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "metadata must be an object", fields=["metadata"])
    try:
        encoded = json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise ProgramError(
            "invalid_request", "metadata must be JSON-serialisable", fields=["metadata"]
        ) from exc
    if len(encoded) > 16_384:
        raise ProgramError("invalid_request", "metadata is too large", fields=["metadata"])
    return dict(raw)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
