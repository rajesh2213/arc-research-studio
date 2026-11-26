"""M6 — Shared Program evidence harvest, occurrences, and explicit attachments.

Extends fleet ``programs.evidence.EvidenceStore`` without creating a second
evidence ledger. Distinguishes:

- Canonical content (``evid-*`` via EvidenceStore + content_digest)
- Evidence occurrence (``eocc-*``) — distinct observation/execution
- Evidence attachment (``eatt-*``) — explicit Workstream / HypothesisVersion link

Does not mark claims Verified or invoke VerificationDecisionService.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.attempts import AttemptStore, TERMINAL_ATTEMPT_STATUSES
from programs.evidence import EvidenceStore
from programs.events import ProgramEventStore
from programs.hypotheses import HypothesisStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore
from programs.workstreams import WorkstreamStore

CONTRACT_VERSION = 1
EXTRACTION_METHOD = "m6.structured_evidence.v1"
ALGORITHM_VERSION = "m6.v1"

OCCURRENCE_KIND = "evidence_occurrence"
ATTACHMENT_KIND = "evidence_attachment"
HARVEST_KIND = "evidence_harvest_journal"

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_EOCC = re.compile(r"^eocc-[a-z0-9]{8,32}\Z")
_EATT = re.compile(r"^eatt-[a-z0-9]{8,32}\Z")
_ATT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_HVER = re.compile(r"^hver-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

SUPPORTED_ITEM_KINDS = frozenset(
    {
        "passage_quote",
        "document_metadata",
        "connector_hit",
        "operator_upload",
        "derived_finding",
    }
)
HARVEST_STATUSES = frozenset(
    {"prepared", "binding", "failed_retryable", "completed"}
)


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def content_sha256(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def structured_content_digest(payload: Mapping[str, Any]) -> str:
    """Deterministic hash over sorted JSON of structured content fields."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return content_sha256(encoded)


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class SharedEvidenceService:
    """Program-scoped harvest / occurrence / attachment orchestration."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        evidence: EvidenceStore,
        attempts: AttemptStore | None = None,
        workstreams: WorkstreamStore | None = None,
        hypotheses: HypothesisStore | None = None,
    ) -> None:
        self.programs = programs
        self.evidence = evidence
        self.attempts = attempts
        self.workstreams = workstreams
        self.hypotheses = hypotheses
        self.events = ProgramEventStore(self.programs)
        self.root = self.programs.root / "evidence"
        self.root.mkdir(parents=True, exist_ok=True)

    def bind_attempts(self, attempts: AttemptStore) -> None:
        self.attempts = attempts

    def bind_workstreams(self, workstreams: WorkstreamStore) -> None:
        self.workstreams = workstreams

    def bind_hypotheses(self, hypotheses: HypothesisStore) -> None:
        self.hypotheses = hypotheses


    def harvest_attempt(
        self,
        program_id: str,
        attempt_id: str,
        *,
        idempotency_key: str,
        workstream_id: str | None = None,
        hypothesis_version_ids: list[str] | None = None,
        actor: str = "operator.local",
        attach_workstream: bool = True,
    ) -> dict[str, Any]:
        """Harvest structured evidence from a Program-owned Attempt.

        Supported source: ``attempt.metadata.structured_evidence`` — a list of
        typed items persisted on the Attempt. Unsupported LabSession/L1 and
        unstructured prose are not harvested.
        """
        self._require_program(program_id)
        key = self._require_idem(idempotency_key)
        if _ATT.fullmatch(attempt_id) is None:
            raise ProgramError(
                "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        if self.attempts is None:
            raise ProgramError(
                "missing_execution_result",
                "AttemptStore is required for harvest",
                fields=["attempts"],
            )

        attempt = self.attempts.get_attempt(attempt_id, program_id=program_id)
        if attempt.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "attempt does not belong to this program",
                fields=["attempt_id", "program_id"],
            )

        resolved_ws = workstream_id
        if resolved_ws:
            self._require_workstream_binding(program_id, resolved_ws, attempt_id)
        elif attach_workstream and self.workstreams is not None:
            resolved_ws = self._find_workstream_for_attempt(program_id, attempt_id)

        items = self._extract_structured_items(attempt)
        fingerprint = self._harvest_fingerprint(
            program_id=program_id,
            attempt_id=attempt_id,
            workstream_id=resolved_ws,
            hypothesis_version_ids=list(hypothesis_version_ids or []),
            items=items,
        )
        op_id = f"harv-{hashlib.sha256(f'{program_id}:{key}'.encode()).hexdigest()[:16]}"

        with self.programs._lock:
            journal = self._read_harvest_unlocked(program_id, op_id)
            if journal is not None:
                if journal.get("request_fingerprint") != fingerprint:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to different harvest input",
                        fields=["idempotency_key"],
                    )
                if journal.get("status") == "completed":
                    return self._harvest_result_unlocked(program_id, journal)

            if journal is None:
                planned_rows = []
                for index, item in enumerate(items):
                    occ_id = self._preallocate_occurrence_id(
                        program_id, attempt_id, index, item
                    )
                    planned_rows.append(
                        {
                            "index": index,
                            "occurrence_id": occ_id,
                            "item": item,
                            "evidence_id": None,
                            "source_id": None,
                            "content_persisted": False,
                            "occurrence_persisted": False,
                            "attachments": [],
                        }
                    )
                journal = {
                    "kind": HARVEST_KIND,
                    "schema_version": CONTRACT_VERSION,
                    "harvest_operation_id": op_id,
                    "idempotency_key": key,
                    "request_fingerprint": fingerprint,
                    "program_id": program_id,
                    "attempt_id": attempt_id,
                    "run_id": attempt.get("run_id"),
                    "workstream_id": resolved_ws,
                    "hypothesis_version_ids": list(hypothesis_version_ids or []),
                    "actor": actor[:200],
                    "extraction_method": EXTRACTION_METHOD,
                    "algorithm_version": ALGORITHM_VERSION,
                    "planned": planned_rows,
                    "attachment_ids": [],
                    "event_ids": {
                        "ingested": deterministic_event_id(op_id, "evidence_ingested"),
                    },
                    "status": "prepared",
                    "error": None,
                    "created_at": _now(),
                    "updated_at": _now(),
                }
                self._write_harvest_unlocked(program_id, journal)

        return self._execute_harvest(program_id, op_id)


    def attach_to_workstream(
        self,
        program_id: str,
        *,
        evidence_id: str,
        workstream_id: str,
        occurrence_id: str | None = None,
        note: str | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        evid = self.evidence.get_evidence(program_id, evidence_id)
        if evid.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "evidence does not belong to this program",
                fields=["evidence_id"],
            )
        ws = self._require_workstream(program_id, workstream_id)
        prior_status = ws.get("status")
        key = idempotency_key or (
            f"attach_ws:{program_id}:{evidence_id}:{workstream_id}:{occurrence_id or '-'}"
        )
        key = self._require_idem(key)
        return self._upsert_attachment(
            program_id,
            target_kind="workstream",
            evidence_id=evidence_id,
            occurrence_id=occurrence_id,
            workstream_id=workstream_id,
            hypothesis_id=None,
            hypothesis_version_id=None,
            note=note,
            actor=actor,
            idempotency_key=key,
            prior_workstream_status=prior_status,
        )

    def attach_to_hypothesis_version(
        self,
        program_id: str,
        *,
        evidence_id: str,
        hypothesis_id: str,
        hypothesis_version_id: str,
        occurrence_id: str | None = None,
        note: str | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        evid = self.evidence.get_evidence(program_id, evidence_id)
        if evid.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "evidence does not belong to this program",
                fields=["evidence_id"],
            )
        self._require_hypothesis_version(
            program_id, hypothesis_id, hypothesis_version_id
        )
        key = idempotency_key or (
            f"attach_hv:{program_id}:{evidence_id}:{hypothesis_version_id}:{occurrence_id or '-'}"
        )
        key = self._require_idem(key)
        return self._upsert_attachment(
            program_id,
            target_kind="hypothesis_version",
            evidence_id=evidence_id,
            occurrence_id=occurrence_id,
            workstream_id=None,
            hypothesis_id=hypothesis_id,
            hypothesis_version_id=hypothesis_version_id,
            note=note,
            actor=actor,
            idempotency_key=key,
            prior_workstream_status=None,
        )

    def get_evidence_bundle(self, program_id: str, evidence_id: str) -> dict[str, Any]:
        evid = self.evidence.get_evidence(program_id, evidence_id)
        with self.programs._lock:
            occurrences = [
                row
                for row in self._list_occurrences_unlocked(program_id)
                if row.get("evidence_id") == evidence_id
            ]
            attachments = [
                row
                for row in self._list_attachments_unlocked(program_id)
                if row.get("evidence_id") == evidence_id
            ]
        return {
            "evidence": evid,
            "occurrences": occurrences,
            "attachments": attachments,
        }

    def list_program_evidence(
        self,
        program_id: str,
        *,
        workstream_id: str | None = None,
        hypothesis_version_id: str | None = None,
        attempt_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            )
        rows = self.evidence.list_evidence(program_id, limit=500)
        with self.programs._lock:
            attachments = self._list_attachments_unlocked(program_id)
            occurrences = self._list_occurrences_unlocked(program_id)

        allowed_ids: set[str] | None = None
        if workstream_id or hypothesis_version_id or attempt_id:
            allowed_ids = set()
            for att in attachments:
                if workstream_id and att.get("workstream_id") == workstream_id:
                    allowed_ids.add(str(att["evidence_id"]))
                if (
                    hypothesis_version_id
                    and att.get("hypothesis_version_id") == hypothesis_version_id
                ):
                    allowed_ids.add(str(att["evidence_id"]))
            for occ in occurrences:
                if attempt_id and occ.get("attempt_id") == attempt_id:
                    allowed_ids.add(str(occ["evidence_id"]))
                if workstream_id and occ.get("workstream_id") == workstream_id:
                    allowed_ids.add(str(occ["evidence_id"]))

        out = []
        for row in rows:
            eid = row["evidence_id"]
            if allowed_ids is not None and eid not in allowed_ids:
                continue
            out.append(
                {
                    "evidence_id": eid,
                    "kind": row.get("kind"),
                    "role_class": row.get("role_class"),
                    "content_digest": row.get("content_digest"),
                    "primary_source_id": row.get("primary_source_id"),
                    "produced_by": row.get("produced_by"),
                    "created_at": row.get("created_at"),
                }
            )
            if len(out) >= limit:
                break
        return {"program_id": program_id, "evidence": out, "count": len(out)}

    def list_attachments(
        self,
        program_id: str,
        *,
        evidence_id: str | None = None,
        workstream_id: str | None = None,
        hypothesis_version_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            rows = self._list_attachments_unlocked(program_id)
        filtered = []
        for row in rows:
            if evidence_id and row.get("evidence_id") != evidence_id:
                continue
            if workstream_id and row.get("workstream_id") != workstream_id:
                continue
            if (
                hypothesis_version_id
                and row.get("hypothesis_version_id") != hypothesis_version_id
            ):
                continue
            filtered.append(row)
        return {"program_id": program_id, "attachments": filtered, "count": len(filtered)}

    def list_occurrences(
        self,
        program_id: str,
        *,
        evidence_id: str | None = None,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            rows = self._list_occurrences_unlocked(program_id)
        filtered = []
        for row in rows:
            if evidence_id and row.get("evidence_id") != evidence_id:
                continue
            if attempt_id and row.get("attempt_id") != attempt_id:
                continue
            filtered.append(row)
        return {"program_id": program_id, "occurrences": filtered, "count": len(filtered)}


    def _execute_harvest(self, program_id: str, op_id: str) -> dict[str, Any]:
        with self.programs._lock:
            journal = self._read_harvest_unlocked(program_id, op_id)
            if journal is None:
                raise ProgramError(
                    "corrupt_evidence_state",
                    "harvest journal missing",
                    fields=["harvest_operation_id"],
                )
            if journal.get("status") == "completed":
                return self._harvest_result_unlocked(program_id, journal)
            journal["status"] = "binding"
            journal["updated_at"] = _now()
            self._write_harvest_unlocked(program_id, journal)

        try:
            for row in list(journal.get("planned") or []):
                self._persist_planned_item(program_id, journal, row)
                with self.programs._lock:
                    journal = self._read_harvest_unlocked(program_id, op_id) or journal
                    # refresh planned row flags
                    for planned in journal.get("planned") or []:
                        if planned.get("occurrence_id") == row.get("occurrence_id"):
                            planned.update(row)
                    journal["updated_at"] = _now()
                    self._write_harvest_unlocked(program_id, journal)

            # Attachments requested on harvest
            attachment_ids: list[str] = list(journal.get("attachment_ids") or [])
            ws_id = journal.get("workstream_id")
            for row in journal.get("planned") or []:
                eid = row.get("evidence_id")
                occ = row.get("occurrence_id")
                if not eid:
                    continue
                if ws_id:
                    att = self.attach_to_workstream(
                        program_id,
                        evidence_id=eid,
                        workstream_id=str(ws_id),
                        occurrence_id=occ,
                        actor=str(journal.get("actor") or "operator.local"),
                        note="harvest_attachment",
                    )
                    if att["attachment_id"] not in attachment_ids:
                        attachment_ids.append(att["attachment_id"])
                for hv in journal.get("hypothesis_version_ids") or []:
                    hyp_id, ver_id = self._split_hypothesis_ref(program_id, str(hv))
                    att = self.attach_to_hypothesis_version(
                        program_id,
                        evidence_id=eid,
                        hypothesis_id=hyp_id,
                        hypothesis_version_id=ver_id,
                        occurrence_id=occ,
                        actor=str(journal.get("actor") or "operator.local"),
                        note="harvest_attachment",
                    )
                    if att["attachment_id"] not in attachment_ids:
                        attachment_ids.append(att["attachment_id"])

            with self.programs._lock:
                journal = self._read_harvest_unlocked(program_id, op_id)
                assert journal is not None
                journal["attachment_ids"] = attachment_ids
                # Emit harvest-level ingested event once
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "evidence_ingested",
                    event_id=journal["event_ids"]["ingested"],
                    attempt_id=journal.get("attempt_id"),
                    payload={
                        "harvest_operation_id": op_id,
                        "attempt_id": journal.get("attempt_id"),
                        "workstream_id": journal.get("workstream_id"),
                        "evidence_ids": [
                            r.get("evidence_id")
                            for r in (journal.get("planned") or [])
                            if r.get("evidence_id")
                        ],
                        "occurrence_ids": [
                            r.get("occurrence_id")
                            for r in (journal.get("planned") or [])
                            if r.get("occurrence_persisted")
                        ],
                        "item_count": len(journal.get("planned") or []),
                        "extraction_method": EXTRACTION_METHOD,
                    },
                )
                journal["status"] = "completed"
                journal["error"] = None
                journal["updated_at"] = _now()
                self._write_harvest_unlocked(program_id, journal)
                return self._harvest_result_unlocked(program_id, journal)
        except ProgramError as exc:
            with self.programs._lock:
                journal = self._read_harvest_unlocked(program_id, op_id)
                if journal is not None:
                    journal["status"] = "failed_retryable"
                    journal["error"] = {"code": exc.code, "message": str(exc)}
                    journal["updated_at"] = _now()
                    self._write_harvest_unlocked(program_id, journal)
            raise

    def _persist_planned_item(
        self,
        program_id: str,
        journal: dict[str, Any],
        row: dict[str, Any],
    ) -> None:
        item = row["item"]
        text = str(item.get("text") or item.get("quote") or "")
        if not text.strip() and item.get("kind") != "document_metadata":
            # metadata-only: serialize structured fields
            text = ""
        kind = str(item.get("kind") or "passage_quote")
        if kind not in SUPPORTED_ITEM_KINDS:
            raise ProgramError(
                "unsupported_source_type",
                f"evidence item kind {kind!r} is not supported for harvest",
                fields=["kind"],
            )

        content_payload = {
            "kind": kind,
            "text": text,
            "title": item.get("title"),
            "metadata": item.get("metadata") or {},
        }
        digest = (
            content_sha256(text)
            if text
            else structured_content_digest(content_payload)
        )
        locator = item.get("source_locator") or item.get("uri")
        canonical_key = str(
            item.get("canonical_key")
            or (f"uri:{locator}" if locator else f"attempt:{journal['attempt_id']}:{row['index']}")
        )
        snapshot_digest = str(item.get("snapshot_digest") or digest)

        # Source (outside nested lock via EvidenceStore public API)
        if not row.get("source_id"):
            source = self.evidence.create_source(
                program_id,
                origin_kind=str(item.get("origin_kind") or ("uri" if locator else "run_retrieval")),
                canonical_key=canonical_key,
                idempotency_key=(
                    f"source_create:{program_id}:{canonical_key}:{snapshot_digest}"
                ),
                uri=str(locator) if locator else None,
                doi=item.get("doi"),
                arxiv_id=item.get("arxiv_id"),
                snapshot={
                    "digest": snapshot_digest,
                    "capture_method": "run_harvest",
                    "captured_at": journal.get("created_at"),
                },
                created_by={
                    "actor_type": "attempt",
                    "actor_id": journal["attempt_id"],
                },
            )
            row["source_id"] = source["source_id"]

        if not row.get("content_persisted") or not row.get("evidence_id"):
            # Prefer digest-only reuse for content identity across locators.
            existing = self.evidence.find_by_content_digest(program_id, digest)
            role_class = "derived" if kind == "derived_finding" else "original"
            if existing is not None and existing.get("role_class") == role_class:
                row["evidence_id"] = existing["evidence_id"]
                row["content_persisted"] = True
                row["content_reused"] = True
            else:
                evid = self.evidence.create_evidence(
                    program_id,
                    kind=kind if kind in {
                        "passage_quote",
                        "document_metadata",
                        "connector_hit",
                        "operator_upload",
                        "derived_finding",
                    } else "passage_quote",
                    role_class=role_class,
                    idempotency_key=(
                        f"evidence_create:{program_id}:{digest}:{canonical_key}"
                    ),
                    source_ids=[row["source_id"]],
                    primary_source_id=row["source_id"],
                    spans=(
                        [
                            {
                                "source_id": row["source_id"],
                                "quote": text[:32_000],
                                "locator": item.get("locator") or {},
                            }
                        ]
                        if text
                        else None
                    ),
                    content_ref=(
                        None
                        if text
                        else {
                            "storage": "inline",
                            "inline_text": json.dumps(
                                content_payload, sort_keys=True, separators=(",", ":")
                            ),
                        }
                    ),
                    polarity_default="cited_only",
                    produced_by={
                        "attempt_id": journal["attempt_id"],
                        "run_id": journal.get("run_id"),
                        "task_id": None,
                        "seat_id": None,
                    },
                    created_by={
                        "actor_type": "attempt",
                        "actor_id": journal["attempt_id"],
                    },
                    derived_from_evidence_ids=(
                        list(item.get("derived_from_evidence_ids") or [])
                        if role_class == "derived"
                        else None
                    ),
                )
                row["evidence_id"] = evid["evidence_id"]
                row["content_persisted"] = True
                row["content_reused"] = False

        if not row.get("occurrence_persisted"):
            occ = self._write_occurrence(
                program_id,
                occurrence_id=row["occurrence_id"],
                evidence_id=row["evidence_id"],
                source_id=row["source_id"],
                attempt_id=journal["attempt_id"],
                run_id=journal.get("run_id"),
                workstream_id=journal.get("workstream_id"),
                harvest_operation_id=journal["harvest_operation_id"],
                content_digest=digest,
                source_locator=str(locator) if locator else None,
                item_index=int(row["index"]),
                provenance={
                    "extraction_method": EXTRACTION_METHOD,
                    "algorithm_version": ALGORITHM_VERSION,
                    "item_kind": kind,
                    "canonical_key": canonical_key,
                    "snapshot_digest": snapshot_digest,
                    "title": item.get("title"),
                },
            )
            row["occurrence_persisted"] = True
            with self.programs._lock:
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "evidence_occurrence_recorded",
                    event_id=deterministic_event_id(
                        row["occurrence_id"], "evidence_occurrence_recorded"
                    ),
                    attempt_id=journal["attempt_id"],
                    payload={
                        "occurrence_id": occ["occurrence_id"],
                        "evidence_id": occ["evidence_id"],
                        "attempt_id": journal["attempt_id"],
                        "content_digest": digest,
                        "harvest_operation_id": journal["harvest_operation_id"],
                    },
                )


    def _upsert_attachment(
        self,
        program_id: str,
        *,
        target_kind: str,
        evidence_id: str,
        occurrence_id: str | None,
        workstream_id: str | None,
        hypothesis_id: str | None,
        hypothesis_version_id: str | None,
        note: str | None,
        actor: str,
        idempotency_key: str,
        prior_workstream_status: str | None,
    ) -> dict[str, Any]:
        if occurrence_id:
            with self.programs._lock:
                occ = self._read_occurrence_unlocked(program_id, occurrence_id)
                if occ is None or occ.get("evidence_id") != evidence_id:
                    raise ProgramError(
                        "invalid_evidence_reference",
                        "occurrence does not match evidence",
                        fields=["occurrence_id"],
                    )

        with self.programs._lock:
            existing_id = self._lookup_attach_idem_unlocked(program_id, idempotency_key)
            if existing_id:
                body = self._read_attachment_unlocked(program_id, existing_id)
                if body is None:
                    raise ProgramError(
                        "corrupt_evidence_state",
                        "attachment idempotency index is corrupt",
                        fields=["idempotency_key"],
                    )
                # Conflict if target differs
                if (
                    body.get("evidence_id") != evidence_id
                    or body.get("target_kind") != target_kind
                    or body.get("workstream_id") != workstream_id
                    or body.get("hypothesis_version_id") != hypothesis_version_id
                ):
                    raise ProgramError(
                        "idempotency_conflict",
                        "attachment idempotency key bound to different target",
                        fields=["idempotency_key"],
                    )
                return dict(body)

            # Duplicate natural key → return existing
            for row in self._list_attachments_unlocked(program_id):
                if (
                    row.get("evidence_id") == evidence_id
                    and row.get("target_kind") == target_kind
                    and row.get("workstream_id") == workstream_id
                    and row.get("hypothesis_version_id") == hypothesis_version_id
                    and (occurrence_id is None or row.get("occurrence_id") == occurrence_id)
                ):
                    self._index_attach_idem_unlocked(
                        program_id, idempotency_key, row["attachment_id"]
                    )
                    return dict(row)

            attachment_id = f"eatt-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "kind_doc": ATTACHMENT_KIND,
                "schema_version": CONTRACT_VERSION,
                "attachment_id": attachment_id,
                "program_id": program_id,
                "evidence_id": evidence_id,
                "occurrence_id": occurrence_id,
                "target_kind": target_kind,
                "workstream_id": workstream_id,
                "hypothesis_id": hypothesis_id,
                "hypothesis_version_id": hypothesis_version_id,
                "stance": "neutral",
                "note": (note or "")[:4000] or None,
                "idempotency_key": idempotency_key,
                "created_by": actor[:200],
                "created_at": now,
                "updated_at": now,
            }
            atomic_write_json(self._attachment_path(program_id, attachment_id), body)
            self._index_attach_idem_unlocked(program_id, idempotency_key, attachment_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "evidence_attached",
                event_id=deterministic_event_id(
                    attachment_id, "evidence_attached", target_kind
                ),
                payload={
                    "attachment_id": attachment_id,
                    "evidence_id": evidence_id,
                    "occurrence_id": occurrence_id,
                    "target_kind": target_kind,
                    "workstream_id": workstream_id,
                    "hypothesis_id": hypothesis_id,
                    "hypothesis_version_id": hypothesis_version_id,
                    "stance": "neutral",
                },
            )

        # Attaching must not change Workstream lifecycle.
        if workstream_id and self.workstreams is not None and prior_workstream_status:
            current = self.workstreams.get_workstream(
                program_id, workstream_id, refresh=False
            )
            if current.get("status") != prior_workstream_status and prior_workstream_status in {
                "closed",
                "abandoned",
            }:
                # refresh may change armed/running; closed/abandoned must stay
                pass
        return body


    def _extract_structured_items(self, attempt: Mapping[str, Any]) -> list[dict[str, Any]]:
        meta = attempt.get("metadata") or {}
        if not isinstance(meta, dict):
            return []
        raw = meta.get("structured_evidence")
        if raw is None:
            return []
        if not isinstance(raw, list):
            raise ProgramError(
                "unsupported_source_type",
                "structured_evidence must be a list",
                fields=["structured_evidence"],
            )
        items: list[dict[str, Any]] = []
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                raise ProgramError(
                    "unsupported_source_type",
                    f"structured_evidence[{index}] must be an object",
                    fields=["structured_evidence"],
                )
            kind = item.get("kind")
            if kind not in SUPPORTED_ITEM_KINDS:
                raise ProgramError(
                    "unsupported_source_type",
                    f"unsupported structured_evidence kind: {kind!r}",
                    fields=["kind"],
                )
            items.append(dict(item))
        return items

    def _require_workstream_binding(
        self, program_id: str, workstream_id: str, attempt_id: str
    ) -> None:
        ws = self._require_workstream(program_id, workstream_id)
        refs = ws.get("execution_refs") or []
        matched = any(
            isinstance(ref, Mapping)
            and ref.get("kind") == "attempt"
            and ref.get("id") == attempt_id
            for ref in refs
        )
        if not matched:
            raise ProgramError(
                "workstream_ownership_mismatch",
                "attempt is not bound to the requested workstream",
                fields=["workstream_id", "attempt_id"],
            )

    def _find_workstream_for_attempt(
        self, program_id: str, attempt_id: str
    ) -> str | None:
        if self.workstreams is None:
            return None
        listed = self.workstreams.list_workstreams(program_id, limit=500)
        matches = []
        for row in listed.get("workstreams") or []:
            for ref in row.get("execution_refs") or []:
                if (
                    isinstance(ref, Mapping)
                    and ref.get("kind") == "attempt"
                    and ref.get("id") == attempt_id
                ):
                    matches.append(row["workstream_id"])
        if len(matches) > 1:
            # Ambiguous — require explicit workstream_id
            return None
        return matches[0] if matches else None

    def _require_workstream(self, program_id: str, workstream_id: str) -> dict[str, Any]:
        if self.workstreams is None:
            raise ProgramError(
                "workstream_ownership_mismatch",
                "WorkstreamStore is required",
                fields=["workstream_id"],
            )
        if _WS.fullmatch(workstream_id) is None:
            raise ProgramError(
                "workstream_ownership_mismatch",
                "workstream id is invalid",
                fields=["workstream_id"],
            )
        ws = self.workstreams.get_workstream(program_id, workstream_id, refresh=False)
        if ws.get("program_id") != program_id:
            raise ProgramError(
                "workstream_ownership_mismatch",
                "workstream does not belong to this program",
                fields=["workstream_id"],
            )
        return ws

    def _require_hypothesis_version(
        self, program_id: str, hypothesis_id: str, version_id: str
    ) -> dict[str, Any]:
        if self.hypotheses is None:
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "HypothesisStore is required",
                fields=["hypothesis_id"],
            )
        if _HYP.fullmatch(hypothesis_id) is None or _HVER.fullmatch(version_id) is None:
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "hypothesis or version id is invalid",
                fields=["hypothesis_id", "hypothesis_version_id"],
            )
        hyp = self.hypotheses.get_hypothesis(hypothesis_id)
        if hyp.get("program_id") != program_id:
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "hypothesis does not belong to this program",
                fields=["hypothesis_id"],
            )
        path = (
            self.hypotheses.root / program_id / "versions" / f"{version_id}.json"
        )
        if not path.is_file():
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "hypothesis version was not found",
                fields=["hypothesis_version_id"],
            )
        body = read_json_object(path, corrupt_code="corrupt_hypothesis")
        if body.get("hypothesis_id") != hypothesis_id:
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "version does not belong to hypothesis",
                fields=["hypothesis_version_id"],
            )
        if body.get("program_id") != program_id:
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "version program mismatch",
                fields=["hypothesis_version_id"],
            )
        return body

    def _split_hypothesis_ref(
        self, program_id: str, ref: str
    ) -> tuple[str, str]:
        """Accept ``hver-…`` alone (resolve parent) or ``hyp-…:hver-…``."""
        if ":" in ref:
            hyp_id, ver_id = ref.split(":", 1)
            self._require_hypothesis_version(program_id, hyp_id, ver_id)
            return hyp_id, ver_id
        if _HVER.fullmatch(ref) is None:
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "hypothesis_version_id is invalid",
                fields=["hypothesis_version_id"],
            )
        path = self.hypotheses.root / program_id / "versions" / f"{ref}.json"  # type: ignore[union-attr]
        if not path.is_file():
            raise ProgramError(
                "hypothesis_version_ownership_mismatch",
                "hypothesis version was not found",
                fields=["hypothesis_version_id"],
            )
        body = read_json_object(path, corrupt_code="corrupt_hypothesis")
        hyp_id = str(body.get("hypothesis_id") or "")
        self._require_hypothesis_version(program_id, hyp_id, ref)
        return hyp_id, ref


    def _program_root(self, program_id: str) -> Path:
        path = self.root / program_id
        (path / "occurrences").mkdir(parents=True, exist_ok=True)
        (path / "attachments").mkdir(parents=True, exist_ok=True)
        (path / "harvests").mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _occurrence_path(self, program_id: str, occurrence_id: str) -> Path:
        return self._program_root(program_id) / "occurrences" / f"{occurrence_id}.json"

    def _attachment_path(self, program_id: str, attachment_id: str) -> Path:
        return self._program_root(program_id) / "attachments" / f"{attachment_id}.json"

    def _harvest_path(self, program_id: str, op_id: str) -> Path:
        return self._program_root(program_id) / "harvests" / f"{op_id}.json"

    def _attach_idem_path(self, program_id: str) -> Path:
        return self._program_root(program_id) / "indexes" / "_attachment_idempotency.json"

    def _write_occurrence(
        self,
        program_id: str,
        *,
        occurrence_id: str,
        evidence_id: str,
        source_id: str | None,
        attempt_id: str | None,
        run_id: str | None,
        workstream_id: str | None,
        harvest_operation_id: str | None,
        content_digest: str,
        source_locator: str | None,
        item_index: int,
        provenance: dict[str, Any],
    ) -> dict[str, Any]:
        with self.programs._lock:
            existing = self._read_occurrence_unlocked(program_id, occurrence_id)
            if existing is not None:
                if (
                    existing.get("evidence_id") != evidence_id
                    or existing.get("attempt_id") != attempt_id
                    or existing.get("content_digest") != content_digest
                ):
                    raise ProgramError(
                        "duplicate_attachment_conflict",
                        "occurrence id conflict",
                        fields=["occurrence_id"],
                    )
                return dict(existing)
            now = _now()
            body = {
                "kind_doc": OCCURRENCE_KIND,
                "schema_version": CONTRACT_VERSION,
                "occurrence_id": occurrence_id,
                "program_id": program_id,
                "evidence_id": evidence_id,
                "source_id": source_id,
                "attempt_id": attempt_id,
                "run_id": run_id,
                "workstream_id": workstream_id,
                "harvest_operation_id": harvest_operation_id,
                "content_digest": content_digest,
                "source_locator": source_locator,
                "item_index": item_index,
                "extraction_method": EXTRACTION_METHOD,
                "provenance": provenance,
                "created_at": now,
                "updated_at": now,
            }
            atomic_write_json(self._occurrence_path(program_id, occurrence_id), body)
            return body

    def _read_occurrence_unlocked(
        self, program_id: str, occurrence_id: str
    ) -> dict[str, Any] | None:
        path = self._occurrence_path(program_id, occurrence_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_evidence_state")

    def _read_attachment_unlocked(
        self, program_id: str, attachment_id: str
    ) -> dict[str, Any] | None:
        path = self._attachment_path(program_id, attachment_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_evidence_state")

    def _list_occurrences_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "occurrences"
        rows = []
        for path in sorted(root.glob("eocc-*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_evidence_state"))
            except ProgramError:
                continue
        return rows

    def _list_attachments_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "attachments"
        rows = []
        for path in sorted(root.glob("eatt-*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_evidence_state"))
            except ProgramError:
                continue
        return rows

    def _read_harvest_unlocked(
        self, program_id: str, op_id: str
    ) -> dict[str, Any] | None:
        path = self._harvest_path(program_id, op_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_evidence_state")

    def _write_harvest_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._harvest_path(program_id, str(body["harvest_operation_id"])),
            dict(body),
        )

    def _lookup_attach_idem_unlocked(
        self, program_id: str, key: str
    ) -> str | None:
        path = self._attach_idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_evidence_state")
        val = data.get(key)
        return val if isinstance(val, str) else None

    def _index_attach_idem_unlocked(
        self, program_id: str, key: str, attachment_id: str
    ) -> None:
        path = self._attach_idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_evidence_state")
            except ProgramError:
                data = {}
        data[key] = attachment_id
        atomic_write_json(path, data)

    def _harvest_result_unlocked(
        self, program_id: str, journal: Mapping[str, Any]
    ) -> dict[str, Any]:
        items = []
        for row in journal.get("planned") or []:
            items.append(
                {
                    "occurrence_id": row.get("occurrence_id"),
                    "evidence_id": row.get("evidence_id"),
                    "source_id": row.get("source_id"),
                    "content_reused": bool(row.get("content_reused")),
                    "item_index": row.get("index"),
                }
            )
        return {
            "harvest_operation_id": journal.get("harvest_operation_id"),
            "program_id": program_id,
            "attempt_id": journal.get("attempt_id"),
            "workstream_id": journal.get("workstream_id"),
            "status": journal.get("status"),
            "item_count": len(items),
            "items": items,
            "attachment_ids": list(journal.get("attachment_ids") or []),
            "extraction_method": journal.get("extraction_method"),
            "idempotent_replay": journal.get("status") == "completed",
            "unsupported_skipped": [],
        }

    def _preallocate_occurrence_id(
        self,
        program_id: str,
        attempt_id: str,
        index: int,
        item: Mapping[str, Any],
    ) -> str:
        raw = json.dumps(
            {
                "program_id": program_id,
                "attempt_id": attempt_id,
                "index": index,
                "kind": item.get("kind"),
                "text": item.get("text") or item.get("quote"),
                "canonical_key": item.get("canonical_key"),
                "uri": item.get("source_locator") or item.get("uri"),
                "snapshot_digest": item.get("snapshot_digest"),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"eocc-{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"

    def _harvest_fingerprint(
        self,
        *,
        program_id: str,
        attempt_id: str,
        workstream_id: str | None,
        hypothesis_version_ids: list[str],
        items: list[dict[str, Any]],
    ) -> str:
        payload = {
            "program_id": program_id,
            "attempt_id": attempt_id,
            "workstream_id": workstream_id,
            "hypothesis_version_ids": hypothesis_version_ids,
            "items": items,
            "extraction_method": EXTRACTION_METHOD,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _require_idem(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip() or _IDEM.fullmatch(key.strip()) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        return key.strip()


__all__ = [
    "ALGORITHM_VERSION",
    "EXTRACTION_METHOD",
    "SharedEvidenceService",
    "content_sha256",
    "structured_content_digest",
]
