"""VerificationResult persistence (F4-3A) — immutable structured Attempt outcomes."""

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
    atomic_write_json,
    draft_pending_event,
    mutate_with_outbox,
    read_json_object,
    recover_pending_if_needed,
)
from programs.store import ProgramError, ProgramStore

_VRES = re.compile(r"^vres-[a-z0-9]{8,32}\Z")
_CLAIM = re.compile(r"^claim-[a-z0-9]{8,32}\Z")
_CVER = re.compile(r"^cver-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")
_ATT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_IASS = re.compile(r"^iass-[a-z0-9]{8,32}\Z")

FINDINGS = frozenset(
    {"support", "refute", "insufficient_evidence", "error", "timeout"}
)
RESULT_KIND = "verification_result"
RESULT_SCHEMA_VERSION = 1


def digest_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


class VerificationResultStore:
    """Immutable VerificationResult documents under programs/claims/verification_results/."""

    def __init__(self, workspace_root: Path | ProgramStore) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.root = self.programs.root / "claims" / "verification_results"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self._idem_path = (
            self.programs.root / "claims" / "_verification_result_idempotency.json"
        )

    def submit_result(
        self,
        *,
        program_id: str,
        claim_id: str,
        claim_version_id: str,
        verification_task_id: str,
        verification_attempt_id: str,
        mechanism_id: str,
        finding: str,
        evidence_considered: list[dict[str, Any]] | None = None,
        inputs_digest: str,
        assembled_context_digest: str,
        input_manifest_digest: str,
        outputs_digest: str | None = None,
        seat_id: str | None = None,
        run_id: str | None = None,
        confidence: float | None = None,
        uncertainty: str | None = None,
        notes: str | None = None,
        independence_assessment_id: str | None = None,
        policy_id: str = "iv-policy-v1",
        policy_version: str = "1.0.0",
        idempotency_key: str,
        created_by: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a VerificationResult. Does **not** mutate Claim status."""
        if finding not in FINDINGS:
            raise ProgramError(
                "invalid_request",
                "finding must be support|refute|insufficient_evidence|error|timeout",
                fields=["finding"],
            )
        if not isinstance(mechanism_id, str) or not mechanism_id.strip():
            raise ProgramError(
                "invalid_request", "mechanism_id is required", fields=["mechanism_id"]
            )
        for label, value, pattern in (
            ("claim_id", claim_id, _CLAIM),
            ("claim_version_id", claim_version_id, _CVER),
            ("verification_task_id", verification_task_id, _TASK),
            ("verification_attempt_id", verification_attempt_id, _ATT),
        ):
            if not isinstance(value, str) or pattern.fullmatch(value) is None:
                raise ProgramError(
                    "invalid_request", f"{label} is invalid", fields=[label]
                )
        for label, digest in (
            ("inputs_digest", inputs_digest),
            ("assembled_context_digest", assembled_context_digest),
            ("input_manifest_digest", input_manifest_digest),
        ):
            if not isinstance(digest, str) or not digest.startswith("sha256:"):
                raise ProgramError(
                    "invalid_request", f"{label} must be sha256:…", fields=[label]
                )
        if independence_assessment_id is not None and (
            not isinstance(independence_assessment_id, str)
            or _IASS.fullmatch(independence_assessment_id) is None
        ):
            raise ProgramError(
                "invalid_request",
                "independence_assessment_id is invalid",
                fields=["independence_assessment_id"],
            )
        if not isinstance(idempotency_key, str) or not idempotency_key.strip():
            raise ProgramError(
                "invalid_request",
                "idempotency_key is required",
                fields=["idempotency_key"],
            )
        evidence = list(evidence_considered or [])
        actor = _normalise_created_by(created_by, seat_id=seat_id, attempt_id=verification_attempt_id)

        with self.programs._lock:
            existing = self._lookup_idem_unlocked(program_id, idempotency_key)
            if existing:
                body = self._read_unlocked(existing)
                # Same key + different attempt/inputs → conflict
                if (
                    body.get("verification_attempt_id") != verification_attempt_id
                    or body.get("inputs_digest") != inputs_digest
                ):
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to different result body",
                        fields=["idempotency_key"],
                    )
                return self._public(body)

            # Also idempotent on (attempt_id, inputs_digest)
            by_attempt = self._find_by_attempt_inputs_unlocked(
                verification_attempt_id, inputs_digest
            )
            if by_attempt is not None:
                return self._public(by_attempt)

            result_id = f"vres-{uuid.uuid4().hex[:16]}"
            payload_for_outputs = {
                "finding": finding,
                "mechanism_id": mechanism_id,
                "evidence_considered": evidence,
                "confidence": confidence,
                "notes": notes,
            }
            out_digest = outputs_digest or digest_canonical(payload_for_outputs)
            now = _now()
            body = {
                "kind": RESULT_KIND,
                "schema_version": RESULT_SCHEMA_VERSION,
                "verification_result_id": result_id,
                "program_id": program_id,
                "claim_id": claim_id,
                "claim_version_id": claim_version_id,
                "verification_task_id": verification_task_id,
                "verification_attempt_id": verification_attempt_id,
                "seat_id": seat_id,
                "run_id": run_id,
                "mechanism_id": mechanism_id.strip(),
                "finding": finding,
                "confidence": confidence,
                "evidence_considered": evidence,
                "inputs_digest": inputs_digest,
                "assembled_context_digest": assembled_context_digest,
                "input_manifest_digest": input_manifest_digest,
                "outputs_digest": out_digest,
                "uncertainty": uncertainty,
                "notes": notes,
                "independence_assessment_id": independence_assessment_id,
                "policy_id": policy_id,
                "policy_version": policy_version,
                "idempotency_key": idempotency_key.strip(),
                "created_at": now,
                "created_by": actor,
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            event_type = (
                "verification_failed"
                if finding in {"error", "timeout"}
                else "verification_completed"
            )
            pending = [
                draft_pending_event(
                    event_type=event_type,
                    program_id=program_id,
                    seat_id=seat_id,
                    task_id=verification_task_id,
                    attempt_id=verification_attempt_id,
                    payload={
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "verification_result_id": result_id,
                        "finding": finding,
                        "mechanism_id": mechanism_id.strip(),
                        "assembled_context_digest": assembled_context_digest,
                        "inputs_digest": inputs_digest,
                        "entity_version": 1,
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._path(result_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            self._store_idem_unlocked(program_id, idempotency_key, result_id)
            return self._public(body)

    def attach_independence_assessment(
        self, result_id: str, independence_assessment_id: str
    ) -> dict[str, Any]:
        """Link assessment id onto an existing result (metadata-only mutable field)."""
        if _IASS.fullmatch(independence_assessment_id) is None:
            raise ProgramError(
                "invalid_request",
                "independence_assessment_id is invalid",
                fields=["independence_assessment_id"],
            )
        with self.programs._lock:
            body = self._recover_unlocked(self._read_unlocked(result_id))
            if body.get("independence_assessment_id") == independence_assessment_id:
                return self._public(body)
            if body.get("independence_assessment_id"):
                raise ProgramError(
                    "immutable_history",
                    "independence_assessment_id already set",
                    fields=["independence_assessment_id"],
                )
            body["independence_assessment_id"] = independence_assessment_id
            body["entity_version"] = int(body.get("entity_version") or 1) + 1
            path = self._path(result_id)
            atomic_write_json(path, {**body, "pending_events": [], "audit_pending": False})
            return self._public(body)

    def get_result(self, result_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return self._public(self._recover_unlocked(self._read_unlocked(result_id)))

    def list_for_attempt(self, verification_attempt_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            rows = []
            for path in self.root.glob("vres-*.json"):
                try:
                    body = read_json_object(path, corrupt_code="corrupt_claim")
                except ProgramError:
                    continue
                if body.get("verification_attempt_id") == verification_attempt_id:
                    rows.append(self._public(body))
            rows.sort(key=lambda r: r.get("created_at") or "")
            return rows

    def list_for_claim(self, claim_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            rows = []
            for path in self.root.glob("vres-*.json"):
                try:
                    body = read_json_object(path, corrupt_code="corrupt_claim")
                except ProgramError:
                    continue
                if body.get("claim_id") == claim_id:
                    rows.append(self._public(body))
            rows.sort(key=lambda r: r.get("created_at") or "")
            return rows

    def _path(self, result_id: str) -> Path:
        if _VRES.fullmatch(result_id) is None:
            raise ProgramError(
                "invalid_request",
                "verification_result_id is invalid",
                fields=["verification_result_id"],
            )
        return self.root / f"{result_id}.json"

    def _read_unlocked(self, result_id: str) -> dict[str, Any]:
        path = self._path(result_id)
        if not path.is_file():
            raise ProgramError(
                "verification_incomplete",
                "verification result was not found",
                fields=["verification_result_id"],
            )
        data = read_json_object(path, corrupt_code="corrupt_claim")
        if data.get("verification_result_id") != result_id:
            raise ProgramError("corrupt_claim", "verification result payload is invalid")
        return data

    def _recover_unlocked(self, body: dict[str, Any]) -> dict[str, Any]:
        return recover_pending_if_needed(
            path=self._path(str(body["verification_result_id"])),
            body=body,
            events_store=self.events,
            program_id=str(body["program_id"]),
        )

    def _public(self, body: dict[str, Any]) -> dict[str, Any]:
        out = dict(body)
        out.pop("pending_events", None)
        out.pop("audit_pending", None)
        return out

    def _lookup_idem_unlocked(self, program_id: str, key: str) -> str | None:
        idx = self._read_idem_unlocked()
        row = idx.get(f"{program_id}:{key}")
        return row if isinstance(row, str) else None

    def _store_idem_unlocked(self, program_id: str, key: str, result_id: str) -> None:
        idx = self._read_idem_unlocked()
        idx[f"{program_id}:{key}"] = result_id
        atomic_write_json(self._idem_path, idx)

    def _read_idem_unlocked(self) -> dict[str, Any]:
        if not self._idem_path.is_file():
            return {}
        try:
            return read_json_object(self._idem_path, corrupt_code="corrupt_claim")
        except ProgramError:
            return {}

    def _find_by_attempt_inputs_unlocked(
        self, attempt_id: str, inputs_digest: str
    ) -> dict[str, Any] | None:
        for path in self.root.glob("vres-*.json"):
            try:
                body = read_json_object(path, corrupt_code="corrupt_claim")
            except ProgramError:
                continue
            if (
                body.get("verification_attempt_id") == attempt_id
                and body.get("inputs_digest") == inputs_digest
            ):
                return body
        return None


def _normalise_created_by(
    raw: dict[str, Any] | None, *, seat_id: str | None, attempt_id: str
) -> dict[str, Any]:
    if isinstance(raw, dict):
        kind = raw.get("kind") or "system"
        return {
            "kind": kind if kind in {"seat", "system", "operator"} else "system",
            "id": str(raw.get("id") or "verification_result_store"),
            "seat_id": raw.get("seat_id") or seat_id,
            "attempt_id": raw.get("attempt_id") or attempt_id,
        }
    return {
        "kind": "system",
        "id": "verification_result_store",
        "seat_id": seat_id,
        "attempt_id": attempt_id,
    }


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
