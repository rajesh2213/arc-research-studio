"""E2 — Attempt-scoped execution grants for research_run Attempts.

Distinct from LabPlan/ExperimentSession ExecutionGrant documents under
``.arc/execution_grants/{run_id}.json`` (runtime.execution_grant). Those remain
the L1/ExperimentSession authority. This store authorizes Program Attempt starts
only: one-time, Attempt-scoped, operator-issued, fail-closed.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from typing import Any, Mapping

from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = 1
GRANT_KIND = "research_attempt_execution_grant"
GRANT_STATUSES = frozenset({"issued", "consumed", "revoked", "expired"})
EXECUTION_TYPES = frozenset({"research_run"})

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_GRANT = re.compile(r"^xga-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class AttemptGrantStore:
    """Issue / validate / consume / revoke Attempt-scoped execution grants."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        attempts: Any | None = None,
        architect: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "attempt_grants"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self._attempts = attempts
        self._architect = architect

    def bind_attempts(self, attempts: Any) -> None:
        self._attempts = attempts

    def bind_architect(self, architect: Any) -> None:
        self._architect = architect

    def issue(
        self,
        program_id: str,
        attempt_id: str,
        *,
        issuer: str = "operator.local",
        execution_type: str = "research_run",
        expires_at: str | None = None,
        max_concurrent_program: int | None = None,
        idempotency_key: str | None = None,
        rationale: str | None = None,
    ) -> dict[str, Any]:
        """Operator-triggered grant issuance. Does not start execution."""
        self._require_program(program_id)
        if _ATTEMPT.fullmatch(attempt_id) is None:
            raise ProgramError(
                "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        if execution_type not in EXECUTION_TYPES:
            raise ProgramError(
                "unsupported_execution_type",
                "only research_run grants are supported under E2",
                fields=["execution_type"],
            )
        if not isinstance(issuer, str) or not issuer.strip() or len(issuer) > 200:
            raise ProgramError(
                "invalid_request", "issuer is invalid", fields=["issuer"]
            )
        key = self._require_idem(idempotency_key or f"issue:{attempt_id}:{uuid.uuid4().hex[:8]}")

        if self._attempts is None:
            raise ProgramError(
                "attempts_required",
                "AttemptStore is required to issue grants",
                fields=["attempts"],
            )

        attempt = self._attempts.get_attempt(attempt_id, program_id=program_id)
        if attempt.get("status") != "queued":
            raise ProgramError(
                "invalid_attempt_status",
                "grants may only be issued for queued Attempts",
                fields=["status"],
            )
        if attempt.get("execution_kind") != "research_run":
            raise ProgramError(
                "unsupported_execution_type",
                "Attempt execution_kind is not research_run",
                fields=["execution_kind"],
            )

        plan_id = None
        meta = attempt.get("metadata") or {}
        if isinstance(meta.get("architect_plan_id"), str):
            plan_id = meta["architect_plan_id"]
        if plan_id and self._architect is not None:
            plan = self._architect.get_plan(program_id, plan_id)
            if plan.get("status") != "executed":
                raise ProgramError(
                    "plan_not_armed",
                    "Attempt plan must be armed before grant issuance",
                    fields=["plan_id"],
                )

        with self.programs._lock:
            existing = self._lookup_idem_unlocked(program_id, "issue", key)
            if existing:
                body = self._read_grant_unlocked(program_id, existing)
                if body is None:
                    raise ProgramError(
                        "corrupt_attempt_grant",
                        "idempotency references missing grant",
                        fields=["idempotency_key"],
                    )
                if body.get("attempt_id") != attempt_id:
                    raise ProgramError(
                        "idempotency_conflict",
                        "issue key bound to different Attempt",
                        fields=["idempotency_key"],
                    )
                return _public_grant(body)

            grant_id = f"xga-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "kind": GRANT_KIND,
                "schema_version": CONTRACT_VERSION,
                "grant_id": grant_id,
                "program_id": program_id,
                "attempt_id": attempt_id,
                "task_id": attempt.get("task_id"),
                "seat_id": attempt.get("seat_id"),
                "plan_id": plan_id,
                "workstream_id": meta.get("workstream_id"),
                "execution_type": execution_type,
                "status": "issued",
                "issuer": issuer.strip()[:200],
                "issued_at": now,
                "expires_at": expires_at,
                "revoked_at": None,
                "revoked_by": None,
                "consumed_at": None,
                "consumed_by_operation": None,
                "max_starts": 1,
                "starts_consumed": 0,
                "limits": {
                    "max_concurrent_program": max_concurrent_program,
                },
                "rationale": (rationale or "operator_authorized_research_run")[:4000],
                "updated_at": now,
                "note": (
                    "Attempt-scoped research_run grant. "
                    "Issuance does not start execution or authorize LabPlan/L1."
                ),
            }
            self._write_grant_unlocked(program_id, body)
            self._index_idem_unlocked(program_id, "issue", key, grant_id)
            self._index_attempt_unlocked(program_id, attempt_id, grant_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_grant_issued",
                event_id=deterministic_event_id(grant_id, "execution_grant_issued"),
                payload={
                    "grant_id": grant_id,
                    "attempt_id": attempt_id,
                    "execution_type": execution_type,
                    "issuer": issuer,
                },
            )
            return _public_grant(body)

    def get_grant(self, program_id: str, grant_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_grant_unlocked(program_id, grant_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_execution_grant",
                    "execution grant was not found",
                    fields=["grant_id"],
                )
            return _public_grant(self._refresh_expiry_unlocked(program_id, body))

    def list_for_attempt(self, program_id: str, attempt_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        if _ATTEMPT.fullmatch(attempt_id) is None:
            raise ProgramError(
                "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        with self.programs._lock:
            ids = self._attempt_index_unlocked(program_id, attempt_id)
            rows = []
            for gid in ids:
                body = self._read_grant_unlocked(program_id, gid)
                if body is None:
                    continue
                rows.append(_public_grant(self._refresh_expiry_unlocked(program_id, body)))
        return {
            "program_id": program_id,
            "attempt_id": attempt_id,
            "grants": rows,
            "count": len(rows),
        }

    def revoke(
        self,
        program_id: str,
        grant_id: str,
        *,
        actor: str = "operator.local",
        rationale: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_grant_unlocked(program_id, grant_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_execution_grant",
                    "execution grant was not found",
                    fields=["grant_id"],
                )
            if body.get("status") == "revoked":
                return _public_grant(body)
            if body.get("status") == "consumed":
                raise ProgramError(
                    "grant_already_consumed",
                    "consumed grants cannot be revoked; cancel the Attempt separately",
                    fields=["status"],
                )
            body["status"] = "revoked"
            body["revoked_at"] = _now()
            body["revoked_by"] = str(actor)[:200]
            body["revoke_rationale"] = (rationale or "operator_revoke")[:4000]
            body["updated_at"] = body["revoked_at"]
            self._write_grant_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_grant_revoked",
                event_id=deterministic_event_id(
                    grant_id, "execution_grant_revoked", str(body["revoked_at"])
                ),
                payload={
                    "grant_id": grant_id,
                    "attempt_id": body.get("attempt_id"),
                    "actor": actor,
                },
            )
            return _public_grant(body)

    def validate_for_start(
        self,
        program_id: str,
        grant_id: str,
        *,
        attempt_id: str,
    ) -> dict[str, Any]:
        """Read-only validation. Does not consume."""
        self._require_program(program_id)
        with self.programs._lock:
            body = self._require_valid_grant_unlocked(
                program_id, grant_id, attempt_id=attempt_id
            )
            return _public_grant(body)

    def consume_for_start(
        self,
        program_id: str,
        grant_id: str,
        *,
        attempt_id: str,
        operation_id: str,
    ) -> dict[str, Any]:
        """Atomically claim a one-time grant for Attempt start."""
        self._require_program(program_id)
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ProgramError(
                "invalid_request",
                "operation_id is required",
                fields=["operation_id"],
            )
        with self.programs._lock:
            body = self._require_valid_grant_unlocked(
                program_id, grant_id, attempt_id=attempt_id
            )
            if body.get("consumed_by_operation") == operation_id:
                return _public_grant(body)
            if int(body.get("starts_consumed") or 0) >= int(body.get("max_starts") or 1):
                raise ProgramError(
                    "grant_exhausted",
                    "grant has no remaining starts",
                    fields=["grant_id"],
                )
            body["starts_consumed"] = int(body.get("starts_consumed") or 0) + 1
            body["status"] = "consumed"
            body["consumed_at"] = _now()
            body["consumed_by_operation"] = operation_id.strip()[:128]
            body["updated_at"] = body["consumed_at"]
            self._write_grant_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_grant_consumed",
                event_id=deterministic_event_id(
                    grant_id, "execution_grant_consumed", operation_id
                ),
                payload={
                    "grant_id": grant_id,
                    "attempt_id": attempt_id,
                    "operation_id": operation_id,
                },
            )
            return _public_grant(body)


    def _require_valid_grant_unlocked(
        self, program_id: str, grant_id: str, *, attempt_id: str
    ) -> dict[str, Any]:
        body = self._read_grant_unlocked(program_id, grant_id)
        if body is None or body.get("program_id") != program_id:
            raise ProgramError(
                "unknown_execution_grant",
                "execution grant was not found",
                fields=["grant_id"],
            )
        body = self._refresh_expiry_unlocked(program_id, body)
        if body.get("attempt_id") != attempt_id:
            raise ProgramError(
                "grant_scope_mismatch",
                "grant is not scoped to this Attempt",
                fields=["attempt_id"],
            )
        if body.get("status") == "revoked":
            raise ProgramError(
                "grant_revoked", "grant has been revoked", fields=["grant_id"]
            )
        if body.get("status") == "expired":
            raise ProgramError(
                "grant_expired", "grant has expired", fields=["grant_id"]
            )
        if body.get("status") == "consumed":
            raise ProgramError(
                "grant_already_consumed",
                "grant has already been consumed",
                fields=["grant_id"],
            )
        if body.get("status") != "issued":
            raise ProgramError(
                "invalid_grant_status",
                f"grant status {body.get('status')!r} cannot authorize start",
                fields=["status"],
            )
        if body.get("execution_type") != "research_run":
            raise ProgramError(
                "grant_scope_mismatch",
                "grant execution_type is not research_run",
                fields=["execution_type"],
            )
        return body

    def _refresh_expiry_unlocked(
        self, program_id: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        expires = body.get("expires_at")
        if (
            body.get("status") == "issued"
            and isinstance(expires, str)
            and expires
            and expires < _now()
        ):
            body["status"] = "expired"
            body["updated_at"] = _now()
            self._write_grant_unlocked(program_id, body)
        return body

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _require_idem(self, key: str) -> str:
        if not isinstance(key, str) or _IDEM.fullmatch(key.strip()) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        return key.strip()

    def _program_root(self, program_id: str):
        path = self.root / program_id
        (path / "grants").mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _grant_path(self, program_id: str, grant_id: str):
        return self._program_root(program_id) / "grants" / f"{grant_id}.json"

    def _idem_path(self, program_id: str):
        return self._program_root(program_id) / "indexes" / "_idempotency.json"

    def _attempt_index_path(self, program_id: str):
        return self._program_root(program_id) / "indexes" / "_by_attempt.json"

    def _read_grant_unlocked(self, program_id: str, grant_id: str):
        if _GRANT.fullmatch(grant_id) is None:
            return None
        path = self._grant_path(program_id, grant_id)
        if not path.is_file():
            return None
        body = read_json_object(path, corrupt_code="corrupt_attempt_grant")
        if body.get("kind") != GRANT_KIND:
            raise ProgramError(
                "corrupt_attempt_grant", "invalid grant kind", fields=["kind"]
            )
        return body

    def _write_grant_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(self._grant_path(program_id, str(body["grant_id"])), dict(body))

    def _lookup_idem_unlocked(
        self, program_id: str, bucket: str, key: str
    ) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_attempt_grant")
        val = (data.get(bucket) or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(
        self, program_id: str, bucket: str, key: str, grant_id: str
    ) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_attempt_grant")
            except ProgramError:
                data = {}
        data.setdefault(bucket, {})[key] = grant_id
        atomic_write_json(path, data)

    def _index_attempt_unlocked(
        self, program_id: str, attempt_id: str, grant_id: str
    ) -> None:
        path = self._attempt_index_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_attempt_grant")
            except ProgramError:
                data = {}
        rows = list(data.get(attempt_id) or [])
        if grant_id not in rows:
            rows.append(grant_id)
        data[attempt_id] = rows
        atomic_write_json(path, data)

    def _attempt_index_unlocked(self, program_id: str, attempt_id: str) -> list[str]:
        path = self._attempt_index_path(program_id)
        if not path.is_file():
            return []
        data = read_json_object(path, corrupt_code="corrupt_attempt_grant")
        rows = data.get(attempt_id) or []
        return [str(x) for x in rows if isinstance(x, str)]


def _public_grant(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "grant_id": body.get("grant_id"),
        "program_id": body.get("program_id"),
        "attempt_id": body.get("attempt_id"),
        "task_id": body.get("task_id"),
        "seat_id": body.get("seat_id"),
        "plan_id": body.get("plan_id"),
        "workstream_id": body.get("workstream_id"),
        "execution_type": body.get("execution_type"),
        "status": body.get("status"),
        "issuer": body.get("issuer"),
        "issued_at": body.get("issued_at"),
        "expires_at": body.get("expires_at"),
        "revoked_at": body.get("revoked_at"),
        "revoked_by": body.get("revoked_by"),
        "consumed_at": body.get("consumed_at"),
        "consumed_by_operation": body.get("consumed_by_operation"),
        "max_starts": body.get("max_starts"),
        "starts_consumed": body.get("starts_consumed"),
        "limits": dict(body.get("limits") or {}),
        "rationale": body.get("rationale"),
        "updated_at": body.get("updated_at"),
        "note": body.get("note"),
        "authorization_authority": "attempt_execution_grant",
    }


__all__ = [
    "AttemptGrantStore",
    "EXECUTION_TYPES",
    "GRANT_KIND",
    "GRANT_STATUSES",
]
