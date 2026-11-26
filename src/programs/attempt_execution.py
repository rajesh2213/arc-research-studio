"""E2 — Canonical authorized Attempt start handoff.

Validates and consumes an Attempt-scoped grant, records an execution operation,
then returns an authorization ticket the API/runtime adapter must present.
Does not itself invoke RunManager or the research graph.
"""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from typing import Any, Mapping

from programs.attempt_grants import AttemptGrantStore, _public_grant
from programs.concurrency import (
    check_can_start_attempt_unlocked,
    count_nonterminal_attempts_unlocked,
    resolve_max_concurrent_attempts,
)
from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_GRANT = re.compile(r"^xga-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

OP_KIND = "research_attempt_start_operation"


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class AttemptExecutionService:
    """Authorize Attempt start under an Attempt-scoped ExecutionGrant."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        attempts: Any,
        grants: AttemptGrantStore,
    ) -> None:
        self.programs = programs
        self.attempts = attempts
        self.grants = grants
        self.root = self.programs.root / "attempt_execution"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)

    def authorize_start(
        self,
        program_id: str,
        task_id: str,
        attempt_id: str,
        *,
        grant_id: str,
        idempotency_key: str,
        actor: str = "operator.local",
    ) -> dict[str, Any]:
        """Validate grant + concurrency, consume grant, return start ticket.

        Caller must invoke the runtime only after receiving ``allowed: true``.
        """
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        if _ATTEMPT.fullmatch(attempt_id) is None:
            raise ProgramError(
                "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
            )
        if _GRANT.fullmatch(grant_id) is None:
            raise ProgramError(
                "invalid_grant_id", "grant id is invalid", fields=["grant_id"]
            )
        if not isinstance(idempotency_key, str) or _IDEM.fullmatch(idempotency_key) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )

        # Idempotent replay of a completed authorization.
        # Read under lock, then release before any nested Store call (non-reentrant).
        existing: dict[str, Any] | None = None
        with self.programs._lock:
            existing = self._lookup_op_unlocked(program_id, idempotency_key)
        if existing is not None:
            if (
                existing.get("attempt_id") != attempt_id
                or existing.get("grant_id") != grant_id
            ):
                raise ProgramError(
                    "idempotency_conflict",
                    "start key bound to different attempt/grant",
                    fields=["idempotency_key"],
                )
            if existing.get("status") in {
                "authorized",
                "submitting",
                "submitted",
                "started",
                "completed",
            }:
                return {
                    "allowed": True,
                    "recovered": True,
                    "operation": dict(existing),
                    "ticket": existing.get("ticket"),
                    "grant": self.grants.get_grant(program_id, grant_id),
                }
            if existing.get("status") in {
                "failed_before_runtime",
                "failed",
                "unknown_recovery_state",
                "requires_operator",
                "cancelled",
            }:
                raise ProgramError(
                    "start_operation_terminal",
                    "start operation already settled; use recovery/reissue, not replay",
                    fields=["idempotency_key"],
                )

        attempt = self.attempts.get_attempt(
            attempt_id, program_id=program_id, task_id=task_id
        )
        if attempt.get("status") != "queued":
            raise ProgramError(
                "invalid_attempt_status",
                "only queued Attempts can be authorized to start",
                fields=["status"],
            )

        # Validate grant without consuming yet
        self.grants.validate_for_start(
            program_id, grant_id, attempt_id=attempt_id
        )

        operation_id = f"aop-{uuid.uuid4().hex[:16]}"
        ticket = {
            "ticket_id": f"xtk-{uuid.uuid4().hex[:16]}",
            "operation_id": operation_id,
            "program_id": program_id,
            "attempt_id": attempt_id,
            "task_id": task_id,
            "grant_id": grant_id,
            "issued_at": _now(),
            "authority": "attempt_execution_grant",
        }

        # Capacity + grant consume under one Program lock (non-reentrant: use
        # unlocked grant helpers only). In-flight start ops count toward the cap
        # so two racers cannot both reserve the final slot.
        with self.programs._lock:
            program = self.programs._read_program(program_id)
            attempt_row = self.attempts._load_scoped_unlocked(
                attempt_id, program_id=program_id, task_id=task_id
            )
            if attempt_row.get("status") != "queued":
                raise ProgramError(
                    "invalid_attempt_status",
                    "only queued Attempts can be authorized to start",
                    fields=["status"],
                )
            check_can_start_attempt_unlocked(self.attempts, program_id, attempt_row)
            running = count_nonterminal_attempts_unlocked(self.attempts, program_id)
            active_exec = sum(
                1
                for row in self.attempts._iter_program_attempts_unlocked(program_id)
                if row.get("status") in {"starting", "running", "cancel_requested"}
            )
            pending_ops = self._count_inflight_ops_unlocked(program_id)
            reserved = active_exec + pending_ops
            cap = resolve_max_concurrent_attempts(program)
            if cap is not None and reserved >= cap:
                raise ProgramError(
                    "program_concurrency_exceeded",
                    f"program concurrent execution cap reached ({reserved}/{cap})",
                    fields=["max_concurrent_attempts"],
                )

            grant_body = self.grants._require_valid_grant_unlocked(
                program_id, grant_id, attempt_id=attempt_id
            )
            if int(grant_body.get("starts_consumed") or 0) >= int(
                grant_body.get("max_starts") or 1
            ):
                raise ProgramError(
                    "grant_exhausted",
                    "grant has no remaining starts",
                    fields=["grant_id"],
                )
            grant_body["starts_consumed"] = int(grant_body.get("starts_consumed") or 0) + 1
            grant_body["status"] = "consumed"
            grant_body["consumed_at"] = _now()
            grant_body["consumed_by_operation"] = operation_id
            grant_body["updated_at"] = grant_body["consumed_at"]
            self.grants._write_grant_unlocked(program_id, grant_body)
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

            op = {
                "kind": OP_KIND,
                "schema_version": 1,
                "operation_id": operation_id,
                "program_id": program_id,
                "attempt_id": attempt_id,
                "task_id": task_id,
                "grant_id": grant_id,
                "idempotency_key": idempotency_key,
                "status": "authorized",
                "actor": str(actor)[:200],
                "ticket": ticket,
                "reservation": {
                    "active_exec_before": active_exec,
                    "pending_ops_before": pending_ops,
                    "nonterminal_count": running,
                    "cap": cap,
                },
                "grant_snapshot": {
                    "grant_id": grant_body["grant_id"],
                    "status": grant_body["status"],
                    "consumed_at": grant_body.get("consumed_at"),
                },
                "created_at": _now(),
                "updated_at": _now(),
                "run_id": None,
            }
            self._write_op_unlocked(program_id, op)
            self._index_op_unlocked(program_id, idempotency_key, operation_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "attempt_start_requested",
                event_id=deterministic_event_id(
                    operation_id, "attempt_start_requested"
                ),
                payload={
                    "operation_id": operation_id,
                    "attempt_id": attempt_id,
                    "grant_id": grant_id,
                },
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_budget_reserved",
                event_id=deterministic_event_id(
                    operation_id, "execution_budget_reserved"
                ),
                payload={
                    "operation_id": operation_id,
                    "attempt_id": attempt_id,
                    "reservation": op.get("reservation"),
                },
            )
            grant = _public_grant(grant_body)

        return {
            "allowed": True,
            "recovered": False,
            "operation": op,
            "ticket": ticket,
            "grant": grant,
            "note": (
                "Grant consumed for this start operation. "
                "Caller must submit to runtime; do not treat as scientific success."
            ),
        }

    def mark_started(
        self,
        program_id: str,
        operation_id: str,
        *,
        run_id: str,
    ) -> dict[str, Any]:
        with self.programs._lock:
            op = self._read_op_unlocked(program_id, operation_id)
            if op is None:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            if op.get("status") in {"started", "completed"}:
                return dict(op)
            op["status"] = "started"
            op["run_id"] = run_id
            op["updated_at"] = _now()
            self._write_op_unlocked(program_id, op)
            self.events.append_with_event_id_unlocked(
                program_id,
                "attempt_execution_started",
                event_id=deterministic_event_id(
                    operation_id, "attempt_execution_started", run_id
                ),
                payload={
                    "operation_id": operation_id,
                    "attempt_id": op.get("attempt_id"),
                    "grant_id": op.get("grant_id"),
                    "run_id": run_id,
                },
            )
            return dict(op)

    def mark_terminal(
        self,
        program_id: str,
        operation_id: str,
        *,
        status: str,
        usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            op = self._read_op_unlocked(program_id, operation_id)
            if op is None:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            op["status"] = status
            op["usage"] = dict(usage or {})
            op["updated_at"] = _now()
            self._write_op_unlocked(program_id, op)
            event = (
                "attempt_execution_completed"
                if status == "completed"
                else "attempt_execution_failed"
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                event,
                event_id=deterministic_event_id(operation_id, event),
                payload={
                    "operation_id": operation_id,
                    "attempt_id": op.get("attempt_id"),
                    "run_id": op.get("run_id"),
                    "status": status,
                },
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_budget_finalized",
                event_id=deterministic_event_id(
                    operation_id, "execution_budget_finalized"
                ),
                payload={
                    "operation_id": operation_id,
                    "usage": op.get("usage"),
                },
            )
            return dict(op)

    def get_operation(self, program_id: str, operation_id: str) -> dict[str, Any]:
        with self.programs._lock:
            op = self._read_op_unlocked(program_id, operation_id)
            if op is None or op.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            return dict(op)

    def find_operation_for_run(
        self,
        program_id: str,
        *,
        run_id: str,
        attempt_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Find the start operation bound to ``run_id`` (prefer started/inflight)."""
        if _PROGRAM.fullmatch(program_id) is None:
            return None
        if not isinstance(run_id, str) or not run_id.startswith("run-"):
            return None
        with self.programs._lock:
            path = self.root / program_id / "operations"
            if not path.is_dir():
                return None
            matches: list[dict[str, Any]] = []
            for item in sorted(path.glob("aop-*.json")):
                try:
                    body = read_json_object(
                        item, corrupt_code="corrupt_attempt_execution"
                    )
                except ProgramError:
                    continue
                if body.get("program_id") != program_id:
                    continue
                if body.get("run_id") != run_id:
                    continue
                if attempt_id is not None and body.get("attempt_id") != attempt_id:
                    continue
                matches.append(dict(body))
            if not matches:
                return None
            # Prefer non-terminal started ops, then any match.
            for preferred in ("started", "submitted", "submitting", "authorized"):
                for row in matches:
                    if row.get("status") == preferred:
                        return row
            return matches[-1]


    def _op_dir(self, program_id: str):
        path = self.root / program_id / "operations"
        path.mkdir(parents=True, exist_ok=True)
        (self.root / program_id / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _op_path(self, program_id: str, operation_id: str):
        return self._op_dir(program_id) / f"{operation_id}.json"

    def _idem_path(self, program_id: str):
        return self.root / program_id / "indexes" / "_idempotency.json"

    def _write_op_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._op_path(program_id, str(body["operation_id"])), dict(body)
        )

    def _read_op_unlocked(self, program_id: str, operation_id: str):
        path = self._op_path(program_id, operation_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_attempt_execution")

    def _lookup_op_unlocked(
        self, program_id: str, key: str
    ) -> dict[str, Any] | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_attempt_execution")
        op_id = data.get(key)
        if not isinstance(op_id, str):
            return None
        return self._read_op_unlocked(program_id, op_id)

    def _index_op_unlocked(
        self, program_id: str, key: str, operation_id: str
    ) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_attempt_execution")
            except ProgramError:
                data = {}
        data[key] = operation_id
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, data)

    def _count_inflight_ops_unlocked(self, program_id: str) -> int:
        """Count authorized start ops that have not yet reached a terminal status."""
        path = self.root / program_id / "operations"
        if not path.is_dir():
            return 0
        count = 0
        for item in path.glob("aop-*.json"):
            try:
                body = read_json_object(
                    item, corrupt_code="corrupt_attempt_execution"
                )
            except ProgramError:
                continue
            # Only pre-runtime reservations. Once mark_started runs, the
            # Attempt is starting/running and already counted in active_exec.
            # Pre-runtime reservations only. submitted/started counted via Attempt.
            if body.get("status") in {"reserving", "authorized", "submitting"}:
                res = body.get("reservation") or {}
                if res.get("status") == "released":
                    continue
                count += 1
        return count


__all__ = ["AttemptExecutionService", "OP_KIND"]
