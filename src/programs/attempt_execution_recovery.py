"""E2.1 — Grant settlement, recovery classification, and operator reissue.

Extends AttemptExecutionService journals without a second execution store.
Consumed grants are never restored; replacement grants are new `xga-*` records.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any, Mapping

from programs.attempt_execution import AttemptExecutionService, OP_KIND, _now, deterministic_event_id
from programs.attempt_grants import AttemptGrantStore, _public_grant
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_GRANT = re.compile(r"^xga-[a-z0-9]{8,32}\Z")
_OP = re.compile(r"^aop-[a-z0-9]{8,32}\Z")
_SETTLE = re.compile(r"^xgs-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

SETTLEMENT_KIND = "research_attempt_grant_settlement"

# Operation statuses (additive over E2)
OP_AUTHORIZED = "authorized"
OP_SUBMITTING = "submitting"
OP_SUBMITTED = "submitted"
OP_STARTED = "started"
OP_COMPLETED = "completed"
OP_FAILED = "failed"
OP_FAILED_BEFORE_RUNTIME = "failed_before_runtime"
OP_CANCELLED = "cancelled"
OP_UNKNOWN = "unknown_recovery_state"
OP_REQUIRES_OPERATOR = "requires_operator"

CLASS_NOT_STARTED = "failed_before_runtime"
CLASS_STARTED = "runtime_started"
CLASS_UNKNOWN = "runtime_state_unknown"

TERMINAL_OP_STATUSES = frozenset(
    {
        OP_COMPLETED,
        OP_FAILED,
        OP_FAILED_BEFORE_RUNTIME,
        OP_CANCELLED,
    }
)

INFLIGHT_OP_STATUSES = frozenset(
    {"reserving", OP_AUTHORIZED, OP_SUBMITTING, OP_SUBMITTED, OP_STARTED}
)


def settlement_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


class AttemptExecutionRecoveryService:
    """Reconcile start operations, settle grants/reservations, operator reissue."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        attempts: Any,
        grants: AttemptGrantStore,
        execution: AttemptExecutionService,
    ) -> None:
        self.programs = programs
        self.attempts = attempts
        self.grants = grants
        self.execution = execution
        self.root = self.execution.root
        self.events = self.execution.events


    def classify_operation(
        self,
        program_id: str,
        operation_id: str,
        *,
        runtime_evidence: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Classify an operation from journal + optional runtime evidence."""
        op = self.execution.get_operation(program_id, operation_id)
        evidence = dict(runtime_evidence or {})
        status = str(op.get("status") or "")
        run_id = op.get("run_id")

        if status == OP_FAILED_BEFORE_RUNTIME:
            classification = CLASS_NOT_STARTED
        elif status in {OP_STARTED, OP_COMPLETED, OP_FAILED, OP_CANCELLED}:
            classification = CLASS_STARTED
        elif status in {OP_SUBMITTED, OP_SUBMITTING}:
            if evidence.get("worker_alive") is True or evidence.get("lifecycle") == "running":
                classification = CLASS_STARTED
            elif evidence.get("never_submitted") is True:
                classification = CLASS_NOT_STARTED
            else:
                classification = CLASS_UNKNOWN
        elif status == OP_AUTHORIZED:
            # Consumed + reserved, but adapter not yet acknowledged.
            if evidence.get("worker_alive") is True:
                classification = CLASS_UNKNOWN
            else:
                classification = CLASS_NOT_STARTED
        elif status in {OP_UNKNOWN, OP_REQUIRES_OPERATOR}:
            classification = CLASS_UNKNOWN
        else:
            classification = CLASS_UNKNOWN

        eligible = (
            classification == CLASS_NOT_STARTED
            and status in {OP_AUTHORIZED, OP_FAILED_BEFORE_RUNTIME, OP_SUBMITTING}
            and not evidence.get("worker_alive")
        )
        return {
            "program_id": program_id,
            "operation_id": operation_id,
            "operation_status": status,
            "grant_id": op.get("grant_id"),
            "attempt_id": op.get("attempt_id"),
            "run_id": run_id,
            "classification": classification,
            "eligible_for_reissue": eligible,
            "eligible_for_reissue_is_permission": False,
            "runtime_evidence": evidence,
            "note": (
                "eligible_for_reissue is not authorization; "
                "operator must explicitly reissue a new grant."
            ),
        }

    def record_settlement(
        self,
        program_id: str,
        operation_id: str,
        *,
        classification: str,
        reason: str,
        actor: str = "operator.local",
        runtime_evidence: Mapping[str, Any] | None = None,
        release_reservation: bool | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Persist a settlement; never restores the consumed grant."""
        if classification not in {
            CLASS_NOT_STARTED,
            CLASS_STARTED,
            CLASS_UNKNOWN,
            "settled",
            "requires_operator",
            "eligible_for_reissue",
        }:
            raise ProgramError(
                "invalid_settlement_classification",
                "settlement classification is not recognised",
                fields=["classification"],
            )
        raw_key = idempotency_key or f"settle:{operation_id}:{classification}:{reason}"
        # Stop reasons and free-text reasons may contain spaces; coerce to the
        # allowed charset rather than failing settlement after a terminal run.
        key = re.sub(r"[^A-Za-z0-9._:~-]+", "_", str(raw_key).strip()).strip("._:-")[:128]
        if not key or _IDEM.fullmatch(key) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )

        with self.programs._lock:
            existing = self._lookup_settle_idem_unlocked(program_id, key)
            if existing:
                body = self._read_settlement_unlocked(program_id, existing)
                if body is None:
                    raise ProgramError(
                        "corrupt_grant_settlement",
                        "settlement idempotency references missing record",
                        fields=["idempotency_key"],
                    )
                return _public_settlement(body)

            op = self.execution._read_op_unlocked(program_id, operation_id)
            if op is None or op.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            grant_id = str(op.get("grant_id") or "")
            grant = self.grants._read_grant_unlocked(program_id, grant_id)
            if grant is None:
                raise ProgramError(
                    "unknown_execution_grant",
                    "execution grant was not found",
                    fields=["grant_id"],
                )
            if grant.get("status") != "consumed":
                # Still record, but do not rewrite grant history.
                pass

            should_release = release_reservation
            if should_release is None:
                should_release = classification == CLASS_NOT_STARTED

            if classification == CLASS_UNKNOWN:
                op_status = OP_UNKNOWN
                settlement_result = "requires_operator"
                eligible = False
            elif classification == CLASS_NOT_STARTED:
                op_status = OP_FAILED_BEFORE_RUNTIME
                settlement_result = "eligible_for_reissue"
                eligible = True
            elif classification == CLASS_STARTED:
                op_status = str(op.get("status") or OP_STARTED)
                if op_status not in TERMINAL_OP_STATUSES | {OP_STARTED}:
                    op_status = OP_STARTED
                settlement_result = "runtime_started"
                eligible = False
                should_release = False
            else:
                op_status = str(op.get("status") or OP_REQUIRES_OPERATOR)
                settlement_result = classification
                eligible = classification == "eligible_for_reissue"

            settlement_id = f"xgs-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "kind": SETTLEMENT_KIND,
                "schema_version": 1,
                "settlement_id": settlement_id,
                "program_id": program_id,
                "operation_id": operation_id,
                "attempt_id": op.get("attempt_id"),
                "task_id": op.get("task_id"),
                "grant_id": grant_id,
                "run_id": op.get("run_id"),
                "classification": classification,
                "settlement_result": settlement_result,
                "eligible_for_reissue": eligible,
                "reservation_released": bool(should_release),
                "original_grant_status": grant.get("status"),
                "replacement_grant_id": None,
                "reason": str(reason)[:4000],
                "runtime_evidence": dict(runtime_evidence or {}),
                "actor": str(actor)[:200],
                "created_at": now,
                "updated_at": now,
                "note": (
                    "Consumed grant remains consumed. "
                    "eligible_for_reissue is not permission to execute."
                ),
            }

            # Update operation reservation / status without touching grant status.
            op = dict(op)
            prev = str(op.get("status"))
            if classification == CLASS_NOT_STARTED and prev in {
                OP_AUTHORIZED,
                OP_SUBMITTING,
                "reserving",
            }:
                op["status"] = OP_FAILED_BEFORE_RUNTIME
            elif classification == CLASS_UNKNOWN:
                op["status"] = OP_UNKNOWN
            elif classification == "requires_operator":
                op["status"] = OP_REQUIRES_OPERATOR
            reservation = dict(op.get("reservation") or {})
            if should_release:
                reservation["status"] = "released"
                reservation["released_at"] = now
                reservation["release_reason"] = reason[:500]
            else:
                reservation.setdefault("status", "held")
            reservation["last_reconciled_at"] = now
            op["reservation"] = reservation
            op["settlement_id"] = settlement_id
            op["failure_classification"] = classification
            op["updated_at"] = now
            self.execution._write_op_unlocked(program_id, op)

            self._write_settlement_unlocked(program_id, body)
            self._index_settle_idem_unlocked(program_id, key, settlement_id)
            self._index_op_settlement_unlocked(program_id, operation_id, settlement_id)

            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_grant_settlement_recorded",
                event_id=settlement_event_id(
                    settlement_id, "execution_grant_settlement_recorded"
                ),
                payload={
                    "settlement_id": settlement_id,
                    "operation_id": operation_id,
                    "grant_id": grant_id,
                    "classification": classification,
                    "eligible_for_reissue": eligible,
                },
            )
            if eligible:
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "execution_grant_reissue_eligible",
                    event_id=settlement_event_id(
                        settlement_id, "execution_grant_reissue_eligible"
                    ),
                    payload={
                        "settlement_id": settlement_id,
                        "grant_id": grant_id,
                        "attempt_id": op.get("attempt_id"),
                    },
                )
            if classification == CLASS_UNKNOWN:
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "execution_recovery_ambiguous",
                    event_id=settlement_event_id(
                        settlement_id, "execution_recovery_ambiguous"
                    ),
                    payload={
                        "settlement_id": settlement_id,
                        "operation_id": operation_id,
                    },
                )
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "execution_operator_review_required",
                    event_id=settlement_event_id(
                        settlement_id, "execution_operator_review_required"
                    ),
                    payload={
                        "settlement_id": settlement_id,
                        "operation_id": operation_id,
                    },
                )
            if should_release:
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "execution_reservation_reconciled",
                    event_id=settlement_event_id(
                        settlement_id, "execution_reservation_reconciled"
                    ),
                    payload={
                        "settlement_id": settlement_id,
                        "operation_id": operation_id,
                        "released": True,
                    },
                )
            return _public_settlement(body)

    def reconcile_operation(
        self,
        program_id: str,
        operation_id: str,
        *,
        runtime_evidence: Mapping[str, Any] | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Operator/startup-triggered reconcile. Never relaunches runtime."""
        classified = self.classify_operation(
            program_id, operation_id, runtime_evidence=runtime_evidence
        )
        key = idempotency_key or (
            f"reconcile:{operation_id}:{classified['classification']}"
        )
        with self.programs._lock:
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_recovery_started",
                event_id=settlement_event_id(operation_id, "execution_recovery_started", key),
                payload={
                    "operation_id": operation_id,
                    "classification": classified["classification"],
                },
            )
        settlement = self.record_settlement(
            program_id,
            operation_id,
            classification=classified["classification"],
            reason="reconcile_operation",
            actor=actor,
            runtime_evidence=runtime_evidence,
            idempotency_key=key,
        )
        with self.programs._lock:
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_recovered",
                event_id=settlement_event_id(
                    settlement["settlement_id"], "execution_recovered"
                ),
                payload={
                    "settlement_id": settlement["settlement_id"],
                    "operation_id": operation_id,
                    "classification": classified["classification"],
                },
            )
        return {
            "classification": classified,
            "settlement": settlement,
            "relaunched": False,
            "note": "Recovery never restarts execution or restores consumed grants.",
        }

    def settle_failed_before_runtime(
        self,
        program_id: str,
        operation_id: str,
        *,
        reason: str,
        actor: str = "operator.local",
        restore_attempt_queued: bool = True,
    ) -> dict[str, Any]:
        """Mark a proven pre-runtime failure and optionally restore Attempt to queued.

        Grant stays consumed. Reservation released. Attempt may return to queued
        only when no run_id is bound and status is failed/starting from this op.
        """
        settlement = self.record_settlement(
            program_id,
            operation_id,
            classification=CLASS_NOT_STARTED,
            reason=reason,
            actor=actor,
            release_reservation=True,
            idempotency_key=f"pre-runtime:{operation_id}:{reason[:64]}",
        )
        if not restore_attempt_queued:
            return {"settlement": settlement, "attempt": None}

        op = self.execution.get_operation(program_id, operation_id)
        attempt_id = str(op["attempt_id"])
        task_id = str(op["task_id"])
        attempt = self.attempts.get_attempt(
            attempt_id, program_id=program_id, task_id=task_id
        )
        if attempt.get("run_id"):
            return {
                "settlement": settlement,
                "attempt": attempt,
                "attempt_restored": False,
                "note": "Attempt already bound to a run; left unchanged",
            }
        if attempt.get("status") in {"failed", "starting"} and not attempt.get("run_id"):
            # starting without run_id is rare; prefer failed→queued via settlement.
            if attempt.get("status") == "starting":
                self.attempts.transition(
                    attempt_id,
                    "failed",
                    program_id=program_id,
                    task_id=task_id,
                    error={
                        "code": "failed_before_runtime",
                        "message": reason[:2000],
                    },
                )
            restored = self.attempts.transition(
                attempt_id,
                "queued",
                program_id=program_id,
                task_id=task_id,
                clear_error=True,
                metadata_patch={
                    "e21_restored_after_settlement": settlement["settlement_id"],
                },
            )
            return {
                "settlement": settlement,
                "attempt": restored,
                "attempt_restored": True,
            }
        return {
            "settlement": settlement,
            "attempt": attempt,
            "attempt_restored": False,
        }


    def reissue_grant(
        self,
        program_id: str,
        *,
        settlement_id: str,
        idempotency_key: str,
        rationale: str | None = None,
        actor: str = "operator.local",
    ) -> dict[str, Any]:
        """Issue a replacement grant after a settled pre-runtime failure.

        Never restores the original grant. Never starts the Attempt.
        """
        if _SETTLE.fullmatch(settlement_id) is None:
            raise ProgramError(
                "invalid_settlement_id",
                "settlement id is invalid",
                fields=["settlement_id"],
            )
        if _IDEM.fullmatch(idempotency_key) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )

        # Idempotent replay outside nested locks where possible
        with self.programs._lock:
            prior = self._lookup_reissue_idem_unlocked(program_id, idempotency_key)
            if prior:
                body = self._read_settlement_unlocked(program_id, settlement_id)
                if body is None or body.get("replacement_grant_id") != prior:
                    raise ProgramError(
                        "idempotency_conflict",
                        "reissue key bound to a different grant",
                        fields=["idempotency_key"],
                    )
                grant = _public_grant(
                    self.grants._read_grant_unlocked(program_id, prior) or {}
                )
                return {
                    "settlement": _public_settlement(body),
                    "grant": grant,
                    "recovered": True,
                    "started": False,
                }
            settlement = self._read_settlement_unlocked(program_id, settlement_id)
            if settlement is None or settlement.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_grant_settlement",
                    "grant settlement was not found",
                    fields=["settlement_id"],
                )
            if settlement.get("replacement_grant_id"):
                raise ProgramError(
                    "reissue_already_completed",
                    "settlement already has a replacement grant",
                    fields=["settlement_id"],
                )
            if not settlement.get("eligible_for_reissue"):
                raise ProgramError(
                    "reissue_not_eligible",
                    "settlement is not eligible for grant reissue",
                    fields=["settlement_id"],
                )
            if settlement.get("classification") not in {
                CLASS_NOT_STARTED,
                "eligible_for_reissue",
            }:
                raise ProgramError(
                    "reissue_not_eligible",
                    "only failed-before-runtime settlements may reissue",
                    fields=["classification"],
                )
            op = self.execution._read_op_unlocked(
                program_id, str(settlement["operation_id"])
            )
            if op is None:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            if op.get("status") in {OP_STARTED, OP_SUBMITTED, OP_UNKNOWN}:
                raise ProgramError(
                    "reissue_blocked_active_or_unknown",
                    "cannot reissue while execution may still be active or unknown",
                    fields=["status"],
                )
            attempt_id = str(settlement["attempt_id"])
            task_id = str(settlement.get("task_id") or "")
            attempt = self.attempts._load_scoped_unlocked(
                attempt_id,
                program_id=program_id,
                task_id=task_id,
            )
            if attempt.get("run_id"):
                raise ProgramError(
                    "reissue_blocked_active_or_unknown",
                    "Attempt already has a run binding",
                    fields=["run_id"],
                )
            needs_restore = attempt.get("status") == "failed"
            if attempt.get("status") not in {"queued", "failed"}:
                raise ProgramError(
                    "invalid_attempt_status",
                    "replacement grants require a queued Attempt",
                    fields=["status"],
                )

        # Restore failed→queued outside nested grant issue when settlement allows.
        if needs_restore:
            self.attempts.transition(
                attempt_id,
                "queued",
                program_id=program_id,
                task_id=task_id,
                clear_error=True,
                metadata_patch={
                    "e21_restored_after_settlement": settlement_id,
                },
            )

        # Issue outside the lock (issue acquires lock itself)
        new_grant = self.grants.issue(
            program_id,
            attempt_id,
            issuer=actor,
            rationale=(
                rationale
                or f"e21_reissue_after_settlement:{settlement_id}"
            )[:4000],
            idempotency_key=f"reissue-grant:{idempotency_key}",
        )

        with self.programs._lock:
            settlement = self._read_settlement_unlocked(program_id, settlement_id)
            if settlement is None:
                raise ProgramError(
                    "unknown_grant_settlement",
                    "grant settlement was not found",
                    fields=["settlement_id"],
                )
            if settlement.get("replacement_grant_id"):
                # Concurrent winner
                existing_id = settlement["replacement_grant_id"]
                if existing_id != new_grant["grant_id"]:
                    # Keep first winner; do not delete the extra grant but mark conflict
                    raise ProgramError(
                        "reissue_race_lost",
                        "another replacement grant won the race",
                        fields=["settlement_id"],
                    )
            settlement["replacement_grant_id"] = new_grant["grant_id"]
            settlement["reissued_at"] = _now()
            settlement["reissued_by"] = actor
            settlement["updated_at"] = settlement["reissued_at"]
            settlement["lineage"] = {
                "original_grant_id": settlement.get("grant_id"),
                "replacement_grant_id": new_grant["grant_id"],
                "operation_id": settlement.get("operation_id"),
            }
            self._write_settlement_unlocked(program_id, settlement)
            self._index_reissue_idem_unlocked(
                program_id, idempotency_key, new_grant["grant_id"]
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "execution_grant_reissued",
                event_id=settlement_event_id(
                    settlement_id, "execution_grant_reissued", new_grant["grant_id"]
                ),
                payload={
                    "settlement_id": settlement_id,
                    "original_grant_id": settlement.get("grant_id"),
                    "replacement_grant_id": new_grant["grant_id"],
                    "attempt_id": attempt_id,
                },
            )
            return {
                "settlement": _public_settlement(settlement),
                "grant": new_grant,
                "recovered": False,
                "started": False,
                "note": "Replacement grant issued; start requires a separate authorized request.",
            }

    def get_settlement(self, program_id: str, settlement_id: str) -> dict[str, Any]:
        with self.programs._lock:
            body = self._read_settlement_unlocked(program_id, settlement_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_grant_settlement",
                    "grant settlement was not found",
                    fields=["settlement_id"],
                )
            return _public_settlement(body)

    def get_settlement_for_operation(
        self, program_id: str, operation_id: str
    ) -> dict[str, Any] | None:
        with self.programs._lock:
            sid = self._op_settlement_unlocked(program_id, operation_id)
            if not sid:
                return None
            body = self._read_settlement_unlocked(program_id, sid)
            return _public_settlement(body) if body else None


    def mark_submitting(self, program_id: str, operation_id: str) -> dict[str, Any]:
        with self.programs._lock:
            op = self.execution._read_op_unlocked(program_id, operation_id)
            if op is None:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            if op.get("status") in TERMINAL_OP_STATUSES | {
                OP_STARTED,
                OP_SUBMITTED,
                OP_UNKNOWN,
            }:
                return dict(op)
            op["status"] = OP_SUBMITTING
            op["updated_at"] = _now()
            self.execution._write_op_unlocked(program_id, op)
            return dict(op)

    def mark_submitted(
        self, program_id: str, operation_id: str, *, run_id: str
    ) -> dict[str, Any]:
        with self.programs._lock:
            op = self.execution._read_op_unlocked(program_id, operation_id)
            if op is None:
                raise ProgramError(
                    "unknown_start_operation",
                    "start operation was not found",
                    fields=["operation_id"],
                )
            if op.get("status") in TERMINAL_OP_STATUSES | {OP_STARTED}:
                return dict(op)
            op["status"] = OP_SUBMITTED
            op["run_id"] = run_id
            op["updated_at"] = _now()
            self.execution._write_op_unlocked(program_id, op)
            return dict(op)


    def _settle_dir(self, program_id: str):
        path = self.root / program_id / "settlements"
        path.mkdir(parents=True, exist_ok=True)
        (self.root / program_id / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _settlement_path(self, program_id: str, settlement_id: str):
        return self._settle_dir(program_id) / f"{settlement_id}.json"

    def _write_settlement_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._settlement_path(program_id, str(body["settlement_id"])), dict(body)
        )

    def _read_settlement_unlocked(self, program_id: str, settlement_id: str):
        if _SETTLE.fullmatch(settlement_id) is None:
            return None
        path = self._settlement_path(program_id, settlement_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_grant_settlement")

    def _settle_idem_path(self, program_id: str):
        return self.root / program_id / "indexes" / "_settlement_idempotency.json"

    def _reissue_idem_path(self, program_id: str):
        return self.root / program_id / "indexes" / "_reissue_idempotency.json"

    def _op_settle_index_path(self, program_id: str):
        return self.root / program_id / "indexes" / "_op_settlements.json"

    def _lookup_settle_idem_unlocked(self, program_id: str, key: str) -> str | None:
        path = self._settle_idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_grant_settlement")
        val = data.get(key)
        return val if isinstance(val, str) else None

    def _index_settle_idem_unlocked(
        self, program_id: str, key: str, settlement_id: str
    ) -> None:
        path = self._settle_idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_grant_settlement")
            except ProgramError:
                data = {}
        data[key] = settlement_id
        atomic_write_json(path, data)

    def _lookup_reissue_idem_unlocked(self, program_id: str, key: str) -> str | None:
        path = self._reissue_idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_grant_settlement")
        val = data.get(key)
        return val if isinstance(val, str) else None

    def _index_reissue_idem_unlocked(
        self, program_id: str, key: str, grant_id: str
    ) -> None:
        path = self._reissue_idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_grant_settlement")
            except ProgramError:
                data = {}
        data[key] = grant_id
        atomic_write_json(path, data)

    def _index_op_settlement_unlocked(
        self, program_id: str, operation_id: str, settlement_id: str
    ) -> None:
        path = self._op_settle_index_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_grant_settlement")
            except ProgramError:
                data = {}
        data[operation_id] = settlement_id
        atomic_write_json(path, data)

    def _op_settlement_unlocked(self, program_id: str, operation_id: str) -> str | None:
        path = self._op_settle_index_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_grant_settlement")
        val = data.get(operation_id)
        return val if isinstance(val, str) else None


def _public_settlement(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "settlement_id": body.get("settlement_id"),
        "program_id": body.get("program_id"),
        "operation_id": body.get("operation_id"),
        "attempt_id": body.get("attempt_id"),
        "task_id": body.get("task_id"),
        "grant_id": body.get("grant_id"),
        "run_id": body.get("run_id"),
        "classification": body.get("classification"),
        "settlement_result": body.get("settlement_result"),
        "eligible_for_reissue": body.get("eligible_for_reissue"),
        "eligible_for_reissue_is_permission": False,
        "reservation_released": body.get("reservation_released"),
        "original_grant_status": body.get("original_grant_status"),
        "replacement_grant_id": body.get("replacement_grant_id"),
        "lineage": dict(body.get("lineage") or {}),
        "reason": body.get("reason"),
        "runtime_evidence": dict(body.get("runtime_evidence") or {}),
        "actor": body.get("actor"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "reissued_at": body.get("reissued_at"),
        "note": body.get("note"),
    }


__all__ = [
    "AttemptExecutionRecoveryService",
    "CLASS_NOT_STARTED",
    "CLASS_STARTED",
    "CLASS_UNKNOWN",
    "INFLIGHT_OP_STATUSES",
    "OP_FAILED_BEFORE_RUNTIME",
    "OP_UNKNOWN",
    "SETTLEMENT_KIND",
    "TERMINAL_OP_STATUSES",
]
