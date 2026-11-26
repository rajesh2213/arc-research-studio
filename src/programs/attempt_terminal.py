"""Canonical Run→Attempt terminal finalize (reconcile + E2.1 settlement).

Invoked from RunManager worker-exit callbacks and from observe/reconcile polls.
Does not invent a second status writer — Attempt rows change only through
``LocalRuntimeAdapter.reconcile_attempt`` / ``AttemptStore.reconcile_from_run``.
Consumed grants are never restored.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Mapping

from persistence.models import TERMINAL_LIFECYCLES
from programs.attempt_execution_recovery import (
    CLASS_STARTED,
    OP_CANCELLED,
    OP_COMPLETED,
    OP_FAILED,
    TERMINAL_OP_STATUSES,
)
from programs.attempts import TERMINAL_ATTEMPT_STATUSES
from programs.store import ProgramError
from runtime.manager import RunManagerError

logger = logging.getLogger(__name__)


def map_run_lifecycle_to_operation_status(
    *,
    run_lifecycle: str | None,
    stop_reason: str | None = None,
) -> str:
    """Map a terminal Run lifecycle onto an execution-operation terminal status."""
    if run_lifecycle == "completed":
        return OP_COMPLETED
    if run_lifecycle == "limited" and stop_reason == "cancelled":
        return OP_CANCELLED
    if run_lifecycle == "cancelled":
        return OP_CANCELLED
    return OP_FAILED


def finalize_run_terminal(
    *,
    adapter: Any,
    attempts: Any,
    run_id: str,
    execution: Any | None = None,
    recovery: Any | None = None,
    actor: str = "runtime.terminal",
) -> dict[str, Any]:
    """Reconcile Attempt from a terminal Run, then finalize op + settle once.

    Idempotent. Safe to call from worker callbacks and demo/API poll paths.
    Never holds ProgramStore locks across the RunManager status read beyond
    what AttemptStore/execution already take internally.
    """
    if not isinstance(run_id, str) or not run_id.startswith("run-"):
        return {"ok": False, "reason": "invalid_run_id", "run_id": run_id}

    try:
        status = adapter.manager.status(run_id)
    except RunManagerError as exc:
        return {
            "ok": False,
            "reason": "unknown_run" if exc.code == "unknown_run" else exc.code,
            "run_id": run_id,
            "message": str(exc),
        }
    lifecycle = status.lifecycle
    if lifecycle not in TERMINAL_LIFECYCLES and status.state not in TERMINAL_LIFECYCLES:
        return {
            "ok": False,
            "reason": "run_not_terminal",
            "run_id": run_id,
            "lifecycle": lifecycle,
            "state": status.state,
        }

    attempt = _resolve_attempt(adapter, attempts, run_id)
    if attempt is None:
        return {"ok": False, "reason": "no_attempt_binding", "run_id": run_id}

    program_id = str(attempt["program_id"])
    task_id = str(attempt["task_id"])
    attempt_id = str(attempt["attempt_id"])

    # Ensure in-memory binding so reconcile_attempt is the sole status writer.
    try:
        adapter.register_existing(
            execution_id=run_id,
            attempt_id=attempt_id,
            program_id=program_id,
            task_id=task_id,
            run_id=run_id,
        )
    except Exception as exc:  # noqa: BLE001 — binding may already exist / run known
        logger.debug("register_existing for %s: %s", run_id, exc)

    reconciled = adapter.reconcile_attempt(run_id)
    if reconciled is None:
        reconciled = attempts.get_attempt(
            attempt_id, program_id=program_id, task_id=task_id
        )

    op_result: dict[str, Any] | None = None
    settlement: dict[str, Any] | None = None
    if execution is not None:
        op_result, settlement = _finalize_operation(
            execution=execution,
            recovery=recovery,
            program_id=program_id,
            attempt_id=attempt_id,
            run_id=run_id,
            run_lifecycle=lifecycle,
            stop_reason=status.stop_reason,
            actor=actor,
        )

    return {
        "ok": True,
        "run_id": run_id,
        "attempt_id": attempt_id,
        "program_id": program_id,
        "task_id": task_id,
        "run_lifecycle": lifecycle,
        "run_state": status.state,
        "stop_reason": status.stop_reason,
        "attempt_status": reconciled.get("status") if isinstance(reconciled, dict) else None,
        "attempt": reconciled,
        "operation": op_result,
        "settlement": settlement,
    }


def _resolve_attempt(adapter: Any, attempts: Any, run_id: str) -> dict[str, Any] | None:
    binding = getattr(adapter, "_bindings", {}).get(run_id)
    if binding is not None:
        try:
            return attempts.get_attempt(
                binding.attempt_id,
                program_id=binding.program_id,
                task_id=binding.task_id,
            )
        except ProgramError:
            pass
    finder = getattr(attempts, "find_by_run_id", None)
    if callable(finder):
        found = finder(run_id)
        if isinstance(found, dict):
            return found
    return None


def _finalize_operation(
    *,
    execution: Any,
    recovery: Any | None,
    program_id: str,
    attempt_id: str,
    run_id: str,
    run_lifecycle: str | None,
    stop_reason: str | None,
    actor: str,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    finder = getattr(execution, "find_operation_for_run", None)
    if not callable(finder):
        return None, None
    op = finder(program_id, run_id=run_id, attempt_id=attempt_id)
    if not isinstance(op, dict):
        return None, None

    operation_id = str(op["operation_id"])
    op_status = str(op.get("status") or "")
    target = map_run_lifecycle_to_operation_status(
        run_lifecycle=run_lifecycle, stop_reason=stop_reason
    )

    if op_status not in TERMINAL_OP_STATUSES:
        try:
            op = execution.mark_terminal(
                program_id,
                operation_id,
                status=target,
                usage={
                    "run_lifecycle": run_lifecycle,
                    "stop_reason": stop_reason,
                    "source": "run_terminal_finalize",
                },
            )
        except ProgramError as exc:
            logger.warning(
                "mark_terminal failed for %s/%s: %s",
                program_id,
                operation_id,
                exc,
            )
            op = execution.get_operation(program_id, operation_id)

    settlement = None
    if recovery is not None:
        key = _settlement_idempotency_key(
            operation_id,
            run_lifecycle=run_lifecycle,
            stop_reason=stop_reason,
        )
        try:
            settlement = recovery.record_settlement(
                program_id,
                operation_id,
                classification=CLASS_STARTED,
                reason=(
                    f"run_terminal:{run_lifecycle}"
                    + (f":{stop_reason}" if stop_reason else "")
                )[:4000],
                actor=actor,
                runtime_evidence={
                    "lifecycle": run_lifecycle,
                    "stop_reason": stop_reason,
                    "run_id": run_id,
                    "attempt_id": attempt_id,
                    "attempt_terminal": True,
                },
                release_reservation=False,
                idempotency_key=key,
            )
        except ProgramError as exc:
            logger.warning(
                "record_settlement failed for %s/%s: %s",
                program_id,
                operation_id,
                exc,
            )

    return (dict(op) if isinstance(op, dict) else None), settlement


def attempt_is_terminal(attempt: Mapping[str, Any] | None) -> bool:
    if not isinstance(attempt, dict):
        return False
    return str(attempt.get("status") or "") in TERMINAL_ATTEMPT_STATUSES


_IDEM_SAFE = re.compile(r"[^A-Za-z0-9._:~-]+")


def sanitize_idempotency_key(raw: str, *, max_len: int = 128) -> str:
    """Coerce an idempotency key to the Attempt-execution allowed charset."""
    cleaned = _IDEM_SAFE.sub("_", str(raw or "").strip())
    cleaned = cleaned.strip("._:-") or "idem"
    return cleaned[:max_len]


def _settlement_idempotency_key(
    operation_id: str,
    *,
    run_lifecycle: str | None,
    stop_reason: str | None,
) -> str:
    """Build a settlement key that remains valid when stop reasons contain spaces."""
    return sanitize_idempotency_key(
        f"terminal-settle:{operation_id}:"
        f"{run_lifecycle or 'unknown'}:{stop_reason or 'none'}"
    )
