"""F3a start-path orchestration: isolation manifest + concurrency gates.

Coordinates Attempt start preparation under ``ProgramStore._lock`` so concurrent
HTTP starts cannot race past program/seat caps. Does **not** start Runs —
``LocalRuntimeAdapter`` + ``RunManager`` remain the only execution path.

Atomicity
---------
``prepare_attempt_start`` holds ``programs._lock`` while it:

1. Loads Attempt + Task + Program
2. Enforces program / seat concurrency (refuse, never queue)
3. Builds a deterministic ``input_manifest``
4. Validates operator problem overrides for peer leakage
5. Persists ``metadata.input_manifest`` while status is still ``queued``

Then the lock is released and the caller invokes ``LocalRuntimeAdapter.start``,
which acquires a ``RunManager`` slot. If that fails with ``capacity``, the
Attempt transitions to ``failed`` (existing F2 adapter behaviour) — it is
**never** left ``queued`` because a worker was busy after the operator called
start.

Cancel / failure isolation
--------------------------
Cancel signals one ``run_id`` only. Peer Attempts keep their own cancel flags
and Attempt rows. Retries create a **new** Attempt (F2).
"""

from __future__ import annotations

from typing import Any, Mapping

from programs.concurrency import (
    CODE_CAPACITY,
    check_can_start_attempt_unlocked,
    check_run_manager_capacity,
)
from programs.isolation import (
    assert_independent_problem,
    build_input_manifest,
    peer_attempt_ids_for_start,
    validate_input_manifest,
)
from programs.store import ProgramError


def prepare_attempt_start(
    store: Any,
    program_id: str,
    task_id: str,
    attempt_id: str,
    *,
    problem: Mapping[str, Any] | None = None,
    problem_source: str | None = None,
    manager: Any | None = None,
) -> dict[str, Any]:
    """Race-safe start gate. Returns public Attempt after recording the manifest.

    Raises ``ProgramError`` with stable codes:
    ``program_concurrency_exceeded``, ``seat_active_attempt_exists``,
    ``capacity``, ``isolation_violation``, ``invalid_status_transition``.

    When ``capacity`` is refused after the operator called start, the Attempt is
    transitioned to ``failed`` (not left ``queued`` waiting for a worker).
    """
    with store.programs._lock:
        attempt = store._load_scoped_unlocked(
            attempt_id, program_id=program_id, task_id=task_id
        )
        check_can_start_attempt_unlocked(store, program_id, attempt)

        if manager is not None:
            try:
                check_run_manager_capacity(manager)
            except ProgramError as exc:
                if getattr(exc, "code", None) == CODE_CAPACITY:
                    # Operator called start — fail closed, do not lurk in queued.
                    # Must use unlocked path: we already hold programs._lock.
                    store._fail_start_capacity_unlocked(
                        attempt_id,
                        program_id=program_id,
                        task_id=task_id,
                        message=str(exc) or "run manager at concurrency limit",
                    )
                raise

        program = store.programs._read_program(program_id)
        task = store.programs._find_task(program, task_id)
        seat_id = attempt.get("seat_id")
        if not isinstance(seat_id, str):
            raw_seat = task.get("seat_id")
            seat_id = raw_seat if isinstance(raw_seat, str) else None

        source = problem_source
        if source is None:
            source = (
                "operator_problem_override"
                if problem is not None
                else "task_instructions"
            )
        coordination = str(
            program.get("coordination_mode") or "independent_exploration"
        )
        manifest = build_input_manifest(
            program_id=program_id,
            task_id=task_id,
            seat_id=seat_id,
            coordination_mode=coordination,
            problem_source=source,
        )
        validate_input_manifest(manifest)

        if problem is not None:
            peers = peer_attempt_ids_for_start(
                program_attempts=list(
                    store._iter_program_attempts_unlocked(program_id)
                ),
                own_attempt_id=attempt_id,
                own_task_id=task_id,
                own_seat_id=seat_id,
            )
            peer_runs: set[str] = set()
            for row in store._iter_program_attempts_unlocked(program_id):
                if row.get("attempt_id") in peers:
                    rid = row.get("run_id")
                    if isinstance(rid, str) and rid:
                        peer_runs.add(rid)
            assert_independent_problem(
                problem,
                own_attempt_id=attempt_id,
                own_seat_id=seat_id,
                forbidden_attempt_ids=peers,
                forbidden_run_ids=peer_runs,
            )

        return store._attach_start_manifest_unlocked(
            attempt_id,
            manifest=manifest,
            seat_id=seat_id if attempt.get("seat_id") is None else None,
            program_id=program_id,
            task_id=task_id,
        )


def record_concurrency_refused(
    *,
    code: str,
    program_id: str,
    task_id: str | None = None,
    attempt_id: str | None = None,
    seat_id: str | None = None,
) -> dict[str, Any]:
    """Optional audit payload for program events (Agent A/C may append)."""
    return {
        "event_type": "concurrency_refused",
        "program_id": program_id,
        "task_id": task_id,
        "attempt_id": attempt_id,
        "seat_id": seat_id,
        "payload": {"code": code},
    }
