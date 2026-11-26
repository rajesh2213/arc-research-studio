"""F3a concurrency policy helpers (program / seat / capacity refuse).

Pure enforcement against Attempt + Program documents. Does **not** invent a
worker queue: when caps are exhausted callers must refuse with stable 409 codes
(``program_concurrency_exceeded``, ``seat_active_attempt_exists``,
``seat_cap_exceeded``, ``capacity``).

Locking contract
----------------
All count/check helpers that take ``AttemptStore`` acquire ``programs._lock``
(or expect the caller to already hold it via the ``*_unlocked`` variants).
Seat create/assign indexes (Agent A) must use the **same** program lock so
seat + task + attempt index updates stay atomic with these checks.

``RunManager`` capacity is a separate process-local lock inside the manager.
Effective parallel starts =
``min(max_concurrent_attempts, max_concurrent_runs, remaining per-seat slots)``.

Default workspace ``budgets.max_concurrent_runs = 1``. Operators must raise it
(≥ program ``max_concurrent_attempts``) for true parallel seat Attempts.
Raising it is safe for F3a: RunManager isolates cancel flags and events by
``run_id`` (see ``tests/runtime/test_run_manager.py`` concurrent starts).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from programs.store import ProgramError

if TYPE_CHECKING:
    from programs.attempts import AttemptStore

# Mirrored from AttemptStore to avoid import cycles at module load.
_NON_TERMINAL = frozenset({"queued", "starting", "running", "cancel_requested"})

# Stable refuse codes (HTTP 409 via api.attempts mapping).
CODE_ACTIVE_ATTEMPT_EXISTS = "active_attempt_exists"
CODE_SEAT_ACTIVE_ATTEMPT_EXISTS = "seat_active_attempt_exists"
CODE_PROGRAM_CONCURRENCY_EXCEEDED = "program_concurrency_exceeded"
CODE_SEAT_CAP_EXCEEDED = "seat_cap_exceeded"
CODE_CAPACITY = "capacity"

DEFAULT_MAX_SEATS = 4
HARD_CEILING_MAX_SEATS = 16
HARD_CEILING_MAX_CONCURRENT_ATTEMPTS = 16

_MODES_WITH_DEFAULT_SEAT_CAP = frozenset(
    {"independent_exploration", "operator_directed"}
)


def resolve_max_concurrent_attempts(program: Mapping[str, Any]) -> int | None:
    """Return program cap or ``None`` when uncapped (still bounded by RunManager)."""
    budgets = program.get("budgets") if isinstance(program.get("budgets"), dict) else {}
    raw = budgets.get("max_concurrent_attempts")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ProgramError(
            "invalid_request",
            "max_concurrent_attempts is invalid",
            fields=["budgets", "max_concurrent_attempts"],
        )
    return min(raw, HARD_CEILING_MAX_CONCURRENT_ATTEMPTS)


def resolve_max_seats(program: Mapping[str, Any]) -> int:
    """Seat create cap. ``null`` → default 4 under operator/independent modes."""
    budgets = program.get("budgets") if isinstance(program.get("budgets"), dict) else {}
    raw = budgets.get("max_seats")
    mode = str(program.get("coordination_mode") or "operator_directed")
    if raw is None:
        if mode in _MODES_WITH_DEFAULT_SEAT_CAP:
            return DEFAULT_MAX_SEATS
        return DEFAULT_MAX_SEATS
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ProgramError(
            "invalid_request",
            "max_seats is invalid",
            fields=["budgets", "max_seats"],
        )
    return min(raw, HARD_CEILING_MAX_SEATS)


def effective_parallel_starts(
    *,
    max_concurrent_attempts: int | None,
    max_concurrent_runs: int,
    free_seat_slots: int | None = None,
) -> int:
    """Honest upper bound on simultaneous Attempt starts."""
    if max_concurrent_runs < 1:
        return 0
    bound = max_concurrent_runs
    if max_concurrent_attempts is not None:
        bound = min(bound, max(0, max_concurrent_attempts))
    if free_seat_slots is not None:
        bound = min(bound, max(0, free_seat_slots))
    return bound


def seat_is_assignable(status: str) -> bool:
    """Only ``active`` seats accept new task assignments / attempt creates."""
    return status == "active"


def assert_can_create_seat(
    program: Mapping[str, Any],
    *,
    current_non_archived_count: int,
) -> None:
    """Raise ``seat_cap_exceeded`` when creating another seat would exceed the cap."""
    cap = resolve_max_seats(program)
    if current_non_archived_count >= cap:
        raise ProgramError(
            CODE_SEAT_CAP_EXCEEDED,
            f"program already has {current_non_archived_count} seats (cap {cap})",
            fields=["program_id"],
        )


def count_nonterminal_attempts(
    store: AttemptStore, program_id: str
) -> int:
    with store.programs._lock:
        return count_nonterminal_attempts_unlocked(store, program_id)


def count_nonterminal_attempts_unlocked(
    store: AttemptStore, program_id: str
) -> int:
    return len(list_nonterminal_attempts_unlocked(store, program_id))


def list_nonterminal_attempts_unlocked(
    store: AttemptStore, program_id: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for attempt in store._iter_program_attempts_unlocked(program_id):
        if attempt.get("status") in _NON_TERMINAL:
            rows.append(attempt)
    return rows


def count_nonterminal_for_seat(
    store: AttemptStore, program_id: str, seat_id: str
) -> int:
    with store.programs._lock:
        return count_nonterminal_for_seat_unlocked(store, program_id, seat_id)


def count_nonterminal_for_seat_unlocked(
    store: AttemptStore, program_id: str, seat_id: str
) -> int:
    total = 0
    for attempt in list_nonterminal_attempts_unlocked(store, program_id):
        if attempt.get("seat_id") == seat_id:
            total += 1
    return total


def check_program_attempt_capacity(
    store: AttemptStore,
    program_id: str,
    *,
    adding: int = 1,
    exclude_attempt_id: str | None = None,
) -> None:
    """Refuse when non-terminal Attempts + ``adding`` would exceed program cap."""
    with store.programs._lock:
        check_program_attempt_capacity_unlocked(
            store,
            program_id,
            adding=adding,
            exclude_attempt_id=exclude_attempt_id,
        )


def check_program_attempt_capacity_unlocked(
    store: AttemptStore,
    program_id: str,
    *,
    adding: int = 1,
    exclude_attempt_id: str | None = None,
) -> None:
    program = store.programs._read_program(program_id)
    cap = resolve_max_concurrent_attempts(program)
    if cap is None:
        return
    active = list_nonterminal_attempts_unlocked(store, program_id)
    if exclude_attempt_id is not None:
        active = [row for row in active if row.get("attempt_id") != exclude_attempt_id]
    if len(active) + adding > cap:
        raise ProgramError(
            CODE_PROGRAM_CONCURRENCY_EXCEEDED,
            f"program already has {len(active)} non-terminal attempts (cap {cap})",
            fields=["program_id"],
        )


def check_seat_attempt_capacity(
    store: AttemptStore,
    program_id: str,
    seat_id: str | None,
    *,
    adding: int = 1,
    exclude_attempt_id: str | None = None,
) -> None:
    """At most one non-terminal Attempt per seat across its Tasks."""
    if seat_id is None:
        return
    with store.programs._lock:
        check_seat_attempt_capacity_unlocked(
            store,
            program_id,
            seat_id,
            adding=adding,
            exclude_attempt_id=exclude_attempt_id,
        )


def check_seat_attempt_capacity_unlocked(
    store: AttemptStore,
    program_id: str,
    seat_id: str | None,
    *,
    adding: int = 1,
    exclude_attempt_id: str | None = None,
) -> None:
    if seat_id is None:
        return
    active = list_nonterminal_attempts_unlocked(store, program_id)
    seat_active = [
        row
        for row in active
        if row.get("seat_id") == seat_id
        and row.get("attempt_id") != exclude_attempt_id
    ]
    if len(seat_active) + adding > 1:
        raise ProgramError(
            CODE_SEAT_ACTIVE_ATTEMPT_EXISTS,
            "seat already has a non-terminal attempt",
            fields=["seat_id"],
        )


def check_can_create_attempt(
    store: AttemptStore,
    program_id: str,
    task_id: str,
    *,
    seat_id: str | None = None,
) -> None:
    """Gate Attempt create (and retry=create). Caller may already hold the lock."""
    with store.programs._lock:
        check_can_create_attempt_unlocked(
            store, program_id, task_id, seat_id=seat_id
        )


def check_can_create_attempt_unlocked(
    store: AttemptStore,
    program_id: str,
    task_id: str,
    *,
    seat_id: str | None = None,
) -> None:
    # Per-task one-active is enforced inside AttemptStore.create_attempt.
    # Program + seat caps are F3a additions.
    check_program_attempt_capacity_unlocked(store, program_id, adding=1)
    resolved_seat = seat_id
    if resolved_seat is None:
        program = store.programs._read_program(program_id)
        task = store.programs._find_task(program, task_id)
        raw = task.get("seat_id")
        resolved_seat = raw if isinstance(raw, str) else None
    check_seat_attempt_capacity_unlocked(
        store, program_id, resolved_seat, adding=1
    )


def check_can_start_attempt(
    store: AttemptStore,
    program_id: str,
    attempt: Mapping[str, Any],
) -> None:
    """Gate Attempt start/retry-start.

    A queued Attempt already counts toward program/seat concurrency. This check
    re-validates seats and ensures we never invent a capacity wait-queue: if the
    Attempt is somehow not already counted (should not happen), refuse.
    """
    with store.programs._lock:
        check_can_start_attempt_unlocked(store, program_id, attempt)


def check_can_start_attempt_unlocked(
    store: AttemptStore,
    program_id: str,
    attempt: Mapping[str, Any],
) -> None:
    attempt_id = attempt.get("attempt_id")
    if not isinstance(attempt_id, str):
        raise ProgramError(
            "invalid_attempt_id", "attempt id is invalid", fields=["attempt_id"]
        )
    status = str(attempt.get("status") or "")
    if status != "queued":
        raise ProgramError(
            "invalid_status_transition",
            "only queued attempts can be started",
            fields=["status"],
        )
    # Queued rows already occupy the program/seat slot — adding=0 with exclude none.
    # Re-check absolute caps in case budgets were tightened after create.
    program = store.programs._read_program(program_id)
    cap = resolve_max_concurrent_attempts(program)
    if cap is not None:
        active = list_nonterminal_attempts_unlocked(store, program_id)
        if len(active) > cap:
            raise ProgramError(
                CODE_PROGRAM_CONCURRENCY_EXCEEDED,
                f"program has {len(active)} non-terminal attempts (cap {cap})",
                fields=["program_id"],
            )
    seat_id = attempt.get("seat_id")
    if isinstance(seat_id, str):
        seat_active = [
            row
            for row in list_nonterminal_attempts_unlocked(store, program_id)
            if row.get("seat_id") == seat_id
        ]
        # Own queued Attempt is the one allowed slot.
        others = [row for row in seat_active if row.get("attempt_id") != attempt_id]
        if others:
            raise ProgramError(
                CODE_SEAT_ACTIVE_ATTEMPT_EXISTS,
                "seat already has a non-terminal attempt",
                fields=["seat_id"],
            )


def check_run_manager_capacity(manager: Any) -> None:
    """Refuse when RunManager has no free slot — never fake a queue."""
    capacity = getattr(manager, "capacity", None)
    in_use = getattr(manager, "in_use", None)
    if not isinstance(capacity, int) or not isinstance(in_use, int):
        return
    if in_use >= capacity:
        raise ProgramError(
            CODE_CAPACITY,
            "the run manager is already at its concurrency limit",
            fields=["capacity"],
        )
