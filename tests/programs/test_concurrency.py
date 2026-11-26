"""F3a — concurrency helper unit tests (Agent A)."""

from __future__ import annotations

from pathlib import Path

import pytest

from programs.attempts import AttemptStore
from programs.concurrency import (
    DEFAULT_MAX_SEATS,
    HARD_CEILING_MAX_SEATS,
    assert_can_create_seat,
    check_can_create_attempt,
    check_program_attempt_capacity,
    check_seat_attempt_capacity,
    count_nonterminal_attempts,
    count_nonterminal_for_seat,
    effective_parallel_starts,
    resolve_max_concurrent_attempts,
    resolve_max_seats,
    seat_is_assignable,
)
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore


def _seed(tmp_path: Path) -> tuple[AttemptStore, SeatStore, str]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    program = programs.create_program(
        title="P",
        objective="O",
        status="active",
        coordination_mode="operator_directed",
        budgets={"max_seats": 3, "max_concurrent_attempts": 1},
    )
    return attempts, seats, program["program_id"]


def test_resolve_max_seats_defaults_and_ceiling() -> None:
    assert (
        resolve_max_seats(
            {"coordination_mode": "independent_exploration", "budgets": {"max_seats": None}}
        )
        == DEFAULT_MAX_SEATS
    )
    assert (
        resolve_max_seats(
            {"coordination_mode": "operator_directed", "budgets": {"max_seats": None}}
        )
        == DEFAULT_MAX_SEATS
    )
    assert resolve_max_seats({"budgets": {"max_seats": 100}}) == HARD_CEILING_MAX_SEATS
    assert resolve_max_seats({"budgets": {"max_seats": 2}}) == 2


def test_assert_can_create_seat() -> None:
    program = {
        "coordination_mode": "independent_exploration",
        "budgets": {"max_seats": 2},
    }
    assert_can_create_seat(program, current_non_archived_count=0)
    assert_can_create_seat(program, current_non_archived_count=1)
    with pytest.raises(ProgramError) as exc:
        assert_can_create_seat(program, current_non_archived_count=2)
    assert exc.value.code == "seat_cap_exceeded"


def test_seat_is_assignable() -> None:
    assert seat_is_assignable("active") is True
    assert seat_is_assignable("draft") is False
    assert seat_is_assignable("deactivated") is False
    assert seat_is_assignable("archived") is False


def test_effective_parallel_starts() -> None:
    assert effective_parallel_starts(
        max_concurrent_attempts=4, max_concurrent_runs=2, free_seat_slots=3
    ) == 2
    assert effective_parallel_starts(
        max_concurrent_attempts=None, max_concurrent_runs=1
    ) == 1
    assert effective_parallel_starts(
        max_concurrent_attempts=8, max_concurrent_runs=0
    ) == 0


def test_program_and_seat_capacity_checks(tmp_path: Path) -> None:
    attempts, seats, program_id = _seed(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="researcher",
        title="S",
        mandate="Capacity check mandate text.",
    )
    bound = seats.create_assigned_task(program_id, seat["seat_id"], title="T")
    attempt = attempts.create_attempt(program_id, bound["task"]["task_id"])

    assert count_nonterminal_attempts(attempts, program_id) == 1
    assert count_nonterminal_for_seat(attempts, program_id, seat["seat_id"]) == 1

    with pytest.raises(ProgramError) as prog:
        check_program_attempt_capacity(attempts, program_id, adding=1)
    assert prog.value.code == "program_concurrency_exceeded"

    with pytest.raises(ProgramError) as seat_busy:
        check_seat_attempt_capacity(
            attempts, program_id, seat["seat_id"], adding=1
        )
    assert seat_busy.value.code == "seat_active_attempt_exists"

                                                 
    uncapped = attempts.programs.create_program(
        title="U",
        objective="O",
        status="active",
        budgets={"max_concurrent_attempts": None},
    )
    assert resolve_max_concurrent_attempts(uncapped) is None
    check_program_attempt_capacity(attempts, uncapped["program_id"], adding=1)

    attempts.transition(attempt["attempt_id"], "cancelled")
    check_can_create_attempt(
        attempts, program_id, bound["task"]["task_id"], seat_id=seat["seat_id"]
    )
