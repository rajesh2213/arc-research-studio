"""Approach A — fleet prepare partial success + execution-results drafts."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore


def _stores(tmp_path: Path):
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(programs, workspace="ws", seats=seats, attempts=attempts)
    architect.bind_attempts_bidirectional(attempts)
    program = programs.create_program(
        title="Fleet",
        objective="Multi-seat research",
        coordination_mode="independent_exploration",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    return architect, seats, attempts, programs, program["program_id"]


def _arm_two(architect: ArchitectStore, program_id: str) -> dict[str, Any]:
    architect.enable(program_id, mandate="Coordinate independent seats.")
    plan = architect.propose_plan(
        program_id,
        summary="Explore two angles",
        seat_intents=[
            {
                "role": "researcher",
                "title": "Explorer A",
                "mandate": "Independently investigate angle A.",
                "task_title": "Explore A",
                "task_instructions": "Investigate A in isolation.",
            },
            {
                "role": "researcher",
                "title": "Explorer B",
                "mandate": "Independently investigate angle B.",
                "task_title": "Explore B",
                "task_instructions": "Investigate B in isolation.",
            },
        ],
        coordination_pattern="independent_exploration",
    )
    architect.approve_plan(program_id, plan["plan_id"])
    return architect.arm(program_id, plan_id=plan["plan_id"])


def test_prepare_fleet_all_success_and_idempotent(tmp_path: Path) -> None:
    architect, _seats, _attempts, _programs, program_id = _stores(tmp_path)
    armed = _arm_two(architect, program_id)
    plan_id = armed["plan"]["plan_id"]
    assert armed["synthesis"]["draft_phase"] == "plan_setup"

    first = architect.prepare_fleet(
        program_id, plan_id=plan_id, fleet_idempotency_key="fleet-key-1"
    )
    assert first["all_prepared"] is True
    assert first["prepared_count"] == 2
    assert first["failed_count"] == 0
    assert first["execution_started"] is False
    assert first["authorization_granted"] is False
    ids = {row["attempt"]["attempt_id"] for row in first["prepared"]}

    second = architect.prepare_fleet(
        program_id, plan_id=plan_id, fleet_idempotency_key="fleet-key-1"
    )
    assert second["all_prepared"] is True
    ids2 = {row["attempt"]["attempt_id"] for row in second["prepared"]}
    assert ids2 == ids
    assert all(row.get("recovered") for row in second["prepared"])


def test_prepare_fleet_partial_success(tmp_path: Path) -> None:
    architect, _seats, attempts, _programs, program_id = _stores(tmp_path)
    armed = _arm_two(architect, program_id)
    plan_id = armed["plan"]["plan_id"]
    spawned = list(armed["spawned"])
    assert len(spawned) == 2

    calls = {"n": 0}
    real_prepare = architect.prepare_attempt

    def flaky_prepare(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ProgramError(
                "simulated_prepare_failure",
                "forced failure for partial fleet test",
                fields=["task_id"],
            )
        return real_prepare(*args, **kwargs)

    with patch.object(architect, "prepare_attempt", side_effect=flaky_prepare):
        result = architect.prepare_fleet(
            program_id, plan_id=plan_id, fleet_idempotency_key="fleet-partial"
        )

    assert result["partial"] is True
    assert result["prepared_count"] == 1
    assert result["failed_count"] == 1
    surviving = result["prepared"][0]["attempt"]["attempt_id"]
    assert surviving.startswith("att-")
                                        
    attempts.get_attempt(
        surviving,
        program_id=program_id,
        task_id=result["prepared"][0]["task_id"],
    )


def test_execution_results_draft_is_provisional(tmp_path: Path) -> None:
    architect, _seats, attempts, _programs, program_id = _stores(tmp_path)
    armed = _arm_two(architect, program_id)
    plan_id = armed["plan"]["plan_id"]
    fleet = architect.prepare_fleet(
        program_id, plan_id=plan_id, fleet_idempotency_key="fleet-exec"
    )
    for row in fleet["prepared"]:
        attempt = row["attempt"]
        attempts.record_provider_provenance(
            attempt["attempt_id"],
            program_id=program_id,
            task_id=attempt["task_id"],
            provider="scripted",
            model="lab",
            provider_kind="scripted",
            locality="local",
            source="test",
        )
        attempts.transition(
            attempt["attempt_id"],
            "failed",
            program_id=program_id,
            task_id=attempt["task_id"],
            error={"code": "test_stop", "message": "stopped before runtime"},
        )

    draft = architect.draft_execution_results(program_id, plan_id=plan_id)
    assert draft["draft_phase"] == "execution_results"
    assert draft["verified"] is False
    assert draft["fleet_outcome"] == "no_successful_seat_result"
    assert all(
        outcome.get("provider") == "scripted" for outcome in draft["seat_outcomes"]
    )
    again = architect.draft_execution_results(program_id, plan_id=plan_id)
    assert again["synthesis_id"] == draft["synthesis_id"]
