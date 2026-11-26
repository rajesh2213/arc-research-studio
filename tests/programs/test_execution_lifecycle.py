"""E1 — arm creates zero Attempts; explicit prepare does not execute."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.autonomy import AutonomyStore
from programs.events import ProgramEventStore
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from programs.workstreams import WorkstreamStore


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    workstreams = WorkstreamStore(
        programs, architect=architect, attempts=attempts
    )
    architect.bind_workstreams(workstreams)
    prog = programs.create_program(
        title="E1",
        objective="Separate arm from Attempt preparation",
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    autonomy = AutonomyStore(
        programs, architect=architect, workstreams=workstreams
    )
    return {
        "programs": programs,
        "program_id": prog["program_id"],
        "architect": architect,
        "attempts": attempts,
        "seats": seats,
        "workstreams": workstreams,
        "autonomy": autonomy,
    }


def _intents(n: int = 2):
    return [
        {
            "role": "researcher",
            "title": f"Explorer {i}",
            "mandate": f"Independently investigate angle {i}.",
            "task_title": f"Explore {i}",
            "task_instructions": f"Investigate angle {i} in isolation.",
        }
        for i in range(n)
    ]


def _approve_plan(ctx: dict, *, n: int = 2) -> dict[str, Any]:
    ctx["architect"].enable(
        ctx["program_id"], mandate="Coordinate independent explorers."
    )
    plan = ctx["architect"].propose_plan(
        ctx["program_id"],
        summary="Independent explorers",
        seat_intents=_intents(n),
    )
    return ctx["architect"].approve_plan(ctx["program_id"], plan["plan_id"])


def test_arm_creates_zero_attempts(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _approve_plan(ctx)
    arm = ctx["architect"].arm(ctx["program_id"], plan_id=plan["plan_id"])
    assert arm["attempts_created"] == 0
    assert arm["execution_started"] is False
    assert arm["authorization_granted"] is False
    assert all(item["attempt_id"] is None for item in arm["spawned"])
    assert ctx["attempts"].list_program_attempts(ctx["program_id"]) == []
    assert len(arm["spawned"]) == 2
    assert all(item["seat_id"] and item["task_id"] for item in arm["spawned"])


def test_start_attempts_on_arm_rejected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _approve_plan(ctx, n=1)
    with pytest.raises(ProgramError) as exc:
        ctx["architect"].arm(
            ctx["program_id"],
            plan_id=plan["plan_id"],
            start_attempts=True,
        )
    assert exc.value.code == "unsupported_arm_execution"


def test_prepare_requires_armed_plan(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["architect"].enable(ctx["program_id"], mandate="Gate.")
    plan = ctx["architect"].propose_plan(
        ctx["program_id"], summary="Proposed only", seat_intents=_intents(1)
    )
    with pytest.raises(ProgramError) as exc:
        ctx["architect"].prepare_attempt(
            ctx["program_id"],
            plan_id=plan["plan_id"],
            task_id="task-" + ("a" * 16),
            idempotency_key="no-arm",
        )
    assert exc.value.code == "plan_not_armed"

    ctx["architect"].approve_plan(ctx["program_id"], plan["plan_id"])
    with pytest.raises(ProgramError) as exc2:
        ctx["architect"].prepare_attempt(
            ctx["program_id"],
            plan_id=plan["plan_id"],
            task_id="task-" + ("a" * 16),
            idempotency_key="approved-only",
        )
    assert exc2.value.code == "plan_not_armed"


def test_prepare_creates_queued_attempt_without_running(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _approve_plan(ctx, n=1)
    arm = ctx["architect"].arm(ctx["program_id"], plan_id=plan["plan_id"])
    unit = arm["spawned"][0]
    out = ctx["architect"].prepare_attempt(
        ctx["program_id"],
        plan_id=plan["plan_id"],
        task_id=unit["task_id"],
        seat_id=unit["seat_id"],
        idempotency_key="prep-1",
    )
    assert out["attempt"]["status"] == "queued"
    assert out["execution_started"] is False
    assert out["authorization_granted"] is False
    assert out["research_result_produced"] is False
    assert out["attempt"]["metadata"]["preparation"] == "e1_explicit"
    assert out["attempt"]["metadata"]["architect_plan_id"] == plan["plan_id"]
    # Idempotent replay
    again = ctx["architect"].prepare_attempt(
        ctx["program_id"],
        plan_id=plan["plan_id"],
        task_id=unit["task_id"],
        seat_id=unit["seat_id"],
        idempotency_key="prep-1",
    )
    assert again["attempt"]["attempt_id"] == out["attempt"]["attempt_id"]
    assert again["recovered"] is True
    listed = ctx["architect"].list_prepared_attempts(
        ctx["program_id"], plan_id=plan["plan_id"]
    )
    assert listed["count"] == 1


def test_prepare_idempotency_conflict(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _approve_plan(ctx, n=2)
    arm = ctx["architect"].arm(ctx["program_id"], plan_id=plan["plan_id"])
    a, b = arm["spawned"]
    ctx["architect"].prepare_attempt(
        ctx["program_id"],
        plan_id=plan["plan_id"],
        task_id=a["task_id"],
        idempotency_key="same-key",
    )
    with pytest.raises(ProgramError) as exc:
        ctx["architect"].prepare_attempt(
            ctx["program_id"],
            plan_id=plan["plan_id"],
            task_id=b["task_id"],
            idempotency_key="same-key",
        )
    assert exc.value.code == "idempotency_conflict"


def test_concurrent_same_key_one_attempt(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _approve_plan(ctx, n=1)
    arm = ctx["architect"].arm(ctx["program_id"], plan_id=plan["plan_id"])
    unit = arm["spawned"][0]
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def worker() -> None:
        try:
            barrier.wait(timeout=5)
            results.append(
                ctx["architect"].prepare_attempt(
                    ctx["program_id"],
                    plan_id=plan["plan_id"],
                    task_id=unit["task_id"],
                    seat_id=unit["seat_id"],
                    idempotency_key="concurrent-prep",
                )
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
                                                                                
                                                          
    assert len(ctx["attempts"].list_attempts(ctx["program_id"], unit["task_id"])) == 1
    assert any(isinstance(e, ProgramError) and e.code == "prepare_in_progress" for e in errors) or len(results) == 2
    if len(results) == 2:
        assert results[0]["attempt"]["attempt_id"] == results[1]["attempt"]["attempt_id"]


def test_o3_still_hard_denies_arm_and_attempts(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["autonomy"].ensure_policy(ctx["program_id"], idempotency_key="e1-o3")
    ctx["autonomy"].update_policy(
        ctx["program_id"],
        mode="AUTONOMOUS_WITHIN_LIMITS",
        permissions={"approve_architect_plans": True},
        idempotency_key="e1-o3-u",
    )
    for action in (
        "arm_architect_plans",
        "create_or_start_attempts",
        "issue_execution_grants",
        "execute_live_experiments",
    ):
        d = ctx["autonomy"].authorize(ctx["program_id"], action=action)
        assert d["result"] == "denied"
        assert d["reason_code"] == "hard_denied"
    arm_out = ctx["autonomy"].autonomous_arm_plan(
        ctx["program_id"], "aplan-" + ("b" * 16), idempotency_key="no-arm"
    )
    assert arm_out["authorized"] is False


def test_prepare_does_not_emit_running_workstream(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _approve_plan(ctx, n=1)
    arm = ctx["architect"].arm(ctx["program_id"], plan_id=plan["plan_id"])
                                                                          
    unit = arm["spawned"][0]
    out = ctx["architect"].prepare_attempt(
        ctx["program_id"],
        plan_id=plan["plan_id"],
        task_id=unit["task_id"],
        idempotency_key="idle-prep",
    )
    assert out["attempt"]["status"] == "queued"
    events = ProgramEventStore(ctx["programs"]).list_events(
        ctx["program_id"], limit=100
    )
    types = {e["event_type"] for e in events["events"]}
    assert "attempt_prepared" in types
    assert "workstream_running" not in types
