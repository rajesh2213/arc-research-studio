"""E2 — Attempt-scoped grants, authorized start, concurrency, O3 hard-deny."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempt_execution import AttemptExecutionService
from programs.attempt_grants import AttemptGrantStore
from programs.attempts import AttemptStore
from programs.autonomy import AutonomyStore
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    grants = AttemptGrantStore(
        programs, attempts=attempts, architect=architect
    )
    execution = AttemptExecutionService(
        programs, attempts=attempts, grants=grants
    )
    autonomy = AutonomyStore(programs, architect=architect)
    prog = programs.create_program(
        title="E2",
        objective="Governed Attempt execution",
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 6, "max_concurrent_attempts": 2, "max_rounds": 3},
    )
    return {
        "programs": programs,
        "program_id": prog["program_id"],
        "attempts": attempts,
        "seats": seats,
        "architect": architect,
        "grants": grants,
        "execution": execution,
        "autonomy": autonomy,
    }


def _queued_attempt(ctx: dict) -> dict[str, Any]:
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Investigate",
        description="Run research",
        instructions="Answer the research question carefully.",
        status="ready",
    )
    return ctx["attempts"].create_attempt(
        ctx["program_id"], task["task_id"]
    )


def test_issue_grant_does_not_start(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued_attempt(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"],
        attempt["attempt_id"],
        idempotency_key="g1",
    )
    assert grant["grant_id"].startswith("xga-")
    assert grant["status"] == "issued"
    assert grant["attempt_id"] == attempt["attempt_id"]
    got = ctx["attempts"].get_attempt(
        attempt["attempt_id"], program_id=ctx["program_id"]
    )
    assert got["status"] == "queued"


def test_reject_grant_for_non_queued(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued_attempt(ctx)
    ctx["attempts"].transition(
        attempt["attempt_id"],
        "cancelled",
        program_id=ctx["program_id"],
        task_id=attempt["task_id"],
        error={"code": "cancelled", "message": "stop"},
    )
    with pytest.raises(ProgramError) as exc:
        ctx["grants"].issue(
            ctx["program_id"],
            attempt["attempt_id"],
            idempotency_key="bad",
        )
    assert exc.value.code == "invalid_attempt_status"


def test_authorize_start_consumes_grant_once(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued_attempt(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="g2"
    )
    auth = ctx["execution"].authorize_start(
        ctx["program_id"],
        attempt["task_id"],
        attempt["attempt_id"],
        grant_id=grant["grant_id"],
        idempotency_key="start-1",
    )
    assert auth["allowed"] is True
    assert auth["grant"]["status"] == "consumed"
    assert auth["ticket"]["grant_id"] == grant["grant_id"]

    with pytest.raises(ProgramError) as exc:
        ctx["execution"].authorize_start(
            ctx["program_id"],
            attempt["task_id"],
            attempt["attempt_id"],
            grant_id=grant["grant_id"],
            idempotency_key="start-2",
        )
    assert exc.value.code == "grant_already_consumed"

    # Idempotent replay of same start key
    again = ctx["execution"].authorize_start(
        ctx["program_id"],
        attempt["task_id"],
        attempt["attempt_id"],
        grant_id=grant["grant_id"],
        idempotency_key="start-1",
    )
    assert again["recovered"] is True
    assert again["operation"]["operation_id"] == auth["operation"]["operation_id"]


def test_grant_scope_mismatch(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    a = _queued_attempt(ctx)
    b = _queued_attempt(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"], a["attempt_id"], idempotency_key="scope"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["grants"].validate_for_start(
            ctx["program_id"], grant["grant_id"], attempt_id=b["attempt_id"]
        )
    assert exc.value.code == "grant_scope_mismatch"


def test_revoke_blocks_start(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued_attempt(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="rev"
    )
    ctx["grants"].revoke(ctx["program_id"], grant["grant_id"], rationale="stop")
    with pytest.raises(ProgramError) as exc:
        ctx["execution"].authorize_start(
            ctx["program_id"],
            attempt["task_id"],
            attempt["attempt_id"],
            grant_id=grant["grant_id"],
            idempotency_key="start-rev",
        )
    assert exc.value.code == "grant_revoked"


def test_concurrent_consume_one_winner(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued_attempt(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="race"
    )
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def worker(key: str) -> None:
        try:
            barrier.wait(timeout=5)
            results.append(
                ctx["execution"].authorize_start(
                    ctx["program_id"],
                    attempt["task_id"],
                    attempt["attempt_id"],
                    grant_id=grant["grant_id"],
                    idempotency_key=key,
                )
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("c1",))
    t2 = threading.Thread(target=worker, args=("c2",))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert len(results) == 1
    assert len(errors) == 1
    assert isinstance(errors[0], ProgramError)
    assert errors[0].code == "grant_already_consumed"
    got = ctx["grants"].get_grant(ctx["program_id"], grant["grant_id"])
    assert got["status"] == "consumed"
    assert got["starts_consumed"] == 1


def test_o3_cannot_issue_or_start(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["autonomy"].ensure_policy(ctx["program_id"], idempotency_key="e2")
    ctx["autonomy"].update_policy(
        ctx["program_id"],
        mode="AUTONOMOUS_WITHIN_LIMITS",
        idempotency_key="e2u",
    )
    for action in (
        "issue_execution_grants",
        "create_or_start_attempts",
        "execute_live_experiments",
    ):
        d = ctx["autonomy"].authorize(ctx["program_id"], action=action)
        assert d["result"] == "denied"
        assert d["reason_code"] == "hard_denied"


def test_plan_armed_required_when_plan_linked(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["architect"].enable(ctx["program_id"], mandate="Gate plan.")
    plan = ctx["architect"].propose_plan(
        ctx["program_id"],
        summary="Needs arm",
        seat_intents=[
            {
                "role": "researcher",
                "title": "R",
                "mandate": "Investigate.",
                "task_title": "T",
                "task_instructions": "Do the work.",
            }
        ],
    )
                                                                   
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Linked",
        instructions="Work",
        status="ready",
    )
    attempt = ctx["attempts"].create_attempt(
        ctx["program_id"],
        task["task_id"],
        metadata={"architect_plan_id": plan["plan_id"]},
    )
    with pytest.raises(ProgramError) as exc:
        ctx["grants"].issue(
            ctx["program_id"], attempt["attempt_id"], idempotency_key="unarmed"
        )
    assert exc.value.code == "plan_not_armed"
