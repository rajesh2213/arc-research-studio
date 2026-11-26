"""E2.1 — Grant settlement, reissue, reservation release, no silent restore."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempt_execution import AttemptExecutionService
from programs.attempt_execution_recovery import (
    CLASS_NOT_STARTED,
    CLASS_UNKNOWN,
    AttemptExecutionRecoveryService,
)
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
    recovery = AttemptExecutionRecoveryService(
        programs, attempts=attempts, grants=grants, execution=execution
    )
    autonomy = AutonomyStore(programs, architect=architect)
    prog = programs.create_program(
        title="E21",
        objective="Recovery",
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 4, "max_concurrent_attempts": 2},
    )
    return {
        "programs": programs,
        "program_id": prog["program_id"],
        "attempts": attempts,
        "grants": grants,
        "execution": execution,
        "recovery": recovery,
        "autonomy": autonomy,
    }


def _queued(ctx: dict) -> dict[str, Any]:
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="T",
        instructions="Investigate",
        status="ready",
    )
    return ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])


def test_pre_runtime_failure_settlement_and_reissue(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="g1"
    )
    auth = ctx["execution"].authorize_start(
        ctx["program_id"],
        attempt["task_id"],
        attempt["attempt_id"],
        grant_id=grant["grant_id"],
        idempotency_key="start-1",
    )
    op_id = auth["operation"]["operation_id"]
    assert auth["grant"]["status"] == "consumed"

    settled = ctx["recovery"].settle_failed_before_runtime(
        ctx["program_id"],
        op_id,
        reason="prepare_capacity",
        restore_attempt_queued=True,
    )
    settlement = settled["settlement"]
    assert settlement["classification"] == CLASS_NOT_STARTED
    assert settlement["eligible_for_reissue"] is True
    assert settlement["eligible_for_reissue_is_permission"] is False
    assert settlement["reservation_released"] is True

    original = ctx["grants"].get_grant(ctx["program_id"], grant["grant_id"])
    assert original["status"] == "consumed"

    attempt2 = ctx["attempts"].get_attempt(
        attempt["attempt_id"], program_id=ctx["program_id"]
    )
    assert attempt2["status"] == "queued"

    reissued = ctx["recovery"].reissue_grant(
        ctx["program_id"],
        settlement_id=settlement["settlement_id"],
        idempotency_key="reissue-1",
    )
    assert reissued["started"] is False
    new_grant = reissued["grant"]
    assert new_grant["grant_id"] != grant["grant_id"]
    assert new_grant["status"] == "issued"
    assert new_grant["attempt_id"] == attempt["attempt_id"]

    again = ctx["recovery"].reissue_grant(
        ctx["program_id"],
        settlement_id=settlement["settlement_id"],
        idempotency_key="reissue-1",
    )
    assert again["recovered"] is True
    assert again["grant"]["grant_id"] == new_grant["grant_id"]

    original2 = ctx["grants"].get_grant(ctx["program_id"], grant["grant_id"])
    assert original2["status"] == "consumed"


def test_ambiguous_blocks_reissue(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _queued(ctx)
    grant = ctx["grants"].issue(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="g2"
    )
    auth = ctx["execution"].authorize_start(
        ctx["program_id"],
        attempt["task_id"],
        attempt["attempt_id"],
        grant_id=grant["grant_id"],
        idempotency_key="start-2",
    )
    op_id = auth["operation"]["operation_id"]
    ctx["recovery"].mark_submitted(
        ctx["program_id"], op_id, run_id="run-ambiguous01"
    )
    result = ctx["recovery"].reconcile_operation(
        ctx["program_id"],
        op_id,
        runtime_evidence={},
        idempotency_key="rec-2",
    )
    assert result["classification"]["classification"] == CLASS_UNKNOWN
    assert result["settlement"]["eligible_for_reissue"] is False
    assert result["relaunched"] is False

    with pytest.raises(ProgramError) as exc:
        ctx["recovery"].reissue_grant(
            ctx["program_id"],
            settlement_id=result["settlement"]["settlement_id"],
            idempotency_key="bad-reissue",
        )
    assert exc.value.code in {
        "reissue_not_eligible",
        "reissue_blocked_active_or_unknown",
    }


def test_o3_still_hard_denies_grants(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["autonomy"].ensure_policy(ctx["program_id"], idempotency_key="p")
    ctx["autonomy"].update_policy(
        ctx["program_id"],
        mode="AUTONOMOUS_WITHIN_LIMITS",
        idempotency_key="pu",
    )
    d = ctx["autonomy"].authorize(ctx["program_id"], action="issue_execution_grants")
    assert d["result"] == "denied"


def test_released_reservation_does_not_count_inflight(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    a1 = _queued(ctx)
    a2 = _queued(ctx)
    g1 = ctx["grants"].issue(
        ctx["program_id"], a1["attempt_id"], idempotency_key="cap1"
    )
    auth1 = ctx["execution"].authorize_start(
        ctx["program_id"],
        a1["task_id"],
        a1["attempt_id"],
        grant_id=g1["grant_id"],
        idempotency_key="s1",
    )
    ctx["recovery"].settle_failed_before_runtime(
        ctx["program_id"],
        auth1["operation"]["operation_id"],
        reason="simulate_fail",
        restore_attempt_queued=True,
    )
    g2 = ctx["grants"].issue(
        ctx["program_id"], a2["attempt_id"], idempotency_key="cap2"
    )
                                                                         
    auth2 = ctx["execution"].authorize_start(
        ctx["program_id"],
        a2["task_id"],
        a2["attempt_id"],
        grant_id=g2["grant_id"],
        idempotency_key="s2",
    )
    assert auth2["allowed"] is True
