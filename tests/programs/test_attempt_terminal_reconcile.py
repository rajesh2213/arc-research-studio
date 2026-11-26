"""Canonical Run→Attempt terminal reconcile + E2.1 settlement (no real providers)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from api.application import LocalApplication
from api.attempts import finalize_terminal_for_workspace
from programs.architect import ArchitectStore
from programs.attempt_execution import AttemptExecutionService
from programs.attempt_execution_recovery import (
    AttemptExecutionRecoveryService,
    OP_COMPLETED,
    OP_FAILED,
)
from programs.attempt_grants import AttemptGrantStore
from programs.attempt_terminal import (
    finalize_run_terminal,
    map_run_lifecycle_to_operation_status,
)
from programs.attempts import AttemptStore, map_run_observation_to_attempt_status
from programs.concurrency import count_nonterminal_attempts
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from runtime.local_adapter import LocalRuntimeAdapter
from runtime.manager import RunManager
from tests.agents.test_research_graph import _QUESTION
from tests.runtime.test_runtime_composition import _answers, _compose, _config


def _runtime_stack(tmp_path: Path):
    runtime, _lit = _compose(
        tmp_path,
        _config(),
        {("lab", "local-7b"): _answers()},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=2, recover=False)
    workspace = runtime.workspace.root.name
    programs = ProgramStore(runtime.workspace.root)
    attempts = AttemptStore(programs, workspace=workspace)
    seats = SeatStore(programs, workspace=workspace, attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace=workspace, seats=seats, attempts=attempts
    )
    attempts.bind_architect(architect)
    architect.bind_attempts_bidirectional(attempts)
    grants = AttemptGrantStore(programs, attempts=attempts, architect=architect)
    execution = AttemptExecutionService(programs, attempts=attempts, grants=grants)
    recovery = AttemptExecutionRecoveryService(
        programs, attempts=attempts, grants=grants, execution=execution
    )
    adapter = LocalRuntimeAdapter(manager, workspace=workspace, attempt_store=attempts)

    def on_terminal(run_id: str) -> None:
        finalize_run_terminal(
            adapter=adapter,
            attempts=attempts,
            run_id=run_id,
            execution=execution,
            recovery=recovery,
            actor="test.terminal",
        )

    manager.set_on_run_terminal(on_terminal)
    program = programs.create_program(
        title="Terminal reconcile",
        objective="Lifecycle",
        status="active",
        budgets={"max_seats": 4, "max_concurrent_attempts": 2, "max_rounds": 3},
    )
    return {
        "manager": manager,
        "adapter": adapter,
        "programs": programs,
        "attempts": attempts,
        "grants": grants,
        "execution": execution,
        "recovery": recovery,
        "program_id": program["program_id"],
        "workspace": workspace,
    }


def _authorize_queued(ctx: dict) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Investigate",
        instructions=_QUESTION,
        status="ready",
    )
    attempt = ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])
    grant = ctx["grants"].issue(
        ctx["program_id"],
        attempt["attempt_id"],
        idempotency_key=f"g-{attempt['attempt_id']}",
    )
    auth = ctx["execution"].authorize_start(
        ctx["program_id"],
        task["task_id"],
        attempt["attempt_id"],
        grant_id=grant["grant_id"],
        idempotency_key=f"start-{attempt['attempt_id']}",
    )
    return attempt, grant, auth["operation"]


def _place_start(ctx: dict, attempt: dict, operation: dict) -> str:
    handle = ctx["adapter"].place(attempt)
    run_id = ctx["adapter"].allocate_run_id()
    ctx["attempts"].bind_run(
        attempt["attempt_id"],
        run_id,
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    ctx["attempts"].transition(
        attempt["attempt_id"],
        "starting",
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    ctx["execution"].mark_started(
        attempt["program_id"], operation["operation_id"], run_id=run_id
    )
    ctx["adapter"].start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": run_id,
        },
    )
    return run_id


def _wait_attempt_terminal(ctx: dict, attempt: dict, timeout: float = 60) -> dict[str, Any]:
    deadline_steps = int(timeout / 0.05)
    got = None
    for _ in range(deadline_steps):
        got = ctx["attempts"].get_attempt(
            attempt["attempt_id"],
            program_id=attempt["program_id"],
            task_id=attempt["task_id"],
        )
        if got["status"] in {"completed", "failed", "cancelled", "interrupted"}:
            return got
        threading.Event().wait(0.05)
    assert got is not None
    return got


def test_mapping_contracts() -> None:
    assert (
        map_run_observation_to_attempt_status(
            run_lifecycle="limited",
            run_state="limited",
            stop_reason="evidence_unresolved",
        )
        == "failed"
    )
    assert (
        map_run_observation_to_attempt_status(
            run_lifecycle="completed", run_state="completed"
        )
        == "completed"
    )
    assert (
        map_run_observation_to_attempt_status(
            run_lifecycle="failed", run_state="failed"
        )
        == "failed"
    )
    assert (
        map_run_observation_to_attempt_status(
            run_lifecycle="limited",
            run_state="cancelled",
            stop_reason="cancelled",
        )
        == "cancelled"
    )
    assert (
        map_run_lifecycle_to_operation_status(
            run_lifecycle="limited", stop_reason="evidence_unresolved"
        )
        == OP_FAILED
    )
    assert map_run_lifecycle_to_operation_status(run_lifecycle="completed") == OP_COMPLETED


def test_worker_completed_reconciles_without_http_get(tmp_path: Path) -> None:
    ctx = _runtime_stack(tmp_path)
    attempt, grant, operation = _authorize_queued(ctx)
    before = count_nonterminal_attempts(ctx["attempts"], ctx["program_id"])
    assert before >= 1

    run_id = _place_start(ctx, attempt, operation)
    finished = ctx["manager"].wait(run_id, timeout=60)
    assert finished.lifecycle == "completed"

    got = _wait_attempt_terminal(ctx, attempt)
    assert got["status"] == "completed"
    assert got["run_id"] == run_id

    refreshed_grant = ctx["grants"].get_grant(ctx["program_id"], grant["grant_id"])
    assert refreshed_grant["status"] == "consumed"

    op = ctx["execution"].get_operation(ctx["program_id"], operation["operation_id"])
    assert op["status"] == OP_COMPLETED
    assert op.get("settlement_id")

    after = count_nonterminal_attempts(ctx["attempts"], ctx["program_id"])
    assert after == before - 1


def test_limited_maps_to_failed_with_stop_reason(tmp_path: Path) -> None:
    ctx = _runtime_stack(tmp_path)
    attempt, grant, _operation = _authorize_queued(ctx)
    ctx["attempts"].transition(
        attempt["attempt_id"],
        "starting",
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    ctx["attempts"].bind_run(
        attempt["attempt_id"],
        "run-" + "c" * 16,
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    result = ctx["attempts"].reconcile_from_run(
        attempt["attempt_id"],
        run_lifecycle="limited",
        run_state="limited",
        stop_reason="evidence_unresolved",
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    assert result["status"] == "failed"
    assert result["error"]["code"] == "limited"
    assert result["error"]["stop_reason"] == "evidence_unresolved"
    assert result["status"] != "completed"
    assert (
        ctx["grants"].get_grant(ctx["program_id"], grant["grant_id"])["status"]
        == "consumed"
    )


def test_failed_and_cancelled_mappings(tmp_path: Path) -> None:
    ctx = _runtime_stack(tmp_path)
    attempt, _grant, _op = _authorize_queued(ctx)
    ctx["attempts"].transition(
        attempt["attempt_id"],
        "starting",
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    ctx["attempts"].bind_run(
        attempt["attempt_id"],
        "run-" + "d" * 16,
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    failed = ctx["attempts"].reconcile_from_run(
        attempt["attempt_id"],
        run_lifecycle="failed",
        run_state="failed",
        stop_reason="run_failed",
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "failed"

    attempt2, _g2, _o2 = _authorize_queued(ctx)
    ctx["attempts"].transition(
        attempt2["attempt_id"],
        "starting",
        program_id=attempt2["program_id"],
        task_id=attempt2["task_id"],
    )
    ctx["attempts"].bind_run(
        attempt2["attempt_id"],
        "run-" + "e" * 16,
        program_id=attempt2["program_id"],
        task_id=attempt2["task_id"],
    )
    cancelled = ctx["attempts"].reconcile_from_run(
        attempt2["attempt_id"],
        run_lifecycle="limited",
        run_state="cancelled",
        stop_reason="cancelled",
        program_id=attempt2["program_id"],
        task_id=attempt2["task_id"],
    )
    assert cancelled["status"] == "cancelled"


def test_repeated_terminal_finalize_is_idempotent(tmp_path: Path) -> None:
    ctx = _runtime_stack(tmp_path)
    attempt, grant, operation = _authorize_queued(ctx)
    run_id = _place_start(ctx, attempt, operation)
    ctx["manager"].wait(run_id, timeout=60)
    _wait_attempt_terminal(ctx, attempt)

    first = finalize_run_terminal(
        adapter=ctx["adapter"],
        attempts=ctx["attempts"],
        run_id=run_id,
        execution=ctx["execution"],
        recovery=ctx["recovery"],
    )
    second = finalize_run_terminal(
        adapter=ctx["adapter"],
        attempts=ctx["attempts"],
        run_id=run_id,
        execution=ctx["execution"],
        recovery=ctx["recovery"],
    )
    assert first["ok"] is True and second["ok"] is True
    assert first["attempt"]["status"] == second["attempt"]["status"] == "completed"
    sid1 = (first.get("settlement") or {}).get("settlement_id")
    sid2 = (second.get("settlement") or {}).get("settlement_id")
    assert sid1 and sid1 == sid2
    assert (
        ctx["grants"].get_grant(ctx["program_id"], grant["grant_id"])["status"]
        == "consumed"
    )
                                                                                           
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Other",
        instructions=_QUESTION,
        status="ready",
    )
    other = ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])
    with pytest.raises(ProgramError):
        ctx["execution"].authorize_start(
            ctx["program_id"],
            task["task_id"],
            other["attempt_id"],
            grant_id=grant["grant_id"],
            idempotency_key="reuse-should-fail",
        )
                         
    assert (
        ctx["execution"].get_operation(ctx["program_id"], operation["operation_id"])[
            "status"
        ]
        == OP_COMPLETED
    )


def test_application_wires_terminal_callback(tmp_path: Path) -> None:
    root = tmp_path / "projects"
    root.mkdir()
    app = LocalApplication(root)
    app.create_project({"name": "demo"})
    manager = app._manager("demo")
    assert manager._on_run_terminal is not None
    result = finalize_terminal_for_workspace(app, "demo", "run-" + "b" * 16)
    assert result["ok"] is False
    assert result["reason"] in {
        "no_attempt_binding",
        "run_not_terminal",
        "unknown_run",
    }


def test_poll_finalize_clears_stale_active_status(tmp_path: Path) -> None:
    ctx = _runtime_stack(tmp_path)
    attempt, _grant, operation = _authorize_queued(ctx)
    run_id = _place_start(ctx, attempt, operation)
    ctx["manager"].wait(run_id, timeout=60)
    out = finalize_run_terminal(
        adapter=ctx["adapter"],
        attempts=ctx["attempts"],
        run_id=run_id,
        execution=ctx["execution"],
        recovery=ctx["recovery"],
    )
    assert out["ok"] is True
    assert out["attempt_status"] not in {"starting", "running", "queued"}
    assert out["run_lifecycle"] == "completed"
    assert out["attempt_status"] == "completed"
