"""Fleet concurrency & isolation validation (Stabilization Agent B).

Proves genuine overlapping Attempt runtime (not merely record creation) when
``max_concurrent_runs >= 3`` and program limits allow ≥3. Deterministic
scripted providers only — no live models, no verification.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import pytest

from programs.attempts import AttemptStore
from programs.concurrency import (
    CODE_CAPACITY,
    CODE_PROGRAM_CONCURRENCY_EXCEEDED,
    count_nonterminal_attempts,
    effective_parallel_starts,
)
from programs.isolation import assert_independent_problem
from programs.orchestration import prepare_attempt_start
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from providers.base import Usage
from providers.scripted import ScriptedResponse
from runtime.local_adapter import LocalRuntimeAdapter
from runtime.manager import RunManager
from tests.agents.test_research_graph import _PLAN, _QUESTION
from tests.runtime.test_runtime_composition import _answers, _compose, _config


def _make_seat(seats: SeatStore, program_id: str, *, title: str) -> dict[str, Any]:
    return seats.create_seat(
        program_id,
        role="researcher",
        title=title,
        mandate="Independently investigate the program objective without peer context.",
        status="active",
    )


def _n_hold(
    n: int,
) -> tuple[list[threading.Event], list[threading.Event], list[float], Any]:
    """Shared scripted planner that parks N concurrent workers inside the hold."""
    started = [threading.Event() for _ in range(n)]
    releases = [threading.Event() for _ in range(n)]
    entered_at: list[float] = []
    gate = threading.Lock()
    counter = {"n": 0}

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        with gate:
            counter["n"] += 1
            which = counter["n"] - 1
            entered_at.append(time.monotonic())
        if which >= n:
            raise RuntimeError(f"unexpected hold entry #{which + 1} (cap {n})")
        started[which].set()
        releases[which].wait(30)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    return started, releases, entered_at, hold


def _start_attempt(
    *,
    store: AttemptStore,
    adapter: LocalRuntimeAdapter,
    manager: RunManager,
    program_id: str,
    task: dict[str, Any],
    attempt: dict[str, Any],
) -> str:
    prepared = prepare_attempt_start(
        store,
        program_id,
        task["task_id"],
        attempt["attempt_id"],
        manager=manager,
    )
    handle = adapter.place(prepared)
    run_id = adapter.allocate_run_id()
    return adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": run_id,
        },
    )


def test_single_seat_single_attempt_occupies_one_slot(tmp_path: Path) -> None:
    started, releases, _entered, hold = _n_hold(1)
    runtime, _lit = _compose(
        tmp_path / "one",
        _config(),
        {("lab", "local-7b"): [hold, *_answers()[1:]]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=1, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Single",
        objective=_QUESTION,
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 2, "max_concurrent_attempts": 1},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    seat = _make_seat(seats, program_id, title="Only")
    task = programs.create_task(program_id, title="T", instructions=_QUESTION)
    seats.assign_task(program_id, task["task_id"], seat["seat_id"])
    attempt = store.create_attempt(program_id, task["task_id"])
    assert attempt["seat_id"] == seat["seat_id"]
    assert count_nonterminal_attempts(store, program_id) == 1

    run_id = _start_attempt(
        store=store,
        adapter=adapter,
        manager=manager,
        program_id=program_id,
        task=task,
        attempt=attempt,
    )
    assert started[0].wait(20)
    assert manager.in_use == 1
    assert manager.capacity == 1
    assert effective_parallel_starts(
        max_concurrent_attempts=1, max_concurrent_runs=1, free_seat_slots=1
    ) == 1

    releases[0].set()
    adapter.manager.wait(run_id, timeout=60)
    adapter.reconcile_attempt(run_id)
    row = store.get_attempt(attempt["attempt_id"])
    assert row["status"] == "completed"
    assert manager.in_use == 0
    runtime.close()


def test_three_overlapping_attempts_proven_via_run_manager_slots(tmp_path: Path) -> None:
    """Critical: three Attempts overlap in runtime (slots + hold timestamps).

    Not satisfied by creating three Attempt JSON rows alone — all three must
    occupy RunManager slots simultaneously while scripted planners are parked.
    """
    n = 3
    started, releases, entered_at, hold = _n_hold(n)
    runtime, _lit = _compose(
        tmp_path / "triple",
        _config(),
        {("lab", "local-7b"): [hold, *_answers()[1:]]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=3, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Triple overlap",
        objective=_QUESTION,
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 4, "max_concurrent_attempts": 4},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    tasks: list[dict[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    seat_ids: list[str] = []
    for index in range(n):
        seat = _make_seat(seats, program_id, title=f"Explorer {index}")
        task = programs.create_task(
            program_id, title=f"Pass {index}", instructions=_QUESTION
        )
        seats.assign_task(program_id, task["task_id"], seat["seat_id"])
        attempt = store.create_attempt(program_id, task["task_id"])
        tasks.append(task)
        attempts.append(attempt)
        seat_ids.append(seat["seat_id"])

    assert count_nonterminal_attempts(store, program_id) == 3
    assert effective_parallel_starts(
        max_concurrent_attempts=4, max_concurrent_runs=3, free_seat_slots=3
    ) == 3

    run_ids: list[str] = []
    for index in range(n):
        run_ids.append(
            _start_attempt(
                store=store,
                adapter=adapter,
                manager=manager,
                program_id=program_id,
                task=tasks[index],
                attempt=attempts[index],
            )
        )
        assert started[index].wait(20), f"worker {index} never entered scripted hold"

                                                          
    assert manager.in_use == 3
    assert manager.capacity == 3
    assert len(set(run_ids)) == 3
    assert all(manager.worker_alive(rid) for rid in run_ids)
    assert len(entered_at) == 3
                                                                               
                                                                             
    overlap_observed_at = time.monotonic()
    assert max(entered_at) <= overlap_observed_at
    assert all(not r.is_set() for r in releases)
    assert min(entered_at) <= max(entered_at)

    live_statuses = [
        store.get_attempt(row["attempt_id"])["status"] for row in attempts
    ]
    assert all(status in {"starting", "running"} for status in live_statuses)
    assert count_nonterminal_attempts(store, program_id) == 3

                                                                                     
    manifests = []
    for attempt, task, seat_id in zip(attempts, tasks, seat_ids, strict=True):
        row = store.get_attempt(attempt["attempt_id"])
        manifest = row["metadata"]["input_manifest"]
        manifests.append(manifest)
        assert manifest["isolated"]["seat_id"] == seat_id
        assert manifest["isolated"]["task_id"] == task["task_id"]
        assert manifest["isolated"]["peer_attempt_outputs"] is False
        assert manifest["isolated"]["peer_events"] is False
        assert manifest["isolated"]["peer_artifacts"] is False
        assert manifest["isolated"]["peer_claims"] is False
        assert manifest["shared"]["program_id"] == program_id
    assert {m["isolated"]["seat_id"] for m in manifests} == set(seat_ids)
    assert len({m["isolated"]["task_id"] for m in manifests}) == 3

                                                                                  
    seat4 = _make_seat(seats, program_id, title="Explorer 3")
    task4 = programs.create_task(program_id, title="Pass 3", instructions=_QUESTION)
    seats.assign_task(program_id, task4["task_id"], seat4["seat_id"])
    attempt4 = store.create_attempt(program_id, task4["task_id"])
    assert attempt4["status"] == "queued"
    assert count_nonterminal_attempts(store, program_id) == 4

    with pytest.raises(ProgramError) as refused:
        prepare_attempt_start(
            store,
            program_id,
            task4["task_id"],
            attempt4["attempt_id"],
            manager=manager,
        )
    assert refused.value.code == CODE_CAPACITY
    failed = store.get_attempt(attempt4["attempt_id"])
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "capacity"
    assert manager.in_use == 3                                       

                                                                 
    for run_id in run_ids:
        event_runs = {
            event["run_id"]
            for event in runtime.store.repository.list_events(run_id)
        }
        assert event_runs == {run_id}

    for release in releases:
        release.set()
    for run_id in run_ids:
        finished = adapter.manager.wait(run_id, timeout=60)
        assert finished.lifecycle == "completed", (
            run_id,
            finished.lifecycle,
            finished.stop_reason,
        )
        adapter.reconcile_attempt(run_id)
    assert manager.in_use == 0
    for attempt in attempts:
        assert store.get_attempt(attempt["attempt_id"])["status"] == "completed"
    runtime.close()


def test_cancel_fail_retry_release_capacity(tmp_path: Path) -> None:
    """Cancel / fail free RunManager + program slots; retry is a new Attempt."""
    started, releases, _entered, hold = _n_hold(2)

    def boom(_schema: Any, _value: Any) -> None:
        raise RuntimeError("scripted fleet failure")

    runtime, _lit = _compose(
        tmp_path / "release",
        _config(),
        {("lab", "local-7b"): [hold, *_answers()[1:]]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=2, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Release",
        objective=_QUESTION,
        status="active",
        budgets={"max_seats": 4, "max_concurrent_attempts": 2},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    seats_rows = []
    tasks = []
    attempts = []
    for index in range(2):
        seat = _make_seat(seats, program_id, title=f"R{index}")
        task = programs.create_task(program_id, title=f"T{index}", instructions=_QUESTION)
        seats.assign_task(program_id, task["task_id"], seat["seat_id"])
        attempt = store.create_attempt(program_id, task["task_id"])
        seats_rows.append(seat)
        tasks.append(task)
        attempts.append(attempt)

    run_a = _start_attempt(
        store=store,
        adapter=adapter,
        manager=manager,
        program_id=program_id,
        task=tasks[0],
        attempt=attempts[0],
    )
    assert started[0].wait(20)
    run_b = _start_attempt(
        store=store,
        adapter=adapter,
        manager=manager,
        program_id=program_id,
        task=tasks[1],
        attempt=attempts[1],
    )
    assert started[1].wait(20)
    assert manager.in_use == 2

                                                                    
    adapter.signal(run_a, "cancel")
    mid_a = store.get_attempt(attempts[0]["attempt_id"])
    assert mid_a["status"] in {"cancel_requested", "cancelled"}
    peer = store.get_attempt(attempts[1]["attempt_id"])
    assert peer["status"] in {"starting", "running"}
    releases[0].set()
    adapter.manager.wait(run_a, timeout=60)
    adapter.reconcile_attempt(run_a)
    assert store.get_attempt(attempts[0]["attempt_id"])["status"] == "cancelled"
    assert manager.in_use == 1

                                                                          
    repl_task = programs.create_task(program_id, title="Repl", instructions=_QUESTION)
    seats.assign_task(program_id, repl_task["task_id"], seats_rows[0]["seat_id"])
                                                                          
                                                              
                                           
    repl = store.create_attempt(program_id, repl_task["task_id"])
    assert count_nonterminal_attempts(store, program_id) == 2

                                                 
    releases[1].set()
    adapter.manager.wait(run_b, timeout=60)
    adapter.reconcile_attempt(run_b)
    assert store.get_attempt(attempts[1]["attempt_id"])["status"] == "completed"
    assert manager.in_use == 0

                                  
    runtime._scripts[("lab", "local-7b")] = [boom]
    fail_prepared = prepare_attempt_start(
        store, program_id, repl_task["task_id"], repl["attempt_id"], manager=manager
    )
    fail_run = adapter.start(
        adapter.place(fail_prepared),
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": adapter.allocate_run_id(),
        },
    )
    adapter.manager.wait(fail_run, timeout=60)
    adapter.reconcile_attempt(fail_run)
    failed = store.get_attempt(repl["attempt_id"])
    assert failed["status"] == "failed"
    assert manager.in_use == 0
    assert count_nonterminal_attempts(store, program_id) == 0

                                                                          
    retried = store.retry(program_id, repl_task["task_id"], failed["attempt_id"])
    assert retried["attempt_id"] != failed["attempt_id"]
    assert retried["retry_of"] == failed["attempt_id"]
    assert retried["status"] == "queued"
    assert count_nonterminal_attempts(store, program_id) == 1
    runtime._scripts[("lab", "local-7b")] = list(_answers())
    retry_run = _start_attempt(
        store=store,
        adapter=adapter,
        manager=manager,
        program_id=program_id,
        task=repl_task,
        attempt=retried,
    )
    adapter.manager.wait(retry_run, timeout=60)
    adapter.reconcile_attempt(retry_run)
    assert store.get_attempt(retried["attempt_id"])["status"] == "completed"
    assert store.get_attempt(failed["attempt_id"])["status"] == "failed"
    assert manager.in_use == 0
    runtime.close()


def test_isolation_refuses_peer_context_across_seats(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path / "iso")
    store = AttemptStore(programs, workspace="iso")
    seats = SeatStore(programs, workspace="iso", attempts=store)
    store.bind_seats(seats)
    program = programs.create_program(
        title="Iso",
        objective=_QUESTION,
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 4, "max_concurrent_attempts": 3},
    )
    program_id = program["program_id"]

    seat_a = _make_seat(seats, program_id, title="A")
    seat_b = _make_seat(seats, program_id, title="B")
    task_a = programs.create_task(program_id, title="A", instructions=_QUESTION)
    task_b = programs.create_task(program_id, title="B", instructions=_QUESTION)
    seats.assign_task(program_id, task_a["task_id"], seat_a["seat_id"])
    seats.assign_task(program_id, task_b["task_id"], seat_b["seat_id"])
    a = store.create_attempt(program_id, task_a["task_id"])
    b = store.create_attempt(program_id, task_b["task_id"])

                                                                         
    with pytest.raises(ProgramError) as leaked:
        prepare_attempt_start(
            store,
            program_id,
            task_b["task_id"],
            b["attempt_id"],
            problem={
                "question": _QUESTION,
                "peer_attempt_outputs": [{"from": a["attempt_id"]}],
            },
            problem_source="operator_problem_override",
        )
    assert leaked.value.code == "isolation_violation"
    assert store.get_attempt(b["attempt_id"])["status"] == "queued"

    with pytest.raises(ProgramError) as embedded:
        assert_independent_problem(
            {"question": f"continue from {a['attempt_id']}"},
            own_attempt_id=b["attempt_id"],
            own_seat_id=seat_b["seat_id"],
            forbidden_attempt_ids={a["attempt_id"]},
        )
    assert embedded.value.code == "isolation_violation"


def test_seat_deactivate_and_program_archive_termination(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path / "term")
    store = AttemptStore(programs, workspace="term")
    seats = SeatStore(programs, workspace="term", attempts=store)
    store.bind_seats(seats)
    program = programs.create_program(
        title="Term",
        objective=_QUESTION,
        status="active",
        budgets={"max_seats": 4, "max_concurrent_attempts": 2},
    )
    program_id = program["program_id"]

    seat = _make_seat(seats, program_id, title="Live")
    bound = seats.create_assigned_task(
        program_id, seat["seat_id"], title="Work", instructions=_QUESTION
    )
    attempt = store.create_attempt(program_id, bound["task"]["task_id"])
    store.transition(attempt["attempt_id"], "starting")
    store.transition(attempt["attempt_id"], "running")

    deactivated = seats.deactivate_seat(
        program_id, seat["seat_id"], cancel_active_attempts=True
    )
    assert deactivated["status"] == "deactivated"
    assert attempt["attempt_id"] in deactivated["active_attempt_ids"]
                                                                                     
    assert store.get_attempt(attempt["attempt_id"])["status"] == "running"

    other = programs.create_task(program_id, title="Blocked", instructions=_QUESTION)
    seats.programs.update_task(
        program_id, other["task_id"], {"seat_id": seat["seat_id"]}
    )
    with pytest.raises(ProgramError) as inactive:
        store.create_attempt(program_id, other["task_id"])
    assert inactive.value.code == "seat_not_active"

    with pytest.raises(ProgramError) as busy:
        seats.archive_seat(program_id, seat["seat_id"])
    assert busy.value.code == "seat_busy"

    store.transition(attempt["attempt_id"], "cancelled")
    archived_seat = seats.archive_seat(program_id, seat["seat_id"])
    assert archived_seat["status"] == "archived"

    programs.update_program(program_id, {"status": "archived"})
    with pytest.raises(ProgramError) as prog:
        seats.create_seat(
            program_id,
            role="researcher",
            title="Late",
            mandate="Cannot create seats on an archived program.",
        )
    assert prog.value.code == "program_archived"


def test_interrupted_recovery_reconciles_attempt_and_frees_program_slot(
    tmp_path: Path,
) -> None:
    """Interrupted is terminal: program slot frees; F3a resume path is retry.

    RunManager.process-exit ``recover()`` is covered by
    ``tests/runtime/test_run_manager.py`` (subprocess kill). Here we prove the
    fleet-facing consequence: Attempt ``interrupted`` releases concurrency and
    cannot be transitioned back to ``running`` (retry creates a new Attempt).
    """
    programs = ProgramStore(tmp_path / "irq")
    store = AttemptStore(programs, workspace="irq")
    seats = SeatStore(programs, workspace="irq", attempts=store)
    store.bind_seats(seats)
    program = programs.create_program(
        title="IRQ",
        objective=_QUESTION,
        status="active",
        budgets={"max_seats": 2, "max_concurrent_attempts": 1},
    )
    program_id = program["program_id"]

    seat = _make_seat(seats, program_id, title="IRQ seat")
    task = programs.create_task(program_id, title="IRQ task", instructions=_QUESTION)
    seats.assign_task(program_id, task["task_id"], seat["seat_id"])
    attempt = store.create_attempt(program_id, task["task_id"])
    store.transition(attempt["attempt_id"], "starting")
    store.transition(attempt["attempt_id"], "running")
    assert count_nonterminal_attempts(store, program_id) == 1

    reconciled = store.reconcile_from_run(
        attempt["attempt_id"],
        run_lifecycle="interrupted",
        stop_reason="process_exit",
        program_id=program_id,
        task_id=task["task_id"],
    )
    assert reconciled["status"] == "interrupted"
    assert reconciled["finished_at"] is not None
    assert count_nonterminal_attempts(store, program_id) == 0

                                         
    seat2 = _make_seat(seats, program_id, title="After IRQ")
    task2 = programs.create_task(program_id, title="Next", instructions=_QUESTION)
    seats.assign_task(program_id, task2["task_id"], seat2["seat_id"])
    nxt = store.create_attempt(program_id, task2["task_id"])
    assert nxt["status"] == "queued"

                                                                        
    with pytest.raises(ProgramError) as illegal:
        store.transition(attempt["attempt_id"], "running")
    assert illegal.value.code == "invalid_status_transition"
                                                                             
    store.transition(nxt["attempt_id"], "cancelled")
    retried = store.retry(program_id, task["task_id"], attempt["attempt_id"])
    assert retried["retry_of"] == attempt["attempt_id"]
    assert retried["status"] == "queued"
    assert retried["attempt_id"] != attempt["attempt_id"]
    assert store.get_attempt(attempt["attempt_id"])["status"] == "interrupted"


def test_program_concurrency_blocks_fourth_create_when_cap_is_three(
    tmp_path: Path,
) -> None:
    """When program cap == 3, fourth create refuses (exact) — no fake queue."""
    started, releases, _entered, hold = _n_hold(3)
    runtime, _lit = _compose(
        tmp_path / "progcap",
        _config(),
        {("lab", "local-7b"): [hold, *_answers()[1:]]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=3, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Prog cap",
        objective=_QUESTION,
        status="active",
        budgets={"max_seats": 4, "max_concurrent_attempts": 3},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    run_ids = []
    for index in range(3):
        seat = _make_seat(seats, program_id, title=f"P{index}")
        task = programs.create_task(program_id, title=f"T{index}", instructions=_QUESTION)
        seats.assign_task(program_id, task["task_id"], seat["seat_id"])
        attempt = store.create_attempt(program_id, task["task_id"])
        run_ids.append(
            _start_attempt(
                store=store,
                adapter=adapter,
                manager=manager,
                program_id=program_id,
                task=task,
                attempt=attempt,
            )
        )
        assert started[index].wait(20)
    assert manager.in_use == 3

    overflow_seat = _make_seat(seats, program_id, title="P3")
    overflow_task = programs.create_task(
        program_id, title="T3", instructions=_QUESTION
    )
    seats.assign_task(program_id, overflow_task["task_id"], overflow_seat["seat_id"])
    with pytest.raises(ProgramError) as refused:
        store.create_attempt(program_id, overflow_task["task_id"])
    assert refused.value.code == CODE_PROGRAM_CONCURRENCY_EXCEEDED
    assert count_nonterminal_attempts(store, program_id) == 3

    for release in releases:
        release.set()
    for run_id in run_ids:
        adapter.manager.wait(run_id, timeout=60)
    assert manager.in_use == 0
    runtime.close()
