"""F3a Agent B — concurrency, isolation, cancel/failure isolation (exact counts)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from programs.attempts import AttemptStore
from programs.concurrency import (
    CODE_CAPACITY,
    CODE_PROGRAM_CONCURRENCY_EXCEEDED,
    CODE_SEAT_ACTIVE_ATTEMPT_EXISTS,
    check_run_manager_capacity,
    count_nonterminal_attempts,
    count_nonterminal_for_seat,
    effective_parallel_starts,
    resolve_max_concurrent_attempts,
    resolve_max_seats,
)
from programs.isolation import (
    assert_independent_problem,
    build_input_manifest,
    peer_attempt_ids_for_start,
    validate_input_manifest,
)
from programs.orchestration import prepare_attempt_start
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from providers.base import Usage
from providers.scripted import ScriptedResponse
from runtime.adapter import RuntimeAdapterError
from runtime.local_adapter import LocalRuntimeAdapter
from runtime.manager import RunManager
from tests.agents.test_research_graph import _PLAN, _QUESTION
from tests.runtime.test_runtime_composition import _answers, _compose, _config


def _hold_plan(started: Any, release: Any) -> Any:
    def entry(_schema: Any, _value: Any) -> ScriptedResponse:
        started.set()
        release.wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    return entry


def _boom(_schema: Any, _value: Any) -> None:
    raise RuntimeError("scripted peer failure")


def _program_store(
    tmp_path: Path, *, budgets: dict[str, Any] | None = None
) -> tuple[ProgramStore, SeatStore, dict[str, Any]]:
    programs = ProgramStore(tmp_path / "ws")
    program = programs.create_program(
        title="F3a orch",
        objective="Independent exploration objective",
        status="active",
        coordination_mode="independent_exploration",
        budgets=budgets
        or {
            "max_seats": 4,
            "max_concurrent_attempts": 2,
            "max_rounds": None,
            "spend_usd": None,
        },
    )
    seats = SeatStore(programs, workspace=tmp_path.name)
    return programs, seats, program


def _make_seat(seats: SeatStore, program_id: str, *, title: str = "Explorer") -> dict[str, Any]:
    return seats.create_seat(
        program_id,
        role="researcher",
        title=title,
        mandate="Independently investigate the program objective.",
        status="active",
    )


                                                                                 


def test_input_manifest_is_deterministic_and_isolates_peers() -> None:
    manifest = build_input_manifest(
        program_id="prog-abcd1234",
        task_id="task-abcd1234",
        seat_id="seat-abcd1234",
        coordination_mode="independent_exploration",
    )
    assert manifest["coordination_mode"] == "independent_exploration"
    assert manifest["shared"]["program_id"] == "prog-abcd1234"
    assert manifest["shared"]["program_objective"] is True
    assert manifest["isolated"]["peer_attempt_outputs"] is False
    assert manifest["isolated"]["peer_events"] is False
    assert manifest["isolated"]["peer_artifacts"] is False
    assert manifest["isolated"]["peer_claims"] is False
    assert manifest["isolated"]["seat_id"] == "seat-abcd1234"
    assert manifest["isolated"]["task_id"] == "task-abcd1234"
    assert validate_input_manifest(manifest)["isolated"]["peer_claims"] is False


def test_isolation_refuses_peer_attempt_injection() -> None:
    with pytest.raises(ProgramError) as refused:
        assert_independent_problem(
            {
                "question": _QUESTION,
                "peer_attempt_outputs": [{"text": "leak"}],
            },
            forbidden_attempt_ids={"att-peer00000001"},
        )
    assert refused.value.code == "isolation_violation"

    with pytest.raises(ProgramError) as embedded:
        assert_independent_problem(
            {"question": f"see att-peer00000001 for prior work"},
            forbidden_attempt_ids={"att-peer00000001"},
        )
    assert embedded.value.code == "isolation_violation"


def test_peer_attempt_ids_for_start_excludes_own_seat_and_task() -> None:
    rows = [
        {
            "attempt_id": "att-own0000000001",
            "task_id": "task-own000000001",
            "seat_id": "seat-own000000001",
        },
        {
            "attempt_id": "att-peer000000001",
            "task_id": "task-peer00000001",
            "seat_id": "seat-peer00000001",
        },
        {
            "attempt_id": "att-same000000001",
            "task_id": "task-own000000001",
            "seat_id": "seat-own000000001",
        },
    ]
    peers = peer_attempt_ids_for_start(
        program_attempts=rows,
        own_attempt_id="att-own0000000001",
        own_task_id="task-own000000001",
        own_seat_id="seat-own000000001",
    )
    assert peers == {"att-peer000000001"}
    assert len(peers) == 1


                                                                                 


def test_effective_parallel_and_seat_defaults() -> None:
    assert effective_parallel_starts(
        max_concurrent_attempts=4, max_concurrent_runs=1, free_seat_slots=3
    ) == 1
    assert effective_parallel_starts(
        max_concurrent_attempts=4, max_concurrent_runs=8, free_seat_slots=2
    ) == 2
    assert resolve_max_seats(
        {"coordination_mode": "independent_exploration", "budgets": {"max_seats": None}}
    ) == 4
    assert (
        resolve_max_concurrent_attempts(
            {"budgets": {"max_concurrent_attempts": 2}}
        )
        == 2
    )


def test_program_concurrency_exact_counts(tmp_path: Path) -> None:
    programs, _seats, program = _program_store(
        tmp_path, budgets={"max_concurrent_attempts": 2, "max_seats": 4}
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=tmp_path.name)
    t1 = programs.create_task(program_id, title="T1", instructions=_QUESTION)
    t2 = programs.create_task(program_id, title="T2", instructions=_QUESTION)
    t3 = programs.create_task(program_id, title="T3", instructions=_QUESTION)

    a1 = store.create_attempt(program_id, t1["task_id"])
    a2 = store.create_attempt(program_id, t2["task_id"])
    assert count_nonterminal_attempts(store, program_id) == 2

    with pytest.raises(ProgramError) as refused:
        store.create_attempt(program_id, t3["task_id"])
    assert refused.value.code == CODE_PROGRAM_CONCURRENCY_EXCEEDED
    assert count_nonterminal_attempts(store, program_id) == 2

    store.transition(a1["attempt_id"], "cancelled")
    assert count_nonterminal_attempts(store, program_id) == 1
    a3 = store.create_attempt(program_id, t3["task_id"])
    assert count_nonterminal_attempts(store, program_id) == 2
    assert {a2["attempt_id"], a3["attempt_id"]} <= {
        row["attempt_id"] for row in store.list_program_attempts(program_id)
    }


def test_seat_concurrency_one_nonterminal(tmp_path: Path) -> None:
    programs, seats, program = _program_store(
        tmp_path, budgets={"max_concurrent_attempts": 4, "max_seats": 4}
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace="ws")
    store.bind_seats(seats)
    seat_a = _make_seat(seats, program_id, title="Explorer A")["seat_id"]
    seat_b = _make_seat(seats, program_id, title="Explorer B")["seat_id"]
    t1 = programs.create_task(program_id, title="A1", instructions=_QUESTION)
    t2 = programs.create_task(program_id, title="A2", instructions=_QUESTION)
    t3 = programs.create_task(program_id, title="B1", instructions=_QUESTION)
    seats.assign_task(program_id, t1["task_id"], seat_a)
    seats.assign_task(program_id, t2["task_id"], seat_a)
    seats.assign_task(program_id, t3["task_id"], seat_b)

    first = store.create_attempt(program_id, t1["task_id"])
    assert first["seat_id"] == seat_a
    assert count_nonterminal_for_seat(store, program_id, seat_a) == 1

    with pytest.raises(ProgramError) as refused:
        store.create_attempt(program_id, t2["task_id"])
    assert refused.value.code == CODE_SEAT_ACTIVE_ATTEMPT_EXISTS
    assert count_nonterminal_for_seat(store, program_id, seat_a) == 1

    peer = store.create_attempt(program_id, t3["task_id"])
    assert peer["seat_id"] == seat_b
    assert count_nonterminal_for_seat(store, program_id, seat_b) == 1
    assert count_nonterminal_attempts(store, program_id) == 2


                                                                                 


def test_prepare_records_manifest_and_capacity_fails_closed(tmp_path: Path) -> None:
    runtime, _literature = _compose(
        tmp_path / "rt",
        _config(),
        {("lab", "local-7b"): _answers()},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=1, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    program = programs.create_program(
        title="Cap",
        objective=_QUESTION,
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_concurrent_attempts": 4, "max_seats": 4},
    )
    program_id = program["program_id"]
    task = programs.create_task(
        program_id, title="T", instructions=_QUESTION, status="ready"
    )
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    attempt = store.create_attempt(program_id, task["task_id"])

    prepared = prepare_attempt_start(
        store,
        program_id,
        task["task_id"],
        attempt["attempt_id"],
        manager=manager,
    )
    manifest = prepared["metadata"]["input_manifest"]
    assert manifest["isolated"]["peer_attempt_outputs"] is False
    assert manifest["shared"]["program_id"] == program_id
    assert prepared["status"] == "queued"

                                      
    started = threading.Event()
    release = threading.Event()
    runtime._scripts[("lab", "local-7b")] = [_hold_plan(started, release)]
    holder = manager.start({"question": _QUESTION}, run_id="run-holdcapacity01")
    assert started.wait(20)
    assert manager.in_use == 1

    with pytest.raises(ProgramError) as refused:
        check_run_manager_capacity(manager)
    assert refused.value.code == CODE_CAPACITY

    other_task = programs.create_task(program_id, title="T2", instructions=_QUESTION)
    other = store.create_attempt(program_id, other_task["task_id"])
    with pytest.raises(ProgramError) as start_refused:
        prepare_attempt_start(
            store,
            program_id,
            other_task["task_id"],
            other["attempt_id"],
            manager=manager,
        )
    assert start_refused.value.code == CODE_CAPACITY
    failed = store.get_attempt(other["attempt_id"])
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "capacity"
                                                                          
    assert manager.in_use == 1

    manager.cancel(holder.run_id)
    release.set()
    manager.wait(holder.run_id, timeout=60)
    runtime.close()


def test_parallel_starts_succeed_when_capacity_allows(tmp_path: Path) -> None:
    """Exact: 2 parallel Attempt starts with max_concurrent_runs=2 and program cap 2."""
    left_started = threading.Event()
    right_started = threading.Event()
    left_release = threading.Event()
    right_release = threading.Event()
    entered = {"n": 0}
    gate = threading.Lock()

    def both(_schema: Any, _value: Any) -> ScriptedResponse:
        with gate:
            entered["n"] += 1
            which = entered["n"]
        (left_started if which == 1 else right_started).set()
        (left_release if which == 1 else right_release).wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

                                                                           
                                                                                 
    plan_tail = _answers()[1:]
    runtime, _literature = _compose(
        tmp_path / "par",
        _config(),
        {("lab", "local-7b"): [both, *plan_tail]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=2, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Parallel",
        objective=_QUESTION,
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_concurrent_attempts": 2, "max_seats": 4},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    tasks = []
    attempts = []
    for index in range(2):
        seat = _make_seat(seats, program_id, title=f"Explorer {index}")
        task = programs.create_task(
            program_id, title=f"Seat {index}", instructions=_QUESTION
        )
        seats.assign_task(program_id, task["task_id"], seat["seat_id"])
        attempt = store.create_attempt(program_id, task["task_id"])
        tasks.append(task)
        attempts.append(attempt)

    assert count_nonterminal_attempts(store, program_id) == 2
    assert effective_parallel_starts(
        max_concurrent_attempts=2, max_concurrent_runs=2, free_seat_slots=2
    ) == 2

    run_ids: list[str] = []

    def _start_one(attempt: dict[str, Any], task: dict[str, Any]) -> str:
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

                                                                               
                                                                                 
    run_ids.append(_start_one(attempts[0], tasks[0]))
    assert left_started.wait(20)
    run_ids.append(_start_one(attempts[1], tasks[1]))
    assert right_started.wait(20)
    assert manager.in_use == 2
    assert len(run_ids) == 2
    assert run_ids[0] != run_ids[1]

                                           
    t3 = programs.create_task(program_id, title="Extra", instructions=_QUESTION)
                                                                         
    with pytest.raises(ProgramError) as prog_cap:
        store.create_attempt(program_id, t3["task_id"])
    assert prog_cap.value.code == CODE_PROGRAM_CONCURRENCY_EXCEEDED

    left_release.set()
    right_release.set()
    for run_id in run_ids:
        adapter.manager.wait(run_id, timeout=60)
        adapter.reconcile_attempt(run_id)
    assert manager.in_use == 0

                                                                                 
    for attempt, task in zip(attempts, tasks, strict=True):
        row = store.get_attempt(attempt["attempt_id"])
        manifest = row["metadata"]["input_manifest"]
        assert manifest["isolated"]["task_id"] == task["task_id"]
        assert manifest["isolated"]["peer_attempt_outputs"] is False
        assert row["run_id"] in run_ids

                                  
    left_events = {
        event["run_id"]
        for event in runtime.store.repository.list_events(run_ids[0])
    }
    right_events = {
        event["run_id"]
        for event in runtime.store.repository.list_events(run_ids[1])
    }
    assert left_events == {run_ids[0]}
    assert right_events == {run_ids[1]}
    runtime.close()


def test_cancel_one_attempt_leaves_peer_running(tmp_path: Path) -> None:
    a_started = threading.Event()
    b_started = threading.Event()
    a_release = threading.Event()
    b_release = threading.Event()
    entered = {"n": 0}
    gate = threading.Lock()

    def both(_schema: Any, _value: Any) -> ScriptedResponse:
        with gate:
            entered["n"] += 1
            which = entered["n"]
        (a_started if which == 1 else b_started).set()
        (a_release if which == 1 else b_release).wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    runtime, _literature = _compose(
        tmp_path / "cancel",
        _config(),
        {("lab", "local-7b"): [both, *_answers()[1:]]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=2, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Cancel iso",
        objective=_QUESTION,
        status="active",
        budgets={"max_concurrent_attempts": 2},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    executions: list[str] = []
    attempt_ids: list[str] = []
    for index in range(2):
        seat = _make_seat(seats, program_id, title=f"Cancel seat {index}")
        task = programs.create_task(program_id, title=f"C{index}", instructions=_QUESTION)
        seats.assign_task(program_id, task["task_id"], seat["seat_id"])
        attempt = store.create_attempt(program_id, task["task_id"])
        prepared = prepare_attempt_start(
            store, program_id, task["task_id"], attempt["attempt_id"], manager=manager
        )
        handle = adapter.place(prepared)
        run_id = adapter.allocate_run_id()
        executions.append(
            adapter.start(
                handle,
                {
                    "execution_kind": "research_run",
                    "problem": {"question": _QUESTION},
                    "run_id": run_id,
                },
            )
        )
        attempt_ids.append(attempt["attempt_id"])
                                                                          
        assert (a_started if index == 0 else b_started).wait(20)

    assert manager.in_use == 2

    adapter.signal(executions[0], "cancel")
    mid = store.get_attempt(attempt_ids[0])
    assert mid["status"] in {"cancel_requested", "cancelled"}
    peer = store.get_attempt(attempt_ids[1])
    assert peer["status"] in {"starting", "running"}
    assert peer["status"] not in {"cancel_requested", "cancelled"}

    a_release.set()
    adapter.manager.wait(executions[0], timeout=60)
    adapter.reconcile_attempt(executions[0])
    assert store.get_attempt(attempt_ids[0])["status"] == "cancelled"
                                                     
    assert store.get_attempt(attempt_ids[1])["status"] in {
        "starting",
        "running",
        "completed",
    }

    b_release.set()
    adapter.manager.wait(executions[1], timeout=60)
    adapter.reconcile_attempt(executions[1])
    assert store.get_attempt(attempt_ids[1])["status"] == "completed"
    assert manager.in_use == 0
    runtime.close()


def test_failure_isolation_and_retry_is_new_attempt(tmp_path: Path) -> None:
    runtime, _literature = _compose(
        tmp_path / "fail",
        _config(),
        {("lab", "local-7b"): [_boom]},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=2, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name)
    program = programs.create_program(
        title="Fail iso",
        objective=_QUESTION,
        status="active",
        budgets={"max_concurrent_attempts": 2},
    )
    program_id = program["program_id"]
    store = AttemptStore(programs, workspace=runtime.workspace.root.name)
    store.bind_seats(seats)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=store
    )

    fail_task = programs.create_task(program_id, title="Fail", instructions=_QUESTION)
    ok_task = programs.create_task(program_id, title="Ok", instructions=_QUESTION)
    fail_seat = _make_seat(seats, program_id, title="Fail seat")
    ok_seat = _make_seat(seats, program_id, title="Ok seat")
    seats.assign_task(program_id, fail_task["task_id"], fail_seat["seat_id"])
    seats.assign_task(program_id, ok_task["task_id"], ok_seat["seat_id"])

    fail_attempt = store.create_attempt(program_id, fail_task["task_id"])
    prepared_fail = prepare_attempt_start(
        store,
        program_id,
        fail_task["task_id"],
        fail_attempt["attempt_id"],
        manager=manager,
    )
    fail_run = adapter.start(
        adapter.place(prepared_fail),
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": adapter.allocate_run_id(),
        },
    )
    adapter.manager.wait(fail_run, timeout=60)
    adapter.reconcile_attempt(fail_run)
    failed = store.get_attempt(fail_attempt["attempt_id"])
    assert failed["status"] == "failed"

                                                                   
    ok_attempt = store.create_attempt(program_id, ok_task["task_id"])
    assert ok_attempt["status"] == "queued"
    runtime._scripts[("lab", "local-7b")] = list(_answers())
    prepared_ok = prepare_attempt_start(
        store,
        program_id,
        ok_task["task_id"],
        ok_attempt["attempt_id"],
        manager=manager,
    )
    ok_run = adapter.start(
        adapter.place(prepared_ok),
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": adapter.allocate_run_id(),
        },
    )
    adapter.manager.wait(ok_run, timeout=60)
    adapter.reconcile_attempt(ok_run)
    ok = store.get_attempt(ok_attempt["attempt_id"])
    assert ok["status"] == "completed"
    assert store.get_attempt(fail_attempt["attempt_id"])["status"] == "failed"

                                                                             
    retried = store.retry(program_id, fail_task["task_id"], failed["attempt_id"])
    assert retried["attempt_id"] != failed["attempt_id"]
    assert retried["retry_of"] == failed["attempt_id"]
    assert retried["status"] == "queued"
    listed = store.list_attempts(program_id, fail_task["task_id"])
    assert len(listed) == 2
    assert ok["attempt_id"] == ok_attempt["attempt_id"]
    runtime.close()


def test_unknown_runtime_id_fails_closed(tmp_path: Path) -> None:
    runtime, _literature = _compose(
        tmp_path / "unk",
        _config(),
        {("lab", "local-7b"): _answers()},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=1, recover=False)
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=None
    )
    with pytest.raises(RuntimeAdapterError) as missing:
        adapter.register_existing(
            execution_id="run-doesnotexist99",
            attempt_id="att-doesnotexist99",
            program_id="prog-doesnotexist9",
            task_id="task-doesnotexist9",
        )
    assert missing.value.code == "unknown_execution"
    with pytest.raises(RuntimeAdapterError) as signal:
        adapter.signal("run-doesnotexist99", "cancel")
    assert signal.value.code == "unknown_execution"
    runtime.close()


def test_default_max_concurrent_runs_is_one_document_operator_raise() -> None:
    """Honesty: default workspace budget is 1 — operator must raise for parallelism."""
    from config.workspace import Budgets

    assert Budgets().max_concurrent_runs == 1
    assert (
        effective_parallel_starts(
            max_concurrent_attempts=4, max_concurrent_runs=1, free_seat_slots=4
        )
        == 1
    )
