"""F2 LocalRuntimeAdapter: place/start/signal/heartbeat/events/outputs against RunManager."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from programs.attempts import AttemptStore
from programs.store import ProgramStore
from providers.base import Usage
from providers.scripted import ScriptedResponse
from runtime.adapter import RuntimeAdapterError, map_run_observation_to_attempt_status
from runtime.local_adapter import LocalRuntimeAdapter
from runtime.manager import RunManager
from tests.agents.test_research_graph import _PLAN, _QUESTION
from tests.runtime.test_runtime_composition import _answers, _compose, _config


def _hold(started: Any, release: Any) -> Any:
    def entry(_schema: Any, _value: Any) -> ScriptedResponse:
        started.set()
        release.wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    return entry


def _adapter(
    tmp_path: Path,
    *,
    scripts: dict[tuple[str, str], list[Any]] | None = None,
    max_concurrent_runs: int = 2,
    require_approval: bool = False,
    with_store: bool = True,
) -> tuple[LocalRuntimeAdapter, AttemptStore | None, dict[str, Any] | None, Any]:
    runtime, _literature = _compose(
        tmp_path,
        _config(),
        scripts if scripts is not None else {("lab", "local-7b"): _answers()},
        require_approval=require_approval,
    )
    manager = RunManager(runtime, max_concurrent_runs=max_concurrent_runs, recover=False)
    workspace_name = runtime.workspace.root.name
    store: AttemptStore | None = None
    attempt: dict[str, Any] | None = None
    if with_store:
                                                                            
        programs = ProgramStore(runtime.workspace.root)
        program = programs.create_program(title="Adapter program", objective="Test attempts")
        task = programs.create_task(
            program["program_id"],
            title="Adapter task",
            description=_QUESTION,
            instructions="Run via adapter",
        )
        store = AttemptStore(programs, workspace=workspace_name)
        attempt = store.create_attempt(program["program_id"], task["task_id"])
    adapter = LocalRuntimeAdapter(manager, workspace=workspace_name, attempt_store=store)
    return adapter, store, attempt, runtime


def test_place_and_start_success_maps_ids_without_completing(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert attempt is not None and store is not None
    handle = adapter.place(attempt)
    assert handle.placement == "local"
    assert handle.attempt_id == attempt["attempt_id"]
    assert handle.attempt_id.startswith("att-")

    run_id = adapter.allocate_run_id()
    assert run_id.startswith("run-")
    assert run_id != handle.attempt_id

    execution_id = adapter.start(
        handle,
        {"execution_kind": "research_run", "problem": {"question": _QUESTION}, "run_id": run_id},
    )
    assert execution_id == run_id

    bound = store.get_attempt(attempt["attempt_id"])
    assert bound["run_id"] == run_id
    assert bound["runtime_execution_id"] == run_id
    # Immediate post-start status comes from Run observation — never implied completed
                                                                                  
    assert bound["status"] in {"starting", "running", "completed", "failed"}
    if bound["status"] == "completed":
        assert adapter.manager.status(run_id).lifecycle == "completed"
    else:
        assert bound["status"] != "completed"

    finished = adapter.manager.wait(run_id, timeout=60)
    reconciled = adapter.reconcile_attempt(execution_id)
    assert reconciled is not None
    assert finished.lifecycle == "completed"
    assert reconciled["status"] == "completed"
    assert map_run_observation_to_attempt_status(
        run_lifecycle="completed", run_state="completed"
    ) == "completed"

    runtime.close()


def test_start_failure_capacity_fail_closed(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    adapter, store, attempt, runtime = _adapter(
        tmp_path,
        scripts={("lab", "local-7b"): [_hold(started, release)]},
        max_concurrent_runs=1,
    )
    assert attempt is not None and store is not None
    first_handle = adapter.place(attempt)
    first_id = adapter.start(
        first_handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2cap00000001",
        },
    )
    assert started.wait(20)

                                                                                              
    program_id = attempt["program_id"]
    programs = store.programs
    other_task = programs.create_task(program_id, title="Second task")
    other = store.create_attempt(program_id, other_task["task_id"])
    other_handle = adapter.place(other)
    with pytest.raises(RuntimeAdapterError) as refused:
        adapter.start(
            other_handle,
            {
                "execution_kind": "research_run",
                "problem": {"question": _QUESTION},
                "run_id": "run-f2cap00000002",
            },
        )
    assert refused.value.code == "capacity"
    failed = store.get_attempt(other["attempt_id"])
    assert failed["status"] == "failed"
    assert failed["error"] is not None
    assert failed["error"]["code"] == "capacity"

    adapter.signal(first_id, "cancel")
    release.set()
    adapter.manager.wait(first_id, timeout=60)
    runtime.close()


def test_completion_and_failure_mapping(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert store is not None and attempt is not None
    handle = adapter.place(attempt)
    execution_id = adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2done0000001",
        },
    )
    adapter.manager.wait(execution_id, timeout=60)
    done = adapter.reconcile_attempt(execution_id)
    assert done is not None
    assert done["status"] == "completed"
    assert done["error"] is None

                  
    def boom(_schema: Any, _value: Any) -> None:
        raise RuntimeError("scripted planning failure")

    bad_adapter, bad_store, bad_attempt, bad_runtime = _adapter(
        tmp_path / "fail",
        scripts={("lab", "local-7b"): [boom]},
    )
    assert bad_store is not None and bad_attempt is not None
    bad_handle = bad_adapter.place(bad_attempt)
    bad_id = bad_adapter.start(
        bad_handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2fail0000001",
        },
    )
    bad_adapter.manager.wait(bad_id, timeout=60)
    failed = bad_adapter.reconcile_attempt(bad_id)
    assert failed is not None
    assert failed["status"] == "failed"
    assert failed["error"] is not None
    assert map_run_observation_to_attempt_status(
        run_lifecycle="limited", stop_reason="budget_exhausted"
    ) == "failed"
    assert map_run_observation_to_attempt_status(run_lifecycle="rejected") == "failed"
    assert map_run_observation_to_attempt_status(run_lifecycle="interrupted") == "interrupted"

    runtime.close()
    bad_runtime.close()


def test_cooperative_cancel_is_idempotent(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    adapter, store, attempt, runtime = _adapter(
        tmp_path,
        scripts={("lab", "local-7b"): [_hold(started, release)]},
        max_concurrent_runs=1,
    )
    assert store is not None and attempt is not None
    handle = adapter.place(attempt)
    execution_id = adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2cancel00001",
        },
    )
    assert started.wait(20)
    adapter.signal(execution_id, "cancel")
    mid = store.get_attempt(attempt["attempt_id"])
    assert mid["status"] in {"cancel_requested", "cancelled"}
    adapter.signal(execution_id, "cancel")  # idempotent
    release.set()
    finished = adapter.manager.wait(execution_id, timeout=60)
    assert finished.state == "cancelled"
    assert finished.lifecycle == "limited"
    assert finished.stop_reason == "cancelled"
    final = adapter.reconcile_attempt(execution_id)
    assert final is not None
    assert final["status"] == "cancelled"
    runtime.close()


def test_unknown_execution_fail_closed(tmp_path: Path) -> None:
    adapter, _store, _attempt, runtime = _adapter(tmp_path, with_store=False)
    with pytest.raises(RuntimeAdapterError) as missing:
        adapter.signal("run-doesnotexist01", "cancel")
    assert missing.value.code == "unknown_execution"
    with pytest.raises(RuntimeAdapterError) as hb:
        adapter.heartbeat("run-doesnotexist01")
    assert hb.value.code == "unknown_execution"
    with pytest.raises(RuntimeAdapterError) as events:
        adapter.fetch_events("run-doesnotexist01")
    assert events.value.code == "unknown_execution"
    with pytest.raises(RuntimeAdapterError) as outputs:
        adapter.fetch_outputs("run-doesnotexist01")
    assert outputs.value.code == "unknown_execution"
    runtime.close()


def test_lab_session_place_is_rejected(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert attempt is not None
    forged = dict(attempt)
    forged["execution_kind"] = "lab_session"
    with pytest.raises(RuntimeAdapterError) as refused:
        adapter.place(forged)
    assert refused.value.code == "unsupported_execution_kind"
    runtime.close()


def test_workspace_mismatch_fail_closed(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert attempt is not None
    forged = dict(attempt)
    forged["workspace"] = "other-project"
    with pytest.raises(RuntimeAdapterError) as refused:
        adapter.place(forged)
    assert refused.value.code == "workspace_mismatch"
    runtime.close()


def test_heartbeat_is_honest_not_fabricated(tmp_path: Path) -> None:
    started = threading.Event()
    release = threading.Event()
    adapter, store, attempt, runtime = _adapter(
        tmp_path,
        scripts={("lab", "local-7b"): [_hold(started, release)]},
    )
    assert attempt is not None
    handle = adapter.place(attempt)
    execution_id = adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2heart000001",
        },
    )
    assert started.wait(20)
    health = adapter.heartbeat(execution_id)
    assert health.fabricated is False
    assert health.source in {"worker_alive", "store"}
    assert health.ok is True
    adapter.signal(execution_id, "cancel")
    release.set()
    adapter.manager.wait(execution_id, timeout=60)
    terminal = adapter.heartbeat(execution_id)
    assert terminal.fabricated is False
    assert terminal.source == "store"
    assert terminal.ok is True
    runtime.close()


def test_fetch_events_and_outputs(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert store is not None and attempt is not None
    handle = adapter.place(attempt)
    execution_id = adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2events00001",
        },
    )
    adapter.manager.wait(execution_id, timeout=60)
    batch = adapter.fetch_events(execution_id)
    assert batch.execution_id == execution_id
    assert isinstance(batch.events, list)
    assert len(batch.events) >= 1
    assert all("event_id" in item for item in batch.events)
    if batch.next_cursor:
        empty = adapter.fetch_events(execution_id, cursor=batch.next_cursor)
        assert empty.events == []

    refs = adapter.fetch_outputs(execution_id)
    kinds = {ref.kind for ref in refs}
    assert "run_report" in kinds
    assert all(ref.run_id == execution_id for ref in refs if ref.run_id)
    persisted = store.get_attempt(attempt["attempt_id"])
    assert isinstance(persisted.get("output_refs"), list)
    assert any(item.get("kind") == "run_report" for item in persisted["output_refs"])
    runtime.close()


def test_execution_without_authorization_objects_is_refused(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert attempt is not None
    handle = adapter.place(attempt)
    with pytest.raises(RuntimeAdapterError) as refused:
        adapter.start(
            handle,
            {
                "execution_kind": "research_run",
                "problem": {"question": _QUESTION},
                "run_id": "run-f2grant000001",
                "execution": {
                    "principal": "operator.local",
                    "decision": "approved",
                    "activities": ["computation"],
                },
            },
        )
    assert refused.value.code == "invalid_spec"
    runtime.close()


def test_register_existing_then_observe(tmp_path: Path) -> None:
    adapter, store, attempt, runtime = _adapter(tmp_path)
    assert store is not None and attempt is not None
    handle = adapter.place(attempt)
    execution_id = adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2reg00000001",
        },
    )
    adapter.manager.wait(execution_id, timeout=60)

                                                                             
    rebound = LocalRuntimeAdapter(
        adapter.manager, workspace=adapter.workspace, attempt_store=store
    )
    rebound.register_existing(
        execution_id=execution_id,
        attempt_id=attempt["attempt_id"],
        program_id=attempt["program_id"],
        task_id=attempt["task_id"],
    )
    observation = rebound.observe(execution_id)
    assert observation.attempt_status == "completed"
    assert observation.lifecycle == "completed"
    with pytest.raises(RuntimeAdapterError) as missing:
        rebound.register_existing(
            execution_id="run-missing0000001",
            attempt_id=attempt["attempt_id"],
            program_id=attempt["program_id"],
            task_id=attempt["task_id"],
        )
    assert missing.value.code == "unknown_execution"
    runtime.close()


def test_place_without_attempt_store_still_works(tmp_path: Path) -> None:
    adapter, _store, _attempt, runtime = _adapter(tmp_path, with_store=False)
    handle = adapter.place(
        {
            "attempt_id": "att-nostore0000001",
            "program_id": "prog-nostore000001",
            "task_id": "task-nostore000001",
            "workspace": adapter.workspace,
            "execution_kind": "research_run",
            "placement": "local",
        }
    )
    execution_id = adapter.start(
        handle,
        {
            "execution_kind": "research_run",
            "problem": {"question": _QUESTION},
            "run_id": "run-f2nostore00001",
        },
    )
    finished = adapter.manager.wait(execution_id, timeout=60)
    assert finished.lifecycle == "completed"
    observation = adapter.observe(execution_id)
    assert observation.attempt_status == "completed"
    assert adapter.reconcile_attempt(execution_id) is None
    runtime.close()
