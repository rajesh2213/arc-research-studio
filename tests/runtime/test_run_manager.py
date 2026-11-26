"""RT-03: background runs, cancellation, bounded concurrency and crash recovery.

Scripted providers and temporary workspaces only. The crash tests kill a child
process; they do not treat a Python exception as a crash.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from budget.manager import BudgetManager
from budget.pricing import PriceTable
from providers.scripted import ScriptedResponse
from providers.base import Usage
from runtime.manager import RunManager, RunManagerError
from runtime import compose_runtime
from tests.agents.test_research_graph import _PLAN, _QUESTION
from tests.runtime.test_runtime_composition import _Literature, _answers, _approval, _compose, _config
from tools.executor import ToolDependencies

_ROOT = Path(__file__).resolve().parents[2]


def _hold(started: Any, release: Any) -> Any:
    def entry(_schema: Any, _value: Any) -> ScriptedResponse:
        started.set()
        release.wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    return entry


def _kinds(runtime: Any, run_id: str) -> list[str]:
    return [event["event_type"] for event in runtime.store.repository.list_events(run_id)]


def test_a_background_run_keeps_its_id_and_reaches_completed(tmp_path: Path) -> None:
    runtime, _literature = _compose(
        tmp_path, _config(), {("lab", "local-7b"): _answers()}, require_approval=False
    )
    manager = RunManager(runtime, max_concurrent_runs=1)
    started = manager.start({"question": _QUESTION}, run_id="run-rt03success1")
    assert started.run_id == "run-rt03success1"
    finished = manager.wait(started.run_id, timeout=60)
    assert finished.run_id == started.run_id
    assert finished.state == "completed"
    assert finished.lifecycle == "completed"
    assert manager.in_use == 0
    listed = manager.list_runs()
    assert all(item.run_id != started.run_id for item in listed)
    runtime.close()


def test_cancellation_stops_at_the_next_node_and_is_idempotent(tmp_path: Path) -> None:
    import threading

    started_flag = threading.Event()
    release = threading.Event()
    runtime, literature = _compose(
        tmp_path,
        _config(),
        {("lab", "local-7b"): [_hold(started_flag, release)]},
    )
    manager = RunManager(runtime, max_concurrent_runs=1)
    status = manager.start({"question": _QUESTION}, run_id="run-rt03cancel01")
    assert started_flag.wait(20)
    assert manager.status(status.run_id).state == "running"
    first = manager.cancel(status.run_id)
    second = manager.cancel(status.run_id)
    assert first.state == "cancellation_requested"
    assert second.state == "cancellation_requested"
    assert second.run_id == first.run_id
    release.set()
    finished = manager.wait(status.run_id, timeout=60)
    assert finished.state == "cancelled"
    assert finished.lifecycle == "limited"
    assert finished.stop_reason == "cancelled"
    assert literature.runs == []
    assert _kinds(runtime, status.run_id).count("cancellation") == 1
    assert _kinds(runtime, status.run_id).count("terminal") == 1
    again = manager.cancel(status.run_id)
    assert again.state == "cancelled"
    assert _kinds(runtime, status.run_id).count("cancellation") == 1
    assert manager.in_use == 0
    runtime.close()


def test_a_graph_failure_releases_the_concurrency_slot(tmp_path: Path) -> None:
    def boom(_schema: Any, _value: Any) -> None:
        raise RuntimeError("scripted planning failure")

    runtime, _literature = _compose(tmp_path, _config(), {("lab", "local-7b"): [boom]})
    manager = RunManager(runtime, max_concurrent_runs=1)
    status = manager.start({"question": _QUESTION}, run_id="run-rt03failed01")
    finished = manager.wait(status.run_id, timeout=60)
    assert finished.state == "failed"
    assert finished.lifecycle == "failed"
    assert manager.in_use == 0
    follow = manager.start({"question": _QUESTION}, run_id="run-rt03failed02")
    manager.wait(follow.run_id, timeout=60)
    assert manager.in_use == 0
    runtime.close()


def test_completion_and_budget_stops_are_not_rewritten_by_a_later_cancel(tmp_path: Path) -> None:
    runtime, _literature = _compose(
        tmp_path / "done", _config(), {("lab", "local-7b"): _answers()}, require_approval=False
    )
    manager = RunManager(runtime)
    status = manager.start({"question": _QUESTION}, run_id="run-rt03done0001")
    finished = manager.wait(status.run_id, timeout=60)
    assert finished.state == "completed"
    assert manager.cancel(status.run_id).state == "completed"
    assert "cancellation" not in _kinds(runtime, status.run_id)
    runtime.close()

    limited, _literature = _compose(
        tmp_path / "budget",
        _config(max_model_calls=1),
        {("lab", "local-7b"): _answers()},
    )
    manager = RunManager(limited)
    status = manager.start({"question": _QUESTION}, run_id="run-rt03budget01")
    finished = manager.wait(status.run_id, timeout=60)
    assert finished.lifecycle == "limited"
    assert finished.stop_reason == "budget_exhausted"
    assert manager.cancel(status.run_id).stop_reason == "budget_exhausted"
    assert "cancellation" not in _kinds(limited, status.run_id)
    limited.close()


def test_concurrent_starts_respect_the_limit_and_keep_separate_records(tmp_path: Path) -> None:
    import threading

    first_started = threading.Event()
    first_release = threading.Event()
    runtime, literature = _compose(tmp_path, _config(), {("lab", "local-7b"): [_hold(first_started, first_release)]})
    manager = RunManager(runtime, max_concurrent_runs=1)
    first = manager.start({"question": _QUESTION}, run_id="run-rt03conc0001")
    assert first_started.wait(20)
    with pytest.raises(RunManagerError) as refused:
        manager.start({"question": _QUESTION}, run_id="run-rt03conc0002")
    assert refused.value.code == "capacity"
    assert manager.in_use == 1
    with pytest.raises(RunManagerError) as duplicate:
        manager.start({"question": _QUESTION}, run_id=first.run_id)
    assert duplicate.value.code == "already_running"
    manager.cancel(first.run_id)
    first_release.set()
    assert manager.wait(first.run_id, timeout=60).state == "cancelled"
    assert manager.in_use == 0
    assert literature.runs == []

    manager_limit = RunManager(runtime, max_concurrent_runs=2, recover=False)
    left_flag, right_flag = threading.Event(), threading.Event()
    left_release, right_release = threading.Event(), threading.Event()
    entered = {"n": 0}
    gate = threading.Lock()

    def both(_schema: Any, _value: Any) -> ScriptedResponse:
        with gate:
            entered["n"] += 1
            which = entered["n"]
        (left_flag if which == 1 else right_flag).set()
        (left_release if which == 1 else right_release).wait(20)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    runtime._scripts[("lab", "local-7b")] = [both]
    left = manager_limit.start({"question": _QUESTION}, run_id="run-rt03conc0003")
    assert left_flag.wait(20)
    right = manager_limit.start({"question": _QUESTION}, run_id="run-rt03conc0004")
    assert right_flag.wait(20)
    assert manager_limit.in_use == 2
    assert {item.run_id for item in manager_limit.list_runs()} >= {left.run_id, right.run_id}
    left_release.set()
    right_release.set()
    manager_limit.wait(left.run_id, timeout=60)
    manager_limit.wait(right.run_id, timeout=60)
    assert manager_limit.in_use == 0
    left_ids = {event["run_id"] for event in runtime.store.repository.list_events(left.run_id)}
    right_ids = {event["run_id"] for event in runtime.store.repository.list_events(right.run_id)}
    assert left_ids == {left.run_id}
    assert right_ids == {right.run_id}
    runtime.close()


def test_an_invalid_start_does_not_keep_a_slot(tmp_path: Path) -> None:
    runtime, _literature = _compose(
        tmp_path, _config(), {("lab", "local-7b"): _answers()}, require_approval=False
    )
    manager = RunManager(runtime, max_concurrent_runs=1)
    status = manager.start({}, run_id="run-rt03invalid1")
    finished = manager.wait(status.run_id, timeout=20)
    assert finished.state == "failed"
    assert finished.stop_reason in {"invalid", "not_started"}
    assert manager.in_use == 0
    follow = manager.start({"question": _QUESTION}, run_id="run-rt03invalid2")
    assert manager.wait(follow.run_id, timeout=60).state == "completed"
    runtime.close()


def test_permission_denial_does_not_reserve_or_hold_a_slot(tmp_path: Path) -> None:
    runtime, literature = _compose(
        tmp_path,
        _config(provider_data=["research_question"]),
        {("lab", "local-7b"): _answers()},
    )
    manager = RunManager(runtime, max_concurrent_runs=1)
    status = manager.start({"question": _QUESTION}, run_id="run-rt03denied01")
    finished = manager.wait(status.run_id, timeout=20)
    assert finished.state == "failed"
    assert finished.stop_reason in {"refused", "not_started"}
    assert manager.in_use == 0
    assert literature.runs == []
    from persistence.errors import RecordNotFound

    with pytest.raises(RecordNotFound):
        runtime.store.repository.get_run(status.run_id)
    runtime.close()


def test_shutdown_rejects_new_work_after_the_in_flight_run_stops(tmp_path: Path) -> None:
    import threading

    started_flag = threading.Event()
    release = threading.Event()
    runtime, _literature = _compose(tmp_path, _config(), {("lab", "local-7b"): [_hold(started_flag, release)]})
    manager = RunManager(runtime, max_concurrent_runs=1)
    status = manager.start({"question": _QUESTION}, run_id="run-rt03shut0001")
    assert started_flag.wait(20)
    stopper = threading.Thread(target=lambda: manager.shutdown(timeout=0.2))
    stopper.start()
    stopper.join(2)
    with pytest.raises(RunManagerError) as refused:
        manager.start({"question": _QUESTION}, run_id="run-rt03shut0002")
    assert refused.value.code == "shutting_down"
    release.set()
    finished = manager.wait(status.run_id, timeout=60)
    assert finished.state == "cancelled"
    assert manager.in_use == 0
    runtime.close()


def _open(root: Path, scripts: dict[tuple[str, str], list[Any]], **kwargs: Any) -> tuple[Any, _Literature]:
    literature = _Literature()
    runtime = compose_runtime(
        root,
        scripts=scripts,
        tool_registry=literature.registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        evidence_judgement=False,
        create_store=True,
        **kwargs,
    )
    return runtime, literature


def _spawn(mode: str, root: Path, log: Path) -> tuple[subprocess.Popen[bytes], Any]:
    import os

    env = {key: value for key, value in os.environ.items() if key != "OPENAI_API_KEY"}
    env["PYTHONPATH"] = os.pathsep.join((str(_ROOT / "src"), str(_ROOT)))
    env["PYTHONUNBUFFERED"] = "1"
    handle = log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__)), mode, str(root)],
        cwd=str(_ROOT),
        env=env,
        stdout=handle,
        stderr=subprocess.STDOUT,
    )
    return proc, handle


def _ready(root: Path, proc: subprocess.Popen[bytes], log: Path, timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    marker = root / "rt03-ready"
    while time.monotonic() < deadline:
        if marker.exists():
            return
        if proc.poll() is not None:
            raise AssertionError(log.read_text(encoding="utf-8", errors="replace")[-4000:])
        time.sleep(0.05)
    proc.kill()
    raise AssertionError(log.read_text(encoding="utf-8", errors="replace")[-4000:])


def test_killing_the_process_leaves_an_interrupted_run_without_a_checkpoint(tmp_path: Path) -> None:
    from config.workspace import init_workspace

    root = tmp_path / "crash"
    init_workspace(root, _config())
    log = tmp_path / "block.log"
    proc, handle = _spawn("block", root, log)
    try:
        _ready(root, proc, log)
        proc.kill()
        proc.wait(30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)
        handle.close()
    runtime, _literature = _open(root, {("lab", "local-7b"): _answers()})
    manager = RunManager(runtime)
    found = [item for item in manager.list_runs() if item.lifecycle == "interrupted"]
    assert len(found) == 1
    assert found[0].stop_reason == "process_exit"
    assert found[0].recoverable is False
    assert found[0].recovery_error == "no_resumable_checkpoint"
    with pytest.raises(RunManagerError) as refused:
        manager.resume(found[0].run_id)
    assert refused.value.code == "not_recoverable"
    runtime.close()

    again, _literature = _open(root, {("lab", "local-7b"): _answers()})
    RunManager(again)
    errors = [event for event in again.store.repository.list_events(found[0].run_id) if event["event_type"] == "error"]
    assert len(errors) == 1
    model_calls = [event for event in again.store.repository.list_events(found[0].run_id) if event["event_type"] == "model_call"]
    assert model_calls == []
    again.close()


def test_killing_the_process_keeps_a_resumable_checkpoint_and_its_budget(tmp_path: Path) -> None:
    from config.workspace import init_workspace

    root = tmp_path / "pause"
    init_workspace(root, _config())
    log = tmp_path / "pause.log"
    proc, handle = _spawn("pause", root, log)
    try:
        _ready(root, proc, log)
        proc.kill()
        proc.wait(30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(10)
        handle.close()
    runtime, literature = _open(root, {("lab", "local-7b"): _answers()}, require_approval=True)
    manager = RunManager(runtime)
    found = [item for item in manager.list_runs() if item.recoverable]
    assert len(found) == 1
    status = found[0]
    assert status.lifecycle == "paused"
    assert status.checkpoint_id
    events = runtime.store.repository.list_events(status.run_id)
    restored = BudgetManager.restore(runtime.contract, events, prices=PriceTable.from_config(runtime.workspace.config))
    confirmed = dict(restored.confirmed)
    assert confirmed["model_calls"] > 0
    decision = _approval(runtime, status.run_id, status.checkpoint_id)
    manager.resume(status.run_id, decision)
    finished = manager.wait(status.run_id, timeout=180)
    assert finished.run_id == status.run_id
    assert finished.lifecycle in {"limited", "completed", "rejected"}
    after = runtime.store.repository.list_events(status.run_id)
    model_before = [event for event in events if event["event_type"] == "model_call"]
    model_after = [event for event in after if event["event_type"] == "model_call"]
    assert model_after == model_before
    replayed = BudgetManager.restore(runtime.contract, after, prices=PriceTable.from_config(runtime.workspace.config))
    assert replayed.confirmed == confirmed
    assert literature.runs == []
    runtime.close()


def _child() -> None:
    import os

    mode, root_text = sys.argv[1], sys.argv[2]
    root = Path(root_text)
    os.chdir(_ROOT)
    runtime, _literature = _open(
        root,
        {("lab", "local-7b"): _answers() if mode == "pause" else [_child_block(root)]},
        require_approval=mode == "pause",
    )
    manager = RunManager(runtime, recover=False)
    manager.start({"question": _QUESTION}, run_id="run-rt03child001")
    if mode == "block":
        while not (root / "rt03-release").exists():
            time.sleep(0.05)
    else:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            current = manager.status("run-rt03child001")
            if current.lifecycle == "paused" and current.checkpoint_id:
                (root / "rt03-ready").write_text(current.checkpoint_id, encoding="utf-8")
                break
            time.sleep(0.05)
        else:
            raise SystemExit("the child run did not pause")
        while not (root / "rt03-release").exists():
            time.sleep(0.05)
    runtime.close()


def _child_block(root: Path) -> Any:
    def entry(_schema: Any, _value: Any) -> ScriptedResponse:
        (root / "rt03-ready").write_text("running", encoding="utf-8")
        while not (root / "rt03-release").exists():
            time.sleep(0.05)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    return entry


if __name__ == "__main__":
    _child()
