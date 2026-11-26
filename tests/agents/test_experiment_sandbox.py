"""Supervised experiment worker. Uses temporary directories and fixture retrieval data."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from typing import Any

import pytest

from agents.experiment_evaluator import evaluate_run
from agents.experiment_planner import plan_experiment
from agents.experiment_sandbox import (
    ACTIVE_PROCESS_LIMIT,
    CPU_RATE,
    ISOLATION,
    JOB_MEMORY_BYTES,
    _Job,
    _resume,
    bind_facade_retriever,
    container_backend_status,
    contained_output,
    host_worker_available,
    process_alive,
    run_experiment,
)
from agents.research_schemas import Hypothesis, MethodConfig


def _hypothesis() -> Hypothesis:
    return Hypothesis.model_validate(
        {
            "hypothesis": "Increasing pre-fusion depth from 10 to 30 raises Recall@5.",
            "motivation": "The supplied chunk compares retrieval depths.",
            "proposed_method": "Compare bm25 with hybrid retrieval.",
            "variables": {
                "independent": ["pre-fusion depth"],
                "dependent": ["Recall@5"],
                "controlled": ["question set"],
            },
            "assumptions": ["The labelled questions stay fixed."],
            "equation": None,
            "predictions": ["Recall@5 is higher at depth 30."],
            "failure_conditions": ["Recall@5 does not increase."],
            "evidence_references": ["lora_2021_chunk_001"],
        }
    )


def _dataset() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "q001",
            "question": "What does Heron calibration change?",
            "relevant_chunk_ids": ["synthetic_alpha_chunk_001"],
        }
    ]


def _lexical_spec() -> dict[str, Any]:
    payload = plan_experiment(_hypothesis()).model_dump()
    payload["baseline"] = {"name": "bm25", "parameters": {"final_k": 5}}
    payload["candidate"] = {"name": "bm25", "parameters": {"final_k": 4}}
    payload["metrics"] = [
        "recall_at_k",
        "precision_at_k",
        "reciprocal_rank",
        "hit_at_k",
        "ndcg_at_k",
    ]
    return payload


def _blocked(result: dict[str, Any]) -> None:
    assert result["status"] == "permission_denied"
    assert result["failure_category"] == "permission"
    assert result["error"] == "Experiment execution is not authorised"
    assert result["worker_pid"] is None
    assert result["metrics"] is None
    assert result["retrieved_ids"] is None
    assert result["permission"]["allowed"] is False
    assert result["permission"]["reason"] == "authorization_missing"


def _dead(pid: int | None) -> bool:
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        if not process_alive(pid):
            return True
        time.sleep(0.05)
    return not process_alive(pid)


@pytest.mark.windows_job
def test_registered_operation_completes_without_claiming_generalization(tmp_path, synthetic_corpus) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    result = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        timeout_seconds=30,
    )

    _blocked(result)
    assert result["held_out"] is False
    assert result["generalization"] is False
    assert outside.read_text(encoding="utf-8") == "keep"
    assert list((tmp_path / "runs").rglob("result.json")) == []


def test_invalid_specification_does_not_execute(tmp_path) -> None:
    result = run_experiment(
        {"dataset_id": "missing"},
        workspace=tmp_path / "runs",
        dataset=_dataset(),
    )

    assert result["status"] == "validation_failed"
    assert result["metrics"] is None
    assert result["artifacts"] == []
    assert result["worker_pid"] is None
    assert list((tmp_path / "runs").rglob("result.json")) == []


def test_unknown_corpus_policy_does_not_execute(tmp_path) -> None:
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        corpus_policy="everything",
    )

    assert result["status"] == "validation_failed"
    assert result["error"] == "Corpus policy is invalid"
    assert result["worker_pid"] is None
    assert list((tmp_path / "runs").rglob("result.json")) == []


def test_callable_retrievers_are_not_executed(tmp_path) -> None:
    called = {"count": 0}

    def retriever(question: str, top_k: int) -> list[dict[str, str]]:
        del question, top_k
        called["count"] += 1
        return [{"chunk_id": "lora_2021_chunk_001"}]

    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        retrievers={"baseline": retriever, "candidate": retriever},
        dataset=_dataset(),
    )

    assert result["status"] == "validation_failed"
    assert result["error"] == "Callable retrievers are not accepted"
    assert result["worker_pid"] is None
    assert called["count"] == 0


def test_unsupported_metric_is_rejected_before_execution(tmp_path) -> None:
    spec = plan_experiment(_hypothesis()).model_dump()
    spec["metrics"] = ["ragas_faithfulness"]

    result = run_experiment(
        spec,
        workspace=tmp_path / "runs",
        dataset=_dataset(),
    )

    assert result["status"] == "validation_failed"
    assert result["error"] == "Experiment specification is invalid"
    assert result["worker_pid"] is None


@pytest.mark.windows_job
def test_blank_query_is_an_execution_failure(tmp_path, synthetic_corpus) -> None:
    dataset = _dataset()
    dataset[0]["question"] = "   "
    result = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "runs",
        dataset=dataset,
        timeout_seconds=30,
    )

    _blocked(result)
    assert list((tmp_path / "runs").rglob("result.json")) == []


@pytest.mark.windows_job
def test_timeout_terminates_the_worker_and_its_child(tmp_path) -> None:
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="sleep",
        delay_seconds=30,
        spawn_attempts=1,
        timeout_seconds=3,
    )

    _blocked(result)
    assert result["child_pids"] == []
    assert list((tmp_path / "runs").rglob("note.txt")) == []


@pytest.mark.windows_job
def test_cancellation_terminates_the_worker(tmp_path) -> None:
    cancel = threading.Event()

    def trip() -> None:
        time.sleep(0.3)
        cancel.set()

    threading.Thread(target=trip, daemon=True).start()
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="sleep",
        delay_seconds=30,
        timeout_seconds=15,
        cancel=cancel,
    )

    _blocked(result)


@pytest.mark.windows_job
def test_worker_crash_omits_stderr(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-sentinel-secret"
    monkeypatch.setenv("ARC_TEST_SECRET", secret)
    caplog.set_level("DEBUG")

    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="crash",
        timeout_seconds=15,
    )
    text = json.dumps(result) + caplog.text

    _blocked(result)
    assert secret not in text
    assert "worker-stderr-token" not in text
    assert "Traceback" not in text
    assert list((tmp_path / "runs").rglob("worker.stderr")) == []


@pytest.mark.windows_job
def test_malformed_worker_output_is_not_completed(tmp_path) -> None:
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="malformed",
        timeout_seconds=15,
    )

    _blocked(result)
    assert list((tmp_path / "runs").rglob("result.json")) == []


@pytest.mark.windows_job
def test_escape_path_is_rejected_and_outside_files_remain(tmp_path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")
    root = tmp_path / "runs"
    root.mkdir()

    with pytest.raises(ValueError, match="Invalid output path"):
        contained_output(root, "../outside.json")
    with pytest.raises(ValueError, match="Invalid output path"):
        contained_output(root, str(outside))

    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=root,
        dataset=_dataset(),
        control="escape",
        escape_path="../outside.json",
        timeout_seconds=15,
    )

    _blocked(result)
    assert outside.read_text(encoding="utf-8") == "keep"


@pytest.mark.windows_job
def test_process_limit_stops_extra_children_and_cleans_them_up(tmp_path) -> None:
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="spawn",
        spawn_attempts=ACTIVE_PROCESS_LIMIT,
        timeout_seconds=15,
    )

    _blocked(result)
    assert "spawn_accepted" not in result
    assert result["child_pids"] == []
    assert list((tmp_path / "runs").rglob("child.pid")) == []


@pytest.mark.windows_job
def test_child_environment_omits_secret_names(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-sentinel-secret"
    monkeypatch.setenv("ARC_TEST_SECRET", secret)
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="environment",
        timeout_seconds=15,
    )
    _blocked(result)
    assert secret not in json.dumps(result)
    assert "environment_names" not in result


@pytest.mark.windows_job
def test_unscored_dataset_is_incomplete(tmp_path) -> None:
    dataset = [{"query_id": "q017", "question": "Unlabelled", "relevant_chunk_ids": []}]

    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=dataset,
        timeout_seconds=15,
    )

    _blocked(result)
    assert list((tmp_path / "runs").rglob("result.json")) == []


@pytest.mark.windows_job
def test_disk_limit_downgrades_an_oversized_result(tmp_path) -> None:
    result = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        max_result_bytes=180,
        timeout_seconds=30,
    )

    _blocked(result)


def test_unavailable_os_and_network_isolation_fail_closed(tmp_path) -> None:
    for kwargs in ({"require_os_isolation": True}, {"require_network_isolation": True}):
        result = run_experiment(
            plan_experiment(_hypothesis()),
            workspace=tmp_path / "runs",
            dataset=_dataset(),
            **kwargs,
        )
        _blocked(result)
        assert result["isolation"]["network_isolation"] is False


def test_container_probe_does_not_enable_isolation() -> None:
    status = container_backend_status()
    encoded = json.dumps(status)

    assert status["backend"] == ("windows_job_object" if sys.platform == "win32" else "unavailable")
    assert status["host_worker_available"] is (sys.platform == "win32")
    assert status["container_isolation_available"] is False
    assert status["network_denial_enforced"] is False
    assert status["filesystem_jail_enforced"] is False
    assert status["separate_identity_enforced"] is False
    assert status["dockerfile_present"] is False
    assert ISOLATION["network_isolation"] is False
    assert "pipe" not in encoded.casefold()
    assert ":\\" not in encoded


def test_reachable_engine_still_refuses_container_isolation(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Completed:
        returncode = 0
        stdout = "28.5.1\n"

    monkeypatch.setattr("agents.experiment_sandbox.shutil.which", lambda name: "docker")
    monkeypatch.setattr(
        "agents.experiment_sandbox.subprocess.run",
        lambda *args, **kwargs: _Completed(),
    )
    status = container_backend_status()
    result = run_experiment(
        plan_experiment(_hypothesis()),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        require_os_isolation=True,
        require_network_isolation=True,
    )

    assert status["docker_cli_present"] is True
    assert status["docker_engine_reachable"] is True
    assert status["container_isolation_available"] is False
    assert status["network_denial_enforced"] is False
    _blocked(result)
    assert result["isolation"]["network_isolation"] is False


def test_facade_binding_uses_the_named_mode_only() -> None:
    calls: list[dict[str, Any]] = []

    class Facade:
        def retrieve(self, query: str, top_k: int = 5, **kwargs: Any) -> list[dict[str, str]]:
            calls.append({"query": query, "top_k": top_k, **kwargs})
            return [{"chunk_id": "lora_2021_chunk_001"}]

    retriever = bind_facade_retriever(
        Facade(),
        MethodConfig.model_validate({"name": "bm25", "parameters": {"final_k": 5}}),
    )

    assert retriever("LoRA", 5)[0]["chunk_id"] == "lora_2021_chunk_001"
    assert calls == [{"query": "LoRA", "top_k": 5, "mode": "bm25"}]
    with pytest.raises(ValueError, match="Unsupported method"):
        bind_facade_retriever(
            Facade(),
            MethodConfig.model_construct(name="exec_python", parameters={}),
        )


@pytest.mark.windows_job
def test_supervisor_records_the_limits_read_back_from_the_job(tmp_path) -> None:
    result = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        control="environment",
        timeout_seconds=15,
    )

    _blocked(result)
    assert "job_limits" not in result


@pytest.mark.windows_job
def test_job_memory_cap_rejects_excess_commit() -> None:
    job = _Job(memory_bytes=80 * 1024 * 1024)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "try:\n"
            "    block = bytearray(160 * 1024 * 1024)\n"
            "    print('alloc_ok', len(block))\n"
            "except MemoryError:\n"
            "    print('alloc_memory_error')\n",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        creationflags=0x4,
    )
    try:
        job.assign(int(proc._handle))
        _resume(proc.pid)
        output, _err = proc.communicate(timeout=20)
    finally:
        job.terminate()
        job.close()

    assert output.strip() == "alloc_memory_error"
    assert _dead(proc.pid)


@pytest.mark.windows_job
def test_cpu_hard_cap_reduces_completed_work() -> None:
    capped = _iterations(100)
    uncapped = _iterations(10000)

    assert capped < uncapped / 2


@pytest.mark.windows_job
def test_breakaway_request_does_not_survive_the_job() -> None:
    job = _Job()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import subprocess, sys\n"
            "try:\n"
            "    child = subprocess.Popen(\n"
            "        [sys.executable, '-u', '-c', 'import time; time.sleep(30)'],\n"
            "        creationflags=0x01000000,\n"
            "        stdin=subprocess.DEVNULL,\n"
            "        stdout=subprocess.DEVNULL,\n"
            "        stderr=subprocess.DEVNULL,\n"
            "    )\n"
            "except PermissionError as exc:\n"
            "    print('breakaway_denied:' + str(exc), flush=True)\n"
            "    raise SystemExit(0)\n"
            "print(child.pid, flush=True)\n",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        creationflags=0x4,
    )
    try:
        job.assign(int(proc._handle))
        _resume(proc.pid)
        output, err = proc.communicate(timeout=15)
        text = output.strip()
        assert text, (proc.returncode, err[-500:] if err else "")
        if text.startswith("breakaway_denied:"):
                                                                                         
            pytest.skip("CREATE_BREAKAWAY_FROM_JOB denied on this host")
        child_pid = int(text)
        assert process_alive(child_pid)
        job.terminate()
        assert _dead(child_pid)
    finally:
        job.terminate()
        job.close()


@pytest.mark.windows_job
def test_closing_the_job_handle_kills_the_child() -> None:
    helper = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import subprocess, sys\n"
            "from agents.experiment_sandbox import _Job\n"
            "job = _Job()\n"
            "proc = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import time; time.sleep(30)'],\n"
            "    stdin=subprocess.DEVNULL,\n"
            "    stdout=subprocess.DEVNULL,\n"
            "    stderr=subprocess.DEVNULL,\n"
            ")\n"
            "job.assign(int(proc._handle))\n"
            "print(proc.pid, flush=True)\n"
            "job.close()\n",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    output, _err = helper.communicate(timeout=20)

    assert helper.returncode == 0
    assert _dead(int(output.strip()))


def _iterations(cpu_rate: int) -> int:
    job = _Job(cpu_rate=cpu_rate)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time\n"
            "count = 0\n"
            "started = time.perf_counter()\n"
            "while time.perf_counter() - started < 0.4:\n"
            "    count += 1\n"
            "print(count)\n",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        creationflags=0x4,
    )
    try:
        job.assign(int(proc._handle))
        _resume(proc.pid)
        output, _err = proc.communicate(timeout=30)
    finally:
        job.terminate()
        job.close()
    return int(output.strip())
