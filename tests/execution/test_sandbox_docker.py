"""Phase 4: Docker sandbox worker — skip integration when daemon unavailable."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.experiment_session import ExperimentSession
from agents.lab_inventor import invent_lab_plan
from execution.sandbox_docker_worker import (
    docker_available,
    kill_docker_sandbox_job,
    tick_docker_sandbox_job,
)
from execution.sandbox_jobs import create_sandbox_job, job_is_terminal, load_sandbox_job, save_sandbox_job
from runtime.execution_grant import create_execution_grant, save_execution_grant


def _artifact() -> dict[str, object]:
    return {
        "artifact_id": "art-docker1",
        "language": "python",
        "entrypoint": "main.py",
        "files_fingerprint": "cd" * 32,
    }


def _invent_grant(run_id: str):
    return create_execution_grant(
        run_id=run_id,
        approved_by="operator.local",
        domains=["physics"],
        experiment_budget=3,
        execution_classes=["in_process_registered", "generated_code"],
        allow_invented_code=True,
        max_wall_s=60,
        max_cpus=1.0,
        max_memory_mb=512,
        max_egress="none",
        max_spend_usd=1.0,
    )


def test_docker_preferred_fail_closed_without_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("execution.sandbox_docker_worker.docker_available", lambda: False)
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-nodock01",
        prompt="no docker",
        domains=["physics"],
    )
    grant = _invent_grant("run-nodock01")
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-nodock01",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
        preferred_sandbox_worker="docker",
    )
    session.run(workspace_root=tmp_path, max_steps=1)
    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    job_id = session.as_dict()["steps"][0]["job_id"]
    session.reconcile_sandbox_jobs(tmp_path, drain=True)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "failed"
    job = load_sandbox_job(tmp_path, job_id)
    assert job is not None
    assert "sandbox_unavailable" in str((job.get("status") or {}).get("message") or "")
    assert job.get("host_exec") is False


@pytest.mark.skipif(not docker_available(), reason="docker daemon not available")
def test_docker_tick_runs_isolated_hello(tmp_path: Path) -> None:
    job = create_sandbox_job(
        tmp_path,
        run_id="run-docker01",
        step_id="step-1",
        artifact=_artifact(),
    )
    job["worker"] = "docker"
    job["artifact_files"] = {"main.py": "print('arc-sandbox-ok')\n"}
    save_sandbox_job(tmp_path, job)
    record = None
    for _ in range(60):
        record = tick_docker_sandbox_job(tmp_path, job["job_id"])
        if job_is_terminal(record):
            break
    assert record is not None
    assert job_is_terminal(record)
    assert record["status"]["status"] == "succeeded"
    assert record.get("host_exec") is False
    assert "arc-sandbox-ok" in str(record.get("container_logs") or "")


@pytest.mark.skipif(not docker_available(), reason="docker daemon not available")
def test_docker_kill_stops_container(tmp_path: Path) -> None:
    job = create_sandbox_job(
        tmp_path,
        run_id="run-docker03",
        step_id="step-1",
        artifact=_artifact(),
        max_wall_s=120,
    )
    job["worker"] = "docker"
    job["artifact_files"] = {"main.py": "import time\ntime.sleep(120)\n"}
    save_sandbox_job(tmp_path, job)
    record = tick_docker_sandbox_job(tmp_path, job["job_id"])
    assert record["status"]["status"] == "running"
    assert record.get("container_id")
    killed = kill_docker_sandbox_job(tmp_path, job["job_id"], reason="test_kill")
    assert killed["status"]["status"] == "killed"


@pytest.mark.skipif(not docker_available(), reason="docker daemon not available")
def test_session_docker_worker_or_fail_closed(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-docker02",
        prompt="docker invent",
        domains=["physics"],
    )
    grant = _invent_grant("run-docker02")
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-docker02",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
        preferred_sandbox_worker="docker",
    )
    session.run(workspace_root=tmp_path, max_steps=1)
    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "running_async"
    assert step.get("sandbox_worker") == "docker"
    session.reconcile_sandbox_jobs(tmp_path, drain=True)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] in {"completed", "failed"}
    assert step["result"].get("discovery_claim") is False
    if step["runtime_status"] == "completed":
        assert step["result"]["honesty_badge"] == "generated_sandbox_run"
