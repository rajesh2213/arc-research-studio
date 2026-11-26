"""Phase 2: async sandbox job control plane + fake worker."""

from __future__ import annotations

from pathlib import Path

from agents.experiment_session import ExperimentSession
from agents.lab_inventor import invent_lab_plan
from execution.sandbox_fake_worker import run_fake_sandbox_job_to_terminal, tick_fake_sandbox_job
from execution.sandbox_jobs import cancel_sandbox_job, create_sandbox_job, job_is_terminal, list_sandbox_jobs
from runtime.execution_grant import create_execution_grant, save_execution_grant


def _artifact() -> dict[str, object]:
    return {
        "artifact_id": "art-sandbox",
        "language": "python",
        "entrypoint": "main.py",
        "files_fingerprint": "ab" * 32,
    }


def test_create_tick_and_complete_fake_job(tmp_path: Path) -> None:
    job = create_sandbox_job(
        tmp_path,
        run_id="run-job00001",
        step_id="step-1",
        artifact=_artifact(),
    )
    assert job["status"]["status"] == "queued"
    assert job["host_exec"] is False
    mid = tick_fake_sandbox_job(tmp_path, job["job_id"])
    assert mid["status"]["status"] == "running"
    done = run_fake_sandbox_job_to_terminal(tmp_path, job["job_id"])
    assert job_is_terminal(done)
    assert done["status"]["status"] == "succeeded"


def test_cancel_mid_job(tmp_path: Path) -> None:
    job = create_sandbox_job(
        tmp_path,
        run_id="run-job00002",
        step_id="step-1",
        artifact=_artifact(),
    )
    tick_fake_sandbox_job(tmp_path, job["job_id"])
    killed = cancel_sandbox_job(tmp_path, job["job_id"], reason="operator_kill")
    assert killed["status"]["status"] == "killed"


def test_session_invented_step_async_approve_drain_complete(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-async001",
        prompt="Invent gated async step",
        domains=["physics"],
    )
    grant = create_execution_grant(
        run_id="run-async001",
        approved_by="operator.local",
        domains=["physics"],
        experiment_budget=3,
        execution_classes=["in_process_registered", "generated_code"],
        allow_invented_code=True,
        require_step_approval_for_generated=True,
        max_wall_s=60,
        max_cpus=1.0,
        max_memory_mb=512,
        max_egress="none",
        max_spend_usd=1.0,
    )
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-async001",
        grant=grant,
        plan=proposal["lab_plan"],
        require_step_approval=False,
        allow_l3=True,
        invent_and_run_enabled=True,
    )
                                                                       
    session.run(workspace_root=tmp_path, max_steps=1)
    assert session.status == "awaiting_human"
    invented = session.as_dict()["steps"][0]
    assert invented["source"] == "llm_invented"
    assert invented["runtime_status"] == "paused"

    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "running_async"
    assert step["job_id"]
    jobs = list_sandbox_jobs(tmp_path, run_id="run-async001")
    assert len(jobs) == 1

    session.reconcile_sandbox_jobs(tmp_path, drain=True)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "completed"
    assert step["result"]["honesty_badge"] == "generated_sandbox_run"
    assert step["result"]["discovery_claim"] is False


def test_session_kill_running_async_job(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-kill0001",
        prompt="kill me",
        domains=["physics"],
    )
    grant = create_execution_grant(
        run_id="run-kill0001",
        approved_by="operator.local",
        domains=["physics"],
        experiment_budget=2,
        execution_classes=["in_process_registered", "generated_code"],
        allow_invented_code=True,
        max_wall_s=60,
        max_cpus=1.0,
        max_memory_mb=512,
        max_egress="none",
        max_spend_usd=1.0,
    )
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-kill0001",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
    )
    session.run(workspace_root=tmp_path, max_steps=1)
    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    job_id = session.as_dict()["steps"][0]["job_id"]
    result = session.kill_sandbox_job(tmp_path, job_id)
    assert result["job"]["status"]["status"] == "killed"
    assert session.as_dict()["steps"][0]["runtime_status"] == "failed"


def test_skip_cancels_running_async_job(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-skip0001",
        prompt="skip me",
        domains=["physics"],
    )
    grant = create_execution_grant(
        run_id="run-skip0001",
        approved_by="operator.local",
        domains=["physics"],
        experiment_budget=2,
        execution_classes=["in_process_registered", "generated_code"],
        allow_invented_code=True,
        max_wall_s=60,
        max_cpus=1.0,
        max_memory_mb=512,
        max_egress="none",
        max_spend_usd=1.0,
    )
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-skip0001",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
    )
    session.run(workspace_root=tmp_path, max_steps=1)
    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    job_id = session.as_dict()["steps"][0]["job_id"]
    session.apply_tweak("skip_step", {"step_id": session.as_dict()["steps"][0]["step_id"]})
    session.cancel_pending_skip_jobs(tmp_path)
    jobs = list_sandbox_jobs(tmp_path, run_id="run-skip0001")
    assert jobs[0]["job_id"] == job_id
    assert jobs[0]["status"]["status"] == "killed"
