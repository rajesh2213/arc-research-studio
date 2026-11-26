"""Phase 3: invent policy admission, budget refuse, honesty labels."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.experiment_session import ExperimentSession
from agents.lab_inventor import invent_lab_plan
from execution.invent_policy import InventPolicyError, admit_invented_step
from runtime.execution_grant import create_execution_grant, save_execution_grant


def _invent_grant(run_id: str, *, allow: bool = True, budget: int = 3):
    kwargs: dict[str, object] = {
        "run_id": run_id,
        "approved_by": "operator.local",
        "domains": ["physics"],
        "experiment_budget": budget,
        "execution_classes": ["in_process_registered", "generated_code"],
        "allow_invented_code": allow,
        "require_step_approval_for_generated": True,
    }
    if allow:
        kwargs.update(
            {
                "max_wall_s": 60,
                "max_cpus": 1.0,
                "max_memory_mb": 512,
                "max_egress": "none",
                "max_spend_usd": 1.0,
            }
        )
    return create_execution_grant(**kwargs)  # type: ignore[arg-type]


def test_policy_refuses_without_allow_invented_code() -> None:
    grant = _invent_grant("run-pol00001", allow=False)
    step = {
        "step_id": "step-1",
        "domain": "physics",
        "source": "llm_invented",
        "runtime_status": "approved",
        "inputs": {},
    }
    with pytest.raises(InventPolicyError) as refused:
        admit_invented_step(grant=grant, step=step, invent_and_run_enabled=True)
    assert refused.value.code in {"grant_refused", "allow_invented_code"}


def test_policy_refuses_denied_import() -> None:
    grant = _invent_grant("run-pol00002")
    step = {
        "step_id": "step-1",
        "domain": "physics",
        "source": "llm_invented",
        "runtime_status": "approved",
        "inputs": {"generated_code": "import subprocess\nprint(1)\n"},
    }
    with pytest.raises(InventPolicyError) as refused:
        admit_invented_step(
            grant=grant,
            step=step,
            invent_and_run_enabled=True,
            artifact_files={"main.py": step["inputs"]["generated_code"]},
        )
    assert refused.value.code in {"import_denied", "static_refuse"}


def test_enqueue_without_invent_flag_policy_refuses(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-pol00003",
        prompt="policy",
        domains=["physics"],
    )
    grant = _invent_grant("run-pol00003", allow=False)
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-pol00003",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
    )
    session.run(workspace_root=tmp_path, max_steps=1)
    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "failed"
    assert step["result"]["honesty_badge"] == "policy_refused"


def test_invent_async_with_grant_and_flag(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-pol00004",
        prompt="ok invent",
        domains=["physics"],
    )
    grant = _invent_grant("run-pol00004")
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-pol00004",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
    )
    session.run(workspace_root=tmp_path, max_steps=1)
    session.approve_current_step()
    session.run(workspace_root=tmp_path, max_steps=1)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "running_async"
    session.reconcile_sandbox_jobs(tmp_path, drain=True)
    step = session.as_dict()["steps"][0]
    assert step["runtime_status"] == "completed"
    report = session.session_report()
    assert report["sandbox_execution_is_not_discovery"] is True
    assert report["discovery_claim"] is False
    assert any(item.get("honesty_badge") == "generated_sandbox_run" for item in report["steps"])


def test_budget_exhausted_refuses_enqueue(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-pol00005",
        prompt="budget",
        domains=["physics"],
    )
    grant = _invent_grant("run-pol00005", budget=1)
    save_execution_grant(tmp_path, grant)
    session = ExperimentSession.create(
        workspace_root=tmp_path,
        run_id="run-pol00005",
        grant=grant,
        plan=proposal["lab_plan"],
        invent_and_run_enabled=True,
    )
                                                   
    session._record["budget_remaining"] = 0
    session.run(workspace_root=tmp_path, max_steps=1)
                          
    if session.status == "awaiting_human":
        session.approve_current_step()
        session.run(workspace_root=tmp_path, max_steps=1)
    step = session.as_dict()["steps"][0]
    assert step["result"]["honesty_badge"] == "policy_refused" or session.status == "failed"
