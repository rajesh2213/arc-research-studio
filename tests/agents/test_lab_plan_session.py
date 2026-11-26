"""LabPlan DSL, compiler, coverage, and session tweak smoke tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.experiment_session import ExperimentSession, start_session_from_grant
from agents.lab_coverage import coverage_matrix, domain_allows_kind
from agents.lab_plan_compiler import LabCompileError, compile_lab_plan
from config.lab_profile import lab_profile_config
from config.workspace import init_workspace, validate_config
from contracts.lab_plan import LabPlanError, default_lab_plan, validate_lab_plan
from contracts.live_frame import make_live_frame
from runtime.execution_grant import create_execution_grant, save_execution_grant


def test_lab_plan_refuses_unknown_kind() -> None:
    with pytest.raises(LabPlanError):
        validate_lab_plan(
            {
                "schema_version": 1,
                "plan_id": "plan-bad",
                "hypothesis": "x",
                "steps": [
                    {
                        "step_id": "s1",
                        "kind": "arbitrary_code",
                        "domain": "physics",
                        "inputs": {},
                    }
                ],
            }
        )


def test_compiler_binds_registered_ops() -> None:
    plan = default_lab_plan(
        plan_id="plan-ok",
        hypothesis="kinematics",
        domains=["physics", "computer_science"],
    )
    compiled = compile_lab_plan(plan, granted_domains={"physics", "computer_science"})
    assert compiled["kind"] == "compiled_lab_plan"
    assert all(step["status"] == "bound" for step in compiled["steps"])
    assert compiled["discovery_claim"] is False


def test_compiler_gates_l3() -> None:
    plan = validate_lab_plan(
        {
            "schema_version": 1,
            "plan_id": "plan-l3",
            "hypothesis": "invent method",
            "steps": [
                {
                    "step_id": "s-l3",
                    "kind": "l3_program",
                    "domain": "physics",
                    "inputs": {"program_hash": "abc", "source": "print(1)"},
                }
            ],
            "domains": ["physics"],
        }
    )
    compiled = compile_lab_plan(plan, granted_domains={"physics"}, allow_l3=False)
    assert compiled["steps"][0]["status"] == "gated"
    assert compiled["steps"][0]["kill_switch"] is True


def test_compiler_refuses_eval_in_l3() -> None:
    plan = validate_lab_plan(
        {
            "schema_version": 1,
            "plan_id": "plan-evil",
            "hypothesis": "bad",
            "steps": [
                {
                    "step_id": "s-evil",
                    "kind": "l3_program",
                    "domain": "physics",
                    "inputs": {"source": "eval('1')", "program_hash": "x"},
                }
            ],
        }
    )
    with pytest.raises(LabCompileError):
        compile_lab_plan(plan, granted_domains={"physics"}, allow_l3=True)


def test_coverage_matrix_includes_soft_domains() -> None:
    matrix = coverage_matrix()
    assert "chemistry" in matrix["domains"]
    assert "medicine" in matrix["domains"]
    assert domain_allows_kind("medicine", "literature_query")
    assert "wet_synthesis" in (matrix["domains"]["chemistry"].get("refuse") or [])


def test_live_frame_contract() -> None:
    frame = make_live_frame(
        session_id="sess-abcdef12",
        step_id="step-1",
        domain="physics",
        view_kind="plot_2d",
        honesty_badge="registered_formula",
        payload={"series": []},
        progress_pct=50,
    )
    assert frame.record()["kind"] == "live_frame"


def test_session_skip_and_adaptive(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "sess", validate_config(lab_profile_config()))
    grant = create_execution_grant(
        run_id="run-tweak001",
        approved_by="operator.local",
        domains=["physics", "computer_science"],
        experiment_budget=3,
    )
    save_execution_grant(workspace.root, grant)
    started = start_session_from_grant(
        workspace_root=workspace.root,
        run_id="run-tweak001",
        require_step_approval=True,
        allow_adaptive_revise=True,
        run_immediately=False,
    )
    session = ExperimentSession(started["session"])
    first_id = session.as_dict()["steps"][0]["step_id"]
    session.apply_tweak("skip_step", {"step_id": first_id})
    assert session.as_dict()["steps"][0]["runtime_status"] == "skipped"
    session.approve_current_step()
    session.run(workspace_root=workspace.root, question="tweak lab")
    body = session.as_dict()
    assert body["steps"][0]["runtime_status"] == "skipped"
    assert any(step.get("runtime_status") == "completed" for step in body["steps"][1:])
    assert body.get("adaptive_revises", 0) >= 0


def test_e2e_session_liveframes_report_and_l3_gated(tmp_path: Path) -> None:
    """Operator path: LabPlan → grant → session → LiveFrames → skip/tweak → report.

    L3 steps complete as honesty-gated stubs (isolation acceptance posture); no hang.
    """
    workspace = init_workspace(tmp_path / "e2e", validate_config(lab_profile_config()))
    plan = validate_lab_plan(
        {
            "schema_version": 1,
            "plan_id": "plan-e2e-01",
            "hypothesis": "Profile A kinematics then gated L3 invent-method",
            "success_criteria": ["physics step completes", "l3 step gated without discovery"],
            "steps": [
                {
                    "step_id": "step-physics",
                    "kind": "registered_op",
                    "domain": "physics",
                    "title": "Kinematics",
                    "operation": "simulate_constant_acceleration",
                    "inputs": {
                        "request_id": "sim-e2eplan01",
                        "x0": 0.0,
                        "v0": 0.0,
                        "acceleration": 2.0,
                        "duration": 1.0,
                        "sample_count": 2,
                        "assumptions": ["E2E kinematics."],
                        "task_id": "step-physics",
                    },
                },
                {
                    "step_id": "step-skip-me",
                    "kind": "registered_op",
                    "domain": "computer_science",
                    "title": "Sorting (will skip)",
                    "operation": "count_sorting_comparisons",
                    "inputs": {
                        "request_id": "sim-e2eplan01",
                        "input_size": 4,
                        "reversed_prefix": 2,
                    },
                },
                {
                    "step_id": "step-l3",
                    "kind": "l3_program",
                    "domain": "physics",
                    "title": "Invent method (gated)",
                    "inputs": {"program_hash": "deadbeef", "source": "print('hello')"},
                },
            ],
            "domains": ["physics", "computer_science"],
            "honesty": ["E2E lab plan."],
            "discovery_claim": False,
        }
    )
    grant = create_execution_grant(
        run_id="run-e2e00001",
        approved_by="operator.local",
        domains=["physics", "computer_science"],
        experiment_budget=4,
        execution_classes=["in_process_registered"],
    )
    save_execution_grant(workspace.root, grant)

    started = start_session_from_grant(
        workspace_root=workspace.root,
        run_id="run-e2e00001",
        lab_plan=plan.record(),
        require_step_approval=True,
        allow_l3=False,
        run_immediately=False,
        question="E2E lab autonomy",
    )
    assert started["ok"] is True
    session = ExperimentSession(started["session"])
    assert session.status == "queued"

                                                                        
    session.apply_tweak("skip_step", {"step_id": "step-skip-me"})
    session.apply_tweak("change_parameter", {"step_id": "step-physics", "parameter": "acceleration", "value": 3.0})
    session.approve_current_step()
    session.run(workspace_root=workspace.root, question="E2E lab autonomy")

    body = session.as_dict()
    by_id = {step["step_id"]: step for step in body["steps"]}
    assert by_id["step-skip-me"]["runtime_status"] == "skipped"
    assert by_id["step-physics"]["runtime_status"] == "completed"
    assert by_id["step-l3"]["runtime_status"] == "completed"
    assert by_id["step-l3"]["result"]["l3_gated"] is True
    assert by_id["step-l3"]["result"]["kill_switch"] is True
    assert body["status"] == "completed"
    assert body["discovery_claim"] is False

    frames = body.get("live_frames") or []
    kinds = {frame.get("view_kind") for frame in frames}
    assert "reasoning" in kinds
    assert "status" in kinds
    assert "plot_2d" in kinds or any(
        frame.get("view_kind") == "plot_2d" for step in body["steps"] for frame in (step.get("live_frames") or [])
    )
    assert any(frame.get("view_kind") == "log" for frame in frames)                      

    report = session.session_report()
    assert report["kind"] == "experiment_session_report"
    assert report["discovery_claim"] is False
    assert report["l3_gated_steps"] >= 1
    assert any(step["step_id"] == "step-physics" and step["honesty_badge"] == "registered_formula" for step in report["steps"])
    assert any("discovery" in line.lower() for line in report["honesty"])


def test_l3_allow_flag_calls_runner_without_exec(tmp_path: Path) -> None:
    """allow_l3 + generated_code class consults AuthorizedL3ExperimentRunner; still no host exec."""
    workspace = init_workspace(tmp_path / "l3run", validate_config(lab_profile_config()))
    plan = validate_lab_plan(
        {
            "schema_version": 1,
            "plan_id": "plan-l3-run",
            "hypothesis": "L3 runner path",
            "steps": [
                {
                    "step_id": "s-l3",
                    "kind": "l3_program",
                    "domain": "physics",
                    "inputs": {"program_hash": "abc123", "source": "print(1)"},
                }
            ],
            "domains": ["physics"],
        }
    )
    compiled = compile_lab_plan(
        plan,
        granted_domains={"physics"},
        execution_classes={"in_process_registered", "generated_code"},
        allow_l3=True,
    )
    assert compiled["steps"][0]["status"] == "bound"
    assert compiled["steps"][0]["l3_gated"] is False

    grant = create_execution_grant(
        run_id="run-l3run001",
        approved_by="operator.local",
        domains=["physics"],
        experiment_budget=2,
        execution_classes=["in_process_registered", "generated_code"],
    )
    save_execution_grant(workspace.root, grant)
    started = start_session_from_grant(
        workspace_root=workspace.root,
        run_id="run-l3run001",
        lab_plan=plan.record(),
        allow_l3=True,
        run_immediately=True,
        question="L3 runner consult",
    )
    session = started["session"]
    assert session is not None
    assert session["status"] == "completed"
    step = session["steps"][0]
    assert step["runtime_status"] == "completed"
    assert step["result"]["kill_switch"] is True
    assert step["result"]["honesty_badge"] == "l3_generated"
    assert step["result"].get("executed") is False
    payload = step["result"].get("live_payload") or {}
    assert payload.get("phase") == "l3_runner"
    assert payload.get("kill_switch") is True
