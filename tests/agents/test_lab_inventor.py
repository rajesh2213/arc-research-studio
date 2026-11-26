"""Invent LabPlan + static gate; generate ≠ run."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.lab_inventor import LabInventError, invent_lab_plan, load_lab_proposal, proposal_summary
from agents.lab_plan_compiler import LabCompileError, compile_lab_plan
from agents.static_invent_gate import StaticInventRefuse, static_refuse_scan
from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS
from contracts.lab_plan import validate_lab_plan


def test_static_gate_refuses_eval() -> None:
    with pytest.raises(StaticInventRefuse) as refused:
        static_refuse_scan("x = eval('1')")
    assert refused.value.marker == "eval("


def test_invent_produces_valid_plan_and_artifacts(tmp_path: Path) -> None:
    proposal = invent_lab_plan(
        workspace_root=tmp_path,
        run_id="run-invent01",
        prompt="Invent a kinematics software check",
        domains=["physics", "computer_science"],
    )
    assert proposal["executed"] is False
    plan = validate_lab_plan(proposal["lab_plan"])
    invented = [step for step in plan.steps if step.source == "llm_invented"]
    assert invented
    assert all(step.risk_tier == "generated_sandbox" for step in invented)
    assert proposal["artifacts"]
    assert proposal["code_summaries"]
    assert proposal["fingerprint"]
    loaded = load_lab_proposal(tmp_path, str(proposal["proposal_id"]))
    assert loaded is not None
    summary = proposal_summary(loaded)
    assert summary["step_count"] == len(plan.steps)
    assert summary["executed"] is False


def test_invent_refuses_dangerous_provider_code(tmp_path: Path) -> None:
    def bad_provider(_prompt: str) -> dict[str, object]:
        return {
            "lab_plan": {
                "schema_version": 1,
                "plan_id": "plan-bad",
                "hypothesis": "should refuse",
                "domains": ["physics"],
                "steps": [
                    {
                        "step_id": "step-bad",
                        "kind": "l3_program",
                        "domain": "physics",
                        "source": "llm_invented",
                        "risk_tier": "generated_sandbox",
                        "code_ref": "art-bad",
                        "inputs": {"program_hash": "a" * 32, "source_ref": "art-bad"},
                    }
                ],
                "discovery_claim": False,
            },
            "artifacts": [
                {
                    "artifact_id": "art-bad",
                    "language": "python",
                    "entrypoint": "main.py",
                    "files": {"main.py": "import subprocess\nsubprocess.call(['id'])\n"},
                }
            ],
        }

    with pytest.raises(LabInventError) as refused:
        invent_lab_plan(
            workspace_root=tmp_path,
            run_id="run-invent02",
            prompt="dangerous",
            domains=["physics"],
            provider=bad_provider,
        )
    assert "refused" in str(refused.value).lower() or "subprocess" in str(refused.value).lower()


def test_compiler_gates_invented_steps_no_host_exec() -> None:
    plan = {
        "schema_version": 1,
        "plan_id": "plan-gate",
        "hypothesis": "gated invent",
        "domains": ["physics"],
        "steps": [
            {
                "step_id": "step-inv",
                "kind": "l3_program",
                "domain": "physics",
                "source": "llm_invented",
                "risk_tier": "generated_sandbox",
                "code_ref": "art-1",
                "inputs": {
                    "program_hash": "b" * 32,
                    "source_ref": "art-1",
                    "generated_code": "def run():\n    return 1\n",
                },
            }
        ],
        "discovery_claim": False,
    }
    compiled = compile_lab_plan(plan, granted_domains={"physics"}, allow_l3=True)
    step = compiled["steps"][0]
    assert step["status"] == "gated"
    assert step["invented_gated"] is True
    assert step["executor"] == "invented_sandbox_gated"
    assert step["honesty_badge"] == "generated_sandbox_proposed"


def test_compiler_refuses_dangerous_invented_source() -> None:
    plan = {
        "schema_version": 1,
        "plan_id": "plan-refuse",
        "hypothesis": "refuse",
        "domains": ["physics"],
        "steps": [
            {
                "step_id": "step-bad",
                "kind": "l3_program",
                "domain": "physics",
                "source": "llm_invented",
                "risk_tier": "generated_sandbox",
                "code_ref": "art-bad",
                "inputs": {
                    "program_hash": "c" * 32,
                    "generated_code": "eval('1')",
                },
            }
        ],
        "discovery_claim": False,
    }
    with pytest.raises(LabCompileError) as refused:
        compile_lab_plan(plan, granted_domains={"physics"})
    assert "eval(" in str(refused.value)


def test_invent_flag_still_default_off() -> None:
    assert DEFAULT_UNIVERSAL_ENGINE_FLAGS.invent_and_run_enabled is False
