""": Authorized L1 experiment execution — gate off blocks, gate on runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contracts.experiment_runner import BlockedExperimentRunner, ExperimentExecutionRequest
from contracts.feature_flags import UniversalEngineFlags, load_flags_sidecar
from execution.demo_specs import constant_acceleration_l1_specification
from execution.gate import evaluate_l1_gate, resolve_l1_gate
from execution.l1_runner import AuthorizedL1ExperimentRunner, run_l1_experiment
from agents.exp_lifecycle import run_experiment_lifecycle
from agents.exp_readiness import (
    BLOCKED_EXECUTION_POLICY,
    READY_FOR_AUTHORIZED_EXECUTION,
    READY_FOR_REVIEW,
    assess_experiment_readiness,
)
from tests.agents.execution_authorization import execution_grant


def _accepted_owner() -> dict:
    return {"D57-02": {"status": "accepted"}}


def _open_flags(*, budget: int = 1) -> UniversalEngineFlags:
    return UniversalEngineFlags(
        l1_experiment_execution_enabled=True,
        max_experiment_budget=budget,
    )


def test_gate_open_by_default_after_owner_approval() -> None:
    """D57-02 approval + product defaults open L1 (L2+/secure still denied)."""
    gate = evaluate_l1_gate()
    assert gate.allowed is True
    assert gate.budget >= 1


def test_gate_requires_both_flag_and_owner_acceptance() -> None:
                                                                                                
    assert evaluate_l1_gate(_open_flags(), {}).allowed is False
    closed = UniversalEngineFlags(l1_experiment_execution_enabled=False, max_experiment_budget=0)
    assert evaluate_l1_gate(closed, _accepted_owner()).allowed is False
    open_gate = evaluate_l1_gate(_open_flags(budget=2), _accepted_owner())
    assert open_gate.allowed is True
    assert open_gate.budget == 2


def test_resolve_l1_gate_from_workspace_sidecar(tmp_path: Path) -> None:
    (tmp_path / "arc-universal-engine.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "universal_engine_flags",
                "l1_experiment_execution_enabled": True,
                "max_experiment_budget": 3,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "arc-owner-decisions.json").write_text(json.dumps(_accepted_owner()), encoding="utf-8")
    flags = load_flags_sidecar(tmp_path)
    assert flags.l1_experiment_execution_enabled is True
    gate = resolve_l1_gate(tmp_path)
    assert gate.allowed is True
    assert gate.budget == 3


def test_readiness_stays_review_when_l1_gate_closed() -> None:
    spec = constant_acceleration_l1_specification()
    assessment = assess_experiment_readiness(
        spec,
        experiment_budget=1,
        execution_authorized=True,
        l1_live_execution_allowed=False,
    )
    assert assessment["state"] == READY_FOR_REVIEW
    assert assessment["allows_execution"] is False
    assert any(item["code"] == BLOCKED_EXECUTION_POLICY for item in assessment["blockers"])


def test_readiness_authorized_when_l1_gate_open() -> None:
    spec = constant_acceleration_l1_specification()
    assessment = assess_experiment_readiness(
        spec,
        experiment_budget=1,
        execution_authorized=True,
        l1_live_execution_allowed=True,
    )
    assert assessment["state"] == READY_FOR_AUTHORIZED_EXECUTION
    assert assessment["allows_execution"] is True


def test_blocked_runner_still_refuses_even_with_budget() -> None:
    result = BlockedExperimentRunner().execute(
        ExperimentExecutionRequest(
            specification=constant_acceleration_l1_specification(),
            experiment_budget=5,
            execution_authorized=True,
        )
    )
    assert result.executed is False
    assert any(item["code"] == "runner_not_enabled" for item in result.blockers)


def test_l1_runner_gate_off_honest_block(tmp_path: Path) -> None:
    grant = execution_grant("l1-physics", "run-l1off0001", "computation", root=tmp_path)
    closed = evaluate_l1_gate(
        UniversalEngineFlags(l1_experiment_execution_enabled=False, max_experiment_budget=0),
        {},
    )
    assert closed.allowed is False
    result = run_l1_experiment(
        specification=constant_acceleration_l1_specification(),
        experiment_budget=1,
        execution_authorized=True,
        authorizer=grant["execution_authorizer"],
        journal=grant["authorization_journal"],
        explicit=grant["explicit_authorization"],
        question="l1-physics",
        run_id="run-l1off0001",
        require_gate=True,
        gate=closed,
    )
    assert result.executed is False
    assert result.blocked is True
    assert result.execution_record is not None
    assert result.execution_record["executed"] is False
    codes = {item["code"] for item in result.blockers}
    assert "l1_flag_disabled" in codes or "d57_02_not_accepted" in codes or "budget_zero" in codes


def test_l1_runner_denies_non_l1_classes(tmp_path: Path) -> None:
    grant = execution_grant("l1-deny", None, "computation", root=tmp_path)
    runner = AuthorizedL1ExperimentRunner(
        authorizer=grant["execution_authorizer"],
        journal=grant["authorization_journal"],
        explicit=grant["explicit_authorization"],
        question="l1-deny",
        gate=evaluate_l1_gate(_open_flags(), _accepted_owner()),
        require_gate=True,
    )
    for execution_class in ("generated_code", "container", "secure_execution", "supervised_worker", "l2_local"):
        result = runner.execute(
            ExperimentExecutionRequest(
                specification=constant_acceleration_l1_specification(),
                execution_class=execution_class,
                experiment_budget=1,
                execution_authorized=True,
            )
        )
        assert result.executed is False
        assert any(item["code"] in {"execution_class_denied", "execution_class_unsupported"} for item in result.blockers)


def test_l1_runner_e2e_physics_changes_evaluation_artifacts(tmp_path: Path) -> None:
    question = "Does constant acceleration match closed-form kinematics?"
    grant = execution_grant(question, "run-l1on0001", "computation", root=tmp_path)
    gate = evaluate_l1_gate(_open_flags(budget=1), _accepted_owner())
    assert gate.allowed is True
    spec = constant_acceleration_l1_specification()

    result = run_l1_experiment(
        specification=spec,
        experiment_budget=1,
        execution_authorized=True,
        authorizer=grant["execution_authorizer"],
        journal=grant["authorization_journal"],
        explicit=grant["explicit_authorization"],
        question=question,
        run_id="run-l1on0001",
        gate=gate,
        require_gate=True,
    )
    assert result.executed is True
    assert result.blocked is False
    assert result.status == "completed"
    record = result.execution_record
    assert record is not None
    assert record["executed"] is True
    assert record["budget_consumed"] == 1
    assert record["execution_class"] == "in_process_registered"
    assert record["computation"]["operation"] == "simulate_constant_acceleration"
    assert record["computation"]["status"] == "completed"
    assert record["execution_record_fingerprint"]
    assert record["gate"]["allowed"] is True

    # Lifecycle path: design readiness stays blocked by default; L1 specs execute when gated.
    bundle = run_experiment_lifecycle(
        question=question,
        run_id="run-l1on0001",
        experiment_budget=1,
        execution_authorized=True,
        l1_live_execution_allowed=True,
        l1_runner=AuthorizedL1ExperimentRunner(
            authorizer=grant["execution_authorizer"],
            journal=grant["authorization_journal"],
            explicit=grant["explicit_authorization"],
            question=question,
            gate=gate,
            require_gate=True,
        ),
        l1_specifications=[spec],
    )
    assert bundle["allows_execution"] is True
    assert bundle["execution_dispatcher_invoked"] is True
    assert bundle["executed"] is True
    assert bundle["budget_consumed"] == 1
    assert len(bundle["execution_records"]) == 1
    assert any(item.get("label") == "evaluated_l1_execution" for item in bundle["evaluations"])
    executed_manifests = [m for m in bundle["reproducibility_manifests"] if m.get("executed")]
    assert executed_manifests
    assert executed_manifests[0]["execution_record_fingerprint"]
    assert "stop_l1_execution_completed" in bundle["stop_conditions"]["reasons"]
    assert bundle["discovery_claim"] is False


def test_lifecycle_default_path_still_blocks_execution() -> None:
    bundle = run_experiment_lifecycle(
        question="blocked by default",
        experiment_budget=0,
        execution_authorized=False,
    )
    assert bundle["executed"] is False
    assert bundle["allows_execution"] is False
    assert bundle["execution_dispatcher_invoked"] is False
    assert "stop_budget_zero" in bundle["stop_conditions"]["reasons"]
    assert "stop_execution_class_unsupported" in bundle["stop_conditions"]["reasons"]
