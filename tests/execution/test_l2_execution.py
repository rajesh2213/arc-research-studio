""": Authorized L2 local scientific execution."""

from __future__ import annotations

from contracts.feature_flags import UniversalEngineFlags
from execution.demo_specs import constant_acceleration_l2_specification
from execution.l2_gate import evaluate_l2_gate
from execution.l2_runner import run_l2_experiment
from tests.agents.execution_authorization import execution_grant


def _accepted_owner() -> dict:
    return {"D81-02": {"status": "approved"}}


def _open_flags(*, budget: int = 1) -> UniversalEngineFlags:
    return UniversalEngineFlags(
        l2_local_scientific_execution_enabled=True,
        max_experiment_budget=budget,
    )


def test_l2_gate_open_by_default_after_d81() -> None:
    gate = evaluate_l2_gate()
    assert gate.allowed is True
    assert gate.budget >= 1


def test_l2_gate_requires_flag_and_owner() -> None:
    assert evaluate_l2_gate(_open_flags(), {}).allowed is False
    closed = UniversalEngineFlags(l2_local_scientific_execution_enabled=False, max_experiment_budget=0)
    assert evaluate_l2_gate(closed, _accepted_owner()).allowed is False
    open_gate = evaluate_l2_gate(_open_flags(budget=2), _accepted_owner())
    assert open_gate.allowed is True
    assert open_gate.budget == 2


def test_l2_runner_denies_secure_and_generated(tmp_path) -> None:
    from contracts.experiment_runner import ExperimentExecutionRequest
    from execution.l2_runner import AuthorizedL2ExperimentRunner

    grant = execution_grant("l2-deny", None, "computation", root=tmp_path)
    runner = AuthorizedL2ExperimentRunner(
        authorizer=grant["execution_authorizer"],
        journal=grant["authorization_journal"],
        explicit=grant["explicit_authorization"],
        question="l2-deny",
        gate=evaluate_l2_gate(_open_flags(), _accepted_owner()),
        require_gate=True,
    )
    for execution_class in ("generated_code", "container", "secure_execution", "l3_isolated"):
        result = runner.execute(
            ExperimentExecutionRequest(
                specification=constant_acceleration_l2_specification(),
                execution_class=execution_class,
                execution_level="L2",
                experiment_budget=1,
                execution_authorized=True,
            )
        )
        assert result.executed is False
        assert any(item["code"] in {"execution_class_denied", "execution_class_unsupported"} for item in result.blockers)


def test_l2_runner_e2e_physics(tmp_path) -> None:
    question = "L2 constant acceleration denser sampling"
    grant = execution_grant(question, "run-l2on0001", "computation", root=tmp_path)
    gate = evaluate_l2_gate(_open_flags(budget=1), _accepted_owner())
    result = run_l2_experiment(
        specification=constant_acceleration_l2_specification(sample_count=200),
        experiment_budget=1,
        execution_authorized=True,
        authorizer=grant["execution_authorizer"],
        journal=grant["authorization_journal"],
        explicit=grant["explicit_authorization"],
        question=question,
        run_id="run-l2on0001",
        gate=gate,
        require_gate=True,
    )
    assert result.executed is True
    assert result.blocked is False
    assert result.execution_record is not None
    assert result.execution_record["execution_level"] == "L2"
    assert result.execution_record["discovery_claim"] is False
    assert result.execution_record["provenance"]["resource_limits"]["generated_code"] is False


def test_l2_sample_cap_blocks_oversized() -> None:
    from contracts.experiment_runner import ExperimentExecutionRequest
    from execution.l2_runner import AuthorizedL2ExperimentRunner

    gate = evaluate_l2_gate(_open_flags(), _accepted_owner())
    runner = AuthorizedL2ExperimentRunner(gate=gate, require_gate=True)
    spec = constant_acceleration_l2_specification(sample_count=50_000)
    result = runner.execute(
        ExperimentExecutionRequest(
            specification=spec,
            execution_class="l2_local",
            execution_level="L2",
            experiment_budget=1,
            execution_authorized=True,
        )
    )
    assert result.executed is False
    assert any(item["code"] == "sample_count_cap" for item in result.blockers)
