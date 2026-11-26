"""L3 gate closed by default; generated-code refused on L1/L2."""

from __future__ import annotations

from contracts.experiment_runner import ExperimentExecutionRequest
from contracts.feature_flags import UniversalEngineFlags
from execution.l3_gate import evaluate_l3_gate
from execution.l3_runner import AuthorizedL3ExperimentRunner, assert_l1_l2_refuse_generated_code


def test_l3_gate_closed_without_flag_owner_or_container_isolation() -> None:
    gate = evaluate_l3_gate(
        UniversalEngineFlags(l3_isolated_execution_enabled=False),
        {},
        container_isolation_accepted=False,
    )
    assert gate.allowed is False
    codes = {b["code"] for b in gate.blockers}
    assert "l3_flag_disabled" in codes
    assert "d85_not_accepted" in codes
    assert "container_isolation_not_accepted" in codes


def test_l3_gate_opens_with_container_isolation_d85_and_flag() -> None:
    gate = evaluate_l3_gate(
        UniversalEngineFlags(l3_isolated_execution_enabled=True),
        {"D85-01": {"status": "approved"}},
        container_isolation_accepted=True,
    )
    assert gate.allowed is True
    assert gate.blockers == []


def test_generated_code_refused_outside_l3() -> None:
    denial = assert_l1_l2_refuse_generated_code("generated_code")
    assert denial is not None
    assert denial["code"] == "generated_code_requires_l3"


def test_l3_runner_blocks_without_gate() -> None:
    runner = AuthorizedL3ExperimentRunner(require_gate=True, container_isolation_accepted=False)
    result = runner.execute(
        ExperimentExecutionRequest(
            run_id="t",
            execution_class="generated_code",
            execution_level="L3",
            experiment_budget=1,
            execution_authorized=True,
            specification={"code": "print(1)"},
        )
    )
    assert result.blocked is True
    assert result.executed is False
