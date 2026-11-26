"""Deterministic tests for the C1 mathematical subset."""

from __future__ import annotations

from pathlib import Path

from agents.research_refinement import RefinementPolicy
from agents.research_task_planner import partial_task_plan
from science.expressions import parse_expression
from science.integration import attach_computation
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation
from science.schemas import ComputationResult
from science.verify import verify_mathematics
from tools.registry import TOOLS_REGISTRY

_QUESTION = "Compare LoRA and QLoRA"


def _var(name: str, dimension: str, **extra: object) -> dict[str, object]:
    payload: dict[str, object] = {"name": name, "dimension": dimension}
    payload.update(extra)
    return payload


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "request_id": "calc-00000001",
        "expression": "1 + 2",
        "operations": ["simplify"],
        "variables": [],
    }
    payload.update(overrides)
    if "equation" in overrides:
        payload.pop("expression", None)
    return payload


def test_parser_respects_precedence_and_supported_functions() -> None:
    assert parse_expression("2 + 3 * 4") is not None
    value = verify_mathematics(_request(expression="2 + 3 * 4", operations=["numeric"]))
    assert value.numeric["samples"][0]["left"] == 14
    grouped = verify_mathematics(_request(expression="(2 + 3) * 4", operations=["numeric"]))
    assert grouped.numeric["samples"][0]["left"] == 20
    power = verify_mathematics(_request(expression="2 ^ 3 ^ 2", operations=["numeric"]))
    assert power.numeric["samples"][0]["left"] == 512
    division = verify_mathematics(_request(expression="8 / 4 / 2", operations=["numeric"]))
    assert division.numeric["samples"][0]["left"] == 1
    negative = verify_mathematics(_request(expression="-2 ^ 2", operations=["numeric"]))
    assert negative.numeric["samples"][0]["left"] == -4
    simplified = verify_mathematics(
        _request(
            expression="(x + 1) + 2",
            operations=["simplify"],
            variables=[_var("x", "dimensionless")],
        )
    )
    assert simplified.symbolic["simplified"] == "x + 3"
    assert simplified.executed is True


def test_malformed_unknown_and_oversized_inputs_are_rejected() -> None:
    malformed = verify_mathematics(_request(expression="2 +"))
    assert malformed.executed is False
    assert malformed.errors[0]["code"] == "malformed"
    unknown_function = verify_mathematics(
        _request(expression="tan(x)", variables=[_var("x", "dimensionless")])
    )
    assert unknown_function.errors[0]["code"] == "unknown_function"
    unknown_symbol = verify_mathematics(
        _request(expression="x + y", variables=[_var("x", "dimensionless")])
    )
    assert unknown_symbol.errors[0]["code"] == "unknown_symbol"
    oversized = verify_mathematics(_request(expression="1 + " * 200))
    assert oversized.errors[0]["code"] == "oversized"
    long_name = verify_mathematics(_request(expression="a" * 33))
    assert long_name.errors[0]["code"] == "oversized"
    assert verify_mathematics(_request(expression="1 / 0")).errors[0]["code"] == "division_by_zero"
    for result in (malformed, unknown_function, unknown_symbol, oversized):
        assert result.executed is False
        assert result.numeric is None


def test_dimensions_propagate_and_reject_incompatible_operations() -> None:
    product = verify_mathematics(
        _request(
            equation="v * t = d",
            operations=["equivalence"],
            variables=[_var("v", "velocity"), _var("t", "time"), _var("d", "length")],
        )
    )
    assert product.dimensional["valid"] is True
    assert product.dimensional["dimension"]["L"] == "1"
    assert product.dimensional["dimension"]["T"] == "0"
    assert "multiply" in product.checks and "equation" in product.checks

    added = verify_mathematics(
        _request(
            equation="F = m * a",
            operations=["equivalence"],
            variables=[_var("F", "force"), _var("m", "mass"), _var("a", "acceleration")],
        )
    )
    assert added.dimensional["valid"] is True
    assert added.dimensional["left_dimension"] == added.dimensional["right_dimension"]

    incompatible = verify_mathematics(
        _request(
            equation="m + t = m",
            operations=["equivalence"],
            variables=[_var("m", "mass"), _var("t", "time")],
        )
    )
    assert incompatible.executed is True
    assert incompatible.status == "failed"
    assert incompatible.dimensional["valid"] is False
    assert incompatible.errors[0]["code"] == "incompatible_dimensions"
    assert incompatible.symbolic is None

    momentum = verify_mathematics(
        _request(
            equation="E = m * v",
            operations=["equivalence"],
            variables=[_var("E", "energy"), _var("m", "mass"), _var("v", "velocity")],
        )
    )
    assert momentum.dimensional["valid"] is False

    rooted = verify_mathematics(
        _request(expression="sqrt(x)", operations=["simplify"], variables=[_var("x", "length")])
    )
    assert rooted.dimensional["dimension"]["L"] == "1/2"
    squared = verify_mathematics(
        _request(expression="x ^ 2", operations=["simplify"], variables=[_var("x", "length")])
    )
    assert squared.dimensional["dimension"]["L"] == "2"
    matched = verify_mathematics(
        _request(
            equation="d = d",
            operations=["equivalence"],
            variables=[_var("d", "length", unit="m")],
        )
    )
    assert matched.dimensional["valid"] is True
    mismatched = verify_mathematics(
        _request(expression="t", operations=["simplify"], variables=[_var("t", "time", unit="m")])
    )
    assert mismatched.executed is False
    assert mismatched.errors[0]["code"] == "malformed"
    variable_power = verify_mathematics(
        _request(
            expression="x ^ y",
            operations=["simplify"],
            variables=[_var("x", "length"), _var("y", "dimensionless")],
        )
    )
    assert variable_power.errors[0]["code"] == "invalid_power"


def test_functions_require_dimensionless_arguments_when_their_rules_say_so() -> None:
    rejected = verify_mathematics(
        _request(expression="sin(x)", operations=["simplify"], variables=[_var("x", "length")])
    )
    assert rejected.dimensional["valid"] is False
    assert rejected.errors[0]["code"] == "dimensionless_function"
    accepted = verify_mathematics(
        _request(
            equation="sin(theta) = theta",
            operations=["equivalence"],
            variables=[_var("theta", "dimensionless")],
        )
    )
    assert accepted.dimensional["valid"] is True
    assert "sin" in accepted.checks
    logarithm = verify_mathematics(_request(expression="log(-1)"))
    assert logarithm.errors[0]["code"] == "invalid_domain"


def test_symbolic_outcomes_stay_distinct_from_sampled_checks() -> None:
    proven = verify_mathematics(
        _request(
            equation="(x + 1) + 2 = x + 3",
            operations=["equivalence"],
            variables=[_var("x", "dimensionless")],
        )
    )
    assert proven.symbolic["equivalence"] == "proven"
    assert proven.symbolic["difference"] == "0"
    distributed = verify_mathematics(
        _request(
            equation="2 * (x + 1) = 2 * x + 2",
            operations=["equivalence"],
            variables=[_var("x", "dimensionless")],
        )
    )
    assert distributed.symbolic["equivalence"] == "proven"

    disproven = verify_mathematics(
        _request(
            equation="x + 1 = x",
            operations=["equivalence", "numeric"],
            variables=[_var("x", "dimensionless", value=0)],
        )
    )
    assert disproven.symbolic["equivalence"] == "disproven"
    assert disproven.symbolic["counterexample"] == {"x": 0.0}
    assert disproven.numeric["outcome"] == "sampled_inconsistent"
    assert disproven.numeric["proves_identity"] is False

    unknown = verify_mathematics(
        _request(
            equation="sin(a) = a",
            operations=["equivalence"],
            variables=[_var("a", "dimensionless")],
        )
    )
    assert unknown.symbolic["equivalence"] == "unknown"
    assert unknown.symbolic["counterexample"] is None

    close = verify_mathematics(
        _request(
            equation="x = x + 0.000000000001",
            operations=["equivalence", "numeric"],
            variables=[_var("x", "dimensionless", value=1)],
            absolute_tolerance=1e-9,
            relative_tolerance=0,
        )
    )
    assert close.symbolic["equivalence"] == "unknown"
    assert close.numeric["outcome"] == "sampled_consistent"
    assert close.numeric["proves_identity"] is False
    assert _SCIENTIFIC in close.warnings
    assert _NUMERIC in close.warnings


def test_numeric_records_tolerances_and_rejected_samples() -> None:
    first = verify_mathematics(
        _request(
            equation="1 / x = 1 / x",
            operations=["numeric", "equivalence"],
            variables=[_var("x", "dimensionless", lower=-1, upper=1)],
            sample_count=3,
        )
    )
    second = verify_mathematics(
        _request(
            equation="1 / x = 1 / x",
            operations=["numeric", "equivalence"],
            variables=[_var("x", "dimensionless", lower=-1, upper=1)],
            sample_count=3,
        )
    )
    assert first.numeric["samples"] == second.numeric["samples"]
    assert [item["inputs"]["x"] for item in first.numeric["samples"]] == [-1.0, 0.0, 1.0]
    assert first.numeric["accepted_samples"] == 2
    assert first.numeric["rejected_samples"] == 1
    assert first.numeric["samples"][1]["reason"] == "division_by_zero"
    assert first.numeric["outcome"] == "sampled_consistent"
    assert first.numeric["proves_identity"] is False
    assert first.symbolic["equivalence"] == "proven"
    assert first.numeric["absolute_tolerance"] == 1e-9

    overflow = verify_mathematics(
        _request(
            expression="exp(x)",
            operations=["numeric"],
            variables=[_var("x", "dimensionless", lower=0, upper=800)],
            sample_count=2,
        )
    )
    assert overflow.numeric["rejected_samples"] == 1
    assert overflow.numeric["samples"][1]["reason"] == "non_finite"
    assert overflow.numeric["accepted_samples"] == 1


def test_results_round_trip_and_unsupported_requests_do_not_execute() -> None:
    result = verify_mathematics(
        _request(
            question="Check one identity.",
            task_id="step-verify",
            operations=["simplify"],
        )
    )
    restored = ComputationResult.model_validate(result.model_dump())
    assert restored == result
    assert restored.schema_version == 1
    assert restored.engine.startswith("c1/sympy-")
    assert restored.result_id == "calcres-00000001"
    assert restored.task_id == "step-verify"
    assert restored.executed is True

    unsupported = run_registered_computation("run_experiment", _request())
    assert unsupported.executed is False
    assert unsupported.status == "unsupported"
    assert unsupported.numeric is None
    assert unsupported.symbolic is None
    secret = verify_mathematics(_request(question="sk-secret"))
    assert secret.executed is False
    assert "secret" not in str(secret)
    assert "verify_mathematics" in COMPUTATION_OPERATIONS
    assert "verify_mathematics" not in TOOLS_REGISTRY


def test_research_linkage_preserves_hypothesis_evidence_and_budget() -> None:
    plan = partial_task_plan(_QUESTION, "lora_2021_chunk_001").model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    hypothesis = {"kind": "proposed", "established": False, "record": {"hypothesis": "A proposal."}}
    claim = {
        "claim_id": "claim-001",
        "support_status": "contested",
        "supporting_references": ["lora_2021_chunk_001"],
        "contradicting_references": ["qlora_2023_chunk_001"],
        "unresolved_references": [],
    }
    budget = {"rounds": 1, "tasks": 1, "planning_attempts": 1, "stalls": 0}
    state = {
        "hypotheses": [hypothesis],
        "claims": [claim],
        "research_task_plan": plan,
        "refinement_budget_used": budget,
    }
    policy = RefinementPolicy()
    report = attach_computation(
        state,
        _request(
            equation="(x + 1) + 2 = x + 3",
            operations=["equivalence"],
            variables=[_var("x", "dimensionless")],
            task_id="step-verify",
            question=_QUESTION,
        ),
        policy,
    )

    assert report["computation_result"]["executed"] is True
    assert report["computation_result"]["symbolic"]["equivalence"] == "proven"
    assert report["computation_result"]["task_id"] == "step-verify"
    assert state["hypotheses"][0]["established"] is False
    assert report["hypotheses"] is state["hypotheses"]
    assert report["claims"][0]["contradicting_references"] == ["qlora_2023_chunk_001"]
    assert report["research_task_plan"] is plan
    assert plan["experiment_executed"] is False
    assert plan["hypotheses_established"] is False
    assert all(task["executed"] is False for task in plan["tasks"])
    assert "The missing comparison has not been retrieved." in plan["unresolved_questions"]
    assert report["refinement_budget_used"] == budget
    assert report["experiment_execution_budget"] == 0
    assert policy.experiment_execution_budget == 0
    assert report["policy"]["max_rounds"] == 1


def test_implementation_does_not_call_python_eval() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "science"
    for path in root.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "eval(" not in text
        assert "exec(" not in text
        assert "lambdify" not in text
        assert "sympify" not in text
        assert "sympy.parsing" not in text


_SCIENTIFIC = "Dimensional consistency is not scientific correctness."
_NUMERIC = "A sampled numerical check is not a universal proof."
