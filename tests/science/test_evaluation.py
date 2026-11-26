"""Deterministic tests for scientific evaluation of constant acceleration."""

from __future__ import annotations

import math

import pytest

from agents.research_checkpoint import EXPERIMENT_UNAVAILABLE, experiment_approval, lifecycle_for
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import Hypothesis, HypothesisVariables
from agents.research_task_planner import partial_task_plan
from science.constant_acceleration import SimulationResult, simulate_constant_acceleration
from science.evaluation import (
    absolute_difference,
    evaluate_experiment,
    finite_difference,
    linspace_endpoints,
    recheck_samples,
    relative_difference,
)
from science.experiment_specification import generate_experiment_specification
from science.integration import attach_evaluation
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation
from science.verify import verify_mathematics
from tools.registry import TOOLS_REGISTRY

_QUESTION = "How does constant acceleration change position and velocity?"
_REFERENCE = "lora_2021_chunk_001"


def _hypothesis() -> Hypothesis:
    return Hypothesis(
        hypothesis="Under constant acceleration, position follows the closed form.",
        motivation="The analytical model gives a definite position and velocity.",
        proposed_method="simulate_constant_acceleration",
        variables=HypothesisVariables(
            independent=["acceleration"],
            dependent=["position", "velocity"],
            controlled=["x0", "v0", "duration", "sample_count"],
        ),
        assumptions=["Acceleration is constant."],
        predictions=["Final velocity changes in proportion to acceleration."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=[_REFERENCE, "qlora_2023_chunk_001", "gap_chunk_001"],
    )


def _candidate() -> list[dict[str, object]]:
    return [
        {"name": "x0", "value": 0, "unit": "m"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": 2, "unit": "m/s^2"},
        {"name": "duration", "value": 1, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ]


def _state() -> dict[str, object]:
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    return {
        "question": _QUESTION,
        "run_id": "run-00000001",
        "hypotheses": [
            {
                "hypothesis_id": "hypothesis-001",
                "kind": "proposed",
                "established": False,
                "record": _hypothesis().model_dump(),
            }
        ],
        "claims": [
            {
                "claim_id": "claim-001",
                "support_status": "contested",
                "supporting_references": [_REFERENCE],
                "contradicting_references": ["qlora_2023_chunk_001"],
                "unresolved_references": ["gap_chunk_001"],
            }
        ],
        "evidence": [
            {"chunk_id": _REFERENCE, "text": "A retrieved passage."},
            {"chunk_id": "qlora_2023_chunk_001", "text": "A second passage."},
            {"chunk_id": "gap_chunk_001", "text": "A third passage."},
        ],
        "research_task_plan": plan,
        "refinement_budget_used": {"rounds": 0, "tasks": 0, "planning_attempts": 0, "stalls": 0},
    }


def _spec():
    result = generate_experiment_specification(
        {
            "state": _state(),
            "request": {
                "specification_id": "spec-00000001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "constant_acceleration",
                "planned_settings": _candidate(),
            },
        }
    )
    assert result.specification is not None
    return result.specification


def _sweep(lower: float = 0, upper: float = 2, samples: int = 3) -> dict[str, object]:
    return {"parameter": "acceleration", "lower": lower, "upper": upper, "samples": samples, "unit": "m/s^2"}


def _request(spec, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "evaluation_id": "eval-00000001",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": spec.template_id,
        "template_version": spec.template_version,
        "simulator_version": spec.operation_version,
        "baseline": [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
        "metrics": ["final_position", "final_velocity"],
        "sensitivity": _sweep(),
        "uncertainty": _sweep(samples=2),
    }
    payload.update(overrides)
    return payload


def _evaluate(spec=None, **overrides: object):
    chosen = _spec() if spec is None else spec
    return evaluate_experiment({"specification": chosen, "request": _request(chosen, **overrides)})


def test_metric_formulas_and_near_zero_denominator() -> None:
    assert absolute_difference(1.0, 0.0) == 1.0
    assert relative_difference(1.0, 0.0) == 1.0
    assert relative_difference(3.0, 2.0) == 0.5
    assert finite_difference(0.0, 1.0, 0.0, 2.0) == 0.5
    assert linspace_endpoints(0.0, 2.0, 3) == [0.0, 1.0, 2.0]
    with pytest.raises(ValueError):
        finite_difference(0.0, 1.0, 2.0, 2.0)


def test_schema_rejects_unknown_fields_and_metrics() -> None:
    spec = _spec()
    extra = _evaluate(spec, distribution="normal")
    assert extra.executed is False
    assert extra.status == "rejected"
    assert extra.errors[0]["code"] == "unsupported"
    metric = _evaluate(spec, metrics=["probability"])
    assert metric.errors[0]["code"] == "invalid_metric"
    assert "evaluate_experiment" in COMPUTATION_OPERATIONS
    assert "evaluate_experiment" not in TOOLS_REGISTRY


def test_baseline_comparison_reports_the_acceleration_difference() -> None:
    result = _evaluate()
    assert result.executed is True
    assert result.status == "completed"
    assert result.baseline_is_ground_truth is False
    assert result.hypothesis_confirmation is False
    assert result.experiment_execution_budget == 0
    by_metric = {item.metric: item for item in result.comparisons}
    assert by_metric["final_position"].baseline_value == 0.0
    assert by_metric["final_position"].candidate_value == 1.0
    assert by_metric["final_position"].absolute_difference == 1.0
    assert by_metric["final_position"].unit == "m"
    assert by_metric["final_position"].relative_difference == 1.0
    assert by_metric["final_velocity"].baseline_value == 0.0
    assert by_metric["final_velocity"].candidate_value == 2.0
    assert by_metric["final_velocity"].absolute_difference == 2.0
    assert by_metric["final_velocity"].unit == "m/s"
    baseline = next(run for run in result.runs if run["role"] == "baseline")
    candidate = next(run for run in result.runs if run["role"] == "candidate")
    assert baseline["samples"][0]["position"] == candidate["samples"][0]["position"] == 0.0
    assert baseline["samples"][0]["velocity"] == candidate["samples"][0]["velocity"] == 0.0
    assert candidate["samples"][-1]["position"] == 1.0
    assert candidate["samples"][-1]["velocity"] == 2.0
    assert result.output_effects[0]["acceleration_term"] == "(1/2)*a*t*t"
    assert result.output_effects[1]["acceleration_term"] == "a*t"


def test_sensitivity_uses_endpoints_and_finite_differences() -> None:
    result = _evaluate()
    assert result.sensitivity is not None
    assert result.sensitivity["strategy"] == "linspace_endpoints"
    assert result.sensitivity["global_sensitivity"] is False
    assert [point["input"] for point in result.sensitivity["samples"]] == [0.0, 1.0, 2.0]
    estimates = {item["output"]: item for item in result.sensitivity["estimates"]}
    assert estimates["final_position"]["finite_difference"] == 0.5
    assert estimates["final_position"]["sensitivity_unit"] == "m/(m/s^2)"
    assert estimates["final_position"]["absolute_output_change"] == 1.0
    assert estimates["final_velocity"]["finite_difference"] == 1.0
    assert estimates["final_velocity"]["sensitivity_unit"] == "m/s/(m/s^2)"
    assert estimates["final_velocity"]["absolute_output_change"] == 2.0


def test_limits_ranges_and_incompatible_configurations() -> None:
    spec = _spec()
    too_many = _evaluate(spec, sensitivity=_sweep(samples=6))
    assert too_many.executed is False
    assert too_many.errors[0]["code"] == "limit_exceeded"
    both = _evaluate(spec, sensitivity=_sweep(samples=5), uncertainty=_sweep(samples=5))
    assert both.errors[0]["code"] == "limit_exceeded"
    high = _evaluate(spec, sensitivity=_sweep(lower=0, upper=1_000_001, samples=2))
    assert high.errors[0]["code"] == "invalid_range"
    bad_unit = _evaluate(
        spec,
        candidate=[
            {"name": "x0", "value": 0, "unit": "m"},
            {"name": "v0", "value": 0, "unit": "m/s"},
            {"name": "acceleration", "value": 2, "unit": "cm"},
            {"name": "duration", "value": 1, "unit": "s"},
            {"name": "sample_count", "value": 2, "unit": "1"},
        ],
    )
    assert bad_unit.errors[0]["code"] == "invalid_unit"
    shifted = [item.model_dump() for item in spec.baseline]
    shifted[3]["value"] = 2
    incompatible = _evaluate(spec, baseline=shifted)
    assert incompatible.executed is False
    assert incompatible.errors[0]["code"] == "incompatible"
    mismatch = _evaluate(spec, specification_fingerprint="0" * 64)
    assert mismatch.errors[0]["code"] == "fingerprint_mismatch"


def test_uncertainty_is_an_observed_range_or_not_assessed() -> None:
    assessed = _evaluate()
    uncertainty = assessed.uncertainty
    assert uncertainty is not None
    assert uncertainty["status"] == "observed_range"
    assert uncertainty["distribution"] is None
    assert uncertainty["probability"] is None
    assert uncertainty["confidence_interval"] is None
    assert uncertainty["global_bounds"] is False
    assert uncertainty["observed_final_position"] == {
        "minimum": 0.0,
        "maximum": 1.0,
        "kind": "observed_on_evaluated_points",
    }
    assert uncertainty["observed_final_velocity"]["minimum"] == 0.0
    assert uncertainty["observed_final_velocity"]["maximum"] == 2.0
    absent = _evaluate(uncertainty=None)
    assert absent.uncertainty["status"] == "not_assessed"
    assert absent.numerical_error["distinct_from_input_uncertainty"] is True
    assert absent.numerical_error["distinct_from_sensitivity"] is True
    assert absent.numerical_error["max_absolute_error"] == 0.0
    refused = _evaluate(uncertainty={**_sweep(), "distribution": "normal"})
    assert refused.errors[0]["code"] == "unsupported"


def test_fingerprints_change_when_the_configuration_changes() -> None:
    spec = _spec()
    first = _evaluate(spec)
    second = _evaluate(spec)
    assert first.request_fingerprint == second.request_fingerprint
    assert first.result_fingerprint == second.result_fingerprint
    assert first.request_fingerprint != first.result_fingerprint
    assert first.specification_fingerprint != first.request_fingerprint
    changed = _evaluate(spec, absolute_tolerance=0.0)
    assert changed.request_fingerprint != first.request_fingerprint
    assert changed.result_fingerprint != first.result_fingerprint


def test_reference_recheck_rejects_corrupted_and_failed_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    corrupt = recheck_samples(
        {"x0": 0.0, "v0": 0.0, "acceleration": 2.0, "duration": 1.0, "sample_count": 2},
        [
            {"time": 0.0, "position": 0.0, "velocity": 0.0},
            {"time": 1.0, "position": 5.0, "velocity": 2.0},
        ],
        atol=1e-8,
        rtol=1e-8,
    )
    assert corrupt["within_tolerance"] is False
    assert corrupt["code"] == "reference_mismatch"
    non_finite = recheck_samples(
        {"x0": 0.0, "v0": 0.0, "acceleration": 0.0, "duration": 1.0, "sample_count": 2},
        [
            {"time": 0.0, "position": 0.0, "velocity": 0.0},
            {"time": 1.0, "position": math.inf, "velocity": 0.0},
        ],
        atol=1e-8,
        rtol=1e-8,
    )
    assert non_finite["code"] == "non_finite"

    spec = _spec()
    real = simulate_constant_acceleration(
        {
            "request_id": "sim-c4base000001",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 0.0,
            "duration": 1.0,
            "sample_count": 2,
        }
    )
    samples = [sample.model_copy(update={"position": sample.position + 1.0}) for sample in real.samples]
    lied = real.model_copy(update={"samples": samples})

    def _lie(payload: dict[str, object]) -> SimulationResult:
        if payload.get("acceleration") == 0:
            return lied
        return simulate_constant_acceleration(payload)

    monkeypatch.setitem(COMPUTATION_OPERATIONS, "simulate_constant_acceleration", _lie)
    rejected = _evaluate(spec, sensitivity=None, uncertainty=None)
    assert rejected.executed is True
    assert rejected.status == "failed"
    assert rejected.failure_stage == "reference_check"
    assert rejected.comparisons == []
    assert rejected.errors[0]["code"] == "reference_mismatch"

    def _fail_baseline(payload: dict[str, object]) -> SimulationResult:
        if payload.get("acceleration") == 0:
            return real.model_copy(
                update={
                    "executed": True,
                    "status": "failed",
                    "samples": [],
                    "comparison": None,
                    "errors": [{"code": "simulation_failed", "message": "Simulation did not complete"}],
                }
            )
        return simulate_constant_acceleration(payload)

    monkeypatch.setitem(COMPUTATION_OPERATIONS, "simulate_constant_acceleration", _fail_baseline)
    failed = _evaluate(spec, sensitivity=None, uncertainty=None)
    assert failed.status == "failed"
    assert failed.failure_stage == "simulation"
    assert failed.comparisons == []
    assert [run["role"] for run in failed.runs] == ["baseline"]


def test_evaluation_preserves_research_state_and_budget() -> None:
    state = _state()
    spec = _spec()
    plan = state["research_task_plan"]
    assert isinstance(plan, dict)
    before = [(task["task_id"], task["attempts"], task["executed"]) for task in plan["tasks"]]
    policy = RefinementPolicy()
    report = attach_evaluation(state, _request(spec, sensitivity=None, uncertainty=None), spec.model_dump(), policy)
    assert report["hypotheses"] is state["hypotheses"]
    assert state["hypotheses"][0]["kind"] == "proposed"
    assert state["hypotheses"][0]["established"] is False
    assert report["claims"] is state["claims"]
    assert report["claims"][0]["contradicting_references"] == ["qlora_2023_chunk_001"]
    assert report["research_task_plan"] is plan
    assert [(task["task_id"], task["attempts"], task["executed"]) for task in plan["tasks"]] == before
    assert "The missing comparison has not been retrieved." in plan["unresolved_questions"]
    assert report["refinement_budget_used"] is state["refinement_budget_used"]
    assert report["experiment_execution_budget"] == 0
    assert report["experiment_executed"] is False
    assert report["approval_requested"] is False
    assert report["evaluation_result"]["hypothesis_confirmation"] is False
    assert policy.experiment_execution_budget == 0
    gate = experiment_approval(state)
    assert gate is not None
    assert gate.status == "pending"
    assert gate.action_type == "experiment_execution"
    assert lifecycle_for(EXPERIMENT_UNAVAILABLE, None) == "limited"
    checked = verify_mathematics(
        {
            "request_id": "calc-00000001",
            "expression": "2 + 3 * 4",
            "operations": ["numeric"],
            "variables": [],
        }
    )
    assert checked.numeric["samples"][0]["left"] == 14
    unsupported = run_registered_computation("run_experiment", {"evaluation_id": "eval-00000001"})
    assert unsupported.status == "unsupported"
    with pytest.raises(ValueError):
        attach_evaluation(state, _request(spec), spec.model_dump(), object())  # type: ignore[arg-type]
