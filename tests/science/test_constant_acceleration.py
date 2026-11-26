"""Deterministic tests for the constant-acceleration simulation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from agents.research_refinement import RefinementPolicy
from agents.research_task_planner import partial_task_plan
from science.analytical_motion import closed_form_state, compare_to_closed_form
from science.constant_acceleration import (
    MAX_NEWTONIAN_SPEED,
    MAX_SAMPLE_COUNT,
    SPEED_OF_LIGHT,
    ConstantAccelerationRequest,
    SimulationResult,
    simulate_constant_acceleration,
    step_constant_acceleration,
)
from science.integration import attach_simulation
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation
from science.verify import verify_mathematics
from tools.registry import TOOLS_REGISTRY

_QUESTION = "Compare LoRA and QLoRA"


def _hand(x0: float, v0: float, acceleration: float, time: float) -> tuple[float, float]:
    """Third copy of the analytical equations, used only by these tests."""
    return (
        x0 + v0 * time + 0.5 * acceleration * time * time,
        v0 + acceleration * time,
    )


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "request_id": "sim-00000001",
        "x0": 1.0,
        "v0": 4.0,
        "acceleration": -2.0,
        "duration": 2.0,
        "sample_count": 3,
        "assumptions": ["The track is straight."],
        "question": _QUESTION,
        "task_id": "step-experiment",
    }
    payload.update(overrides)
    return payload


def test_request_schema_accepts_a_valid_payload_and_rejects_extras() -> None:
    request = ConstantAccelerationRequest.model_validate(_request())
    restored = ConstantAccelerationRequest.model_validate(request.model_dump())
    assert restored == request
    assert restored.position_unit == "m"
    assert restored.velocity_unit == "m/s"
    assert restored.acceleration_unit == "m/s^2"
    assert restored.time_unit == "s"
    assert not hasattr(request, "executed")

    extra = simulate_constant_acceleration(_request(drag=0.1))
    assert extra.executed is False
    assert extra.status == "failed"
    assert extra.errors == [{"code": "unsupported_parameter", "message": "Simulation parameter is not supported"}]
    assert extra.samples == []
    assert "drag" not in str(extra)


def test_analytical_outputs_match_the_closed_form() -> None:
    result = simulate_constant_acceleration(_request())
    assert result.executed is True
    assert result.status == "completed"
    assert result.numerical_integration is False
    assert result.evaluation == "exact_constant_acceleration"
    expected = [(0.0, 1.0, 4.0), (1.0, 4.0, 2.0), (2.0, 5.0, 0.0)]
    assert [(sample.time, sample.position, sample.velocity) for sample in result.samples] == expected
    for sample in result.samples:
        assert _hand(1.0, 4.0, -2.0, sample.time) == (sample.position, sample.velocity)
        assert closed_form_state(1.0, 4.0, -2.0, sample.time) == (sample.position, sample.velocity)
        assert math.isfinite(sample.position) and math.isfinite(sample.velocity)
    comparison = result.comparison
    assert comparison is not None
    assert comparison.within_tolerance is True
    assert comparison.max_absolute_error == 0.0
    assert comparison.max_relative_error == 0.0
    assert comparison.initial_position_error == 0.0
    assert comparison.initial_velocity_error == 0.0
    assert comparison.analytical_final_position == 5.0
    assert comparison.analytical_final_velocity == 0.0
    assert comparison.final_position_error == 0.0
    assert comparison.final_velocity_error == 0.0
    assert comparison.final_time_sampled is True
    restored = SimulationResult.model_validate(result.model_dump())
    assert restored == result


def test_units_and_dimensions_are_checked() -> None:
    result = simulate_constant_acceleration(_request())
    assert result.inputs is not None
    assert result.inputs.x0.unit == "m"
    assert result.inputs.v0.unit == "m/s"
    assert result.inputs.acceleration.unit == "m/s^2"
    assert result.inputs.duration.unit == "s"
    assert {sample.position_unit for sample in result.samples} == {"m"}
    assert {sample.velocity_unit for sample in result.samples} == {"m/s"}
    assert {sample.time_unit for sample in result.samples} == {"s"}
    assert result.provenance.dimensional_check == "c1"
    assert result.provenance.dimensional_valid is True
    assert "dimensions" in result.checks

    unknown = simulate_constant_acceleration(_request(position_unit="cm"))
    assert unknown.executed is False
    assert unknown.errors[0]["code"] == "unknown_unit"
    assert unknown.samples == []


def test_zero_and_negative_acceleration() -> None:
    coasting = simulate_constant_acceleration(
        _request(x0=2.0, v0=3.0, acceleration=0.0, duration=4.0, sample_count=5)
    )
    assert [(sample.time, sample.position, sample.velocity) for sample in coasting.samples] == [
        (0.0, 2.0, 3.0),
        (1.0, 5.0, 3.0),
        (2.0, 8.0, 3.0),
        (3.0, 11.0, 3.0),
        (4.0, 14.0, 3.0),
    ]
    assert coasting.comparison is not None and coasting.comparison.max_absolute_error == 0.0

    braking = simulate_constant_acceleration(_request())
    assert braking.samples[-1].position == 5.0
    assert braking.samples[-1].velocity == 0.0
    assert braking.comparison is not None
    assert braking.comparison.analytical_final_velocity == 0.0


def test_negative_initial_velocity() -> None:
    result = simulate_constant_acceleration(
        _request(x0=0.0, v0=-2.0, acceleration=0.0, duration=3.0, sample_count=4)
    )
    assert [(sample.time, sample.position, sample.velocity) for sample in result.samples] == [
        (0.0, 0.0, -2.0),
        (1.0, -2.0, -2.0),
        (2.0, -4.0, -2.0),
        (3.0, -6.0, -2.0),
    ]
    assert result.comparison is not None
    assert result.comparison.initial_velocity_error == 0.0
    assert result.comparison.analytical_final_position == -6.0


def test_zero_duration_and_single_sample() -> None:
    stopped = simulate_constant_acceleration(
        _request(x0=3.0, v0=-1.0, acceleration=5.0, duration=0.0, sample_count=1)
    )
    assert stopped.executed is True
    assert [(sample.time, sample.position, sample.velocity) for sample in stopped.samples] == [(0.0, 3.0, -1.0)]
    assert stopped.comparison is not None
    assert stopped.comparison.final_time_sampled is True
    assert stopped.comparison.analytical_final_position == 3.0
    assert any("Duration is zero" in warning for warning in stopped.warnings)

    rejected = simulate_constant_acceleration(_request(duration=0.0, sample_count=2))
    assert rejected.executed is False
    assert rejected.errors[0]["code"] == "invalid_duration"
    assert rejected.samples == []

    initial_only = simulate_constant_acceleration(
        _request(x0=0.0, v0=1.0, acceleration=0.0, duration=5.0, sample_count=1)
    )
    assert [(sample.time, sample.position, sample.velocity) for sample in initial_only.samples] == [(0.0, 0.0, 1.0)]
    assert initial_only.comparison is not None
    assert initial_only.comparison.final_time_sampled is False
    assert initial_only.comparison.analytical_final_position == 5.0
    assert initial_only.comparison.final_position_error is None
    assert any("time zero" in warning for warning in initial_only.warnings)


def test_samples_are_ordered_and_include_both_endpoints() -> None:
    result = simulate_constant_acceleration(
        _request(x0=0.0, v0=0.0, acceleration=2.0, duration=4.0, sample_count=5)
    )
    times = [sample.time for sample in result.samples]
    assert times == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert times[0] == 0.0
    assert times[-1] == 4.0
    assert times == sorted(times)
    assert all(left < right for left, right in zip(times, times[1:]))
    assert [sample.index for sample in result.samples] == [0, 1, 2, 3, 4]
    assert result.samples[-1].position == 16.0
    assert result.samples[-1].velocity == 8.0


def test_sample_count_and_resource_limits() -> None:
    too_many = simulate_constant_acceleration(_request(sample_count=MAX_SAMPLE_COUNT + 1))
    assert too_many.executed is False
    assert too_many.errors[0]["code"] == "limit_exceeded"
    assert simulate_constant_acceleration(_request(sample_count=0)).errors[0]["code"] == "invalid_sample_count"
    assert simulate_constant_acceleration(_request(sample_count=-3)).errors[0]["code"] == "invalid_sample_count"
    assert simulate_constant_acceleration(_request(sample_count=True)).errors[0]["code"] == "malformed"
    assert simulate_constant_acceleration(_request(duration=-1)).errors[0]["code"] == "invalid_duration"
    assert simulate_constant_acceleration(_request(duration=1_000_001)).errors[0]["code"] == "limit_exceeded"
    assert simulate_constant_acceleration(_request(acceleration=1_000_001)).errors[0]["code"] == "limit_exceeded"

    boundary = simulate_constant_acceleration(
        _request(x0=0.0, v0=1.0, acceleration=0.0, duration=255.0, sample_count=MAX_SAMPLE_COUNT)
    )
    assert boundary.executed is True
    assert len(boundary.samples) == MAX_SAMPLE_COUNT
    assert boundary.samples[0].time == 0.0
    assert boundary.samples[-1].time == 255.0
    assert boundary.samples[-1].position == 255.0
    assert boundary.comparison is not None
    assert boundary.comparison.max_absolute_error == 0.0

    large = simulate_constant_acceleration(
        _request(x0=1_000_000.0, v0=-2.0, acceleration=0.0, duration=1_000_000.0, sample_count=5)
    )
    assert [sample.position for sample in large.samples] == [
        1_000_000.0,
        500_000.0,
        0.0,
        -500_000.0,
        -1_000_000.0,
    ]
    assert {sample.velocity for sample in large.samples} == {-2.0}


def test_non_finite_inputs_and_output_overflow() -> None:
    for value in (math.nan, math.inf, -math.inf):
        refused = simulate_constant_acceleration(_request(x0=value))
        assert refused.executed is False
        assert refused.errors == [{"code": "non_finite", "message": "Simulation input is not finite"}]
        assert refused.samples == []
        assert refused.inputs is None
        assert refused.question is None

    overflow, code = step_constant_acceleration(0.0, 0.0, 1e308, [0.0, 1e308])
    assert overflow == []
    assert code == "output_overflow"
    capped = simulate_constant_acceleration(_request(acceleration=1e308, duration=1.0, sample_count=2))
    assert capped.executed is False
    assert capped.errors[0]["code"] == "limit_exceeded"

    rejected = compare_to_closed_form(
        x0=0.0,
        v0=0.0,
        acceleration=0.0,
        duration=1.0,
        sample_count=2,
        samples=[{"time": 0.0, "position": 0.0, "velocity": 0.0}, {"time": 1.0, "position": math.inf, "velocity": 0.0}],
        absolute_tolerance=1e-8,
        relative_tolerance=1e-8,
    )
    assert rejected["within_tolerance"] is False
    assert rejected["code"] == "non_finite"


def test_relativistic_speed_is_refused_as_outside_the_model() -> None:
    half_c = 0.5 * SPEED_OF_LIGHT
    for overrides in (
        {"v0": half_c, "acceleration": 0.0},
        {"v0": 0.0, "acceleration": 1_000_000.0, "duration": 3.0},
        {"v0": -MAX_NEWTONIAN_SPEED, "acceleration": 0.0},
    ):
        refused = simulate_constant_acceleration(_request(**overrides))
        assert refused.executed is False
        assert refused.samples == []
        assert refused.errors == [
            {"code": "outside_model_envelope", "message": "Requested motion is outside the constant-acceleration model"}
        ]
    built = ConstantAccelerationRequest.model_validate(
        _request(v0=0.0, acceleration=1_000_000.0, duration=3.0, sample_count=2)
    )
    assert simulate_constant_acceleration(built).errors[0]["code"] == "outside_model_envelope"
    registered = run_registered_computation("simulate_constant_acceleration", _request(v0=half_c, acceleration=0.0))
    assert registered.errors[0]["code"] == "outside_model_envelope"


def test_ordinary_motion_below_the_envelope_and_generic_bounds_are_unchanged() -> None:
    near = simulate_constant_acceleration(_request(x0=0.0, v0=900_000.0, acceleration=0.0, duration=1.0, sample_count=2))
    assert near.status == "completed"
    assert near.samples[-1].position == 900_000.0
    below = simulate_constant_acceleration(_request(x0=0.0, v0=0.0, acceleration=1_000_000.0, duration=2.9, sample_count=2))
    assert below.status == "completed"
    assert below.samples[-1].velocity == pytest.approx(2_900_000.0)
    assert simulate_constant_acceleration(_request(v0=2_000_000.0)).errors[0]["code"] == "limit_exceeded"
    assert simulate_constant_acceleration(_request(acceleration=1e308, duration=1.0)).errors[0]["code"] == "limit_exceeded"
    assert simulate_constant_acceleration(_request(duration=1_000_001)).errors[0]["code"] == "limit_exceeded"


def test_reference_metrics_and_corrupted_samples() -> None:
    result = simulate_constant_acceleration(_request())
    assert result.comparison is not None
    assert result.comparison.relative_error_definition == "abs(simulated-reference)/max(abs(reference), 1)"
    assert result.comparison.acceptance_rule == "abs(simulated-reference) <= atol + rtol * abs(reference)"
    assert result.comparison.position_formula == "x0 + v0*t + (1/2)*a*t*t"
    assert result.comparison.velocity_formula == "v0 + a*t"
    assert result.comparison.numerical_integration is False

    samples = [sample.model_dump() for sample in result.samples]
    samples[1]["position"] = samples[1]["position"] + 1.0
    report = compare_to_closed_form(
        x0=1.0,
        v0=4.0,
        acceleration=-2.0,
        duration=2.0,
        sample_count=3,
        samples=samples,
        absolute_tolerance=1e-8,
        relative_tolerance=1e-8,
    )
    assert report["within_tolerance"] is False
    assert report["code"] == "reference_mismatch"
    assert report["max_absolute_position_error"] == 1.0
    assert report["max_absolute_error"] == 1.0
    assert report["max_relative_error"] == 0.25
    assert report["initial_position_error"] == 0.0
    assert report["initial_velocity_error"] == 0.0

    short = compare_to_closed_form(
        x0=1.0,
        v0=4.0,
        acceleration=-2.0,
        duration=2.0,
        sample_count=3,
        samples=samples[:1],
        absolute_tolerance=1e-8,
        relative_tolerance=1e-8,
    )
    assert short["within_tolerance"] is False
    assert short["code"] == "sample_grid"


def test_failures_carry_provenance_without_fabricated_samples() -> None:
    result = simulate_constant_acceleration(_request(duration=-5))
    assert result.executed is False
    assert result.status == "failed"
    assert result.samples == []
    assert result.comparison is None
    assert result.result_id == "simres-00000001"
    assert result.provenance.engine == "c2/constant-acceleration"
    assert result.provenance.method == "exact_constant_acceleration_step"
    assert result.provenance.numerical_integration is False
    assert result.provenance.spends_experiment_budget is False
    assert result.provenance.general_experiment is False
    assert result.provenance.agent_tool is False
    assert result.provenance.bounded_computation is True

    secret = simulate_constant_acceleration(_request(question="sk-secret"))
    assert secret.executed is False
    assert "secret" not in str(secret)

    repeated = simulate_constant_acceleration(_request())
    again = simulate_constant_acceleration(_request())
    assert repeated.model_dump() == again.model_dump()
    assert "The track is straight." in repeated.assumptions
    assert "Acceleration is constant." in repeated.assumptions


def test_research_attachment_preserves_hypotheses_claims_and_budget() -> None:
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
    before = [
        (task["task_id"], task["status"], task["attempts"], task["executed"])
        for task in plan["tasks"]
    ]
    policy = RefinementPolicy()
    report = attach_simulation(state, _request(), policy)

    assert report["simulation_result"]["executed"] is True
    assert report["simulation_result"]["task_id"] == "step-experiment"
    assert report["simulation_result"]["numerical_integration"] is False
    assert report["simulation_executed"] is True
    assert report["general_experiment"] is False
    assert report["hypotheses"] is state["hypotheses"]
    assert state["hypotheses"][0]["kind"] == "proposed"
    assert state["hypotheses"][0]["established"] is False
    assert report["claims"] is state["claims"]
    assert report["claims"][0]["contradicting_references"] == ["qlora_2023_chunk_001"]
    assert report["research_task_plan"] is plan
    assert plan["experiment_executed"] is False
    assert plan["hypotheses_established"] is False
    assert [
        (task["task_id"], task["status"], task["attempts"], task["executed"])
        for task in plan["tasks"]
    ] == before
    assert all(task["executed"] is False for task in plan["tasks"])
    assert "The missing comparison has not been retrieved." in plan["unresolved_questions"]
    assert report["refinement_budget_used"] is budget
    assert report["experiment_execution_budget"] == 0
    assert policy.experiment_execution_budget == 0
    assert report["policy"]["max_rounds"] == 1
    with pytest.raises(ValueError):
        attach_simulation(state, _request(), object())  # type: ignore[arg-type]


def test_unsupported_operations_fail_closed() -> None:
    assert "simulate_constant_acceleration" in COMPUTATION_OPERATIONS
    assert "verify_mathematics" in COMPUTATION_OPERATIONS
    assert "simulate_constant_acceleration" not in TOOLS_REGISTRY
    registered = run_registered_computation("simulate_constant_acceleration", _request())
    assert registered.executed is True
    assert registered.status == "completed"

    unknown = run_registered_computation("simulate_fluid", _request())
    assert unknown.executed is False
    assert unknown.status == "unsupported"
    assert unknown.numeric is None
    assert unknown.symbolic is None

    wrong = simulate_constant_acceleration(_request(simulator="n_body"))
    assert wrong.executed is False
    assert wrong.errors[0]["code"] == "unsupported"
    version = simulate_constant_acceleration(_request(simulator_version="c9"))
    assert version.executed is False
    assert version.samples == []


def test_reference_path_is_separate_and_c1_still_evaluates() -> None:
    root = Path(__file__).resolve().parents[2] / "src" / "science"
    reference = (root / "analytical_motion.py").read_text(encoding="utf-8")
    simulator = (root / "constant_acceleration.py").read_text(encoding="utf-8")
    assert "step_constant_acceleration" not in reference
    assert "constant_acceleration" not in reference
    assert "closed_form_state" not in simulator

    checked = verify_mathematics(
        {
            "request_id": "calc-00000001",
            "expression": "2 + 3 * 4",
            "operations": ["numeric"],
            "variables": [],
        }
    )
    assert checked.executed is True
    assert checked.numeric is not None
    assert checked.numeric["samples"][0]["left"] == 14
