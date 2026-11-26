"""D1.2 constant-jerk operation: hand-derived values, boundaries, and non-claims.

Expected values below were worked by hand from
    a(t) = a0 + j*t
    v(t) = v0 + a0*t + (1/2)*j*t^2
    x(t) = x0 + v0*t + (1/2)*a0*t^2 + (1/6)*j*t^3
before the operation was run. Units: m, m/s, m/s^2, m/s^3, s. The derivations
were done by the coding assistant and have not been reviewed by a person.
"""

from __future__ import annotations

import math

import pytest

from science.constant_acceleration import MAX_NEWTONIAN_SPEED, SPEED_OF_LIGHT, simulate_constant_acceleration
from science.constant_jerk import (
    MODEL_ASSUMPTIONS,
    ConstantJerkRequest,
    ConstantJerkResult,
    peak_speed,
    simulate_constant_jerk,
)
from science.independent_validation import _overstated, audit_simulation_record
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "request_id": "sim-jerk0001",
        "x0": 0.0,
        "v0": 0.0,
        "a0": 0.0,
        "jerk": 0.0,
        "duration": 1.0,
        "sample_count": 2,
    }
    payload.update(overrides)
    return payload


def _states(result: ConstantJerkResult) -> list[tuple[float, float, float, float]]:
    return [(s.time, s.position, s.velocity, s.acceleration) for s in result.samples]


                                                           
HAND_DERIVED = [
    (
        "zero_jerk",
        {"x0": 1.0, "v0": 4.0, "a0": -2.0, "jerk": 0.0, "duration": 2.0, "sample_count": 3},
        [(0.0, 1.0, 4.0, -2.0), (1.0, 4.0, 2.0, -2.0), (2.0, 5.0, 0.0, -2.0)],
        "j = 0: x = 1 + 4t - t^2, v = 4 - 2t, a = -2.",
    ),
    (
        "positive_jerk",
        {"x0": 0.0, "v0": 0.0, "a0": 0.0, "jerk": 6.0, "duration": 1.0, "sample_count": 3},
        [(0.0, 0.0, 0.0, 0.0), (0.5, 0.125, 0.75, 3.0), (1.0, 1.0, 3.0, 6.0)],
        "x = t^3, v = 3t^2, a = 6t.",
    ),
    (
        "negative_jerk",
        {"x0": 10.0, "v0": 2.0, "a0": 1.0, "jerk": -3.0, "duration": 2.0, "sample_count": 3},
        [(0.0, 10.0, 2.0, 1.0), (1.0, 12.0, 1.5, -2.0), (2.0, 12.0, -2.0, -5.0)],
        "x = 10 + 2t + t^2/2 - t^3/2, v = 2 + t - 3t^2/2, a = 1 - 3t.",
    ),
    (
        "stops_mid_interval_then_reverses",
        {"x0": 0.0, "v0": 4.0, "a0": 0.0, "jerk": -2.0, "duration": 4.0, "sample_count": 3},
        [(0.0, 0.0, 4.0, 0.0), (2.0, 16.0 / 3.0, 0.0, -4.0), (4.0, -16.0 / 3.0, -12.0, -8.0)],
        "x = 4t - t^3/3, v = 4 - t^2 (zero at t = 2, negative after), a = -2t.",
    ),
    (
        "zero_duration",
        {"x0": 3.0, "v0": -1.0, "a0": 2.0, "jerk": 5.0, "duration": 0.0, "sample_count": 1},
        [(0.0, 3.0, -1.0, 2.0)],
        "t = 0 returns the initial state.",
    ),
]


@pytest.mark.parametrize(("case_id", "inputs", "expected", "derivation"), HAND_DERIVED, ids=[c[0] for c in HAND_DERIVED])
def test_hand_derived_cases(case_id: str, inputs: dict, expected: list, derivation: str) -> None:
    result = simulate_constant_jerk(_request(**inputs))
    assert result.status == "completed", result.errors
    assert len(result.samples) == len(expected)
    for observed, reference in zip(_states(result), expected):
        assert observed == pytest.approx(reference, rel=1e-12, abs=1e-12)


def test_motorboat_example() -> None:
    """OpenStax UP1 Example 3.17 inputs: a0 = 0, j = -1/4 m/s^3, v0 = 5.0 m/s.

    v(t) = 5 - t^2/8 is zero at t = sqrt(40) s. Then x = 5t - t^3/24 = t(5 - 40/24)
    = (10/3) sqrt(40) m, about 21.0819 m, and a = -sqrt(40)/4 m/s^2.
    """
    stop = math.sqrt(40.0)
    result = simulate_constant_jerk(_request(v0=5.0, jerk=-0.25, duration=stop, sample_count=2))
    assert result.status == "completed"
    final = result.samples[-1]
    assert final.time == stop == pytest.approx(6.3246, abs=5e-5)
    assert final.velocity == pytest.approx(0.0, abs=1e-12)
    assert final.position == pytest.approx(10.0 / 3.0 * stop, rel=1e-12)
    assert final.position == pytest.approx(21.0819, abs=5e-5)
    assert final.acceleration == pytest.approx(-stop / 4.0, rel=1e-12)
    assert result.inputs.jerk.unit == "m/s^3"
    assert final.position_unit == "m" and final.velocity_unit == "m/s" and final.acceleration_unit == "m/s^2"


@pytest.mark.parametrize(
    "inputs",
    [
        {"x0": 1.0, "v0": 4.0, "acceleration": -2.0, "duration": 2.0, "sample_count": 3},
        {"x0": -250.0, "v0": 33.3, "acceleration": 9.81, "duration": 17.5, "sample_count": 64},
        {"x0": 0.0, "v0": 7133.3, "acceleration": 20.0, "duration": 120.0, "sample_count": 256},
    ],
)
def test_zero_jerk_matches_constant_acceleration(inputs: dict) -> None:
    """Both paths are exact for j = 0 in real arithmetic. They differ only in
    float operation order, so agreement to rel 1e-12 (abs 1e-9 near zero) is
    a few ulps for magnitudes up to 1e6."""
    reference = simulate_constant_acceleration({"request_id": "sim-accel0001", **inputs})
    jerk_inputs = {**inputs, "a0": inputs["acceleration"], "jerk": 0.0}
    jerk_inputs.pop("acceleration")
    result = simulate_constant_jerk(_request(**jerk_inputs))
    assert reference.status == result.status == "completed"
    for ours, theirs in zip(result.samples, reference.samples):
        assert ours.time == theirs.time
        assert ours.position == pytest.approx(theirs.position, rel=1e-12, abs=1e-9)
        assert ours.velocity == pytest.approx(theirs.velocity, rel=1e-12, abs=1e-9)
        assert ours.acceleration == inputs["acceleration"]


def test_closed_form_is_cross_checked_against_exact_step() -> None:
    result = simulate_constant_jerk(_request(x0=2.0, v0=-3.0, a0=1.5, jerk=0.75, duration=9.0, sample_count=40))
    assert result.status == "completed"
    assert result.consistency.within_tolerance is True
    assert result.consistency.max_absolute_position_error < 1e-9
    assert "step_consistency" in result.checks
    assert result.provenance.numerical_integration is False
    assert result.provenance.dimensional_valid is True


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"drag_coefficient": 1.0}, "unsupported_parameter"),
        ({"acceleration": 1.0}, "unsupported_parameter"),
        ({"jerk_unit": "m/s^2"}, "unknown_unit"),
        ({"velocity_unit": "km/h"}, "unknown_unit"),
        ({"jerk": "t**2"}, "malformed"),
        ({"a0": "lambda t: t"}, "malformed"),
        ({"jerk": True}, "malformed"),
        ({"jerk": math.nan}, "non_finite"),
        ({"v0": math.inf}, "non_finite"),
        ({"jerk": 2_000_000.0}, "limit_exceeded"),
        ({"duration": 1_000_001.0}, "limit_exceeded"),
        ({"sample_count": 257}, "limit_exceeded"),
        ({"duration": -1.0}, "invalid_duration"),
        ({"duration": 0.0, "sample_count": 2}, "invalid_duration"),
        ({"sample_count": 0}, "invalid_sample_count"),
        ({"simulator": "drag"}, "unsupported"),
        ({"simulator_version": "c2.1"}, "unsupported"),
        ({"request_id": "bad"}, "malformed"),
    ],
)
def test_invalid_requests_are_refused_before_computation(overrides: dict, code: str) -> None:
    result = simulate_constant_jerk(_request(**overrides))
    assert result.status == "failed"
    assert result.executed is False
    assert result.samples == []
    assert result.errors[0]["code"] == code


@pytest.mark.parametrize(
    "overrides",
    [
        {"v0": 0.5 * SPEED_OF_LIGHT},
        {"jerk": 1_000_000.0, "duration": 3.0},
        {"a0": 1_000_000.0, "jerk": -100_000.0, "duration": 20.0},
    ],
    ids=["relativistic_v0", "jerk_driven_final_speed", "interior_peak_only"],
)
def test_relativistic_speeds_stay_outside_the_envelope(overrides: dict) -> None:
    result = simulate_constant_jerk(_request(**overrides))
    assert result.executed is False
    assert result.errors[0]["code"] == "outside_model_envelope"


def test_interior_peak_is_found_when_endpoints_are_slow() -> None:
    """a0 = 1e6, j = -1e5, T = 20: v = 1e6 t - 5e4 t^2 is 0 at both ends and
    5e6 m/s at the vertex t = 10 s."""
    assert peak_speed(0.0, 1_000_000.0, -100_000.0, 20.0) == pytest.approx(5_000_000.0)
    assert peak_speed(0.0, 1_000_000.0, -100_000.0, 20.0) > MAX_NEWTONIAN_SPEED
    built = ConstantJerkRequest.model_validate(_request(a0=1_000_000.0, jerk=-100_000.0, duration=20.0))
    assert simulate_constant_jerk(built).errors[0]["code"] == "outside_model_envelope"


def test_operation_is_registered_and_reports_non_claims() -> None:
    assert COMPUTATION_OPERATIONS["simulate_constant_jerk"] is simulate_constant_jerk
    result = run_registered_computation("simulate_constant_jerk", _request(v0=5.0, jerk=-0.25, duration=2.0))
    assert isinstance(result, ConstantJerkResult)
    assert result.status == "completed"
    assert result.assumptions[: len(MODEL_ASSUMPTIONS)] == list(MODEL_ASSUMPTIONS)
    dumped = result.model_dump(mode="json")
    assert dumped["physical_validity"] == "not_assessed"
    assert dumped["scientific_discovery"] == "not_established"
    assert dumped["hypothesis_confirmation"] is False
    assert dumped["experiment_execution_budget"] == 0
    assert dumped["experiment_executed"] is False
    assert dumped["provenance"]["spends_experiment_budget"] is False
    assert dumped["provenance"]["agent_tool"] is False
    assert _overstated(dumped) is None
    assert _overstated({**dumped, "physical_validity": "established"})["code"] == "overstated"


def test_constant_acceleration_audit_does_not_accept_jerk_records() -> None:
    dumped = simulate_constant_jerk(_request(jerk=1.0)).model_dump(mode="json")
    assert audit_simulation_record(dumped) == {"status": "rejected", "code": "unsupported", "observed_error": None}


def test_constant_acceleration_contract_is_unchanged() -> None:
    refused = simulate_constant_acceleration(
        {"request_id": "sim-accel0002", "x0": 0.0, "v0": 5.0, "acceleration": 0.0, "duration": 1.0, "sample_count": 2, "jerk": -0.25}
    )
    assert refused.executed is False
    assert refused.errors[0]["code"] == "unsupported_parameter"
