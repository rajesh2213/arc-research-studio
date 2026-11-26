"""D1.4: simple harmonic motion against hand-derived values recorded before the operation was run.

Expected values live in ``datasets/science/d1_4_shm_known_answer.json``. They
were worked by hand from the closed-form equations and have not been reviewed by
a person. Agreement shows the implementation matches the analytical model for
these inputs; it does not establish empirical accuracy.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

import science.simple_harmonic_motion as shm_module
from science.constant_acceleration import MAX_NEWTONIAN_SPEED
from science.dimensions import UNITS, parse_dimension, unit_matches
from science.independent_validation import audit_projectile_record, audit_shm_record, hand_shm_state
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation
from science.simple_harmonic_motion import (
    MAX_PHASE_RADIANS,
    MODEL_ASSUMPTIONS,
    UNSUPPORTED_MODEL_FIELDS,
    HarmonicRequest,
    harmonic_envelope_problem,
    simulate_simple_harmonic_motion,
)

_FIXTURE = json.loads(
    (Path(__file__).resolve().parents[2] / "datasets" / "science" / "d1_4_shm_known_answer.json").read_text(
        encoding="utf-8"
    )
)
_CASES = {case["id"]: case for case in _FIXTURE["cases"]}
_ATOL = _FIXTURE["tolerance"]["absolute"]
_RTOL = _FIXTURE["tolerance"]["relative"]
_BASE = {"x0": 3.0, "v0": 4.0, "omega": 1.0, "duration": 2 * math.pi, "sample_count": 5}


def _run(inputs: dict, request_id: str = "sim-shm00001", **extra: object):
    return simulate_simple_harmonic_motion({"request_id": request_id, **inputs, **extra})


def _close(observed: float, expected: float) -> bool:
    return abs(observed - expected) <= _ATOL + _RTOL * abs(expected)


def _record(**change: object) -> dict:
    return _run({**_BASE, **change}).model_dump(mode="json")


def test_fixture_is_marked_unreviewed_and_covers_required_cases() -> None:
    assert _FIXTURE["review"]["is_human_review"] is False
    assert _FIXTURE["review"]["status"] == "not_reviewed"
    labels = " ".join(case["label"] for case in _FIXTURE["cases"])
    for required in ("zero initial position", "released from rest", "both", "negative", "zero duration", "full period"):
        assert required in labels
    phases = {row["phase"] for case in _FIXTURE["cases"] for row in case["expected"]}
    assert {"quarter period", "half period", "full period"} <= phases
    assert _FIXTURE["model"]["units"]["angular_frequency"] == "rad/s"


def test_fixture_expected_rows_satisfy_the_equations_by_independent_arithmetic() -> None:
    for case in _FIXTURE["cases"]:
        p = case["inputs"]
        count = p["sample_count"]
        for index, row in enumerate(case["expected"]):
            t = 0.0 if count == 1 else p["duration"] * index / (count - 1)
            theta = p["omega"] * t
            x = p["x0"] * math.cos(theta) + p["v0"] / p["omega"] * math.sin(theta)
            v = -p["omega"] * p["x0"] * math.sin(theta) + p["v0"] * math.cos(theta)
            assert _close(x, row["x"]) and _close(v, row["v"]), case["id"]
            assert row["a"] == -(p["omega"] ** 2) * row["x"], case["id"]


@pytest.mark.parametrize("case_id", sorted(_CASES))
def test_operation_matches_hand_derived_values(case_id: str) -> None:
    case = _CASES[case_id]
    result = _run(case["inputs"])
    assert result.status == "completed", result.errors
    assert len(result.samples) == len(case["expected"])
    for sample, row in zip(result.samples, case["expected"]):
        assert _close(sample.position, row["x"]), (case_id, sample)
        assert _close(sample.velocity, row["v"]), (case_id, sample)
        assert _close(sample.acceleration, row["a"]), (case_id, sample)
        assert (sample.time_unit, sample.position_unit, sample.velocity_unit, sample.acceleration_unit) == (
            "s", "m", "m/s", "m/s^2"
        )
    assert result.initial_state == result.samples[0] and result.final_state == result.samples[-1]
    assert result.samples[0].time == 0.0 and result.samples[-1].time == case["inputs"]["duration"]
    assert audit_shm_record(result.model_dump(mode="json"))["status"] == "matched"


@pytest.mark.parametrize("refusal", _FIXTURE["refusals"], ids=lambda item: item["id"])
def test_operation_refuses_with_explicit_codes(refusal: dict) -> None:
    result = _run({**_BASE, **refusal["change"]})
    assert result.status == "failed" and result.executed is False
    assert result.errors[0]["code"] == refusal["code"]
    assert result.samples == [] and result.initial_state is None and result.final_state is None


@pytest.mark.parametrize("key", ["x0", "v0", "omega", "duration", "absolute_tolerance"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_inputs_are_refused(key: str, value: float) -> None:
    result = _run({**_BASE, key: value})
    assert result.errors[0]["code"] == "non_finite" and result.executed is False


@pytest.mark.parametrize("value", [True, "1.0", None, [1.0]])
def test_non_numeric_frequency_is_malformed(value: object) -> None:
    assert _run({**_BASE, "omega": value}).errors[0]["code"] == "malformed"


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"position_unit": "cm"}, "unknown_unit"),
        ({"velocity_unit": "km/h"}, "unknown_unit"),
        ({"acceleration_unit": "g"}, "unknown_unit"),
        ({"time_unit": "ms"}, "unknown_unit"),
        ({"angular_frequency_unit": "1/s"}, "unknown_unit"),
        ({"simulator": "projectile_motion"}, "unsupported"),
        ({"simulator_version": "d1.3"}, "unsupported"),
        ({"code": "import os"}, "unsupported_parameter"),
        ({"expression": "x0*cos(omega*t)"}, "unsupported_parameter"),
        ({"x0": 1.000001e6}, "limit_exceeded"),
        ({"omega": 1.000001e6}, "limit_exceeded"),
        ({"duration": 0.0, "sample_count": 2}, "invalid_duration"),
    ],
)
def test_units_parameters_and_limits_are_checked(change: dict, code: str) -> None:
    assert _run({**_BASE, **change}).errors[0]["code"] == code


@pytest.mark.parametrize("field", sorted(UNSUPPORTED_MODEL_FIELDS))
def test_every_unsupported_model_field_is_refused_by_name(field: str) -> None:
    assert _run({**_BASE, field: 0.0}).errors[0]["code"] == "unsupported_model"


def test_secret_like_text_is_refused_without_echo() -> None:
    result = _run(_BASE, question="sk-" + "a" * 30)
    assert result.errors[0]["code"] == "malformed" and "sk-" not in result.model_dump_json()


def test_acceleration_is_exactly_minus_omega_squared_times_position() -> None:
    result = _run({"x0": 0.7, "v0": -1.3, "omega": 2.9, "duration": 5.0, "sample_count": 64})
    omega = 2.9
    for sample in result.samples:
        assert sample.acceleration == -(omega * omega) * sample.position


def test_amplitude_phase_form_agrees_with_state_equations() -> None:
    inputs = {"x0": -1.25, "v0": 3.5, "omega": 1.7, "duration": 9.0, "sample_count": 40}
    result = _run(inputs)
    amplitude = result.derived.amplitude.value
    phase = result.derived.phase.value
    assert amplitude == pytest.approx(math.sqrt(1.25**2 + (3.5 / 1.7) ** 2), abs=1e-14)
    for sample in result.samples:
        angle = 1.7 * sample.time + phase
        assert sample.position == pytest.approx(amplitude * math.cos(angle), abs=1e-12)
        assert sample.velocity == pytest.approx(-1.7 * amplitude * math.sin(angle), abs=1e-12)
    assert result.consistency.within_tolerance is True
    assert result.consistency.max_absolute_position_error < 1e-12


def test_v_squared_plus_omega_squared_x_squared_is_conserved() -> None:
                                                                                   
                                                                      
    inputs = {"x0": 2.0, "v0": -5.0, "omega": 4.0, "duration": 12.0, "sample_count": 256}
    result = _run(inputs)
    invariant = 5.0**2 + 4.0**2 * 2.0**2
    for sample in result.samples:
        value = sample.velocity**2 + 16.0 * sample.position**2
        assert abs(value - invariant) <= 1e-12 * invariant


def test_samples_span_at_least_one_period() -> None:
    result = _run({"x0": 1.0, "v0": 0.0, "omega": 2.0, "duration": 4.0, "sample_count": 33})
    period = result.derived.period.value
    assert period == pytest.approx(math.pi, abs=1e-15) and result.final_state.time > period
    positions = [sample.position for sample in result.samples]
    assert max(positions) == pytest.approx(1.0, abs=1e-12) and min(positions) < -0.99


def test_derived_constants_and_non_claims() -> None:
    result = _run(_BASE)
    derived = result.derived
    assert (derived.amplitude.value, derived.amplitude.unit) == (5.0, "m")
    assert derived.phase.unit == "rad" and derived.phase.value == pytest.approx(math.atan2(-4.0, 3.0), abs=1e-15)
    assert derived.period.value == pytest.approx(2 * math.pi, abs=1e-15) and derived.period.unit == "s"
    assert derived.peak_speed.value == 5.0 and derived.peak_speed.unit == "m/s"
    assert result.inputs.omega.unit == "rad/s" and result.numerical_integration is False
    assert list(result.assumptions[: len(MODEL_ASSUMPTIONS)]) == list(MODEL_ASSUMPTIONS)
    assert result.physical_validity == "not_assessed" and result.scientific_discovery == "not_established"
    assert result.experiment_execution_budget == 0 and result.experiment_executed is False
    assert result.provenance.numerical_integration is False and result.provenance.dimensional_valid is True


def test_envelope_uses_full_cycle_peak_speed() -> None:
    omega = 3.0
    edge = MAX_NEWTONIAN_SPEED / omega
    assert harmonic_envelope_problem(edge, 0.0, omega, 1e-3) == "outside_model_envelope"
    assert harmonic_envelope_problem(edge * 0.999, 0.0, omega, 1e-3) is None
    assert harmonic_envelope_problem(1.0, 0.0, 1.0, MAX_PHASE_RADIANS) is None
    assert harmonic_envelope_problem(1.0, 0.0, 1.0, math.nextafter(MAX_PHASE_RADIANS, math.inf)) == "limit_exceeded"
    assert harmonic_envelope_problem(1.0, 0.0, 0.0, 1.0) == "invalid_frequency"


def test_rad_per_second_is_an_inverse_time_unit() -> None:
    assert UNITS["rad/s"] == "frequency"
    assert unit_matches("rad/s", parse_dimension("frequency"))
    assert parse_dimension("frequency").exponents == parse_dimension({"T": -1}).exponents
    assert not unit_matches("rad/s", parse_dimension("time"))


def test_harmonic_operation_is_registered_and_validates_requests() -> None:
    assert COMPUTATION_OPERATIONS["simulate_simple_harmonic_motion"] is simulate_simple_harmonic_motion
    result = run_registered_computation("simulate_simple_harmonic_motion", {"request_id": "sim-shm00009", **_BASE})
    assert result.status == "completed" and result.result_id == "shmres-shm00009"
    with pytest.raises(ValueError):
        HarmonicRequest.model_validate({"request_id": "sim-shm00010", **_BASE, "omega": 0.0})


def test_harmonic_records_are_not_accepted_by_other_audits() -> None:
    assert audit_projectile_record(_record())["status"] != "matched"


def test_mismatch_between_forms_fails_without_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    original = shm_module._phase_form_state
    monkeypatch.setattr(shm_module, "_phase_form_state", lambda *args: tuple(v + 1e-3 for v in original(*args)))
    result = _run(_BASE)
    assert result.status == "failed" and result.errors[0]["code"] == "reference_mismatch"
    assert result.samples == [] and result.final_state is None


def test_hand_state_matches_fixture_independently() -> None:
    for case in _FIXTURE["cases"]:
        p = case["inputs"]
        count = p["sample_count"]
        for index, row in enumerate(case["expected"]):
            t = 0.0 if count == 1 else p["duration"] * index / (count - 1)
            x, v, a = hand_shm_state(p["x0"], p["v0"], p["omega"], t)
            assert _close(x, row["x"]) and _close(v, row["v"]) and _close(a, row["a"]), case["id"]


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda r: r["samples"][2].__setitem__("position", r["samples"][2]["position"] + 1e-6), "reference_mismatch"),
        (lambda r: r["samples"][2].__setitem__("velocity", r["samples"][2]["velocity"] - 1e-6), "reference_mismatch"),
        (lambda r: r["samples"][2].__setitem__("acceleration", r["samples"][2]["acceleration"] * 1.001), "reference_mismatch"),
        (lambda r: r["samples"][1].__setitem__("position_unit", "cm"), "invalid_unit"),
        (lambda r: r["samples"][1].__setitem__("time", 0.5), "sample_grid"),
        (lambda r: r["samples"].pop(), "inconsistent_metadata"),
        (lambda r: r["samples"].insert(1, copy.deepcopy(r["samples"][1])), "duplicated_sample"),
        (lambda r: r["final_state"].__setitem__("position", 0.0), "inconsistent_metadata"),
        (lambda r: r["inputs"]["omega"].__setitem__("unit", "Hz"), "missing_inputs"),
        (lambda r: r["inputs"]["omega"].__setitem__("value", 1.1), "inconsistent_metric"),
        (lambda r: r["inputs"]["x0"].__setitem__("value", 3.000001), "inconsistent_metric"),
        (lambda r: r["inputs"]["omega"].__setitem__("value", -1.0), "inconsistent_metadata"),
        (lambda r: r["derived"]["amplitude"].__setitem__("value", 5.1), "inconsistent_metric"),
        (lambda r: r["derived"]["phase"].__setitem__("value", 0.0), "inconsistent_metric"),
        (lambda r: r["derived"]["period"].__setitem__("value", 6.0), "inconsistent_metric"),
        (lambda r: r["derived"]["peak_speed"].__setitem__("unit", "m"), "invalid_unit"),
        (lambda r: r.__setitem__("derived", None), "missing_metric"),
        (lambda r: r["consistency"].__setitem__("within_tolerance", False), "reference_mismatch"),
        (lambda r: r["provenance"].__setitem__("numerical_integration", True), "inconsistent_metadata"),
        (lambda r: r["provenance"].__setitem__("simulator_version", "d1.3"), "unsupported"),
        (lambda r: r.__setitem__("physical_validity", "assessed"), "overstated"),
        (lambda r: r.__setitem__("assumptions", ["Damped."]), "inconsistent_metadata"),
        (lambda r: r.__setitem__("model", "projectile_motion"), "inconsistent_metadata"),
        (lambda r: r.__setitem__("schema_version", 2), "incompatible_schema"),
    ],
)
def test_audit_rejects_tampered_records(mutate, code: str) -> None:
    record = _record()
    mutate(record)
    assert audit_shm_record(record)["code"] == code


def test_audit_rejects_fabricated_output_on_refusal() -> None:
    refused = _run({**_BASE, "omega": 0.0}).model_dump(mode="json")
    assert audit_shm_record(refused) == {"status": "failed", "code": "invalid_frequency", "observed_error": None}
    refused["samples"] = _record()["samples"]
    assert audit_shm_record(refused)["code"] == "fabricated_output"
