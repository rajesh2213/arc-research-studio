"""D1.3: projectile motion against hand-derived values recorded before the operation was run.

Expected values live in ``datasets/science/d1_3_projectile_known_answer.json``.
They were worked by hand from the closed-form equations and have not been
reviewed by a person. Agreement shows the implementation matches the analytical
model for these inputs; it does not establish empirical accuracy.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from science.constant_acceleration import MAX_NEWTONIAN_SPEED
from science.independent_validation import (
    audit_constant_jerk_record,
    audit_projectile_record,
    audit_simulation_record,
    hand_projectile_state,
)
from science.projectile_motion import (
    MODEL_ASSUMPTIONS,
    ProjectileRequest,
    projectile_peak_speed,
    simulate_projectile_motion,
)
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation

_FIXTURE = json.loads(
    (Path(__file__).resolve().parents[2] / "datasets" / "science" / "d1_3_projectile_known_answer.json").read_text(
        encoding="utf-8"
    )
)
_CASES = {case["id"]: case for case in _FIXTURE["cases"]}
_ATOL = _FIXTURE["tolerance"]["absolute"]
_RTOL = _FIXTURE["tolerance"]["relative"]
_BASE = {"x0": 0.0, "y0": 20.0, "vx0": 5.0, "vy0": 0.0, "g": 10.0, "duration": 2.0, "sample_count": 3}


def _run(inputs: dict, request_id: str = "sim-proj00001", **extra: object):
    return simulate_projectile_motion({"request_id": request_id, **inputs, **extra})


def _close(observed: float, expected: float) -> bool:
    return abs(observed - expected) <= _ATOL + _RTOL * abs(expected)


def test_fixture_is_marked_unreviewed_and_covers_required_cases() -> None:
    assert _FIXTURE["review"]["is_human_review"] is False
    assert _FIXTURE["review"]["status"] == "not_reviewed"
    labels = " ".join(case["label"] for case in _FIXTURE["cases"])
    for required in ("horizontal", "oblique", "returning", "downward", "zero duration", "zero horizontal", "changes sign"):
        assert required in labels
    assert _FIXTURE["model"]["units"] == {"time": "s", "position": "m", "velocity": "m/s", "acceleration": "m/s^2"}


def test_fixture_expected_rows_satisfy_the_equations_by_independent_arithmetic() -> None:
    for case in _FIXTURE["cases"]:
        p = case["inputs"]
        for row in case["expected"]:
            t = row["t"]
            assert _close(p["x0"] + p["vx0"] * t, row["x"]), case["id"]
            assert _close(p["y0"] + p["vy0"] * t - p["g"] * t * t / 2, row["y"]), case["id"]
            assert row["vx"] == p["vx0"], case["id"]
            assert _close(p["vy0"] - p["g"] * t, row["vy"]), case["id"]


@pytest.mark.parametrize("case_id", sorted(_CASES))
def test_operation_matches_hand_derived_values(case_id: str) -> None:
    case = _CASES[case_id]
    result = _run(case["inputs"])
    assert result.status == "completed", result.errors
    assert len(result.samples) == len(case["expected"])
    for sample, row in zip(result.samples, case["expected"]):
        assert sample.time == pytest.approx(row["t"], abs=1e-15)
        for key in ("x", "y", "vx", "vy"):
            assert _close(getattr(sample, key), row[key]), (case_id, row["t"], key, getattr(sample, key), row[key])
        assert sample.ax == 0.0 and sample.ay == -case["inputs"]["g"]
        assert (sample.time_unit, sample.position_unit, sample.velocity_unit, sample.acceleration_unit) == (
            "s", "m", "m/s", "m/s^2",
        )
    assert audit_projectile_record(result.model_dump(mode="json"))["status"] == "matched"


def test_vertical_velocity_changes_sign_and_horizontal_velocity_stays_fixed() -> None:
    result = _run(_CASES["pm006"]["inputs"])
    signs = [math.copysign(1.0, sample.vy) for sample in result.samples]
    assert signs[0] == 1.0 and signs[-1] == -1.0
    assert {sample.vx for sample in result.samples} == {-6.0}
    upward = _run(_CASES["pm003"]["inputs"])
    assert {sample.x for sample in upward.samples} == {2.0}


@pytest.mark.parametrize("refusal", _FIXTURE["refusals"], ids=lambda item: item["id"])
def test_unsupported_requests_are_refused_without_samples(refusal: dict) -> None:
    result = _run({**_BASE, **refusal["change"]})
    assert result.status == "failed" and result.executed is False
    assert result.samples == []
    assert result.errors[0]["code"] == refusal["code"]


@pytest.mark.parametrize("key", ["x0", "y0", "vx0", "vy0", "g", "duration"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_inputs_are_refused(key: str, value: float) -> None:
    result = _run({**_BASE, key: value})
    assert result.executed is False and result.errors[0]["code"] == "non_finite"


@pytest.mark.parametrize("value", ["10", None, [0.0, -9.81], {"value": 9.81}])
def test_gravity_must_be_a_plain_number(value: object) -> None:
    result = _run({**_BASE, "g": value})
    assert result.executed is False and result.errors[0]["code"] == "malformed"


def test_duration_and_sample_count_follow_existing_conventions() -> None:
    assert _run({**_BASE, "duration": 0.0, "sample_count": 2}).errors[0]["code"] == "invalid_duration"
    assert _run({**_BASE, "duration": 2_000_000.0}).errors[0]["code"] == "limit_exceeded"
    assert _run({**_BASE, "sample_count": 2.0}).errors[0]["code"] == "malformed"
    assert _run({**_BASE, "sample_count": True}).errors[0]["code"] == "malformed"
    single = _run({**_BASE, "sample_count": 1})
    assert single.status == "completed" and [sample.time for sample in single.samples] == [0.0]


def test_envelope_uses_the_interval_peak_not_the_samples() -> None:
    assert projectile_peak_speed(3.0, 4.0, 10.0, 0.0) == 5.0
    assert projectile_peak_speed(3.0, 4.0, 10.0, 0.8) == 5.0
    assert projectile_peak_speed(0.0, 0.0, 10.0, 2.0) == 20.0
                                                                                         
    refused = _run({**_BASE, "vx0": 0.0, "g": 1_000_000.0, "duration": 4.0, "sample_count": 1})
    assert refused.errors[0]["code"] == "outside_model_envelope"
    below = 0.99 * MAX_NEWTONIAN_SPEED / 1_000_000.0
    assert _run({**_BASE, "vx0": 0.0, "g": 1_000_000.0, "duration": below}).status == "completed"
    typed = ProjectileRequest(request_id="sim-proj00002", **{**_BASE, "vx0": 0.0, "g": 1_000_000.0, "duration": 4.0})
    assert simulate_projectile_motion(typed).errors[0]["code"] == "outside_model_envelope"


def test_results_keep_assumptions_units_and_non_claims() -> None:
    result = _run(_CASES["pm002"]["inputs"], assumptions=["Launch from level ground."])
    record = result.model_dump(mode="json")
    assert tuple(record["assumptions"][:4]) == MODEL_ASSUMPTIONS
    assert record["assumptions"][4] == "Launch from level ground."
    assert record["inputs"]["g"] == {"value": 10.0, "unit": "m/s^2"}
    assert record["physical_validity"] == "not_assessed"
    assert record["scientific_discovery"] == "not_established"
    assert record["hypothesis_established"] is False and record["hypothesis_confirmation"] is False
    assert record["experiment_execution_budget"] == 0 and record["experiment_executed"] is False
    assert record["numerical_integration"] is False
    assert record["provenance"]["dimensional_valid"] is True
    assert record["provenance"]["gravity_direction"] == "negative_y"
    assert record["result_id"] == "projres-proj00001"


def test_operation_is_registered_and_secrets_are_refused() -> None:
    assert COMPUTATION_OPERATIONS["simulate_projectile_motion"] is simulate_projectile_motion
    via_registry = run_registered_computation("simulate_projectile_motion", {"request_id": "sim-proj00003", **_BASE})
    assert via_registry.status == "completed"
    secret = _run(_BASE, question="use sk-not-a-real-key")
    assert secret.executed is False and secret.errors[0]["code"] == "malformed" and "sk-" not in str(secret.model_dump())


def _mutated(change) -> dict:
    record = _run(_CASES["pm006"]["inputs"]).model_dump(mode="json")
    change(record)
    return record


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda r: r["samples"][2].update(y=r["samples"][2]["y"] + 1e-6), "reference_mismatch"),
        (lambda r: r["samples"][4].update(vx=-5.0), "reference_mismatch"),
        (lambda r: r["samples"][1].update(ay=-9.8), "reference_mismatch"),
        (lambda r: r["samples"][1].update(ax=0.1), "reference_mismatch"),
        (lambda r: r["inputs"]["g"].update(value=9.8), "reference_mismatch"),
        (lambda r: r["inputs"]["g"].update(unit="m/s"), "missing_inputs"),
        (lambda r: r["samples"].pop(), "missing_sample"),
        (lambda r: r["samples"].reverse(), "reordered_sample"),
        (lambda r: r["samples"][0].update(position_unit="ft"), "invalid_unit"),
        (lambda r: r["samples"][0].pop("vy"), "missing_quantity"),
        (lambda r: r.update(physical_validity="established"), "overstated"),
        (lambda r: r["assumptions"].pop(2), "inconsistent_metadata"),
        (lambda r: r["provenance"].update(y_formula="y0 + vy0*t"), "inconsistent_metadata"),
        (lambda r: r["provenance"].update(simulator_version="d1.4"), "unsupported"),
    ],
)
def test_audit_rejects_tampered_records(change, code: str) -> None:
    decision = audit_projectile_record(_mutated(change))
    assert decision["status"] != "matched"
    assert decision["code"] == code


def test_audit_and_hand_state_do_not_call_the_operation() -> None:
    assert hand_projectile_state(0.0, 20.0, 5.0, 0.0, 10.0, 2.0) == (10.0, 0.0, 5.0, -20.0, 0.0, -10.0)
    refused = _run({**_BASE, "drag_coefficient": 0.3}).model_dump(mode="json")
    assert audit_projectile_record(refused) == {"status": "failed", "code": "unsupported_model", "observed_error": None}


def test_records_cannot_be_relabelled_between_operations() -> None:
    record = _run(_BASE).model_dump(mode="json")
    assert audit_constant_jerk_record(record)["status"] == "rejected"
    assert audit_simulation_record(record)["status"] != "matched"
    disguised = copy.deepcopy(record)
    disguised["model"] = "constant_jerk"
    assert audit_projectile_record(disguised)["code"] == "inconsistent_metadata"
