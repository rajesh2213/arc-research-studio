"""D1.3.1: projectile sensitivity and bounded-interval evaluation through C4.

Expected values were worked by hand from x = x0 + vx0*t, y = y0 + vy0*t - g*t^2/2,
vx = vx0, vy = vy0 - g*t before running the evaluator. They have not been
reviewed by a person.

C4 runs use the template controls x0 = y0 = 0, g = 9.81 m/s^2, T = 1 s, two samples.
The candidate is vx0 = 3 m/s, vy0 = 4 m/s.

- vx0 swept over 1, 3, 5 m/s: final x = vx0*T = 1, 3, 5 m and final vx = 1, 3, 5 m/s.
  Final y = 4 - 4.905 = -0.905 m and final vy = 4 - 9.81 = -5.81 m/s at every point.
  dx/dvx0 = T = 1 s, dvx/dvx0 = 1, and the y outputs do not change.
- vy0 swept over 0, 3, 6, 9, 12 m/s: final y = vy0 - 4.905 = -4.905, -1.905, 1.095, 4.095, 7.095 m.
  Final vy = vy0 - 9.81 = -9.81, -6.81, -3.81, -0.81, 2.19 m/s, so it changes sign between 9 and 12.
  dy/dvy0 = T = 1 s, dvy/dvy0 = 1, the relative change in y is 12/4.905, and x = 3 m and vx = 3 m/s stay fixed.

T = 1 s cannot separate a slope of T from a slope of 1, so the reporter is also run
directly with x0 = 1 m, y0 = 0, g = 9.8 m/s^2, T = 2.5 s, and three samples:
- vx0 over -4, 0, 4 m/s gives final x = 1 + 2.5*vx0 = -9, 1, 11 m, so dx/dvx0 = 2.5 s.
- vy0 over 0, 5, 10 m/s gives final y = 2.5*vy0 - 30.625 = -30.625, -18.125, -5.625 m
  and final vy = vy0 - 24.5 = -24.5, -19.5, -14.5 m/s, so dy/dvy0 = 2.5 s and dvy/dvy0 = 1.

Every tolerance is 1e-12 absolute. Inputs and outputs here are at most a few tens,
and each closed-form value takes a handful of rounded operations.
"""

from __future__ import annotations

import copy
import math

import pytest

import science.registry as registry
from persistence.manifest import build_run_manifest
from persistence.service import ResearchPersistenceService
from science.evaluation import _projectile_sensitivity, _projectile_uncertainty, evaluate_experiment
from science.independent_validation import audit_evaluation_record
from science.projectile_motion import ProjectileResult
from test_projectile_integration import _RUN, _evaluate, _repository, _spec

_TOL = 1e-12
_OUTPUT_UNITS = {"final_x_position": "m", "final_y_position": "m", "final_x_velocity": "m/s", "final_y_velocity": "m/s"}


def _sweep(parameter: str, lower: float, upper: float, samples: int, unit: str = "m/s") -> dict:
    return {"parameter": parameter, "lower": lower, "upper": upper, "samples": samples, "unit": unit}


def _column(points: list[dict], key: str) -> list[float]:
    return [point[key] for point in points]


def _estimates(result) -> dict[str, dict]:
    return {item["output"]: item for item in result.sensitivity["estimates"]}


def test_vx0_sweep_changes_only_horizontal_outputs() -> None:
    result = _evaluate(sensitivity=_sweep("vx0", 1.0, 5.0, 3), uncertainty=_sweep("vx0", 2.0, 4.0, 2))
    assert result.status == "completed", result.errors
    points = result.sensitivity["samples"]
    assert _column(points, "input") == [1.0, 3.0, 5.0]
    assert _column(points, "final_x_position") == pytest.approx([1.0, 3.0, 5.0], abs=_TOL)
    assert _column(points, "final_x_velocity") == pytest.approx([1.0, 3.0, 5.0], abs=_TOL)
    assert _column(points, "final_y_position") == pytest.approx([-0.905] * 3, abs=_TOL)
    assert _column(points, "final_y_velocity") == pytest.approx([-5.81] * 3, abs=_TOL)
    estimates = _estimates(result)
    assert estimates["final_x_position"]["finite_difference"] == pytest.approx(1.0, abs=_TOL)
    assert estimates["final_x_position"]["absolute_output_change"] == pytest.approx(4.0, abs=_TOL)
    assert estimates["final_x_position"]["relative_output_change"] == pytest.approx(4.0, abs=_TOL)
    assert estimates["final_x_velocity"]["finite_difference"] == pytest.approx(1.0, abs=_TOL)
    assert estimates["final_y_position"]["finite_difference"] == pytest.approx(0.0, abs=_TOL)
    assert estimates["final_y_velocity"]["finite_difference"] == pytest.approx(0.0, abs=_TOL)
    observed = result.uncertainty["observed"]
    assert (observed["final_x_position"]["minimum"], observed["final_x_position"]["maximum"]) == pytest.approx((2.0, 4.0), abs=_TOL)
    assert (observed["final_y_velocity"]["minimum"], observed["final_y_velocity"]["maximum"]) == pytest.approx((-5.81, -5.81), abs=_TOL)
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_vy0_sweep_changes_vertical_position_and_time_dependent_velocity() -> None:
    result = _evaluate(sensitivity=_sweep("vy0", 0.0, 12.0, 5))
    assert result.status == "completed", result.errors
    points = result.sensitivity["samples"]
    assert _column(points, "final_y_position") == pytest.approx([-4.905, -1.905, 1.095, 4.095, 7.095], abs=_TOL)
    assert _column(points, "final_y_velocity") == pytest.approx([-9.81, -6.81, -3.81, -0.81, 2.19], abs=_TOL)
    assert _column(points, "final_x_position") == pytest.approx([3.0] * 5, abs=_TOL)
    assert _column(points, "final_x_velocity") == pytest.approx([3.0] * 5, abs=_TOL)
    sweep_runs = [run for run in result.runs if run["role"] == "sensitivity"]
    for run, vy0 in zip(sweep_runs, [0.0, 3.0, 6.0, 9.0, 12.0]):
        assert [sample["vy"] for sample in run["samples"]] == pytest.approx([vy0, vy0 - 9.81], abs=_TOL)
    estimates = _estimates(result)
    assert estimates["final_y_position"]["finite_difference"] == pytest.approx(1.0, abs=_TOL)
    assert estimates["final_y_position"]["relative_output_change"] == pytest.approx(12.0 / 4.905, abs=_TOL)
    assert estimates["final_y_velocity"]["finite_difference"] == pytest.approx(1.0, abs=_TOL)
    assert estimates["final_x_position"]["absolute_output_change"] == pytest.approx(0.0, abs=_TOL)
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def _direct_request() -> dict:
    return {"template_id": "projectile_motion", "template_version": "1", "absolute_tolerance": 1e-8, "relative_tolerance": 1e-8}


_LONG = {"x0": 1.0, "y0": 0.0, "vx0": 3.0, "vy0": 0.0, "g": 9.8, "duration": 2.5, "sample_count": 3.0}


def test_slopes_equal_the_duration_when_it_is_not_one_second() -> None:
    report, runs, error = _projectile_sensitivity(dict(_LONG), _sweep("vx0", -4.0, 4.0, 3), _direct_request())
    assert error is None and len(runs) == 3
    assert _column(report["samples"], "final_x_position") == pytest.approx([-9.0, 1.0, 11.0], abs=_TOL)
    assert {item["output"]: item["finite_difference"] for item in report["estimates"]}["final_x_position"] == pytest.approx(2.5, abs=_TOL)
    report, _, error = _projectile_sensitivity(dict(_LONG), _sweep("vy0", 0.0, 10.0, 3), _direct_request())
    assert error is None
    assert _column(report["samples"], "final_y_position") == pytest.approx([-30.625, -18.125, -5.625], abs=_TOL)
    assert _column(report["samples"], "final_y_velocity") == pytest.approx([-24.5, -19.5, -14.5], abs=_TOL)
    slopes = {item["output"]: item for item in report["estimates"]}
    assert slopes["final_y_position"]["finite_difference"] == pytest.approx(2.5, abs=_TOL)
    assert slopes["final_y_position"]["sensitivity_unit"] == "m/(m/s)"
    assert slopes["final_y_velocity"]["finite_difference"] == pytest.approx(1.0, abs=_TOL)
    assert slopes["final_x_position"]["finite_difference"] == pytest.approx(0.0, abs=_TOL)


def test_outputs_carry_units_and_the_varied_parameter() -> None:
    result = _evaluate(sensitivity=_sweep("vy0", 0.0, 12.0, 3), uncertainty=_sweep("vy0", 0.0, 2.0, 2))
    for point in [*result.sensitivity["samples"], *result.uncertainty["evaluated_points"]]:
        assert point["input_parameter"] == "vy0" and point["input_unit"] == "m/s"
        assert point["output_units"] == _OUTPUT_UNITS
    for item in result.sensitivity["estimates"]:
        assert item["input_parameter"] == "vy0" and item["input_unit"] == "m/s"
        assert item["output_unit"] == _OUTPUT_UNITS[item["output"]]
        assert item["sensitivity_unit"] == f"{_OUTPUT_UNITS[item['output']]}/(m/s)"
    assert {name: row["unit"] for name, row in result.uncertainty["observed"].items()} == _OUTPUT_UNITS
    assert result.sensitivity["held_fixed"] == ["duration", "g", "sample_count", "vx0", "x0", "y0"]
    assert "final_position" not in result.sensitivity["samples"][0]
    assert "observed_final_position" not in result.uncertainty


def test_every_run_uses_the_projectile_operation_and_controls_stay_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = registry.run_registered_computation
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name) or original(name, req))
    result = _evaluate(sensitivity=_sweep("vx0", 1.0, 5.0, 3), uncertainty=_sweep("vx0", 2.0, 4.0, 2))
    assert calls == ["simulate_projectile_motion"] * 7
    candidate = result.runs[1]["configuration"]
    for run in result.runs[2:]:
        assert {key: value for key, value in run["configuration"].items() if key != "vx0"} == {
            key: value for key, value in candidate.items() if key != "vx0"
        }
    assert [run["role"] for run in result.runs] == ["baseline", "candidate", *["sensitivity"] * 3, *["uncertainty"] * 2]


def test_reports_keep_the_non_claims() -> None:
    result = _evaluate(sensitivity=_sweep("vx0", 1.0, 5.0, 3), uncertainty=_sweep("vx0", 2.0, 4.0, 2))
    assert result.sensitivity["global_sensitivity"] is False
    assert result.sensitivity["interpretation"] == "parameter_sensitivity_under_stated_model"
    assert result.sensitivity["physical_validity"] == "not_assessed"
    uncertainty = result.uncertainty
    assert uncertainty["distribution"] is None and uncertainty["probability"] is None
    assert uncertainty["confidence_interval"] is None and uncertainty["global_bounds"] is False
    assert uncertainty["physical_validity"] == "not_assessed" and uncertainty["real_world_prediction"] is False
    assert uncertainty["interpretation"] == "declared_input_interval_under_stated_model"
    assert result.provenance["physical_validity"] == "not_assessed"
    assert result.hypothesis_established is False and result.hypothesis_confirmation is False
    assert result.experiment_execution_budget == 0 and result.experiment_executed is False
    assert "A passing comparison leaves the hypothesis proposed." in result.warnings
    assert "An interval is not a probability distribution." in result.warnings


def test_identical_settings_reproduce_and_changed_sweeps_do_not() -> None:
    sweep = {"sensitivity": _sweep("vy0", 0.0, 12.0, 5)}
    first, second = _evaluate(**sweep), _evaluate(**sweep)
    assert first.result_fingerprint == second.result_fingerprint
    assert first.request_fingerprint == second.request_fingerprint
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    changed = _evaluate(sensitivity=_sweep("vy0", 0.0, 12.0, 4))
    assert changed.request_fingerprint != first.request_fingerprint
    assert changed.result_fingerprint != first.result_fingerprint


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"sensitivity": _sweep("g", 9.0, 10.0, 2, "m/s^2")}, "unsupported"),
        ({"sensitivity": _sweep("x0", 0.0, 1.0, 2, "m")}, "unsupported"),
        ({"sensitivity": _sweep("duration", 1.0, 2.0, 2, "s")}, "unsupported"),
        ({"sensitivity": _sweep("drag", 0.0, 1.0, 2, "1")}, "unsupported"),
        ({"uncertainty": _sweep("g", 9.0, 10.0, 2, "m/s^2")}, "unsupported"),
        ({"sensitivity": _sweep("vx0", 0.0, 1.0, 2, "m")}, "invalid_unit"),
        ({"sensitivity": _sweep("vx0", 0.0, 1.0, 6)}, "limit_exceeded"),
        ({"sensitivity": _sweep("vx0", 0.0, 1.0, 1)}, "limit_exceeded"),
        ({"sensitivity": _sweep("vx0", 2.0, 1.0, 2)}, "invalid_range"),
        ({"sensitivity": _sweep("vx0", 1.0, 1.0, 2)}, "invalid_range"),
        ({"sensitivity": _sweep("vx0", 0.0, 2_000_000.0, 2)}, "invalid_range"),
        ({"sensitivity": _sweep("vx0", math.nan, 1.0, 2)}, "non_finite"),
        ({"sensitivity": _sweep("vx0", 0.0, math.inf, 2)}, "non_finite"),
        ({"sensitivity": {**_sweep("vx0", 0.0, 1.0, 2), "samples": True}}, "malformed"),
        ({"sensitivity": _sweep("vx0", 0.0, 1.0, 2), "uncertainty": _sweep("vy0", 0.0, 1.0, 2)}, "limit_exceeded"),
        ({"sensitivity": _sweep("vy0", 0.0, 12.0, 5), "uncertainty": _sweep("vy0", 0.0, 1.0, 2)}, "limit_exceeded"),
        ({"uncertainty": {**_sweep("vx0", 0.0, 1.0, 2), "distribution": "normal"}}, "unsupported"),
        ({"uncertainty": {**_sweep("vx0", 0.0, 1.0, 2), "probability": 0.95}}, "unsupported"),
        ({"uncertainty": {**_sweep("vx0", 0.0, 1.0, 2), "standard_deviation": 0.1}}, "malformed"),
    ],
)
def test_invalid_sweeps_are_refused_before_any_run(overrides: dict, code: str, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name))
    result = _evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    assert result.errors[0]["code"] == code
    assert calls == []


def test_out_of_envelope_sweep_points_never_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name))
    fast = {**_LONG, "g": 1_000_000.0, "duration": 4.0, "sample_count": 2.0}
    report, runs, error = _projectile_sensitivity(fast, _sweep("vy0", 0.0, 1.0, 2), _direct_request())
    assert (report, runs, error) == (None, [], ("input_validation", "outside_model_envelope"))
    collected: list[dict] = []
    assert _projectile_uncertainty(fast, _sweep("vx0", 0.0, 1.0, 2), _direct_request(), collected) == (
        "input_validation",
        "outside_model_envelope",
    )
    assert collected == [] and calls == []


def test_corrupted_sweep_output_is_caught_and_not_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        result = original(name, request)
        if not request["request_id"].startswith("sim-c4sens000002"):
            return result
        dumped = result.model_dump(mode="json")
        dumped["samples"][-1]["x"] += 1e-3
        return ProjectileResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    result = _evaluate(sensitivity=_sweep("vx0", 1.0, 5.0, 3))
    assert result.status == "failed" and result.failure_stage == "reference_check"
    assert result.errors[0]["code"] == "reference_mismatch"
    assert result.sensitivity is None and result.comparisons == []
    assert result.runs[-1]["samples"] == [] and result.runs[-1]["error"] == "reference_mismatch"


def _swept_record() -> dict:
    return _evaluate(sensitivity=_sweep("vx0", 1.0, 5.0, 3), uncertainty=_sweep("vx0", 2.0, 4.0, 2)).model_dump(mode="json")


def _set(path: tuple, value: object):
    def change(record: dict) -> None:
        target = record
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value(target[path[-1]]) if callable(value) else value

    return change


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (_set(("sensitivity", "samples", 1, "final_x_position"), lambda v: v + 1e-3), "inconsistent_metric"),
        (_set(("sensitivity", "samples", 1, "final_y_velocity"), lambda v: v + 1e-3), "inconsistent_metric"),
        (_set(("sensitivity", "samples", 1, "input"), 3.5), "inconsistent_metric"),
        (_set(("sensitivity", "samples", 0, "input_parameter"), "vy0"), "inconsistent_metadata"),
        (_set(("sensitivity", "samples", 0, "output_units", "final_x_position"), "m/s"), "invalid_unit"),
        (_set(("sensitivity", "estimates", 0, "finite_difference"), lambda v: v * 2), "inconsistent_metric"),
        (_set(("sensitivity", "estimates", 0, "output_unit"), "m/s"), "invalid_unit"),
        (_set(("sensitivity", "estimates", 2, "input_parameter"), "vy0"), "inconsistent_metadata"),
        (_set(("sensitivity", "parameter"), "g"), "unsupported"),
        (_set(("sensitivity", "global_sensitivity"), True), "overstated"),
        (_set(("sensitivity", "physical_validity"), "established"), "overstated"),
        (_set(("uncertainty", "observed", "final_x_position", "maximum"), 4.5), "inconsistent_metric"),
        (_set(("uncertainty", "observed", "final_y_position", "unit"), "m/s"), "invalid_unit"),
        (_set(("uncertainty", "observed", "final_x_velocity", "kind"), "global_bound"), "overstated"),
        (_set(("uncertainty", "distribution"), "normal"), "unsupported"),
        (_set(("uncertainty", "confidence_interval"), [2.0, 4.0]), "unsupported"),
        (_set(("uncertainty", "real_world_prediction"), True), "overstated"),
        (_set(("uncertainty", "lower"), 1.0), "inconsistent_metric"),
        (_set(("uncertainty", "evaluated_points", 0, "final_x_position"), lambda v: v - 1e-3), "inconsistent_metric"),
        (_set(("runs", 3, "configuration", "y0"), 1.0), "reference_mismatch"),
        (_set(("runs", 3, "samples", 1, "x"), lambda v: v + 1e-3), "reference_mismatch"),
    ],
)
def test_evaluation_audit_rejects_tampered_sweeps(change, code: str) -> None:
    record = _swept_record()
    change(record)
    checked = audit_evaluation_record(record)
    assert checked["status"] != "matched" and checked["code"] == code


def test_evaluation_audit_rejects_dropped_or_unreported_sweep_runs() -> None:
    record = _swept_record()
    dropped = copy.deepcopy(record)
    del dropped["runs"][3]
    assert audit_evaluation_record(dropped)["code"] == "inconsistent_metadata"
    unreported = copy.deepcopy(record)
    unreported["sensitivity"] = None
    assert audit_evaluation_record(unreported)["code"] == "inconsistent_metadata"


def test_constant_acceleration_and_jerk_sweeps_keep_their_reports() -> None:
    from test_constant_jerk_evaluation import _evaluate as jerk_evaluate
    from test_evaluation import _evaluate as accel_evaluate

    for result in (accel_evaluate(), jerk_evaluate()):
        assert result.status == "completed", result.errors
        assert {item["output"] for item in result.sensitivity["estimates"]} == {"final_position", "final_velocity"}
        assert "observed_final_position" in result.uncertainty and "observed" not in result.uncertainty
        assert "physical_validity" not in result.provenance
        assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_swept_evaluation_round_trips_and_reruns_through_sqlite() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    spec = _spec()
    overrides = {"sensitivity": _sweep("vy0", 0.0, 12.0, 5)}
    evaluation = _evaluate(spec, **overrides)
    payload = evaluation.model_dump(mode="json")
    service.repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(_RUN, payload, task_id="step-experiment")
    artifacts = service.repository.list_artifacts(_RUN)
    stored = artifacts["evaluations"][0]["payload"]
    assert stored == payload and audit_evaluation_record(stored)["status"] == "matched"
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Projectile?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )["manifest"]
    assert manifest["sampling"] == {"strategy": "linspace_endpoints"}
    request = {
        "evaluation_id": "eval-d1300001",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": "projectile_motion",
        "template_version": "1",
        "simulator_version": "d1.3",
        "metrics": list(_OUTPUT_UNITS),
        "baseline": [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
        **overrides,
    }
    assert evaluate_experiment({"specification": spec, "request": request}).result_fingerprint == payload["result_fingerprint"]
    rerun = service.compare_evaluation_rerun(_RUN, request, spec.model_dump(mode="json"), stored)
    assert rerun["status"] == "outputs_match" and rerun["execution_reproduced"] is True
