"""D1.3.2: every C4 sweep point must be tied to exactly one audited run.

Each case mutates one part of an otherwise valid record from the constant-acceleration,
constant-jerk, or projectile evaluator. The valid records come from the existing tests,
whose expected values were derived by hand. Every record holds a baseline, a candidate,
three sensitivity runs, and two interval runs. Tampered runs that must stay
self-consistent are recomputed through the registered operation, so the run-level
audit passes and only the association checks can catch them.
"""

from __future__ import annotations

import copy
import functools
from typing import Any, Callable

import pytest

from science import evaluation
from science.independent_validation import audit_evaluation_record, canonical_fingerprint
from test_constant_jerk_evaluation import _evaluate as jerk_evaluate
from test_evaluation import _evaluate as accel_evaluate
from test_projectile_sweeps import _swept_record as projectile_record

_TOLERANCES = {"absolute_tolerance": 1e-8, "relative_tolerance": 1e-8}
_OPS: dict[str, dict[str, Any]] = {
    "constant_acceleration": {
        "record": lambda: accel_evaluate().model_dump(mode="json"),
        "run": evaluation._run,
        "parameter": "acceleration",
        "fixed": "x0",
        "outputs": ("final_position", "final_velocity"),
        "observed": lambda report: report["observed_final_position"],
        "point_unit": ("position_unit",),
    },
    "constant_jerk": {
        "record": lambda: jerk_evaluate().model_dump(mode="json"),
        "run": evaluation._run_jerk,
        "parameter": "jerk",
        "fixed": "x0",
        "outputs": ("final_position", "final_velocity"),
        "observed": lambda report: report["observed_final_position"],
        "point_unit": ("position_unit",),
    },
    "projectile_motion": {
        "record": projectile_record,
        "run": evaluation._run_projectile,
        "parameter": "vx0",
        "fixed": "y0",
        "outputs": ("final_x_position", "final_y_position", "final_x_velocity", "final_y_velocity"),
        "observed": lambda report: report["observed"]["final_x_position"],
        "point_unit": ("output_units", "final_x_position"),
    },
}


@functools.lru_cache(maxsize=None)
def _cached(name: str) -> dict:
    return _OPS[name]["record"]()


def _record(name: str) -> dict:
    record = copy.deepcopy(_cached(name))
    assert [run["role"] for run in record["runs"]] == ["baseline", "candidate", *["sensitivity"] * 3, *["uncertainty"] * 2]
    return record


def _rerun(name: str, record: dict, index: int, **change: float) -> dict:
    """Recompute run ``index`` through the registered operation with changed settings."""
    old = record["runs"][index]
    change = {key: old["configuration"][key] + value if key == _OPS[name]["fixed"] else value for key, value in change.items()}
    run = _OPS[name]["run"](old["role"], {**old["configuration"], **change}, old["request_id"].removeprefix("sim-"), _TOLERANCES)
    return evaluation._public_run(run)


def _rejected(record: dict, code: str | None = None) -> None:
    checked = audit_evaluation_record(record)
    assert checked["status"] in {"rejected", "failed", "unverifiable"}, checked
    assert checked["code"], checked
    if code is not None:
        assert checked["code"] == code, checked


@pytest.mark.parametrize("name", list(_OPS))
def test_valid_swept_records_still_pass(name: str) -> None:
    assert audit_evaluation_record(_record(name))["status"] == "matched"


def _swap_results(name: str, record: dict) -> None:
    runs = record["runs"]
    keep = ("role", "request_id")
    first = {key: value for key, value in runs[2].items() if key not in keep}
    second = {key: value for key, value in runs[3].items() if key not in keep}
    runs[2].update(second)
    runs[3].update(first)


def _swap_runs(name: str, record: dict) -> None:
    runs = record["runs"]
    runs[2], runs[3] = runs[3], runs[2]


def _swap_point_outputs(name: str, record: dict) -> None:
    samples = record["sensitivity"]["samples"]
    for metric in _OPS[name]["outputs"]:
        samples[0][metric], samples[1][metric] = samples[1][metric], samples[0][metric]


def _duplicate_run(name: str, record: dict) -> None:
    record["runs"].insert(3, copy.deepcopy(record["runs"][2]))


def _missing_run(name: str, record: dict) -> None:
    del record["runs"][4]


def _unexpected_run(name: str, record: dict) -> None:
    extra = copy.deepcopy(record["runs"][4])
    extra["request_id"] = "sim-c4sens000004"
    record["runs"].insert(5, extra)


def _relabel_role(name: str, record: dict) -> None:
    record["runs"][5]["role"] = "exploration"


def _rename_request(name: str, record: dict) -> None:
    record["runs"][3]["request_id"] = "sim-c4sens000009"


def _shift_inputs(name: str, record: dict) -> None:
    for point in record["sensitivity"]["samples"]:
        point["input"] += 0.5


def _shift_interval_inputs(name: str, record: dict) -> None:
    report = record["uncertainty"]
    for point in report["evaluated_points"]:
        point["input"] += 0.5
    report["lower"] += 0.5
    report["upper"] += 0.5


def _move_fixed_control(name: str, record: dict) -> None:
    op = _OPS[name]
    run = _rerun(name, record, 3, **{op["fixed"]: 1.0})
    assert run["error"] is None
    record["runs"][3] = run
    for metric in op["outputs"]:
        record["sensitivity"]["samples"][1][metric] = run[metric]


def _move_fixed_interval_control(name: str, record: dict) -> None:
    op = _OPS[name]
    runs = [_rerun(name, record, index, **{op["fixed"]: 1.0}) for index in (5, 6)]
    record["runs"][5:7] = runs
    points = record["uncertainty"]["evaluated_points"]
    for point, run in zip(points, runs):
        for metric in op["outputs"]:
            point[metric] = run[metric]
    for metric in op["outputs"]:
        values = [point[metric] for point in points]
        target = record["uncertainty"].get("observed", record["uncertainty"])
        key = metric if "observed" in record["uncertainty"] else f"observed_{metric}"
        if key in target:
            target[key].update(minimum=min(values), maximum=max(values))


def _refused_run(name: str, record: dict) -> None:
    run = _rerun(name, record, 3, duration=-1.0)
    assert run["error"] == "simulation_failed" and run["samples"] == []
    record["runs"][3] = run


def _refused_status(name: str, record: dict) -> None:
    record["runs"][3]["status"] = "refused"
    record["runs"][3]["executed"] = False


def _tamper_metric(name: str, record: dict) -> None:
    record["sensitivity"]["samples"][1][_OPS[name]["outputs"][0]] += 1e-3


def _tamper_interval_metric(name: str, record: dict) -> None:
    record["uncertainty"]["evaluated_points"][0][_OPS[name]["outputs"][0]] -= 1e-3


def _tamper_point_unit(name: str, record: dict) -> None:
    target = record["sensitivity"]["samples"][1]
    *path, last = _OPS[name]["point_unit"]
    for key in path:
        target = target[key]
    target[last] = "km"


def _tamper_estimate(key: str, value: Callable[[Any], Any]) -> Callable[[str, dict], None]:
    def change(name: str, record: dict) -> None:
        estimate = record["sensitivity"]["estimates"][0]
        estimate[key] = value(estimate[key])

    return change


def _drop_estimate(name: str, record: dict) -> None:
    record["sensitivity"]["estimates"].pop()


def _duplicate_estimate(name: str, record: dict) -> None:
    estimates = record["sensitivity"]["estimates"]
    estimates[-1] = copy.deepcopy(estimates[0])


def _tamper_lower(name: str, record: dict) -> None:
    record["uncertainty"]["lower"] -= 1.0


def _tamper_upper(name: str, record: dict) -> None:
    record["uncertainty"]["upper"] += 1.0


def _tamper_observed(name: str, record: dict) -> None:
    _OPS[name]["observed"](record["uncertainty"])["maximum"] += 1.0


def _tamper_interval_unit(name: str, record: dict) -> None:
    record["uncertainty"]["unit"] = "km"


def _relabel_parameter(name: str, record: dict) -> None:
    record["sensitivity"]["parameter"] = "drag"


def _extra_report_field(name: str, record: dict) -> None:
    record["sensitivity"]["confirmed"] = True


def _tamper_comparison(name: str, record: dict) -> None:
    row = record["comparisons"][0]
    row["candidate_value"] += 1.0
    row["absolute_difference"] = evaluation.absolute_difference(row["candidate_value"], row["baseline_value"])
    row["relative_difference"] = evaluation.relative_difference(row["candidate_value"], row["baseline_value"])


def _duplicate_comparison(name: str, record: dict) -> None:
    record["comparisons"].append(copy.deepcopy(record["comparisons"][0]))


def _tamper_fingerprint(name: str, record: dict) -> None:
    record["result_fingerprint"] = "0" * 64


def _confirm_in_provenance(name: str, record: dict) -> None:
    record["provenance"]["hypothesis_confirmation"] = True


@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (_swap_results, "inconsistent_metadata"),
        (_swap_runs, "inconsistent_metadata"),
        (_swap_point_outputs, "inconsistent_metric"),
        (_duplicate_run, "inconsistent_metadata"),
        (_missing_run, "inconsistent_metadata"),
        (_unexpected_run, "inconsistent_metadata"),
        (_relabel_role, "inconsistent_metadata"),
        (_rename_request, "inconsistent_metadata"),
        (_shift_inputs, "inconsistent_metadata"),
        (_shift_interval_inputs, "inconsistent_metadata"),
        (_move_fixed_control, "inconsistent_metadata"),
        (_move_fixed_interval_control, "inconsistent_metadata"),
        (_refused_run, "simulation_failed"),
        (_refused_status, "simulation_failed"),
        (_tamper_metric, "inconsistent_metric"),
        (_tamper_interval_metric, "inconsistent_metric"),
        (_tamper_point_unit, "invalid_unit"),
        (_tamper_estimate("output_unit", lambda value: "km"), "invalid_unit"),
        (_tamper_estimate("sensitivity_unit", lambda value: "m/(s)"), "invalid_unit"),
        (_tamper_estimate("input_parameter", lambda value: "x0"), "inconsistent_metadata"),
        (_tamper_estimate("finite_difference", lambda value: value * 2 + 1), "inconsistent_metric"),
        (_tamper_estimate("absolute_output_change", lambda value: value + 1e-3), "inconsistent_metric"),
        (_drop_estimate, "missing_metric"),
        (_duplicate_estimate, "missing_metric"),
        (_tamper_lower, "inconsistent_metric"),
        (_tamper_upper, "inconsistent_metric"),
        (_tamper_observed, "inconsistent_metric"),
        (_tamper_interval_unit, "invalid_unit"),
        (_relabel_parameter, "unsupported"),
        (_extra_report_field, "inconsistent_metadata"),
        (_tamper_comparison, "inconsistent_metric"),
        (_duplicate_comparison, "inconsistent_metadata"),
        (_tamper_fingerprint, "fingerprint_mismatch"),
        (_confirm_in_provenance, "overstated"),
    ],
)
def test_corrupted_swept_records_are_rejected(name: str, mutate: Callable[[str, dict], None], code: str) -> None:
    record = _record(name)
    mutate(name, record)
    _rejected(record, code)


_ENGINES = {"constant_acceleration": "c4/constant-acceleration", "constant_jerk": "c4/constant-jerk", "projectile_motion": "c4/projectile-motion"}


@pytest.mark.parametrize(
    ("name", "engine"), [(name, engine) for name in _OPS for other, engine in _ENGINES.items() if other != name]
)
def test_relabelled_engines_are_rejected(name: str, engine: str) -> None:
    record = _record(name)
    assert record["provenance"]["engine"] == _ENGINES[name]
    record["provenance"]["engine"] = engine
    _rejected(record)


def test_projectile_sweep_restrictions_are_kept() -> None:
    record = _record("projectile_motion")
    record["sensitivity"]["parameter"] = "g"
    _rejected(record, "unsupported")
    record = _record("projectile_motion")
    record["sensitivity"]["physical_validity"] = "established"
    _rejected(record, "overstated")
    record = _record("projectile_motion")
    record["sensitivity"]["held_fixed"] = ["x0"]
    _rejected(record, "inconsistent_metadata")


def test_unassessed_interval_cannot_carry_runs_or_ranges() -> None:
    record = _record("constant_acceleration")
    del record["runs"][5:]
    record["uncertainty"] = {"status": "not_assessed", "distribution": None, "reason": "No input uncertainty was supplied."}
    assert audit_evaluation_record(record)["code"] == "request_mismatch"
    record["request"]["uncertainty"] = None
    record["request_fingerprint"] = canonical_fingerprint(record["request"])
    assert audit_evaluation_record(record)["code"] == "fingerprint_mismatch"
    with_range = copy.deepcopy(record)
    with_range["uncertainty"]["observed_final_position"] = {"minimum": 0.0, "maximum": 1.0}
    _rejected(with_range, "overstated")
    with_runs = _record("constant_acceleration")
    with_runs["uncertainty"] = copy.deepcopy(record["uncertainty"])
    _rejected(with_runs, "inconsistent_metadata")
