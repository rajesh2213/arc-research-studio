"""D1.2.2: baseline-versus-candidate evaluation of constant-jerk specifications.

A comparison holds x0, v0, a0, duration, and sample_count at the template
baseline and changes jerk only. Every run goes through
``simulate_constant_jerk`` and is checked by ``audit_constant_jerk_record``.

Expected values were worked by hand before running, from
    x = x0 + v0 t + a0 t^2/2 + j t^3/6,  v = v0 + a0 t + j t^2/2,  a = a0 + j t.
With the baseline (all zero, duration 1 s) and candidate jerk 6 m/s^3 at t = 1 s:
x = 1 m, v = 3 m/s, a = 6 m/s^2. Endpoint slopes over jerk are dx/dj = 1/6 and
dv/dj = 1/2. They have not been reviewed by a person.
"""

from __future__ import annotations

import copy

import pytest

import science.registry as registry
from persistence.repository import ResearchRunRepository
from persistence.sqlite import isolated_sqlite_factory
from science.constant_jerk import ConstantJerkResult
from science.evaluation import evaluate_experiment
from science.independent_validation import audit_evaluation_record
from test_constant_jerk_integration import _generate, _settings

_RUN = "run-d1220001"


def _spec(**values: float):
    planned = {"v0": 0.0, "jerk": 6.0, "duration": 1.0, "sample_count": 2}
    planned.update(values)
    result = _generate(planned_settings=_settings(**planned))
    assert result.lifecycle == "validated", result.errors
    return result.specification


def _jerk_sweep(lower: float, upper: float, samples: int) -> dict[str, object]:
    return {"parameter": "jerk", "lower": lower, "upper": upper, "samples": samples, "unit": "m/s^3"}


def _request(spec, **overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "evaluation_id": "eval-d1220001",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": "constant_jerk",
        "template_version": "1",
        "simulator_version": "d1.2",
        "metrics": ["final_position", "final_velocity", "final_acceleration"],
        "baseline": [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
        "sensitivity": _jerk_sweep(2.0, 6.0, 3),
        "uncertainty": _jerk_sweep(5.0, 7.0, 2),
    }
    payload.update(overrides)
    return {key: value for key, value in payload.items() if value is not None}


def _evaluate(spec=None, **overrides: object):
    chosen = spec or _spec()
    return evaluate_experiment({"specification": chosen, "request": _request(chosen, **overrides)})


def test_jerk_comparison_matches_hand_values_and_keeps_non_claims() -> None:
    result = _evaluate()
    assert result.status == "completed", result.errors
    rows = {row.metric: row for row in result.comparisons}
    assert (rows["final_position"].baseline_value, rows["final_position"].candidate_value) == (0.0, 1.0)
    assert (rows["final_velocity"].baseline_value, rows["final_velocity"].candidate_value) == (0.0, 3.0)
    assert (rows["final_acceleration"].baseline_value, rows["final_acceleration"].candidate_value) == (0.0, 6.0)
    assert rows["final_acceleration"].unit == "m/s^2"
    estimates = {item["output"]: item for item in result.sensitivity["estimates"]}
    assert estimates["final_position"]["finite_difference"] == pytest.approx(1.0 / 6.0, abs=1e-12)
    assert estimates["final_velocity"]["finite_difference"] == pytest.approx(0.5, abs=1e-12)
    assert result.uncertainty["observed_final_position"]["minimum"] == pytest.approx(5.0 / 6.0, abs=1e-12)
    assert result.uncertainty["observed_final_position"]["maximum"] == pytest.approx(7.0 / 6.0, abs=1e-12)
    assert result.provenance["engine"] == "c4/constant-jerk"
    assert result.provenance["simulator_version"] == "d1.2"
    assert result.hypothesis_established is False and result.hypothesis_confirmation is False
    assert result.experiment_execution_budget == 0 and result.experiment_executed is False
    assert all(run["operation"] == "simulate_constant_jerk" and "jerk" in run["configuration"] for run in result.runs)
    assert {effect["output"] for effect in result.output_effects} == {"position", "velocity", "acceleration"}
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_jerk_runs_never_use_the_constant_acceleration_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = registry.run_registered_computation

    def spy(name: str, request: dict):
        calls.append(name)
        return original(name, request)

    monkeypatch.setattr(registry, "run_registered_computation", spy)
    assert _evaluate().status == "completed"
    assert calls and set(calls) == {"simulate_constant_jerk"}


def test_operation_output_is_checked_against_the_independent_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        dumped = original(name, request).model_dump(mode="json")
        dumped["samples"][-1]["position"] += 1e-3
        return ConstantJerkResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    result = _evaluate()
    assert result.status == "failed"
    assert result.failure_stage == "reference_check"
    assert result.errors[0]["code"] == "reference_mismatch"
    assert result.comparisons == []


def test_constant_acceleration_specification_rejects_the_jerk_only_metric() -> None:
    from test_evaluation import _evaluate as accel_evaluate

    result = accel_evaluate(metrics=["final_position", "final_acceleration"])
    assert result.status == "rejected" and result.executed is False
    assert result.errors[0]["code"] == "invalid_metric"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"template_id": "constant_acceleration"}, "unknown_template"),
        ({"simulator_version": "c2.1"}, "unknown_operation"),
        ({"specification_fingerprint": "0" * 64}, "fingerprint_mismatch"),
        ({"metrics": ["final_jerk"]}, "invalid_metric"),
        ({"sensitivity": _jerk_sweep(0.0, 2_000_000.0, 3)}, "invalid_range"),
        ({"sensitivity": {**_jerk_sweep(0.0, 1.0, 2), "unit": "m/s^2"}}, "invalid_unit"),
        ({"sensitivity": _jerk_sweep(0.0, 1.0, 6)}, "limit_exceeded"),
    ],
)
def test_malformed_or_mismatched_jerk_requests_are_rejected_without_running(overrides: dict, code: str) -> None:
    result = _evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    assert result.errors[0]["code"] == code


def test_unsupported_parameters_and_units_are_rejected() -> None:
    spec = _spec()
    extra = [item.model_dump() for item in spec.planned_settings] + [{"name": "drag_coefficient", "value": 1.0, "unit": "1"}]
    assert _evaluate(spec, candidate=extra).errors[0]["code"] == "invalid_range"
    wrong_unit = [dict(item.model_dump(), unit="m/s^2") if item.name == "jerk" else item.model_dump() for item in spec.planned_settings]
    assert _evaluate(spec, candidate=wrong_unit).errors[0]["code"] == "invalid_unit"


def test_unknown_operation_on_the_specification_is_rejected() -> None:
    spec = _spec().model_copy(update={"operation": "simulate_drag"})
    result = _evaluate(spec)
    assert result.executed is False and result.errors[0]["code"] == "unknown_operation"


def test_out_of_envelope_sweep_is_rejected_before_any_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = registry.run_registered_computation
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name) or original(name, req))
    spec = _spec(jerk=1_000_000.0)
    duration_sweep = {"parameter": "duration", "lower": 1.0, "upper": 10.0, "samples": 2, "unit": "s"}
    result = _evaluate(spec, sensitivity=duration_sweep, uncertainty=None)
    assert result.status == "rejected" and result.executed is False
    assert result.errors[0]["code"] == "outside_model_envelope"
    assert calls == []


def test_evaluation_audit_rejects_relabelled_or_tampered_records() -> None:
    from test_evaluation import _evaluate as accel_evaluate

    record = _evaluate().model_dump(mode="json")
    as_accel = copy.deepcopy(record)
    as_accel["provenance"]["engine"] = "c4/constant-acceleration"
    assert audit_evaluation_record(as_accel)["status"] == "rejected"
    accel = accel_evaluate().model_dump(mode="json")
    as_jerk = copy.deepcopy(accel)
    as_jerk["provenance"]["engine"] = "c4/constant-jerk"
    assert audit_evaluation_record(as_jerk)["code"] == "inconsistent_metadata"
    tampered = copy.deepcopy(record)
    tampered["runs"][1]["samples"][-1]["velocity"] += 1e-3
    assert audit_evaluation_record(tampered)["code"] == "reference_mismatch"


def test_jerk_evaluation_round_trips_through_isolated_sqlite() -> None:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": "Constant jerk?", "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    spec = _spec()
    record = _evaluate(spec).model_dump(mode="json")
    repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    repository.upsert_evaluation(_RUN, record, task_id="step-experiment")
    [row] = repository.list_artifacts(_RUN)["evaluations"]
    assert row["payload"] == record
    assert audit_evaluation_record(row["payload"])["status"] == "matched"
