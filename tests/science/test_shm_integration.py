"""D1.4: harmonic-oscillator results in specifications, evaluation, sweeps, persistence, and manifests.

Evaluation compares the template baseline (at rest, omega = 1 rad/s, 1 s, two
samples) with a candidate x0 = 2 m, v0 = 0 m/s, omega = pi/2 rad/s. Expected
values were worked by hand before running: at t = 1 s, omega*t = pi/2, so
x = 2*cos(pi/2) = 0 m, v = -omega*x0*sin(pi/2) = -pi m/s, a = -omega^2*x = 0 m/s^2.
The baseline stays at x = v = a = 0. These have not been reviewed by a person.
"""

from __future__ import annotations

import copy
import math

import pytest

import science.registry as registry
from agents.research_schemas import Hypothesis, HypothesisVariables
from persistence.manifest import build_run_manifest, request_fingerprint
from persistence.repository import ResearchRunRepository
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService, _with_operation
from persistence.sqlite import isolated_sqlite_factory
from science.evaluation import evaluate_experiment, evaluation_request_fingerprint
from science.experiment_specification import (
    decide_specification_approval,
    generate_experiment_specification,
    request_specification_approval,
)
from science.independent_validation import audit_evaluation_record, audit_shm_record, canonical_fingerprint
from science.simple_harmonic_motion import HarmonicResult, simulate_simple_harmonic_motion
from test_constant_jerk_integration import _state

_RUN = "run-d1400001"
_UNITS = {"x0": "m", "v0": "m/s", "omega": "rad/s", "duration": "s", "sample_count": "1"}
_OMEGA = math.pi / 2
_METRICS = ["final_acceleration", "final_position", "final_velocity"]


def _hypothesis() -> Hypothesis:
    return Hypothesis(
        hypothesis="For an ideal oscillator, initial state and angular frequency set the state after one second.",
        motivation="The analytical model gives definite positions, velocities, and accelerations.",
        proposed_method="simulate_simple_harmonic_motion",
        variables=HypothesisVariables(
            independent=["x0", "v0", "omega"],
            dependent=["position", "velocity", "acceleration"],
            controlled=["duration", "sample_count"],
        ),
        assumptions=["The restoring force is linear and undamped."],
        predictions=["Final state matches the closed form within tolerance."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001", "gap_chunk_001"],
    )


def _settings(**values: float) -> list[dict[str, object]]:
    planned = {"x0": 2.0, "v0": 0.0, "omega": _OMEGA, "duration": 1.0, "sample_count": 2}
    planned.update(values)
    return [{"name": name, "value": value, "unit": _UNITS[name]} for name, value in planned.items()]


def _generate(**values: float):
    return generate_experiment_specification(
        {
            "state": _state(_hypothesis()),
            "request": {
                "specification_id": "spec-d1400001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "simple_harmonic_motion",
                "template_version": "1",
                "planned_settings": _settings(**values),
                "trials": 1,
            },
        }
    )


def _spec(**values: float):
    result = _generate(**values)
    assert result.lifecycle == "validated", result.errors
    return result.specification


def _sweep(parameter: str, lower: float, upper: float, samples: int = 3) -> dict:
    return {"parameter": parameter, "lower": lower, "upper": upper, "samples": samples, "unit": _UNITS[parameter]}


def _evaluate(spec=None, **overrides: object):
    chosen = spec or _spec()
    request = {
        "evaluation_id": "eval-d1400001",
        "specification_id": chosen.specification_id,
        "specification_fingerprint": chosen.reproducibility.fingerprint,
        "template_id": "simple_harmonic_motion",
        "template_version": "1",
        "simulator_version": "d1.4",
        "metrics": list(_METRICS),
        "baseline": [item.model_dump() for item in chosen.baseline],
        "candidate": [item.model_dump() for item in chosen.planned_settings],
    }
    request.update(overrides)
    return evaluate_experiment({"specification": chosen, "request": request})


def test_specification_uses_the_harmonic_template_and_keeps_gates() -> None:
    spec = _spec()
    assert spec.operation == "simulate_simple_harmonic_motion" and spec.operation_version == "d1.4"
    assert {item.name: item.unit for item in spec.planned_settings}["omega"] == "rad/s"
    assert spec.resource_limits.experiment_execution_budget == 0
    waiting = request_specification_approval(spec)
    approved = decide_specification_approval(
        waiting.specification,
        {
            "action_id": waiting.specification.approval.action_id,
            "decision_id": "decision-d1400001",
            "decision": "approved",
            "fingerprint": spec.reproducibility.fingerprint,
        },
    )
    assert approved.execution_status == "execution_unavailable"
    assert approved.executed is False and approved.experiment_executed is False


@pytest.mark.parametrize(
    ("values", "code"),
    [
        ({"omega": 0.0}, "invalid_range"),
        ({"omega": -1.0}, "invalid_range"),
        ({"x0": 1_000_000.0, "omega": 3.0}, "outside_model_envelope"),
        ({"x0": 1_000_000.0, "v0": 1_000_000.0, "omega": 1.0}, "outside_model_envelope"),
        ({"omega": 1000.0, "duration": 1001.0}, "outside_model_envelope"),
        ({"sample_count": 257}, "invalid_range"),
        ({"duration": 2_000_000.0}, "invalid_range"),
    ],
)
def test_specifications_cannot_bypass_frequency_limits_or_the_envelope(values: dict, code: str) -> None:
    result = _generate(**values)
    assert result.lifecycle == "rejected"
    assert any(item["code"] == code for item in result.errors), result.errors


def test_harmonic_comparison_matches_hand_values() -> None:
    result = _evaluate()
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value, row.unit) for row in result.comparisons}
    assert rows["final_position"][:1] == (0.0,) and rows["final_position"][2] == "m"
    assert rows["final_position"][1] == pytest.approx(0.0, abs=1e-12)
    assert rows["final_velocity"][0] == 0.0 and rows["final_velocity"][1] == pytest.approx(-math.pi, abs=1e-12)
    assert rows["final_acceleration"][1] == pytest.approx(0.0, abs=1e-12) and rows["final_acceleration"][2] == "m/s^2"
    assert result.provenance["engine"] == "c4/simple-harmonic-motion"
    assert result.provenance["physical_validity"] == "not_assessed"
    assert result.uncertainty["status"] == "not_assessed" and result.sensitivity is None
    assert result.hypothesis_established is False and result.experiment_execution_budget == 0
    assert all(run["operation"] == "simulate_simple_harmonic_motion" for run in result.runs)
    assert result.request["simulator_version"] == "d1.4"
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_harmonic_runs_only_use_the_harmonic_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = registry.run_registered_computation
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name) or original(name, req))
    assert _evaluate(sensitivity=_sweep("omega", 1.0, 2.0)).status == "completed"
    assert calls == ["simulate_simple_harmonic_motion"] * 5


def test_operation_output_is_checked_against_the_independent_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        dumped = original(name, request).model_dump(mode="json")
        dumped["samples"][-1]["velocity"] += 1e-3
        dumped["final_state"] = dumped["samples"][-1]
        return HarmonicResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    result = _evaluate()
    assert result.status == "failed" and result.failure_stage == "reference_check"
    assert result.errors[0]["code"] == "reference_mismatch"


def test_sensitivity_over_initial_position_matches_hand_derivative() -> None:
                                                                                                    
    result = _evaluate(sensitivity=_sweep("x0", 0.0, 2.0))
    assert result.status == "completed", result.errors
    points = result.sensitivity["samples"]
    assert [point["input"] for point in points] == [0.0, 1.0, 2.0]
    for point in points:
        assert point["final_velocity"] == pytest.approx(-_OMEGA * point["input"], abs=1e-12)
        assert point["final_position"] == pytest.approx(0.0, abs=1e-12)
        assert point["input_unit"] == "m"
    estimates = {item["output"]: item for item in result.sensitivity["estimates"]}
    assert estimates["final_velocity"]["finite_difference"] == pytest.approx(-_OMEGA, abs=1e-12)
    assert estimates["final_velocity"]["sensitivity_unit"] == "m/s/(m)"
    assert result.sensitivity["global_sensitivity"] is False
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_interval_over_omega_reports_observed_range_from_the_equations() -> None:
    result = _evaluate(uncertainty=_sweep("omega", 1.0, 2.0))
    assert result.status == "completed", result.errors
    report = result.uncertainty
    assert report["status"] == "observed_range" and report["unit"] == "rad/s" and report["distribution"] is None
    expected = [(2.0 * math.cos(w), -2.0 * w * math.sin(w)) for w in (1.0, 1.5, 2.0)]
    for point, (x, v) in zip(report["evaluated_points"], expected):
        assert point["final_position"] == pytest.approx(x, abs=1e-12)
        assert point["final_velocity"] == pytest.approx(v, abs=1e-12)
    assert report["observed_final_position"]["minimum"] == pytest.approx(2.0 * math.cos(2.0), abs=1e-12)
    assert report["global_bounds"] is False
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_sweep_over_initial_velocity_is_supported() -> None:
    result = _evaluate(sensitivity=_sweep("v0", -1.0, 1.0), uncertainty=_sweep("v0", -1.0, 1.0, 2))
    assert result.status == "completed", result.errors
                                                                                     
    estimates = {item["output"]: item for item in result.sensitivity["estimates"]}
    assert estimates["final_position"]["finite_difference"] == pytest.approx(1 / _OMEGA, abs=1e-12)
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"metrics": ["final_x_position"]}, "invalid_metric"),
        ({"simulator_version": "d1.3"}, "unknown_operation"),
        ({"template_id": "projectile_motion"}, "unknown_template"),
        ({"specification_fingerprint": "0" * 64}, "fingerprint_mismatch"),
        ({"sensitivity": _sweep("duration", 1.0, 2.0)}, "unsupported"),
        ({"uncertainty": _sweep("sample_count", 2, 3, 2)}, "unsupported"),
        ({"sensitivity": _sweep("omega", 0.0, 1.0)}, "outside_model_envelope"),
        ({"uncertainty": {**_sweep("omega", 1.0, 2.0), "unit": "Hz"}}, "invalid_unit"),
        ({"sensitivity": _sweep("omega", 1.0, 2.0, 6)}, "limit_exceeded"),
        ({"absolute_tolerance": 1e-5}, "limit_exceeded"),
    ],
)
def test_mismatched_or_unsupported_harmonic_requests_are_rejected(overrides: dict, code: str) -> None:
    result = _evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    assert result.errors[0]["code"] == code


def test_planned_duration_is_kept_in_the_baseline() -> None:
                                                                                                               
    spec = _spec(duration=2.0)
    assert {item.name: item.value for item in spec.baseline} == {
        "x0": 0.0, "v0": 0.0, "omega": 1.0, "duration": 2.0, "sample_count": 2.0
    }
    result = _evaluate(spec)
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}
    assert rows["final_position"] == pytest.approx((0.0, -2.0), abs=1e-12)
    assert rows["final_velocity"] == pytest.approx((0.0, 0.0), abs=1e-12)
    assert rows["final_acceleration"] == pytest.approx((0.0, math.pi**2 / 2), abs=1e-12)
    assert result.comparison_basis["changed_parameters"] == ["omega", "x0"]
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_request_that_moves_a_control_in_one_configuration_is_incompatible() -> None:
    spec = _spec(duration=2.0)
    candidate = [item.model_dump() for item in spec.planned_settings]
    for item in candidate:
        if item["name"] == "duration":
            item["value"] = 1.0
    result = _evaluate(spec, candidate=candidate)
    assert result.executed is False and result.errors[0]["code"] == "incompatible"


def test_other_templates_reject_harmonic_parameters() -> None:
    from test_evaluation import _evaluate as accel_evaluate

    swept = accel_evaluate(sensitivity={"parameter": "omega", "lower": 1.0, "upper": 2.0, "samples": 2, "unit": "rad/s"})
    assert swept.status == "rejected" and swept.runs == []


def _sweep_record() -> dict:
    result = _evaluate(sensitivity=_sweep("omega", 1.0, 2.0), uncertainty=_sweep("omega", 1.0, 2.0, 2))
    assert result.status == "completed", result.errors
    return result.model_dump(mode="json")


def test_two_varied_parameters_are_refused() -> None:
    result = _evaluate(sensitivity=_sweep("x0", 0.0, 2.0), uncertainty=_sweep("omega", 1.0, 2.0))
    assert result.status == "rejected" and result.errors[0]["code"] == "limit_exceeded" and result.runs == []


def test_shared_sweep_audit_accepts_and_binds_the_original_request() -> None:
    record = _sweep_record()
    expected = evaluation_request_fingerprint(record)
    assert audit_evaluation_record(record, expected_request_fingerprint=expected)["status"] == "matched"
    assert audit_evaluation_record(record, expected_request_fingerprint="0" * 64)["code"] == "fingerprint_mismatch"


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda r: r["sensitivity"]["samples"][1].__setitem__("final_velocity", 0.0), "inconsistent_metric"),
        (lambda r: r["uncertainty"]["evaluated_points"][0].__setitem__("final_position", 9.0), "inconsistent_metric"),
        (lambda r: r["runs"][2]["samples"][-1].__setitem__("velocity", 1.0), "reference_mismatch"),
        (lambda r: r["runs"][3]["configuration"].__setitem__("omega", 1.0), "reference_mismatch"),
        (lambda r: r["runs"][2]["configuration"].pop("omega"), "inconsistent_metadata"),
        (lambda r: r["runs"][1].__setitem__("operation", "simulate_constant_jerk"), "inconsistent_metadata"),
        (lambda r: r["runs"].pop(), "inconsistent_metadata"),
        (lambda r: r["provenance"].__setitem__("engine", "c4/constant-jerk"), "rejected"),
        (lambda r: r["sensitivity"].__setitem__("global_sensitivity", True), "overstated"),
        (lambda r: r["uncertainty"].__setitem__("probability", 0.95), "unsupported"),
    ],
)
def test_shared_sweep_audit_rejects_corrupted_harmonic_records(mutate, code: str) -> None:
    record = _sweep_record()
    mutate(record)
    outcome = audit_evaluation_record(record)
    assert outcome["status"] != "matched"
    if code != "rejected":
        assert outcome["code"] == code, outcome


def test_request_binding_detects_a_rewritten_request() -> None:
    record = _sweep_record()
    original = evaluation_request_fingerprint(record)
    record["request"]["uncertainty"]["upper"] = 1.5
    record["request_fingerprint"] = canonical_fingerprint(record["request"])
    assert audit_evaluation_record(record)["code"] == "request_mismatch"
    assert audit_evaluation_record(record, expected_request_fingerprint=original)["code"] == "fingerprint_mismatch"


def _repository() -> ResearchRunRepository:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": "Oscillator?", "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    return repository


_INPUTS = {"x0": 3.0, "v0": 4.0, "omega": 1.0, "duration": 2.0, "sample_count": 3}


def _payload(request_id: str = "sim-d1400001", **change: float) -> dict:
    inputs = {**_INPUTS, **change}
    return _with_operation(simulate_simple_harmonic_motion({"request_id": request_id, **inputs}).model_dump(mode="json"))


def test_harmonic_result_and_evaluation_round_trip_through_sqlite() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    outcome = service.execute_registered(_RUN, "simulate_simple_harmonic_motion", {"request_id": "sim-d1400001", **_INPUTS})
    assert outcome["result"]["operation"] == "simulate_simple_harmonic_motion"
    spec = _spec()
    evaluation = _evaluate(spec, sensitivity=_sweep("omega", 1.0, 2.0)).model_dump(mode="json")
    service.repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(_RUN, evaluation, task_id="step-experiment")
    artifacts = service.repository.list_artifacts(_RUN)
    [row] = artifacts["computations"]
    assert row["simulator_version"] == "d1.4" and row["payload"] == outcome["result"]
    assert row["result_id"] == "shmres-d1400001"
    assert audit_shm_record(row["payload"])["status"] == "matched"
    stored = artifacts["evaluations"][0]["payload"]
    assert stored == evaluation
    assert audit_evaluation_record(stored, expected_request_fingerprint=evaluation["request_fingerprint"])["status"] == "matched"
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Oscillator?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )
    body = manifest["manifest"]
    assert request_fingerprint(row["payload"]) in body["request_fingerprints"]
    assert body["incomplete_request_results"] == []
    assert {"name": "simulate_simple_harmonic_motion", "version": "d1.4", "invoked": True} in body["registered_operations"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )


def test_request_fingerprint_covers_every_harmonic_input() -> None:
    base = request_fingerprint(_payload())
    assert request_fingerprint(_payload("sim-d1400002")) == base
    changes = [{"x0": 1.0}, {"v0": 1.0}, {"omega": 2.0}, {"duration": 1.0}, {"sample_count": 4}]
    fingerprints = {request_fingerprint(_payload(**change)) for change in changes}
    assert len(fingerprints) == len(changes) and base not in fingerprints
    tighter = _with_operation(
        simulate_simple_harmonic_motion({"request_id": "sim-d1400003", **_INPUTS, "absolute_tolerance": 1e-9}).model_dump(
            mode="json"
        )
    )
    assert request_fingerprint(tighter) != base
    refused = _with_operation(simulate_simple_harmonic_motion({"request_id": "sim-d1400004", "damping": 1.0}).model_dump(mode="json"))
    assert request_fingerprint(refused) is None


def test_persistence_rejects_unregistered_harmonic_variants() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    with pytest.raises(Exception):
        service.execute_registered(_RUN, "simulate_damped_harmonic_motion", {"request_id": "sim-d1400005", **_INPUTS})
    record = copy.deepcopy(_payload())
    assert record["operation"] == "simulate_simple_harmonic_motion"
