"""D1.3: projectile results in specifications, evaluation, persistence, and manifests.

Evaluation compares the template baseline (at rest, g = 9.81 m/s^2, 1 s, two
samples) with a candidate that changes only the launch velocity. Expected
values were worked by hand: for vx0 = 3 m/s and vy0 = 4 m/s at t = 1 s,
x = 3 m, y = 4 - 4.905 = -0.905 m, vx = 3 m/s, vy = 4 - 9.81 = -5.81 m/s. The
baseline gives x = 0 m, y = -4.905 m, vx = 0 m/s, vy = -9.81 m/s. These have not
been reviewed by a person.
"""

from __future__ import annotations

import copy

import pytest

import science.registry as registry
from agents.research_schemas import Hypothesis, HypothesisVariables
from persistence.manifest import build_run_manifest, request_fingerprint
from persistence.repository import ResearchRunRepository
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService, _with_operation
from persistence.sqlite import isolated_sqlite_factory
from science.evaluation import evaluate_experiment
from science.experiment_specification import (
    decide_specification_approval,
    generate_experiment_specification,
    request_specification_approval,
)
from science.independent_validation import audit_evaluation_record, audit_projectile_record
from science.projectile_motion import ProjectileResult, simulate_projectile_motion
from test_constant_jerk_integration import _state

_RUN = "run-d1300001"
_UNITS = {"x0": "m", "y0": "m", "vx0": "m/s", "vy0": "m/s", "g": "m/s^2", "duration": "s", "sample_count": "1"}


def _hypothesis() -> Hypothesis:
    return Hypothesis(
        hypothesis="Without drag, launch velocity sets the projectile's position after one second.",
        motivation="The analytical model gives definite positions and velocities.",
        proposed_method="simulate_projectile_motion",
        variables=HypothesisVariables(
            independent=["vx0", "vy0"],
            dependent=["x", "y", "vx", "vy"],
            controlled=["x0", "y0", "g", "duration", "sample_count"],
        ),
        assumptions=["Gravity is uniform."],
        predictions=["Final position matches the closed form within tolerance."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001", "gap_chunk_001"],
    )


def _settings(**values: float) -> list[dict[str, object]]:
    planned = {"x0": 0.0, "y0": 0.0, "vx0": 3.0, "vy0": 4.0, "g": 9.81, "duration": 1.0, "sample_count": 2}
    planned.update(values)
    return [{"name": name, "value": value, "unit": _UNITS[name]} for name, value in planned.items()]


def _generate(**values: float):
    return generate_experiment_specification(
        {
            "state": _state(_hypothesis()),
            "request": {
                "specification_id": "spec-d1300001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "projectile_motion",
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


def _evaluate(spec=None, **overrides: object):
    chosen = spec or _spec()
    request = {
        "evaluation_id": "eval-d1300001",
        "specification_id": chosen.specification_id,
        "specification_fingerprint": chosen.reproducibility.fingerprint,
        "template_id": "projectile_motion",
        "template_version": "1",
        "simulator_version": "d1.3",
        "metrics": ["final_x_position", "final_y_position", "final_x_velocity", "final_y_velocity"],
        "baseline": [item.model_dump() for item in chosen.baseline],
        "candidate": [item.model_dump() for item in chosen.planned_settings],
    }
    request.update(overrides)
    return evaluate_experiment({"specification": chosen, "request": request})


def test_specification_uses_the_projectile_template_and_keeps_gates() -> None:
    spec = _spec()
    assert spec.operation == "simulate_projectile_motion" and spec.operation_version == "d1.3"
    assert {item.name: item.unit for item in spec.planned_settings}["g"] == "m/s^2"
    assert spec.resource_limits.experiment_execution_budget == 0
    waiting = request_specification_approval(spec)
    approved = decide_specification_approval(
        waiting.specification,
        {
            "action_id": waiting.specification.approval.action_id,
            "decision_id": "decision-d1300001",
            "decision": "approved",
            "fingerprint": spec.reproducibility.fingerprint,
        },
    )
    assert approved.execution_status == "execution_unavailable"
    assert approved.executed is False and approved.experiment_executed is False


@pytest.mark.parametrize(
    ("values", "code"),
    [
        ({"g": 0.0}, "invalid_range"),
        ({"g": -9.81}, "invalid_range"),
        ({"g": 1_000_000.0, "duration": 4.0}, "outside_model_envelope"),
        ({"sample_count": 257}, "invalid_range"),
    ],
)
def test_specifications_cannot_bypass_gravity_limits_or_the_envelope(values: dict, code: str) -> None:
    result = _generate(**values)
    assert result.lifecycle == "rejected"
    assert any(item["code"] == code for item in result.errors), result.errors


def test_projectile_comparison_matches_hand_values() -> None:
    result = _evaluate()
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value, row.unit) for row in result.comparisons}
    assert rows["final_x_position"] == (0.0, 3.0, "m")
    assert rows["final_y_position"][0] == pytest.approx(-4.905, abs=1e-12)
    assert rows["final_y_position"][1] == pytest.approx(-0.905, abs=1e-12)
    assert rows["final_x_velocity"] == (0.0, 3.0, "m/s")
    assert rows["final_y_velocity"][0] == pytest.approx(-9.81, abs=1e-12)
    assert rows["final_y_velocity"][1] == pytest.approx(-5.81, abs=1e-12)
    assert result.provenance["engine"] == "c4/projectile-motion"
    assert result.uncertainty["status"] == "not_assessed" and result.sensitivity is None
    assert result.hypothesis_established is False and result.experiment_execution_budget == 0
    assert all(run["operation"] == "simulate_projectile_motion" for run in result.runs)
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_projectile_runs_only_use_the_projectile_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    original = registry.run_registered_computation
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, req: calls.append(name) or original(name, req))
    assert _evaluate().status == "completed"
    assert calls == ["simulate_projectile_motion", "simulate_projectile_motion"]


def test_operation_output_is_checked_against_the_independent_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        dumped = original(name, request).model_dump(mode="json")
        dumped["samples"][-1]["y"] += 1e-3
        return ProjectileResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    result = _evaluate()
    assert result.status == "failed" and result.failure_stage == "reference_check"
    assert result.errors[0]["code"] == "reference_mismatch"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"metrics": ["final_position"]}, "invalid_metric"),
        ({"simulator_version": "d1.2"}, "unknown_operation"),
        ({"template_id": "constant_jerk"}, "unknown_template"),
        ({"specification_fingerprint": "0" * 64}, "fingerprint_mismatch"),
        ({"sensitivity": {"parameter": "g", "lower": 9.0, "upper": 10.0, "samples": 2, "unit": "m/s^2"}}, "unsupported"),
    ],
)
def test_mismatched_or_unsupported_projectile_requests_are_rejected(overrides: dict, code: str) -> None:
    result = _evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    assert result.errors[0]["code"] == code


def test_planned_gravity_is_kept_in_the_baseline() -> None:
                                                                                                                    
    spec = _spec(g=9.8)
    assert {item.name: item.value for item in spec.baseline}["g"] == 9.8
    result = _evaluate(spec)
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}
    assert rows["final_x_position"] == (0.0, 3.0)
    assert rows["final_y_position"] == pytest.approx((-4.9, -0.9), abs=1e-12)
    assert rows["final_y_velocity"] == pytest.approx((-9.8, -5.8), abs=1e-12)
    assert result.comparison_basis["changed_parameters"] == ["vx0", "vy0"]
    assert {item["name"]: item["value"] for item in result.comparison_basis["fixed"]}["g"] == 9.8
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_request_that_moves_a_control_in_one_configuration_is_incompatible() -> None:
    spec = _spec(g=9.8)
    baseline = [item.model_dump() for item in spec.baseline]
    for item in baseline:
        if item["name"] == "g":
            item["value"] = 9.81
    result = _evaluate(spec, baseline=baseline)
    assert result.executed is False and result.errors[0]["code"] == "incompatible"


def test_constant_acceleration_specification_rejects_projectile_metrics() -> None:
    from test_evaluation import _evaluate as accel_evaluate

    assert accel_evaluate(metrics=["final_x_position"]).errors[0]["code"] == "invalid_metric"


def test_evaluation_audit_rejects_relabelled_or_tampered_records() -> None:
    record = _evaluate().model_dump(mode="json")
    as_jerk = copy.deepcopy(record)
    as_jerk["provenance"]["engine"] = "c4/constant-jerk"
    assert audit_evaluation_record(as_jerk)["status"] == "rejected"
    tampered = copy.deepcopy(record)
    tampered["runs"][1]["samples"][-1]["vy"] += 1e-3
    assert audit_evaluation_record(tampered)["code"] == "reference_mismatch"


def _repository() -> ResearchRunRepository:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": "Projectile?", "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    return repository


def _payload(request_id: str = "sim-d1300001", **change: float) -> dict:
    inputs = {"x0": 0.0, "y0": 20.0, "vx0": 5.0, "vy0": 0.0, "g": 10.0, "duration": 2.0, "sample_count": 3, **change}
    return _with_operation(simulate_projectile_motion({"request_id": request_id, **inputs}).model_dump(mode="json"))


def test_projectile_result_and_evaluation_round_trip_through_sqlite() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    inputs = {"x0": 0.0, "y0": 20.0, "vx0": 5.0, "vy0": 0.0, "g": 10.0, "duration": 2.0, "sample_count": 3}
    outcome = service.execute_registered(_RUN, "simulate_projectile_motion", {"request_id": "sim-d1300001", **inputs})
    assert outcome["result"]["operation"] == "simulate_projectile_motion"
    spec = _spec()
    evaluation = _evaluate(spec).model_dump(mode="json")
    service.repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(_RUN, evaluation, task_id="step-experiment")
    artifacts = service.repository.list_artifacts(_RUN)
    [row] = artifacts["computations"]
    assert row["simulator_version"] == "d1.3" and row["payload"] == outcome["result"]
    assert audit_projectile_record(row["payload"])["status"] == "matched"
    assert artifacts["evaluations"][0]["payload"] == evaluation
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Projectile?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )
    body = manifest["manifest"]
    assert request_fingerprint(row["payload"]) in body["request_fingerprints"]
    assert body["incomplete_request_results"] == []
    assert {"name": "simulate_projectile_motion", "version": "d1.3", "invoked": True} in body["registered_operations"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )


def test_request_fingerprint_covers_every_projectile_input() -> None:
    base = request_fingerprint(_payload())
    assert request_fingerprint(_payload("sim-d1300002")) == base
    changes = [{"x0": 1.0}, {"y0": 21.0}, {"vx0": 4.0}, {"vy0": 1.0}, {"g": 9.81}, {"duration": 1.0}, {"sample_count": 4}]
    fingerprints = {request_fingerprint(_payload(**change)) for change in changes}
    assert len(fingerprints) == len(changes) and base not in fingerprints
    tighter = _with_operation(
        simulate_projectile_motion(
            {"request_id": "sim-d1300003", "x0": 0.0, "y0": 20.0, "vx0": 5.0, "vy0": 0.0, "g": 10.0,
             "duration": 2.0, "sample_count": 3, "absolute_tolerance": 1e-9}
        ).model_dump(mode="json")
    )
    assert request_fingerprint(tighter) != base
    refused = _with_operation(simulate_projectile_motion({"request_id": "sim-d1300004", "drag": 1.0}).model_dump(mode="json"))
    assert request_fingerprint(refused) is None
