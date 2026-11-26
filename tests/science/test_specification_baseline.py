"""D1.7: the comparison baseline is derived from the validated specification.

The baseline keeps every planned setting and unit, and sets only the evaluated
parameters (independent variables the operation compares) to their template
reference values. Expected values were worked by hand from the closed forms
    constant acceleration  x = x0 + v0 t + a t^2/2,          v = v0 + a t
    constant jerk          x = x0 + v0 t + a0 t^2/2 + j t^3/6, v = v0 + a0 t + j t^2/2, a = a0 + j t
    harmonic               x = x0 cos(w t) + (v0/w) sin(w t), v = -w x0 sin(w t) + v0 cos(w t), a = -w^2 x
and have not been reviewed by a person. Nothing here is empirical evidence.
"""

from __future__ import annotations

import copy
import math

import pytest

from agents.research_schemas import Hypothesis, HypothesisVariables
from persistence.manifest import build_run_manifest
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService
from science.evaluation import evaluate_experiment
from science.experiment_specification import (
    ExperimentSpecification,
    configuration_fingerprint,
    generate_experiment_specification,
    scenario_baseline,
    validate_supplied_specification,
)
from science.experiment_templates import TEMPLATES, get_template
from science.independent_validation import _result_body, audit_evaluation_record, canonical_fingerprint
from science.operation_contract import CONTRACTS_BY_OPERATION
from test_constant_jerk_integration import _state

_EVIDENCE = ["lora_2021_chunk_001", "qlora_2023_chunk_001", "gap_chunk_001"]
_OPS = {
    "constant_acceleration": ("simulate_constant_acceleration", ["position", "velocity"], ["final_position", "final_velocity"]),
    "constant_jerk": (
        "simulate_constant_jerk",
        ["position", "velocity", "acceleration"],
        ["final_acceleration", "final_position", "final_velocity"],
    ),
    "simple_harmonic_motion": (
        "simulate_simple_harmonic_motion",
        ["position", "velocity", "acceleration"],
        ["final_acceleration", "final_position", "final_velocity"],
    ),
}


def _units(template_id: str) -> dict[str, str]:
    return {item["name"]: item["unit"] for item in get_template(template_id, "1")["parameters"]}


def _spec(template_id: str, independent: list[str], **values: float) -> ExperimentSpecification:
    operation, dependent, _ = _OPS[template_id]
    units = _units(template_id)
    hypothesis = Hypothesis(
        hypothesis=f"The {operation} closed form gives the final state for the planned scenario.",
        motivation="The analytical model gives a definite final state.",
        proposed_method=operation,
        variables=HypothesisVariables(
            independent=independent,
            dependent=dependent,
            controlled=[name for name in units if name not in independent],
        ),
        assumptions=["The model assumptions hold."],
        predictions=["The final state matches the closed form within tolerance."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=_EVIDENCE,
    )
    result = generate_experiment_specification(
        {
            "state": _state(hypothesis),
            "request": {
                "specification_id": "spec-d1700001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": template_id,
                "template_version": "1",
                "planned_settings": [{"name": name, "value": values[name], "unit": units[name]} for name in units],
                "trials": 1,
            },
        }
    )
    assert result.lifecycle == "validated", result.errors
    return result.specification


def _request(spec: ExperimentSpecification, **overrides: object) -> dict:
    request = {
        "evaluation_id": "eval-d1700001",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": spec.template_id,
        "template_version": spec.template_version,
        "simulator_version": spec.operation_version,
        "metrics": _OPS[spec.template_id][2],
        "baseline": [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
    }
    request.update(overrides)
    return request


def _evaluate(spec: ExperimentSpecification, **overrides: object):
    return evaluate_experiment({"specification": spec, "request": _request(spec, **overrides)})


def _rows(result) -> dict[str, tuple[float, float]]:
    return {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}


def _values(items) -> dict[str, float]:
    return {item.name: item.value for item in items}


def _accel(**values: float) -> ExperimentSpecification:
    planned = {"x0": 1.0, "v0": 4.0, "acceleration": -2.0, "duration": 2.0, "sample_count": 3}
    planned.update(values)
    return _spec("constant_acceleration", ["acceleration"], **planned)


                                                                             


@pytest.mark.parametrize("template", list(TEMPLATES.values()), ids=list(TEMPLATES))
def test_default_scenario_gives_the_template_baseline(template: dict) -> None:
    reference = {item["name"]: item["value"] for item in template["baseline"]}
    varied = CONTRACTS_BY_OPERATION[template["operation"]].varied_parameters
    for name in varied:
        planned = {**reference, name: reference[name] + 1.0}
        assert scenario_baseline(template, planned, [name]) == [dict(item) for item in template["baseline"]]


def test_default_constant_acceleration_specification_keeps_its_baseline_and_comparison() -> None:
    from test_evaluation import _evaluate as accel_evaluate
    from test_evaluation import _spec as accel_spec

    spec = accel_spec()
    template = get_template("constant_acceleration", "1")
    assert [item.model_dump() for item in spec.baseline] == [dict(item) for item in template["baseline"]]
    result = accel_evaluate(spec)
    assert result.status == "completed", result.errors
    assert result.comparison_basis["changed_parameters"] == ["acceleration"]
    assert [row["baseline"] for row in result.comparison_basis["differences"]] == [0.0]


                                                                             


def test_constant_acceleration_keeps_changed_initial_conditions() -> None:
                                                                                             
    spec = _accel()
    assert _values(spec.baseline) == {"x0": 1.0, "v0": 4.0, "acceleration": 0.0, "duration": 2.0, "sample_count": 3.0}
    result = _evaluate(spec)
    assert result.status == "completed", result.errors
    rows = _rows(result)
    assert rows["final_position"] == pytest.approx((9.0, 5.0), abs=1e-12)
    assert rows["final_velocity"] == pytest.approx((4.0, 0.0), abs=1e-12)
    assert result.comparison_basis == {
        "rule": "planned_scenario_with_template_reference",
        "changed_parameters": ["acceleration"],
        "differences": [{"parameter": "acceleration", "unit": "m/s^2", "baseline": 0.0, "candidate": -2.0}],
        "fixed": [
            {"name": "duration", "value": 2.0, "unit": "s"},
            {"name": "sample_count", "value": 3.0, "unit": "1"},
            {"name": "v0", "value": 4.0, "unit": "m/s"},
            {"name": "x0", "value": 1.0, "unit": "m"},
        ],
        "baseline_is_ground_truth": False,
    }
    assert all(run["configuration"]["x0"] == 1.0 and run["configuration"]["duration"] == 2.0 for run in result.runs)
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_constant_jerk_keeps_changed_initial_state() -> None:
                                                                                       
                                                                                                   
    spec = _spec("constant_jerk", ["jerk"], x0=2.0, v0=5.0, a0=1.0, jerk=-0.25, duration=2.0, sample_count=3)
    result = _evaluate(spec)
    assert result.status == "completed", result.errors
    rows = _rows(result)
    assert rows["final_position"] == pytest.approx((14.0, 14.0 - 1.0 / 3.0), abs=1e-12)
    assert rows["final_velocity"] == pytest.approx((7.0, 6.5), abs=1e-12)
    assert rows["final_acceleration"] == pytest.approx((1.0, 0.5), abs=1e-12)
    assert result.comparison_basis["changed_parameters"] == ["jerk"]
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_harmonic_comparison_of_omega_keeps_the_planned_initial_state() -> None:
                                                                                               
                                                                           
    spec = _spec("simple_harmonic_motion", ["omega"], x0=1.0, v0=2.0, omega=2.0, duration=1.0, sample_count=2)
    assert _values(spec.baseline) == {"x0": 1.0, "v0": 2.0, "omega": 1.0, "duration": 1.0, "sample_count": 2.0}
    result = _evaluate(spec)
    assert result.status == "completed", result.errors
    rows = _rows(result)
    base_x = math.cos(1.0) + 2.0 * math.sin(1.0)
    cand_x = math.cos(2.0) + math.sin(2.0)
    assert rows["final_position"] == pytest.approx((base_x, cand_x), abs=1e-9)
    assert rows["final_velocity"] == pytest.approx(
        (-math.sin(1.0) + 2.0 * math.cos(1.0), -2.0 * math.sin(2.0) + 2.0 * math.cos(2.0)), abs=1e-9
    )
    assert rows["final_acceleration"] == pytest.approx((-base_x, -4.0 * cand_x), abs=1e-9)
    assert [item["name"] for item in result.comparison_basis["fixed"]] == ["duration", "sample_count", "v0", "x0"]
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_evaluated_parameter_at_its_reference_value_gives_a_zero_difference() -> None:
    spec = _accel(acceleration=0.0)
    result = _evaluate(spec)
    assert result.status == "completed", result.errors
    assert result.comparison_basis["changed_parameters"] == []
    assert all(row.absolute_difference == 0.0 for row in result.comparisons)


                                                                             


def _edit(settings: list[dict], name: str, **change: object) -> list[dict]:
    rows = copy.deepcopy(settings)
    for item in rows:
        if item["name"] == name:
            item.update(change)
    return rows


def test_request_that_moves_a_fixed_parameter_is_incompatible() -> None:
    spec = _accel()
    request = _request(spec)
    for role in ("baseline", "candidate"):
        moved = _evaluate(spec, **{role: _edit(request[role], "duration", value=1.0)})
        assert moved.executed is False and moved.runs == []
        assert moved.errors[0]["code"] == "incompatible"
    both = _evaluate(spec, baseline=_edit(request["baseline"], "x0", value=0.0), candidate=_edit(request["candidate"], "x0", value=0.0))
    assert both.errors[0]["code"] == "incompatible"


def test_request_with_an_incompatible_unit_is_refused() -> None:
    spec = _accel()
    request = _request(spec)
    for role in ("baseline", "candidate"):
        result = _evaluate(spec, **{role: _edit(request[role], "duration", unit="ms")})
        assert result.executed is False and result.errors[0]["code"] == "invalid_unit"


def test_model_supplied_baseline_outputs_are_not_accepted() -> None:
    spec = _accel()
    request = _request(spec)
    request["baseline"] = [{**item, "final_position": 0.0} for item in request["baseline"]]
    result = evaluate_experiment({"specification": spec, "request": request})
    assert result.executed is False and result.status == "rejected"


def test_specification_evaluating_no_comparable_parameter_is_refused() -> None:
    spec = _spec(
        "constant_acceleration", ["duration"], x0=1.0, v0=4.0, acceleration=-2.0, duration=2.0, sample_count=3
    )
    assert _values(spec.baseline) == _values(spec.planned_settings)
    result = _evaluate(spec)
    assert result.executed is False and result.runs == [] and result.comparison_basis is None
    assert result.errors[0] == {"code": "no_comparison", "message": "No independent variable is a parameter this operation compares"}


def _refingerprinted(dumped: dict) -> ExperimentSpecification:
    dumped["reproducibility"]["fingerprint"] = configuration_fingerprint(ExperimentSpecification.model_validate(dumped))
    return ExperimentSpecification.model_validate(dumped)


def test_specification_carrying_the_legacy_template_baseline_is_refused() -> None:
    spec = _accel()
    template = get_template("constant_acceleration", "1")
    dumped = spec.model_dump()
    dumped["baseline"] = [dict(item) for item in template["baseline"]]
    tampered = _refingerprinted(dumped)
    assert tampered.reproducibility.fingerprint == configuration_fingerprint(tampered)
    checked = validate_supplied_specification(tampered.model_dump(), _state(_hypothesis_of(spec)))
    assert checked.lifecycle == "rejected"
    assert any(item["code"] == "invalid_baseline" for item in checked.errors)
    result = _evaluate(tampered)
    assert result.executed is False and result.errors[0]["code"] == "invalid_baseline"


def test_specification_with_a_shifted_reference_value_is_refused() -> None:
    dumped = _accel().model_dump()
    dumped["baseline"] = _edit(dumped["baseline"], "acceleration", value=1.0)
    result = _evaluate(_refingerprinted(dumped))
    assert result.executed is False and result.errors[0]["code"] == "invalid_baseline"


def _hypothesis_of(spec: ExperimentSpecification) -> Hypothesis:
    independent = [item.name for item in spec.independent_variables]
    return Hypothesis(
        hypothesis=spec.hypothesis_statement,
        motivation="The analytical model gives a definite final state.",
        proposed_method=spec.operation,
        variables=HypothesisVariables(
            independent=independent,
            dependent=["position", "velocity"],
            controlled=[item.name for item in spec.controlled_variables],
        ),
        assumptions=["The model assumptions hold."],
        predictions=["The final state matches the closed form within tolerance."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=_EVIDENCE,
    )


                                                                             


def _record() -> dict:
    result = _evaluate(_accel())
    assert result.status == "completed", result.errors
    return result.model_dump(mode="json")


def _rebind(record: dict) -> dict:
    record["request_fingerprint"] = canonical_fingerprint(record["request"])
    record["result_fingerprint"] = canonical_fingerprint(_result_body(record))
    return record


@pytest.mark.parametrize(
    "change",
    [
        lambda basis: basis.update(baseline_is_ground_truth=True),
        lambda basis: basis.update(changed_parameters=["acceleration", "duration"]),
        lambda basis: basis["differences"][0].update(baseline=1.0),
        lambda basis: basis["fixed"].pop(),
        lambda basis: basis.update(rule="template_default"),
    ],
    ids=["ground_truth", "extra_parameter", "baseline_value", "dropped_fixed", "rule"],
)
def test_audit_rejects_a_tampered_comparison_basis(change) -> None:
    record = _record()
    change(record["comparison_basis"])
    assert audit_evaluation_record(record) == {"status": "rejected", "code": "baseline_mismatch", "observed_error": None}


def test_audit_rejects_a_rebound_request_whose_baseline_leaves_the_reference() -> None:
    record = _record()
    record["request"]["baseline"] = _edit(record["request"]["baseline"], "acceleration", value=1.0)
    record["comparison_basis"]["differences"][0]["baseline"] = 1.0
    assert audit_evaluation_record(_rebind(record))["code"] == "baseline_mismatch"


def test_audit_rejects_a_rebound_request_that_changes_a_fixed_parameter() -> None:
    record = _record()
    record["request"]["candidate"] = _edit(record["request"]["candidate"], "x0", value=2.0)
    assert audit_evaluation_record(_rebind(record))["code"] == "baseline_mismatch"


                                                                             


def test_fingerprints_are_stable_and_track_the_planned_scenario() -> None:
    first, second = _record(), _record()
    assert first["result_fingerprint"] == second["result_fingerprint"]
    assert first["request_fingerprint"] == second["request_fingerprint"]
    assert first["comparison_basis"] == second["comparison_basis"]
    other = _evaluate(_accel(duration=3.0)).model_dump(mode="json")
    assert other["specification_fingerprint"] != first["specification_fingerprint"]
    assert other["request_fingerprint"] != first["request_fingerprint"]
    assert other["result_fingerprint"] != first["result_fingerprint"]


def test_persisted_evaluation_reruns_and_is_bound_by_the_manifest() -> None:
    from test_shm_integration import _RUN as service_run
    from test_shm_integration import _repository

    service = ResearchPersistenceService(_repository(), enabled=True)
    spec = _accel()
    request = _request(spec)
    evaluation = evaluate_experiment({"specification": spec, "request": request}).model_dump(mode="json")
    service.repository.upsert_specification(service_run, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(service_run, evaluation, task_id="step-experiment")
    artifacts = service.repository.list_artifacts(service_run)
    stored = artifacts["evaluations"][0]["payload"]
    assert stored == evaluation and stored["comparison_basis"]["changed_parameters"] == ["acceleration"]
    assert audit_evaluation_record(stored, expected_request_fingerprint=evaluation["request_fingerprint"])["status"] == "matched"
    rerun = service.compare_evaluation_rerun(service_run, request, spec.model_dump(mode="json"), stored)
    assert rerun["status"] == "outputs_match" and rerun["execution_reproduced"] is True
    tampered = copy.deepcopy(request)
    tampered["baseline"] = [dict(item) for item in get_template("constant_acceleration", "1")["baseline"]]
    assert service.compare_evaluation_rerun(service_run, tampered, spec.model_dump(mode="json"), stored)["status"] == (
        "outputs_differ"
    )
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=service_run,
        question="Constant acceleration?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )
    assert evaluation["request_fingerprint"] in manifest["manifest"]["request_fingerprints"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )
