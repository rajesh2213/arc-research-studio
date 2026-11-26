"""D1.2.1: constant-jerk results in validation, specifications, and persistence.

Literal expected values were worked by hand from
    x = x0 + v0 t + a0 t^2/2 + j t^3/6,  v = v0 + a0 t + j t^2/2,  a = a0 + j t
before the operation was run, and have not been reviewed by a person. The
audit under test uses its own arithmetic and never calls the operation.
"""

from __future__ import annotations

import copy
import math

import pytest

from agents.research_schemas import Hypothesis, HypothesisVariables
from agents.research_task_planner import partial_task_plan
from persistence.repository import ResearchRunRepository
from persistence.service import ResearchPersistenceService, _with_operation
from persistence.errors import PayloadInvalid
from persistence.sqlite import isolated_sqlite_factory
from science.constant_acceleration import simulate_constant_acceleration
from science.constant_jerk import simulate_constant_jerk
from science.evaluation import evaluate_experiment
from science.experiment_specification import (
    decide_specification_approval,
    generate_experiment_specification,
    request_specification_approval,
    validate_supplied_specification,
)
from science.independent_validation import (
    audit_constant_jerk_record,
    audit_evaluation_record,
    audit_simulation_record,
    hand_jerk_state,
)

_QUESTION = "How does constant jerk change position, velocity, and acceleration?"
_REFERENCE = "lora_2021_chunk_001"
_RUN = "run-d1200001"

                                          
NEGATIVE_JERK = (
    {"x0": 10.0, "v0": 2.0, "a0": 1.0, "jerk": -3.0, "duration": 2.0, "sample_count": 3},
    [(0.0, 10.0, 2.0, 1.0), (1.0, 12.0, 1.5, -2.0), (2.0, 12.0, -2.0, -5.0)],
)
MOTORBOAT_STOP = math.sqrt(40.0)
MOTORBOAT = (
    {"x0": 0.0, "v0": 5.0, "a0": 0.0, "jerk": -0.25, "duration": MOTORBOAT_STOP, "sample_count": 2},
    [(0.0, 0.0, 5.0, 0.0), (MOTORBOAT_STOP, 10.0 / 3.0 * MOTORBOAT_STOP, 0.0, -MOTORBOAT_STOP / 4.0)],
)


def _record(inputs: dict, request_id: str = "sim-jerkint01") -> dict:
    return simulate_constant_jerk({"request_id": request_id, **inputs}).model_dump(mode="json")


def _accel_record() -> dict:
    return simulate_constant_acceleration(
        {"request_id": "sim-accelint1", "x0": 1.0, "v0": 4.0, "acceleration": -2.0, "duration": 2.0, "sample_count": 3}
    ).model_dump(mode="json")


                                                                              


@pytest.mark.parametrize(("inputs", "rows"), [NEGATIVE_JERK, MOTORBOAT], ids=["negative_jerk", "motorboat"])
def test_results_match_hand_values_and_pass_the_audit(inputs: dict, rows: list) -> None:
    record = _record(inputs)
    observed = [(s["time"], s["position"], s["velocity"], s["acceleration"]) for s in record["samples"]]
    for got, want in zip(observed, rows, strict=True):
        assert got == pytest.approx(want, rel=1e-12, abs=1e-12)
    assert audit_constant_jerk_record(record)["status"] == "matched"
    assert record["provenance"]["simulator"] == "constant_jerk"
    assert record["inputs"]["jerk"]["unit"] == "m/s^3"
    assert record["assumptions"][0] == "Jerk is constant, so acceleration changes linearly with time."
    assert record["physical_validity"] == "not_assessed"


def test_audit_arithmetic_agrees_with_hand_values() -> None:
    for (t, x, v, a) in NEGATIVE_JERK[1]:
        assert hand_jerk_state(10.0, 2.0, 1.0, -3.0, t) == pytest.approx((x, v, a), abs=1e-12)


def _mutate(record: dict, change) -> dict:
    copied = copy.deepcopy(record)
    change(copied)
    return copied


@pytest.mark.parametrize(
    ("change", "status", "code"),
    [
        (lambda r: r.pop("provenance"), "rejected", "missing_provenance"),
        (lambda r: r.update(schema_version=2), "rejected", "incompatible_schema"),
        (lambda r: r["provenance"].update(engine="c2/constant-acceleration"), "rejected", "inconsistent_metadata"),
        (lambda r: r["provenance"].update(numerical_integration=True), "rejected", "inconsistent_metadata"),
        (lambda r: r.update(model="constant_acceleration"), "rejected", "inconsistent_metadata"),
        (lambda r: r.update(evaluation="exact_constant_acceleration"), "rejected", "inconsistent_metadata"),
        (lambda r: r.update(assumptions=["Acceleration is constant."]), "rejected", "inconsistent_metadata"),
        (lambda r: r["samples"][1].pop("acceleration"), "rejected", "missing_quantity"),
        (lambda r: r["samples"][1].update(position=math.nan), "rejected", "non_finite"),
        (lambda r: r["samples"][1].update(velocity="1.5"), "rejected", "non_finite"),
        (lambda r: r["samples"][1].update(acceleration_unit="m/s^3"), "rejected", "invalid_unit"),
        (lambda r: r["inputs"]["jerk"].update(unit="m/s^2"), "unverifiable", "missing_inputs"),
        (lambda r: r["inputs"].pop("a0"), "unverifiable", "missing_inputs"),
        (lambda r: r["samples"][1].update(position=12.001), "rejected", "reference_mismatch"),
        (lambda r: r["samples"][2].update(acceleration=-5.1), "rejected", "reference_mismatch"),
        (lambda r: r["inputs"]["jerk"].update(value=-3.1), "rejected", "reference_mismatch"),
        (lambda r: r["samples"].pop(), "rejected", "missing_sample"),
        (lambda r: r["samples"].__setitem__(2, dict(r["samples"][1])), "rejected", "duplicated_sample"),
        (lambda r: r["samples"].reverse(), "rejected", "reordered_sample"),
        (lambda r: r.update(executed=False), "rejected", "fabricated_output"),
        (lambda r: r.update(consistency=None), "rejected", "reference_mismatch"),
        (lambda r: r.update(physical_validity="established"), "rejected", "overstated"),
        (lambda r: r.update(physical_validity="not_established"), "rejected", "overstated"),
        (lambda r: r.update(scientific_discovery="established"), "rejected", "overstated"),
        (lambda r: r.update(hypothesis_confirmation=True), "rejected", "overstated"),
        (lambda r: r.update(experiment_execution_budget=1), "rejected", "limit_exceeded"),
        (lambda r: r.update(statistical_significance=0.01), "rejected", "overstated"),
    ],
)
def test_audit_rejects_malformed_and_overstated_records(change, status: str, code: str) -> None:
    audited = audit_constant_jerk_record(_mutate(_record(NEGATIVE_JERK[0]), change))
    assert (audited["status"], audited["code"]) == (status, code)


def test_failed_and_refused_results_are_reported_as_failures() -> None:
    refused = _record({**NEGATIVE_JERK[0], "jerk": 2_000_000.0})
    assert audit_constant_jerk_record(refused) == {"status": "failed", "code": "limit_exceeded", "observed_error": None}
    assert audit_constant_jerk_record("not a record")["code"] == "malformed"


def test_results_cannot_be_relabelled_across_operations() -> None:
    jerk = _record(NEGATIVE_JERK[0])
    accel = _accel_record()
    assert audit_simulation_record(accel)["status"] == "matched"
    assert audit_simulation_record(jerk)["code"] == "unsupported"
    assert audit_constant_jerk_record(accel)["code"] == "unsupported"
    disguised_accel = _mutate(accel, lambda r: r["provenance"].update(simulator="constant_jerk", simulator_version="d1.2"))
    assert audit_constant_jerk_record(disguised_accel)["code"] == "inconsistent_metadata"
    disguised_jerk = _mutate(
        jerk, lambda r: r["provenance"].update(simulator="constant_acceleration", simulator_version="c2.1")
    )
    assert audit_simulation_record(disguised_jerk)["status"] == "rejected"


                                                                             


def _hypothesis(**overrides: object) -> Hypothesis:
    payload: dict[str, object] = {
        "hypothesis": "Under constant jerk, position follows the cubic closed form.",
        "motivation": "The analytical model gives a definite position, velocity, and acceleration.",
        "proposed_method": "simulate_constant_jerk",
        "variables": HypothesisVariables(
            independent=["jerk", "duration"],
            dependent=["position", "velocity", "acceleration"],
            controlled=["x0", "v0", "a0", "sample_count"],
        ),
        "assumptions": ["Jerk is constant."],
        "predictions": ["Final position matches the closed form within tolerance."],
        "failure_conditions": ["A sample differs from the closed form by more than the tolerance."],
        "evidence_references": [_REFERENCE, "qlora_2023_chunk_001", "gap_chunk_001"],
    }
    payload.update(overrides)
    variables = payload.pop("variables")
    return Hypothesis(variables=variables, **payload)  # type: ignore[arg-type]


def _state(hypothesis: Hypothesis | None = None) -> dict[str, object]:
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    return {
        "question": _QUESTION,
        "run_id": _RUN,
        "hypotheses": [
            {
                "hypothesis_id": "hypothesis-001",
                "kind": "proposed",
                "established": False,
                "record": (hypothesis or _hypothesis()).model_dump(),
            }
        ],
        "claims": [
            {
                "claim_id": "claim-001",
                "support_status": "contested",
                "supporting_references": [_REFERENCE],
                "contradicting_references": ["qlora_2023_chunk_001"],
                "unresolved_references": ["gap_chunk_001"],
            }
        ],
        "evidence": [
            {"chunk_id": _REFERENCE, "text": "A retrieved passage."},
            {"chunk_id": "qlora_2023_chunk_001", "text": "A second passage."},
            {"chunk_id": "gap_chunk_001", "text": "A third passage."},
        ],
        "research_task_plan": plan,
        "refinement_budget_used": {"rounds": 1, "tasks": 1, "planning_attempts": 1, "stalls": 0},
    }


def _settings(**values: float) -> list[dict[str, object]]:
    planned = {"x0": 0.0, "v0": 5.0, "a0": 0.0, "jerk": -0.25, "duration": 6.0, "sample_count": 3}
    planned.update(values)
    units = {"x0": "m", "v0": "m/s", "a0": "m/s^2", "jerk": "m/s^3", "duration": "s", "sample_count": "1"}
    return [{"name": name, "value": value, "unit": units[name]} for name, value in planned.items()]


def _generate(state: dict | None = None, **request: object):
    payload = {
        "specification_id": "spec-d1200001",
        "hypothesis_id": "hypothesis-001",
        "task_id": "step-experiment",
        "template_id": "constant_jerk",
        "template_version": "1",
        "planned_settings": _settings(),
        "trials": 1,
    }
    payload.update(request)
    return generate_experiment_specification({"state": state or _state(), "request": payload})


def test_specification_references_the_jerk_operation_and_keeps_gates() -> None:
    result = _generate()
    assert result.lifecycle == "validated", result.errors
    spec = result.specification
    assert spec.operation == "simulate_constant_jerk"
    assert spec.operation_version == "d1.2"
    assert {item.name: item.unit for item in spec.planned_settings}["jerk"] == "m/s^3"
    assert spec.resource_limits.experiment_execution_budget == 0
    assert result.executed is False and result.experiment_executed is False
    assert result.hypothesis_established is False
    waiting = request_specification_approval(spec)
    assert waiting.lifecycle == "awaiting_approval"
    approved = decide_specification_approval(
        waiting.specification,
        {
            "action_id": waiting.specification.approval.action_id,
            "decision_id": "decision-d1200001",
            "decision": "approved",
            "fingerprint": spec.reproducibility.fingerprint,
        },
    )
    assert approved.execution_status == "execution_unavailable"
    assert approved.executed is False and approved.experiment_executed is False


@pytest.mark.parametrize(
    ("request_overrides", "code"),
    [
        ({"planned_settings": _settings() + [{"name": "drag_coefficient", "value": 1.0, "unit": "1"}]}, "invalid_range"),
        ({"planned_settings": _settings()[:-1] + [{"name": "jerk", "value": -0.25, "unit": "m/s^3"}]}, "invalid_range"),
        ({"operation": "simulate_constant_acceleration"}, "unknown_operation"),
        ({"template_id": "constant_jerk", "template_version": "2"}, "unknown_template"),
    ],
)
def test_invalid_specification_requests_are_rejected(request_overrides: dict, code: str) -> None:
    result = _generate(**request_overrides)
    assert result.lifecycle == "rejected"
    assert result.errors[0]["code"] == code
    assert result.executed is False


@pytest.mark.parametrize(
    ("values", "code"),
    [
        ({"jerk": 2_000_000.0}, "invalid_range"),
        ({"sample_count": 257}, "invalid_range"),
        ({"duration": 0.0}, "invalid_range"),
        ({"a0": 1_000_000.0, "jerk": -100_000.0, "duration": 20.0}, "outside_model_envelope"),
        ({"jerk": 1_000_000.0, "duration": 3.0}, "outside_model_envelope"),
    ],
)
def test_specifications_cannot_bypass_limits_or_the_envelope(values: dict, code: str) -> None:
    result = _generate(planned_settings=_settings(**values))
    assert result.lifecycle == "rejected"
    assert any(item["code"] == code for item in result.errors), result.errors


def test_wrong_unit_and_wrong_hypothesis_method_are_rejected() -> None:
    wrong_unit = [dict(item, unit="m/s^2") if item["name"] == "jerk" else item for item in _settings()]
    assert any(item["code"] in {"invalid_unit", "invalid_range"} for item in _generate(planned_settings=wrong_unit).errors)
    accel_method = _hypothesis(proposed_method="simulate_constant_acceleration")
    assert _generate(state=_state(accel_method)).lifecycle == "incomplete"


def test_supplied_specification_tampering_is_rejected() -> None:
    spec = _generate().specification
    dumped = spec.model_dump()
    for item in dumped["planned_settings"]:
        if item["name"] == "jerk":
            item["value"] = 1_000_000.0
        if item["name"] == "duration":
            item["value"] = 3.0
    tampered = validate_supplied_specification(dumped, _state())
    assert tampered.lifecycle == "rejected"
    assert any(item["code"] == "outside_model_envelope" for item in tampered.errors)
    dumped = spec.model_dump()
    dumped["operation"] = "simulate_constant_acceleration"
    assert any(item["code"] == "unknown_operation" for item in validate_supplied_specification(dumped, _state()).errors)


def _jerk_request(spec, baseline: list[dict] | None = None) -> dict:
    return {
        "evaluation_id": "eval-d1200001",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": "constant_jerk",
        "template_version": "1",
        "simulator_version": "d1.2",
        "metrics": ["final_acceleration", "final_position", "final_velocity"],
        "baseline": baseline if baseline is not None else [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
    }


def test_jerk_comparison_keeps_the_planned_scenario() -> None:
                                                           
                                                                                        
    spec = _generate().specification
    assert {item.name: item.value for item in spec.baseline} == {
        "x0": 0.0, "v0": 5.0, "a0": 0.0, "jerk": 0.0, "duration": 6.0, "sample_count": 3.0
    }
    result = evaluate_experiment({"specification": spec, "request": _jerk_request(spec)})
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}
    assert rows["final_position"] == pytest.approx((30.0, 21.0), abs=1e-12)
    assert rows["final_velocity"] == pytest.approx((5.0, 0.5), abs=1e-12)
    assert rows["final_acceleration"] == pytest.approx((0.0, -1.5), abs=1e-12)
    assert result.comparison_basis["changed_parameters"] == ["jerk"]
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_evaluator_refuses_jerk_request_that_moves_a_control() -> None:
    spec = _generate().specification
    baseline = [item.model_dump() for item in spec.baseline]
    for item in baseline:
        if item["name"] == "duration":
            item["value"] = 1.0
    result = evaluate_experiment({"specification": spec, "request": _jerk_request(spec, baseline)})
    assert result.executed is False and result.runs == []
    assert result.errors[0]["code"] == "incompatible"


                                                                              


def _repository() -> ResearchRunRepository:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": _QUESTION, "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    return repository


def test_jerk_result_round_trips_through_persistence() -> None:
    repository = _repository()
    record = _with_operation(_record(MOTORBOAT[0]))
    assert record["operation"] == "simulate_constant_jerk"
    stored = repository.record_computation_with_provenance(_RUN, record, task_id="step-experiment")
    assert stored["provenance_recorded"] is True
    [row] = repository.list_artifacts(_RUN)["computations"]
    assert row["operation"] == "simulate_constant_jerk"
    assert row["simulator_version"] == "d1.2"
    assert row["status"] == "completed"
    assert row["payload"] == record
    payload = row["payload"]
    assert payload["samples"][-1]["position"] == record["samples"][-1]["position"]
    assert payload["samples"][-1]["acceleration_unit"] == "m/s^2"
    assert payload["inputs"]["jerk"] == {"value": -0.25, "unit": "m/s^3"}
    assert payload["provenance"]["method"] == "closed_form_constant_jerk"
    assert payload["assumptions"] == record["assumptions"]
    assert payload["physical_validity"] == "not_assessed"
    assert payload["experiment_execution_budget"] == 0
    assert audit_constant_jerk_record(payload)["status"] == "matched"


def test_service_executes_and_stores_through_the_registry() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    outcome = service.execute_registered(_RUN, "simulate_constant_jerk", {"request_id": "sim-jerkint02", **NEGATIVE_JERK[0]})
    assert outcome["execution_outcome"] == "completed"
    assert outcome["result"]["operation"] == "simulate_constant_jerk"
    assert service.computation_outcome(_RUN, outcome["intent_fingerprint"]) == "completed"


def test_unknown_operations_and_result_ids_stay_rejected() -> None:
    repository = _repository()
    record = _with_operation(_record(NEGATIVE_JERK[0]))
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, {**record, "operation": "simulate_drag"})
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, {**record, "result_id": "dragres-0000001"})
    unlabelled = {key: value for key, value in record.items() if key not in {"operation", "model"}}
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, _with_operation(unlabelled))
