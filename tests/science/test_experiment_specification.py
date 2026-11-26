"""Deterministic tests for experiment specification generation."""

from __future__ import annotations

import pytest

from agents.research_checkpoint import EXPERIMENT_UNAVAILABLE, experiment_approval, lifecycle_for
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import Hypothesis, HypothesisVariables
from agents.research_task_planner import partial_task_plan
from science.constant_acceleration import simulate_constant_acceleration
from science.experiment_specification import (
    configuration_fingerprint,
    decide_specification_approval,
    generate_experiment_specification,
    request_specification_approval,
    validate_supplied_specification,
)
from science.integration import attach_specification
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation
from science.verify import verify_mathematics
from tools.registry import TOOLS_REGISTRY

_QUESTION = "How does constant acceleration change position and velocity?"
_REFERENCE = "lora_2021_chunk_001"


def _hypothesis(**overrides: object) -> Hypothesis:
    payload: dict[str, object] = {
        "hypothesis": "Under constant acceleration, position follows the closed form.",
        "motivation": "The analytical model gives a definite position and velocity.",
        "proposed_method": "simulate_constant_acceleration",
        "variables": HypothesisVariables(
            independent=["acceleration", "duration"],
            dependent=["position", "velocity"],
            controlled=["x0", "v0", "sample_count"],
        ),
        "assumptions": ["Acceleration is constant."],
        "predictions": ["Final position matches the closed form within tolerance."],
        "failure_conditions": ["A sample differs from the closed form by more than the tolerance."],
        "evidence_references": [_REFERENCE, "qlora_2023_chunk_001", "gap_chunk_001"],
    }
    payload.update(overrides)
    variables = payload.pop("variables")
    if isinstance(variables, HypothesisVariables):
        return Hypothesis(variables=variables, **payload)  # type: ignore[arg-type]
    return Hypothesis.model_validate(payload)


def _settings() -> list[dict[str, object]]:
    return [
        {"name": "x0", "value": 1, "unit": "m"},
        {"name": "v0", "value": 4, "unit": "m/s"},
        {"name": "acceleration", "value": -2, "unit": "m/s^2"},
        {"name": "duration", "value": 2, "unit": "s"},
        {"name": "sample_count", "value": 3, "unit": "1"},
    ]


def _state(hypothesis: Hypothesis | None = None, **wrapper: object) -> dict[str, object]:
    record = _hypothesis() if hypothesis is None else hypothesis
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    item: dict[str, object] = {
        "hypothesis_id": "hypothesis-001",
        "kind": "proposed",
        "established": False,
        "record": record.model_dump(),
    }
    item.update(wrapper)
    return {
        "question": _QUESTION,
        "run_id": "run-00000001",
        "hypotheses": [item],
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


def _request(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "specification_id": "spec-00000001",
        "hypothesis_id": "hypothesis-001",
        "task_id": "step-experiment",
        "template_id": "constant_acceleration",
        "template_version": "1",
        "planned_settings": _settings(),
        "trials": 1,
    }
    payload.update(overrides)
    return payload


def _generate(state: dict[str, object] | None = None, **overrides: object):
    return generate_experiment_specification(
        {"state": _state() if state is None else state, "request": _request(**overrides)}
    )


def test_valid_specification_comes_from_a_proposed_hypothesis() -> None:
    result = _generate()
    assert result.generated is True
    assert result.executed is False
    assert result.experiment_executed is False
    assert result.hypothesis_established is False
    assert result.lifecycle == "validated"
    assert result.execution_status == "not_executed"
    spec = result.specification
    assert spec is not None
    assert spec.hypothesis_statement.startswith("Under constant acceleration")
    assert spec.operation == "simulate_constant_acceleration"
    assert spec.template_id == "constant_acceleration"
    assert spec.template_version == "1"
    assert spec.schema_version == 1
    assert spec.trials == 1
    assert spec.resource_limits.experiment_execution_budget == 0
    assert spec.reproducibility.result_fingerprint is None
    assert spec.reproducibility.fingerprint is not None
    assert spec.predictions == ["Final position matches the closed form within tolerance."]
    assert "A sample differs from the closed form by more than the tolerance." in spec.falsifying_observations
    assert {item.name for item in spec.independent_variables} == {"acceleration", "duration"}
    assert {item.name for item in spec.controlled_variables} == {"x0", "v0", "sample_count"}
    assert next(item.value for item in spec.baseline if item.name == "acceleration") == 0.0
    assert spec.metrics == ["max_absolute_error", "max_relative_error"]
    assert spec.expected_outputs[1].unit == "m"


def test_unknown_and_mismatched_hypothesis_ids_are_rejected() -> None:
    unknown = _generate(hypothesis_id="hypothesis-009")
    assert unknown.generated is False
    assert unknown.executed is False
    assert unknown.errors[0]["code"] == "unknown_hypothesis"
    assert unknown.specification is None

    state = _state()
    state["hypotheses"] = [
        {
            "hypothesis_id": "hypothesis-002",
            "kind": "proposed",
            "established": False,
            "record": _hypothesis().model_dump(),
        }
    ]
    mismatched = generate_experiment_specification({"state": state, "request": _request()})
    assert mismatched.errors[0]["code"] == "unknown_hypothesis"


def test_generation_preserves_hypothesis_status_and_research_state() -> None:
    state = _state()
    plan = state["research_task_plan"]
    assert isinstance(plan, dict)
    before = [
        (task["task_id"], task["status"], task["attempts"], task["executed"])
        for task in plan["tasks"]
    ]
    policy = RefinementPolicy()
    report = attach_specification(state, _request(), policy)

    assert report["hypotheses"] is state["hypotheses"]
    assert state["hypotheses"][0]["kind"] == "proposed"
    assert state["hypotheses"][0]["established"] is False
    assert report["claims"] is state["claims"]
    assert report["research_task_plan"] is plan
    assert plan["experiment_executed"] is False
    assert plan["hypotheses_established"] is False
    assert [
        (task["task_id"], task["status"], task["attempts"], task["executed"])
        for task in plan["tasks"]
    ] == before
    assert "The missing comparison has not been retrieved." in plan["unresolved_questions"]
    assert report["refinement_budget_used"] is state["refinement_budget_used"]
    assert report["experiment_execution_budget"] == 0
    assert report["experiment_executed"] is False
    assert report["task_executed"] is False
    assert policy.experiment_execution_budget == 0
    assert report["specification_result"]["lifecycle"] == "validated"
    with pytest.raises(ValueError):
        attach_specification(state, _request(), object())  # type: ignore[arg-type]


def test_existing_evidence_is_linked_without_new_citations() -> None:
    result = _generate()
    spec = result.specification
    assert spec is not None
    assert spec.supporting_references == [_REFERENCE]
    assert spec.contradicting_references == ["qlora_2023_chunk_001"]
    assert spec.unresolved_references == ["gap_chunk_001"]
    assert "invented_chunk_001" not in spec.supporting_references

    state = _state()
    record = _hypothesis().model_dump()
    record["evidence_references"] = [_REFERENCE, "missing_chunk_001"]
    state["hypotheses"][0]["record"] = record
    rejected = generate_experiment_specification({"state": state, "request": _request()})
    assert rejected.errors[0]["code"] == "invalid_reference"
    assert rejected.specification is None


def test_vague_hypotheses_stay_incomplete() -> None:
    state = _state()
    state["hypotheses"] = [
        {
            "hypothesis_id": "hypothesis-001",
            "kind": "proposed",
            "established": False,
            "record": {"hypothesis": "A proposal."},
        }
    ]
    vague = generate_experiment_specification({"state": state, "request": _request()})
    assert vague.lifecycle == "incomplete"
    assert vague.generated is False
    assert vague.executed is False
    assert vague.specification is None
    assert vague.missing_information

    broad = _hypothesis(
        proposed_method="Compare the method with a fixed baseline on the same data.",
        variables=HypothesisVariables(
            independent=["adaptation method"],
            dependent=["measured cost"],
            controlled=["data"],
        ),
    )
    incomplete = generate_experiment_specification({"state": _state(broad), "request": _request()})
    assert incomplete.lifecycle == "incomplete"
    assert incomplete.specification is None
    assert any("approved template" in item for item in incomplete.missing_information)


def test_schema_rejects_malformed_specifications() -> None:
    malformed = _generate(specification_id="spec-short")
    assert malformed.generated is False
    assert malformed.errors[0]["code"] == "malformed"
    extra = _generate(code_execution="python")
    assert extra.errors[0]["code"] == "unsupported"
    assert extra.specification is None

    supplied = validate_supplied_specification({"specification_id": "broken"}, _state())
    assert supplied.lifecycle == "rejected"
    assert supplied.specification is None


def test_unknown_templates_and_operations_fail_closed() -> None:
    unknown = _generate(template_id="fluid_dynamics")
    assert unknown.errors[0]["code"] == "unknown_template"
    assert unknown.executed is False
    operation = _generate(operation="simulate_fluid")
    assert operation.errors[0]["code"] == "unknown_operation"
    assert "generate_experiment_specification" in COMPUTATION_OPERATIONS
    assert "generate_experiment_specification" not in TOOLS_REGISTRY
    unsupported = run_registered_computation("run_experiment", _request())
    assert unsupported.executed is False
    assert unsupported.status == "unsupported"


def test_ranges_units_dimensions_and_limits_are_enforced() -> None:
    too_many = _generate(planned_settings=[
        {"name": "x0", "value": 0, "unit": "m"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": 0, "unit": "m/s^2"},
        {"name": "duration", "value": 1, "unit": "s"},
        {"name": "sample_count", "value": 300, "unit": "1"},
    ])
    assert too_many.lifecycle == "rejected"
    assert too_many.executed is False
    assert too_many.specification is not None
    assert any(item["code"] == "invalid_range" for item in too_many.errors)
    assert next(item.value for item in too_many.specification.planned_settings if item.name == "sample_count") == 300

    bad_unit = _generate(planned_settings=[
        {"name": "x0", "value": 0, "unit": "cm"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": 0, "unit": "m/s^2"},
        {"name": "duration", "value": 1, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ])
    assert bad_unit.errors[0]["code"] == "invalid_unit"

    loose = _generate(absolute_tolerance=1e-3)
    assert loose.lifecycle == "rejected"
    assert loose.specification is not None
    assert loose.specification.absolute_tolerance == 1e-3
    assert any(item["code"] == "limit_exceeded" for item in loose.errors)

    zero_duration = _generate(planned_settings=[
        {"name": "x0", "value": 0, "unit": "m"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": 0, "unit": "m/s^2"},
        {"name": "duration", "value": 0, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ])
    assert zero_duration.errors[0]["code"] == "invalid_range"


def test_dimensions_baseline_controls_outputs_and_criteria(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("science.experiment_specification.unit_matches", lambda *_args, **_kwargs: False)
    rejected = _generate()
    assert rejected.errors[0]["code"] == "incompatible_dimensions"
    assert rejected.executed is False
    monkeypatch.undo()

    original = _generate()
    spec = original.specification
    assert spec is not None
    dumped = spec.model_dump()
    dumped["baseline"][2]["value"] = 9.0
    baseline = validate_supplied_specification(dumped, _state())
    assert baseline.specification is not None
    assert baseline.lifecycle == "rejected"
    assert baseline.specification.baseline[2].value == 9.0
    assert any(item["code"] == "invalid_baseline" for item in baseline.errors)

    dumped = spec.model_dump()
    dumped["success_criteria"] = dumped["success_criteria"][:-1]
    criteria = validate_supplied_specification(dumped, _state())
    assert any(item["code"] == "invalid_criteria" for item in criteria.errors)

    dumped = spec.model_dump()
    dumped["expected_outputs"][1]["unit"] = "s"
    outputs = validate_supplied_specification(dumped, _state())
    assert any(item["code"] == "invalid_output" for item in outputs.errors)

    dumped = spec.model_dump()
    dumped["resource_limits"]["max_sample_count"] = 1000
    limits = validate_supplied_specification(dumped, _state())
    assert limits.specification is not None
    assert limits.specification.resource_limits.max_sample_count == 1000
    assert any(item["code"] == "limit_exceeded" for item in limits.errors)

    dumped = spec.model_dump()
    dumped["controlled_variables"].append(dumped["independent_variables"].pop())
    controls = validate_supplied_specification(dumped, _state())
    assert any(item["code"] == "invalid_controls" for item in controls.errors)


def test_fingerprints_are_stable_and_change_with_the_configuration() -> None:
    first = _generate()
    second = _generate()
    assert first.specification is not None and second.specification is not None
    assert first.specification.reproducibility.fingerprint == second.specification.reproducibility.fingerprint
    assert first.specification.reproducibility.fingerprint == configuration_fingerprint(first.specification)
    assert first.specification.reproducibility.result_fingerprint is None
    assert first.specification.reproducibility.schema_version == 1
    assert first.specification.reproducibility.template_version == "1"

    reordered = _generate(planned_settings=list(reversed(_settings())))
    assert reordered.specification is not None
    assert reordered.specification.reproducibility.fingerprint == first.specification.reproducibility.fingerprint

    changed = _generate(planned_settings=[
        {"name": "x0", "value": 1, "unit": "m"},
        {"name": "v0", "value": 4, "unit": "m/s"},
        {"name": "acceleration", "value": -3, "unit": "m/s^2"},
        {"name": "duration", "value": 2, "unit": "s"},
        {"name": "sample_count", "value": 3, "unit": "1"},
    ])
    assert changed.specification is not None
    assert changed.specification.reproducibility.fingerprint != first.specification.reproducibility.fingerprint
    altered = first.specification.model_copy(
        update={"success_criteria": [*first.specification.success_criteria, "An extra criterion."]}
    )
    assert configuration_fingerprint(altered) != first.specification.reproducibility.fingerprint


def test_generation_does_not_call_the_simulator(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"count": 0}

    def _boom(*_args: object, **_kwargs: object) -> None:
        called["count"] += 1
        raise AssertionError("simulation ran")

    monkeypatch.setitem(COMPUTATION_OPERATIONS, "simulate_constant_acceleration", _boom)
    result = _generate()
    assert called["count"] == 0
    assert result.lifecycle == "validated"
    assert result.executed is False
    assert result.specification is not None
    assert result.specification.operation == "simulate_constant_acceleration"


def test_approval_stays_separate_from_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {"count": 0}

    def _boom(*_args: object, **_kwargs: object) -> None:
        called["count"] += 1
        raise AssertionError("simulation ran")

    monkeypatch.setitem(COMPUTATION_OPERATIONS, "simulate_constant_acceleration", _boom)
    generated = _generate()
    spec = generated.specification
    assert spec is not None
    fingerprint = spec.reproducibility.fingerprint
    waiting = request_specification_approval(spec)
    assert waiting.lifecycle == "awaiting_approval"
    assert waiting.executed is False
    assert waiting.execution_status == "not_executed"
    assert waiting.specification is not None
    assert waiting.specification.reproducibility.fingerprint == fingerprint
    assert waiting.specification.approval is not None

    mismatched = decide_specification_approval(
        waiting.specification,
        {
            "action_id": waiting.specification.approval.action_id,
            "decision_id": "decision-00000001",
            "decision": "approved",
            "fingerprint": "0" * 64,
        },
    )
    assert mismatched.lifecycle == "awaiting_approval"
    assert mismatched.errors[0]["code"] == "mismatched_approval"
    assert mismatched.executed is False

    approved = decide_specification_approval(
        waiting.specification,
        {
            "action_id": waiting.specification.approval.action_id,
            "decision_id": "decision-00000001",
            "decision": "approved",
            "fingerprint": fingerprint,
        },
    )
    assert approved.executed is False
    assert approved.experiment_executed is False
    assert approved.execution_status == "execution_unavailable"
    assert approved.specification is not None
    assert approved.specification.approval is not None
    assert approved.specification.approval.status == "approved"
    assert approved.specification.reproducibility.fingerprint == fingerprint
    assert called["count"] == 0

    state = _state()
    gate = experiment_approval(state)
    assert gate is not None
    assert gate.action_type == "experiment_execution"
    assert gate.status == "pending"
    assert gate.action_id != waiting.specification.approval.action_id
    assert lifecycle_for(EXPERIMENT_UNAVAILABLE, None) == "limited"
    assert state["hypotheses"][0]["established"] is False


def test_established_hypothesis_is_rejected_and_c1_c2_still_run() -> None:
    state = _state(established=True)
    rejected = generate_experiment_specification({"state": state, "request": _request()})
    assert rejected.errors[0]["code"] == "invalid_hypothesis"
    assert state["hypotheses"][0]["established"] is True
    assert state["hypotheses"][0]["kind"] == "proposed"

    checked = verify_mathematics(
        {
            "request_id": "calc-00000001",
            "expression": "2 + 3 * 4",
            "operations": ["numeric"],
            "variables": [],
        }
    )
    assert checked.executed is True
    assert checked.numeric is not None
    assert checked.numeric["samples"][0]["left"] == 14
    simulated = simulate_constant_acceleration(
        {
            "request_id": "sim-00000001",
            "x0": 1.0,
            "v0": 4.0,
            "acceleration": -2.0,
            "duration": 2.0,
            "sample_count": 3,
        }
    )
    assert simulated.executed is True
    assert simulated.numerical_integration is False
    assert [(sample.time, sample.position, sample.velocity) for sample in simulated.samples] == [
        (0.0, 1.0, 4.0),
        (1.0, 4.0, 2.0),
        (2.0, 5.0, 0.0),
    ]
