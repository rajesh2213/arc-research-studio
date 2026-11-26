"""D1.6: a physics question through the research graph to a computed, audited, reported result.

The model is scripted and retrieval is a fake facade. Expected values are written
here from the textbook closed forms; they are not taken from the operations or a model.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest

from agents.research_graph import build_research_graph
from agents.research_schemas import (
    CritiqueWeakness,
    GapEvidence,
    Hypothesis,
    HypothesisVariables,
    PhysicsComputationPlan,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from agents.research_task_planner import partial_task_plan
from persistence.manifest import build_run_manifest
from persistence.repository import ResearchRunRepository
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService
from persistence.sqlite import isolated_sqlite_factory
from science.experiment_templates import TEMPLATES
from science.independent_validation import audit_evaluation_record, canonical_fingerprint
from science.operation_contract import CONTRACTS_BY_OPERATION, SIMULATION_OPERATIONS, result_prefix
from science.physics_workflow import build_physics_report, physics_catalog, run_physics_stage
from tests.agents.test_research_graph import FakeStructuredModel, RecordingExecutor
from tests.tools.test_langchain_tools import FakeGraphRepository
from tests.tools.test_retrieve_evidence import FakeRetrievalFacade, _hit
from tools.executor import ToolDependencies, ToolExecutor

_REFERENCE = "kinematics_chunk_001"
_RUN = "run-d1600001"
_QUESTION = "How does the vertical launch speed change a projectile's state after one second under uniform gravity?"
_G = 9.81
_PLAN = ResearchPlan(
    subquestions=["What does uniform gravity do to a launched projectile?"],
    search_queries=["projectile"],
    required_evidence=["projectile trajectory gravity"],
)
_SYNTHESIS = SynthesisResult(
    methods=["Uniform-gravity projectile model"],
    agreements=["A projectile under uniform gravity follows a parabolic trajectory"],
    contradictions=[],
    limitations=["The retrieved passage reports no measured trajectories."],
    evidence_references=[_REFERENCE],
)
_PROJECTILE_UNITS = {"x0": "m", "y0": "m", "vx0": "m/s", "vy0": "m/s", "g": "m/s^2", "duration": "s", "sample_count": "1"}


def _executor() -> RecordingExecutor:
    hit = _hit(
        chunk_id=_REFERENCE,
        paper_id="kinematics_notes",
        paper_title="Projectile kinematics notes",
        text="A projectile launched under uniform gravity follows a parabolic trajectory.",
    )
    return RecordingExecutor(
        inner=ToolExecutor(
            ToolDependencies(retrieval_facade=FakeRetrievalFacade([hit]), graph_repository=FakeGraphRepository())
        )
    )


def _hypothesis(**change: Any) -> Hypothesis:
    fields: dict[str, Any] = {
        "hypothesis": "Under uniform gravity the vertical launch speed sets the height and vertical velocity after one second.",
        "motivation": "The retrieved passage describes parabolic motion under uniform gravity.",
        "proposed_method": "simulate_projectile_motion",
        "variables": HypothesisVariables(
            independent=["vy0"],
            dependent=["x", "y", "vx", "vy"],
            controlled=["x0", "y0", "vx0", "g", "duration", "sample_count"],
        ),
        "assumptions": ["Drag is negligible over one second."],
        "predictions": ["Height after one second rises with the vertical launch speed."],
        "failure_conditions": ["Height after one second does not change with the vertical launch speed."],
        "evidence_references": [_REFERENCE],
    }
    fields.update(change)
    return Hypothesis(**fields)


def _settings(**change: float) -> list[dict[str, Any]]:
    values: dict[str, Any] = {"x0": 0.0, "y0": 0.0, "vx0": 0.0, "vy0": 12.0, "g": _G, "duration": 1.0, "sample_count": 2}
    values.update(change)
    return [{"name": name, "value": value, "unit": _PROJECTILE_UNITS[name]} for name, value in values.items()]


def _sweep(parameter: str, lower: float, upper: float) -> dict[str, Any]:
    return {"parameter": parameter, "lower": lower, "upper": upper, "samples": 3, "unit": _PROJECTILE_UNITS[parameter]}


def _computation_plan(**change: Any) -> PhysicsComputationPlan:
    fields: dict[str, Any] = {
        "operation": "simulate_projectile_motion",
        "planned_settings": _settings(),
        "sensitivity": _sweep("vy0", 10.0, 14.0),
        "uncertainty": _sweep("vy0", 11.5, 12.5),
        "unsupported_reason": None,
    }
    fields.update(change)
    return PhysicsComputationPlan(**fields)


def _outputs(hypothesis: Hypothesis | None = None, *physics: Any) -> list[Any]:
    return [
        _PLAN,
        _SYNTHESIS,
        ResearchGap(
            gap="The retrieved passage does not give the state after a fixed time.",
            evidence=[
                GapEvidence(
                    paper_id=_REFERENCE,
                    finding="The passage describes the trajectory shape.",
                    how_it_supports_gap="It does not give positions or velocities at a fixed time.",
                )
            ],
            why_unsolved="The retrieved material contains no worked state.",
        ),
        hypothesis or _hypothesis(),
        ResearchCritique(
            weaknesses=[
                CritiqueWeakness(
                    issue="Drag is assumed away without retrieved support.",
                    severity="potential",
                    why_it_matters="Drag changes the state after one second for light projectiles.",
                )
            ],
            counterexamples=[],
            missing_baselines=[],
            proposed_tests=[],
        ),
        partial_task_plan(_QUESTION, _REFERENCE),
        *physics,
    ]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    outputs: list[Any],
    *,
    physics_computation: bool = True,
    persistence: Any = None,
    run_id: str | None = None,
) -> tuple[dict[str, Any], FakeStructuredModel]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from tests.agents.execution_authorization import execution_grant

    model = FakeStructuredModel(outputs)
    from science.physics_workflow import graph_computation_kwargs

    graph = build_research_graph(
        model,
        _executor(),
        evidence_judgement=False,
        persistence=persistence,
        run_id=run_id,
        **graph_computation_kwargs(physics=physics_computation),
        **execution_grant(_QUESTION, run_id, "computation", "method_development"),
    )
    return graph.invoke({"question": _QUESTION}), model


def _repository_service() -> ResearchPersistenceService:
    factory, label = isolated_sqlite_factory("sqlite://")
    return ResearchPersistenceService(ResearchRunRepository(factory, backend_label=label), enabled=True)


def test_projectile_question_is_specified_computed_audited_evaluated_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model = _run(monkeypatch, _outputs(None, _computation_plan()))

    assert result["error"] is None and result["status"] == "completed"
    assert model.schemas[-2:] == [ResearchTaskPlan, PhysicsComputationPlan]
    hypothesis_input = model.inputs[3]
    assert [row["operation"] for row in hypothesis_input["physics_operations"]] == [
        template["operation"]
        for template in TEMPLATES.values()
        if CONTRACTS_BY_OPERATION[template["operation"]].domain == "physics"
    ]
    assert model.inputs[-1]["physics_operations"] == physics_catalog()
    assert "algorithm_operations" not in hypothesis_input and "algorithm_operations" not in model.inputs[-1]

    physics = result["physics"]
    assert physics["status"] == "evaluated" and physics["errors"] == []
    assert physics["operation"] == "simulate_projectile_motion" and physics["engine"] == "d1.3/projectile-motion"
    assert physics["experiment_executed"] is False and physics["experiment_execution_budget"] == 0
    assert physics["hypothesis_established"] is False

    spec = result["specification_result"]["specification"]
    assert spec["lifecycle"] == "awaiting_approval" and spec["executed"] is False
    assert spec["approval"]["status"] == "pending" and spec["approval"]["executed"] is False
    assert spec["task_id"] == "step-experiment" and spec["supporting_references"] + spec["unresolved_references"] == [
        _REFERENCE
    ]
    assert {item["name"]: item["unit"] for item in spec["planned_settings"]} == _PROJECTILE_UNITS

    computation = result["computation_result"]
    assert result_prefix(computation["result_id"]) == CONTRACTS_BY_OPERATION["simulate_projectile_motion"].result_prefix
    assert computation["status"] == "completed" and physics["audit"]["status"] == "matched"
    final = computation["samples"][-1]
    assert final["time"] == pytest.approx(1.0)
    assert final["y"] == pytest.approx(12.0 * 1.0 - 0.5 * _G * 1.0**2)
    assert final["vy"] == pytest.approx(12.0 - _G * 1.0)
    assert final["x"] == pytest.approx(0.0) and final["vx"] == pytest.approx(0.0)

    evaluation = result["evaluation_result"]
    assert evaluation["status"] == "completed" and evaluation["baseline_is_ground_truth"] is False
    by_metric = {row["metric"]: row for row in evaluation["comparisons"]}
    assert by_metric["final_y_position"]["absolute_difference"] == pytest.approx(12.0)
    slopes = {row["output"]: row["finite_difference"] for row in evaluation["sensitivity"]["estimates"]}
    assert slopes["final_y_position"] == pytest.approx(1.0) and slopes["final_x_position"] == pytest.approx(0.0)
    assert evaluation["uncertainty"]["status"] == "observed_range" and evaluation["uncertainty"]["distribution"] is None
    assert audit_evaluation_record(evaluation, expected_request_fingerprint=evaluation["request_fingerprint"])["status"] == (
        "matched"
    )

    plan = result["research_task_plan"]
    [experiment_task] = [task for task in plan["tasks"] if task["task_type"] == "plan_experiment"]
    assert experiment_task["experiment_spec"] is None and experiment_task["executed"] is False
    assert plan["physics_specification"]["specification_id"] == spec["specification_id"]
    assert plan["physics_specification"]["fingerprint"] == spec["reproducibility"]["fingerprint"]
    assert plan["experiment_executed"] is False and plan["hypotheses_established"] is False
    assert result["hypotheses"][0]["established"] is False

    kinds = [item["kind"] for item in result["critique"]["computation_findings"]]
    assert kinds[:4] == ["mathematical_check", "model_scope", "empirical_status", "baseline"]
    assert {"sensitivity", "uncertainty"} <= set(kinds)
    findings = {item["kind"]: item["statement"] for item in result["critique"]["computation_findings"]}
    assert findings["sensitivity"] == "One-at-a-time finite differences describe this model, not a measured system."
    assert result["critique"]["weaknesses"][0]["issue"] == "Drag is assumed away without retrieved support."

    report = result["research_report"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    assert report["physics_status"] == "evaluated" and report["hypothesis_established"] is False
    assert report["evidence_classes"]["empirical_evidence"] == "none"
    assert report["evidence_classes"]["mathematical_correctness"] == "operation matched the independent closed-form audit"
    assert "derived_conclusions" not in report and "derived_conclusions" not in report["evidence_classes"]
    assert report["evidence"]["references"] == [_REFERENCE]
    assert report["methods"]["specification_fingerprint"] == spec["reproducibility"]["fingerprint"]
    assert report["methods"]["inputs"] == spec["planned_settings"]
    assert report["results"]["computation"]["final_sample"] == final
    assert report["results"]["evaluation"]["result_fingerprint"] == evaluation["result_fingerprint"]
    assert "The retrieved passage reports no measured trajectories." in report["limitations"]
    assert "Drag is assumed away without retrieved support." in report["limitations"]
    assert any(text.startswith("Model assumption:") for text in report["limitations"])
    assert "The missing comparison has not been retrieved." in report["unresolved_questions"]
    assert "remains proposed" in report["conclusion"]


def test_same_question_and_inputs_reproduce_the_report_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    first, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    second, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    assert first["research_report"]["report_fingerprint"] == second["research_report"]["report_fingerprint"]
    third, _ = _run(monkeypatch, _outputs(None, _computation_plan(planned_settings=_settings(vy0=11.0))))
    assert third["research_report"]["report_fingerprint"] != first["research_report"]["report_fingerprint"]


def test_physics_stage_is_off_by_default_and_leaves_the_graph_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model = _run(monkeypatch, _outputs(), physics_computation=False)
    assert result["error"] is None and result["status"] == "completed"
    assert PhysicsComputationPlan not in model.schemas
    assert "physics_operations" not in model.inputs[3]
    for key in ("physics", "specification_result", "computation_result", "evaluation_result", "research_report"):
        assert key not in result
    [task] = [task for task in result["research_task_plan"]["tasks"] if task["task_type"] == "plan_experiment"]
    assert task["experiment_spec"] is None and "no experiment is attached" in task["experiment_spec_withheld"]


def test_hypothesis_without_a_registered_operation_is_reported_unsupported_without_a_model_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vague = _hypothesis(proposed_method="Throw balls and watch them.")
    result, model = _run(monkeypatch, _outputs(vague))
    assert result["error"] is None and result["status"] == "completed"
    assert PhysicsComputationPlan not in model.schemas
    assert result["physics"]["status"] == "unsupported"
    assert [error["code"] for error in result["physics"]["errors"]] == ["unknown_operation"]
    for key in ("specification_result", "computation_result", "evaluation_result"):
        assert key not in result
    report = result["research_report"]
    assert report["results"] == {"computation": None, "evaluation": None}
    assert report["evidence_classes"]["mathematical_correctness"] == "not checked"
    assert any(text.startswith("unknown_operation:") for text in report["unresolved_questions"])


def test_question_outside_the_registered_models_is_declined_with_the_stated_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    declined = PhysicsComputationPlan(operation=None, unsupported_reason="The question needs quadratic air drag.")
    result, _ = _run(monkeypatch, _outputs(None, declined))
    physics = result["physics"]
    assert physics["status"] == "unsupported" and physics["computation_executed"] is False
    assert physics["errors"] == [{"code": "unsupported_question", "message": "The question needs quadratic air drag."}]
    assert "computation_result" not in result
    assert "unsupported_question: The question needs quadratic air drag." in result["research_report"]["unresolved_questions"]


@pytest.mark.parametrize(
    ("settings", "codes"),
    [
        (_settings(g=-_G), {"invalid_range"}),
        (_settings(g=0.0), {"invalid_range"}),
        (_settings(vy0=4.0e6), {"invalid_range", "outside_model_envelope"}),
        (_settings(vy0=0.0, g=1.0e6, duration=10.0), {"outside_model_envelope"}),
        ([*_settings()[:4], {"name": "g", "value": 32.2, "unit": "ft/s^2"}, *_settings()[5:]], {"invalid_unit"}),
        (_settings(sample_count=2.5), {"invalid_range"}),
        (_settings()[:-1], {"invalid_range"}),
    ],
)
def test_invalid_physical_inputs_are_rejected_before_anything_runs(
    monkeypatch: pytest.MonkeyPatch, settings: list[dict[str, Any]], codes: set[str]
) -> None:
    service = _repository_service()
    result, _ = _run(
        monkeypatch,
        _outputs(None, _computation_plan(planned_settings=settings, sensitivity=None, uncertainty=None)),
        persistence=service,
        run_id=_RUN,
    )
    assert result["error"] is None
    physics = result["physics"]
    assert physics["status"] == "rejected" and physics["computation_executed"] is False
    assert {error["code"] for error in physics["errors"]} == codes
    for key in ("specification_result", "computation_result", "evaluation_result"):
        assert key not in result
    artifacts = service.repository.list_artifacts(_RUN)
    assert artifacts["specifications"] == [] and artifacts["computations"] == [] and artifacts["evaluations"] == []


def test_plan_naming_another_operation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(None, _computation_plan(operation="simulate_constant_acceleration")))
    assert result["physics"]["status"] == "rejected"
    assert [error["code"] for error in result["physics"]["errors"]] == ["mismatched_hypothesis"]
    assert "computation_result" not in result


def test_hypothesis_that_does_not_cover_the_template_is_incomplete(monkeypatch: pytest.MonkeyPatch) -> None:
    partial = _hypothesis(
        variables=HypothesisVariables(independent=["vy0"], dependent=["y"], controlled=["g"]),
    )
    result, _ = _run(monkeypatch, _outputs(partial, _computation_plan()))
    physics = result["physics"]
    assert physics["status"] == "incomplete" and physics["computation_executed"] is False
    assert "The dependent variables do not match the template outputs." in physics["missing_information"]
    assert "The dependent variables do not match the template outputs." in result["research_report"]["unresolved_questions"]


def test_non_default_duration_is_compared_at_the_planned_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _computation_plan(planned_settings=_settings(duration=2.0, sample_count=3))
    result, _ = _run(monkeypatch, _outputs(None, plan))
    physics = result["physics"]
    assert physics["status"] == "evaluated" and physics["audit"]["status"] == "matched"
    baseline = {item["name"]: item["value"] for item in physics["baseline"]}
    assert baseline == {"x0": 0.0, "y0": 0.0, "vx0": 0.0, "vy0": 0.0, "g": _G, "duration": 2.0, "sample_count": 3.0}

    evaluation = result["evaluation_result"]
    assert evaluation["status"] == "completed", evaluation["errors"]
    rows = {row["metric"]: (row["baseline_value"], row["candidate_value"]) for row in evaluation["comparisons"]}
    assert rows["final_y_position"] == pytest.approx((-0.5 * _G * 4.0, 24.0 - 0.5 * _G * 4.0))
    assert rows["final_y_velocity"] == pytest.approx((-_G * 2.0, 12.0 - _G * 2.0))
    assert rows["final_x_position"] == pytest.approx((0.0, 0.0))
    slopes = {row["output"]: row["finite_difference"] for row in evaluation["sensitivity"]["estimates"]}
    assert slopes["final_y_position"] == pytest.approx(2.0) and slopes["final_y_velocity"] == pytest.approx(1.0)
    basis = evaluation["comparison_basis"]
    assert basis["changed_parameters"] == ["vy0"]
    assert basis["differences"] == [{"parameter": "vy0", "unit": "m/s", "baseline": 0.0, "candidate": 12.0}]
    assert {item["name"]: item["value"] for item in basis["fixed"]}["duration"] == 2.0
    assert basis["baseline_is_ground_truth"] is False
    assert physics["comparison_basis"] == basis
    assert audit_evaluation_record(evaluation, expected_request_fingerprint=evaluation["request_fingerprint"])["status"] == (
        "matched"
    )

    [comparison] = [item for item in physics["findings"] if item["kind"] == "comparison"]
    assert "vy0 0.0 -> 12.0 m/s" in comparison["statement"] and "duration = 2.0 s" in comparison["statement"]
    assert not any(item["kind"] == "refusal" for item in physics["findings"])
    report = result["research_report"]
    assert report["results"]["evaluation"]["comparison_basis"] == basis
    assert not any("template baseline" in text for text in report["limitations"])


def test_hypothesis_varying_only_a_control_parameter_is_computed_but_not_compared(monkeypatch: pytest.MonkeyPatch) -> None:
    gravity = _hypothesis(
        variables=HypothesisVariables(
            independent=["g"],
            dependent=["x", "y", "vx", "vy"],
            controlled=["x0", "y0", "vx0", "vy0", "duration", "sample_count"],
        ),
    )
    plan = _computation_plan(planned_settings=_settings(g=9.8), sensitivity=None, uncertainty=None)
    result, _ = _run(monkeypatch, _outputs(gravity, plan))
    physics = result["physics"]
    assert physics["status"] == "computed" and physics["audit"]["status"] == "matched"
    assert result["computation_result"]["samples"][-1]["y"] == pytest.approx(12.0 - 0.5 * 9.8)
    evaluation = result["evaluation_result"]
    assert evaluation["status"] == "rejected" and evaluation["runs"] == [] and evaluation["comparison_basis"] is None
    assert [error["code"] for error in evaluation["errors"]] == ["no_comparison"]
    [refusal] = [item for item in physics["findings"] if item["kind"] == "refusal"]
    assert "no_comparison: No independent variable is a parameter this operation compares" in refusal["statement"]
    assert result["research_report"]["results"]["evaluation"]["status"] == "rejected"


def test_model_failure_in_physics_planning_fails_the_run_without_computing(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(None, RuntimeError("model unavailable sk-secret")))
    assert result["error"] == "Physics computation planning failed" and result["status"] == "failed"
    assert "computation_result" not in result and "physics" not in result
    assert "sk-secret" not in str(result)


def test_persisted_physics_run_stores_linked_artifacts_and_reproduces(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _repository_service()
    result, _ = _run(monkeypatch, _outputs(None, _computation_plan()), persistence=service, run_id=_RUN)
    assert result["error"] is None and result["lifecycle"] == "completed"
    repository = service.repository
    artifacts = repository.list_artifacts(_RUN)
    [spec_row] = artifacts["specifications"]
    [computation_row] = artifacts["computations"]
    [evaluation_row] = artifacts["evaluations"]
    assert spec_row["payload"]["run_id"] == _RUN
    assert spec_row["fingerprint"] == result["physics"]["specification_fingerprint"]
    assert computation_row["payload"] == result["computation_result"]
    assert computation_row["operation"] == "simulate_projectile_motion"
    assert evaluation_row["payload"] == result["evaluation_result"]
    assert evaluation_row["payload"]["specification_id"] == spec_row["specification_id"]

    manifest = repository.get_manifest(_RUN)
    body = manifest["manifest"]
    assert {"name": "simulate_projectile_motion", "version": "d1.3", "invoked": True} in body["registered_operations"]
    assert body["incomplete_request_results"] == []
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )
    rerun = service.compare_evaluation_rerun(
        _RUN, result["physics"]["evaluation_request"], spec_row["payload"], evaluation_row["payload"]
    )
    assert rerun["status"] == "outputs_match" and rerun["execution_reproduced"] is True
    computation_rerun = service.compare_registered_rerun(
        _RUN, "simulate_projectile_motion", result["physics"]["computation_request"], computation_row["payload"]
    )
    assert computation_rerun["status"] == "outputs_match"
    assert result["research_report"]["methods"]["evaluation_request"] == result["physics"]["evaluation_request"]


def _flat_state(hypothesis: Hypothesis) -> dict[str, Any]:
    plan = partial_task_plan("Bounded mechanics question?", _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    for task in plan["tasks"]:
        task["executed"] = False
    return {
        "question": "Bounded mechanics question?",
        "hypotheses": [{"kind": "proposed", "established": False, "record": hypothesis.model_dump()}],
        "claims": [{"claim_id": "claim-001", "support_status": "supported", "supporting_references": [_REFERENCE]}],
        "evidence": [{"chunk_id": _REFERENCE, "text": "A retrieved passage."}],
        "research_task_plan": plan,
    }


                                                                                             
_CASES = {
    "simulate_constant_acceleration": ({"acceleration": 2.0}, {"position": 1.0, "velocity": 2.0}),
    "simulate_constant_jerk": ({"jerk": 0.5}, {"position": 0.5 / 6.0, "velocity": 0.25, "acceleration": 0.5}),
    "simulate_projectile_motion": ({"vy0": 12.0}, {"x": 0.0, "y": 12.0 - 0.5 * _G, "vx": 0.0, "vy": 12.0 - _G}),
    "simulate_simple_harmonic_motion": (
        {"x0": 1.0, "omega": 2.0},
        {"position": math.cos(2.0), "velocity": -2.0 * math.sin(2.0), "acceleration": -4.0 * math.cos(2.0)},
    ),
}


def test_every_registered_physics_operation_has_a_workflow_case() -> None:
    physics = {name for name in SIMULATION_OPERATIONS if CONTRACTS_BY_OPERATION[name].domain == "physics"}
    assert set(_CASES) == physics
    assert {row["operation"] for row in physics_catalog()} == physics


@pytest.mark.parametrize("operation", sorted(_CASES))
def test_each_registered_operation_is_selected_from_the_hypothesis_and_evaluated(operation: str) -> None:
    template = next(item for item in TEMPLATES.values() if item["operation"] == operation)
    varied, expected = _CASES[operation]
    names = [item["name"] for item in template["parameters"]]
    hypothesis = _hypothesis(
        proposed_method=operation,
        variables=HypothesisVariables(
            independent=sorted(varied),
            dependent=list(template["dependent_outputs"]),
            controlled=[name for name in names if name not in varied],
        ),
    )
    settings = [
        {"name": item["name"], "value": varied.get(item["name"], item["value"]), "unit": item["unit"]}
        for item in template["baseline"]
    ]
    plan = {"operation": operation, "planned_settings": settings, "sensitivity": None, "uncertainty": None, "unsupported_reason": None}
    state = _flat_state(hypothesis)
    original = copy.deepcopy(state)

    from tests.agents.execution_authorization import stage_authorization

    update = run_physics_stage(state, plan, **stage_authorization(state["question"]))

    assert state == original
    physics = update["physics"]
    assert physics["status"] == "evaluated", physics["errors"]
    assert physics["engine"] == CONTRACTS_BY_OPERATION[operation].record_engine
    assert result_prefix(update["computation_result"]["result_id"]) == CONTRACTS_BY_OPERATION[operation].result_prefix
    assert update["evaluation_result"]["provenance"]["engine"] == CONTRACTS_BY_OPERATION[operation].evaluation_engine
    final = update["computation_result"]["samples"][-1]
    for name, value in expected.items():
        assert final[name] == pytest.approx(value, abs=1e-12), name
    report = build_physics_report({**state, **update})
    assert report["methods"]["operation"] == operation and report["hypothesis_established"] is False


def test_evidence_ids_from_graph_envelopes_replace_flat_evidence() -> None:
    state = _flat_state(_hypothesis())
    state["evidence"] = [{"tool": "retrieve_evidence", "ok": True, "result": {"evidence": [{"chunk_id": _REFERENCE}]}}]
    plan = _computation_plan(sensitivity=None, uncertainty=None).model_dump(mode="json")
    from tests.agents.execution_authorization import stage_authorization

    granted = stage_authorization(state["question"])
    refused = run_physics_stage(state, plan, **granted)
    assert [error["code"] for error in refused["physics"]["errors"]] == ["invalid_reference"]
    assert run_physics_stage(state, plan, evidence_ids={_REFERENCE}, **granted)["physics"]["status"] == "evaluated"
    assert run_physics_stage(state, plan, evidence_ids={"other_chunk"}, **granted)["physics"]["status"] == "rejected"


@pytest.mark.parametrize(
    "fields",
    [
        {"operation": None},
        {"operation": None, "unsupported_reason": "  "},
        {"operation": None, "unsupported_reason": "Needs drag.", "planned_settings": _settings()},
        {"operation": "simulate_projectile_motion"},
        {"operation": "simulate_projectile_motion", "planned_settings": _settings(), "unsupported_reason": "Needs drag."},
        {"operation": "  ", "planned_settings": _settings()},
    ],
)
def test_computation_plan_schema_rejects_contradictory_outputs(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        PhysicsComputationPlan(**fields)
