"""Typed method proposals: unfamiliar methods are planned, never executed, validated, or trusted.

Every run here is offline: a scripted structured model, fake retrieval, and no live service.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.method_proposal import propose_method
from agents.research_checkpoint import (
    EXPERIMENT_UNAVAILABLE,
    ApprovalDecision,
    MemoryCheckpointStore,
    resume_research,
)
from agents.research_graph import build_research_graph
from agents.research_schemas import (
    CritiqueBaseline,
    CritiqueWeakness,
    GapEvidence,
    Hypothesis,
    HypothesisVariables,
    MethodProposal,
    PhysicsComputationPlan,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from agents.research_task_planner import DEPENDENCY_CYCLE, partial_task_plan
from tests.agents.test_research_graph import FakeStructuredModel, RecordingExecutor
from tests.tools.test_langchain_tools import FakeGraphRepository
from tests.tools.test_retrieve_evidence import FakeRetrievalFacade, _hit
from tools.executor import ToolDependencies, ToolExecutor

_QUICKSORT = {
    "question": "Does randomized pivot selection reduce quicksort comparisons on already sorted input?",
    "reference": "quicksort_chunk_001",
    "text": "Quicksort comparisons depend on pivot choice for sorted input.",
    "keyword": "quicksort comparisons pivot",
    "method": "count_quicksort_comparisons",
    "independent": ["pivot_rule", "input_size"],
    "dependent": ["comparisons"],
}
_PENDULUM = {
    "question": "How does the period of a damped pendulum change with amplitude at large angles?",
    "reference": "pendulum_chunk_001",
    "text": "Pendulum period depends on amplitude at large angles with damping.",
    "keyword": "pendulum period amplitude",
    "method": "simulate_damped_pendulum",
    "independent": ["amplitude", "damping"],
    "dependent": ["period"],
}
_RAG = {
    "question": "Does retrieval augmentation reduce factual errors in long-form answers?",
    "reference": "rag_chunk_001",
    "text": "Retrieval augmentation reduces factual errors in long-form answers.",
    "keyword": "retrieval augmentation factual errors",
    "method": "Compare factual error rates of answers written with and without retrieved passages.",
    "independent": ["retrieval_augmentation"],
    "dependent": ["factual_error_rate"],
}


def _hypothesis(task: dict[str, Any], **change: Any) -> Hypothesis:
    fields: dict[str, Any] = {
        "hypothesis": f"Proposed answer to: {task['question']}",
        "motivation": task["text"],
        "proposed_method": task["method"],
        "variables": HypothesisVariables(independent=task["independent"], dependent=task["dependent"], controlled=[]),
        "assumptions": ["The fixture passage describes the setting."],
        "predictions": [f"{task['dependent'][0]} changes with {task['independent'][0]}."],
        "failure_conditions": [f"{task['dependent'][0]} does not change with {task['independent'][0]}."],
        "evidence_references": [task["reference"]],
    }
    fields.update(change)
    return Hypothesis(**fields)


def _critique(*baselines: str) -> ResearchCritique:
    return ResearchCritique(
        weaknesses=[CritiqueWeakness(issue="Only one fixture passage.", severity="potential", why_it_matters="Thin.")],
        counterexamples=[],
        missing_baselines=[CritiqueBaseline(baseline=name, reason="Needed for comparison.") for name in baselines],
        proposed_tests=[],
    )


def _outputs(task: dict[str, Any], *, hypothesis: Hypothesis | None = None, task_plan: Any = None, extra: tuple = ()) -> list[Any]:
    return [
        ResearchPlan(subquestions=[task["question"]], search_queries=[task["keyword"]], required_evidence=[task["keyword"]]),
        SynthesisResult(
            methods=["Fixture reading"],
            agreements=[task["text"]],
            contradictions=[],
            limitations=["Only a fixture passage was retrieved."],
            evidence_references=[task["reference"]],
        ),
        ResearchGap(
            gap="No measurement for this setting.",
            evidence=[GapEvidence(paper_id=task["reference"], finding=task["text"], how_it_supports_gap="No numbers.")],
            why_unsolved="Not measured.",
        ),
        hypothesis or _hypothesis(task),
        _critique("deterministic pivot"),
        task_plan or partial_task_plan(task["question"], task["reference"]),
        *extra,
    ]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    task: dict[str, Any],
    outputs: list[Any],
    *,
    text: str | None = None,
    **flags: Any,
) -> tuple[dict[str, Any], FakeStructuredModel, RecordingExecutor]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    hit = _hit(chunk_id=task["reference"], paper_id="fixture_paper", paper_title="Fixture", text=text or task["text"])
    executor = RecordingExecutor(
        inner=ToolExecutor(ToolDependencies(retrieval_facade=FakeRetrievalFacade([hit]), graph_repository=FakeGraphRepository()))
    )
    from tests.agents.execution_authorization import execution_grant

    model = FakeStructuredModel(outputs)
    from science.physics_workflow import graph_computation_kwargs

    physics = bool(flags.pop("physics_computation", False))
    algorithm = bool(flags.pop("algorithm_computation", False))
    graph = build_research_graph(
        model,
        executor,
        evidence_judgement=False,
        **execution_grant(task["question"], None, "computation", "method_development"),
        **graph_computation_kwargs(physics=physics, algorithm=algorithm),
        **flags,
    )
    return graph.invoke({"question": task["question"]}), model, executor


                                                                                 


def test_unregistered_method_is_a_typed_proposal_with_unknowns_evidence_and_recovery() -> None:
    plan = {"required_evidence": ["quicksort comparisons pivot"]}
    proposal = propose_method(_hypothesis(_QUICKSORT), plan=plan, critique=_critique("deterministic pivot").model_dump())

    assert proposal.capability == "unregistered" and proposal.status == "proposed"
    assert proposal.operation is None and proposal.domain is None
    assert proposal.validated is False and proposal.trusted is False and proposal.approval_required is True
    assert proposal.unknowns[0] == "How comparisons responds to pivot_rule, input_size"
    assert "nothing was computed or measured" in proposal.unknowns[-1]
    assert proposal.required_evidence == [
        "quicksort comparisons pivot",
        "A source that describes or evaluates the method: count_quicksort_comparisons",
    ]
    assert proposal.predictions == _hypothesis(_QUICKSORT).predictions
    assert proposal.falsification == _hypothesis(_QUICKSORT).failure_conditions
    assert proposal.baselines == ["deterministic pivot"]
    assert "Comparison against a baseline (deterministic pivot)." in proposal.validation_requirements
    assert f"A test of the failure condition: {proposal.falsification[0]}" in proposal.validation_requirements
    assert [step.action for step in proposal.recovery] == [
        "retrieve_method_evidence",
        "specify_operation_contract",
        "validate_against_baseline",
        "human_review",
    ]
    assert [step.requires_human for step in proposal.recovery] == [False, True, True, True]
    assert all(step.executed is False for step in proposal.recovery)
    assert any("no such operation is registered" in text for text in proposal.limitations)
    assert any("not by itself make it scientifically valid" in text for text in proposal.limitations)
    assert not any("experiment_spec" in text for text in proposal.limitations)


def test_free_text_method_without_a_baseline_says_one_must_be_chosen() -> None:
    proposal = propose_method(_hypothesis(_RAG))
    assert proposal.capability == "unregistered" and proposal.baselines == []
    assert proposal.required_evidence == [f"A source that describes or evaluates the method: {_RAG['method']}"]
    assert "Comparison against a baseline (none named by the critique; one must be chosen)." in proposal.validation_requirements
    assert not any("reads as an operation name" in text for text in proposal.limitations)
    assert "No registered experiment tests this method, so the plan attaches none." in proposal.limitations


def test_registered_operation_is_executable_only_in_an_enabled_domain() -> None:
    hypothesis = _hypothesis(_QUICKSORT, proposed_method="count_sorting_comparisons")
    enabled = propose_method(hypothesis, domains=frozenset({"computer_science"}))
    assert (enabled.capability, enabled.operation, enabled.domain) == (
        "registered_operation",
        "count_sorting_comparisons",
        "computer_science",
    )
    assert enabled.status == "executable" and enabled.approval_required is False and enabled.recovery == []
    assert enabled.validated is False and "A computed result is not empirical support." in enabled.limitations

    disabled = propose_method(hypothesis, domains=frozenset({"physics"}))
    assert disabled.status == "not_enabled" and disabled.approval_required is True
    assert [(step.action, step.requires_human) for step in disabled.recovery] == [("enable_domain", True)]


def test_named_retrieval_mode_is_specified_but_not_executed() -> None:
    proposal = propose_method(_hypothesis(_RAG, proposed_method="Compare bm25 with hybrid_rrf on the labelled questions."))
    assert proposal.capability == "registered_retrieval_comparison"
    assert proposal.status == "specified_not_executed" and proposal.approval_required is True
    assert [step.action for step in proposal.recovery] == ["human_review"]
    assert any("not held-out evidence" in text for text in proposal.validation_requirements)
    vector = propose_method(_hypothesis(_RAG, proposed_method="Compare vector retrieval with no retrieval."))
    assert vector.capability == "registered_retrieval_comparison"


def test_ordinary_words_do_not_match_a_retrieval_mode_or_an_operation() -> None:
    for method in ("Measure the velocity vector at each step.", "simulate constant acceleration", "BM25-like scoring by hand"):
        proposal = propose_method(_hypothesis(_PENDULUM, proposed_method=method))
        expected = "registered_retrieval_comparison" if "BM25" in method else "unregistered"
        assert proposal.capability == expected, method
    single = propose_method(_hypothesis(_PENDULUM, proposed_method="bisection"))
    assert not any("reads as an operation name" in text for text in single.limitations)


def test_unfalsifiable_proposal_is_invalid_and_must_be_revised() -> None:
    hypothesis = _hypothesis(
        _QUICKSORT,
        predictions=["Comparisons fall with a random pivot."],
        failure_conditions=["comparisons  fall with a random pivot", "Comparisons stay quadratic."],
    )
    proposal = propose_method(hypothesis)
    assert proposal.status == "invalid" and proposal.capability == "unregistered"
    assert proposal.issues == [
        "The failure condition repeats a prediction, so it cannot falsify it: comparisons  fall with a random pivot"
    ]
    assert proposal.recovery[0].action == "revise_hypothesis" and proposal.approval_required is True

    registered = propose_method(
        _hypothesis(_QUICKSORT, proposed_method="count_sorting_comparisons", predictions=["A."], failure_conditions=["a"]),
        domains=frozenset({"computer_science"}),
    )
    assert registered.status == "invalid" and registered.approval_required is True
    assert [step.action for step in registered.recovery] == ["revise_hypothesis"]


def test_propose_method_requires_a_hypothesis() -> None:
    with pytest.raises(ValueError, match="hypothesis must be a Hypothesis"):
        propose_method({"proposed_method": "x"})  # type: ignore[arg-type]


def _proposal_fields(**change: Any) -> dict[str, Any]:
    fields = propose_method(_hypothesis(_QUICKSORT)).model_dump(mode="json")
    fields.update(change)
    return fields


@pytest.mark.parametrize(
    "change",
    [
        {"validated": True},
        {"trusted": True},
        {"status": "executable", "approval_required": False},
        {"status": "executable"},
        {"approval_required": False},
        {"status": "specified_not_executed"},
        {"operation": "count_quicksort_comparisons"},
        {"domain": "computer_science"},
        {"recovery": []},
        {"status": "invalid"},
        {"issues": ["Something is wrong."]},
        {"recovery": [{"action": "human_review", "description": "Review.", "requires_human": True, "executed": True}]},
        {"recovery": [{"action": "register_operation", "description": "Trust it.", "requires_human": False}]},
        {"version": "g2"},
        {"unknowns": []},
        {"falsification": []},
        {"method": " "},
        {"extra": 1},
    ],
)
def test_schema_rejects_proposals_that_claim_more_than_they_are(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        MethodProposal(**_proposal_fields(**change))


def test_schema_rejects_an_executable_operation_that_needs_approval_or_recovery() -> None:
    fields = propose_method(
        _hypothesis(_QUICKSORT, proposed_method="count_sorting_comparisons"), domains=frozenset({"computer_science"})
    ).model_dump(mode="json")
    assert MethodProposal(**fields).status == "executable"
    with pytest.raises(ValidationError):
        MethodProposal(**{**fields, "approval_required": True})
    with pytest.raises(ValidationError):
        MethodProposal(**{**fields, "operation": None})
    with pytest.raises(ValidationError):
        MethodProposal(**{**fields, "status": "proposed"})


                                                                                 


def test_unregistered_algorithm_is_planned_reported_and_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model, executor = _run(monkeypatch, _QUICKSORT, _outputs(_QUICKSORT), algorithm_computation=True)

    assert result["status"] == "completed" and result["error"] is None
    assert PhysicsComputationPlan not in model.schemas
    assert result["physics"]["status"] == "unsupported"
    assert [error["code"] for error in result["physics"]["errors"]] == ["unknown_operation"]
    assert "computation_result" not in result and "specification_result" not in result
    assert [name for name, _ in executor.calls].count("search_papers") >= 1

    plan = result["research_task_plan"]
    proposal = MethodProposal.model_validate(plan["method_proposal"])
    assert proposal.capability == "unregistered" and proposal.status == "proposed"
    assert proposal.required_evidence[0] == _QUICKSORT["keyword"]
    assert proposal.baselines == ["deterministic pivot"]
    assert "No registered experiment tests this method, so the plan attaches none." in proposal.limitations
    [experiment] = [task for task in plan["tasks"] if task["task_type"] == "plan_experiment"]
    assert experiment["experiment_spec"] is None and "no experiment is attached" in experiment["experiment_spec_withheld"]
    assert plan["experiment_executed"] is False and plan["hypotheses_established"] is False
    assert [task["executed"] for task in plan["tasks"]] == [False] * len(plan["tasks"])

    report = result["research_report"]
    assert report["kind"] == "algorithm_research_report"
    assert report["method_proposal"] == plan["method_proposal"]
    assert report["hypothesis"]["proposed_method"] == _QUICKSORT["method"]
    assert report["hypothesis_established"] is False and report["experiment_executed"] is False
    assert report["experiment_execution_budget"] == 0
    assert report["evidence_classes"]["empirical_evidence"] == "none"
    assert (
        "The proposed method is proposed, not validated or executed: count_quicksort_comparisons"
        in report["unresolved_questions"]
    )
    assert not any("physical measurements" in text for text in report["unresolved_questions"])
    assert report["evidence"]["references"] == [_QUICKSORT["reference"]]


def test_unregistered_simulation_report_is_reproducible(monkeypatch: pytest.MonkeyPatch) -> None:
    first, _model, _executor = _run(monkeypatch, _PENDULUM, _outputs(_PENDULUM), physics_computation=True)
    second, _model, _executor = _run(monkeypatch, _PENDULUM, _outputs(_PENDULUM), physics_computation=True)

    report = first["research_report"]
    assert report["kind"] == "physics_research_report"
    assert report["method_proposal"]["status"] == "proposed"
    assert report["method_proposal"]["unknowns"][0] == "How period responds to amplitude, damping"
    assert report["evidence_classes"]["model_assumptions"] == "not applicable"
    assert report["report_fingerprint"] == second["research_report"]["report_fingerprint"]
    assert first["research_task_plan"]["method_proposal"] == second["research_task_plan"]["method_proposal"]


def test_both_domains_enabled_use_the_neutral_report_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _model, _executor = _run(
        monkeypatch, _QUICKSORT, _outputs(_QUICKSORT), algorithm_computation=True, physics_computation=True
    )
    report = result["research_report"]
    assert report["kind"] == "research_report"
    assert report["method_proposal"]["capability"] == "unregistered"
    assert "no registered operation ran" in report["limitations"][0]
    assert not any("physical measurements" in text or "real hardware" in text for text in report["unresolved_questions"])


def test_registered_operation_that_the_planner_declares_unsupported_stays_unexecuted(monkeypatch: pytest.MonkeyPatch) -> None:
    hypothesis = _hypothesis(_QUICKSORT, proposed_method="count_sorting_comparisons")
    refusal = PhysicsComputationPlan(operation=None, unsupported_reason="Quicksort is not registered.")
    result, model, _executor = _run(
        monkeypatch, _QUICKSORT, _outputs(_QUICKSORT, hypothesis=hypothesis, extra=(refusal,)), algorithm_computation=True
    )
    assert model.schemas[-1] is PhysicsComputationPlan
    assert result["physics"]["status"] == "unsupported"
    assert result["research_task_plan"]["method_proposal"]["status"] == "executable"
    assert "computation_result" not in result
    assert not any("The proposed method is" in text for text in result["research_report"]["unresolved_questions"])


def test_open_hypothesis_without_computation_pauses_for_approval_and_resumes_with_the_proposal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = MemoryCheckpointStore()
    paused, model, executor = _run(
        monkeypatch,
        _RAG,
        _outputs(_RAG),
        checkpoint_store=store,
        require_approval=True,
        run_id="run-g1method01",
    )
    assert paused["status"] == "paused" and paused["approval"]["action_type"] == "experiment_execution"
    assert "research_report" not in paused or paused["research_report"] is None
    proposal = paused["research_task_plan"]["method_proposal"]
    assert proposal["capability"] == "unregistered" and proposal["approval_required"] is True

    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    assert stored.research_task_plan["method_proposal"] == proposal

    calls = len(executor.calls)
    decision = ApprovalDecision(
        action_id=paused["approval"]["action_id"],
        action_type="experiment_execution",
        decision="approved",
        decision_id="decision-g1-approve",
    )
    resumed = resume_research(stored, store=store, decision=decision, executor=executor)
    assert resumed["status"] == "limited" and resumed["stop_reason"] == EXPERIMENT_UNAVAILABLE
    assert resumed["action_executed"] is False and resumed["policy"]["experiment_execution_budget"] == 0
    assert resumed["research_task_plan"]["method_proposal"] == proposal
    assert len(executor.calls) == calls


def test_insufficient_evidence_ends_unresolved_without_a_method_proposal(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model, _executor = _run(
        monkeypatch, _QUICKSORT, _outputs(_QUICKSORT), text="An unrelated passage about weather.", algorithm_computation=True
    )
    assert result["status"] == "limited" and result["error"] is None
    assert result["stop_reason"] == "evidence_unresolved"
    assert Hypothesis not in model.schemas
    assert not result.get("research_task_plan")
    assert result["research_report"]["kind"] == "evidence_recovery_report"
    assert "method_proposal" not in result["research_report"]


def test_cyclic_task_plan_fails_planning_without_a_method_proposal(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = partial_task_plan(_QUICKSORT["question"], _QUICKSORT["reference"]).model_dump()
    raw["tasks"][0]["dependencies"] = ["step-gap"]
    cyclic = ResearchTaskPlan.model_validate(raw)
    result, _model, _executor = _run(
        monkeypatch, _QUICKSORT, _outputs(_QUICKSORT, task_plan=cyclic), algorithm_computation=True
    )
    assert result["status"] == "failed" and result["error"] == DEPENDENCY_CYCLE
    assert not result.get("research_task_plan") and not result.get("research_report")


def test_invalid_proposal_is_reported_as_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    hypothesis = _hypothesis(_PENDULUM, predictions=["Period grows."], failure_conditions=["period grows"])
    result, _model, _executor = _run(
        monkeypatch, _PENDULUM, _outputs(_PENDULUM, hypothesis=hypothesis), physics_computation=True
    )
    proposal = result["research_task_plan"]["method_proposal"]
    assert proposal["status"] == "invalid" and proposal["recovery"][0]["action"] == "revise_hypothesis"
    assert (
        "The proposed method is invalid, not validated or executed: simulate_damped_pendulum"
        in result["research_report"]["unresolved_questions"]
    )
