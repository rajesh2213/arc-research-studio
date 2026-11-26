"""G2 evidence recovery: scripted models and a query-keyed fake library. No network or API calls."""

from __future__ import annotations

from typing import Any

import pytest

from agents.evidence_recovery import (
    EVIDENCE_UNRESOLVED,
    RECOVERY_REPORT_KIND,
    EvidenceRecoveryPlan,
    build_recovery_plan,
    run_recovery,
)
from agents.research_checkpoint import RESUME_UNSAFE, MemoryCheckpointStore, create_checkpoint
from agents.research_graph import DUPLICATE_RESUME, build_research_graph
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import ResearchPlan, SynthesisResult
from science.physics_workflow import build_physics_report
from tests.agents.test_research_graph import FakeStructuredModel, _research_tail

_CS_QUESTION = "Does sparse expert routing reduce inference latency in transformers?"
_CS_SUBQUESTION = "What inference latency does sparse expert routing report?"
_CS_PLAN = ResearchPlan(
    subquestions=[_CS_SUBQUESTION, "Which dense transformer baselines exist?"],
    search_queries=["expert routing"],
    required_evidence=["inference latency"],
)
_ROUTING = ("moe_2022_chunk_001", "Expert routing sends each token to two experts.")
_LATENCY = ("moe_2022_chunk_002", "Sparse routing lowered inference latency by a third.")

_SCI_QUESTION = "Does warmer ocean water reduce coral calcification?"
_SCI_SUBQUESTION = "What calcification measurements exist under ocean warming?"
_SCI_PLAN = ResearchPlan(
    subquestions=[_SCI_SUBQUESTION],
    search_queries=["coral reef"],
    required_evidence=["calcification"],
)
_REEF = ("reef_2019_chunk_001", "Coral reef surveys recorded bleaching after heatwaves.")
_CALCIFICATION = ("reef_2019_chunk_002", "Calcification fell by twelve percent in warmed tanks.")


class Library:
    """Answers ``retrieve_evidence`` from passages keyed by query; other tools find nothing."""

    def __init__(self, passages: dict[str, list[tuple[str, str]]], unavailable: tuple[str, ...] = ()) -> None:
        self.passages = passages
        self.unavailable = set(unavailable)
        self.calls: list[tuple[str, str]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        query = next(iter(arguments.values()))
        self.calls.append((name, query))
        if query in self.unavailable:
            return {"tool": name, "ok": False, "result": None, "error": "Source unavailable"}
        hits = self.passages.get(query, []) if name == "retrieve_evidence" else []
        evidence = [{"paper_id": chunk.rsplit("_chunk_", 1)[0], "chunk_id": chunk, "text": text} for chunk, text in hits]
        result = {"ok": True, "found": bool(evidence), "evidence": evidence, "error": None}
        return {"tool": name, "ok": True, "result": result, "error": None}

    def queries(self) -> list[str]:
        return [query for name, query in self.calls if name == "retrieve_evidence"]


def _graph(monkeypatch: pytest.MonkeyPatch, outputs: list[Any], executor: Any, **options: Any) -> tuple[Any, Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = FakeStructuredModel(outputs)
    options.setdefault("evidence_judgement", False)
    return build_research_graph(model, executor, **options), model


def _wide(**overrides: int) -> dict[str, int]:
    budget = {
        "max_refinement_rounds": 2,
        "max_refinement_tasks": 2,
        "max_refinement_planning_attempts": 2,
        "max_stalls": 2,
    }
    budget.update(overrides)
    return budget


def _synthesis(*chunks: tuple[str, str], agreement: str) -> SynthesisResult:
    return SynthesisResult(
        methods=["Sparse expert routing"],
        agreements=[agreement],
        contradictions=[],
        limitations=[],
        evidence_references=[chunk for chunk, _text in chunks],
    )


def _assert_unresolved(result: dict[str, Any]) -> dict[str, Any]:
    recovery = result["evidence_recovery"]
    assert result["status"] == "limited" and result["error"] is None
    assert result["stop_reason"] == EVIDENCE_UNRESOLVED
    assert result.get("synthesis") is None and result.get("research_task_plan") is None
    assert recovery["outcome"] == "unresolved" and recovery["next_step"]
    assert recovery["method_validated"] is False and recovery["experiment_executed"] is False
    report = result["research_report"]
    assert report["kind"] == RECOVERY_REPORT_KIND
    assert report["outcome"] == "unresolved" and report["next_step"] == recovery["next_step"]
    assert report["method_validated"] is False and report["experiment_execution_budget"] == 0
    assert "method_proposal" not in report
    return recovery


def test_unfamiliar_method_recovers_evidence_and_continues_to_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"expert routing": [_ROUTING], _CS_SUBQUESTION: [_LATENCY]})
    graph, model = _graph(
        monkeypatch,
        [_CS_PLAN, _synthesis(_ROUTING, _LATENCY, agreement=_ROUTING[1]), *_research_tail(_LATENCY[0], _CS_QUESTION)],
        library,
    )

    result = graph.invoke({"question": _CS_QUESTION})

    assert result["error"] is None and result["status"] != "failed"
    assert library.queries() == ["expert routing", "inference latency", _CS_SUBQUESTION]
    recovery = result["evidence_recovery"]
    assert recovery["outcome"] == "recovered" and recovery["stop_reason"] == "sufficient_evidence"
    assert recovery["gaps"][0]["status"] == "resolved"
    assert recovery["gaps"][0]["covered_by"] == [_LATENCY[0]]
    assert recovery["budget"]["rounds_used"] == 1 and recovery["budget"]["tasks_used"] == 1
    assert result["synthesis"]["evidence_references"] == [_ROUTING[0], _LATENCY[0]]
    plan = result["research_task_plan"]
    recovered = [task for task in plan["tasks"] if task["task_id"].startswith("step-recover-")]
    assert [task["required_evidence"] for task in recovered] == [[_CS_SUBQUESTION]]
    assert recovered[0]["status"] == "completed" and recovered[0]["executed"] is False
    assert plan["evidence_recovery"]["outcome"] == "recovered"
    assert plan["experiment_executed"] is False and plan["hypotheses_established"] is False
    assert [item.get("evidence_recovery") for item in result["evidence_metadata"]][-1] is True
    assert result["refinement_history"][0]["phase"] == "evidence_recovery"
    assert model.schemas[0] is ResearchPlan


def test_method_stays_unregistered_after_recovery_and_retrieval_does_not_validate_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    library = Library({"expert routing": [_ROUTING], _CS_SUBQUESTION: [_LATENCY]})
    graph, _model = _graph(
        monkeypatch,
        [_CS_PLAN, _synthesis(_ROUTING, _LATENCY, agreement=_ROUTING[1]), *_research_tail(_LATENCY[0], _CS_QUESTION)],
        library,
    )

    result = graph.invoke({"question": _CS_QUESTION})

    plan = result["research_task_plan"]
    proposal = plan["method_proposal"]
    assert proposal["capability"] == "unregistered" and proposal["status"] == "proposed"
    assert "No registered experiment tests this method, so the plan attaches none." in proposal["limitations"]
    [experiment] = [task for task in plan["tasks"] if task["task_type"] == "plan_experiment"]
    assert experiment["experiment_spec"] is None and experiment["executed"] is False
    assert plan["evidence_recovery"]["method_validated"] is False

    report = build_physics_report(result, domains=frozenset({"physics", "computer_science"}))
    assert report["kind"] == "research_report"
    assert report["evidence_recovery"]["outcome"] == "recovered"
    assert report["evidence_recovery"]["method_validated"] is False
    assert any(
        line.startswith("Evidence recovery retrieved literature only; it does not validate")
        for line in report["unresolved_questions"]
    )
    assert report["hypothesis_established"] is False and report["experiment_executed"] is False


def test_scientific_hypothesis_recovers_literature_before_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"coral reef": [_REEF], _SCI_SUBQUESTION: [_CALCIFICATION]})
    graph, _model = _graph(
        monkeypatch,
        [_SCI_PLAN, _synthesis(_REEF, _CALCIFICATION, agreement=_REEF[1]), *_research_tail(_CALCIFICATION[0], _SCI_QUESTION)],
        library,
    )

    result = graph.invoke({"question": _SCI_QUESTION})

    assert library.queries() == ["coral reef", "calcification", _SCI_SUBQUESTION]
    assert result["evidence_recovery"]["outcome"] == "recovered"
    assert result["synthesis"] is not None
    assert result["research_task_plan"]["hypotheses_established"] is False


def test_evidence_that_stays_insufficient_ends_unresolved(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"expert routing": [_ROUTING]})
    graph, model = _graph(monkeypatch, [_CS_PLAN], library, **_wide())

    result = graph.invoke({"question": _CS_QUESTION})

    recovery = _assert_unresolved(result)
    assert library.queries() == ["expert routing", "inference latency", _CS_SUBQUESTION, _CS_QUESTION]
    assert recovery["stop_reason"] == "no_material_progress"
    [gap] = recovery["gaps"]
    assert gap["status"] == "open" and gap["condition"] == "needs_new_method_or_input"
    assert gap["queries"] == ["inference latency", _CS_SUBQUESTION, _CS_QUESTION]
    assert [row["phase"] for row in recovery["searched"]] == ["gather", "gather", "evidence_recovery", "evidence_recovery"]
    assert recovery["budget"]["rounds_used"] == 2 and recovery["budget"]["rounds_remaining"] == 0
    assert result["research_report"]["found"] == {"chunk_ids": [_ROUTING[0]]}
    assert "Add a source" in recovery["next_step"]
    assert model.schemas == [ResearchPlan]


def test_irrelevant_recovered_passages_are_inadequate_not_success(monkeypatch: pytest.MonkeyPatch) -> None:
    off_topic = ("moe_2022_chunk_003", "Expert routing balances token loads across devices.")
    library = Library({"expert routing": [_ROUTING], _CS_SUBQUESTION: [off_topic]})
    graph, _model = _graph(monkeypatch, [_CS_PLAN], library, **_wide())

    result = graph.invoke({"question": _CS_QUESTION})

    recovery = _assert_unresolved(result)
    [gap] = recovery["gaps"]
    assert gap["condition"] == "inadequate" and gap["found_chunk_ids"] == [off_topic[0]]
    assert "Reformulate" in recovery["next_step"]


def test_conflicting_evidence_is_acknowledged_after_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    claim = "Expert routing reduces training memory for large models."
    supporting = ("moe_2022_chunk_001", claim)
    opposing = ("moe_2022_chunk_004", "Expert routing does not cut training memory, though inference latency drops.")
    library = Library({"expert routing": [supporting], _CS_SUBQUESTION: [opposing]})
    graph, _model = _graph(
        monkeypatch,
        [_CS_PLAN, _synthesis(supporting, opposing, agreement=claim), *_research_tail(opposing[0], _CS_QUESTION)],
        library,
    )

    result = graph.invoke({"question": _CS_QUESTION})

    contested = [item for item in result["claims"] if item["support_status"] == "contested"]
    assert contested and contested[0]["contradicting_references"] == [opposing[0]]
    recovery = result["research_task_plan"]["evidence_recovery"]
    assert recovery["outcome"] == "recovered"
    [acknowledged] = recovery["contradictions"]
    assert acknowledged["claim_id"] == contested[0]["claim_id"] and acknowledged["text"] == claim
    assert supporting[0] in acknowledged["supporting_references"]
    assert acknowledged["contradicting_references"] == [opposing[0]]
    report = build_physics_report(result, domains=frozenset({"physics", "computer_science"}))
    assert any(line.startswith("Contested after evidence recovery") for line in report["unresolved_questions"])


def test_unavailable_source_stops_recovery_and_names_it(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"expert routing": [_ROUTING]}, unavailable=(_CS_SUBQUESTION,))
    graph, _model = _graph(monkeypatch, [_CS_PLAN], library, **_wide())

    result = graph.invoke({"question": _CS_QUESTION})

    recovery = _assert_unresolved(result)
    assert recovery["stop_reason"] == "source_unavailable"
    assert recovery["gaps"][0]["condition"] == "unavailable"
    assert [task["status"] for task in recovery["tasks"]] == ["failed", "ready"]
    assert _CS_QUESTION not in library.queries()
    assert "Restore the retrieval source" in recovery["next_step"]
    assert result["refinement_history"][-1]["stop_reason"] == "source_unavailable"


@pytest.mark.parametrize(
    ("budget", "stop"),
    [
        ({"max_refinement_rounds": 1}, "maximum_rounds_reached"),
        ({"max_refinement_rounds": 3, "max_refinement_tasks": 1, "max_refinement_planning_attempts": 3}, "budget_exhausted"),
    ],
)
def test_budget_limit_stops_recovery_with_tasks_left(
    monkeypatch: pytest.MonkeyPatch, budget: dict[str, int], stop: str
) -> None:
    library = Library({"expert routing": [_ROUTING]})
    graph, _model = _graph(monkeypatch, [_CS_PLAN], library, **_wide(**budget))

    result = graph.invoke({"question": _CS_QUESTION})

    recovery = _assert_unresolved(result)
    assert recovery["stop_reason"] == stop
    assert library.queries() == ["expert routing", "inference latency", _CS_SUBQUESTION]
    assert recovery["gaps"][0]["condition"] == "retrieval_incomplete"
    assert [task["attempts"] for task in recovery["tasks"]] == [1, 0]
    assert recovery["budget"]["tasks_used"] == 1
    assert "larger refinement budget" in recovery["next_step"]


def test_pause_and_resume_does_not_repeat_completed_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    first = Library({"expert routing": [_ROUTING]})
    graph, _model = _graph(monkeypatch, [_CS_PLAN], first, checkpoint_store=store, **_wide())

    paused = graph.invoke({"question": _CS_QUESTION, "interrupt_after_rounds": 1})

    assert paused["status"] == "interrupted" and paused["error"] is None
    assert paused["evidence_recovery"]["outcome"] == "interrupted"
    assert first.queries() == ["expert routing", "inference latency", _CS_SUBQUESTION]
    checkpoint = paused["saved_checkpoint"]
    assert checkpoint["stage"] == "assess" and checkpoint["lifecycle"] == "interrupted"
    assert checkpoint["research_task_plan"]["kind"] == "evidence_recovery"
    assert checkpoint["budget_used"]["rounds"] == 1

    second = Library({"expert routing": [_ROUTING], _CS_QUESTION: [_LATENCY]})
    resumed_graph, resumed_model = _graph(
        monkeypatch,
        [_synthesis(_ROUTING, _LATENCY, agreement=_ROUTING[1]), *_research_tail(_LATENCY[0], _CS_QUESTION)],
        second,
        checkpoint_store=store,
        **_wide(),
    )

    resumed = resumed_graph.invoke({"question": _CS_QUESTION, "resume_checkpoint": checkpoint})

    assert resumed["error"] is None
    assert second.queries() == [_CS_QUESTION]
    recovery = resumed["evidence_recovery"]
    assert recovery["outcome"] == "recovered"
    assert [task["attempts"] for task in recovery["tasks"]] == [1, 1]
    assert recovery["budget"]["rounds_used"] == 2 and recovery["budget"]["rounds_remaining"] == 0
    assert resumed["synthesis"] is not None
    assert resumed_model.schemas[0] is SynthesisResult

    third = Library({})
    again, _ = _graph(monkeypatch, [], third, checkpoint_store=store, **_wide())
    duplicate = again.invoke({"question": _CS_QUESTION, "resume_checkpoint": checkpoint})
    assert duplicate["error"] == DUPLICATE_RESUME and duplicate["status"] == "failed"
    assert third.calls == []


def test_resume_with_a_different_policy_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _model = _graph(monkeypatch, [_CS_PLAN], Library({"expert routing": [_ROUTING]}), **_wide())
    paused = graph.invoke({"question": _CS_QUESTION, "interrupt_after_rounds": 0})
    assert paused["evidence_recovery"]["outcome"] == "interrupted"
    assert paused["evidence_recovery"]["budget"]["rounds_used"] == 0

    executor = Library({})
    wider, _ = _graph(monkeypatch, [], executor, **_wide(max_refinement_rounds=5))
    result = wider.invoke({"question": _CS_QUESTION, "resume_checkpoint": paused["saved_checkpoint"]})

    assert result["error"] == RESUME_UNSAFE and executor.calls == []


def test_tampered_recovery_checkpoint_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _model = _graph(monkeypatch, [_CS_PLAN], Library({"expert routing": [_ROUTING]}), **_wide())
    paused = graph.invoke({"question": _CS_QUESTION, "interrupt_after_rounds": 0})
    checkpoint = dict(paused["saved_checkpoint"])
    plan = dict(checkpoint["research_task_plan"])
    plan["tasks"] = [{**plan["tasks"][0], "task_type": "plan_experiment"}]
    checkpoint["research_task_plan"] = plan

    executor = Library({})
    resumed, _ = _graph(monkeypatch, [], executor, **_wide())
    result = resumed.invoke({"question": _CS_QUESTION, "resume_checkpoint": checkpoint})

    assert result["status"] == "failed" and executor.calls == []


def _paused(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    graph, _model = _graph(monkeypatch, [_CS_PLAN], Library({"expert routing": [_ROUTING]}), **_wide())
    return graph.invoke({"question": _CS_QUESTION, "interrupt_after_rounds": 0})


def test_recovery_checkpoint_holds_only_retrieval_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    paused = _paused(monkeypatch)
    recovery = paused["evidence_recovery"]
    policy = RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2)
    snapshot = {**paused, "research_task_plan": recovery, "claims": []}
    assert create_checkpoint(snapshot, policy=policy, stage="assess", lifecycle="interrupted").stage == "assess"

    tampered = {**recovery, "tasks": [{**recovery["tasks"][0], "task_type": "plan_experiment"}]}
    with pytest.raises(ValueError):
        create_checkpoint({**snapshot, "research_task_plan": tampered}, policy=policy, stage="assess", lifecycle="interrupted")


def test_only_an_interrupted_assess_checkpoint_resumes_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    paused = _paused(monkeypatch)
    policy = RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2)
    snapshot = {**paused, "research_task_plan": paused["evidence_recovery"], "claims": []}
    elsewhere = create_checkpoint(snapshot, policy=policy, stage="gather", lifecycle="interrupted")

    executor = Library({})
    graph, _ = _graph(monkeypatch, [], executor, **_wide())
    result = graph.invoke({"question": _CS_QUESTION, "resume_checkpoint": elsewhere.model_dump(mode="json")})

    assert result["error"] == RESUME_UNSAFE and executor.calls == []


def test_impossible_plan_with_no_new_query_stops_without_searching(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = ResearchPlan(
        subquestions=[_CS_SUBQUESTION],
        search_queries=[_CS_SUBQUESTION, _CS_QUESTION],
        required_evidence=["inference latency"],
    )
    library = Library({})
    graph, _model = _graph(monkeypatch, [plan], library, **_wide())

    result = graph.invoke({"question": _CS_QUESTION})

    recovery = _assert_unresolved(result)
    assert recovery["stop_reason"] == "no_recovery_queries" and recovery["tasks"] == []
    assert library.queries() == [_CS_SUBQUESTION, _CS_QUESTION, "inference latency"]
    assert recovery["budget"]["rounds_used"] == 0


def _state(**extra: Any) -> dict[str, Any]:
    state = {
        "question": _CS_QUESTION,
        "plan": _CS_PLAN.model_dump(),
        "assessment": {"sufficient": False, "covered": [], "missing": ["inference latency"], "rounds_completed": 2},
        "queries_run": ["expert routing", "inference latency"],
        "round": 2,
        "evidence": [],
        "evidence_metadata": [],
    }
    state.update(extra)
    return state


def test_recovery_plan_records_question_gaps_queries_budget_and_fallback() -> None:
    policy = RefinementPolicy()
    plan = build_recovery_plan(_state(), policy, max_tasks=8)

    assert plan["question"] == _CS_QUESTION
    assert plan["gather_queries"] == ["expert routing", "inference latency"]
    assert [gap["requirement"] for gap in plan["gaps"]] == ["inference latency"]
    assert plan["gaps"][0]["condition"] == "retrieval_incomplete"
    assert plan["outcome"] == "pending" and plan["stop_reason"] is None
    assert [task["required_evidence"] for task in plan["tasks"]] == [[_CS_SUBQUESTION], [_CS_QUESTION]]
    assert {task["task_type"] for task in plan["tasks"]} == {"retrieve_evidence"}
    assert plan["permitted_task_types"] == ["retrieve_evidence"]
    assert plan["budget"] == {
        "max_rounds": 1,
        "max_tasks": 2,
        "rounds_used": 0,
        "tasks_used": 0,
        "rounds_remaining": 1,
        "tasks_remaining": 2,
    }
    assert plan["stopping_conditions"] and "evidence_unresolved" in plan["fallback"]
    capped = build_recovery_plan(_state(), policy, max_tasks=1)
    assert [task["required_evidence"] for task in capped["tasks"]] == [[_CS_SUBQUESTION]]


def test_recovery_plan_rejects_executing_or_validating_anything() -> None:
    plan = build_recovery_plan(_state(), RefinementPolicy(), max_tasks=8)

    with pytest.raises(ValueError):
        EvidenceRecoveryPlan.model_validate({**plan, "tasks": [{**plan["tasks"][0], "task_type": "plan_experiment"}]})
    with pytest.raises(ValueError):
        EvidenceRecoveryPlan.model_validate({**plan, "method_validated": True})
    with pytest.raises(ValueError):
        EvidenceRecoveryPlan.model_validate({**plan, "outcome": "recovered", "stop_reason": "sufficient_evidence"})
    with pytest.raises(ValueError):
        EvidenceRecoveryPlan.model_validate({**plan, "outcome": "unresolved", "stop_reason": "budget_exhausted"})
    with pytest.raises(ValueError):
        build_recovery_plan(_state(assessment={"sufficient": True, "covered": [], "missing": []}), RefinementPolicy(), max_tasks=8)


def test_run_recovery_spends_the_shared_refinement_budget() -> None:
    policy = RefinementPolicy()
    state = _state()
    state["evidence_recovery"] = build_recovery_plan(state, policy, max_tasks=8)
    state["refinement_budget_used"] = {"rounds": 1, "tasks": 1, "planning_attempts": 1, "stalls": 0}
    state["refinement_rounds"] = 1
    library = Library({})

    update = run_recovery(state, library, policy)

    assert library.calls == []
    assert update["evidence_recovery"]["stop_reason"] == "maximum_rounds_reached"
    assert update["evidence_recovery"]["outcome"] == "unresolved"


def test_run_recovery_stops_when_planning_attempts_are_spent() -> None:
    policy = RefinementPolicy(max_rounds=3, max_tasks=3, max_planning_attempts=1, max_stalls=3)
    state = _state()
    state["evidence_recovery"] = build_recovery_plan(state, policy, max_tasks=8)
    library = Library({})

    update = run_recovery(state, library, policy)

    assert library.queries() == [_CS_SUBQUESTION]
    assert update["evidence_recovery"]["stop_reason"] == "budget_exhausted"
    assert update["refinement_budget_used"]["planning_attempts"] == 1
