"""G3 evidence-guided investigation: scripted judge outputs and a fake library. No network or model calls.

Every passage, quote, and expected status below was written for these tests. They check the
control flow and the verification rules; they are not a measurement of judgement quality.
"""

from __future__ import annotations

from typing import Any

import pytest

from agents.evidence_judgement import (
    EvidenceJudgement,
    ProposedAction,
    QuotedEvidence,
    RequirementFinding,
    judged_assessment,
    query_key,
    verify_judgement,
)
from agents.evidence_recovery import EvidenceGap, EvidenceRecoveryPlan, build_recovery_plan
from agents.research_checkpoint import MemoryCheckpointStore
from agents.research_graph import build_research_graph
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import ResearchPlan, SynthesisResult
from tests.agents.test_research_graph import FakeStructuredModel, _research_tail

_Q = "Does activation checkpointing lower peak accelerator memory when training transformers?"
_REQ = "peak memory reduction"
_PLAN = ResearchPlan(
    subquestions=[
        "How much memory does activation checkpointing save?",
        "What does recomputation cost in training time?",
    ],
    search_queries=["activation checkpointing"],
    required_evidence=[_REQ],
)
_PARAPHRASE = ("ckpt_2016_chunk_001", "Recomputing activations in the backward pass cut the largest GPU footprint by roughly half.")
_TOPICAL = ("survey_2021_chunk_004", "Peak memory reduction is an active research topic across many training systems.")
_PARTIAL = (
    "ckpt_2016_chunk_002",
    "Checkpointing every layer reduced activation memory on a 1.3B model, but end-to-end peak usage was not reported.",
)
_FULL = ("ckpt_2019_chunk_007", "Measured over a whole training step, activation checkpointing lowered peak usage from 31 GB to 17 GB.")
_DISAGREE = (
    "zero_2020_chunk_003",
    "In our runs activation checkpointing left peak memory unchanged because optimizer state dominated.",
)
_PAPER = {
    "id": "ckpt_2016",
    "title": "Training Deep Nets with Sublinear Memory Cost",
    "authors": ["T. Chen"],
    "abstract": "We trade computation for memory by recomputing activations during the backward pass.",
}
_DERIVED = "end-to-end peak memory with activation checkpointing over a full training step"
_FROM_SOURCE = "sublinear memory cost peak usage measurements"


class Library:
    """``retrieve_evidence`` answers from passages keyed by query; ``get_paper_details`` from a catalog."""

    def __init__(
        self,
        passages: dict[str, list[tuple[str, str]]],
        papers: dict[str, dict[str, Any]] | None = None,
        broken_papers: tuple[str, ...] = (),
    ) -> None:
        self.passages = passages
        self.papers = papers or {}
        self.broken = set(broken_papers)
        self.calls: list[tuple[str, str]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        value = next(iter(arguments.values()))
        self.calls.append((name, value))
        if name == "get_paper_details":
            if value in self.broken:
                return {"tool": name, "ok": True, "result": {"ok": False, "found": False, "paper": None, "error": "Error getting paper details"}, "error": None}
            paper = self.papers.get(value)
            return {"tool": name, "ok": True, "result": {"ok": True, "found": paper is not None, "paper": paper, "error": None}, "error": None}
        hits = self.passages.get(value, []) if name == "retrieve_evidence" else []
        evidence = [{"paper_id": chunk.rsplit("_chunk_", 1)[0], "chunk_id": chunk, "text": text} for chunk, text in hits]
        return {"tool": name, "ok": True, "result": {"ok": True, "found": bool(evidence), "evidence": evidence, "error": None}, "error": None}

    def queries(self) -> list[str]:
        return [value for name, value in self.calls if name == "retrieve_evidence"]


def _graph(monkeypatch: pytest.MonkeyPatch, outputs: list[Any], executor: Any, **options: Any) -> tuple[Any, Any]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = FakeStructuredModel(outputs)
    from science.physics_workflow import graph_computation_kwargs

    physics = bool(options.pop("physics_computation", False))
    algorithm = bool(options.pop("algorithm_computation", False))
    return build_research_graph(
        model,
        executor,
        **graph_computation_kwargs(physics=physics, algorithm=algorithm),
        **options,
    ), model


_WIDE = {
    "max_refinement_rounds": 2,
    "max_refinement_tasks": 2,
    "max_refinement_planning_attempts": 2,
    "max_stalls": 2,
}


def _quote(chunk: tuple[str, str], words: str, stance: str) -> QuotedEvidence:
    assert words in chunk[1]
    return QuotedEvidence(chunk_id=chunk[0], quote=words, stance=stance)  # type: ignore[arg-type]


def _finding(status: str, *evidence: QuotedEvidence, established: str = "", missing: tuple[str, ...] = ()) -> RequirementFinding:
    return RequirementFinding(
        requirement=_REQ,
        status=status,  # type: ignore[arg-type]
        evidence=list(evidence),
        established=established,
        missing_information=list(missing),
    )


def _act(action: str, *, query: str | None = None, paper: str | None = None, why: str = "Targets the missing information.") -> ProposedAction:
    return ProposedAction(action=action, requirement=_REQ, query=query, paper_id=paper, rationale=why)  # type: ignore[arg-type]


def _judgement(finding: RequirementFinding, *actions: ProposedAction) -> EvidenceJudgement:
    return EvidenceJudgement(findings=[finding], next_actions=list(actions))


def _synthesis(*chunks: tuple[str, str]) -> SynthesisResult:
    return SynthesisResult(
        methods=["Activation checkpointing"],
        agreements=[chunks[-1][1]],
        contradictions=[],
        limitations=[],
        evidence_references=[chunk for chunk, _text in chunks],
    )


_ANSWERED_BY_FULL = _finding(
    "answered",
    _quote(_FULL, "lowered peak usage from 31 GB to 17 GB", "supports"),
    established="One measurement over a whole training step shows lower peak usage with checkpointing.",
)
_PARTIAL_FINDING = _finding(
    "partial",
    _quote(_PARTIAL, "reduced activation memory on a 1.3B model", "partially_supports"),
    established="Activation memory fell, but whole-step peak usage was not reported.",
    missing=("peak usage over a whole training step",),
)


def _unresolved(result: dict[str, Any]) -> dict[str, Any]:
    assert result["error"] is None and result["status"] == "limited"
    assert result["stop_reason"] == "evidence_unresolved" and result.get("synthesis") is None
    report = result["research_report"]
    assert report["kind"] == "evidence_recovery_report" and report["assessment_basis"] == "verified_judgement"
    assert report["method_validated"] is False and report["experiment_execution_budget"] == 0
    return result["evidence_recovery"]


def test_relevant_paraphrase_satisfies_a_requirement_without_shared_words(monkeypatch: pytest.MonkeyPatch) -> None:
    judgement = _judgement(_finding("answered", _quote(_PARAPHRASE, "cut the largest GPU footprint by roughly half", "supports")))
    library = Library({"activation checkpointing": [_PARAPHRASE]})
    graph, model = _graph(monkeypatch, [_PLAN, judgement, _synthesis(_PARAPHRASE), *_research_tail(_PARAPHRASE[0], _Q)], library)

    result = graph.invoke({"question": _Q})

    assert result["error"] is None and result["synthesis"]["evidence_references"] == [_PARAPHRASE[0]]
    assert library.queries() == ["activation checkpointing"]
    assert result["assessment"]["basis"] == "verified_judgement"
    assert result["assessment"]["covered"] == [{"requirement": _REQ, "chunk_ids": [_PARAPHRASE[0]]}]
    assert model.schemas[:3] == [ResearchPlan, EvidenceJudgement, SynthesisResult]
    assert model.inputs[1]["passages"][0]["chunk_id"] == _PARAPHRASE[0]
    assert model.inputs[2]["evidence_judgement"]["findings"][0]["status"] == "answered"

    lexical, _ = _graph(monkeypatch, [_PLAN], Library({"activation checkpointing": [_PARAPHRASE]}), evidence_judgement=False)
    assert lexical.invoke({"question": _Q})["stop_reason"] == "evidence_unresolved"


def test_passages_sharing_keywords_without_answering_do_not_satisfy_it(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = "measured peak memory with and without activation checkpointing"
    first = _judgement(
        _finding("not_answered", _quote(_TOPICAL, "is an active research topic", "does_not_answer")),
        _act("retrieve", query=probe),
    )
    second = _judgement(_finding("not_answered", _quote(_TOPICAL, "is an active research topic", "does_not_answer")))
    library = Library({"activation checkpointing": [_TOPICAL]})
    graph, model = _graph(monkeypatch, [_PLAN, first, second], library)

    result = graph.invoke({"question": _Q})

    recovery = _unresolved(result)
    assert library.queries() == ["activation checkpointing", probe]
    assert recovery["stop_reason"] == "no_permitted_action" and recovery["tasks"] == []
    [gap] = recovery["gaps"]
    assert gap["condition"] == "inadequate" and gap["judged_status"] == "not_answered"
    assert model.schemas == [ResearchPlan, EvidenceJudgement, EvidenceJudgement]

    lexical, _ = _graph(
        monkeypatch,
        [_PLAN, _synthesis(_TOPICAL), *_research_tail(_TOPICAL[0], _Q)],
        Library({"activation checkpointing": [_TOPICAL]}),
        evidence_judgement=False,
    )
    assert lexical.invoke({"question": _Q})["synthesis"] is not None


def test_follow_up_query_is_derived_from_partial_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"activation checkpointing": [_PARTIAL], _DERIVED: [_FULL]})
    graph, model = _graph(
        monkeypatch,
        [
            _PLAN,
            _judgement(_PARTIAL_FINDING, _act("retrieve", query=_DERIVED)),
            _judgement(_ANSWERED_BY_FULL),
            _synthesis(_PARTIAL, _FULL),
            *_research_tail(_FULL[0], _Q),
        ],
        library,
    )

    result = graph.invoke({"question": _Q})

    assert library.queries() == ["activation checkpointing", _DERIVED]
    assert result["round"] == 2 and result.get("evidence_recovery") is None
    assert result["assessment"]["covered"] == [{"requirement": _REQ, "chunk_ids": [_FULL[0]]}]
    assert result["synthesis"]["evidence_references"] == [_PARTIAL[0], _FULL[0]]
    assert model.inputs[2]["searched"][-1] == {"query": _DERIVED, "phase": "gather", "found_chunk_ids": [_FULL[0]]}


def _inspect_then_retrieve(monkeypatch: pytest.MonkeyPatch, **options: Any) -> tuple[dict[str, Any], Any, Library]:
    library = Library({"activation checkpointing": [_PARTIAL], _FROM_SOURCE: [_FULL]}, papers={"ckpt_2016": _PAPER})
    graph, model = _graph(
        monkeypatch,
        [
            _PLAN,
            _judgement(_PARTIAL_FINDING, _act("inspect_source", paper="ckpt_2016", why="Check what the source measured.")),
            _judgement(_PARTIAL_FINDING, _act("retrieve", query=_FROM_SOURCE, why="Use the source's own terms.")),
            _judgement(_ANSWERED_BY_FULL),
            _synthesis(_PARTIAL, _FULL),
            *_research_tail(_FULL[0], _Q),
        ],
        library,
        **{**_WIDE, "max_stalls": 1},
        **options,
    )
    return graph.invoke({"question": _Q}), model, library


def test_recovery_inspects_a_source_then_retrieves_and_proceeds_to_synthesis(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model, library = _inspect_then_retrieve(monkeypatch)

    assert result["error"] is None and result["synthesis"] is not None
    assert ("get_paper_details", "ckpt_2016") in library.calls
    assert library.queries() == ["activation checkpointing", _FROM_SOURCE]
    recovery = result["evidence_recovery"]
    assert recovery["outcome"] == "recovered" and recovery["assessment_basis"] == "verified_judgement"
    assert [(task["action"], task["status"]) for task in recovery["tasks"]] == [("inspect_source", "completed"), ("retrieve", "completed")]
    assert recovery["inspected"] == [
        {"paper_id": "ckpt_2016", "found": True, "title": _PAPER["title"], "abstract": _PAPER["abstract"]}
    ]
    assert model.inputs[2]["inspected_sources"][0]["title"] == _PAPER["title"]
    assert [row["query"] for row in recovery["searched"]] == ["activation checkpointing", _FROM_SOURCE]
    assert recovery["gaps"][0]["covered_by"] == [_FULL[0]]
    assert [item["action"] for item in result["refinement_history"][:2]] == ["inspect_source", "retrieve"]
    merged = [task for task in result["research_task_plan"]["tasks"] if task["task_id"].startswith("step-recover-")]
    assert [task["task_type"] for task in merged] == ["investigate_gap", "retrieve_evidence"]
    assert all(task["executed"] is False for task in merged)


def test_unfamiliar_question_without_a_template_gets_a_neutral_evidence_grounded_report(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _model, _library = _inspect_then_retrieve(monkeypatch, physics_computation=True, algorithm_computation=True)

    report = result["research_report"]
    assert report["kind"] == "research_report"
    assert report["physics_status"] != "computed"
    assert report["evidence_recovery"]["assessment_basis"] == "verified_judgement"
    assert report["method_proposal"]["capability"] == "unregistered"
    assert report["hypothesis_established"] is False and report["experiment_executed"] is False


def test_partial_support_that_stays_partial_ends_unresolved_when_the_budget_runs_out(monkeypatch: pytest.MonkeyPatch) -> None:
    second, third, fourth = (
        "peak usage over a whole training step with checkpointing",
        "whole-step peak memory measurements for recomputation",
        "training-step memory high-water mark under recomputation",
    )
    library = Library({"activation checkpointing": [_PARTIAL]})
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            _judgement(_PARTIAL_FINDING, _act("retrieve", query=second)),
            _judgement(_PARTIAL_FINDING, _act("retrieve", query=third)),
            _judgement(_PARTIAL_FINDING, _act("retrieve", query=fourth)),
        ],
        library,
        max_stalls=2,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=2,
    )

    result = graph.invoke({"question": _Q})

    recovery = _unresolved(result)
    assert library.queries() == ["activation checkpointing", second, third]
    assert recovery["stop_reason"] == "maximum_rounds_reached"
    assert [(task["required_evidence"][0], task["status"]) for task in recovery["tasks"]] == [(third, "completed"), (fourth, "ready")]
    [gap] = recovery["gaps"]
    assert gap["condition"] == "partial" and gap["supporting_references"] == [_PARTIAL[0]]
    assert "Still unknown: peak usage over a whole training step" in recovery["next_step"]
    assert recovery["budget"]["rounds_remaining"] == 0


def test_two_sources_that_disagree_are_reported_as_contradictory(monkeypatch: pytest.MonkeyPatch) -> None:
    conflict = _finding(
        "conflicting",
        _quote(_FULL, "lowered peak usage from 31 GB to 17 GB", "supports"),
        _quote(_DISAGREE, "left peak memory unchanged", "contradicts"),
        established="One paper reports lower peak usage; another reports none.",
    )
    probe = "optimizer state share of peak memory under activation checkpointing"
    ask = _act("request_input", why="A controlled comparison that holds optimizer state fixed.")
    library = Library({"activation checkpointing": [_FULL, _DISAGREE]})
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _judgement(conflict, _act("investigate_contradiction", query=probe)), _judgement(conflict, ask)],
        library,
    )

    result = graph.invoke({"question": _Q})

    recovery = _unresolved(result)
    assert library.queries() == ["activation checkpointing", probe]
    [gap] = recovery["gaps"]
    assert gap["condition"] == "contradictory"
    assert gap["supporting_references"] == [_FULL[0]] and gap["contradicting_references"] == [_DISAGREE[0]]
    assert "Sources disagree" in recovery["next_step"] and "Proposed, not executed (request_input)" in recovery["next_step"]
    assert result["research_report"]["proposed_actions"] == [
        {"action": "request_input", "requirement": _REQ, "rationale": ask.rationale, "executed": False}
    ]
    assert any("disagree" in line for line in result["research_report"]["unresolved_questions"])


def test_failed_source_tool_stops_recovery_as_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"activation checkpointing": [_PARTIAL]}, broken_papers=("ckpt_2016",))
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _judgement(_PARTIAL_FINDING, _act("inspect_source", paper="ckpt_2016"))],
        library,
        **_WIDE,
    )

    result = graph.invoke({"question": _Q})

    recovery = _unresolved(result)
    assert recovery["stop_reason"] == "source_unavailable"
    assert recovery["gaps"][0]["condition"] == "unavailable"
    assert recovery["tasks"][0]["status"] == "failed"
    assert "Restore the retrieval source" in recovery["next_step"]
    assert model.schemas == [ResearchPlan, EvidenceJudgement]


def test_invented_quotes_and_unretrieved_ids_do_not_count_as_support(monkeypatch: pytest.MonkeyPatch) -> None:
    invented = _finding(
        "answered",
        QuotedEvidence(chunk_id=_TOPICAL[0], quote="checkpointing halves peak memory", stance="supports"),
        QuotedEvidence(chunk_id="ghost_2024_chunk_001", quote="peak memory fell by sixty percent", stance="supports"),
    )
    library = Library({"activation checkpointing": [_TOPICAL]})
    graph, _model = _graph(monkeypatch, [_PLAN, _judgement(invented)], library)

    result = graph.invoke({"question": _Q})

    recovery = _unresolved(result)
    [gap] = recovery["gaps"]
    assert gap["condition"] == "inconclusive" and gap["covered_by"] == [] and gap["supporting_references"] == []
    assert any("not retrieved" in note for note in gap["notes"])
    assert any("does not appear" in note for note in gap["notes"])
    assert result["research_report"]["found"] == {"chunk_ids": [_TOPICAL[0]]}
    assert "ghost_2024_chunk_001" not in str(result.get("chunks"))


def test_resume_with_the_judge_does_not_repeat_completed_work(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    first = Library({"activation checkpointing": [_PARTIAL]}, papers={"ckpt_2016": _PAPER})
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            _judgement(_PARTIAL_FINDING, _act("inspect_source", paper="ckpt_2016")),
            _judgement(_PARTIAL_FINDING, _act("retrieve", query=_FROM_SOURCE)),
        ],
        first,
        checkpoint_store=store,
        **_WIDE,
    )
    paused = graph.invoke({"question": _Q, "interrupt_after_rounds": 1})

    assert paused["status"] == "interrupted"
    checkpoint = paused["saved_checkpoint"]
    assert [task["task_type"] for task in checkpoint["research_task_plan"]["tasks"]] == ["investigate_gap", "retrieve_evidence"]
    assert checkpoint["research_task_plan"]["judgement"]["findings"][0]["status"] == "partial"

    second = Library({_FROM_SOURCE: [_FULL]})
    resumed_graph, resumed_model = _graph(
        monkeypatch,
        [_judgement(_ANSWERED_BY_FULL), _synthesis(_PARTIAL, _FULL), *_research_tail(_FULL[0], _Q)],
        second,
        checkpoint_store=store,
        **_WIDE,
    )
    resumed = resumed_graph.invoke({"question": _Q, "resume_checkpoint": checkpoint})

    assert resumed["error"] is None and resumed["synthesis"] is not None
    assert [name for name, _value in second.calls] == ["search_papers", "retrieve_evidence", "query_research_graph"]
    assert second.queries() == [_FROM_SOURCE]
    assert resumed["evidence_recovery"]["budget"]["rounds_used"] == 2
    assert resumed_model.schemas[:2] == [EvidenceJudgement, SynthesisResult]


def _two_step_recovery(monkeypatch: pytest.MonkeyPatch, third: EvidenceJudgement, library: Library, **budget: int) -> dict[str, Any]:
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            _judgement(_PARTIAL_FINDING, _act("retrieve", query="round two probe")),
            _judgement(_PARTIAL_FINDING, _act("retrieve", query="first recovery probe"), _act("retrieve", query="second recovery probe")),
            third,
            _judgement(_ANSWERED_BY_FULL),
            _synthesis(_PARTIAL, _FULL),
            *_research_tail(_FULL[0], _Q),
        ],
        library,
        **{**_WIDE, **budget},
    )
    return graph.invoke({"question": _Q})


def test_rejudging_replaces_tasks_that_have_not_started(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"activation checkpointing": [_PARTIAL], "a better probe": [_FULL]})
    third = _judgement(_PARTIAL_FINDING, _act("reformulate", query="a better probe"))

    result = _two_step_recovery(monkeypatch, third, library, max_stalls=2)

    assert library.queries() == ["activation checkpointing", "round two probe", "first recovery probe", "a better probe"]
    tasks = result["evidence_recovery"]["tasks"]
    assert [(task["required_evidence"][0], task["status"]) for task in tasks] == [
        ("first recovery probe", "completed"),
        ("second recovery probe", "blocked"),
        ("a better probe", "completed"),
    ]
    assert result["evidence_recovery"]["outcome"] == "recovered"


def test_a_still_pending_query_can_be_proposed_again(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"activation checkpointing": [_PARTIAL], "second recovery probe": [_FULL]})
    third = _judgement(_PARTIAL_FINDING, _act("retrieve", query="second recovery probe"))

    result = _two_step_recovery(monkeypatch, third, library, max_stalls=2)

    assert library.queries()[-1] == "second recovery probe"
    assert [task["status"] for task in result["evidence_recovery"]["tasks"]] == ["completed", "blocked", "completed"]


def test_a_changed_judgement_counts_as_progress_even_without_new_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"activation checkpointing": [_PARTIAL], "first recovery probe": [_PARTIAL], "a better probe": [_FULL]})
    sharper = _finding(
        "partial",
        _quote(_PARTIAL, "reduced activation memory on a 1.3B model", "partially_supports"),
        _quote(_PARTIAL, "end-to-end peak usage was not reported", "does_not_answer"),
        missing=("peak usage over a whole training step",),
    )
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            _judgement(_finding("inconclusive"), _act("retrieve", query="round two probe")),
            _judgement(_finding("inconclusive"), _act("retrieve", query="first recovery probe")),
            _judgement(sharper, _act("reformulate", query="a better probe")),
            _judgement(_ANSWERED_BY_FULL),
            _synthesis(_PARTIAL, _FULL),
            *_research_tail(_FULL[0], _Q),
        ],
        library,
        **{**_WIDE, "max_stalls": 1},
    )

    result = graph.invoke({"question": _Q})

    assert library.queries()[-1] == "a better probe"
    assert result["evidence_recovery"]["outcome"] == "recovered"


def test_nothing_relevant_and_no_useful_action_needs_a_new_source(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({})
    graph, _model = _graph(monkeypatch, [_PLAN, _judgement(_finding("missing"))], library)

    result = graph.invoke({"question": _Q})

    recovery = _unresolved(result)
    assert recovery["stop_reason"] == "no_permitted_action"
    assert recovery["gaps"][0]["condition"] == "needs_new_method_or_input"
    assert "Add a source" in recovery["next_step"]


def test_judge_failure_falls_back_to_lexical_coverage_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    library = Library({"activation checkpointing": [_FULL]})
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, RuntimeError("judge offline"), _synthesis(_FULL), *_research_tail(_FULL[0], _Q)],
        library,
    )

    result = graph.invoke({"question": _Q})

    assert result["assessment"]["judgement_unavailable"] is True
    assert result.get("evidence_judgement") is None and result["synthesis"] is not None


def _verify(finding: RequirementFinding, *actions: ProposedAction, prior: tuple[str, ...] = (), max_actions: int = 4) -> dict[str, Any]:
    chunks = [
        {"chunk_id": chunk, "paper_id": chunk.rsplit("_chunk_", 1)[0], "text": text}
        for chunk, text in (_PARAPHRASE, _TOPICAL, _PARTIAL, _FULL, _DISAGREE)
    ]
    return verify_judgement(
        _judgement(finding, *actions),
        requirements=[_REQ],
        chunks=chunks,
        prior_queries=list(prior),
        inspected_papers=[],
        max_actions=max_actions,
    )


def test_equivalent_queries_are_not_run_twice() -> None:
    assert query_key("Peak memory of checkpointing") == query_key("checkpointing peak memories")
    verified = _verify(
        _PARTIAL_FINDING,
        _act("retrieve", query="Peak memory of checkpointing"),
        _act("reformulate", query="whole-step memory high-water mark"),
        _act("retrieve", query="the high-water mark of whole-step memory"),
        prior=("checkpointing peak memories",),
    )

    assert [action["query"] for action in verified["actions"]] == ["whole-step memory high-water mark"]
    assert [item["reason"] for item in verified["rejected"]] == ["equivalent_query_already_run", "equivalent_query_already_run"]


def test_a_source_is_inspected_at_most_once() -> None:
    chunks = [{"chunk_id": _PARTIAL[0], "paper_id": "ckpt_2016", "text": _PARTIAL[1]}]
    twice = _judgement(_PARTIAL_FINDING, _act("inspect_source", paper="ckpt_2016"), _act("inspect_source", paper="ckpt_2016"))
    verified = verify_judgement(twice, requirements=[_REQ], chunks=chunks, prior_queries=[], inspected_papers=[], max_actions=4)
    assert [action["paper_id"] for action in verified["actions"]] == ["ckpt_2016"]
    assert verified["rejected"][0]["reason"] == "source_already_inspected"

    again = verify_judgement(twice, requirements=[_REQ], chunks=chunks, prior_queries=[], inspected_papers=["ckpt_2016"], max_actions=4)
    assert again["actions"] == []


def test_every_requirement_must_be_answered_before_evidence_is_sufficient() -> None:
    second = "training time overhead"
    verified = verify_judgement(
        EvidenceJudgement(
            findings=[_ANSWERED_BY_FULL, RequirementFinding(requirement=second, status="missing")],
        ),
        requirements=[_REQ, second],
        chunks=[{"chunk_id": _FULL[0], "paper_id": "ckpt_2019", "text": _FULL[1]}],
        prior_queries=[],
        inspected_papers=[],
        max_actions=2,
    )
    assessment = judged_assessment(verified, rounds_completed=1)
    assert assessment["sufficient"] is False
    assert assessment["covered"] == [{"requirement": _REQ, "chunk_ids": [_FULL[0]]}]
    assert assessment["missing"] == [second]


def test_recovery_records_reject_unsupported_tasks_and_unbacked_contradictions() -> None:
    state = {
        "question": _Q,
        "plan": _PLAN.model_dump(),
        "assessment": {"sufficient": False, "covered": [], "missing": [_REQ], "rounds_completed": 1},
        "queries_run": ["activation checkpointing"],
        "round": 1,
        "evidence": [],
        "evidence_metadata": [],
        "evidence_judgement": _verify(
            _PARTIAL_FINDING,
            _act("retrieve", query="probe one"),
            _act("retrieve", query="probe two"),
            _act("retrieve", query="probe three"),
        ),
    }
    plan = build_recovery_plan(state, RefinementPolicy(), max_tasks=2)
    assert [task["required_evidence"][0] for task in plan["tasks"]] == ["probe one", "probe two"]

    gap = plan["gaps"][0]
    with pytest.raises(ValueError):
        EvidenceGap.model_validate({**gap, "condition": "contradictory", "contradicting_references": []})
    unlabelled = {**plan["tasks"][0], "task_type": "investigate_gap"}
    with pytest.raises(ValueError):
        EvidenceRecoveryPlan.model_validate({**plan, "tasks": [unlabelled]})


def test_actions_must_target_open_requirements_and_retrieved_sources() -> None:
    verified = _verify(
        _ANSWERED_BY_FULL,
        _act("retrieve", query="more peak memory evidence"),
    )
    assert verified["actions"] == [] and verified["rejected"][0]["reason"] == "requirement_already_answered"

    verified = _verify(
        _PARTIAL_FINDING,
        _act("investigate_contradiction", query="why sources disagree on peak memory"),
        _act("inspect_source", paper="never_retrieved_2001"),
        ProposedAction(action="retrieve", requirement="an unplanned requirement", query="x y z", rationale="r"),
        _act("retrieve", query="first useful query"),
        _act("retrieve", query="second useful query"),
        max_actions=1,
    )
    assert [action["query"] for action in verified["actions"]] == ["first useful query"]
    assert [item["reason"] for item in verified["rejected"]] == [
        "no_verified_conflict",
        "source_not_retrieved",
        "unknown_requirement",
        "action_limit",
    ]


def test_conflict_needs_quotes_on_both_sides_from_different_papers() -> None:
    same_paper = _finding(
        "conflicting",
        _quote(_PARTIAL, "reduced activation memory on a 1.3B model", "supports"),
        _quote(_PARAPHRASE, "cut the largest GPU footprint by roughly half", "contradicts"),
    )
    [finding] = _verify(same_paper)["findings"]
    assert finding["status"] == "inconclusive" and finding["contradicting_references"] == []

    one_sided = _finding("conflicting", _quote(_DISAGREE, "left peak memory unchanged", "contradicts"))
    assert _verify(one_sided)["findings"][0]["status"] == "inconclusive"

    hidden = _finding(
        "answered",
        _quote(_FULL, "lowered peak usage from 31 GB to 17 GB", "supports"),
        _quote(_DISAGREE, "left peak memory unchanged", "contradicts"),
    )
    [finding] = _verify(hidden)["findings"]
    assert finding["status"] == "conflicting"
    assert finding["supporting_references"] == [_FULL[0]] and finding["contradicting_references"] == [_DISAGREE[0]]


def test_statuses_are_never_raised_above_what_the_quotes_and_the_judge_say() -> None:
    assert _verify(_finding("missing", _quote(_FULL, "lowered peak usage from 31 GB to 17 GB", "supports")))["findings"][0]["status"] == "missing"
    assert _verify(_finding("partial", _quote(_FULL, "lowered peak usage from 31 GB to 17 GB", "supports")))["findings"][0]["status"] == "partial"
    assert _verify(_finding("answered", _quote(_PARTIAL, "reduced activation memory on a 1.3B model", "partially_supports")))["findings"][0]["status"] == "partial"
    assert _verify(_finding("answered", _quote(_TOPICAL, "is an active research topic", "does_not_answer")))["findings"][0]["status"] == "not_answered"
    short = _finding("answered", QuotedEvidence(chunk_id=_FULL[0], quote="peak usage", stance="supports"))
    assert _verify(short)["findings"][0]["status"] == "inconclusive"

    omitted = verify_judgement(
        EvidenceJudgement(findings=[]),
        requirements=[_REQ],
        chunks=[],
        prior_queries=[],
        inspected_papers=[],
        max_actions=2,
    )
    assert omitted["findings"][0]["status"] == "inconclusive"
    assert omitted["findings"][0]["notes"] == ["The judge did not assess this requirement."]
