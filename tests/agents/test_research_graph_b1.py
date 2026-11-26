"""Connected research-graph stages. Fixtures are scripted and offline.

A passing run shows that planning, retrieval, synthesis, gap detection,
hypothesis validation, and critique share one state. It does not show that a
hypothesis is true or that a retrieval model was evaluated.
"""

from __future__ import annotations

import pytest

from agents.research_schemas import (
    CritiqueTest,
    Hypothesis,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from tests.agents.test_research_graph import (
    _PLAN,
    _QUESTION,
    _SYNTHESIS,
    _graph,
    _matching_retrieval,
    _research_plan,
    _research_tail,
    RecordingExecutor,
)


def _executor() -> RecordingExecutor:
    return RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))


def test_question_reaches_each_stage_with_the_same_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = _executor()
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["status"] == "completed"
    assert result["follow_up_executed"] is False
    assert result["question"] == _QUESTION
    assert result["plan"] == _PLAN.model_dump()
    assert result["round"] == 1
    assert result["round"] <= 2
    assert result["synthesis"]["evidence_references"] == ["lora_2021_chunk_001"]
    assert result["gaps"]["kind"] == "inferred_gap"
    assert result["gaps"]["evidence"][0]["paper_id"] == "lora_2021_chunk_001"
    hypothesis = result["hypotheses"][0]
    assert hypothesis["kind"] == "proposed"
    assert hypothesis["established"] is False
    assert hypothesis["record"]["evidence_references"] == ["lora_2021_chunk_001"]
    assert result["critique"]["kind"] == "critique"
    assert result["critique"]["proposed_tests_executed"] is False
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
        ResearchTaskPlan,
    ]
    evidence = result["evidence"]
    # Models receive the same compact assessed passages, not raw tool envelopes.
    compact = model.inputs[2]["evidence"]
    assert isinstance(compact, list) and compact
    assert all(isinstance(row, dict) and "chunk_id" in row and "text" in row for row in compact)
    assert model.inputs[2]["synthesis"] == result["synthesis"]
    assert model.inputs[3]["evidence"] == compact
    assert model.inputs[3]["gaps"]["kind"] == "inferred_gap"
    assert model.inputs[4]["evidence"] == compact
    assert model.inputs[4]["hypotheses"][0]["established"] is False
    assert evidence != compact
    assert [name for name, _arguments in executor.calls] == [
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
    ]


def test_recorded_tests_are_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    critique = _research_tail("lora_2021_chunk_001")[2]
    critique = ResearchCritique(
        weaknesses=critique.weaknesses,
        counterexamples=[],
        missing_baselines=[],
        proposed_tests=[
            CritiqueTest(
                test="Compare the method with a fixed baseline.",
                what_it_decides="Whether the predicted cost difference appears.",
                metric="not run",
            )
        ],
    )
    executor = _executor()
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            _SYNTHESIS,
            _research_tail("lora_2021_chunk_001")[0],
            _research_tail("lora_2021_chunk_001")[1],
            critique,
            _research_tail("lora_2021_chunk_001")[3],
        ],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["status"] == "completed"
    assert result["critique"]["proposed_tests"][0]["test"] == "Compare the method with a fixed baseline."
    assert result["critique"]["proposed_tests_executed"] is False
    assert result["follow_up_executed"] is False
    assert len(executor.calls) == 3


def test_unsupported_hypothesis_reference_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gap, hypothesis, critique, _task_plan = _research_tail("lora_2021_chunk_001")
    rejected = hypothesis.model_copy(update={"evidence_references": ["fabricated_chunk"]})
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, gap, rejected, critique],
        _executor(),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Unsupported evidence reference"
    assert result["status"] == "failed"
    assert result["follow_up_executed"] is False
    assert result["synthesis"]["evidence_references"] == ["lora_2021_chunk_001"]
    assert result["gaps"]["kind"] == "inferred_gap"
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
    assert "fabricated_chunk" not in str(result)
    assert model.schemas == [ResearchPlan, SynthesisResult, ResearchGap, Hypothesis]


def test_unsupported_gap_reference_stops_before_a_hypothesis(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gap, hypothesis, critique, _task_plan = _research_tail("fabricated_gap_paper")
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, gap, hypothesis, critique],
        _executor(),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Unsupported evidence reference"
    assert result["status"] == "failed"
    assert result["synthesis"]["evidence_references"] == ["lora_2021_chunk_001"]
    assert result.get("gaps") is None
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
    assert "fabricated_gap_paper" not in str(result)
    assert model.schemas == [ResearchPlan, SynthesisResult, ResearchGap]


def test_missing_evidence_stays_insufficient(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _research_plan("dataset comparison")
    graph, model = _graph(monkeypatch, [plan, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")], _executor())

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["status"] == "limited" and result["stop_reason"] == "evidence_unresolved"
    assert result["research_report"]["outcome"] == "unresolved"
    assert result["follow_up_executed"] is False
    assert result["round"] == 2
    assert result.get("synthesis") is None
    assert result.get("gaps") is None
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
    assert model.schemas == [ResearchPlan]


def test_gap_stage_failure_does_not_invent_a_completed_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("DEBUG")
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, RuntimeError("sk-secret gap path"), *_research_tail("lora_2021_chunk_001")[1:]],
        _executor(),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Gap detection failed"
    assert result["status"] == "failed"
    assert result["synthesis"] == _SYNTHESIS.model_dump()
    assert result.get("gaps") is None
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
    assert result["follow_up_executed"] is False
    assert model.schemas == [ResearchPlan, SynthesisResult, ResearchGap]
    assert "sk-" not in str(result)
    assert "RuntimeError" not in str(result)
    assert "Traceback" not in caplog.text
    assert "Research graph gap detection failed" in caplog.text


def test_empty_critique_is_not_a_completed_result(monkeypatch: pytest.MonkeyPatch) -> None:
    gap, hypothesis, _critique, _task_plan = _research_tail("lora_2021_chunk_001")
    graph, model = _graph(
        monkeypatch,
        [
            _PLAN,
            _SYNTHESIS,
            gap,
            hypothesis,
            {
                "weaknesses": [],
                "counterexamples": [],
                "missing_baselines": [],
                "proposed_tests": [],
            },
        ],
        _executor(),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Critique failed"
    assert result["status"] == "failed"
    assert result["hypotheses"][0]["established"] is False
    assert result.get("critique") is None
    assert result["follow_up_executed"] is False
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
    ]


def test_hypothesis_schema_failure_keeps_the_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    gap, _hypothesis, critique, _task_plan = _research_tail("lora_2021_chunk_001")
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, gap, {"hypothesis": ""}, critique],
        _executor(),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Hypothesis is invalid"
    assert result["status"] == "failed"
    assert result["gaps"]["kind"] == "inferred_gap"
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
