"""Claim evidence on the B1 research graph. Fixtures are scripted and offline."""

from __future__ import annotations

import pytest

from agents.research_schemas import (
    Hypothesis,
    ResearchClaim,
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
    _miss,
    _ok,
    _research_plan,
    _research_tail,
    RecordingExecutor,
    SequenceExecutor,
)


def _chunks() -> list[dict[str, str]]:
    return [
        {
            "paper_id": "lora_2021",
            "chunk_id": "lora_2021_chunk_001",
            "text": "LoRA reduces trainable parameters.",
        },
        {
            "paper_id": "qlora_2023",
            "chunk_id": "qlora_2023_chunk_001",
            "text": "LoRA does not reduce trainable parameters.",
        },
    ]


def test_graph_result_exposes_claim_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS, *_research_tail("lora_2021_chunk_001")],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] is None
    assert result["status"] == "completed"
    assert result["hypotheses"][0]["established"] is False
    assert result["follow_up_executed"] is False
    quoted = next(claim for claim in result["claims"] if claim["text"] == "Low-rank adaptation")
    missing = next(claim for claim in result["claims"] if "trainable parameters" in claim["text"])
    assert quoted["support_status"] == "supported"
    assert "lora_2021_chunk_001" in quoted["supporting_references"]
    assert missing["support_status"] == "insufficient"
    assert missing["supporting_references"] == []
    assert "lora_2021_chunk_001" in missing["cited_references"]
    assert result["uncertainty"]["open_claim_ids"]
    assert missing["claim_id"] in result["uncertainty"]["open_claim_ids"]
    assert result["uncertainty"]["scale"].endswith("not a calibrated probability.")
    assert result["critique"]["uncertainty"]["open_claim_ids"] == result["uncertainty"]["open_claim_ids"]
    assert result["critique"]["proposed_tests_executed"] is False
    assert model.inputs[2]["claims"] == result["claims"]
    assert model.inputs[3]["uncertainty"]["insufficient"] >= 1
    assert model.schemas == [
        ResearchPlan,
        SynthesisResult,
        ResearchGap,
        Hypothesis,
        ResearchCritique,
        ResearchTaskPlan,
    ]
    assert len(model.schemas) == 6
    assert result["round"] <= 2


def test_graph_keeps_both_sides_of_a_negation_conflict(monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _research_plan("trainable parameters")
    synthesis = SynthesisResult(
        methods=["Parameter-efficient adaptation"],
        agreements=["LoRA reduces trainable parameters."],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001"],
    )
    graph, _model = _graph(
        monkeypatch,
        [plan, synthesis, *_research_tail("lora_2021_chunk_001")],
        SequenceExecutor(
            [
                _ok({"papers": [{"id": "lora_2021"}]}),
                _ok({"evidence": _chunks()}),
                _miss(),
            ]
        ),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["status"] == "completed"
    contested = next(claim for claim in result["claims"] if claim["text"] == "LoRA reduces trainable parameters.")
    assert contested["support_status"] == "contested"
    assert "lora_2021_chunk_001" in contested["supporting_references"]
    assert "qlora_2023_chunk_001" in contested["contradicting_references"]
    assert contested["claim_id"] in result["critique"]["uncertainty"]["open_claim_ids"]


def test_unknown_claim_reference_does_not_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = SynthesisResult(
        methods=["Low-rank adaptation"],
        agreements=[],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021_chunk_001"],
        claims=[
            ResearchClaim(
                claim_id="claim-extra",
                text="A shared budget was used.",
                support_status="supported",
                supporting_references=["fabricated_chunk"],
                basis="Draft.",
                verification="citation_only",
            )
        ],
    )
    graph, model = _graph(
        monkeypatch,
        [ _PLAN, synthesis, *_research_tail("lora_2021_chunk_001")],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Unsupported evidence reference"
    assert result["status"] == "failed"
    assert result.get("claims") is None
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
    assert "fabricated_chunk" not in str(result)
    assert model.schemas == [ResearchPlan, SynthesisResult]


def test_malformed_claim_does_not_complete(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, model = _graph(
        monkeypatch,
        [
            _PLAN,
            {
                "methods": ["Low-rank adaptation"],
                "agreements": [],
                "contradictions": [],
                "limitations": [],
                "evidence_references": ["lora_2021_chunk_001"],
                "claims": [{"claim_id": "claim-extra", "text": "x", "support_status": "certain"}],
            },
            *_research_tail("lora_2021_chunk_001"),
        ],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == "Synthesis failed"
    assert result["status"] == "failed"
    assert result.get("synthesis") is None
    assert result.get("claims") is None
    assert result.get("hypotheses") is None
    assert result.get("critique") is None
    assert model.schemas == [ResearchPlan, SynthesisResult]
