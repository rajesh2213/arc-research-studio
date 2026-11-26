"""Offline tests for ARC research Pydantic schemas (no network)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.research_schemas import ResearchPlan, SynthesisResult

_PLAN = {
    "subquestions": ["What is LoRA?"],
    "search_queries": ["LoRA"],
    "required_evidence": ["A definition from the paper"],
}

_SYNTHESIS = {
    "methods": ["Low-rank adaptation"],
    "agreements": ["LoRA reduces trainable parameters"],
    "contradictions": ["Reported memory savings differ"],
    "limitations": ["Evaluated on a narrow task set"],
    "evidence_references": ["lora_2021_chunk_001"],
}


def test_research_plan_accepts_a_valid_instance() -> None:
    plan = ResearchPlan.model_validate(_PLAN)

    assert plan.model_dump() == _PLAN


def test_synthesis_result_accepts_a_valid_instance() -> None:
    result = SynthesisResult.model_validate(_SYNTHESIS)

    assert result.model_dump() == {**_SYNTHESIS, "claims": []}


@pytest.mark.parametrize("field", list(_PLAN))
def test_research_plan_rejects_a_missing_field(field: str) -> None:
    payload = dict(_PLAN)
    del payload[field]

    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(payload)


@pytest.mark.parametrize("field", list(_SYNTHESIS))
def test_synthesis_result_rejects_a_missing_field(field: str) -> None:
    payload = dict(_SYNTHESIS)
    del payload[field]

    with pytest.raises(ValidationError):
        SynthesisResult.model_validate(payload)


@pytest.mark.parametrize(
    ("model", "payload", "field", "value"),
    [
        (ResearchPlan, _PLAN, "subquestions", "What is LoRA?"),
        (ResearchPlan, _PLAN, "search_queries", [1]),
        (SynthesisResult, _SYNTHESIS, "methods", None),
        (SynthesisResult, _SYNTHESIS, "evidence_references", ["lora_2021", 2]),
    ],
)
def test_schemas_reject_incorrect_field_types(
    model: type[ResearchPlan] | type[SynthesisResult],
    payload: dict[str, list[str]],
    field: str,
    value: object,
) -> None:
    invalid = dict(payload)
    invalid[field] = value

    with pytest.raises(ValidationError):
        model.model_validate(invalid)


@pytest.mark.parametrize(
    ("model", "payload"),
    [
        (ResearchPlan, _PLAN),
        (SynthesisResult, _SYNTHESIS),
    ],
)
def test_schemas_reject_extra_fields(
    model: type[ResearchPlan] | type[SynthesisResult],
    payload: dict[str, list[str]],
) -> None:
    invalid = dict(payload)
    invalid["notes"] = ["not part of the schema"]

    with pytest.raises(ValidationError):
        model.model_validate(invalid)


@pytest.mark.parametrize("field", list(_PLAN))
def test_research_plan_rejects_an_empty_list(field: str) -> None:
    payload = dict(_PLAN)
    payload[field] = []

    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(payload)


@pytest.mark.parametrize("field", ["methods", "evidence_references"])
def test_synthesis_result_rejects_an_empty_required_list(field: str) -> None:
    payload = dict(_SYNTHESIS)
    payload[field] = []

    with pytest.raises(ValidationError):
        SynthesisResult.model_validate(payload)


def test_synthesis_result_allows_empty_optional_lists() -> None:
    payload = dict(_SYNTHESIS)
    payload["agreements"] = []
    payload["contradictions"] = []
    payload["limitations"] = []

    result = SynthesisResult.model_validate(payload)

    assert result.model_dump() == {**payload, "claims": []}


@pytest.mark.parametrize(
    ("model", "payload", "field"),
    [
        (ResearchPlan, _PLAN, "subquestions"),
        (ResearchPlan, _PLAN, "search_queries"),
        (ResearchPlan, _PLAN, "required_evidence"),
        (SynthesisResult, _SYNTHESIS, "methods"),
        (SynthesisResult, _SYNTHESIS, "agreements"),
        (SynthesisResult, _SYNTHESIS, "contradictions"),
        (SynthesisResult, _SYNTHESIS, "limitations"),
        (SynthesisResult, _SYNTHESIS, "evidence_references"),
    ],
)
def test_empty_strings_are_accepted_inside_lists(
    model: type[ResearchPlan] | type[SynthesisResult],
    payload: dict[str, list[str]],
    field: str,
) -> None:
    accepted = dict(payload)
    accepted[field] = [""]

    dumped = model.model_validate(accepted).model_dump()

    assert dumped[field] == [""]


def test_synthesizer_prompt_matches_the_graph_schema() -> None:
    """The graph loads synthesizer.txt and validates SynthesisResult."""
    from pathlib import Path

    from agents.research_graph import load_synthesizer_prompt

    root = Path(__file__).resolve().parents[2]
    prompt = load_synthesizer_prompt()
    graph = (root / "src" / "agents" / "research_graph.py").read_text(encoding="utf-8")

    for field in SynthesisResult.model_fields:
        assert f'"{field}"' in prompt
    assert '"paper_id"' not in prompt
    assert "synthesizer.txt" in graph
