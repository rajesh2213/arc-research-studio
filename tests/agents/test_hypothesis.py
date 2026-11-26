"""Deterministic hypothesis schema and provenance checks. No model API."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.research_graph import (
    default_hypothesis_prompt_path,
    load_hypothesis_prompt,
    validate_hypothesis,
)
from agents.research_schemas import Hypothesis


def _hypothesis(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hypothesis": "Increasing the pre-fusion depth from 10 to 30 raises Recall@5.",
        "motivation": "The supplied chunk reports a depth comparison.",
        "proposed_method": "Compare the same questions at depth 10 and depth 30.",
        "variables": {
            "independent": ["pre-fusion depth"],
            "dependent": ["Recall@5"],
            "controlled": ["question set"],
        },
        "assumptions": ["The labelled questions stay fixed."],
        "equation": None,
        "predictions": ["Recall@5 is higher at depth 30 than at depth 10."],
        "failure_conditions": ["Recall@5 does not increase at depth 30."],
        "evidence_references": ["lora_2021_chunk_001"],
    }
    payload.update(overrides)
    return payload


def _evidence() -> list[dict[str, Any]]:
    return [
        {
            "tool": "retrieve_evidence",
            "ok": True,
            "result": {
                "ok": True,
                "found": True,
                "evidence": [
                    {
                        "paper_id": "lora_2021",
                        "chunk_id": "lora_2021_chunk_001",
                    }
                ],
            },
            "error": None,
        }
    ]


def test_unexpected_fields_are_rejected() -> None:
    payload = _hypothesis()
    payload["proven"] = True

    with pytest.raises(ValidationError):
        Hypothesis.model_validate(payload)


def test_valid_hypothesis_is_accepted() -> None:
    hypothesis = validate_hypothesis(_hypothesis(), _evidence())

    assert isinstance(hypothesis, Hypothesis)
    assert hypothesis.hypothesis.startswith("Increasing")
    assert hypothesis.equation is None
    assert hypothesis.model_dump()["evidence_references"] == ["lora_2021_chunk_001"]


@pytest.mark.parametrize(
    "field",
    [
        "hypothesis",
        "motivation",
        "proposed_method",
        "variables",
        "assumptions",
        "predictions",
        "failure_conditions",
        "evidence_references",
    ],
)
def test_missing_required_field_is_rejected(field: str) -> None:
    payload = _hypothesis()
    del payload[field]

    with pytest.raises(ValidationError):
        Hypothesis.model_validate(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hypothesis", "   "),
        ("motivation", ""),
        ("proposed_method", " "),
        ("assumptions", [" "]),
        ("predictions", []),
        ("failure_conditions", [""]),
        ("evidence_references", ["  "]),
    ],
)
def test_empty_essential_content_is_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Hypothesis.model_validate(_hypothesis(**{field: value}))


@pytest.mark.parametrize(
    "variables",
    [
        {"independent": [], "dependent": ["Recall@5"], "controlled": []},
        {"independent": ["depth"], "dependent": [" "], "controlled": []},
        {
            "independent": ["depth"],
            "dependent": ["depth"],
            "controlled": [],
        },
        {
            "independent": ["depth"],
            "dependent": ["Recall@5"],
            "controlled": ["depth"],
        },
        {
            "independent": ["depth", "depth"],
            "dependent": ["Recall@5"],
            "controlled": [],
        },
    ],
)
def test_invalid_variable_definitions_are_rejected(variables: dict[str, list[str]]) -> None:
    with pytest.raises(ValidationError):
        Hypothesis.model_validate(_hypothesis(variables=variables))


def test_unsupported_evidence_reference_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported evidence reference"):
        validate_hypothesis(
            _hypothesis(evidence_references=["not_a_retrieved_chunk"]),
            _evidence(),
        )


def test_equation_is_optional_and_not_executed() -> None:
    omitted = Hypothesis.model_validate(_hypothesis())
    assert omitted.equation is None

    stored = Hypothesis.model_validate(
        _hypothesis(
            equation={
                "expression": "1/0",
                "symbols": [{"symbol": "unused", "definition": "not evaluated"}],
            }
        )
    )
    assert stored.equation is not None
    assert stored.equation.expression == "1/0"

    with pytest.raises(ValidationError):
        Hypothesis.model_validate(_hypothesis(equation={"expression": "y = x"}))
    with pytest.raises(ValidationError):
        Hypothesis.model_validate(
            _hypothesis(equation={"expression": "  ", "symbols": []})
        )


def test_prompt_loads_from_another_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.chdir(tmp_path)
    path = default_hypothesis_prompt_path()

    assert path.is_absolute()
    assert path.name == "hypothesis_generator.txt"
    prompt = load_hypothesis_prompt()
    assert '"predictions"' in prompt
    assert '"evidence_references"' in prompt
    assert "expected_effect" not in prompt


def test_claim_assumptions_and_consequences_stay_separate() -> None:
    hypothesis = validate_hypothesis(_hypothesis(), _evidence())

    assert hypothesis.evidence_references != hypothesis.assumptions
    assert hypothesis.predictions != hypothesis.failure_conditions
    assert hypothesis.motivation != hypothesis.hypothesis
    assert "proven" not in Hypothesis.model_fields
    assert "novel" not in Hypothesis.model_fields
