"""Deterministic experiment-spec checks. No model, database, or runner."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.experiment_planner import plan_experiment, validate_experiment_spec
from agents.research_schemas import ExperimentSpec, Hypothesis


def _hypothesis(**overrides: Any) -> Hypothesis:
    payload: dict[str, Any] = {
        "hypothesis": "Increasing pre-fusion depth from 10 to 30 raises Recall@5.",
        "motivation": "The supplied chunk compares retrieval depths.",
        "proposed_method": "Compare bm25 with hybrid retrieval on the labelled questions.",
        "variables": {
            "independent": ["pre-fusion depth"],
            "dependent": ["Recall@5"],
            "controlled": ["question set"],
        },
        "assumptions": ["The labelled questions stay fixed."],
        "equation": None,
        "predictions": ["Recall@5 is higher at depth 30."],
        "failure_conditions": ["Recall@5 does not increase."],
        "evidence_references": ["lora_2021_chunk_001"],
    }
    payload.update(overrides)
    return Hypothesis.model_validate(payload)


def _spec(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hypothesis": "Increasing pre-fusion depth from 10 to 30 raises Recall@5.",
        "objective": "Compare retrieval configurations on the development questions.",
        "dataset_id": "research_eval",
        "split": "development",
        "baseline": {"name": "bm25", "parameters": {"final_k": 5}},
        "candidate": {
            "name": "hybrid_rrf",
            "parameters": {
                "final_k": 5,
                "pre_fusion_k": 30,
                "k0": 60,
                "bm25_weight": 1.0,
                "vector_weight": 1.0,
                "expand": False,
            },
        },
        "variables": {
            "independent": ["pre-fusion depth"],
            "dependent": ["Recall@5"],
            "controlled": ["question set"],
        },
        "metrics": ["recall_at_k", "precision_at_k"],
        "seed": 0,
        "expected_outputs": ["retrieved_ids", "metric_summary"],
        "comparison": "Compare the candidate with the baseline on the listed metrics.",
        "constraints": {
            "network_access": False,
            "code_execution": "none",
            "live_model": False,
            "max_queries": 32,
        },
        "evidence_references": ["lora_2021_chunk_001"],
    }
    payload.update(overrides)
    return payload


def test_valid_plan_records_the_hypothesis_and_does_not_execute() -> None:
    hypothesis = _hypothesis()
    spec = plan_experiment(hypothesis)

    assert validate_experiment_spec(spec, hypothesis) is spec
    assert spec.dataset_id == "research_eval"
    assert spec.split == "development"
    assert spec.baseline.name == "bm25"
    assert spec.candidate.parameters["pre_fusion_k"] == 30
    assert spec.seed == 0
    assert spec.constraints.network_access is False
    assert spec.constraints.code_execution == "none"
    assert spec.constraints.live_model is False


@pytest.mark.parametrize("field", ["hypothesis", "dataset_id", "baseline", "metrics", "seed"])
def test_missing_fields_are_rejected(field: str) -> None:
    payload = _spec()
    del payload[field]

    with pytest.raises(ValidationError):
        ExperimentSpec.model_validate(payload)


def test_unknown_dataset_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Unknown dataset"):
        ExperimentSpec.model_validate(_spec(dataset_id="held_out_corpus"))


def test_unsupported_metric_and_method_are_rejected() -> None:
    with pytest.raises(ValidationError, match="Unsupported metric"):
        ExperimentSpec.model_validate(_spec(metrics=["ragas_faithfulness"]))
    with pytest.raises(ValidationError, match="Unsupported method"):
        ExperimentSpec.model_validate(
            _spec(candidate={"name": "exec_python", "parameters": {"final_k": 5}})
        )


def test_invalid_split_is_rejected() -> None:
    with pytest.raises(ValidationError, match="Unsupported split"):
        ExperimentSpec.model_validate(_spec(split="held_out"))


@pytest.mark.parametrize(
    ("constraints", "message"),
    [
        (
            {
                "network_access": True,
                "code_execution": "none",
                "live_model": False,
                "max_queries": 32,
            },
            "network access",
        ),
        (
            {
                "network_access": False,
                "code_execution": "unrestricted",
                "live_model": False,
                "max_queries": 32,
            },
            "code execution",
        ),
        (
            {
                "network_access": False,
                "code_execution": "none",
                "live_model": True,
                "max_queries": 32,
            },
            "live models",
        ),
    ],
)
def test_unsafe_execution_requirements_are_rejected(
    constraints: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValidationError, match=message):
        ExperimentSpec.model_validate(_spec(constraints=constraints))


def test_reproducibility_fields_are_required_and_bounded() -> None:
    with pytest.raises(ValidationError, match="seed"):
        ExperimentSpec.model_validate(_spec(seed=-1))
    with pytest.raises(ValidationError, match="Missing parameter"):
        ExperimentSpec.model_validate(
            _spec(baseline={"name": "bm25", "parameters": {}})
        )
    spec = ExperimentSpec.model_validate(_spec())
    assert spec.seed == 0
    assert spec.candidate.parameters["k0"] == 60
    assert spec.candidate.parameters["expand"] is False


def test_incompatible_hypothesis_reference_is_rejected() -> None:
    hypothesis = _hypothesis()
    spec = plan_experiment(hypothesis)
    other = _hypothesis(hypothesis="A different claim about quantization.")

    with pytest.raises(ValueError, match="Incompatible hypothesis reference"):
        validate_experiment_spec(spec, other)

    drifted = spec.model_copy(
        update={"evidence_references": ["not_in_the_hypothesis"]}
    )
    with pytest.raises(ValueError, match="Incompatible hypothesis reference"):
        validate_experiment_spec(drifted, hypothesis)
