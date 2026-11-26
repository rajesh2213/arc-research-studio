"""Deterministic critique. No retrieval, runner, or model calls."""

from __future__ import annotations

from typing import Any

import pytest

from agents.experiment_critic import Critique, critique_report
from agents.experiment_evaluator import ablate_spec, evaluate_run
from agents.experiment_planner import plan_experiment
from agents.research_schemas import Hypothesis


def _hypothesis() -> Hypothesis:
    return Hypothesis.model_validate(
        {
            "hypothesis": "Increasing pre-fusion depth from 10 to 30 raises Recall@5.",
            "motivation": "The supplied chunk compares retrieval depths.",
            "proposed_method": "Compare bm25 with hybrid retrieval.",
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
    )


def _spec():
    return plan_experiment(_hypothesis())


def _run(retrieved: dict[str, list[dict[str, Any]]], dataset: list[dict[str, Any]]) -> dict[str, Any]:
    spec = _spec()
    return evaluate_run(
        {
            "status": "completed",
            "dataset_id": spec.dataset_id,
            "split": spec.split,
            "spec": spec.model_dump(),
            "retrieved_ids": retrieved,
        },
        dataset,
    )


def _improved() -> tuple[dict[str, Any], Any]:
    dataset = [{"query_id": "q001", "relevant_chunk_ids": ["a"]}]
    report = _run(
        {
            "baseline": [{"query_id": "q001", "chunk_ids": ["z"]}],
            "candidate": [{"query_id": "q001", "chunk_ids": ["a"]}],
        },
        dataset,
    )
    return report, _spec()


def _mixed() -> tuple[dict[str, Any], Any]:
    dataset = [
        {"query_id": "q001", "relevant_chunk_ids": ["a", "b"]},
        {"query_id": "q002", "relevant_chunk_ids": ["c"]},
    ]
    report = _run(
        {
            "baseline": [
                {"query_id": "q001", "chunk_ids": ["a"]},
                {"query_id": "q002", "chunk_ids": ["c"]},
            ],
            "candidate": [
                {"query_id": "q001", "chunk_ids": ["a", "b"]},
                {"query_id": "q002", "chunk_ids": []},
            ],
        },
        dataset,
    )
    return report, _spec()


def test_all_metric_improvements_remain_development_set_caveats() -> None:
    report, spec = _improved()
    critique = critique_report(report, spec=spec)

    assert critique["disposition"] == "accept_with_caveats"
    assert critique["follow_up"] is None
    assert {item["direction"] for item in critique["metric_changes"]} == {"higher"}
    assert any(item["source"] == "held_out" for item in critique["findings"])
    assert critique["findings"][0]["severity"] == "demonstrated"


def test_mixed_directions_are_cited_from_per_query_fields() -> None:
    report, spec = _mixed()
    critique = critique_report(report, spec=spec)
    directions = {item["direction"] for item in critique["metric_changes"]}

    assert "higher" in directions
    assert "lower" in directions
    assert all(item["source"].startswith("per_query.") for item in critique["metric_changes"])
    assert critique["disposition"] == "accept_with_caveats"
    assert any(item["code"] == "follow_up" and item["severity"] == "unknown" for item in critique["uncertainties"])


@pytest.mark.parametrize("status", ["incomplete", "execution_failed", "timed_out"])
def test_unsuccessful_runs_reject_the_conclusion(status: str) -> None:
    critique = critique_report({"status": status})

    assert critique["disposition"] == "reject_conclusion"
    assert critique["follow_up"] is None
    assert critique["findings"][0]["source"] == "status"


def test_invalid_report_is_rejected() -> None:
    with pytest.raises(ValueError, match="Critique input is invalid"):
        critique_report({"held_out": False})


def test_generalization_and_significance_claims_are_rejected() -> None:
    report, spec = _improved()
    report["generalization"] = True
    generalized = critique_report(report, spec=spec)
    assert generalized["disposition"] == "reject_conclusion"
    assert generalized["findings"][-1]["source"] == "generalization"

    report, spec = _improved()
    report["statistical_significance"] = "p<0.05"
    significant = critique_report(report, spec=spec)
    assert significant["disposition"] == "reject_conclusion"
    assert any(item["source"] == "statistical_significance" for item in significant["findings"])

    report, spec = _improved()
    report["conclusion"] = "The candidate generalizes and is statistically significant."
    claimed = critique_report(report, spec=spec)
    assert claimed["disposition"] == "reject_conclusion"
    assert any(item["source"] == "conclusion" for item in claimed["findings"])


def test_one_valid_follow_up_is_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("runner invoked")

    monkeypatch.setattr("agents.experiment_sandbox.run_experiment", fail)
    report, spec = _mixed()
    follow_up = ablate_spec(spec, parameter="pre_fusion_k", value=20)["spec"]
    critique = critique_report(report, spec=spec, follow_up=follow_up)

    assert critique["disposition"] == "propose_follow_up"
    assert critique["follow_up"]["executable"] is False
    assert critique["follow_up"]["parameter"] == "pre_fusion_k"
    assert critique["follow_up"]["previous"] == 30
    assert critique["follow_up"]["value"] == 20
    assert list(critique["follow_up"]) != ["follow_ups"]


def test_invalid_follow_up_is_not_repaired() -> None:
    report, spec = _mixed()
    payload = spec.model_dump()
    payload["candidate"]["parameters"]["k0"] = 0

    with pytest.raises(ValueError, match="Follow-up specification is invalid"):
        critique_report(report, spec=spec, follow_up=payload)

    changed = spec.model_dump()
    changed["candidate"]["parameters"]["pre_fusion_k"] = 20
    changed["candidate"]["parameters"]["k0"] = 30
    with pytest.raises(ValueError, match="Follow-up specification is invalid"):
        critique_report(report, spec=spec, follow_up=changed)


def test_two_follow_ups_are_rejected() -> None:
    report, spec = _mixed()
    with pytest.raises(ValueError, match="At most one follow-up is allowed"):
        critique_report(report, spec=spec, follow_up=[spec, spec])  # type: ignore[arg-type]


def test_missing_uncertainty_is_unknown_not_invented() -> None:
    report, spec = _improved()
    del report["paired_uncertainty"]
    critique = critique_report(report, spec=spec)

    assert any(
        item["source"] == "paired_uncertainty" and item["severity"] == "unknown"
        for item in critique["uncertainties"]
    )


def test_critique_schema_rejects_extra_fields() -> None:
    report, spec = _improved()
    payload = critique_report(report, spec=spec)
    payload["proven"] = True

    with pytest.raises(ValueError):
        Critique.model_validate(payload)
