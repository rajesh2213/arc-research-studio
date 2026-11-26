"""Completed-run evaluation. No retrieval, database, or model calls."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agents.corpus_identity import corpus_sha256
from agents.experiment_artifacts import build_manifest
from agents.experiment_evaluator import (
    ablate_spec,
    dataset_fingerprint,
    evaluate_run,
    write_evaluation,
)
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


def _dataset() -> list[dict[str, Any]]:
    return [
        {"query_id": "q001", "relevant_chunk_ids": ["a", "b"]},
        {"query_id": "q002", "relevant_chunk_ids": ["c"]},
    ]


def _run(status: str = "completed", **overrides: Any) -> dict[str, Any]:
    spec = plan_experiment(_hypothesis())
    payload: dict[str, Any] = {
        "status": status,
        "dataset_id": spec.dataset_id,
        "split": spec.split,
        "spec": spec.model_dump(),
        "retrieved_ids": {
            "baseline": [
                {"query_id": "q001", "chunk_ids": ["a"]},
                {"query_id": "q002", "chunk_ids": ["c"]},
            ],
            "candidate": [
                {"query_id": "q002", "chunk_ids": []},
                {"query_id": "q001", "chunk_ids": ["a", "b"]},
            ],
        },
    }
    payload.update(overrides)
    return payload


def test_metrics_are_recomputed_from_retrieved_ids() -> None:
    report = evaluate_run(_run(), _dataset())

    assert report["status"] == "completed"
    assert report["held_out"] is False
    assert report["generalization"] is False
    assert report["statistical_significance"] is None
    assert report["query_count"] == 2
    assert report["failed_query_count"] == 0
    assert report["metrics"]["baseline"]["recall_at_k"] == pytest.approx(0.75)
    assert report["metrics"]["candidate"]["recall_at_k"] == pytest.approx(0.5)
    assert report["differences"]["recall_at_k"]["difference"] == pytest.approx(-0.25)
    assert report["differences"]["recall_at_k"]["direction"] == "lower"
    assert report["per_query"][0]["metrics"]["recall_at_k"]["direction"] == "higher"
    assert report["paired_uncertainty"]["recall_at_k"]["statistical_test"] is None
    assert "Development-set comparison" in report["summary"]


def test_query_set_and_label_mismatches_are_rejected() -> None:
    with pytest.raises(ValueError, match="Query set does not match"):
        evaluate_run(_run(), [{"query_id": "q001", "relevant_chunk_ids": ["a", "b"]}])

    mismatched = _run(relevance_labels={"q001": ["a"], "q002": ["c"]})
    with pytest.raises(ValueError, match="Relevance labels do not match"):
        evaluate_run(mismatched, _dataset())


def test_empty_labels_are_not_scored_as_zero() -> None:
    dataset = [
        {"query_id": "q001", "relevant_chunk_ids": []},
        {"query_id": "q002", "relevant_chunk_ids": ["c"]},
    ]

    with pytest.raises(ValueError, match="Relevance labels are empty"):
        evaluate_run(_run(), dataset)


@pytest.mark.parametrize("status", ["timed_out", "execution_failed", "incomplete", "validation_failed"])
def test_unsuccessful_runs_are_rejected(status: str) -> None:
    with pytest.raises(ValueError, match="Run is not completed"):
        evaluate_run(_run(status), _dataset())


def test_manifest_without_retrieved_ids_is_not_a_result() -> None:
    manifest = build_manifest(plan_experiment(_hypothesis()), generated_at="2026-10-19T00:00:00+00:00")

    with pytest.raises(ValueError, match="A manifest is not a completed run"):
        evaluate_run(manifest, _dataset())


def test_dataset_fingerprint_changes_when_labels_change() -> None:
    original = dataset_fingerprint(_dataset())
    changed = dataset_fingerprint(
        [
            {"query_id": "q001", "relevant_chunk_ids": ["a", "b"]},
            {"query_id": "q002", "relevant_chunk_ids": ["d"]},
        ]
    )

    assert evaluate_run(_run(), _dataset())["dataset_sha256"] == original
    assert changed != original


def test_ablation_changes_one_registered_factor() -> None:
    spec = plan_experiment(_hypothesis())
    ablation = ablate_spec(spec, parameter="pre_fusion_k", value=20)

    assert ablation["executable"] is False
    assert ablation["changed_factor"] == {
        "role": "candidate",
        "parameter": "pre_fusion_k",
        "previous": 30,
        "value": 20,
    }
    assert ablation["spec"].candidate.parameters["pre_fusion_k"] == 20
    assert ablation["spec"].candidate.parameters["k0"] == spec.candidate.parameters["k0"]
    assert ablation["spec"].baseline.model_dump() == spec.baseline.model_dump()
    assert "pre_fusion_k" not in ablation["fixed_parameters"]["candidate"]

    with pytest.raises(ValueError, match="Unsupported ablation parameter"):
        ablate_spec(spec, parameter="pre_fusion_k", value=20, role="baseline")
    with pytest.raises(ValidationError):
        ablate_spec(spec, parameter="k0", value=0)


def _corpus(*pairs: tuple[str, str]) -> dict[str, Any]:
    records = [{"chunk_id": chunk_id, "text": text} for chunk_id, text in pairs]
    return {
        "indexed_chunk_ids": [chunk_id for chunk_id, _text in pairs],
        "indexed_chunks": len(pairs),
        "corpus_policy": "full_catalog",
        "corpus_records": records,
        "corpus_sha256": corpus_sha256(records),
    }


def test_ids_outside_the_declared_corpus_are_rejected() -> None:
    confined = _run(retrieval_configuration=_corpus(("a", "alpha"), ("b", "beta"), ("c", "gamma")))
    report = evaluate_run(confined, _dataset())
    outside = _run(retrieval_configuration=_corpus(("a", "alpha"), ("b", "beta")))

    assert report["corpus_policy"] == "full_catalog"
    assert report["corpus_sha256"] == confined["retrieval_configuration"]["corpus_sha256"]
    assert report["statistical_significance"] is None
    with pytest.raises(ValueError, match="Retrieved ids are outside the indexed corpus"):
        evaluate_run(outside, _dataset())


def test_corpus_fingerprint_and_missing_labels_are_rejected() -> None:
    valid = _corpus(("a", "alpha"), ("b", "beta"), ("c", "gamma"))
    shuffled = _run(
        retrieval_configuration={
            **valid,
            "corpus_records": list(reversed(valid["corpus_records"])),
            "indexed_chunk_ids": ["c", "a", "b"],
        }
    )
    mismatched = _run(
        retrieval_configuration={**valid, "corpus_sha256": "0" * 64}
    )
    missing_label = _dataset()
    missing_label[0] = {
        "query_id": "q001",
        "relevant_chunk_ids": ["a", "b", "not-indexed"],
    }

    assert evaluate_run(shuffled, _dataset())["corpus_sha256"] == valid["corpus_sha256"]
    with pytest.raises(ValueError, match="Corpus fingerprint does not match"):
        evaluate_run(mismatched, _dataset())
    with pytest.raises(ValueError, match="Labelled chunk is outside the indexed corpus"):
        evaluate_run(_run(retrieval_configuration=valid), missing_label)
    with pytest.raises(ValueError, match="Corpus metadata is invalid"):
        evaluate_run(
            _run(retrieval_configuration={**valid, "indexed_chunks": 2}),
            _dataset(),
        )


def test_unequal_metric_cutoff_is_rejected() -> None:
    spec = plan_experiment(_hypothesis())
    revised = ablate_spec(spec, parameter="final_k", value=4)["spec"]
    run = _run()
    run["spec"] = revised.model_dump()

    with pytest.raises(ValueError, match="Metric cutoff differs"):
        evaluate_run(run, _dataset())


def test_evaluation_write_is_contained(tmp_path: Path) -> None:
    keep = tmp_path / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    written = write_evaluation(_run(), _dataset(), tmp_path / "evaluations")

    path = Path(written["path"])
    assert path.name == "evaluation.json"
    assert path.resolve().is_relative_to((tmp_path / "evaluations").resolve())
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["held_out"] is False
    assert stored["generalization"] is False
    assert keep.read_text(encoding="utf-8") == "keep"


def test_existing_evaluation_is_not_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = uuid.UUID("00000000-0000-0000-0000-000000000002")
    monkeypatch.setattr("agents.experiment_evaluator.uuid.uuid4", lambda: fixed)
    target = tmp_path / "evaluations" / fixed.hex / "evaluation.json"
    target.parent.mkdir(parents=True)
    target.write_text('{"keep":true}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Artifact already exists"):
        write_evaluation(_run(), _dataset(), tmp_path / "evaluations")

    assert target.read_text(encoding="utf-8") == '{"keep":true}\n'
