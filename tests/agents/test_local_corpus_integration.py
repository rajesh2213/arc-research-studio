"""Optional integration tests on the real paper corpus.

The corpus, ``datasets/research/chunk_catalog.jsonl``, holds full text of the papers in ``datasets/research/papers.json``
and is not distributed with the repository. To run these tests, place a catalog there: one JSON object per line with
``chunk_id``, ``paper_id`` and ``text``, chunked from your own copies of those papers so that the chunk identifiers match
the labels in ``datasets/research/research_eval.json``. Without the file these tests are skipped; the default suite
covers the same code paths on the synthetic corpus in ``synthetic_corpus.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import agents.experiment_worker as worker
from agents.experiment_acceptance import run_acceptance
from agents.experiment_evaluator import ablate_spec
from agents.experiment_planner import plan_experiment
from agents.research_graph import validate_hypothesis
from test_experiment_acceptance import _evidence, _guard_runner, _hypothesis

ROOT = Path(__file__).resolve().parents[2]
REAL_CATALOG = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"

pytestmark = pytest.mark.skipif(
    not REAL_CATALOG.is_file(),
    reason="needs the local paper corpus datasets/research/chunk_catalog.jsonl, which is not distributed; see the module docstring",
)


def _mixed_dataset() -> list[dict[str, Any]]:
    """Two development questions whose real rankings move in opposite directions.

    On the full catalog, hybrid reranking raises reciprocal rank for q005 and
    lowers recall, precision, and reciprocal rank for q006.
    """
    return [
        {
            "query_id": "q005",
            "question": "According to the LoRA paper, what is the low-rank reparameterization of a pretrained weight update?",
            "relevant_chunk_ids": ["lora_2021_chunk_008"],
        },
        {
            "query_id": "q006",
            "question": "How do LoRA and AdaLoRA differ in how they assign trainable low-rank capacity across Transformer weight matrices?",
            "relevant_chunk_ids": [
                "lora_2021_chunk_015",
                "AdaLoRA_2023_chunk_005",
                "AdaLoRA_2023_chunk_006",
                "AdaLoRA_2023_chunk_025",
            ],
        },
    ]


@pytest.fixture(autouse=True)
def _repository_dataset_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARC_DATASET_ROOT", raising=False)


def test_paper_corpus_covers_every_development_label() -> None:
    development = json.loads((ROOT / "datasets" / "research" / "research_eval.json").read_text(encoding="utf-8-sig"))
    catalog = worker._catalog("research_eval")
    indexed = worker._index_chunks("research_eval", development, corpus_policy="full_catalog")

    assert [row["chunk_id"] for row in indexed] == [row["chunk_id"] for row in catalog]
    assert len(indexed) == 190
    labelled = {chunk_id for item in development for chunk_id in item.get("relevant_chunk_ids") or []}
    assert labelled <= {row["chunk_id"] for row in indexed}


@pytest.mark.windows_job
def test_valid_follow_up_stays_a_proposal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _guard_runner(monkeypatch)
    spec = plan_experiment(validate_hypothesis(_hypothesis(), _evidence()))
    follow_up = ablate_spec(spec, parameter="pre_fusion_k", value=20)["spec"]
    record = run_acceptance(
        _hypothesis(),
        _evidence(),
        workspace=tmp_path / "runs",
        artifact_root=tmp_path / "artifacts",
        dataset=_mixed_dataset(),
        follow_up=follow_up,
        timeout_seconds=180,
    )

    assert calls["n"] == 1
    assert record["acceptance_status"] == "follow_up_proposed"
    assert record["follow_up_executed"] is False
    assert record["critique"]["follow_up"]["executable"] is False
    assert record["critique"]["follow_up"]["parameter"] == "pre_fusion_k"
    assert record["stages"][5]["status"] == "passed"
    directions = {item["direction"] for item in record["critique"]["metric_changes"]}
    assert "higher" in directions
    assert "lower" in directions
