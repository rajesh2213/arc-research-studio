from __future__ import annotations

import numpy as np
import pytest

from retrieval.reranker import ResearchReranker


class FakeCrossEncoder:
    def __init__(self, scores_by_text: dict[str, float] | None = None):
        self.scores_by_text = scores_by_text or {}

    def predict(self, pairs):
        out = []
        for _q, text in pairs:
            out.append(self.scores_by_text.get(text, 0.0))
        return np.asarray(out, dtype=np.float32)


def test_reranker_orders_by_score():
    candidates = [
        {"chunk_id": "low", "text": "alpha", "paper_id": "p", "page_start": 1, "page_end": 1},
        {"chunk_id": "high", "text": "beta", "paper_id": "p", "page_start": 2, "page_end": 2},
        {"chunk_id": "mid", "text": "gamma", "paper_id": "p", "page_start": 3, "page_end": 3},
    ]
    reranker = ResearchReranker(
        model=FakeCrossEncoder({"alpha": 0.1, "beta": 0.9, "gamma": 0.5})
    )
    ranked = reranker.rerank("q", candidates, top_k=2)
    assert [r["chunk_id"] for r in ranked] == ["high", "mid"]
    assert ranked[0]["rerank_score"] == pytest.approx(0.9)
    assert ranked[0]["score"] == pytest.approx(0.9)
    assert ranked[0]["page_start"] == 2
    assert ranked[0]["retrieval_method"] == "hybrid_rrf_rerank"


def test_reranker_empty_candidates():
    reranker = ResearchReranker(model=FakeCrossEncoder())
    assert reranker.rerank("q", [], top_k=5) == []


def test_reranker_rejects_empty_query():
    reranker = ResearchReranker(model=FakeCrossEncoder())
    with pytest.raises(ValueError, match="Query"):
        reranker.rerank("", [{"chunk_id": "c", "text": "t"}], top_k=1)


def test_reranker_rejects_duplicate_chunk_ids():
    reranker = ResearchReranker(model=FakeCrossEncoder())
    candidates = [
        {"chunk_id": "c1", "text": "a"},
        {"chunk_id": "c1", "text": "b"},
    ]
    with pytest.raises(ValueError, match="unique chunk_ids"):
        reranker.rerank("q", candidates, top_k=2)


def test_reranker_failure_propagates():
    class Broken:
        def predict(self, pairs):
            raise RuntimeError("model file missing")

    reranker = ResearchReranker(model=Broken())
    with pytest.raises(RuntimeError, match="model file missing"):
        reranker.rerank("q", [{"chunk_id": "c1", "text": "t"}], top_k=1)


def test_reranker_scores_are_json_numbers():
    import json

    reranker = ResearchReranker(model=FakeCrossEncoder({"low-rank": np.float32(1.5)}))
    ranked = reranker.rerank("q", [{"chunk_id": "c1", "text": "low-rank", "paper_id": "p"}], top_k=1)
    encoded = json.dumps(ranked)
    assert "1.5" in encoded
    assert ranked[0]["paper_id"] == "p"


def test_reranker_preserves_metadata():
    candidates = [
        {
            "chunk_id": "c1",
            "paper_id": "lora_2021",
            "paper_title": "LoRA",
            "page_start": 4,
            "page_end": 5,
            "section": "method",
            "text": "low-rank",
            "score": 0.2,
            "retrieval_method": "hybrid_rrf",
        }
    ]
    reranker = ResearchReranker(model=FakeCrossEncoder({"low-rank": 3.0}))
    ranked = reranker.rerank("LoRA", candidates, top_k=1)
    assert ranked[0]["paper_title"] == "LoRA"
    assert ranked[0]["section"] == "method"
    assert ranked[0]["page_end"] == 5
