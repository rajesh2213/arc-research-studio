"""Independent checks for ranking math. These expectations are not a second call to the same search."""

from __future__ import annotations

import math

import numpy as np
import pytest

from retrieval.hybrid_search import reciprocal_rank_fusion
from retrieval.keyword_search import KeywordSearch
from retrieval.reranker import ResearchReranker
from retrieval.vector_search import VectorSearch


def test_bm25_prefers_the_document_with_more_query_terms() -> None:
    index = KeywordSearch(
        [
            {"chunk_id": "only", "text": "zebra zebra zebra"},
            {"chunk_id": "partial", "text": "zebra"},
            {"chunk_id": "none", "text": "unrelated words here"},
        ]
    )
    first = [hit["chunk_id"] for hit in index.search("zebra zebra", top_k=3)]
    second = [hit["chunk_id"] for hit in index.search("zebra zebra", top_k=3)]

    assert first[0] == "only"
    assert "partial" in first
    assert "none" not in first
    assert first == second


def test_equal_bm25_scores_break_ties_by_chunk_id() -> None:
    forward = KeywordSearch(
        [
            {"chunk_id": "b", "text": "alpha beta"},
            {"chunk_id": "a", "text": "alpha beta"},
        ]
    )
    backward = KeywordSearch(
        [
            {"chunk_id": "a", "text": "alpha beta"},
            {"chunk_id": "b", "text": "alpha beta"},
        ]
    )
    truncated = KeywordSearch(
        [
            {"chunk_id": "c", "text": "alpha"},
            {"chunk_id": "a", "text": "alpha"},
            {"chunk_id": "b", "text": "alpha"},
        ]
    )
    first = forward.search("alpha", top_k=2)
    second = forward.search("alpha", top_k=2)

    assert [hit["chunk_id"] for hit in first] == ["a", "b"]
    assert [hit["chunk_id"] for hit in backward.search("alpha", top_k=2)] == ["a", "b"]
    assert [hit["chunk_id"] for hit in second] == ["a", "b"]
    assert [hit["chunk_id"] for hit in truncated.search("alpha", top_k=2)] == ["a", "b"]
    assert first[0]["score"] == pytest.approx(first[1]["score"])


def test_vector_order_matches_normalized_dot_products() -> None:
    class _Encoder:
        def encode(self, texts: str | list[str]) -> np.ndarray:
            del texts
            return np.asarray([2.0, 0.0], dtype=np.float32)

    stored = np.asarray([[3.0, 0.0], [0.0, 4.0]], dtype=np.float32)
    norms = np.linalg.norm(stored, axis=1, keepdims=True)
    stored = stored / norms
    query = np.asarray([2.0, 0.0], dtype=np.float32)
    query = query / np.linalg.norm(query)
    expected_order = ["ahead", "aside"]
    assert list(np.argsort(-(stored @ query))) == [0, 1]

    search = VectorSearch(encoder=_Encoder())
    search.add_chunks(
        [
            {"chunk_id": "ahead", "text": "ahead", "embedding": [3.0, 0.0]},
            {"chunk_id": "aside", "text": "aside", "embedding": [0.0, 4.0]},
        ]
    )
    hits = search.search("unused query text", top_k=2)

    assert [hit["chunk_id"] for hit in hits] == expected_order
    assert hits[0]["score"] == pytest.approx(float(stored[0] @ query))
    assert hits[1]["score"] == pytest.approx(float(stored[1] @ query))


def test_equal_vector_scores_break_ties_by_chunk_id() -> None:
    class _Encoder:
        def encode(self, texts: str | list[str]) -> np.ndarray:
            del texts
            return np.asarray([1.0, 0.0], dtype=np.float32)

    def search(order: list[str]) -> list[str]:
        index = VectorSearch(encoder=_Encoder())
        index.add_chunks(
            [{"chunk_id": chunk_id, "text": chunk_id, "embedding": [1.0, 0.0]} for chunk_id in order]
        )
        return [hit["chunk_id"] for hit in index.search("query", top_k=2)]

    assert search(["b", "a", "c"]) == ["a", "b"]
    assert search(["c", "b", "a"]) == ["a", "b"]


def test_rrf_scores_match_the_hand_formula() -> None:
    k0 = 60
    fused = reciprocal_rank_fusion(
        [
            [{"chunk_id": "a", "text": "A"}, {"chunk_id": "b", "text": "B"}],
            [{"chunk_id": "b", "text": "B"}, {"chunk_id": "c", "text": "C"}],
        ],
        top_k=3,
        k0=k0,
    )
    expected = {
        "a": 1 / (k0 + 1),
        "b": 1 / (k0 + 2) + 1 / (k0 + 1),
        "c": 1 / (k0 + 2),
    }

    assert [hit["chunk_id"] for hit in fused] == ["b", "a", "c"]
    for hit in fused:
        assert hit["score"] == pytest.approx(expected[hit["chunk_id"]])
    assert expected["b"] > expected["a"] > expected["c"]


def test_equal_rrf_scores_break_ties_by_chunk_id() -> None:
    left_first = reciprocal_rank_fusion(
        [
            [{"chunk_id": "b", "text": "B"}],
            [{"chunk_id": "a", "text": "A"}],
        ],
        top_k=2,
        k0=60,
    )
    right_first = reciprocal_rank_fusion(
        [
            [{"chunk_id": "a", "text": "A"}],
            [{"chunk_id": "b", "text": "B"}],
        ],
        top_k=2,
        k0=60,
    )

    assert [hit["chunk_id"] for hit in left_first] == ["a", "b"]
    assert [hit["chunk_id"] for hit in right_first] == ["a", "b"]
    assert left_first[0]["score"] == pytest.approx(left_first[1]["score"])
    assert left_first[0]["score"] == pytest.approx(1 / 61)


def test_stub_reranker_orders_by_supplied_scores() -> None:
    class _Scores:
        def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
            return np.asarray([0.1 if "low" in text else 0.9 for _query, text in pairs])

    reranked = ResearchReranker(model=_Scores()).rerank(
        "query",
        [
            {"chunk_id": "low", "text": "low score"},
            {"chunk_id": "high", "text": "high score"},
        ],
        top_k=2,
    )

    assert [hit["chunk_id"] for hit in reranked] == ["high", "low"]
    assert reranked[0]["score"] == pytest.approx(0.9)
    assert math.isclose(reranked[1]["score"], 0.1)


def test_equal_rerank_scores_break_ties_by_chunk_id() -> None:
    class _Tied:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.5 for _pair in pairs]

    def order(chunk_ids: list[str]) -> list[str]:
        ranked = ResearchReranker(model=_Tied()).rerank(
            "query",
            [{"chunk_id": chunk_id, "text": chunk_id} for chunk_id in chunk_ids],
            top_k=2,
        )
        return [hit["chunk_id"] for hit in ranked]

    assert order(["b", "c", "a"]) == ["a", "b"]
    assert order(["c", "a", "b"]) == ["a", "b"]
