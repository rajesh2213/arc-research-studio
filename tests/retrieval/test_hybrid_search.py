from __future__ import annotations

import numpy as np
import pytest

from retrieval.hybrid_search import (
    HybridSearch,
    expand_query,
    hybrid_search,
    reciprocal_rank_fusion,
)
from retrieval.keyword_search import KeywordSearch
from retrieval.reranker import ResearchReranker
from retrieval.vector_search import VectorSearch


class FakeEncoder:
    def __init__(self):
        self.model_name = "fake"
        self._model = None

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            t = text.lower()
            rows.append(
                [
                    float("lora" in t),
                    float("quant" in t or "qlora" in t),
                    float("budget" in t or "adalora" in t),
                    float("dora" in t or "decompos" in t),
                ]
            )
        return np.asarray(rows, dtype=np.float32)


class FakeCrossEncoder:
    def predict(self, pairs):
                                                           
        scores = []
        for _query, text in pairs:
            scores.append(10.0 if "preferred" in text.lower() else 1.0)
        return np.asarray(scores, dtype=np.float32)


def _chunk(cid: str, text: str, paper_id: str = "p1") -> dict:
    return {
        "chunk_id": cid,
        "paper_id": paper_id,
        "paper_title": f"Title {paper_id}",
        "page_start": 1,
        "page_end": 2,
        "text": text,
    }


def test_rrf_ranks_by_reciprocal_ranks():
    list_a = [{"chunk_id": "a", "text": "A"}, {"chunk_id": "b", "text": "B"}]
    list_b = [{"chunk_id": "b", "text": "B"}, {"chunk_id": "c", "text": "C"}]
    fused = reciprocal_rank_fusion([list_a, list_b], top_k=3, k0=60)
                                                    
    assert fused[0]["chunk_id"] == "b"
    assert fused[0]["retrieval_method"] == "hybrid_rrf"
    assert fused[0]["score"] > fused[1]["score"]


def test_rrf_bm25_weight_can_override_vector_top():
    vector = [{"chunk_id": "v1", "text": "V"}, {"chunk_id": "shared", "text": "S"}]
    bm25 = [{"chunk_id": "b1", "text": "B"}, {"chunk_id": "shared", "text": "S"}]
    equal = reciprocal_rank_fusion([vector, bm25], top_k=2, k0=60, weights=(1.0, 1.0))
    heavy_bm25 = reciprocal_rank_fusion(
        [vector, bm25], top_k=2, k0=60, weights=(1.0, 3.0)
    )
    assert equal[0]["chunk_id"] == "shared"
    assert heavy_bm25[0]["chunk_id"] == "shared"
                                              
    assert [r["chunk_id"] for r in heavy_bm25] == ["shared", "b1"]


def test_expand_query_adds_domain_phrases():
    expanded = expand_query("How does LoRA adapt models?")
    assert "low-rank adaptation" in expanded.lower()
    unchanged = expand_query("What is low-rank adaptation in transformers?")
    assert unchanged == "What is low-rank adaptation in transformers?"


def test_rrf_skips_duplicate_ids_within_one_list():
    ranked = [
        {"chunk_id": "a", "text": "first"},
        {"chunk_id": "a", "text": "dup"},
        {"chunk_id": "b", "text": "B"},
    ]
    fused = reciprocal_rank_fusion([ranked], top_k=5, k0=60)
    ids = [r["chunk_id"] for r in fused]
    assert ids.count("a") == 1
    assert fused[0]["text"] == "first"


def test_hybrid_search_four_strategies():
    chunks = [
        _chunk("c1", "LoRA low-rank adaptation of large language models", "lora"),
        _chunk("c2", "QLoRA 4-bit quantization for efficient finetuning", "qlora"),
        _chunk("c3", "AdaLoRA adaptive budget allocation across layers", "adalora"),
        _chunk("c4", "DoRA weight-decomposed low-rank adaptation", "dora"),
        _chunk("c5", "Unrelated baking instructions for sourdough", "other"),
    ]
    hs = HybridSearch(
        vector=VectorSearch(encoder=FakeEncoder()),
        keyword=KeywordSearch(),
        reranker=ResearchReranker(model=FakeCrossEncoder()),
    )
    hs.add_chunks(chunks)

    vector_hits = hs.search_vector("LoRA low-rank adaptation", top_k=3)
    bm25_hits = hs.search_bm25("LoRA low-rank adaptation", top_k=3)
    hybrid_hits = hs.search_hybrid("LoRA low-rank adaptation", top_k=3)
    rerank_hits = hs.search_hybrid_reranked("LoRA low-rank adaptation", top_k=3)

    assert len(vector_hits) <= 3
    assert len(bm25_hits) <= 3
    assert len(hybrid_hits) <= 3
    assert len(rerank_hits) <= 3
    assert any(h["chunk_id"] == "c1" for h in vector_hits)
    assert any(h["chunk_id"] == "c1" for h in bm25_hits)
    assert hybrid_hits[0]["retrieval_method"] == "hybrid_rrf"
    assert rerank_hits[0]["retrieval_method"] == "hybrid_rrf_rerank"
    for hit in hybrid_hits + rerank_hits:
        assert "paper_id" in hit and "page_start" in hit and "paper_title" in hit


def test_hybrid_search_function_with_instances():
    chunks = [
        _chunk("c1", "preferred LoRA text for rerank"),
        _chunk("c2", "other LoRA mention without preferred marker"),
    ]
    vector = VectorSearch(encoder=FakeEncoder())
    keyword = KeywordSearch()
    vector.add_chunks(chunks)
    keyword.add_chunks(chunks)
    reranker = ResearchReranker(model=FakeCrossEncoder())

    hybrid = hybrid_search("LoRA", vector, keyword, top_k=2, rerank=False)
    assert hybrid[0]["retrieval_method"] == "hybrid_rrf"

    reranked = hybrid_search(
        "LoRA",
        vector,
        keyword,
        top_k=2,
        rerank=True,
        reranker=reranker,
    )
    assert reranked[0]["chunk_id"] == "c1"
    assert reranked[0]["score"] == reranked[0]["rerank_score"]


def test_selected_pre_fusion_depth_is_not_doubled():
    chunks = [
        _chunk(f"c{index}", f"LoRA preferred document {index}")
        for index in range(8)
    ]
    hs = HybridSearch(
        vector=VectorSearch(encoder=FakeEncoder()),
        keyword=KeywordSearch(),
        reranker=ResearchReranker(model=FakeCrossEncoder()),
    )
    hs.add_chunks(chunks)
    seen: dict[str, int] = {}
    vector_search = hs.search_vector
    keyword_search = hs.search_bm25

    def spy_vector(query: str, top_k: int = 5, min_score: float | None = None):
        seen["vector"] = top_k
        return vector_search(query, top_k=top_k, min_score=min_score)

    def spy_keyword(query: str, top_k: int = 5, min_score: float | None = None):
        seen["bm25"] = top_k
        return keyword_search(query, top_k=top_k, min_score=min_score)

    hs.search_vector = spy_vector
    hs.search_bm25 = spy_keyword
    hits = hs.search_hybrid_reranked(
        "LoRA",
        top_k=2,
        candidate_k=3,
        pre_fusion_k=5,
    )

    assert seen == {"vector": 5, "bm25": 5}
    assert len(hits) == 2
    assert len({hit["chunk_id"] for hit in hits}) == 2
    assert hits[0]["paper_id"] == "p1"
    assert hits[0]["page_start"] == 1
    assert hits[0]["text"]


def test_empty_corpus_rerank_returns_no_hits():
    hs = HybridSearch(
        vector=VectorSearch(encoder=FakeEncoder()),
        keyword=KeywordSearch(),
        reranker=ResearchReranker(model=FakeCrossEncoder()),
    )
    assert hs.search_hybrid_reranked("LoRA", top_k=5, candidate_k=20, pre_fusion_k=30) == []


def test_reranker_failure_is_not_replaced_by_hybrid_order():
    chunks = [_chunk("c1", "LoRA preferred"), _chunk("c2", "LoRA other")]
    hs = HybridSearch(
        vector=VectorSearch(encoder=FakeEncoder()),
        keyword=KeywordSearch(),
        reranker=ResearchReranker(model=FakeCrossEncoder()),
    )
    hs.add_chunks(chunks)

    class Broken:
        model_name = "broken"

        def rerank(self, query, candidates, top_k=5):
            raise RuntimeError("cross-encoder failed")

    with pytest.raises(RuntimeError, match="cross-encoder failed"):
        hs.search_hybrid_reranked(
            "LoRA",
            top_k=1,
            candidate_k=2,
            pre_fusion_k=4,
            reranker=Broken(),
        )


def test_hybrid_rejects_empty_query():
    hs = HybridSearch(
        vector=VectorSearch(encoder=FakeEncoder()),
        keyword=KeywordSearch(),
    )
    hs.add_chunks([_chunk("c1", "text")])
    with pytest.raises(ValueError, match="Query"):
        hs.search_hybrid("   ")
