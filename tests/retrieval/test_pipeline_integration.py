from __future__ import annotations

import numpy as np

from rag.answerer import build_rag_messages, format_evidence
from retrieval.hybrid_search import HybridSearch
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
            rows.append([float("lora" in t), float("crispr" in t), 0.1, 0.2])
        return np.asarray(rows, dtype=np.float32)


class FakeCrossEncoder:
    def predict(self, pairs):
        return np.asarray([float(len(text)) for _q, text in pairs], dtype=np.float32)


def test_all_strategies_feed_answerer_evidence_format():
    chunks = [
        {
            "chunk_id": "lora_chunk_001",
            "paper_id": "lora_2021",
            "paper_title": "LoRA: Low-Rank Adaptation",
            "page_start": 1,
            "page_end": 2,
            "section": "abstract",
            "text": "LoRA injects trainable low-rank matrices into transformers.",
        },
        {
            "chunk_id": "other_001",
            "paper_id": "other",
            "paper_title": "Other",
            "page_start": 1,
            "page_end": 1,
            "section": "intro",
            "text": "Unrelated gardening tips for tomatoes.",
        },
    ]
    hs = HybridSearch(
        vector=VectorSearch(encoder=FakeEncoder()),
        keyword=KeywordSearch(),
        reranker=ResearchReranker(model=FakeCrossEncoder()),
    )
    hs.add_chunks(chunks)
    query = "How does LoRA reduce trainable parameters?"

    strategy_hits = {
        "vector": hs.search_vector(query, top_k=2),
        "bm25": hs.search_bm25(query, top_k=2),
        "hybrid_rrf": hs.search_hybrid(query, top_k=2),
        "hybrid_rrf_rerank": hs.search_hybrid_reranked(query, top_k=2),
    }
    for name, hits in strategy_hits.items():
        assert hits, f"{name} returned no hits"
        evidence = format_evidence(hits)
        assert "lora_chunk_001" in evidence or "other_001" in evidence
        assert "pages=" in evidence
        messages = build_rag_messages(query, hits)
        assert messages[0]["role"] == "system"
        assert "evidence:" in messages[1]["content"]
                                                          
        assert hits[0].get("score") is not None
