"""Capability-aware retrieval mode selection (W9 )."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from retrieval.facade import RetrievalFacade
from retrieval.hybrid_search import HybridSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.reranker import ResearchReranker
from retrieval.vector_search import VectorSearch


class FakeEncoder:
    def __init__(self, dim: int = 4) -> None:
        self.model_name = "fake-model"
        self.dim = dim

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            row = [0.0] * self.dim
            row[0] = float("lora" in text.lower() or "rank" in text.lower())
            if self.dim > 1:
                row[1] = float("quant" in text.lower())
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)


class FakeCrossEncoder:
    def predict(self, pairs):
        return np.asarray([1.0 for _ in pairs], dtype=np.float32)


def _chunk(cid: str, text: str, paper_id: str = "lora_2021") -> dict[str, Any]:
    return {
        "chunk_id": cid,
        "paper_id": paper_id,
        "paper_title": f"Title {paper_id}",
        "page_start": 1,
        "page_end": 1,
        "text": text,
    }


def _bm25_only_facade(chunks: list[dict[str, Any]] | None = None) -> RetrievalFacade:
    keyword = KeywordSearch(chunks or [])
    return RetrievalFacade(keyword=keyword)


def _vector_facade(chunks: list[dict[str, Any]]) -> RetrievalFacade:
    encoder = FakeEncoder()
    vector = VectorSearch(encoder=encoder)
    keyword = KeywordSearch()
    reranker = ResearchReranker(model=FakeCrossEncoder())
    hybrid = HybridSearch(vector=vector, keyword=keyword, reranker=reranker)
    facade = RetrievalFacade(hybrid=hybrid)
    facade.add_chunks(chunks)
    return facade


def test_bm25_only_facade_reports_no_vector_capability() -> None:
    facade = _bm25_only_facade([_chunk("c1", "LoRA low-rank adaptation of frozen weights")])
    caps = facade.capabilities()
    assert caps["keyword"] is True
    assert caps["keyword_documents"] == 1
    assert caps["vector"] is False
    assert caps["vector_documents"] == 0
    assert caps["hybrid"] is False


def test_bm25_only_facade_falls_back_from_hybrid_rerank() -> None:
    facade = _bm25_only_facade(
        [_chunk("c1", "LoRA applies low-rank update matrices to frozen pretrained weights")]
    )
    selection = facade.select_retrieval_mode("hybrid_rrf_rerank")
    assert selection["requested"] == "hybrid_rrf_rerank"
    assert selection["selected"] == "bm25"
    assert selection["reason"] == "missing_vector_capability"
    assert selection["fallback"] is True
    assert selection.get("error") is None

    hits = facade.retrieve("low-rank frozen weights", top_k=3, mode="hybrid_rrf_rerank")
    assert hits
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["retrieval_method"] == "bm25"
    assert facade.last_selection is not None
    assert facade.last_selection["selected"] == "bm25"
    assert facade.last_selection["reason"] == "missing_vector_capability"


def test_vector_capable_facade_keeps_hybrid_mode() -> None:
    facade = _vector_facade(
        [
            _chunk("c1", "LoRA low-rank adaptation"),
            _chunk("c2", "QLoRA quantized fine-tuning", paper_id="QLoRA_2023"),
        ]
    )
    caps = facade.capabilities()
    assert caps["vector"] is True
    assert caps["hybrid"] is True
    selection = facade.select_retrieval_mode("hybrid_rrf")
    assert selection["selected"] == "hybrid_rrf"
    assert selection["fallback"] is False
    assert selection["reason"] == "requested"
    hits = facade.retrieve("LoRA", top_k=2, mode="hybrid_rrf")
    assert hits
    assert hits[0]["retrieval_method"] == "hybrid_rrf"


def test_explicit_unsupported_mode_is_honest() -> None:
    facade = _bm25_only_facade([_chunk("c1", "text")])
    selection = facade.select_retrieval_mode("elastic")
    assert selection["selected"] is None
    assert selection["error"] == "unsupported_mode"
    assert selection["fallback"] is False
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        facade.retrieve("text", top_k=1, mode="elastic")


def test_matching_corpus_returns_passages_via_fallback() -> None:
    facade = _bm25_only_facade(
        [
            _chunk(
                "qlora_1",
                "QLoRA enables fine-tuning of quantized large language models with reduced memory.",
                paper_id="QLoRA_2023",
            ),
            _chunk(
                "other_1",
                "Unrelated cooking instructions for chocolate cake.",
                paper_id="other",
            ),
        ]
    )
    hits = facade.retrieve(
        "quantized fine-tuning memory efficiency",
        top_k=2,
        mode="hybrid_rrf_rerank",
    )
    assert hits
    assert hits[0]["paper_id"] == "QLoRA_2023"
    assert "quantized" in hits[0]["text"].lower() or "memory" in hits[0]["text"].lower()


def test_no_matching_results_remain_empty() -> None:
    facade = _bm25_only_facade(
        [_chunk("c1", "LoRA low-rank adaptation of transformers")]
    )
    hits = facade.retrieve(
        "completely unrelated xylophone astronomy",
        top_k=5,
        mode="hybrid_rrf_rerank",
    )
    assert hits == []
    assert facade.last_selection["selected"] == "bm25"
