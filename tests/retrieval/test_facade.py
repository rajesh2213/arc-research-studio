"""Focused tests for RetrievalFacade (no real embedding model)."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from retrieval.facade import RetrievalFacade
from retrieval.hybrid_search import HybridSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.reranker import ResearchReranker
from retrieval.vector_search import VectorSearch


class FakeEncoder:
    """Duck-typed encoder; does not subclass EmbeddingModel (avoids ST import)."""

    def __init__(self, model_name: str = "fake-model", dim: int = 4):
        self.model_name = model_name
        self.dim = dim
        self.encode_calls: list[Any] = []

    def encode(self, texts):
        self.encode_calls.append(texts)
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            t = text.lower()
            row = [0.0] * self.dim
            row[0] = float("lora" in t)
            if self.dim > 1:
                row[1] = float("qlora" in t or "quant" in t)
            if self.dim > 2:
                row[2] = float("rag" in t or "retriev" in t)
            if self.dim > 3:
                row[3] = float(len(t) % 7) / 7.0
            rows.append(row)
        return np.asarray(rows, dtype=np.float32)


class FakeCrossEncoder:
    def predict(self, pairs):
        scores = [
            10.0 if "preferred" in text.lower() else 1.0 for _q, text in pairs
        ]
        return np.asarray(scores, dtype=np.float32)


def _chunk(
    cid: str,
    text: str,
    paper_id: str = "p1",
    *,
    embedding: list[float] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "chunk_id": cid,
        "paper_id": paper_id,
        "paper_title": f"Title {paper_id}",
        "page_start": 1,
        "page_end": 2,
        "text": text,
    }
    if embedding is not None:
        row["embedding"] = embedding
    return row


def _facade(**kwargs: Any) -> RetrievalFacade:
    encoder = kwargs.pop("encoder", None)
    if encoder is None:
        encoder = FakeEncoder()
    reranker = kwargs.pop("reranker", None)
    if reranker is None:
        reranker = ResearchReranker(model=FakeCrossEncoder())
    vector = kwargs.pop("vector", None)
    if vector is None:
        vector = VectorSearch(encoder=encoder)
    keyword = kwargs.pop("keyword", None)
    if keyword is None:
        keyword = KeywordSearch()
    hybrid = kwargs.pop("hybrid", None)
    if hybrid is None:
        hybrid = HybridSearch(vector=vector, keyword=keyword, reranker=reranker)
    return RetrievalFacade(hybrid=hybrid, **kwargs)


def test_construction_and_supported_modes() -> None:
    facade = _facade()
    assert facade.normalize_mode("keyword") == "bm25"
    assert facade.normalize_mode("hybrid_rrf") == "hybrid_rrf"
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        facade.normalize_mode("elastic")


def test_keyword_vector_hybrid_modes_and_metadata() -> None:
    facade = _facade()
    facade.add_chunks(
        [
            _chunk("c1", "LoRA low-rank adaptation"),
            _chunk("c2", "preferred chocolate cake recipe", paper_id="p2"),
            _chunk("c3", "QLoRA quantization finetuning"),
        ]
    )
    bm25 = facade.retrieve("LoRA", top_k=2, mode="bm25")
    assert bm25[0]["chunk_id"] == "c1"
    assert bm25[0]["retrieval_method"] == "bm25"
    assert bm25[0]["paper_id"] == "p1"
    assert "page_start" in bm25[0]

    vector = facade.retrieve("LoRA adaptation", top_k=2, mode="vector")
    assert vector[0]["chunk_id"] == "c1"
    assert vector[0]["retrieval_method"] == "vector"

    hybrid = facade.retrieve("LoRA", top_k=2, mode="hybrid_rrf")
    assert hybrid[0]["retrieval_method"] == "hybrid_rrf"
    assert "score" in hybrid[0]

    reranked = facade.retrieve("cake", top_k=1, mode="hybrid_rrf_rerank")
    assert reranked[0]["chunk_id"] == "c2"
    assert reranked[0]["retrieval_method"] == "hybrid_rrf_rerank"
    assert "rerank_score" in reranked[0]


def test_invalid_query_and_empty_corpus() -> None:
    facade = _facade()
    assert facade.retrieve("anything", top_k=3, mode="bm25") == []
    with pytest.raises(ValueError, match="query"):
        facade.retrieve("  ", top_k=1, mode="vector")
    with pytest.raises(ValueError, match="top_k"):
        facade.retrieve("q", top_k=0, mode="bm25")


def test_precomputed_embeddings_skip_document_encoding() -> None:
    encoder = FakeEncoder()
    facade = _facade(encoder=encoder)
    facade.add_chunks(
        [
            _chunk("c1", "LoRA", embedding=[1.0, 0.0, 0.0, 0.0]),
            _chunk("c2", "other", embedding=[0.0, 1.0, 0.0, 0.0]),
        ]
    )
                                                                         
    assert encoder.encode_calls == []
    hits = facade.retrieve("LoRA", top_k=1, mode="vector")
    assert hits[0]["chunk_id"] == "c1"
                                            
    assert len(encoder.encode_calls) == 1


def test_dimension_mismatch_rejected() -> None:
    facade = _facade()
    facade.add_chunks([_chunk("c1", "a", embedding=[1.0, 0.0, 0.0, 0.0])])
    with pytest.raises(ValueError, match="dimension"):
        facade.add_chunks([_chunk("c2", "b", embedding=[1.0, 0.0])])


def test_as_retriever_compatible_callable() -> None:
    facade = _facade()
    facade.add_chunks([_chunk("c1", "LoRA methods")])
    retriever = facade.as_retriever("bm25")
    hits = retriever("LoRA", 3)
    assert hits[0]["chunk_id"] == "c1"


def test_index_persisted_embeddings_current_only() -> None:
    vector = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    repo = MagicMock()
    repo.get_embeddings.return_value = {
        "embeddings": {
            "c1": {
                "chunk_id": "c1",
                "model_name": "fake-model",
                "dimension": 4,
                "vector": vector,
                "content_sha256": "a" * 64,
            }
        },
        "missing": ["c2"],
        "stale": [],
    }
    facade = _facade(repository=repo, model_name="fake-model", encode_missing=False)
    with pytest.raises(ValueError, match="Persisted embeddings unavailable"):
        facade.index_chunks(
            [_chunk("c1", "LoRA"), _chunk("c2", "other")],
            use_persisted_embeddings=True,
        )

    repo.get_embeddings.return_value = {
        "embeddings": {
            "c1": {
                "chunk_id": "c1",
                "model_name": "fake-model",
                "dimension": 4,
                "vector": vector,
                "content_sha256": "a" * 64,
            }
        },
        "missing": [],
        "stale": [],
    }
    encoder = FakeEncoder(model_name="fake-model")
    facade = _facade(
        encoder=encoder,
        repository=repo,
        model_name="fake-model",
        encode_missing=False,
    )
    summary = facade.index_chunks(
        [_chunk("c1", "LoRA")],
        use_persisted_embeddings=True,
    )
    assert summary["indexed"] == 1
    assert summary["with_persisted"] == 1
    assert summary["encoded"] == 0
    assert encoder.encode_calls == []
    hits = facade.retrieve("LoRA", top_k=1, mode="vector")
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["paper_id"] == "p1"


def test_stale_embeddings_never_treated_as_current() -> None:
    repo = MagicMock()
    repo.get_embeddings.return_value = {
        "embeddings": {},
        "missing": [],
        "stale": ["c1"],
    }
    facade = _facade(repository=repo, model_name="fake-model", encode_missing=False)
    with pytest.raises(ValueError, match="stale"):
        facade.index_chunks(
            [_chunk("c1", "LoRA")],
            use_persisted_embeddings=True,
        )


def test_encode_missing_splits_batches_without_mixing_silently() -> None:
    vector = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    repo = MagicMock()
    repo.get_embeddings.return_value = {
        "embeddings": {
            "c1": {
                "chunk_id": "c1",
                "model_name": "fake-model",
                "dimension": 4,
                "vector": vector,
                "content_sha256": "a" * 64,
            }
        },
        "missing": ["c2"],
        "stale": [],
    }
    encoder = FakeEncoder(model_name="fake-model")
    facade = _facade(
        encoder=encoder,
        repository=repo,
        model_name="fake-model",
        encode_missing=True,
    )
    summary = facade.index_chunks(
        [_chunk("c1", "alpha"), _chunk("c2", "LoRA preferred")],
        use_persisted_embeddings=True,
    )
    assert summary["with_persisted"] == 1
    assert summary["encoded"] == 1
    assert summary["missing"] == ["c2"]
                                                                        
    assert any(isinstance(call, list) for call in encoder.encode_calls)


def test_model_mismatch_rejected() -> None:
    repo = MagicMock()
    repo.get_embeddings.return_value = {
        "embeddings": {
            "c1": {
                "chunk_id": "c1",
                "model_name": "other-model",
                "dimension": 4,
                "vector": np.ones(4, dtype=np.float32),
                "content_sha256": "a" * 64,
            }
        },
        "missing": [],
        "stale": [],
    }
    facade = _facade(repository=repo, model_name="fake-model")
    with pytest.raises(ValueError, match="model mismatch"):
        facade.index_chunks(
            [_chunk("c1", "LoRA")],
            use_persisted_embeddings=True,
        )


def test_encoder_model_name_must_match_facade() -> None:
    repo = MagicMock()
    repo.get_embeddings.return_value = {
        "embeddings": {
            "c1": {
                "chunk_id": "c1",
                "model_name": "model-a",
                "dimension": 4,
                "vector": np.ones(4, dtype=np.float32),
                "content_sha256": "a" * 64,
            }
        },
        "missing": [],
        "stale": [],
    }
    facade = _facade(
        encoder=FakeEncoder(model_name="model-b"),
        repository=repo,
        model_name="model-a",
    )
    with pytest.raises(ValueError, match="Encoder model_name"):
        facade.index_chunks(
            [_chunk("c1", "LoRA")],
            use_persisted_embeddings=True,
        )


def test_persisted_requires_repository_and_model_name() -> None:
    facade = _facade()
    with pytest.raises(ValueError, match="repository"):
        facade.index_chunks(
            [_chunk("c1", "x")],
            use_persisted_embeddings=True,
        )
    facade = _facade(repository=MagicMock())
    with pytest.raises(ValueError, match="model_name"):
        facade.index_chunks(
            [_chunk("c1", "x")],
            use_persisted_embeddings=True,
        )


def test_keyword_only_retrieve_does_not_build_vector_index() -> None:
    keyword = KeywordSearch()
    keyword.add_chunks([_chunk("c1", "LoRA methods")])
    facade = RetrievalFacade(keyword=keyword)
    hits = facade.retrieve("LoRA", top_k=1, mode="keyword")
    assert hits[0]["chunk_id"] == "c1"
    assert facade._hybrid is None
