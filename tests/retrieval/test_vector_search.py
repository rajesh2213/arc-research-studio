from __future__ import annotations

import numpy as np
import pytest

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
                    float("qlora" in t or "quant" in t),
                    float("rag" in t or "retriev" in t),
                    float(len(t) % 7) / 7.0,
                ]
            )
        return np.asarray(rows, dtype=np.float32)


def _chunk(cid: str, text: str, paper_id: str = "p1") -> dict:
    return {
        "chunk_id": cid,
        "paper_id": paper_id,
        "paper_title": "Paper",
        "page_start": 1,
        "page_end": 1,
        "text": text,
    }


def test_vector_search_ranks_relevant_first():
    vs = VectorSearch(encoder=FakeEncoder())
    vs.add_chunks(
        [
            _chunk("c1", "LoRA low-rank adaptation"),
            _chunk("c2", "unrelated cooking recipe"),
            _chunk("c3", "QLoRA quantization finetuning"),
        ]
    )
    hits = vs.search("How does LoRA work?", top_k=2)
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["retrieval_method"] == "vector"
    assert "paper_id" in hits[0]
    assert "page_start" in hits[0]


def test_vector_search_empty_corpus():
    vs = VectorSearch(encoder=FakeEncoder())
    assert vs.search("anything", top_k=5) == []


def test_vector_search_rejects_empty_query():
    vs = VectorSearch(encoder=FakeEncoder())
    vs.add_chunks([_chunk("c1", "text")])
    with pytest.raises(ValueError, match="query"):
        vs.search("  ", top_k=1)


def test_vector_search_duplicate_chunk_id():
    vs = VectorSearch(encoder=FakeEncoder())
    vs.add_chunks([_chunk("c1", "a")])
    with pytest.raises(ValueError, match="already exists"):
        vs.add_chunks([_chunk("c1", "b")])


def test_vector_search_precomputed_single_embedding_shape():
    vs = VectorSearch(encoder=FakeEncoder())
    vec = [0.1, 0.2, 0.3, 0.4]
    vs.add_chunks(
        [
            {
                **_chunk("c1", "LoRA"),
                "embedding": vec,
            }
        ]
    )
    assert vs.embeddings is not None
    assert vs.embeddings.shape == (1, 4)
    hits = vs.search("LoRA", top_k=1)
    assert hits[0]["chunk_id"] == "c1"
