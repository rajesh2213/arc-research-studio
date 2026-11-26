from __future__ import annotations

import pytest

from retrieval.keyword_search import KeywordSearch, tokenize


def _chunk(cid: str, text: str, paper_id: str = "p1") -> dict:
    return {
        "chunk_id": cid,
        "paper_id": paper_id,
        "paper_title": "Paper",
        "page_start": 2,
        "page_end": 3,
        "text": text,
    }


def test_tokenize_lowercases():
                                                           
    assert tokenize("LoRA Rank-8") == ["lora", "rank-8"]
    assert tokenize("C++ and GPT-4") == ["c++", "and", "gpt-4"]


def test_bm25_ranks_exact_terms():
    ks = KeywordSearch(
        [
            _chunk("c1", "LoRA freezes pretrained weights and trains low-rank matrices"),
            _chunk("c2", "A recipe for chocolate cake with frosting"),
            _chunk("c3", "Dense retrieval uses embeddings and cosine similarity"),
        ]
    )
    hits = ks.search("LoRA low-rank matrices", top_k=2)
    assert hits[0]["chunk_id"] == "c1"
    assert hits[0]["retrieval_method"] == "bm25"
    assert hits[0]["page_start"] == 2
    assert hits[0]["score"] > 0


def test_bm25_empty_corpus():
    ks = KeywordSearch()
    assert ks.search("query", top_k=5) == []


def test_bm25_rejects_empty_query():
    ks = KeywordSearch([_chunk("c1", "text about models")])
    with pytest.raises(ValueError, match="Query"):
        ks.search("", top_k=1)


def test_bm25_duplicate_chunk_id():
    ks = KeywordSearch([_chunk("c1", "a")])
    with pytest.raises(ValueError, match="already exists"):
        ks.add_chunks([_chunk("c1", "b")])


def test_bm25_preserves_metadata():
    ks = KeywordSearch(
        [
            {
                "chunk_id": "c1",
                "paper_id": "lora_2021",
                "paper_title": "LoRA Paper",
                "page_start": 4,
                "page_end": 5,
                "section": "method",
                "text": "trainable rank decomposition matrices",
            }
        ]
    )
    hits = ks.search("rank decomposition", top_k=1)
    assert hits[0]["paper_title"] == "LoRA Paper"
    assert hits[0]["section"] == "method"
    assert hits[0]["paper_id"] == "lora_2021"
