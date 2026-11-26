"""Tests for citation sanitization against retrieved evidence."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rag.answerer import sanitize_rag_citations


CHUNKS = [
    {
        "chunk_id": "QLoRA_2023_chunk_003",
        "paper_id": "QLoRA_2023",
        "paper_title": "QLoRA: Efficient Finetuning of Quantized LLMs",
        "page_start": 1,
        "page_end": 2,
        "text": "nf4 quantization",
    },
    {
        "chunk_id": "QLoRA_2023_chunk_001",
        "paper_id": "QLoRA_2023",
        "paper_title": "QLoRA: Efficient Finetuning of Quantized LLMs",
        "page_start": 3,
        "page_end": 3,
        "text": "65B on 48GB",
    },
]


def test_drops_missing_and_unknown_chunk_ids() -> None:
    parsed = {
        "answer": "QLoRA reduces memory.",
        "citations": [
            {"chunk_id": None, "paper_ref": "x", "page_start": 1, "page_end": 1},
            {
                "chunk_id": "QLoRA_2023_chunk_005",
                "paper_ref": "wrong",
                "page_start": 9,
                "page_end": 9,
                "support": "hallucinated",
            },
            {
                "chunk_id": "QLoRA_2023_chunk_003",
                "paper_ref": "wrong title",
                "page_start": 99,
                "page_end": 99,
                "support": "nf4",
            },
        ],
        "claims": [
            {
                "text": "claim",
                "citations": [
                    {"chunk_id": "QLoRA_2023_chunk_003", "page_start": 0, "page_end": 0},
                    {"chunk_id": "missing"},
                ],
            }
        ],
        "evidence_sufficient": True,
    }
    out, stats = sanitize_rag_citations(parsed, CHUNKS)
    assert out is not None
    assert len(out["citations"]) == 1
    cite = out["citations"][0]
    assert cite["chunk_id"] == "QLoRA_2023_chunk_003"
    assert cite["page_start"] == 1
    assert cite["page_end"] == 2
    assert cite["paper_ref"] == "QLoRA: Efficient Finetuning of Quantized LLMs"
    assert cite["paper_id"] == "QLoRA_2023"
    assert len(out["claims"][0]["citations"]) == 1
    assert stats["dropped"] == 3
    assert stats["kept"] == 2
    assert stats["rewritten"] >= 1


def test_sanitize_none_parsed() -> None:
    out, stats = sanitize_rag_citations(None, CHUNKS)
    assert out is None
    assert stats["dropped"] == 0
