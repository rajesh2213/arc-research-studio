"""Unit tests for RAG response JSON parsing / truncation repair."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from rag.answerer import parse_rag_response


def test_parse_valid_json() -> None:
    data = parse_rag_response(
        '{"answer": "ok", "citations": [], "evidence_sufficient": true, "claims": []}'
    )
    assert data is not None
    assert data["answer"] == "ok"
    assert data["evidence_sufficient"] is True


def test_parse_truncated_json_repairs_open_string() -> None:
                                                                         
    raw = (
        '{\n  "answer": "LoRA freezes weights and trains low-rank adapters.",\n'
        '  "citations": [\n'
        '    {"paper_ref": "LoRA", "chunk_id": "lora_2021_chunk_009", '
        '"page_start": 4, "page_end": 5, "support": "lora takes a step further'
    )
    data = parse_rag_response(raw)
    assert data is not None
    assert isinstance(data.get("answer"), str)
    assert data["answer"].startswith("LoRA freezes")
    assert isinstance(data.get("citations"), list)


def test_parse_empty_returns_none() -> None:
    assert parse_rag_response("") is None
    assert parse_rag_response("not json") is None
