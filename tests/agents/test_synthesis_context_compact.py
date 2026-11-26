"""Synthesizer must receive compact passages, not raw federated dumps."""

from __future__ import annotations

import json

from agents.research_graph import (
    _SYNTHESIS_MAX_CHARS,
    _SYNTHESIS_MAX_CHUNKS,
    _compact_synthesis_evidence,
    _found_evidence,
    _citation_ids,
    _ids_from_compact_evidence,
    _retain_citeable_references,
    _slim_gather_envelope,
)
from agents.research_schemas import SynthesisResult


def test_compact_synthesis_prefers_chunks_and_truncates() -> None:
    huge = "x" * (_SYNTHESIS_MAX_CHARS + 500)
    state = {
        "chunks": [
            {
                "chunk_id": f"c{i}",
                "paper_id": "lora_2021",
                "paper_title": "LoRA",
                "text": huge,
                "page_start": 1,
            }
            for i in range(_SYNTHESIS_MAX_CHUNKS + 5)
        ],
        "evidence": [
            {
                "tool": "federated_scholarly_search",
                "ok": True,
                "result": {
                    "ok": True,
                    "found": True,
                    "passages": [{"chunk_id": "ignored", "paper_id": "x", "text": "nope"}],
                    "evidence_store": {"counts": {"spans": 999}},
                },
            }
        ],
    }
    compact = _compact_synthesis_evidence(state)
    assert len(compact) == _SYNTHESIS_MAX_CHUNKS
    assert all(len(row["text"]) == _SYNTHESIS_MAX_CHARS for row in compact)
    assert all(row["paper_id"] == "lora_2021" for row in compact)
    raw = json.dumps(compact)
    assert "evidence_store" not in raw
    assert len(raw.encode("utf-8")) < 200_000


def test_slim_gather_envelope_drops_store_and_caps_passages() -> None:
    envelope = {
        "tool": "federated_scholarly_search",
        "ok": True,
        "result": {
            "ok": True,
            "found": True,
            "passages": [
                {"chunk_id": f"p{i}", "paper_id": "arxiv:1", "text": "y" * 5000, "content_kind": "full_text"}
                for i in range(30)
            ],
            "evidence_store": {"huge": True},
            "materialize": {
                "materialized": [{"evidence_store": {"x": 1}}],
                "passages": [{"chunk_id": "p0"}],
            },
        },
    }
    slim = _slim_gather_envelope(envelope)
    result = slim["result"]
    assert "evidence_store" not in result
    assert len(result["passages"]) == 20
    assert all(len(row["text"]) <= 2000 for row in result["passages"])
    assert "materialized" not in result["materialize"]


def test_retain_citeable_references_drops_invented_ids() -> None:
    synthesis = SynthesisResult(
        methods=["LoRA"],
        agreements=[],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021", "A made-up paper title", "lora_2021_chunk_001"],
        claims=[],
    )
    kept = _retain_citeable_references(
        synthesis,
        {"lora_2021", "lora_2021_chunk_001"},
    )
    assert kept is not None
    assert kept.evidence_references == ["lora_2021", "lora_2021_chunk_001"]
    assert _retain_citeable_references(synthesis, {"other"}) is None
    assert _ids_from_compact_evidence(
        [{"chunk_id": "c1", "paper_id": "p1", "text": "x"}]
    ) == {"c1", "p1"}


def test_found_and_citation_ids_include_scholarly_passages() -> None:
    evidence = [
        {
            "tool": "federated_scholarly_search",
            "ok": True,
            "result": {
                "ok": True,
                "found": True,
                "papers": [{"id": "arxiv:2106.09685", "title": "LoRA"}],
                "passages": [
                    {
                        "chunk_id": "arxiv:2106.09685:abstract:abc",
                        "paper_id": "arxiv:2106.09685",
                        "text": "LoRA freezes pretrained weights.",
                        "content_kind": "abstract",
                    }
                ],
            },
        }
    ]
    assert _found_evidence(evidence) is True
    cited = _citation_ids(evidence)
    assert "arxiv:2106.09685" in cited
    assert "arxiv:2106.09685:abstract:abc" in cited
