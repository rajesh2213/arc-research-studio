"""Skipped-edge diagnostics and optional chunk provenance validation."""

from __future__ import annotations

import json
from typing import Any

import pytest

from knowledge_graph.extractor import extract_graph
from knowledge_graph.models import EntityType, RelationshipType
from knowledge_graph.provenance import validate_relationship_chunk_provenance
from knowledge_graph.service import build_research_graph
from tests.knowledge_graph.helpers import (
    CHUNK_A,
    CHUNK_B,
    InMemoryKnowledgeGraphRepository,
    PAPER_ID,
    PAPER_TITLE,
    make_evidence,
    make_entity,
    make_relationship,
    valid_extraction_payload,
)


class FakeChunkProvenance:
    def __init__(self, rows: dict[str, dict[str, Any]] | None = None) -> None:
        self.rows = rows or {}
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def get_chunks_by_ids(
        self, paper_id: str, chunk_ids: list[str] | tuple[str, ...]
    ) -> dict[str, dict[str, Any]]:
        self.calls.append((paper_id, tuple(chunk_ids)))
        return {
            chunk_id: dict(row)
            for chunk_id, row in self.rows.items()
            if chunk_id in chunk_ids and row.get("paper_id") == paper_id
        }


def _method_payload(*, relationships: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "entities": [
                {
                    "local_id": "m1",
                    "type": "Method",
                    "canonical_name": "GraphNet",
                    "attributes": {},
                }
            ],
            "relationships": relationships,
        }
    )


def test_build_valid_extraction_has_empty_skip_diagnostics(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    assert stats["relationships_persisted"] >= 1
    assert stats["relationships_skipped"] == 0
    assert stats["skipped_relationship_errors"] == []
    assert len(repo.evidence) >= 1


def test_build_skips_one_invalid_relationship_with_reason(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    payload = _method_payload(
        relationships=[
            {
                "source_local_id": "paper",
                "type": "EXTENDS",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            },
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            },
        ]
    )
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: payload,
    )
    assert stats["relationships_persisted"] == 1
    assert stats["relationships_skipped"] == 1
    assert len(stats["skipped_relationship_errors"]) == 1
    assert "Invalid relationship endpoint" in stats["skipped_relationship_errors"][0]


def test_build_multiple_invalid_relationships_match_diagnostics(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    payload = _method_payload(
        relationships=[
            {
                "source_local_id": "paper",
                "type": "EXTENDS",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            },
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "totally invented sentence",
                    }
                ],
            },
            {
                "source_local_id": "paper",
                "type": "USES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            },
        ]
    )
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: payload,
    )
    assert stats["relationships_persisted"] == 1
    assert stats["relationships_skipped"] == 2
    assert len(stats["skipped_relationship_errors"]) == 2


def test_invalid_quote_not_persisted(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    payload = _method_payload(
        relationships=[
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "fabricated quote absent from chunk",
                    }
                ],
            }
        ]
    )
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: payload,
    )
    assert stats["relationships_persisted"] == 0
    assert stats["relationships_skipped"] == 1
    assert repo.relationships == {}
    assert repo.evidence == {}


def test_mismatched_evidence_paper_id_skipped(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    payload = _method_payload(
        relationships=[
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "paper_id": "OtherPaper",
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ]
    )
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: payload,
    )
    assert stats["relationships_persisted"] == 0
    assert any("does not match" in err for err in stats["skipped_relationship_errors"])
    assert repo.evidence == {}


def test_chunk_belonging_to_other_paper_skipped(sample_chunks) -> None:
    bad_chunks = [
        {**CHUNK_A, "paper_id": "OtherPaper"},
        CHUNK_B,
    ]
    repo = InMemoryKnowledgeGraphRepository()
    payload = _method_payload(
        relationships=[
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ]
    )
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=bad_chunks,
        generate_json=lambda _p: payload,
    )
    assert stats["relationships_persisted"] == 0
    assert any("belongs to paper" in err for err in stats["skipped_relationship_errors"])


def test_unknown_persisted_chunk_skipped_when_provenance_enabled(
    sample_chunks,
) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    provenance = FakeChunkProvenance(rows={})                       
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
        chunk_provenance=provenance,
    )
    assert stats["relationships_persisted"] == 0
    assert stats["relationships_skipped"] >= 1
    assert any("unknown persisted chunk" in err for err in stats["skipped_relationship_errors"])
    assert repo.evidence == {}
    assert provenance.calls                    


def test_valid_provenance_persists_evidence(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    rows = {
        CHUNK_A["chunk_id"]: {
            "chunk_id": CHUNK_A["chunk_id"],
            "paper_id": PAPER_ID,
            "page_start": CHUNK_A["page_start"],
            "page_end": CHUNK_A["page_end"],
        },
        CHUNK_B["chunk_id"]: {
            "chunk_id": CHUNK_B["chunk_id"],
            "paper_id": PAPER_ID,
            "page_start": CHUNK_B["page_start"],
            "page_end": CHUNK_B["page_end"],
        },
    }
    provenance = FakeChunkProvenance(rows=rows)
    stats = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
        chunk_provenance=provenance,
    )
    assert stats["relationships_persisted"] >= 1
    assert stats["relationships_skipped"] == 0
    assert repo.evidence
    for ev in repo.evidence.values():
        assert ev["paper_id"] == PAPER_ID
        assert ev["chunk_id"] in rows


def test_page_mismatch_against_persisted_chunk_skipped(sample_chunks) -> None:
    paper = make_entity(PAPER_ID, EntityType.PAPER, PAPER_TITLE)
    method = make_entity("method_x", EntityType.METHOD, "GraphNet")
    rel = make_relationship(
        paper.id,
        RelationshipType.INTRODUCES,
        method.id,
        (make_evidence("We introduce GraphNet.", page_start=1, page_end=1),),
    )
    with pytest.raises(ValueError, match="page range"):
        validate_relationship_chunk_provenance(
            rel,
            paper_id=PAPER_ID,
            persisted_chunks={
                CHUNK_A["chunk_id"]: {
                    "paper_id": PAPER_ID,
                    "page_start": 9,
                    "page_end": 9,
                }
            },
        )


def test_malformed_json_still_raises_without_persistence(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    with pytest.raises(ValueError, match="invalid JSON"):
        build_research_graph(
            repository=repo,
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: "{bad",
        )
    assert repo.entities == {}
    assert repo.relationships == {}
    assert repo.evidence == {}


def test_idempotent_build_with_diagnostics(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    stats1 = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    entity_ids = set(repo.entities)
    rel_count = len(repo.relationships)
    evidence_count = len(repo.evidence)
    stats2 = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    assert stats1["relationships_skipped"] == 0
    assert stats2["relationships_skipped"] == 0
    assert set(repo.entities) == entity_ids
    assert len(repo.relationships) == rel_count
    assert len(repo.evidence) == evidence_count


def test_extractor_rejects_mismatched_paper_id_in_strict_mode(sample_chunks) -> None:
    payload = _method_payload(
        relationships=[
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "paper_id": "OtherPaper",
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ]
    )
    with pytest.raises(ValueError, match="does not match"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: payload,
            strict=True,
        )
