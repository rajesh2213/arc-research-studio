"""Extractor unit tests with deterministic generate_json mocks (no network)."""

from __future__ import annotations

import json

import pytest

from knowledge_graph.extractor import extract_graph, normalize_quote
from knowledge_graph.models import EntityType, RelationshipType
from tests.knowledge_graph.helpers import (
    CHUNK_A,
    CHUNK_B,
    PAPER_ID,
    PAPER_TITLE,
    valid_extraction_payload,
)


def test_valid_json_produces_validated_graph(sample_chunks) -> None:
    entities, relationships = extract_graph(
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    assert any(e.entity_type == EntityType.PAPER and e.id == PAPER_ID for e in entities)
    assert any(e.canonical_name == "GraphNet" for e in entities)
    types = {r.relationship_type for r in relationships}
    assert RelationshipType.INTRODUCES in types
    assert RelationshipType.EVALUATES_ON in types
    assert RelationshipType.IDENTIFIES_LIMITATION in types
    for rel in relationships:
        assert rel.evidence
        for ev in rel.evidence:
            assert ev.chunk_id in {CHUNK_A["chunk_id"], CHUNK_B["chunk_id"]}


def test_malformed_json_rejected(sample_chunks) -> None:
    with pytest.raises(ValueError, match="invalid JSON"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: "{not json",
        )


def test_missing_required_fields_rejected(sample_chunks) -> None:
    payload = {
        "entities": [{"local_id": "m1", "type": "Method"}],
        "relationships": [],
    }
    with pytest.raises(ValueError, match="canonical_name"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(payload),
        )


def test_unknown_local_entity_ids_rejected(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            }
        ],
        "relationships": [
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "missing",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="unknown local ID"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(payload),
        )


def test_fabricated_chunk_ids_rejected(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            }
        ],
        "relationships": [
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": "fabricated_chunk",
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="unknown chunk ID"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(payload),
        )


def test_quotation_absent_from_chunk_rejected(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            }
        ],
        "relationships": [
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
            }
        ],
    }
    with pytest.raises(ValueError, match="does not match"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(payload),
        )


def test_whitespace_normalized_quote_accepted(sample_chunks) -> None:
    quote = "We   introduce\nGraphNet."
    assert normalize_quote(quote) in normalize_quote(CHUNK_A["text"])
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            }
        ],
        "relationships": [
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [{"chunk_id": CHUNK_A["chunk_id"], "quote": quote}],
            }
        ],
    }
    entities, relationships = extract_graph(
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: json.dumps(payload),
    )
    assert len(relationships) == 1
    assert any(e.id == PAPER_ID for e in entities)


def test_invalid_relationship_type_rejected(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            }
        ],
        "relationships": [
            {
                "source_local_id": "paper",
                "type": "MENTIONS",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="relationship type"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(payload),
        )


def test_non_strict_skips_invalid_relationship_keeps_valid(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            },
            {
                "local_id": "d1",
                "type": "Dataset",
                "canonical_name": "ImageNet",
                "attributes": {},
            },
        ],
        "relationships": [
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
        ],
    }
    errors: list[str] = []
    _, relationships = extract_graph(
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: json.dumps(payload),
        strict=False,
        relationship_errors=errors,
    )
    assert len(relationships) == 1
    assert relationships[0].relationship_type.value == "INTRODUCES"
    assert any("Invalid relationship endpoint" in e for e in errors)


def test_invalid_endpoint_combination_rejected(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            },
            {
                "local_id": "d1",
                "type": "Dataset",
                "canonical_name": "ImageNet",
                "attributes": {},
            },
        ],
        "relationships": [
            {
                "source_local_id": "d1",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "We introduce GraphNet.",
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="Invalid relationship endpoint"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(payload),
        )


def test_contradicts_requires_distinct_validated_evidence(sample_chunks) -> None:
    base_entities = [
        {
            "local_id": "c1",
            "type": "Claim",
            "canonical_name": "Claim A",
            "attributes": {},
        },
        {
            "local_id": "c2",
            "type": "Claim",
            "canonical_name": "Claim B",
            "attributes": {},
        },
    ]
    bad = {
        "entities": base_entities,
        "relationships": [
            {
                "source_local_id": "c1",
                "type": "CONTRADICTS",
                "target_local_id": "c2",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "Claim A asserts X.",
                        "role": "general",
                    }
                ],
            }
        ],
    }
    with pytest.raises(ValueError, match="source_claim"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: json.dumps(bad),
        )

    good = {
        "entities": base_entities,
        "relationships": [
            {
                "source_local_id": "c1",
                "type": "CONTRADICTS",
                "target_local_id": "c2",
                "evidence": [
                    {
                        "chunk_id": CHUNK_A["chunk_id"],
                        "quote": "Claim A asserts X.",
                        "role": "source_claim",
                    },
                    {
                        "chunk_id": CHUNK_B["chunk_id"],
                        "quote": "Claim B asserts not X.",
                        "role": "target_claim",
                    },
                ],
            }
        ],
    }
    _, relationships = extract_graph(
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: json.dumps(good),
    )
    assert relationships[0].relationship_type == RelationshipType.CONTRADICTS
    roles = {e.role for e in relationships[0].evidence}
    assert roles == {"source_claim", "target_claim"}


def test_generator_exception_wrapped_clearly(sample_chunks) -> None:
    def boom(_prompt: str) -> str:
        raise ConnectionError("network down")

    with pytest.raises(RuntimeError, match="Graph extraction generator failed"):
        extract_graph(
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=boom,
        )


def test_legacy_single_evidence_shape_accepted(sample_chunks) -> None:
    payload = {
        "entities": [
            {
                "local_id": "m1",
                "type": "Method",
                "canonical_name": "GraphNet",
                "attributes": {},
            }
        ],
        "relationships": [
            {
                "source_local_id": "paper",
                "type": "INTRODUCES",
                "target_local_id": "m1",
                "evidence_chunk_id": CHUNK_A["chunk_id"],
                "evidence_quote": "We introduce GraphNet.",
            }
        ],
    }
    _, relationships = extract_graph(
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: json.dumps(payload),
    )
    assert len(relationships) == 1
    assert relationships[0].evidence[0].quote == "We introduce GraphNet."


def test_empty_chunks_returns_empty() -> None:
    entities, relationships = extract_graph(
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=[],
        generate_json=lambda _p: "should not be called",
    )
    assert entities == []
    assert relationships == []
