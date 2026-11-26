"""Domain model and relationship validation tests."""

from __future__ import annotations

import pytest

from knowledge_graph.models import (
    ALLOWED_RELATIONSHIPS,
    EntityType,
    Evidence,
    GraphEntity,
    GraphRelationship,
    RelationshipType,
    normalize_name,
    validate_relationship_types,
)
from tests.knowledge_graph.helpers import (
    make_entity,
    make_evidence,
    make_relationship,
)


def test_normalize_name_collapses_whitespace_and_casefolds() -> None:
    assert normalize_name("  Graph  Net\n") == "graph net"
    assert normalize_name("CAFÉ") == normalize_name("café")


def test_entity_rejects_empty_fields() -> None:
    with pytest.raises(ValueError, match="ID cannot be empty"):
        GraphEntity(id=" ", entity_type=EntityType.METHOD, canonical_name="X")
    with pytest.raises(ValueError, match="Canonical name"):
        GraphEntity(id="m1", entity_type=EntityType.METHOD, canonical_name=" ")


def test_evidence_rejects_empty_and_bad_role() -> None:
    with pytest.raises(ValueError, match="paper_id"):
        Evidence(paper_id="", chunk_id="c", quote="q")
    with pytest.raises(ValueError, match="chunk_id"):
        Evidence(paper_id="p", chunk_id=" ", quote="q")
    with pytest.raises(ValueError, match="quote"):
        Evidence(paper_id="p", chunk_id="c", quote=" ")
    with pytest.raises(ValueError, match="role"):
        Evidence(paper_id="p", chunk_id="c", quote="q", role="both")
    with pytest.raises(ValueError, match="page_end"):
        Evidence(paper_id="p", chunk_id="c", quote="q", page_start=3, page_end=1)


def test_relationship_requires_evidence_and_valid_confidence() -> None:
    with pytest.raises(ValueError, match="evidence"):
        GraphRelationship(
            id="r1",
            source_id="a",
            relationship_type=RelationshipType.USES,
            target_id="b",
            evidence=(),
        )
    with pytest.raises(ValueError, match="Confidence"):
        GraphRelationship(
            id="r1",
            source_id="a",
            relationship_type=RelationshipType.USES,
            target_id="b",
            evidence=(make_evidence("We introduce GraphNet."),),
            confidence=1.5,
        )
    with pytest.raises(ValueError, match="Self-relationships"):
        GraphRelationship(
            id="r1",
            source_id="a",
            relationship_type=RelationshipType.EXTENDS,
            target_id="a",
            evidence=(make_evidence("We introduce GraphNet."),),
        )


@pytest.mark.parametrize(
    "source_type,rel_type,target_type",
    sorted(ALLOWED_RELATIONSHIPS, key=lambda t: (t[0].value, t[1].value, t[2].value)),
)
def test_every_allowed_relationship_type_passes_validation(
    source_type: EntityType,
    rel_type: RelationshipType,
    target_type: EntityType,
) -> None:
    source = make_entity("s", source_type, "Source")
    target = make_entity("t", target_type, "Target")
    if rel_type == RelationshipType.CONTRADICTS:
        evidence = (
            make_evidence("Claim A asserts X.", role="source_claim"),
            make_evidence(
                "Claim B asserts not X.",
                chunk_id="DemoPaper_2024_chunk_002",
                role="target_claim",
                page_start=2,
                page_end=2,
            ),
        )
    else:
        evidence = (make_evidence("We introduce GraphNet."),)
    rel = make_relationship(source.id, rel_type, target.id, evidence)
    validate_relationship_types(rel, {source.id: source, target.id: target})


def test_invalid_endpoint_combination_rejected() -> None:
    paper = make_entity("p", EntityType.PAPER, "P")
    method = make_entity("m", EntityType.METHOD, "M")
                                      
    rel = make_relationship(
        method.id,
        RelationshipType.INTRODUCES,
        paper.id,
        (make_evidence("We introduce GraphNet."),),
    )
    with pytest.raises(ValueError, match="Invalid relationship endpoint"):
        validate_relationship_types(rel, {paper.id: paper, method.id: method})


def test_unknown_endpoint_ids_rejected() -> None:
    method = make_entity("m", EntityType.METHOD, "M")
    rel = make_relationship(
        "missing",
        RelationshipType.USES,
        method.id,
        (make_evidence("We introduce GraphNet."),),
    )
    with pytest.raises(ValueError, match="Unknown source"):
        validate_relationship_types(rel, {method.id: method})


def test_contradicts_requires_distinct_role_evidence() -> None:
    c1 = make_entity("c1", EntityType.CLAIM, "Claim A")
    c2 = make_entity("c2", EntityType.CLAIM, "Claim B")
    entities = {c1.id: c1, c2.id: c2}

    missing_roles = make_relationship(
        c1.id,
        RelationshipType.CONTRADICTS,
        c2.id,
        (make_evidence("Claim A asserts X."),),
    )
    with pytest.raises(ValueError, match="source_claim"):
        validate_relationship_types(missing_roles, entities)

    shared_quote = make_relationship(
        c1.id,
        RelationshipType.CONTRADICTS,
        c2.id,
        (
            make_evidence("Claim A asserts X.", role="source_claim"),
            make_evidence("Claim A asserts X.", role="target_claim"),
        ),
    )
    with pytest.raises(ValueError, match="must be distinct"):
        validate_relationship_types(shared_quote, entities)

    ok = make_relationship(
        c1.id,
        RelationshipType.CONTRADICTS,
        c2.id,
        (
            make_evidence("Claim A asserts X.", role="source_claim"),
            make_evidence(
                "Claim B asserts not X.",
                chunk_id="DemoPaper_2024_chunk_002",
                role="target_claim",
                page_start=2,
                page_end=2,
            ),
        ),
    )
    validate_relationship_types(ok, entities)
