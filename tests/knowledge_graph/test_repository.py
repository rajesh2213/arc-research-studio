"""Repository persistence behavior via in-memory stand-in (offline).

PostgreSQL-specific upsert/JSONB/CHECK behavior is not proven here.
See test_postgres_integration.py (opt-in) and the Block 4 report.
"""

from __future__ import annotations

import pytest

from knowledge_graph.models import EntityType, RelationshipType
from tests.knowledge_graph.helpers import (
    InMemoryKnowledgeGraphRepository,
    make_entity,
    make_evidence,
    make_relationship,
)


@pytest.fixture
def repo() -> InMemoryKnowledgeGraphRepository:
    return InMemoryKnowledgeGraphRepository()


def test_entity_insert_and_retrieval(repo: InMemoryKnowledgeGraphRepository) -> None:
    entity = make_entity("method_graphnet", EntityType.METHOD, "GraphNet")
    entity_id = repo.upsert_entity(entity)
    assert repo.get_entity(entity_id)["canonical_name"] == "GraphNet"
    found = repo.find_entities("graphnet", entity_type="Method")
    assert len(found) == 1
    assert found[0]["id"] == entity_id


def test_idempotent_entity_upsert_by_normalized_name(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    first = make_entity("id_a", EntityType.METHOD, "GraphNet")
    second = make_entity("id_b", EntityType.METHOD, "  graphnet ")
    id1 = repo.upsert_entity(first)
    id2 = repo.upsert_entity(second)
    assert id1 == id2
    assert len(repo.entities) == 1


def test_relationship_insert_and_retrieval(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    paper = make_entity("paper1", EntityType.PAPER, "Demo")
    method = make_entity("method1", EntityType.METHOD, "GraphNet")
    repo.upsert_entity(paper)
    repo.upsert_entity(method)
    rel = make_relationship(
        paper.id,
        RelationshipType.INTRODUCES,
        method.id,
        (make_evidence("We introduce GraphNet."),),
    )
    rel_id = repo.upsert_relationship(rel)
    outgoing = repo.get_outgoing_relationships(paper.id)
    assert len(outgoing) == 1
    assert outgoing[0]["id"] == rel_id
    assert outgoing[0]["evidence"][0]["chunk_id"] == "DemoPaper_2024_chunk_001"
    assert outgoing[0]["evidence"][0]["quote"] == "We introduce GraphNet."
    incoming = repo.get_incoming_relationships(method.id)
    assert len(incoming) == 1


def test_duplicate_relationship_does_not_duplicate_row(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    paper = make_entity("paper1", EntityType.PAPER, "Demo")
    method = make_entity("method1", EntityType.METHOD, "GraphNet")
    repo.upsert_entity(paper)
    repo.upsert_entity(method)
    rel = make_relationship(
        paper.id,
        RelationshipType.INTRODUCES,
        method.id,
        (make_evidence("We introduce GraphNet."),),
    )
    id1 = repo.upsert_relationship(rel)
    id2 = repo.upsert_relationship(rel)
    assert id1 == id2
    assert len(repo.relationships) == 1


def test_multiple_evidence_preserved_duplicates_skipped(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    paper = make_entity("paper1", EntityType.PAPER, "Demo")
    method = make_entity("method1", EntityType.METHOD, "GraphNet")
    repo.upsert_entity(paper)
    repo.upsert_entity(method)
    first = make_relationship(
        paper.id,
        RelationshipType.USES,
        method.id,
        (make_evidence("We introduce GraphNet."),),
    )
    second = make_relationship(
        paper.id,
        RelationshipType.USES,
        method.id,
        (
            make_evidence("We introduce GraphNet."),
            make_evidence(
                "GraphNet extends PriorNet.",
            ),
        ),
    )
    repo.upsert_relationship(first)
    repo.upsert_relationship(second)
    evidence = repo.get_outgoing_relationships(paper.id)[0]["evidence"]
    quotes = {item["quote"] for item in evidence}
    assert quotes == {"We introduce GraphNet.", "GraphNet extends PriorNet."}
    assert len(evidence) == 2


def test_missing_endpoint_entities_fail_safely(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    rel = make_relationship(
        "missing_src",
        RelationshipType.USES,
        "missing_tgt",
        (make_evidence("We introduce GraphNet."),),
    )
    with pytest.raises(ValueError, match="endpoints must exist"):
        repo.upsert_relationship(rel)
    assert repo.relationships == {}
    assert repo.evidence == {}


def test_transaction_rollback_does_not_leave_partial_records(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    paper = make_entity("paper1", EntityType.PAPER, "Demo")
    method = make_entity("method1", EntityType.METHOD, "GraphNet")
    repo.upsert_entity(paper)
    repo.upsert_entity(method)
    before_entities = dict(repo.entities)
    before_rels = dict(repo.relationships)
    repo.fail_next_relationship = True
    rel = make_relationship(
        paper.id,
        RelationshipType.INTRODUCES,
        method.id,
        (make_evidence("We introduce GraphNet."),),
    )
    with pytest.raises(RuntimeError, match="simulated"):
        repo.upsert_relationship(rel)
    assert repo.entities == before_entities
    assert repo.relationships == before_rels
    assert repo.evidence == {}


def test_normalized_name_collision_resolves_consistently(
    repo: InMemoryKnowledgeGraphRepository,
) -> None:
    first = make_entity("method_a", EntityType.METHOD, "LoRA")
    second = make_entity("method_b", EntityType.METHOD, "lora")
    id1 = repo.upsert_entity(first)
    id2 = repo.upsert_entity(second)
    assert id1 == id2 == "method_a"
    paper = make_entity("paper1", EntityType.PAPER, "P")
    repo.upsert_entity(paper)
                                                                               
    rel = make_relationship(
        paper.id,
        RelationshipType.USES,
        id1,
        (make_evidence("We introduce GraphNet."),),
    )
    repo.upsert_relationship(rel)
    assert repo.get_outgoing_relationships(paper.id)[0]["target_id"] == "method_a"
