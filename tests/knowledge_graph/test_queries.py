"""Graph query helper tests (offline in-memory repository)."""

from __future__ import annotations

from knowledge_graph.models import EntityType, RelationshipType
from knowledge_graph.queries import (
    find_limitations_for_method,
    find_methods_evaluated_on_dataset,
    find_papers_using_method,
)
from tests.knowledge_graph.helpers import (
    InMemoryKnowledgeGraphRepository,
    make_entity,
    make_evidence,
    make_relationship,
)


def _seed_graph() -> tuple[InMemoryKnowledgeGraphRepository, dict[str, str]]:
    repo = InMemoryKnowledgeGraphRepository()
    paper = make_entity("paper_a", EntityType.PAPER, "Paper A")
    paper_b = make_entity("paper_b", EntityType.PAPER, "Paper B")
    method = make_entity("method_graphnet", EntityType.METHOD, "GraphNet")
    other = make_entity("method_other", EntityType.METHOD, "OtherNet")
    dataset = make_entity("dataset_imagenet", EntityType.DATASET, "ImageNet")
    method_lim = make_entity(
        "lim_method", EntityType.LIMITATION, "fails on long documents"
    )
    paper_lim = make_entity(
        "lim_paper", EntityType.LIMITATION, "dataset bias acknowledged"
    )
    for entity in (paper, paper_b, method, other, dataset, method_lim, paper_lim):
        repo.upsert_entity(entity)

    repo.upsert_relationship(
        make_relationship(
            paper.id,
            RelationshipType.INTRODUCES,
            method.id,
            (make_evidence("We introduce GraphNet."),),
        )
    )
    repo.upsert_relationship(
        make_relationship(
            paper_b.id,
            RelationshipType.USES,
            method.id,
            (make_evidence("GraphNet extends PriorNet."),),
        )
    )
    repo.upsert_relationship(
        make_relationship(
            method.id,
            RelationshipType.IDENTIFIES_LIMITATION,
            method_lim.id,
            (make_evidence("GraphNet fails on long documents."),),
        )
    )
                                                                  
    repo.upsert_relationship(
        make_relationship(
            paper.id,
            RelationshipType.IDENTIFIES_LIMITATION,
            paper_lim.id,
            (make_evidence("Accuracy is 91.2%."),),
        )
    )
    repo.upsert_relationship(
        make_relationship(
            method.id,
            RelationshipType.EVALUATES_ON,
            dataset.id,
            (make_evidence("We evaluate GraphNet on ImageNet."),),
        )
    )
    repo.upsert_relationship(
        make_relationship(
            other.id,
            RelationshipType.EVALUATES_ON,
            dataset.id,
            (make_evidence("We evaluate GraphNet on ImageNet."),),
        )
    )
    return repo, {
        "paper": paper.id,
        "method": method.id,
        "dataset": dataset.id,
        "method_lim": method_lim.id,
        "paper_lim": paper_lim.id,
    }


def test_find_papers_using_method_traversal_and_evidence() -> None:
    repo, ids = _seed_graph()
    results = find_papers_using_method(repo, ids["method"])
    paper_ids = {item["paper"]["id"] for item in results}
    assert paper_ids == {"paper_a", "paper_b"}
    for item in results:
        assert item["evidence"]
        assert item["relationship"]["relationship_type"] in {"USES", "INTRODUCES"}
        assert item["evidence"][0]["paper_id"]


def test_find_papers_empty_and_unknown() -> None:
    repo, _ids = _seed_graph()
    assert find_papers_using_method(repo, "unknown_method") == []
    orphan = make_entity("lonely", EntityType.METHOD, "Lonely")
    repo.upsert_entity(orphan)
    assert find_papers_using_method(repo, orphan.id) == []


def test_find_limitations_for_method_excludes_paper_level() -> None:
    repo, ids = _seed_graph()
    results = find_limitations_for_method(repo, ids["method"])
    assert len(results) == 1
    assert results[0]["limitation"]["id"] == ids["method_lim"]
    assert results[0]["evidence"][0]["quote"] == "GraphNet fails on long documents."
                                             
    lim_ids = {item["limitation"]["id"] for item in results}
    assert ids["paper_lim"] not in lim_ids


def test_find_methods_evaluated_on_dataset() -> None:
    repo, ids = _seed_graph()
    results = find_methods_evaluated_on_dataset(repo, ids["dataset"])
    method_ids = {item["method"]["id"] for item in results}
    assert method_ids == {"method_graphnet", "method_other"}
    for item in results:
        assert item["relationship"]["relationship_type"] == "EVALUATES_ON"
        assert item["evidence"]
                                                                                    
    assert len(results) == 2


def test_unknown_dataset_returns_empty() -> None:
    repo, _ids = _seed_graph()
    assert find_methods_evaluated_on_dataset(repo, "missing_dataset") == []
