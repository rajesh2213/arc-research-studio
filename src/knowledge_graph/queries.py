from __future__ import annotations

from typing import Any

from knowledge_graph.repository import KnowledgeGraphRepository


def find_papers_using_method(
    repository: KnowledgeGraphRepository,
    method_id: str,
) -> list[dict[str, Any]]:
    """Papers that USE or INTRODUCE a method (incoming edges to the method)."""
    relationships = repository.get_incoming_relationships(method_id)
    results: list[dict[str, Any]] = []
    for relationship in relationships:
        if relationship["relationship_type"] not in {"USES", "INTRODUCES"}:
            continue
        paper = repository.get_entity(relationship["source_id"])
        if paper is None or paper["type"] != "Paper":
            continue
        results.append(
            {
                "paper": paper,
                "relationship": relationship,
                "evidence": relationship["evidence"],
            }
        )
    return results


def find_limitations_for_method(
    repository: KnowledgeGraphRepository,
    method_id: str,
) -> list[dict[str, Any]]:
    """Limitations linked directly from a Method via IDENTIFIES_LIMITATION.

    Paper-level limitations (Paper -IDENTIFIES_LIMITATION-> Limitation) are
    intentionally excluded so they are not attributed to every method.
    """
    relationships = repository.get_outgoing_relationships(method_id)
    results: list[dict[str, Any]] = []
    for relationship in relationships:
        if relationship["relationship_type"] != "IDENTIFIES_LIMITATION":
            continue
        limitation = repository.get_entity(relationship["target_id"])
        if limitation is None or limitation["type"] != "Limitation":
            continue
        results.append(
            {
                "limitation": limitation,
                "relationship": relationship,
                "evidence": relationship["evidence"],
            }
        )
    return results


def find_methods_evaluated_on_dataset(
    repository: KnowledgeGraphRepository,
    dataset_id: str,
) -> list[dict[str, Any]]:
    """Methods with EVALUATES_ON edges into a dataset.

    Sharing a dataset does not imply a fair comparison between methods.
    """
    relationships = repository.get_incoming_relationships(dataset_id)
    results: list[dict[str, Any]] = []
    for relationship in relationships:
        if relationship["relationship_type"] != "EVALUATES_ON":
            continue
        method = repository.get_entity(relationship["source_id"])
        if method is None or method["type"] != "Method":
            continue
        results.append(
            {
                "method": method,
                "relationship": relationship,
                "evidence": relationship["evidence"],
            }
        )
    return results
