"""Orchestrate extract → upsert for a single paper."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from knowledge_graph.extractor import extract_graph
from knowledge_graph.ids import stable_hash
from knowledge_graph.models import GraphEntity, GraphRelationship, validate_relationship_types
from knowledge_graph.provenance import (
    ChunkProvenanceLookup,
    validate_relationship_chunk_provenance,
)
from knowledge_graph.repository import KnowledgeGraphRepository


def make_generate_json(
    model: Any,
    *,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
) -> Callable[[str], str]:
    """Adapt ARC ``TextGenerator`` / ``OpenAITextGenerator`` to ``Callable[[str], str]``."""

    def _generate(prompt: str) -> str:
        return model.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )

    return _generate


def _filter_by_chunk_provenance(
    *,
    paper_id: str,
    relationships: list[GraphRelationship],
    chunk_provenance: ChunkProvenanceLookup,
    skipped_errors: list[str],
) -> list[GraphRelationship]:
    """Drop relationships whose evidence fails canonical chunk lookup.

    Uses one batch lookup for all evidence chunk IDs. Lookup / DB failures
    propagate (not converted into skipped-edge diagnostics).
    """
    chunk_ids = sorted(
        {
            evidence.chunk_id
            for relationship in relationships
            for evidence in relationship.evidence
        }
    )
    persisted = chunk_provenance.get_chunks_by_ids(paper_id, chunk_ids)

    kept: list[GraphRelationship] = []
    for relationship in relationships:
        try:
            validate_relationship_chunk_provenance(
                relationship,
                paper_id=paper_id,
                persisted_chunks=persisted,
            )
        except ValueError as exc:
            skipped_errors.append(str(exc))
            continue
        kept.append(relationship)
    return kept


def build_research_graph(
    *,
    repository: KnowledgeGraphRepository,
    paper_id: str,
    paper_title: str,
    chunks: list[dict[str, Any]],
    generate_json: Callable[[str], str],
    chunk_provenance: ChunkProvenanceLookup | None = None,
) -> dict[str, Any]:
    """Extract and persist a research graph for one paper.

    Returns counts plus skipped-relationship diagnostics. Malformed top-level
    JSON / structure still raises (no silent success). When
    ``chunk_provenance`` is provided, evidence must resolve to persisted
    chunks for ``paper_id`` before upsert; those failures are skipped with
    diagnostics rather than persisted.
    """
    skipped_relationship_errors: list[str] = []
    entities, relationships = extract_graph(
        paper_id=paper_id,
        paper_title=paper_title,
        chunks=chunks,
        generate_json=generate_json,
        strict=False,
        relationship_errors=skipped_relationship_errors,
    )

    if chunk_provenance is not None and relationships:
        relationships = _filter_by_chunk_provenance(
            paper_id=paper_id,
            relationships=relationships,
            chunk_provenance=chunk_provenance,
            skipped_errors=skipped_relationship_errors,
        )

    canonical_ids: dict[str, str] = {}
    canonical_entities: dict[str, GraphEntity] = {}

    for entity in entities:
        canonical_id = repository.upsert_entity(entity)
        canonical_ids[entity.id] = canonical_id
        canonical_entities[canonical_id] = replace(entity, id=canonical_id)

    persisted_relationships = 0
    for relation in relationships:
        source_id = canonical_ids[relation.source_id]
        target_id = canonical_ids[relation.target_id]
        canonical_relation = replace(
            relation,
            id="rel_"
            + stable_hash(
                source_id,
                relation.relationship_type.value,
                target_id,
            )[:32],
            source_id=source_id,
            target_id=target_id,
        )
        validate_relationship_types(canonical_relation, canonical_entities)
        repository.upsert_relationship(canonical_relation)
        persisted_relationships += 1

    return {
        "entities_extracted": len(entities),
        "relationships_extracted": len(relationships),
        "relationships_persisted": persisted_relationships,
        "relationships_skipped": len(skipped_relationship_errors),
        "skipped_relationship_errors": list(skipped_relationship_errors),
    }
