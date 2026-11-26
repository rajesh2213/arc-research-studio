"""Shared helpers for knowledge-graph unit tests (offline, no PostgreSQL)."""

from __future__ import annotations

import json
from typing import Any

from knowledge_graph.ids import evidence_fingerprint, stable_hash
from knowledge_graph.models import (
    EntityType,
    Evidence,
    GraphEntity,
    GraphRelationship,
    RelationshipType,
    normalize_name,
)


PAPER_ID = "DemoPaper_2024"
PAPER_TITLE = "Demo Paper on Graph Extraction"
CHUNK_A = {
    "chunk_id": f"{PAPER_ID}_chunk_001",
    "paper_id": PAPER_ID,
    "page_start": 1,
    "page_end": 1,
    "text": (
        "We introduce GraphNet. GraphNet extends PriorNet. "
        "We evaluate GraphNet on ImageNet. Accuracy is 91.2%. "
        "GraphNet fails on long documents. "
        "Claim A asserts X. Claim B asserts not X."
    ),
}
CHUNK_B = {
    "chunk_id": f"{PAPER_ID}_chunk_002",
    "paper_id": PAPER_ID,
    "page_start": 2,
    "page_end": 2,
    "text": "Claim B asserts not X. Prior work claimed X holds.",
}


class InMemoryKnowledgeGraphRepository:
    """Deterministic stand-in for KnowledgeGraphRepository (no PostgreSQL)."""

    def __init__(self) -> None:
        self.entities: dict[str, dict[str, Any]] = {}
        self._by_type_name: dict[tuple[str, str], str] = {}
        self.relationships: dict[str, dict[str, Any]] = {}
        self._rel_key: dict[tuple[str, str, str], str] = {}
        self.evidence: dict[str, dict[str, Any]] = {}
        self._ev_key: set[tuple[str, str, str]] = set()
        self.fail_next_relationship: bool = False

    def upsert_entity(self, entity: GraphEntity) -> str:
        normalized = normalize_name(entity.canonical_name)
        key = (entity.entity_type.value, normalized)
        if key in self._by_type_name:
            return self._by_type_name[key]
        if entity.id in self.entities:
            return entity.id
        self.entities[entity.id] = {
            "id": entity.id,
            "type": entity.entity_type.value,
            "canonical_name": entity.canonical_name.strip(),
            "attributes": dict(entity.attributes or {}),
        }
        self._by_type_name[key] = entity.id
        return entity.id

    def upsert_relationship(self, relationship: GraphRelationship) -> str:
        if self.fail_next_relationship:
            self.fail_next_relationship = False
            raise RuntimeError("simulated persistence failure")
        if (
            relationship.source_id not in self.entities
            or relationship.target_id not in self.entities
        ):
            raise ValueError(
                "Relationship endpoints must exist before upsert: "
                f"{relationship.source_id} -> {relationship.target_id}"
            )
        key = (
            relationship.source_id,
            relationship.relationship_type.value,
            relationship.target_id,
        )
        existing_id = self._rel_key.get(key)
        if existing_id is None:
            existing_id = relationship.id
            self.relationships[existing_id] = {
                "id": existing_id,
                "source_id": relationship.source_id,
                "relationship_type": relationship.relationship_type.value,
                "target_id": relationship.target_id,
                "confidence": relationship.confidence,
            }
            self._rel_key[key] = existing_id

        for item in relationship.evidence:
            quote_hash = evidence_fingerprint(item)
            fingerprint = (existing_id, item.chunk_id, quote_hash)
            if fingerprint in self._ev_key:
                continue
            evidence_id = stable_hash(existing_id, item.chunk_id, quote_hash)[:40]
            self.evidence[evidence_id] = {
                "id": evidence_id,
                "relationship_id": existing_id,
                "paper_id": item.paper_id,
                "chunk_id": item.chunk_id,
                "page_start": item.page_start,
                "page_end": item.page_end,
                "quote": item.quote.strip(),
                "role": item.role,
            }
            self._ev_key.add(fingerprint)
        return existing_id

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        return self.entities.get(entity_id)

    def find_entities(
        self, name: str, entity_type: str | None = None
    ) -> list[dict[str, Any]]:
        normalized = normalize_name(name)
        results = []
        for entity in self.entities.values():
            if normalize_name(entity["canonical_name"]) != normalized:
                continue
            if entity_type and entity["type"] != entity_type:
                continue
            results.append(entity)
        return sorted(results, key=lambda e: e["id"])

    def get_relationships(
        self, entity_id: str, *, outgoing: bool = True
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for row in sorted(self.relationships.values(), key=lambda r: r["id"]):
            endpoint = row["source_id"] if outgoing else row["target_id"]
            if endpoint != entity_id:
                continue
            evidence = [
                {
                    "id": ev["id"],
                    "paper_id": ev["paper_id"],
                    "chunk_id": ev["chunk_id"],
                    "page_start": ev["page_start"],
                    "page_end": ev["page_end"],
                    "quote": ev["quote"],
                    "role": ev["role"],
                }
                for ev in sorted(self.evidence.values(), key=lambda e: e["id"])
                if ev["relationship_id"] == row["id"]
            ]
            results.append({**row, "evidence": evidence})
        return results

    def get_outgoing_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        return self.get_relationships(entity_id, outgoing=True)

    def get_incoming_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        return self.get_relationships(entity_id, outgoing=False)


def make_entity(
    entity_id: str,
    entity_type: EntityType,
    name: str,
) -> GraphEntity:
    return GraphEntity(
        id=entity_id,
        entity_type=entity_type,
        canonical_name=name,
        attributes={},
    )


def make_evidence(
    quote: str,
    *,
    chunk_id: str = CHUNK_A["chunk_id"],
    paper_id: str = PAPER_ID,
    role: str = "general",
    page_start: int | None = 1,
    page_end: int | None = 1,
) -> Evidence:
    return Evidence(
        paper_id=paper_id,
        chunk_id=chunk_id,
        quote=quote,
        page_start=page_start,
        page_end=page_end,
        role=role,
    )


def make_relationship(
    source_id: str,
    rel_type: RelationshipType,
    target_id: str,
    evidence: tuple[Evidence, ...],
    *,
    confidence: float | None = 0.9,
) -> GraphRelationship:
    rel_id = "rel_" + stable_hash(source_id, rel_type.value, target_id)[:32]
    return GraphRelationship(
        id=rel_id,
        source_id=source_id,
        relationship_type=rel_type,
        target_id=target_id,
        evidence=evidence,
        confidence=confidence,
    )


def valid_extraction_payload() -> str:
    return json.dumps(
        {
            "entities": [
                {
                    "local_id": "paper",
                    "type": "Paper",
                    "canonical_name": PAPER_TITLE,
                    "attributes": {},
                },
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
                {
                    "local_id": "lim1",
                    "type": "Limitation",
                    "canonical_name": "fails on long documents",
                    "attributes": {},
                },
            ],
            "relationships": [
                {
                    "source_local_id": "paper",
                    "type": "INTRODUCES",
                    "target_local_id": "m1",
                    "confidence": 0.95,
                    "evidence": [
                        {
                            "chunk_id": CHUNK_A["chunk_id"],
                            "quote": "We introduce GraphNet.",
                            "role": "general",
                        }
                    ],
                },
                {
                    "source_local_id": "m1",
                    "type": "EVALUATES_ON",
                    "target_local_id": "d1",
                    "confidence": 0.9,
                    "evidence": [
                        {
                            "chunk_id": CHUNK_A["chunk_id"],
                            "quote": "We evaluate GraphNet on ImageNet.",
                            "role": "general",
                        }
                    ],
                },
                {
                    "source_local_id": "m1",
                    "type": "IDENTIFIES_LIMITATION",
                    "target_local_id": "lim1",
                    "confidence": 0.8,
                    "evidence": [
                        {
                            "chunk_id": CHUNK_A["chunk_id"],
                            "quote": "GraphNet fails on long documents.",
                            "role": "general",
                        }
                    ],
                },
            ],
        }
    )
