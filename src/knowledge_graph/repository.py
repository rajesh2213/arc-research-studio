from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from knowledge_graph.db_models import (
    RelationshipEvidenceRow,
    ResearchEntityRow,
    ResearchRelationshipRow,
)
from knowledge_graph.ids import evidence_fingerprint, stable_hash
from knowledge_graph.models import GraphEntity, GraphRelationship, normalize_name


class KnowledgeGraphRepository:
    def __init__(self, session_factory: sessionmaker[Session]):
        self.session_factory = session_factory

    def upsert_entity(self, entity: GraphEntity) -> str:
        """Insert entity or return the canonical ID for the same type+normalized name."""
        normalized = normalize_name(entity.canonical_name)

        with self.session_factory.begin() as session:
            existing = session.scalar(
                select(ResearchEntityRow).where(
                    ResearchEntityRow.entity_type == entity.entity_type.value,
                    ResearchEntityRow.normalized_name == normalized,
                )
            )
            if existing is not None:
                return existing.id

            by_id = session.get(ResearchEntityRow, entity.id)
            if by_id is not None:
                return by_id.id

            session.execute(
                insert(ResearchEntityRow)
                .values(
                    id=entity.id,
                    entity_type=entity.entity_type.value,
                    canonical_name=entity.canonical_name.strip(),
                    normalized_name=normalized,
                    attributes=entity.attributes or {},
                )
                .on_conflict_do_nothing(constraint="uq_research_entity_type_name")
            )

            row = session.scalar(
                select(ResearchEntityRow).where(
                    ResearchEntityRow.entity_type == entity.entity_type.value,
                    ResearchEntityRow.normalized_name == normalized,
                )
            )
            if row is None:
                row = session.get(ResearchEntityRow, entity.id)
            if row is None:
                raise ValueError(
                    f"Entity upsert failed for {entity.canonical_name!r}"
                )
            return row.id

    def upsert_relationship(self, relationship: GraphRelationship) -> str:
        with self.session_factory.begin() as session:
            source = session.get(ResearchEntityRow, relationship.source_id)
            target = session.get(ResearchEntityRow, relationship.target_id)
            if source is None or target is None:
                raise ValueError(
                    "Relationship endpoints must exist before upsert: "
                    f"{relationship.source_id} -> {relationship.target_id}"
                )

            existing = session.scalar(
                select(ResearchRelationshipRow).where(
                    ResearchRelationshipRow.source_entity_id
                    == relationship.source_id,
                    ResearchRelationshipRow.relationship_type
                    == relationship.relationship_type.value,
                    ResearchRelationshipRow.target_entity_id
                    == relationship.target_id,
                )
            )
            if existing is None:
                session.execute(
                    insert(ResearchRelationshipRow)
                    .values(
                        id=relationship.id,
                        source_entity_id=relationship.source_id,
                        relationship_type=relationship.relationship_type.value,
                        target_entity_id=relationship.target_id,
                        confidence=relationship.confidence,
                    )
                    .on_conflict_do_nothing(
                        constraint="uq_research_relationship_type_name"
                    )
                )
                existing = session.scalar(
                    select(ResearchRelationshipRow).where(
                        ResearchRelationshipRow.source_entity_id
                        == relationship.source_id,
                        ResearchRelationshipRow.relationship_type
                        == relationship.relationship_type.value,
                        ResearchRelationshipRow.target_entity_id
                        == relationship.target_id,
                    )
                )

            if existing is None:
                raise ValueError(
                    "Relationship upsert failed for "
                    f"{relationship.source_id} -> {relationship.target_id}"
                )

            for item in relationship.evidence:
                quote_hash = evidence_fingerprint(item)
                evidence_id = stable_hash(existing.id, item.chunk_id, quote_hash)[
                    :40
                ]
                session.execute(
                    insert(RelationshipEvidenceRow)
                    .values(
                        id=evidence_id,
                        relationship_id=existing.id,
                        paper_id=item.paper_id,
                        chunk_id=item.chunk_id,
                        page_start=item.page_start,
                        page_end=item.page_end,
                        quote=item.quote.strip(),
                        quote_hash=quote_hash,
                        evidence_role=item.role,
                    )
                    .on_conflict_do_nothing(
                        constraint="uq_relationship_evidence_fingerprint"
                    )
                )

            return existing.id

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            row = session.get(ResearchEntityRow, entity_id)
            if row is None:
                return None
            return {
                "id": row.id,
                "type": row.entity_type,
                "canonical_name": row.canonical_name,
                "attributes": row.attributes,
            }

    def find_entities(
        self, name: str, entity_type: str | None = None
    ) -> list[dict[str, Any]]:
        normalized = normalize_name(name)
        with self.session_factory() as session:
            statement = select(ResearchEntityRow).where(
                ResearchEntityRow.normalized_name == normalized,
            )
            if entity_type:
                statement = statement.where(
                    ResearchEntityRow.entity_type == entity_type,
                )
            rows = session.scalars(statement.order_by(ResearchEntityRow.id)).all()
            return [
                {
                    "id": row.id,
                    "type": row.entity_type,
                    "canonical_name": row.canonical_name,
                    "attributes": row.attributes,
                }
                for row in rows
            ]

    def get_relationships(
        self,
        entity_id: str,
        *,
        outgoing: bool = True,
    ) -> list[dict[str, Any]]:
        with self.session_factory() as session:
            endpoint_column = (
                ResearchRelationshipRow.source_entity_id
                if outgoing
                else ResearchRelationshipRow.target_entity_id
            )
            statement = (
                select(ResearchRelationshipRow)
                .where(endpoint_column == entity_id)
                .order_by(ResearchRelationshipRow.id)
            )
            rows = session.scalars(statement).all()
            results: list[dict[str, Any]] = []
            for row in rows:
                evidence_rows = session.scalars(
                    select(RelationshipEvidenceRow)
                    .where(RelationshipEvidenceRow.relationship_id == row.id)
                    .order_by(RelationshipEvidenceRow.id)
                ).all()
                results.append(
                    {
                        "id": row.id,
                        "source_id": row.source_entity_id,
                        "relationship_type": row.relationship_type,
                        "target_id": row.target_entity_id,
                        "confidence": row.confidence,
                        "evidence": [
                            {
                                "id": er.id,
                                "paper_id": er.paper_id,
                                "chunk_id": er.chunk_id,
                                "page_start": er.page_start,
                                "page_end": er.page_end,
                                "quote": er.quote,
                                "role": er.evidence_role,
                            }
                            for er in evidence_rows
                        ],
                    }
                )
            return results

    def get_outgoing_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        return self.get_relationships(entity_id, outgoing=True)

    def get_incoming_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        return self.get_relationships(entity_id, outgoing=False)
