
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EntityType(str, Enum):
    PAPER = "Paper"
    METHOD = "Method"
    DATASET = "Dataset"
    METRIC = "Metric"
    CLAIM = "Claim"
    LIMITATION = "Limitation"


class RelationshipType(str, Enum):
    INTRODUCES = "INTRODUCES"
    EXTENDS = "EXTENDS"
    USES = "USES"
    EVALUATES_ON = "EVALUATES_ON"
    REPORTS = "REPORTS"
    IDENTIFIES_LIMITATION = "IDENTIFIES_LIMITATION"
    SUPPORTS = "SUPPORTS"
    CONTRADICTS = "CONTRADICTS"



ALLOWED_EVIDENCE_ROLES = frozenset({"general", "source_claim", "target_claim"})

ALLOWED_RELATIONSHIPS: frozenset[tuple[EntityType, RelationshipType, EntityType]] = (
    frozenset(
        {
            (EntityType.PAPER, RelationshipType.INTRODUCES, EntityType.METHOD),
            (EntityType.METHOD, RelationshipType.EXTENDS, EntityType.METHOD),
            (EntityType.PAPER, RelationshipType.USES, EntityType.METHOD),
            (EntityType.PAPER, RelationshipType.EVALUATES_ON, EntityType.DATASET),
            (EntityType.METHOD, RelationshipType.EVALUATES_ON, EntityType.DATASET),
            (EntityType.PAPER, RelationshipType.REPORTS, EntityType.CLAIM),
            (EntityType.PAPER, RelationshipType.REPORTS, EntityType.METRIC),
            (
                EntityType.PAPER,
                RelationshipType.IDENTIFIES_LIMITATION,
                EntityType.LIMITATION,
            ),
            (
                EntityType.METHOD,
                RelationshipType.IDENTIFIES_LIMITATION,
                EntityType.LIMITATION,
            ),
            (EntityType.CLAIM, RelationshipType.SUPPORTS, EntityType.CLAIM),
            (EntityType.CLAIM, RelationshipType.CONTRADICTS, EntityType.CLAIM),
        }
    )
)


def normalize_name(value: str) -> str:
    """Normalize a name for uniqueness / lookup."""
    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value.casefold()


@dataclass(frozen=True)
class GraphEntity:
    id: str
    entity_type: EntityType
    canonical_name: str
    attributes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("ID cannot be empty")
        if not self.canonical_name.strip():
            raise ValueError("Canonical name cannot be empty")


@dataclass(frozen=True)
class Evidence:
    paper_id: str
    chunk_id: str
    quote: str
    page_start: int | None = None
    page_end: int | None = None
    role: str = "general"

    def __post_init__(self) -> None:
        if not self.paper_id.strip():
            raise ValueError("Evidence paper_id cannot be empty.")
        if not self.chunk_id.strip():
            raise ValueError("Evidence chunk_id cannot be empty.")
        if not self.quote.strip():
            raise ValueError("Evidence quote cannot be empty.")
        if self.role not in ALLOWED_EVIDENCE_ROLES:
            raise ValueError(f"Invalid evidence role: {self.role}")
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_end < self.page_start
        ):
            raise ValueError("page_end cannot precede page_start.")


@dataclass(frozen=True)
class GraphRelationship:
    id: str
    source_id: str
    relationship_type: RelationshipType
    target_id: str
    evidence: tuple[Evidence, ...]
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Relationship ID cannot be empty.")
        if not self.source_id.strip() or not self.target_id.strip():
            raise ValueError("Relationship endpoints cannot be empty.")
        if self.source_id == self.target_id:
            raise ValueError("Self-relationships are not allowed by default.")
        if not self.evidence:
            raise ValueError("A relationship requires source evidence.")
        if self.confidence is not None and not (0.0 <= self.confidence <= 1.0):
            raise ValueError("Confidence must be between 0 and 1.")


def validate_relationship_types(
    relationship: GraphRelationship,
    entities: dict[str, GraphEntity],
) -> None:
    source = entities.get(relationship.source_id)
    target = entities.get(relationship.target_id)

    if source is None:
        raise ValueError(f"Unknown source entity: {relationship.source_id}")
    if target is None:
        raise ValueError(f"Unknown target entity: {relationship.target_id}")

    key = (
        source.entity_type,
        relationship.relationship_type,
        target.entity_type,
    )
    if key not in ALLOWED_RELATIONSHIPS:
        raise ValueError(
            "Invalid relationship endpoint types: "
            f"{source.entity_type.value} "
            f"-[{relationship.relationship_type.value}]-> "
            f"{target.entity_type.value}"
        )

    if relationship.relationship_type == RelationshipType.CONTRADICTS:
        source_ev = [
            item for item in relationship.evidence if item.role == "source_claim"
        ]
        target_ev = [
            item for item in relationship.evidence if item.role == "target_claim"
        ]
        if not source_ev or not target_ev:
            raise ValueError(
                "CONTRADICTS requires distinct evidence with roles "
                "'source_claim' and 'target_claim'."
            )
        # A single generic quote must not count for both sides.
        source_keys = {(e.chunk_id, e.quote.strip()) for e in source_ev}
        target_keys = {(e.chunk_id, e.quote.strip()) for e in target_ev}
        if source_keys & target_keys:
            raise ValueError(
                "CONTRADICTS source_claim and target_claim evidence must be distinct."
            )
