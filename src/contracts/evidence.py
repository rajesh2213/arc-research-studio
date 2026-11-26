"""Evidence and claim provenance contracts ().

These models define the distinctions required by the universal research engine
plan. They do not perform retrieval or mutate the research graph.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from contracts.enums import (
    ACCESS_STATUSES,
    CLAIM_SUPPORT_STATUSES,
    EVIDENCE_CLASSES,
    AccessStatus,
    ClaimSupportStatus,
    EvidenceClass,
)
from contracts.versions import EVIDENCE_SCHEMA_VERSION


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


def _nonempty(value: str, *, limit: int = 2000) -> str:
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > limit:
        raise ValueError(f"must be non-empty text at most {limit} characters")
    return text


class SourceHit(_Model):
    """A source discovered by search — not yet retrieved or read."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "source_hit"
    hit_id: str
    connector_id: str
    query: str
    title: str | None = None
    external_ids: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    access_status: AccessStatus = "unknown"
    license_expression: str | None = None
    retrieved: bool = False
    cached: bool = False
    network_used: bool = False

    @field_validator("hit_id", "connector_id", "query")
    @classmethod
    def _required_text(cls, value: str) -> str:
        return _nonempty(value, limit=500)

    @field_validator("access_status")
    @classmethod
    def _access(cls, value: AccessStatus) -> AccessStatus:
        if value not in ACCESS_STATUSES:
            raise ValueError("invalid access_status")
        return value


class SourceDocument(_Model):
    """Bytes or metadata retrieved for a hit. Retrieval ≠ parsing ≠ evidence."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "source_document"
    document_id: str
    hit_id: str
    connector_id: str
    content_digest: str | None = None
    media_type: str | None = None
    access_status: AccessStatus = "metadata_only"
    license_expression: str | None = None
    byte_length: int | None = Field(default=None, ge=0)
    network_used: bool = False
    from_cache: bool = False

    @field_validator("document_id", "hit_id", "connector_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        return _nonempty(value, limit=200)


class ParsedDocument(_Model):
    """Structure extracted from a retrieved document. Parsing ≠ evidence spans."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "parsed_document"
    parsed_id: str
    document_id: str
    parser_id: str = "arc.local_metadata_v1"
    title: str | None = None
    abstract: str | None = None
    structure: dict[str, Any] = Field(default_factory=dict)
    content_digest: str | None = None
    from_cache: bool = False
    network_used: bool = False

    @field_validator("parsed_id", "document_id", "parser_id")
    @classmethod
    def _ids(cls, value: str) -> str:
        return _nonempty(value, limit=200)


class EvidenceSpan(_Model):
    """A passage, table, or equation extracted from a parsed document."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "evidence_span"
    span_id: str
    document_id: str
    evidence_class: EvidenceClass = "published_extraction"
    text: str
    locator: dict[str, Any] = Field(default_factory=dict)
    start_offset: int | None = Field(default=None, ge=0)
    end_offset: int | None = Field(default=None, ge=0)

    @field_validator("span_id", "document_id", "text")
    @classmethod
    def _text_fields(cls, value: str) -> str:
        return _nonempty(value, limit=20_000)

    @field_validator("evidence_class")
    @classmethod
    def _class(cls, value: EvidenceClass) -> EvidenceClass:
        if value not in EVIDENCE_CLASSES:
            raise ValueError("invalid evidence_class")
        return value


class Claim(_Model):
    """A typed claim that must link to evidence or be labelled as inference."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "claim"
    claim_id: str
    statement: str
    support_status: ClaimSupportStatus = "insufficient_evidence"
    evidence_span_ids: list[str] = Field(default_factory=list)
    evidence_classes: list[EvidenceClass] = Field(default_factory=list)
    is_inference: bool = False
    assumptions: list[str] = Field(default_factory=list)

    @field_validator("claim_id", "statement")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonempty(value, limit=10_000)

    @field_validator("support_status")
    @classmethod
    def _status(cls, value: ClaimSupportStatus) -> ClaimSupportStatus:
        if value not in CLAIM_SUPPORT_STATUSES:
            raise ValueError("invalid support_status")
        return value


class ContradictionSet(_Model):
    """Retained opposing claims — contradictions must not be silently dropped."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "contradiction_set"
    set_id: str
    claim_ids: list[str] = Field(min_length=2)
    summary: str | None = None

    @field_validator("set_id")
    @classmethod
    def _set_id(cls, value: str) -> str:
        return _nonempty(value, limit=200)


class Inference(_Model):
    """ARC-produced inference — never present as a published source claim."""

    schema_version: int = EVIDENCE_SCHEMA_VERSION
    kind: str = "inference"
    inference_id: str
    statement: str
    based_on_claim_ids: list[str] = Field(default_factory=list)
    based_on_span_ids: list[str] = Field(default_factory=list)
    evidence_class: EvidenceClass = "inference"

    @field_validator("inference_id", "statement")
    @classmethod
    def _required(cls, value: str) -> str:
        return _nonempty(value, limit=10_000)

    @field_validator("evidence_class")
    @classmethod
    def _must_be_inference(cls, value: EvidenceClass) -> EvidenceClass:
        if value != "inference":
            raise ValueError("Inference.evidence_class must be 'inference'")
        return value


def claim_is_traceable(claim: Claim) -> bool:
    """True when the claim has span links or is explicitly marked as inference."""
    if claim.is_inference or "inference" in claim.evidence_classes:
        return True
    return bool(claim.evidence_span_ids)
