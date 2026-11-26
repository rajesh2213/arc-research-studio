"""Domain-pack extension contract ().

A domain pack composes capability manifests and declares connectors, experiment
templates, and visualization renderers. It does not enable or authorize anything.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from contracts.versions import DOMAIN_PACK_SCHEMA_VERSION


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


def _token(value: str) -> str:
    text = value.strip() if isinstance(value, str) else ""
    if not text or len(text) > 120:
        raise ValueError("must be non-empty text at most 120 characters")
    return text


class DomainPackManifest(_Model):
    """Declarative pack identity and extension points for later SDK prompts."""

    schema_version: int = DOMAIN_PACK_SCHEMA_VERSION
    kind: str = "domain_pack_manifest"
    id: str
    version: str
    title: str
    summary: str
    domains: list[str] = Field(min_length=1)
    task_types: list[str] = Field(min_length=1)
    capability_ids: list[str] = Field(default_factory=list)
    connector_ids: list[str] = Field(default_factory=list)
    experiment_template_ids: list[str] = Field(default_factory=list)
    visualization_renderer_ids: list[str] = Field(default_factory=list)
    execution_levels_supported: list[str] = Field(default_factory=lambda: ["L1"])
    known_limitations: list[str] = Field(min_length=1)
    extension_points: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "version", "title")
    @classmethod
    def _identity(cls, value: str) -> str:
        return _token(value)

    @field_validator("summary")
    @classmethod
    def _summary(cls, value: str) -> str:
        text = value.strip() if isinstance(value, str) else ""
        if not text or len(text) > 2000:
            raise ValueError("summary must be non-empty text at most 2000 characters")
        return text

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def validate_domain_pack_manifest(data: Any) -> DomainPackManifest:
    """Validate a domain-pack document. Raises pydantic.ValidationError on failure."""
    return DomainPackManifest.model_validate(data)
