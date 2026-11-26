"""Physical instrument record schema  — software-first wet-lab path."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from science.independent_validation import canonical_fingerprint


class PhysicalInstrumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    kind: str = "physical_instrument_record"
    schema_version: int = 1
    instrument_id: str
    operator_label: str
    digest: str
    custody_chain: list[str] = Field(min_length=1)
    media_type: str = "application/json"
    physical_experiment: bool = False
    arc_operates_wet_lab: bool = False
    notes: list[str] = Field(default_factory=list)

    @field_validator("instrument_id", "operator_label", "digest")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must be non-empty")
        return text

    def record(self) -> dict[str, Any]:
        body = self.model_dump(mode="json")
        body["record_fingerprint"] = canonical_fingerprint(body)
        return body


def validate_physical_instrument_record(data: dict[str, Any]) -> PhysicalInstrumentRecord:
    return PhysicalInstrumentRecord.model_validate(data)
