"""Disagreement records without majority vote (RV-03).

Unresolved disagreements stay ``conflicting``. Both positions, the evidence
each used, and the reviewer identity from RV-01 are retained.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DisagreementStatus = Literal["conflicting", "resolved", "withdrawn"]


class Position(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reviewer_id: str
    role_id: str | None = None
    claim: str
    evidence_refs: list[str] = Field(default_factory=list)
    independence: str
    independence_basis: list[str] = Field(default_factory=list)


class DisagreementRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    disagreement_id: str
    subject_id: str
    status: DisagreementStatus
    positions: list[Position] = Field(min_length=2)
    proposals: list[dict[str, Any]] = Field(default_factory=list)
    unresolved_proposals: list[str] = Field(default_factory=list)
    resolution: str | None = None
    limitations: list[str] = Field(default_factory=list)


def record_disagreement(
    *,
    disagreement_id: str,
    subject_id: str,
    positions: list[Position] | list[dict[str, Any]],
    proposals: list[dict[str, Any]] | None = None,
    executed_proposal_ids: set[str] | None = None,
) -> DisagreementRecord:
    """Build a disagreement. No majority vote is applied."""
    parsed = [item if isinstance(item, Position) else Position.model_validate(item) for item in positions]
    if len({item.reviewer_id for item in parsed}) < 2:
        raise ValueError("a disagreement needs at least two distinct reviewers")
    proposed = list(proposals or [])
    executed = executed_proposal_ids or set()
    unresolved = [str(item.get("proposal_id") or item.get("critique_id") or index) for index, item in enumerate(proposed) if str(item.get("proposal_id") or item.get("critique_id") or index) not in executed]
    return DisagreementRecord(
        disagreement_id=disagreement_id,
        subject_id=subject_id,
        status="conflicting",
        positions=parsed,
        proposals=proposed,
        unresolved_proposals=unresolved,
        resolution=None,
        limitations=[
            "Disagreements are retained without a majority vote.",
            "Same-model role prompts are not independent review.",
        ],
    )


def unresolved_disagreements(records: list[DisagreementRecord] | list[dict[str, Any]]) -> list[DisagreementRecord]:
    parsed = [item if isinstance(item, DisagreementRecord) else DisagreementRecord.model_validate(item) for item in records]
    return [item for item in parsed if item.status == "conflicting"]
