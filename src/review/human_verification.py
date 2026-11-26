"""Declared human verification actions for ED workflows (local RV-05-shaped records).

This is not an identity provider. Declared names are not authenticated and are not
independently verified. Model or ARC output cannot satisfy a human attestation.
Scripted callers must set ``synthetic=True``; those records never count as
independent research verification.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from science.independent_validation import canonical_fingerprint

HumanAction = Literal[
    "verify_development_value",
    "verify_held_out_case",
    "review_ground_truth",
    "review_protocol_decision",
    "review_evaluation_result",
    "approve",
    "refuse",
    "annotate",
    "adjudicate_disagreement",
]


class DeclaredHumanReviewer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    declared_name: str = Field(min_length=1)
    role: str = Field(min_length=1)
    expertise: str = ""
    authenticated: Literal[False] = False
    independently_verified: Literal[False] = False


class HumanVerificationAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str
    action: HumanAction
    reviewer: DeclaredHumanReviewer
    subject_kind: Literal[
        "development_value",
        "held_out_case",
        "protocol_decision",
        "evaluation_result",
        "ground_truth",
        "disagreement",
    ]
    subject_id: str
    subject_fingerprint: str
    reason: str = Field(min_length=1)
    recorded_at: str
    attestation_obtained: bool = False
    attestation_reference: str | None = None
    model_generated: Literal[False] = False
    synthetic: bool = False
    limitations: list[str] = Field(default_factory=list)
    record_fingerprint: str

    @model_validator(mode="after")
    def _consistent(self) -> "HumanVerificationAction":
        if self.reviewer.authenticated or self.reviewer.independently_verified:
            raise ValueError("this record cannot mark a reviewer as authenticated or independently verified")
        if self.model_generated:
            raise ValueError("model-generated output cannot be stored as a human verification action")
        if self.attestation_obtained and not self.attestation_reference:
            raise ValueError("an obtained attestation needs an attestation_reference")
        if self.attestation_obtained and self.synthetic:
            raise ValueError("synthetic fixtures cannot claim a real attestation was obtained")
        return self


def record_human_action(
    *,
    action: HumanAction,
    declared_name: str,
    role: str,
    subject_kind: Literal[
        "development_value",
        "held_out_case",
        "protocol_decision",
        "evaluation_result",
        "ground_truth",
        "disagreement",
    ],
    subject_id: str,
    subject_fingerprint: str,
    reason: str,
    expertise: str = "",
    attestation_obtained: bool = False,
    attestation_reference: str | None = None,
    synthetic: bool = False,
    action_id: str | None = None,
    recorded_at: str | None = None,
) -> HumanVerificationAction:
    stamp = recorded_at or datetime.now(timezone.utc).isoformat()
    aid = action_id or f"hact-{canonical_fingerprint({'a': action, 's': subject_id, 't': stamp})[:16]}"
    limitations = [
        "declared_name is not authenticated identity",
        "declared_name is not independently verified identity",
        "A completed action is not by itself independent research verification",
    ]
    body = {
        "action_id": aid,
        "action": action,
        "reviewer": {
            "declared_name": declared_name,
            "role": role,
            "expertise": expertise,
            "authenticated": False,
            "independently_verified": False,
        },
        "subject_kind": subject_kind,
        "subject_id": subject_id,
        "subject_fingerprint": subject_fingerprint,
        "reason": reason,
        "recorded_at": stamp,
        "attestation_obtained": attestation_obtained,
        "attestation_reference": attestation_reference,
        "model_generated": False,
        "synthetic": synthetic,
        "limitations": limitations,
    }
    return HumanVerificationAction(**body, record_fingerprint=canonical_fingerprint(body))


def independence_class_for_human_action(action: HumanVerificationAction) -> str:
    """Metadata-derived label only. Never upgrades synthetic or unverified identity."""
    if action.synthetic or action.model_generated:
        return "not_independent"
    if action.reviewer.independently_verified and action.attestation_obtained:
        return "human_independent"
    if action.reviewer.declared_name.strip():
        return "independence_unverified"
    return "not_independent"
