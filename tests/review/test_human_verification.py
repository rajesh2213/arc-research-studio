"""Declared human verification records — not independent-provider evidence."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from review.human_verification import independence_class_for_human_action, record_human_action


def test_declared_name_is_not_authenticated_or_verified() -> None:
    action = record_human_action(
        action="verify_development_value",
        declared_name="Example Person",
        role="development_verifier",
        subject_kind="development_value",
        subject_id="ref-1",
        subject_fingerprint="a" * 64,
        reason="checked against source text",
        synthetic=True,
    )
    assert action.reviewer.authenticated is False
    assert action.reviewer.independently_verified is False
    assert independence_class_for_human_action(action) == "not_independent"


def test_synthetic_cannot_claim_attestation_obtained() -> None:
    with pytest.raises(ValidationError):
        record_human_action(
            action="approve",
            declared_name="Example Person",
            role="owner",
            subject_kind="protocol_decision",
            subject_id="D-size",
            subject_fingerprint="b" * 64,
            reason="approved",
            attestation_obtained=True,
            attestation_reference="att-1",
            synthetic=True,
        )


def test_unverified_declared_person_is_independence_unverified_when_not_synthetic() -> None:
    action = record_human_action(
        action="annotate",
        declared_name="Example Person",
        role="annotator",
        subject_kind="ground_truth",
        subject_id="case-1",
        subject_fingerprint="c" * 64,
        reason="annotation recorded",
        synthetic=False,
    )
    assert independence_class_for_human_action(action) == "independence_unverified"
