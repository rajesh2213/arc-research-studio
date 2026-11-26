"""FU-03 — novelty assessment without fabricating independence."""

from __future__ import annotations

import pytest

from agents.novelty_assessment import ABSENCE, CONTRADICTION, INSUFFICIENT, NOT_ASSESSED, assess_novelty


def test_absence_is_not_novelty_without_human() -> None:
    result = assess_novelty(
        claim="A previously unseen synthesis route",
        searched_sources=[{"title": "Other paper", "text": "Unrelated content"}],
    )
    assert result["outcome"] == ABSENCE
    assert result["novelty_label"] is None
    assert result["independence"] == NOT_ASSESSED


def test_insufficient_search() -> None:
    result = assess_novelty(claim="Anything")
    assert result["outcome"] == INSUFFICIENT


def test_contradiction_from_sources() -> None:
    claim = "LoRA reduces trainable parameters"
    result = assess_novelty(
        claim=claim,
        searched_sources=[{"title": "LoRA", "text": claim}],
    )
    assert result["outcome"] == CONTRADICTION
    assert result["novelty_label"] is None


def test_human_confirmation_required_fields() -> None:
    with pytest.raises(ValueError, match="human_confirmation"):
        assess_novelty(
            claim="x",
            searched_sources=[{"text": "y"}],
            human_confirmation={"person": "Ada"},
        )


def test_human_can_confirm_absence_as_novelty() -> None:
    result = assess_novelty(
        claim="Unique claim text",
        searched_sources=[{"text": "Something else"}],
        human_confirmation={"person": "Ada Lovelace", "reason": "Confirmed absent from named corpus"},
    )
    assert result["outcome"] == ABSENCE
    assert result["novelty_label"] == "novelty_confirmed_by_human"
