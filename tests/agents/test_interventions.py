""" — NL intervention detection."""

from __future__ import annotations

from agents.interventions import detect_intervention, explain_intervention


def test_detect_revise_hypothesis() -> None:
    found = detect_intervention("try a different hypothesis: LoRA under 4-bit beats dense FT")
    assert found is not None
    assert found["intent"] == "revise_hypothesis"
    assert "LoRA" in found["payload"]["hypothesis"]


def test_detect_focus_and_branch() -> None:
    assert detect_intervention("focus source: 10.1234/example.doi")["intent"] == "focus_source"
    assert detect_intervention("spawn a branch for the alternate method")["intent"] == "spawn_branch"
    assert detect_intervention("request an experiment on adapters")["intent"] == "request_experiment"


def test_explain_mentions_preservation() -> None:
    text = explain_intervention(
        {
            "intervention": {
                "intent": "revise_hypothesis",
                "explanation": "Applied revise_hypothesis.",
                "preserved_stages": ["evidence", "gather"],
                "invalidated_stages": ["hypothesis", "report"],
                "branch_id": "branch-abc",
            }
        }
    )
    assert "revise_hypothesis" in text
    assert "evidence" in text
    assert "branch-abc" in text
