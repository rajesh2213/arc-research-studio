"""Inventor-facing language with mandatory scientific honesty labels."""

from __future__ import annotations

from typing import Any

                                                                                            
STAGE_LANGUAGE: dict[str, dict[str, str]] = {
    "bold_idea": {
        "plain": "Your bold idea",
        "scientific_label": "model_hypothesis",
        "honesty": "An idea is a starting claim to investigate, not a discovery.",
    },
    "formalize": {
        "plain": "Make the idea precise enough to test",
        "scientific_label": "mathematical_derivation_or_computational_prediction",
        "honesty": "Formalisation does not make the idea true.",
    },
    "prior_art": {
        "plain": "What others have already published or built",
        "scientific_label": "published_extraction_or_pack_catalog",
        "honesty": "Missing prior art in ARC's local catalog is not proof of novelty.",
    },
    "competing_hypotheses": {
        "plain": "Other explanations that could also fit",
        "scientific_label": "model_hypothesis",
        "honesty": "Listing alternatives is required; crowning a winner early is hype.",
    },
    "falsifiers": {
        "plain": "What would show the idea is wrong",
        "scientific_label": "inference",
        "honesty": "Without falsifiers, the investigation cannot claim science.",
    },
    "authorized_tests": {
        "plain": "Small tests ARC is allowed to run",
        "scientific_label": "simulation_result_or_computational_prediction",
        "honesty": "Authorized in-process checks are not physical experiments or independent verification.",
    },
    "decide": {
        "plain": "Revise, reject, or continue",
        "scientific_label": "inference",
        "honesty": "Continue means keep investigating — not that a breakthrough occurred.",
    },
}

CONCLUSION_LANGUAGE: dict[str, dict[str, str]] = {
    "continue": {
        "plain": "Worth continuing — evidence is incomplete but not contradicted.",
        "status": "insufficient_evidence",
        "discovery_allowed": False,
    },
    "revise": {
        "plain": "Revise the idea — something in the checks pushed back.",
        "status": "partially_supported",
        "discovery_allowed": False,
    },
    "reject": {
        "plain": "Reject for now — checks contradict the idea within scope.",
        "status": "contradicted",
        "discovery_allowed": False,
    },
    "supported_within_scope": {
        "plain": "Checks hold within this tiny lab scope — still not a discovery.",
        "status": "not_independently_verified",
        "discovery_allowed": False,
    },
}


def stage_copy(stage: str) -> dict[str, str]:
    return dict(STAGE_LANGUAGE.get(stage) or {
        "plain": stage,
        "scientific_label": "inference",
        "honesty": "Unlabelled stage — treat as non-conclusive.",
    })


def inventor_ui_bundle() -> dict[str, Any]:
    return {
        "kind": "invention_ui_language",
        "stages": {key: dict(value) for key, value in STAGE_LANGUAGE.items()},
        "conclusions": {key: dict(value) for key, value in CONCLUSION_LANGUAGE.items()},
        "banner": (
            "Invent freely. ARC will keep scientific honesty labels on every step. "
            "Nothing here advertises a discovery without independent verification verification evidence."
        ),
        "discovery_advertising_default": False,
    }
