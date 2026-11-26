"""NMD-03: candidate critique, distinctness and evaluation readiness handoff."""

from __future__ import annotations

from typing import Any, Literal

CandidateState = Literal[
    "proposed",
    "needs_clarification",
    "needs_more_evidence",
    "ready_for_evaluation",
    "refuted",
    "unsupported",
    "rejected_as_duplicate",
    "capability_unavailable",
    "blocked",
]


def assess_candidate_readiness(
    *,
    hypothesis: dict[str, Any],
    critique: dict[str, Any] | None,
    method_artifact: dict[str, Any] | None = None,
    duplicate_of: str | None = None,
    capability_available: bool = True,
    evidence_refs_valid: bool = True,
) -> dict[str, Any]:
    """Typed readiness for one candidate. LLM self-approval is never independent verification."""
    if duplicate_of:
        state: CandidateState = "rejected_as_duplicate"
        reason = f"Duplicate of {duplicate_of}."
    elif not capability_available:
        state = "capability_unavailable"
        reason = "Required evaluation or method capability is unavailable."
    elif not evidence_refs_valid:
        state = "needs_more_evidence"
        reason = "Supporting evidence references are missing or unverified against retrieved ids."
    else:
        state, reason = _from_critique(critique, hypothesis)

    unsupported_claims = []
    inconsistencies = []
    counterexamples = []
    missing_baselines = []
    missing_criteria = []
    if isinstance(critique, dict):
        unsupported_claims = [
            item.get("issue")
            for item in critique.get("weaknesses") or []
            if isinstance(item, dict) and item.get("severity") == "demonstrated"
        ]
        counterexamples = [
            item.get("scenario")
            for item in critique.get("counterexamples") or []
            if isinstance(item, dict)
        ]
        missing_baselines = [
            item.get("baseline")
            for item in critique.get("missing_baselines") or []
            if isinstance(item, dict)
        ]
        if critique.get("proposed_tests") and not (method_artifact or {}).get("evaluation_criteria"):
            missing_criteria = ["critique.proposed_tests lack recorded evaluation criteria on the method artifact"]
    if isinstance(hypothesis.get("mathematical_formulation"), dict):
        expression = hypothesis["mathematical_formulation"].get("expression")
        symbols = hypothesis["mathematical_formulation"].get("symbols") or []
        if expression and not symbols:
            inconsistencies.append("Equation expression lacks symbol definitions.")
    return {
        "kind": "nmd_candidate_assessment",
        "hypothesis_id": hypothesis.get("hypothesis_id"),
        "method_id": None if method_artifact is None else method_artifact.get("method_id"),
        "state": state,
        "reason": reason,
        "structural_duplicate_of": duplicate_of,
        "unsupported_claims": unsupported_claims,
        "mathematical_inconsistencies": inconsistencies,
        "missing_evaluation_criteria": missing_criteria,
        "possible_counterexamples": counterexamples,
        "required_baseline_comparisons": missing_baselines,
        "handoff_to_evaluation": state == "ready_for_evaluation",
        "independent_verification": False,
        "critique_provenance": {
            "has_critique": isinstance(critique, dict),
            "weakness_count": len((critique or {}).get("weaknesses") or []) if isinstance(critique, dict) else 0,
        },
        "discovery_claim": False,
    }


def assess_candidate_set(
    assessments: list[dict[str, Any]],
) -> dict[str, Any]:
    ready = [item for item in assessments if item.get("handoff_to_evaluation")]
    return {
        "kind": "nmd_candidate_set_assessment",
        "assessments": assessments,
        "ready_for_evaluation": ready,
        "ready_count": len(ready),
        "blocked_or_rejected": [
            item for item in assessments if item.get("state") in {"rejected_as_duplicate", "capability_unavailable", "blocked", "refuted", "unsupported"}
        ],
        "disagreements_visible": True,
        "note": "Ready means eligible for deterministic evaluation handoff, not scientific success.",
    }


def _from_critique(critique: dict[str, Any] | None, hypothesis: dict[str, Any]) -> tuple[CandidateState, str]:
    if critique is None:
        return "proposed", "No critique recorded yet."
    weaknesses = [item for item in critique.get("weaknesses") or [] if isinstance(item, dict)]
    demonstrated = [item for item in weaknesses if item.get("severity") == "demonstrated"]
    counters = critique.get("counterexamples") or []
    if demonstrated and counters:
        return "refuted", "Critique records demonstrated weaknesses and counterexamples."
    if demonstrated:
        return "unsupported", "Critique records demonstrated weaknesses without resolved fixes."
    if critique.get("missing_baselines") and not hypothesis.get("assumptions"):
        return "needs_clarification", "Baselines and assumptions are incomplete."
    if not hypothesis.get("supporting_evidence_references") and not (hypothesis.get("record") or {}).get("evidence_references"):
        return "needs_more_evidence", "Hypothesis lacks supporting evidence references."
    if critique.get("proposed_tests"):
        return "ready_for_evaluation", "Critique proposed tests; candidate may be handed to deterministic evaluation."
    return "proposed", "Critique recorded without a decisive readiness signal."
