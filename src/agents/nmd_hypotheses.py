"""NMD-01: competing hypothesis records with diversity checks and honest empty sets."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def build_hypothesis_candidate(
    record: dict[str, Any],
    *,
    hypothesis_id: str,
    parent_id: str | None = None,
    generation_index: int = 0,
    max_candidates: int = 1,
    supporting_refs: list[str] | None = None,
    contradicting_refs: list[str] | None = None,
    gap_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Wrap a validated Hypothesis dump as an NMD candidate. Not a discovery claim."""
    body = {
        "kind": "nmd_hypothesis_candidate",
        "hypothesis_id": hypothesis_id,
        "statement": record.get("hypothesis"),
        "motivation": record.get("motivation"),
        "proposed_mechanism": record.get("proposed_method"),
        "assumptions": list(record.get("assumptions") or []),
        "mathematical_formulation": record.get("equation"),
        "testable_predictions": list(record.get("predictions") or []),
        "required_evaluation": list(record.get("predictions") or []),
        "failure_conditions": list(record.get("failure_conditions") or []),
        "known_limitations": [
            "Generated hypothesis is not a discovery.",
            "Model explanation is not proof.",
            "A plausible equation is not a validated derivation.",
            "Novelty is not established by generation alone.",
        ],
        "supporting_evidence_references": supporting_refs or list(record.get("evidence_references") or []),
        "contradicting_evidence_references": list(contradicting_refs or []),
        "gap_ids": list(gap_ids or []),
        "confidence_rationale": "Scripted or model-proposed only; confidence is not calibrated.",
        "uncertainty_rationale": "Evidence references support motivation only after separate checks.",
        "parent_id": parent_id,
        "generation": {"index": generation_index, "max_candidates": max_candidates},
        "record": record,
        "discovery_claim": False,
        "novelty_claim": False,
    }
    body["fingerprint"] = canonical_fingerprint({key: value for key, value in body.items() if key != "fingerprint"})
    return body


def assess_hypothesis_set(
    candidates: list[dict[str, Any]],
    *,
    rejected: list[dict[str, Any]] | None = None,
    empty_reason: str | None = None,
) -> dict[str, Any]:
    """Summarise diversity and allow an explicit empty set."""
    rejected = list(rejected or [])
    statements = [str(item.get("statement") or "") for item in candidates]
    mechanisms = [str(item.get("proposed_mechanism") or "") for item in candidates]
    distinct_statements = len({_norm(item) for item in statements if item})
    distinct_mechanisms = len({_norm(item) for item in mechanisms if item})
    superficial = (
        len(candidates) > 1
        and distinct_mechanisms < 2
        and distinct_statements >= 1
        and _token_overlap(statements) > 0.8
    )
    return {
        "kind": "nmd_hypothesis_set",
        "candidates": candidates,
        "rejected": rejected,
        "count": len(candidates),
        "empty": not candidates,
        "empty_reason": empty_reason if not candidates else None,
        "diversity": {
            "distinct_statements": distinct_statements,
            "distinct_mechanisms": distinct_mechanisms,
            "superficially_similar": superficial,
            "note": "Distinctness uses normalised statement/mechanism text; not a scientific originality score.",
        },
        "discovery_claim": False,
    }


def empty_hypothesis_set(reason: str) -> dict[str, Any]:
    return assess_hypothesis_set([], empty_reason=reason)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _token_overlap(texts: list[str]) -> float:
    token_sets = [set(_norm(item).split()) for item in texts if _norm(item)]
    if len(token_sets) < 2:
        return 0.0
    first, second = token_sets[0], token_sets[1]
    if not first or not second:
        return 0.0
    return len(first & second) / max(len(first | second), 1)
