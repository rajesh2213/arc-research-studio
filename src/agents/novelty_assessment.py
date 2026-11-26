"""FU-03 — Novelty assessment over searched sources (no novelty without human confirmation).

Absence from named sources is reported as absence, not novelty. A novelty label
requires a recorded human confirmation. Until that person exists, the outcome
stays ``not_independently_assessed``.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

ABSENCE = "absence_from_searched_sources"
CONTRADICTION = "contradicted_by_searched_sources"
INSUFFICIENT = "insufficient_search"
NOT_ASSESSED = "not_independently_assessed"


def assess_novelty(
    *,
    claim: str,
    searched_sources: list[dict[str, Any]] | None = None,
    contradictions: list[str] | None = None,
    human_confirmation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Scripted novelty assessment. Never invents independent novelty."""
    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("claim is required")
    sources = [item for item in (searched_sources or []) if isinstance(item, dict)]
    conflicts = [item for item in (contradictions or []) if isinstance(item, str) and item.strip()]
    confirmation = human_confirmation if isinstance(human_confirmation, dict) else None

    if not sources:
        outcome = INSUFFICIENT
        detail = "No searched sources were supplied; absence cannot be assessed."
    elif conflicts:
        outcome = CONTRADICTION
        detail = "Named sources contradict the claim; this is not novelty."
    else:
        matched = [
            item
            for item in sources
            if claim.strip().lower() in str(item.get("text") or item.get("title") or "").lower()
        ]
        if matched:
            outcome = CONTRADICTION
            detail = "Claim text appears in searched sources; treat as prior art, not novelty."
        else:
            outcome = ABSENCE
            detail = "Claim was not found in the named searched sources (absence only)."

    novelty_label = None
    independence = NOT_ASSESSED
    confirmation_record = None
    if confirmation is not None:
        person = confirmation.get("person")
        reason = confirmation.get("reason")
        if not (isinstance(person, str) and person.strip() and isinstance(reason, str) and reason.strip()):
            raise ValueError("human_confirmation requires person and reason")
        confirmation_record = {"person": person.strip(), "reason": reason.strip()}
        if outcome == ABSENCE:
            novelty_label = "novelty_confirmed_by_human"
            independence = "human_confirmed_absence"
        else:
            novelty_label = None
            independence = "human_reviewed_non_novel"

    body = {
        "kind": "arc.novelty_assessment",
        "claim": claim.strip(),
        "outcome": outcome,
        "detail": detail,
        "novelty_label": novelty_label,
        "independence": independence,
        "searched_source_count": len(sources),
        "contradiction_count": len(conflicts),
        "human_confirmation": confirmation_record,
    }
    body["fingerprint"] = canonical_fingerprint({k: v for k, v in body.items() if k != "fingerprint"})
    return body
