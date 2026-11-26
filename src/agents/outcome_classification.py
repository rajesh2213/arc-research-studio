"""Evidence-gated research outcome classification (WF-06).

Classification uses only recorded evidence, checks, prior-art findings and
reviewer records. An LLM label is never proof of its own class. Scripted
engineering fixtures are marked ``assessment: scripted`` and are not discovery
claims.
"""

from __future__ import annotations

from typing import Any, Literal

OutcomeClass = Literal[
    "established_knowledge",
    "rediscovery",
    "potential_improvement",
    "potentially_novel",
    "unsupported",
    "contradiction",
    "inconclusive",
    "blocked",
    "capability_unavailable",
]

OUTCOME_CLASSES: tuple[OutcomeClass, ...] = (
    "established_knowledge",
    "rediscovery",
    "potential_improvement",
    "potentially_novel",
    "unsupported",
    "contradiction",
    "inconclusive",
    "blocked",
    "capability_unavailable",
)

_NOVELTY_NOTE = (
    "not independently assessed — no recorded human confirmation (FU-03); "
    "absence from named sources is not proof of novelty"
)


def classify_research_outcome(
    *,
    evidence: list[dict[str, Any]] | None = None,
    checks: list[dict[str, Any]] | None = None,
    prior_art: dict[str, Any] | None = None,
    reviewers: list[dict[str, Any]] | None = None,
    supporting: list[dict[str, Any]] | None = None,
    contradicting: list[dict[str, Any]] | None = None,
    stop_reason: str | None = None,
    lifecycle: str | None = None,
    capability_gap: dict[str, Any] | None = None,
    requested: OutcomeClass | None = None,
    scripted: bool = True,
) -> dict[str, Any]:
    """Return a gated outcome record. Missing required evidence downgrades the class."""
    evidence = [item for item in (evidence or []) if isinstance(item, dict)]
    checks = [item for item in (checks or []) if isinstance(item, dict)]
    supporting = [item for item in (supporting or []) if isinstance(item, dict)]
    contradicting = [item for item in (contradicting or []) if isinstance(item, dict)]
    reviewers = [item for item in (reviewers or []) if isinstance(item, dict)]
    prior_art = prior_art if isinstance(prior_art, dict) else {}
    capability_gap = capability_gap if isinstance(capability_gap, dict) else None

    if capability_gap is not None:
        return _record(
            "capability_unavailable",
            reason="A required capability was unavailable.",
            supporting=supporting,
            contradicting=contradicting,
            required_met=True,
            missing=[],
            prior_art=prior_art,
            scripted=scripted,
            extras={"capability_gap": capability_gap},
        )

    if stop_reason in {"cancelled", "budget_exhausted"} or lifecycle in {"paused", "interrupted", "running"}:
        return _record(
            "blocked",
            reason=f"The run stopped before classification ({stop_reason or lifecycle}).",
            supporting=supporting,
            contradicting=contradicting,
            required_met=False,
            missing=["terminal_research_record"],
            prior_art=prior_art,
            scripted=scripted,
        )

    if contradicting and _has_unresolved_contradiction(checks, contradicting):
        return _record(
            "contradiction",
            reason="Supporting and contradicting evidence both remain; the contradiction is not averaged away.",
            supporting=supporting,
            contradicting=contradicting,
            required_met=True,
            missing=[],
            prior_art=prior_art,
            scripted=scripted,
        )

    candidate = requested
    if candidate is None:
        candidate = _infer(checks=checks, evidence=evidence, prior_art=prior_art, supporting=supporting)

    missing = _missing_for(candidate, evidence=evidence, checks=checks, prior_art=prior_art, supporting=supporting)
    if missing:
        downgraded = _downgrade(candidate, missing)
        return _record(
            downgraded,
            reason=f"Requested or inferred class {candidate} lacked required evidence: {', '.join(missing)}.",
            supporting=supporting,
            contradicting=contradicting,
            required_met=False,
            missing=missing,
            prior_art=prior_art,
            scripted=scripted,
            extras={"rejected_class": candidate},
        )

    extras: dict[str, Any] = {}
    if candidate == "potentially_novel":
        extras["independent_assessment"] = _NOVELTY_NOTE
    return _record(
        candidate,
        reason=_reason_for(candidate, prior_art=prior_art, checks=checks),
        supporting=supporting,
        contradicting=contradicting,
        required_met=True,
        missing=[],
        prior_art=prior_art,
        scripted=scripted,
        extras=extras,
    )


def _infer(
    *,
    checks: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    prior_art: dict[str, Any],
    supporting: list[dict[str, Any]],
) -> OutcomeClass:
    if any(_status(item) == "blocked" for item in checks):
        return "blocked"
    if any(_status(item) == "failed" for item in checks) and any(_status(item) == "passed" for item in checks):
        return "contradiction"
    if any(_status(item) == "failed" for item in checks) and not supporting:
        return "unsupported"
    searched = _searched_sources(prior_art)
    known = prior_art.get("known") if isinstance(prior_art.get("known"), list) else []
    if searched and known and _checks_agree(checks):
        return "rediscovery"
    if searched and not known and _checks_agree(checks) and supporting:
        return "potentially_novel"
    if _improvement_signal(checks, prior_art) and searched:
        return "potential_improvement"
    if _established_threshold(checks, evidence, supporting):
        return "established_knowledge"
    if not evidence and not checks:
        return "inconclusive"
    return "inconclusive"


def _missing_for(
    outcome: OutcomeClass,
    *,
    evidence: list[dict[str, Any]],
    checks: list[dict[str, Any]],
    prior_art: dict[str, Any],
    supporting: list[dict[str, Any]],
) -> list[str]:
    missing: list[str] = []
    searched = _searched_sources(prior_art)
    if outcome in {"potentially_novel", "rediscovery", "potential_improvement", "established_knowledge"}:
        if not searched:
            missing.append("prior_art_search_record")
        if not supporting and outcome != "rediscovery":
            missing.append("supporting_evidence")
        if not checks and outcome == "established_knowledge":
            missing.append("documented_checks")
        if outcome == "established_knowledge" and not _established_threshold(checks, evidence, supporting):
            missing.append("documented_evidence_threshold")
        if outcome == "rediscovery" and not (isinstance(prior_art.get("known"), list) and prior_art.get("known")):
            missing.append("prior_art_known_match")
        if outcome == "potential_improvement" and not _improvement_signal(checks, prior_art):
            missing.append("baseline_comparison")
    if outcome == "unsupported" and supporting and not any(_status(item) == "failed" for item in checks):
        missing.append("negative_or_absent_support")
    if outcome == "contradiction":
        has_conflict = any(_status(item) in {"failed", "conflicted"} for item in checks) or bool(
            prior_art.get("contradicting") if isinstance(prior_art.get("contradicting"), list) else False
        )
        # Callers may pass contradicting evidence via the dedicated list checked upstream.
        if not has_conflict and not evidence:
            missing.append("contradicting_evidence")
    return missing


def _downgrade(outcome: OutcomeClass, missing: list[str]) -> OutcomeClass:
    if outcome == "capability_unavailable":
        return "capability_unavailable"
    if "prior_art_search_record" in missing and outcome in {"potentially_novel", "rediscovery", "potential_improvement"}:
        return "inconclusive"
    if outcome == "established_knowledge":
        return "inconclusive"
    if outcome == "unsupported" and "negative_or_absent_support" in missing:
        return "inconclusive"
    if outcome == "contradiction":
        return "inconclusive"
    return "inconclusive"


def _reason_for(outcome: OutcomeClass, *, prior_art: dict[str, Any], checks: list[dict[str, Any]]) -> str:
    if outcome == "established_knowledge":
        return "Documented checks and supporting evidence meet the recorded threshold within stated scope."
    if outcome == "rediscovery":
        return "Prior-art search found matching known material; the run rediscovered recorded knowledge."
    if outcome == "potential_improvement":
        return "Recorded comparison against a baseline shows a potential improvement within scope."
    if outcome == "potentially_novel":
        sources = ", ".join(_searched_sources(prior_art)) or "named sources"
        return f"No match in searched sources ({sources}). {_NOVELTY_NOTE}."
    if outcome == "unsupported":
        return "Claims lack supporting evidence or failed recorded checks."
    if outcome == "contradiction":
        return "Recorded evidence and checks disagree."
    if outcome == "blocked":
        return "A required check or stage did not run."
    if outcome == "capability_unavailable":
        return "A required capability was unavailable."
    return "Evidence is insufficient for a stronger class."


def _record(
    outcome: OutcomeClass,
    *,
    reason: str,
    supporting: list[dict[str, Any]],
    contradicting: list[dict[str, Any]],
    required_met: bool,
    missing: list[str],
    prior_art: dict[str, Any],
    scripted: bool,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "outcome": outcome,
        "reason": reason,
        "required_evidence_met": required_met,
        "missing_evidence": list(missing),
        "supporting_evidence": supporting,
        "contradicting_evidence": contradicting,
        "prior_art": {
            "searched_sources": _searched_sources(prior_art),
            "known": list(prior_art.get("known") or []) if isinstance(prior_art.get("known"), list) else [],
            "uncertain": list(prior_art.get("uncertain") or []) if isinstance(prior_art.get("uncertain"), list) else [],
        },
        "assessment": "scripted" if scripted else "recorded",
        "discovery_claim": False,
        "objective_achieved": False,
    }
    if extras:
        body.update(extras)
    return body


def _searched_sources(prior_art: dict[str, Any]) -> list[str]:
    raw = prior_art.get("searched_sources") or prior_art.get("sources_searched") or []
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw if isinstance(item, str) and item.strip()]


def _status(item: dict[str, Any]) -> str:
    value = item.get("status") or item.get("outcome") or item.get("support_status")
    return str(value) if value is not None else ""


def _checks_agree(checks: list[dict[str, Any]]) -> bool:
    statuses = {_status(item) for item in checks if _status(item)}
    return bool(statuses) and statuses <= {"passed", "supported_within_scope", "supported"}


def _established_threshold(
    checks: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    supporting: list[dict[str, Any]],
) -> bool:
    return _checks_agree(checks) and bool(evidence) and bool(supporting) and len(checks) >= 1


def _improvement_signal(checks: list[dict[str, Any]], prior_art: dict[str, Any]) -> bool:
    if prior_art.get("baseline_comparison") is True:
        return True
    return any(item.get("improves_baseline") is True for item in checks)


def _has_unresolved_contradiction(checks: list[dict[str, Any]], contradicting: list[dict[str, Any]]) -> bool:
    if contradicting and (
        any(_status(item) in {"passed", "supported_within_scope", "supported"} for item in checks) or not checks
    ):
        return True
    statuses = {_status(item) for item in checks}
    return "failed" in statuses and bool(statuses & {"passed", "supported_within_scope", "supported"})
