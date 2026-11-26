"""First-class negative / inconclusive / insufficient chat paths ."""

from __future__ import annotations

from typing import Any, Mapping

from contracts.enums import CLAIM_SUPPORT_STATUSES
from verification.honesty import FIRST_CLASS_NONPOSITIVE

# Canonical chat outcome paths — all first-class; none are treated as soft failures.
OUTCOME_PATHS = (
    "supported",
    "partially_supported",
    "contradicted",
    "inconclusive",
    "insufficient_evidence",
    "not_experimentally_tested",
    "not_independently_verified",
    "negative",
    "stopped",
    "not_evaluated",
)


def first_class_outcome_paths() -> dict[str, Any]:
    """Catalog of chat-visible outcome paths (positive and negative equally first-class)."""
    return {
        "kind": "chat_outcome_paths_v1",
        "paths": list(OUTCOME_PATHS),
        "nonpositive_first_class": sorted(FIRST_CLASS_NONPOSITIVE),
        "claim_support_statuses": list(CLAIM_SUPPORT_STATUSES),
        "note": (
            "Negative, inconclusive, and insufficient outcomes are first-class chat "
            "summaries — not secondary footnotes under a forced positive frame."
        ),
    }


def normalize_outcome_path(
    status: str | None,
    *,
    disposition: str | None = None,
) -> str:
    """Map free-form status/disposition onto a first-class outcome path."""
    raw = (status or disposition or "").strip().lower()
    aliases = {
        "refuted": "contradicted",
        "unsupported": "insufficient_evidence",
        "failed": "negative",
        "reject": "contradicted",
        "revise": "partially_supported",
        "continue": "insufficient_evidence",
        "supported_within_scope": "not_independently_verified",
        "promising_but_unvalidated": "not_independently_verified",
        "conflicting": "inconclusive",
        "blocked": "not_evaluated",
        "incomplete": "insufficient_evidence",
        "open": "insufficient_evidence",
        "partial": "partially_supported",
    }
    mapped = aliases.get(raw, raw)
    if mapped in OUTCOME_PATHS:
        return mapped
    if mapped in CLAIM_SUPPORT_STATUSES:
        return mapped
    if not mapped:
        return "not_evaluated"
    return "inconclusive"


def chat_honesty_summary(
    *,
    support_status: str | None = None,
    disposition: str | None = None,
    independence: Mapping[str, Any] | None = None,
    discovery_allowed: bool = False,
    question: str | None = None,
) -> dict[str, Any]:
    """Build a chat-facing summary that elevates non-positive outcomes."""
    path = normalize_outcome_path(support_status, disposition=disposition)
    nonpositive = path in FIRST_CLASS_NONPOSITIVE or path in {
        "negative",
        "stopped",
        "not_evaluated",
    }
    independence = dict(independence or {})
    classification = str(independence.get("classification") or "unknown_independence")
    scientific = bool(independence.get("is_independent_scientific_verification"))

    headlines = {
        "supported": "Checks support the claim within recorded scope — still not independent verification.",
        "partially_supported": "Some evidence supports the claim; gaps and caveats remain first-class.",
        "contradicted": "Evidence contradicts the claim within recorded scope.",
        "inconclusive": "Outcome is inconclusive — competing signals or incomplete checks.",
        "insufficient_evidence": "Evidence is insufficient for a research conclusion.",
        "not_experimentally_tested": "Not experimentally tested in this run.",
        "not_independently_verified": "Not independently verified — same-model or local checks are not IV.",
        "negative": "Negative result: the investigation did not support the claim.",
        "stopped": "Run stopped before a research conclusion was reached.",
        "not_evaluated": "Not evaluated as a research conclusion.",
    }
    headline = headlines.get(path, headlines["inconclusive"])

    lines = [headline]
    if question:
        lines.insert(0, f"Regarding: {question.strip()[:240]}")
    if scientific:
        # Should never happen under honesty gates; surface as a hard refusal in chat.
        lines.append(
            "Independence mislabel detected: scientific independent verification was claimed incorrectly."
        )
    else:
        lines.append(
            f"Independence class: {classification}. Same-model critique is not independent verification."
        )
    if not discovery_allowed:
        lines.append("No discovery or breakthrough is advertised.")
    if nonpositive:
        lines.append(
            "This non-positive outcome is a first-class result, not a failed attempt to force a positive claim."
        )

    return {
        "kind": "chat_honesty_summary_v1",
        "outcome_path": path,
        "nonpositive": nonpositive,
        "first_class": True,
        "headline": headline,
        "lines": lines,
        "chat_text": " ".join(lines),
        "discovery_allowed": bool(discovery_allowed),
        "independence_classification": classification,
        "is_independent_scientific_verification": False,
        "support_status": support_status,
        "disposition": disposition,
    }
