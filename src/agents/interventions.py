"""Natural-language intervention detection and explanations."""

from __future__ import annotations

import re
from typing import Any

from contracts.interventions import INTERVENTION_INTENTS, InterventionIntent

_HYPOTHESIS_RE = re.compile(
    r"(?:try\s+(?:a\s+)?different\s+hypothesis|revise\s+(?:the\s+)?hypothesis|new\s+hypothesis)\s*[:\-]?\s*(.*)$",
    re.IGNORECASE | re.DOTALL,
)
_PARAM_RE = re.compile(
    r"(?:change|set)\s+(?:the\s+)?parameter\s+(\w+)\s*(?:to|=)\s*(\S+)",
    re.IGNORECASE,
)
_FOCUS_RE = re.compile(r"focus\s+(?:on\s+)?(?:source|paper|doi|arxiv)\s*[:\-]?\s*(.+)$", re.IGNORECASE | re.DOTALL)
_EXPERIMENT_RE = re.compile(r"(?:request|run|please)\s+(?:an?\s+)?experiment", re.IGNORECASE)
_CHALLENGE_RE = re.compile(r"(?:challenge|disagree|contest)\s+(?:the\s+)?claim", re.IGNORECASE)
_BRANCH_RE = re.compile(r"(?:spawn|create|open)\s+(?:a\s+)?branch", re.IGNORECASE)
_CANCEL_RE = re.compile(r"(?:cancel|abort)\s+(?:the\s+)?(?:subtree|branch|this\s+line)", re.IGNORECASE)
_CLARIFY_RE = re.compile(r"(?:clarification|to\s+clarify|answering)\s*[:\-]", re.IGNORECASE)
_SKIP_STEP_RE = re.compile(r"skip\s+(?:the\s+)?(?:current\s+)?step(?:\s+(\S+))?", re.IGNORECASE)
_REPLACE_STEP_RE = re.compile(r"replace\s+(?:the\s+)?step", re.IGNORECASE)
_INSERT_STEP_RE = re.compile(r"insert\s+(?:a\s+)?step", re.IGNORECASE)
_RAISE_BUDGET_RE = re.compile(r"raise\s+(?:the\s+)?(?:experiment\s+)?budget(?:\s+by\s+(\d+))?", re.IGNORECASE)
_DOWNGRADE_L1_RE = re.compile(r"downgrade\s+(?:to\s+)?l1", re.IGNORECASE)


def detect_intervention(text: str) -> dict[str, Any] | None:
    """Return intent+payload when a mid-run follow-up matches a typed intervention."""
    raw = (text or "").strip()
    if not raw:
        return None

    match = _HYPOTHESIS_RE.search(raw)
    if match:
        hypothesis = (match.group(1) or "").strip() or raw
        return {
            "intent": "revise_hypothesis",
            "note": raw[:500],
            "payload": {"hypothesis": hypothesis[:2000]},
        }

    match = _PARAM_RE.search(raw)
    if match:
        return {
            "intent": "change_parameter",
            "note": raw[:500],
            "payload": {"parameter": match.group(1), "value": match.group(2)},
        }

    match = _FOCUS_RE.search(raw)
    if match:
        return {
            "intent": "focus_source",
            "note": raw[:500],
            "payload": {"source": match.group(1).strip()[:2000]},
        }

    lowered = raw.lower()
    if "different hypothesis" in lowered or "revise hypothesis" in lowered:
        return {"intent": "revise_hypothesis", "note": raw[:500], "payload": {"hypothesis": raw[:2000]}}
    if _EXPERIMENT_RE.search(raw):
        return {"intent": "request_experiment", "note": raw[:500], "payload": {}}
    if _CHALLENGE_RE.search(raw):
        return {"intent": "challenge_claim", "note": raw[:500], "payload": {}}
    if _BRANCH_RE.search(raw):
        return {"intent": "spawn_branch", "note": raw[:500], "payload": {}}
    if _CANCEL_RE.search(raw):
        return {"intent": "cancel_subtree", "note": raw[:500], "payload": {}}
    if _CLARIFY_RE.search(raw) or lowered.startswith("clarification:"):
        return {"intent": "answer_clarification", "note": raw[:500], "payload": {"answer": raw[:2000]}}
    match = _SKIP_STEP_RE.search(raw)
    if match:
        payload: dict[str, Any] = {}
        if match.group(1):
            payload["step_id"] = match.group(1)
        return {"intent": "skip_step", "note": raw[:500], "payload": payload}
    if _REPLACE_STEP_RE.search(raw):
        return {"intent": "replace_step", "note": raw[:500], "payload": {}}
    if _INSERT_STEP_RE.search(raw):
        return {"intent": "insert_step", "note": raw[:500], "payload": {}}
    match = _RAISE_BUDGET_RE.search(raw)
    if match:
        amount = int(match.group(1)) if match.group(1) else 1
        return {"intent": "raise_budget", "note": raw[:500], "payload": {"amount": amount}}
    if _DOWNGRADE_L1_RE.search(raw):
        return {"intent": "downgrade_to_l1", "note": raw[:500], "payload": {}}
    return None


def explain_intervention(result: dict[str, Any]) -> str:
    """Plain-language reply after an intervention is applied."""
    intervention = result.get("intervention") or {}
    intent = intervention.get("intent") or "intervention"
    explanation = intervention.get("explanation") or "Intervention recorded."
    preserved = intervention.get("preserved_stages") or []
    invalidated = intervention.get("invalidated_stages") or []
    branch_id = intervention.get("branch_id")
    lines = [
        f"I applied a {intent} intervention at a safe lineage checkpoint.",
        explanation,
    ]
    if preserved:
        lines.append(f"Reused valid upstream stages: {', '.join(preserved)}.")
    if invalidated:
        lines.append(f"Invalidated only dependent stages: {', '.join(invalidated)}.")
    if branch_id:
        lines.append(f"Continuing on branch `{branch_id}` (parent lineage retained).")
    lines.append(
        "Prior results that remain valid were not discarded. "
        "This does not invent new experimental outcomes or discovery claims."
    )
    return " ".join(lines)


def parse_intent(value: str) -> InterventionIntent:
    if value not in INTERVENTION_INTENTS:
        raise ValueError(f"unknown intervention intent: {value}")
    return value  # type: ignore[return-value]
