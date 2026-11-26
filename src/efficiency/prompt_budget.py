"""Prompt-size budgets by cost mode ().

Keeps model context compact: briefs, evidence refs, and summaries are capped.
Full evidence stays in artifacts — never deleted to save tokens.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from efficiency.cost_policy import normalize_cost_mode


@dataclass(frozen=True)
class PromptBudget:
    cost_mode: str
    max_brief_chars: int
    max_evidence_refs: int
    max_summary_chars: int
    max_summaries: int
    max_total_chars: int
    note: str

    def record(self) -> dict[str, Any]:
        return asdict(self)


_BUDGETS: dict[str, PromptBudget] = {
    "economical": PromptBudget(
        cost_mode="economical",
        max_brief_chars=800,
        max_evidence_refs=4,
        max_summary_chars=160,
        max_summaries=4,
        max_total_chars=2400,
        note="Thin prompts; prefer tools over chat.",
    ),
    "balanced": PromptBudget(
        cost_mode="balanced",
        max_brief_chars=1600,
        max_evidence_refs=8,
        max_summary_chars=240,
        max_summaries=8,
        max_total_chars=4800,
        note="Default compact context.",
    ),
    "high_rigor": PromptBudget(
        cost_mode="high_rigor",
        max_brief_chars=2400,
        max_evidence_refs=16,
        max_summary_chars=320,
        max_summaries=12,
        max_total_chars=9600,
        note="Deeper refs still reference artifacts — no full corpora.",
    ),
}


def resolve_prompt_budget(cost_mode: str | None = None) -> PromptBudget:
    mode = normalize_cost_mode(cost_mode)
    return _BUDGETS[mode]


def estimate_prompt_chars(payload: dict[str, Any] | None) -> int:
    """Rough character estimate for an assembled prompt payload."""
    if not isinstance(payload, dict):
        return 0
    total = len(str(payload.get("task_brief") or ""))
    for item in payload.get("evidence_references") or []:
        if isinstance(item, dict):
            total += len(str(item.get("evidence_id") or ""))
            total += len(str(item.get("digest") or ""))
            total += len(str(item.get("summary") or ""))
        else:
            total += len(str(item))
    for line in payload.get("summaries") or []:
        total += len(str(line))
    return total


def enforce_prompt_budget(
    payload: dict[str, Any],
    *,
    cost_mode: str | None = None,
) -> dict[str, Any]:
    """Trim an assembled prompt payload to the cost-mode budget.

    Returns a copy with ``budget`` metadata; never invents science.
    """
    budget = resolve_prompt_budget(cost_mode or (payload.get("cost_mode") if isinstance(payload, dict) else None))
    body = dict(payload or {})
    truncated_fields: list[str] = []

    brief = str(body.get("task_brief") or "")
    if len(brief) > budget.max_brief_chars:
        body["task_brief"] = brief[: budget.max_brief_chars]
        truncated_fields.append("task_brief")

    refs = list(body.get("evidence_references") or [])
    if len(refs) > budget.max_evidence_refs:
        refs = refs[: budget.max_evidence_refs]
        truncated_fields.append("evidence_references")
    cleaned_refs: list[dict[str, Any]] = []
    for item in refs:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        summary = row.get("summary")
        if isinstance(summary, str) and len(summary) > budget.max_summary_chars:
            row["summary"] = summary[: budget.max_summary_chars]
            truncated_fields.append("evidence_summary")
        cleaned_refs.append(row)
    body["evidence_references"] = cleaned_refs

    summaries = [str(line)[: budget.max_summary_chars] for line in (body.get("summaries") or []) if str(line).strip()]
    if len(summaries) > budget.max_summaries:
        summaries = summaries[: budget.max_summaries]
        truncated_fields.append("summaries")
    body["summaries"] = summaries

                                                                        
    while estimate_prompt_chars(body) > budget.max_total_chars and body.get("summaries"):
        body["summaries"] = list(body["summaries"])[:-1]
        truncated_fields.append("summaries_total_cap")
    while estimate_prompt_chars(body) > budget.max_total_chars and body.get("evidence_references"):
        body["evidence_references"] = list(body["evidence_references"])[:-1]
        truncated_fields.append("evidence_total_cap")

    chars = estimate_prompt_chars(body)
    ok = chars <= budget.max_total_chars and len(body.get("evidence_references") or []) <= budget.max_evidence_refs
    body["budget"] = {
        **budget.record(),
        "estimated_chars": chars,
        "truncated_fields": sorted(set(truncated_fields)),
        "within_budget": ok,
    }
    policy = body.get("context_policy") if isinstance(body.get("context_policy"), dict) else {}
    body["context_policy"] = {
        **policy,
        "prompt_budget_enforced": True,
        "truncated": bool(policy.get("truncated")) or bool(truncated_fields),
    }
    return body
