"""Compact model context: brief + evidence refs + summaries ().

Never dump full conversation/history corpora into a prompt. Full evidence stays
in artifacts; prompts carry ids/digests and short summaries only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvidenceRef:
    evidence_id: str
    digest: str | None = None
    summary: str | None = None
    kind: str | None = None


@dataclass(frozen=True)
class AssembledContext:
    task_brief: str
    evidence_refs: list[EvidenceRef] = field(default_factory=list)
    summaries: list[str] = field(default_factory=list)
    cost_mode: str | None = None
    omitted_full_history: bool = True
    truncated: bool = False

    def as_prompt_payload(self, *, enforce_budget: bool = True) -> dict[str, Any]:
        """Structured payload suitable for model invoke — no full document bodies."""
        payload = {
            "task_brief": self.task_brief,
            "evidence_references": [
                {
                    "evidence_id": item.evidence_id,
                    "digest": item.digest,
                    "summary": item.summary,
                    "kind": item.kind,
                }
                for item in self.evidence_refs
            ],
            "summaries": list(self.summaries),
            "cost_mode": self.cost_mode,
            "context_policy": {
                "omitted_full_history": self.omitted_full_history,
                "truncated": self.truncated,
                "note": "Full evidence remains in workspace artifacts; prompts carry references only.",
            },
        }
        if enforce_budget:
            from efficiency.prompt_budget import enforce_prompt_budget

            return enforce_prompt_budget(payload, cost_mode=self.cost_mode)
        return payload


def assemble_context(
    *,
    question: str,
    objective: str | None = None,
    stage: str | None = None,
    evidence: list[dict[str, Any]] | None = None,
    summaries: list[str] | None = None,
    cost_mode: str | None = None,
    max_evidence_refs: int | None = None,
    max_summary_chars: int | None = None,
    history: list[Any] | None = None,
    enforce_budget: bool = True,
) -> AssembledContext:
    """Build a compact context. ``history`` is intentionally ignored (never dumped)."""
    _ = history  # historical note/77: never dump full history every call.
    from efficiency.prompt_budget import resolve_prompt_budget

    budget = resolve_prompt_budget(cost_mode) if enforce_budget else None
    ref_cap = max_evidence_refs if max_evidence_refs is not None else (budget.max_evidence_refs if budget else 8)
    summary_cap = max_summary_chars if max_summary_chars is not None else (budget.max_summary_chars if budget else 240)
    brief_cap = budget.max_brief_chars if budget else 2000

    brief_parts = [question.strip()]
    if objective and objective.strip():
        brief_parts.append(f"Objective: {objective.strip()}")
    if stage:
        brief_parts.append(f"Stage: {stage}")
    if cost_mode:
        brief_parts.append(f"Cost mode: {cost_mode}")
    task_brief = " | ".join(brief_parts)[:brief_cap]

    refs: list[EvidenceRef] = []
    truncated = False
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        evidence_id = (
            item.get("evidence_id")
            or item.get("id")
            or item.get("artifact_id")
            or item.get("fingerprint")
            or item.get("tool")
        )
        if not isinstance(evidence_id, str) or not evidence_id.strip():
            continue
        digest = item.get("digest") if isinstance(item.get("digest"), str) else item.get("output_fingerprint")
        if not isinstance(digest, str):
            digest = None
        summary = item.get("summary") if isinstance(item.get("summary"), str) else None
        if summary is None and isinstance(item.get("error"), str):
            summary = item.get("error")
        if isinstance(summary, str):
            summary = summary.strip()[:summary_cap] or None
        refs.append(
            EvidenceRef(
                evidence_id=evidence_id.strip()[:120],
                digest=digest[:64] if digest else None,
                summary=summary,
                kind=item.get("tool") if isinstance(item.get("tool"), str) else item.get("kind") if isinstance(item.get("kind"), str) else None,
            )
        )
        if len(refs) >= ref_cap:
            truncated = len(evidence or []) > ref_cap
            break

    clean_summaries: list[str] = []
    summary_limit = budget.max_summaries if budget else ref_cap
    for line in summaries or []:
        if isinstance(line, str) and line.strip():
            clean_summaries.append(line.strip()[:summary_cap])
        if len(clean_summaries) >= summary_limit:
            truncated = True
            break

    return AssembledContext(
        task_brief=task_brief,
        evidence_refs=refs,
        summaries=clean_summaries,
        cost_mode=cost_mode,
        omitted_full_history=True,
        truncated=truncated,
    )
