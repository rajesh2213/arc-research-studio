"""Natural-language chat → ResearchProblem + plain-language plan . Deterministic formalisation helpers — no model call required for the workspace
reply that explains what ARC will do next. Live experiments are never claimed."""

from __future__ import annotations

import re
from typing import Any

from agents.research_intake import (
    GapPayload,
    GapSourceReference,
    IdeaPayload,
    ResearchProblem,
    entry_mode_abstentions,
    problem_formalisation,
    resolve_entry_mode,
    with_resolved_entry_mode,
)

_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
_ARXIV_RE = re.compile(
    r"(?:arxiv\s*[:#]?\s*)?((?:\d{4}\.\d{4,5})(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7})",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s]+", re.IGNORECASE)
_GAP_HINTS = frozenset(
    {"gap", "limitation", "missing", "unsolved", "open problem", "prior art fails", "does not address"}
)


def interpret_chat_message(
    text: str,
    *,
    entry_mode: str | None = None,
    domain: str | None = None,
) -> dict[str, Any]:
    """Turn a chat utterance into a ResearchProblem plus explanation metadata."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("message text is required")

    sources: list[GapSourceReference] = []
    for match in _DOI_RE.finditer(raw):
        sources.append(GapSourceReference(kind="doi", value=match.group(0)))
    for match in _ARXIV_RE.finditer(raw):
        value = match.group(1)
        # Avoid treating years alone as arXiv ids.
        if "." in value or "/" in value:
            sources.append(GapSourceReference(kind="arxiv", value=value))
    for match in _URL_RE.finditer(raw):
        url = match.group(0).rstrip(").,;")
        if "doi.org" in url.lower():
            continue
        sources.append(GapSourceReference(kind="url", value=url))

    lowered = raw.lower()
    inferred_gap = any(hint in lowered for hint in _GAP_HINTS) or bool(sources)
    mode = entry_mode if entry_mode in {"idea", "gap", "hybrid"} else None
    if mode is None:
        mode = "gap" if inferred_gap and ("limitation" in lowered or bool(sources)) else "idea"

    idea = None
    gap = None
    if mode == "idea":
        idea = IdeaPayload()
    if mode == "gap":
        limitation = None
        for prefix in ("limitation:", "gap:", "claimed limitation:"):
            if prefix in lowered:
                idx = lowered.index(prefix)
                limitation = raw[idx + len(prefix) :].strip().split("\n", 1)[0][:2000]
                break
        if limitation is None:
            limitation = raw[:2000]
        gap = GapPayload(claimed_limitation=limitation, sources=sources)
    if mode == "hybrid":
        # Hybrid needs both idea content and gap content; chat v1 asks for clarification unless both are present.
        idea = IdeaPayload()
        gap = GapPayload(
            claimed_limitation=raw[:2000] if "limitation" in lowered else None,
            sources=sources,
        )

    problem = ResearchProblem(
        question=raw[:4000],
        entry_mode=mode,  # type: ignore[arg-type]
        domain=domain,
        investigation=["literature"],
        idea=idea,
        gap=gap,
    )
    problem = with_resolved_entry_mode(problem)
    formalisation = problem_formalisation(problem)
    abstentions = entry_mode_abstentions(problem)
    reply = explain_research_plan(problem, formalisation, abstentions)
    return {
        "problem": problem,
        "formalisation": formalisation,
        "abstentions": abstentions,
        "reply": reply,
        "can_start_run": not abstentions,
        "entry_mode": resolve_entry_mode(problem),
    }


def explain_research_plan(
    problem: ResearchProblem,
    formalisation: dict[str, Any],
    abstentions: list[dict[str, str]],
) -> str:
    """Plain-language explanation of what ARC will do — no agent jargon required."""
    mode = formalisation.get("entry_mode") or resolve_entry_mode(problem)
    if abstentions:
        reasons = "; ".join(item.get("message") or item.get("code") or "more detail needed" for item in abstentions[:3])
        return (
            f"I need a bit more information before starting ({reasons}). "
            "You can answer in plain language — for example, name a claimed limitation "
            "and a DOI/arXiv id for gap-driven work, or restate the idea you want investigated."
        )

    if mode == "gap":
        lead = (
            "I'll treat this as gap-driven research: start from the limitation you described, "
            "search the literature sources this workspace has enabled, and check whether related "
            "work already addresses it."
        )
    elif mode == "hybrid":
        lead = (
            "I'll treat this as hybrid research: formalise your idea and the claimed gap, "
            "then run the same investigation spine for both."
        )
    else:
        lead = (
            "I'll treat this as idea-driven research: formalise your question into a research "
            "problem, gather evidence from the configured corpus and any granted scholarly "
            "connectors, then synthesise claims."
        )

    steps = (
        " Plan in plain terms: (1) record your question and assumptions, "
        "(2) search named literature sources, (3) synthesise what is supported vs unresolved, "
        "(4) write an honest report. "
        "I will not claim a discovery, invent novelty, or run live experiments unless you "
        "explicitly grant those capabilities later. Empty search results mean absence from "
        "named sources — not proof that nothing exists elsewhere."
    )
    domain = formalisation.get("domain") or problem.domain
    domain_note = f" Domain noted as {domain}." if domain else ""
    return lead + steps + domain_note


def chat_run_outcome_summary(
    *,
    support_status: str | None = None,
    disposition: str | None = None,
    independence: dict[str, Any] | None = None,
    discovery_allowed: bool = False,
    question: str | None = None,
) -> dict[str, Any]:
    """First-class chat summary for negative/inconclusive/insufficient outcomes ."""
    from verification.chat_summary import chat_honesty_summary

    return chat_honesty_summary(
        support_status=support_status,
        disposition=disposition,
        independence=independence,
        discovery_allowed=discovery_allowed,
        question=question,
    )
