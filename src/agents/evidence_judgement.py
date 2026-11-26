"""Model judgement of what retrieved passages establish, checked against the passages themselves.

The model labels each required evidence item and quotes the passages it relies
on. Nothing it says is kept unless the code can verify it: a quote must appear
in a retrieved chunk, a conflict needs verified quotes from two different
papers on opposite sides, and a requirement counts as answered only with a
verified supporting quote. A failed check lowers the status; it never raises
it. Similarity, quotation, and the model's label do not establish that a
claim is true.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from retrieval.keyword_search import tokenize

JUDGEMENT_BASIS = "verified_judgement"
LEXICAL_BASIS = "lexical_overlap"
_MIN_QUOTE_CHARS = 15
_MAX_QUERY_CHARS = 300
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "does", "did", "what", "which", "how", "why", "with", "are", "was", "were",
        "from", "that", "this", "into", "than", "then", "its", "their", "there", "about", "any", "has",
        "have", "can", "not", "use", "used", "using", "between", "under", "over", "per",
    }
)

RequirementStatus = Literal["answered", "partial", "not_answered", "conflicting", "inconclusive", "missing"]
ActionKind = Literal["retrieve", "reformulate", "investigate_contradiction", "inspect_source", "request_input"]
EXECUTABLE_ACTIONS = frozenset({"retrieve", "reformulate", "investigate_contradiction", "inspect_source"})


class QuotedEvidence(BaseModel):
    """One passage the model relies on, with the exact words it relies on."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    quote: str
    stance: Literal["supports", "partially_supports", "does_not_answer", "contradicts"]


class RequirementFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    requirement: str
    status: RequirementStatus
    evidence: list[QuotedEvidence] = Field(default_factory=list)
    established: str = ""
    missing_information: list[str] = Field(default_factory=list)


class ProposedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: ActionKind
    requirement: str
    query: str | None = None
    paper_id: str | None = None
    rationale: str


class EvidenceJudgement(BaseModel):
    """Model output. It is a proposal until ``verify_judgement`` checks it."""

    model_config = ConfigDict(extra="forbid")

    findings: list[RequirementFinding]
    next_actions: list[ProposedAction] = Field(default_factory=list)


def judgement_context(
    *,
    instructions: str,
    question: str,
    plan: dict[str, Any],
    chunks: list[dict[str, Any]],
    inspected: list[dict[str, Any]],
    searched: list[dict[str, Any]],
) -> dict[str, Any]:
    """Everything the judge may use. Passages keep their ids so quotes can be checked."""
    return {
        "instructions": instructions,
        "question": question,
        "subquestions": list(plan.get("subquestions") or []),
        "required_evidence": list(plan.get("required_evidence") or []),
        "passages": [
            {
                key: chunk.get(key)
                for key in ("chunk_id", "paper_id", "paper_title", "section", "text", "query")
                if chunk.get(key) is not None
            }
            for chunk in chunks
        ],
        "inspected_sources": inspected,
        "searched": searched,
    }


def verify_judgement(
    raw: Any,
    *,
    requirements: list[str],
    chunks: list[dict[str, Any]],
    prior_queries: list[str],
    inspected_papers: list[str],
    max_actions: int,
) -> dict[str, Any]:
    """Keep only what the passages bear out. Raises ``ValueError`` for malformed output."""
    judgement = EvidenceJudgement.model_validate(raw)
    by_chunk = {chunk["chunk_id"]: chunk for chunk in chunks if isinstance(chunk.get("chunk_id"), str)}
    supplied = {_key(item.requirement): item for item in judgement.findings}
    findings = [_verify_finding(requirement, supplied.get(_key(requirement)), by_chunk) for requirement in requirements]
    open_status = {_key(item["requirement"]): item["status"] for item in findings if item["status"] != "answered"}
    papers = list(dict.fromkeys(chunk["paper_id"] for chunk in by_chunk.values() if isinstance(chunk.get("paper_id"), str)))
    actions, proposed, rejected = _verify_actions(
        judgement.next_actions,
        open_status,
        requirements,
        papers,
        prior_queries,
        inspected_papers,
        max_actions,
    )
    return {
        "basis": JUDGEMENT_BASIS,
        "findings": findings,
        "actions": actions,
        "proposed": proposed,
        "rejected": rejected,
    }


def judged_assessment(verified: dict[str, Any], *, rounds_completed: int) -> dict[str, Any]:
    """The coverage shape the graph routes on. Only verified answers count as covered."""
    covered = [
        {"requirement": item["requirement"], "chunk_ids": list(item["supporting_references"])}
        for item in verified["findings"]
        if item["status"] == "answered"
    ]
    missing = [item["requirement"] for item in verified["findings"] if item["status"] != "answered"]
    return {
        "sufficient": bool(verified["findings"]) and not missing,
        "covered": covered,
        "missing": missing,
        "rounds_completed": rounds_completed,
        "basis": JUDGEMENT_BASIS,
    }


def query_key(text: Any) -> frozenset[str]:
    """Content words with simple plural folding; equal keys mean equivalent queries."""
    if not isinstance(text, str):
        return frozenset()
    words = set()
    for token in tokenize(text):
        if len(token) < 3 or token in _STOPWORDS:
            continue
        words.add(_singular(token))
    return frozenset(words)


def _singular(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _verify_finding(requirement: str, finding: RequirementFinding | None, by_chunk: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "requirement": requirement,
        "status": "inconclusive",
        "claimed_status": None,
        "supporting_references": [],
        "contradicting_references": [],
        "relevant_references": [],
        "quotes": [],
        "established": "",
        "missing_information": [],
        "notes": [],
    }
    if finding is None:
        record["notes"].append("The judge did not assess this requirement.")
        return record
    record["claimed_status"] = finding.status
    record["established"] = finding.established.strip()
    record["missing_information"] = [text.strip() for text in finding.missing_information if text.strip()]
    sides: dict[str, list[dict[str, Any]]] = {"supports": [], "partially_supports": [], "does_not_answer": [], "contradicts": []}
    for item in finding.evidence:
        chunk = by_chunk.get(item.chunk_id)
        if chunk is None:
            record["notes"].append(f"Quote cites {item.chunk_id}, which was not retrieved; it was dropped.")
            continue
        if not _quoted(item.quote, chunk.get("text")):
            record["notes"].append(f"Quote attributed to {item.chunk_id} does not appear in it; it was dropped.")
            continue
        quote = {"chunk_id": item.chunk_id, "paper_id": chunk.get("paper_id"), "quote": item.quote.strip(), "stance": item.stance}
        sides[item.stance].append(quote)
        record["quotes"].append(quote)
    support = sides["supports"] + sides["partially_supports"]
    against = sides["contradicts"]
    support_papers = {quote["paper_id"] for quote in support}
    conflict = any(quote["paper_id"] not in support_papers for quote in against) and bool(support)
    if conflict:
        derived = "conflicting"
    elif sides["supports"]:
        derived = "answered"
    elif support:
        derived = "partial"
    elif sides["does_not_answer"]:
        derived = "not_answered"
    else:
        derived = "inconclusive"
    claimed = finding.status
    if derived == "conflicting":
        status = "conflicting"
    elif claimed == "answered":
        status = derived
    elif claimed == "partial":
        status = "partial" if derived in ("answered", "partial") else derived
    elif claimed == "conflicting":
        status = "inconclusive"
        record["notes"].append("A conflict needs verified quotes on both sides from different papers.")
    else:
        status = claimed
    if claimed in ("answered", "partial") and status not in ("answered", "partial"):
        record["notes"].append(f"The judge said {claimed}, but no verified quote supports it.")
    record["status"] = status
    record["supporting_references"] = _unique(quote["chunk_id"] for quote in support) if status in ("answered", "partial", "conflicting") else []
    record["contradicting_references"] = _unique(quote["chunk_id"] for quote in against) if status == "conflicting" else []
    record["relevant_references"] = _unique(quote["chunk_id"] for quote in record["quotes"])
    return record


def _verify_actions(
    raw: list[ProposedAction],
    open_status: dict[str, str],
    requirements: list[str],
    papers: list[str],
    prior_queries: list[str],
    inspected_papers: list[str],
    max_actions: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    seen = {query_key(query) for query in prior_queries}
    seen.discard(frozenset())
    inspected = set(inspected_papers)
    names = {_key(text): text for text in requirements}
    actions: list[dict[str, Any]] = []
    proposed: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    def reject(item: ProposedAction, reason: str) -> None:
        rejected.append({"action": item.action, "requirement": item.requirement, "query": item.query, "paper_id": item.paper_id, "reason": reason})

    for item in raw:
        target = _key(item.requirement)
        if target not in names:
            reject(item, "unknown_requirement")
            continue
        if target not in open_status:
            reject(item, "requirement_already_answered")
            continue
        record = {
            "action": item.action,
            "requirement": names[target],
            "rationale": item.rationale.strip(),
        }
        if item.action == "request_input":
            proposed.append(record)
            continue
        if len(actions) >= max_actions:
            reject(item, "action_limit")
            continue
        if item.action == "inspect_source":
            paper = (item.paper_id or "").strip()
            if paper not in papers:
                reject(item, "source_not_retrieved")
                continue
            if paper in inspected:
                reject(item, "source_already_inspected")
                continue
            inspected.add(paper)
            actions.append({**record, "paper_id": paper})
            continue
        query = " ".join((item.query or "").split())
        key = query_key(query)
        if not key or len(query) > _MAX_QUERY_CHARS:
            reject(item, "unusable_query")
            continue
        if key in seen:
            reject(item, "equivalent_query_already_run")
            continue
        if item.action == "investigate_contradiction" and open_status[target] != "conflicting":
            reject(item, "no_verified_conflict")
            continue
        seen.add(key)
        actions.append({**record, "query": query})
    return actions, proposed, rejected


def _quoted(quote: str, text: Any) -> bool:
    folded = _fold(quote)
    return len(folded) >= _MIN_QUOTE_CHARS and isinstance(text, str) and folded in _fold(text)


def _fold(text: str) -> str:
    return " ".join(re.sub(r"[\u2018\u2019]", "'", text).casefold().split())


def _key(value: Any) -> str:
    return value.strip().casefold() if isinstance(value, str) else ""


def _unique(values: Any) -> list[str]:
    return list(dict.fromkeys(values))
