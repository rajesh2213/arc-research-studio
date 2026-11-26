"""ARI-02: evidence linking, roles, coverage and structured synthesis."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

EvidenceRole = Literal["supporting", "contradicting", "contextual"]


def link_evidence_to_plan(
    *,
    plan: dict[str, Any] | None,
    evidence: list[dict[str, Any]],
    metadata: list[dict[str, Any]] | None,
    queries_run: list[str] | None,
) -> dict[str, Any]:
    """Build evidence records linked to subquestions without inventing citations."""
    subquestions = []
    if isinstance(plan, dict):
        subquestions = [item for item in plan.get("subquestions") or [] if isinstance(item, dict)]
    queries = [item for item in (queries_run or []) if isinstance(item, str)]
    meta = [item for item in (metadata or []) if isinstance(item, dict)]
    records: list[dict[str, Any]] = []
    sources_searched: list[str] = []
    sources_failed: list[str] = []
    for index, envelope in enumerate(evidence):
        if not isinstance(envelope, dict):
            continue
        tool = str(envelope.get("tool") or envelope.get("name") or "unknown")
        ok = envelope.get("ok") is True
        query = _query_for(index, meta, queries)
        subquestion_id = _subquestion_for_query(query, subquestions, queries)
        refs = _references(envelope)
        if not ok:
            sources_failed.append(f"{tool}:{query or index}")
        for ref in refs:
            sources_searched.append(ref["source_id"])
            role = _role_for(envelope, ref)
            passage = ref.get("passage")
            fingerprint = None
            if isinstance(passage, str) and passage:
                fingerprint = hashlib.sha256(passage.encode("utf-8")).hexdigest()
            records.append(
                {
                    "evidence_id": f"ev-{len(records) + 1:04d}",
                    "source_id": ref["source_id"],
                    "source_location": ref.get("location"),
                    "passage": passage if ref.get("redistributable") else None,
                    "passage_omitted": not bool(ref.get("redistributable")),
                    "subquestion_id": subquestion_id,
                    "role": role,
                    "retrieval_method": tool,
                    "retrieval_timestamp": datetime.now(timezone.utc).isoformat(),
                    "provenance": {"query": query, "tool": tool, "ok": ok},
                    "content_fingerprint": fingerprint,
                    "verification_status": "retrieved_only",
                    "limitations": [
                        "Retrieved snippet is not verified full-document evidence.",
                        "Absence from this corpus is not proof that no prior art exists.",
                    ],
                }
            )
    coverage = _coverage(subquestions, records)
    return {
        "kind": "ari_evidence_bundle",
        "records": records,
        "sources_searched": sorted(set(sources_searched)),
        "sources_failed": sources_failed,
        "coverage": coverage,
        "notes": [
            "Unsuccessful searches are recorded as failures, not as proof of absence.",
            "Passage text is omitted unless redistribution was permitted on the stored record.",
        ],
    }


def build_research_synthesis(
    *,
    synthesis: dict[str, Any] | None,
    claims: list[dict[str, Any]] | None,
    evidence_bundle: dict[str, Any] | None,
    uncertainty: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate established-looking agreements from conflicts, unverified claims and unknowns."""
    synthesis = synthesis if isinstance(synthesis, dict) else {}
    claims = [item for item in (claims or []) if isinstance(item, dict)]
    agreements = [str(item) for item in synthesis.get("agreements") or [] if isinstance(item, str)]
    contradictions = [str(item) for item in synthesis.get("contradictions") or [] if isinstance(item, str)]
    limitations = [str(item) for item in synthesis.get("limitations") or [] if isinstance(item, str)]
    supported = [
        item
        for item in claims
        if item.get("support_status") in {"supported", "supported_within_scope"}
    ]
    conflicting = [
        item
        for item in claims
        if item.get("support_status") in {"conflicting", "contested", "refuted"}
    ]
    unverified = [
        item
        for item in claims
        if item.get("support_status") in {"insufficient", "unresolved", None}
    ]
    coverage = (evidence_bundle or {}).get("coverage") if isinstance(evidence_bundle, dict) else {}
    unresolved = list((coverage or {}).get("uncovered_subquestions") or [])
    return {
        "kind": "ari_research_synthesis",
        "established_findings": agreements,
        "claims_supported": [
            {"claim_id": item.get("claim_id"), "text": item.get("text"), "status": item.get("support_status")}
            for item in supported
        ],
        "claims_conflicting": [
            {"claim_id": item.get("claim_id"), "text": item.get("text"), "status": item.get("support_status")}
            for item in conflicting
        ],
        "unverified_assertions": [
            {"claim_id": item.get("claim_id"), "text": item.get("text"), "status": item.get("support_status")}
            for item in unverified
        ],
        "contradictions": contradictions,
        "unknowns": unresolved + list((uncertainty or {}).get("open_questions") or [])
        if isinstance(uncertainty, dict)
        else unresolved,
        "limitations": limitations
        + [
            "Synthesis restates retrieved material; it is not an independent verification.",
            "Disagreements are preserved and not averaged into consensus.",
        ],
        "methods_mentioned": [str(item) for item in synthesis.get("methods") or [] if isinstance(item, str)],
        "evidence_references": [str(item) for item in synthesis.get("evidence_references") or [] if isinstance(item, str)],
        "unresolved_research_questions": unresolved,
    }


def _query_for(index: int, metadata: list[dict[str, Any]], queries: list[str]) -> str | None:
    if index < len(metadata) and isinstance(metadata[index].get("query"), str):
        return metadata[index]["query"]
    # Three tools per query in gather_node.
    q_index = index // 3
    if q_index < len(queries):
        return queries[q_index]
    return None


def _subquestion_for_query(query: str | None, subquestions: list[dict[str, Any]], queries: list[str]) -> str | None:
    if not subquestions:
        return None
    if query and query in queries:
        index = queries.index(query)
        if index < len(subquestions):
            return subquestions[index].get("subquestion_id")
    for item in subquestions:
        for planned in item.get("search_queries") or []:
            if query and planned == query:
                return item.get("subquestion_id")
    return subquestions[0].get("subquestion_id")


def _references(envelope: dict[str, Any]) -> list[dict[str, Any]]:
    result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
    rows: list[dict[str, Any]] = []
    for key in ("evidence", "papers", "results", "hits"):
        items = result.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            source_id = item.get("paper_id") or item.get("chunk_id") or item.get("id")
            if not isinstance(source_id, str) or not source_id.strip():
                continue
            rows.append(
                {
                    "source_id": source_id.strip(),
                    "location": item.get("chunk_id") or item.get("path"),
                    "passage": item.get("text") if isinstance(item.get("text"), str) else None,
                    "redistributable": False,
                }
            )
    if not rows and envelope.get("ok") is True:
        # Graph relationship or empty success — contextual marker only.
        rows.append({"source_id": f"tool:{envelope.get('tool') or 'unknown'}", "location": None, "passage": None, "redistributable": False})
    return rows


def _role_for(envelope: dict[str, Any], ref: dict[str, Any]) -> EvidenceRole:
    text = " ".join(
        str(part)
        for part in (
            envelope.get("tool"),
            ref.get("passage"),
            ref.get("source_id"),
        )
        if part
    ).lower()
    if any(token in text for token in ("contradict", "conflict", "disagree", "versus")):
        return "contradicting"
    if envelope.get("tool") == "query_research_graph":
        return "contextual"
    return "supporting"


def _coverage(subquestions: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    covered = {item.get("subquestion_id") for item in records if item.get("subquestion_id")}
    all_ids = [item.get("subquestion_id") for item in subquestions if item.get("subquestion_id")]
    uncovered = [item for item in all_ids if item not in covered]
    return {
        "subquestion_count": len(all_ids),
        "covered_subquestions": sorted(item for item in covered if item),
        "uncovered_subquestions": uncovered,
        "evidence_count": len(records),
        "complete": not uncovered and bool(all_ids),
    }
