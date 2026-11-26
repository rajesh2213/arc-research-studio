"""WF-02: prior-art inventory from enabled literature capabilities and retrieved evidence.

Records sources searched, what is known, and what is uncertain. Absence is reported
as absence from named sources — never as proof that nothing exists externally.
Does not claim novelty or independent assessment.
"""

from __future__ import annotations

from typing import Any

from persistence.repository import canonical_fingerprint

PRIOR_ART_KIND = "prior_art_inventory"
PRIOR_ART_VERSION = 1


def literature_capability_ids(registry: Any | None = None) -> list[str]:
    """Return enabled literature-capable registry ids when a registry is supplied."""
    defaults = [
        "retrieve_evidence",
        "search_papers",
        "query_research_graph",
        "search_arxiv",
        "search_openalex",
        "resolve_doi",
        "federated_scholarly_search",
    ]
    if registry is None:
        return list(defaults)
    found: list[str] = []
    try:
        for item in registry.list() if hasattr(registry, "list") else []:
            manifest = item if isinstance(item, dict) else getattr(item, "__dict__", {})
            tags = set(str(tag).lower() for tag in (manifest.get("tags") or getattr(item, "tags", None) or []))
            capability_class = str(
                manifest.get("capability_class") or getattr(item, "capability_class", "") or ""
            ).lower()
            task_types = {
                str(task).lower()
                for task in (manifest.get("task_types") or getattr(item, "task_types", None) or [])
            }
            cid = str(manifest.get("id") or getattr(item, "id", "") or "")
            if (
                "literature" in tags
                or capability_class in {"literature", "retrieval"}
                or task_types & {
                    "retrieve_evidence",
                    "search_papers",
                    "verify_claim",
                    "search_arxiv",
                    "search_openalex",
                    "resolve_doi",
                }
                or cid
                in {
                    "retrieve_evidence",
                    "search_papers",
                    "query_research_graph",
                    "search_arxiv",
                    "search_openalex",
                    "resolve_doi",
                    "federated_scholarly_search",
                }
            ):
                if cid:
                    found.append(cid)
    except Exception:
        return list(defaults)
    return found or list(defaults)


def build_query_plan(
    *,
    question: str,
    plan: dict[str, Any] | None = None,
    ari_plan: dict[str, Any] | None = None,
    enabled_capabilities: list[str] | None = None,
    enabled_connectors: list[str] | None = None,
) -> dict[str, Any]:
    """Build a literature query plan over enabled capabilities / connectors."""
    queries: list[str] = []
    if isinstance(ari_plan, dict):
        queries.extend(str(item) for item in ari_plan.get("search_queries") or [] if item)
        for sub in ari_plan.get("subquestions") or []:
            if isinstance(sub, dict) and sub.get("text"):
                queries.append(str(sub["text"]))
            elif isinstance(sub, str) and sub.strip():
                queries.append(sub.strip())
    if isinstance(plan, dict):
        queries.extend(str(item) for item in plan.get("search_queries") or [] if item)
    if isinstance(question, str) and question.strip() and question.strip() not in queries:
        queries.insert(0, question.strip())
    seen: set[str] = set()
    unique: list[str] = []
    for query in queries:
        key = query.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(query.strip())
    caps = list(enabled_capabilities or literature_capability_ids())
    connectors = list(enabled_connectors or [])
    federated = None
    if connectors:
        from connectors.query_planner import diversify_connector_plan

        federated = diversify_connector_plan(
            unique[0] if unique else (question if isinstance(question, str) else ""),
            enabled_connectors=connectors,
            extra_queries=unique[1:],
        )
    return {
        "kind": "prior_art_query_plan",
        "question": question.strip() if isinstance(question, str) else "",
        "queries": unique,
        "enabled_literature_capabilities": caps,
        "enabled_connectors": connectors,
        "federated_connector_plan": federated,
        "note": (
            "Queries are limited to enabled local literature capabilities and granted scholarly "
            "connectors; not a web-wide prior-art search."
        ),
    }


def verify_gap_limitation(
    *,
    claimed_limitation: str | None,
    related_works: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Gap mode: check whether a claimed limitation appears in retrieved related work.

    This is a lexical presence check against retrieved abstracts/titles — not independent
    scientific validation that the limitation is true or unique.
    """
    claim = (claimed_limitation or "").strip()
    works = list(related_works or [])
    if not works:
        for item in evidence or []:
            if not isinstance(item, dict):
                continue
            result = item.get("result") if isinstance(item.get("result"), dict) else item
            if not isinstance(result, dict):
                continue
            for row in result.get("results") or result.get("papers") or []:
                if isinstance(row, dict):
                    works.append(row)
    if not claim:
        return {
            "kind": "gap_limitation_check",
            "status": "no_claimed_limitation",
            "matched_work_ids": [],
            "note": "No claimed limitation was supplied to verify.",
            "independently_validated": False,
        }
    if not works:
        return {
            "kind": "gap_limitation_check",
            "status": "insufficient_retrieval",
            "claimed_limitation": claim,
            "matched_work_ids": [],
            "note": (
                "No related works were retrieved against which to check the claimed limitation. "
                "This does not prove the limitation is novel or unmet."
            ),
            "independently_validated": False,
        }
    tokens = {tok for tok in _tokens(claim) if len(tok) > 3}
    matched: list[str] = []
    for work in works:
        hay = " ".join(
            str(work.get(key) or "")
            for key in ("title", "abstract", "summary")
        ).lower()
        overlap = {tok for tok in tokens if tok in hay}
        if tokens and len(overlap) >= max(2, min(4, len(tokens) // 3)):
            wid = str(work.get("doi") or work.get("arxiv_id") or work.get("id") or work.get("title") or "")
            if wid:
                matched.append(wid)
    if matched:
        status = "limitation_language_found_in_related_work"
        note = (
            "Lexical overlap between the claimed limitation and retrieved related-work text was found. "
            "This is not confirmation that the limitation is scientifically established."
        )
    else:
        status = "not_found_in_retrieved_related_work"
        note = (
            "The claimed limitation was not lexically supported by the retrieved related-work snippets. "
            "That is absence from named retrieved works only — not proof the limitation is novel."
        )
    return {
        "kind": "gap_limitation_check",
        "status": status,
        "claimed_limitation": claim,
        "matched_work_ids": matched[:20],
        "related_work_count": len(works),
        "note": note,
        "independently_validated": False,
    }


def _tokens(text: str) -> set[str]:
    import re

    return {tok for tok in re.findall(r"[a-z0-9]+", text.lower()) if tok}


def build_prior_art_inventory(
    *,
    question: str,
    plan: dict[str, Any] | None = None,
    ari_plan: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    queries_run: list[str] | None = None,
    synthesis: dict[str, Any] | None = None,
    claims: list[dict[str, Any]] | None = None,
    ari_evidence: dict[str, Any] | None = None,
    enabled_capabilities: list[str] | None = None,
    registry: Any | None = None,
    evidence_store: Any | None = None,
    evidence_store_summary: dict[str, Any] | None = None,
    enabled_connectors: list[str] | None = None,
    gap: dict[str, Any] | None = None,
    federated_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce the WF-02 prior-art record consumed by reports and outcome classification."""
    caps = list(enabled_capabilities or literature_capability_ids(registry))
    connectors = list(enabled_connectors or [])
    if federated_result and isinstance(federated_result.get("enabled_connectors"), list):
        connectors = list(federated_result["enabled_connectors"]) or connectors
    query_plan = build_query_plan(
        question=question,
        plan=plan,
        ari_plan=ari_plan,
        enabled_capabilities=caps,
        enabled_connectors=connectors,
    )
    sources_searched = _sources_searched(evidence, ari_evidence)
    if isinstance(federated_result, dict):
        for item in federated_result.get("results") or federated_result.get("papers") or []:
            if not isinstance(item, dict):
                continue
            for key in ("doi", "arxiv_id", "id"):
                token = item.get(key)
                if token:
                    value = str(token).strip()
                    if key == "arxiv_id" and not value.startswith("arxiv:"):
                        value = f"arxiv:{value}"
                    if key == "doi" and not value.startswith("doi:"):
                        value = f"doi:{value}"
                    if value and value not in sources_searched:
                        sources_searched.append(value)
                    break
        for connector in federated_result.get("enabled_connectors") or []:
            token = str(connector).strip()
            if token and token not in sources_searched:
                sources_searched.append(token)
    queries = list(queries_run or []) or list(query_plan["queries"])
    known = _known_items(synthesis, claims, sources_searched)
    uncertain = _uncertain_items(synthesis, claims, sources_searched, queries)
    absences = _absences(query_plan["queries"], sources_searched, evidence)

    store_summary = evidence_store_summary
    if store_summary is None and evidence_store is not None and hasattr(evidence_store, "summary"):
        try:
            store_summary = evidence_store.summary()
        except Exception:
            store_summary = None
    if store_summary is None and isinstance(federated_result, dict):
        store_summary = federated_result.get("evidence_store")

    coverage_notes = [
        "Inventory is limited to named local/enabled literature sources and granted scholarly connectors.",
        "Absence means not found in those named sources, not global non-existence.",
    ]
    if isinstance(federated_result, dict):
        coverage_notes.extend(str(note) for note in (federated_result.get("coverage_notes") or []) if note)
        if federated_result.get("dedupe"):
            coverage_notes.append(f"Federated dedupe: {federated_result['dedupe']}")

    gap_check = None
    claimed = None
    if isinstance(gap, dict):
        claimed = gap.get("claimed_limitation")
    if claimed or (isinstance(gap, dict) and gap.get("sources")):
        gap_check = verify_gap_limitation(
            claimed_limitation=str(claimed) if claimed else None,
            related_works=list((federated_result or {}).get("results") or []),
            evidence=evidence,
        )

    body = {
        "kind": PRIOR_ART_KIND,
        "schema_version": PRIOR_ART_VERSION,
        "query_plan": query_plan,
        "searched_sources": sources_searched,
        "sources_searched": sources_searched,  # alias used by outcome_classification
        "queries_run": queries,
        "known": known,
        "uncertain": uncertain,
        "absences": absences,
        "contradicting": _contradicting(synthesis, claims),
        "enabled_literature_capabilities": caps,
        "enabled_connectors": connectors,
        "evidence_store_summary": store_summary,
        "federated_dedupe": (federated_result or {}).get("dedupe") if isinstance(federated_result, dict) else None,
        "gap_limitation_check": gap_check,
        "coverage": {
            "source_count": len(sources_searched),
            "query_count": len(queries),
            "known_count": len(known),
            "uncertain_count": len(uncertain),
            "absence_count": len(absences),
            "empty_retrieval": not sources_searched,
            "evidence_store_spans": (store_summary or {}).get("counts", {}).get("spans")
            if isinstance(store_summary, dict)
            else None,
            "notes": coverage_notes,
        },
        "limitations": [
            "Inventory is limited to named local/enabled literature sources actually searched.",
            "Absence means not found in those named sources, not global non-existence.",
            "Novelty is not independently assessed.",
            "Engineering scripted labels are not scientific prior-art validation.",
            "Gap-limitation checks are lexical against retrieved snippets only.",
        ],
        "novelty_claim": False,
        "independently_assessed": False,
        "discovery_claim": False,
    }
    body["prior_art_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "prior_art_fingerprint"}
    )
    return body


def _sources_searched(
    evidence: list[dict[str, Any]] | None,
    ari_evidence: dict[str, Any] | None,
) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    if isinstance(ari_evidence, dict):
        for item in ari_evidence.get("sources_searched") or []:
            token = str(item).strip()
            if token and token not in seen:
                seen.add(token)
                found.append(token)
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        result = item.get("result") if isinstance(item.get("result"), dict) else item
        rows = []
        if isinstance(result, dict):
            rows = (
                result.get("evidence")
                or result.get("passages")
                or result.get("papers")
                or result.get("results")
                or []
            )
            # Connector-level source name when hits exist.
            connector = result.get("connector_id") or result.get("source")
            if connector and (result.get("found") or rows):
                token = str(connector).strip()
                if token and token not in seen:
                    seen.add(token)
                    found.append(token)
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("arxiv_id", "paper_id", "source_id", "chunk_id", "id", "doi"):
                token = row.get(key)
                if token:
                    value = str(token).strip()
                    if key == "arxiv_id" and not value.startswith("arxiv:"):
                        value = f"arxiv:{value}"
                    if value and value not in seen:
                        seen.add(value)
                        found.append(value)
                    break
    return found


def _known_items(
    synthesis: dict[str, Any] | None,
    claims: list[dict[str, Any]] | None,
    sources: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(synthesis, dict):
        for text in synthesis.get("agreements") or []:
            if isinstance(text, str) and text.strip():
                rows.append(
                    {
                        "statement": text.strip(),
                        "basis": "synthesis.agreements",
                        "sources": sources[:5],
                        "status": "reported_as_known_in_retrieved_sources",
                    }
                )
        for text in synthesis.get("methods") or []:
            if isinstance(text, str) and text.strip():
                rows.append(
                    {
                        "statement": text.strip(),
                        "basis": "synthesis.methods",
                        "sources": sources[:5],
                        "status": "reported_method_in_retrieved_sources",
                    }
                )
    for claim in claims or []:
        if not isinstance(claim, dict):
            continue
        status = str(claim.get("support_status") or claim.get("category") or "")
        if status in {"supported", "established"}:
            rows.append(
                {
                    "statement": str(claim.get("text") or claim.get("statement") or claim.get("claim_id")),
                    "basis": "claim.support_status",
                    "sources": list(claim.get("supporting_references") or [])[:5],
                    "status": "claim_labelled_supported_from_retrieved_passages",
                }
            )
    return rows


def _uncertain_items(
    synthesis: dict[str, Any] | None,
    claims: list[dict[str, Any]] | None,
    sources: list[str],
    queries: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(synthesis, dict):
        for text in synthesis.get("limitations") or []:
            if isinstance(text, str) and text.strip():
                rows.append(
                    {
                        "statement": text.strip(),
                        "basis": "synthesis.limitations",
                        "sources": sources[:5],
                        "status": "uncertain_or_limited_in_retrieved_sources",
                    }
                )
        for text in synthesis.get("contradictions") or []:
            if isinstance(text, str) and text.strip():
                rows.append(
                    {
                        "statement": text.strip(),
                        "basis": "synthesis.contradictions",
                        "sources": sources[:5],
                        "status": "unresolved_conflict_in_retrieved_sources",
                    }
                )
    for claim in claims or []:
        if not isinstance(claim, dict):
            continue
        status = str(claim.get("support_status") or claim.get("category") or "")
        if status in {"insufficient", "unresolved", "contested", "conflicting", "contradicted"}:
            rows.append(
                {
                    "statement": str(claim.get("text") or claim.get("statement") or claim.get("claim_id")),
                    "basis": "claim.support_status",
                    "sources": list(claim.get("cited_references") or claim.get("supporting_references") or [])[:5],
                    "status": f"claim_labelled_{status}",
                }
            )
    if not sources and queries:
        rows.append(
            {
                "statement": "No retrieved sources answered the prior-art queries in enabled literature capabilities.",
                "basis": "empty_retrieval",
                "sources": [],
                "status": "uncertain_due_to_empty_local_retrieval",
            }
        )
    return rows


def _contradicting(
    synthesis: dict[str, Any] | None,
    claims: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if isinstance(synthesis, dict):
        for text in synthesis.get("contradictions") or []:
            if isinstance(text, str) and text.strip():
                rows.append({"statement": text.strip(), "basis": "synthesis.contradictions"})
    for claim in claims or []:
        if not isinstance(claim, dict):
            continue
        if claim.get("contradicting_references") or str(claim.get("support_status") or "") in {
            "contested",
            "conflicting",
            "contradicted",
        }:
            rows.append(
                {
                    "statement": str(claim.get("text") or claim.get("claim_id")),
                    "basis": "claim.contradicting_references",
                    "references": list(claim.get("contradicting_references") or []),
                }
            )
    return rows


def _absences(
    planned_queries: list[str],
    sources: list[str],
    evidence: list[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    """Report absence only relative to named/enabled sources that were searched."""
    if sources:
        return []
    named = []
    for item in evidence or []:
        if isinstance(item, dict) and item.get("ok") is False:
            named.append(
                {
                    "query": None,
                    "named_sources": ["enabled_literature_capabilities"],
                    "result": "retrieval_reported_not_ok",
                    "meaning": "Absence from enabled local literature capabilities for this query attempt.",
                }
            )
    if not named:
        for query in planned_queries[:10]:
            named.append(
                {
                    "query": query,
                    "named_sources": ["enabled_literature_capabilities"],
                    "result": "no_source_identifiers_retrieved",
                    "meaning": (
                        "No matching passages or connector hits were retrieved from the named "
                        "enabled literature capabilities (including local corpus and granted "
                        "scholarly connectors). This is not evidence that no prior art exists elsewhere."
                    ),
                }
            )
    return named
