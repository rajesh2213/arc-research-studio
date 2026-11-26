"""Federated scholarly query planner ().

Diversifies a research query across granted connectors. Does not call the network.
"""

from __future__ import annotations

from typing import Any

from connectors.dedupe import normalize_doi

CONNECTOR_ORDER = ("arxiv", "openalex", "crossref")


def diversify_connector_plan(
    query: str,
    *,
    enabled_connectors: list[str] | None = None,
    limit_per_connector: int = 5,
    extra_queries: list[str] | None = None,
) -> dict[str, Any]:
    """Assign the query (and extras) across enabled scholarly connectors."""
    q = (query or "").strip()
    extras = [str(item).strip() for item in (extra_queries or []) if str(item).strip()]
    enabled = [c for c in (enabled_connectors or list(CONNECTOR_ORDER)) if c in CONNECTOR_ORDER]
                                                           
    seen: set[str] = set()
    ordered: list[str] = []
    for item in enabled:
        if item not in seen:
            seen.add(item)
            ordered.append(item)
    assignments: list[dict[str, Any]] = []
    doi = normalize_doi(q)
    for connector in ordered:
        if connector == "crossref" and doi:
            assignments.append(
                {
                    "connector_id": "crossref",
                    "action": "resolve_doi",
                    "query": doi,
                    "limit": 1,
                }
            )
        elif connector == "crossref":
            assignments.append(
                {
                    "connector_id": "crossref",
                    "action": "search",
                    "query": q or (extras[0] if extras else ""),
                    "limit": limit_per_connector,
                }
            )
        else:
            assignments.append(
                {
                    "connector_id": connector,
                    "action": "search",
                    "query": q or (extras[0] if extras else ""),
                    "limit": limit_per_connector,
                }
            )
                                                                            
    for extra in extras:
        if extra == q:
            continue
        for connector in ordered:
            if connector == "crossref" and normalize_doi(extra):
                assignments.append(
                    {
                        "connector_id": "crossref",
                        "action": "resolve_doi",
                        "query": normalize_doi(extra),
                        "limit": 1,
                    }
                )
            elif connector != "crossref" or not normalize_doi(extra):
                assignments.append(
                    {
                        "connector_id": connector,
                        "action": "search",
                        "query": extra,
                        "limit": limit_per_connector,
                    }
                )
    return {
        "kind": "federated_scholarly_query_plan",
        "schema_version": 1,
        "primary_query": q,
        "extra_queries": extras,
        "enabled_connectors": ordered,
        "assignments": assignments,
        "dedupe_keys": ["doi", "arxiv_id", "title"],
        "note": (
            "Assignments are limited to granted/enabled connectors. "
            "Running the plan does not imply exhaustive prior-art coverage."
        ),
    }


def connectors_from_grants(authorizer: Any | None) -> list[str]:
    """Probe which scholarly connectors have a search (or resolve) grant."""
    if authorizer is None:
        return []
    found: list[str] = []
    for connector, action in (
        ("arxiv", "search"),
        ("openalex", "search"),
        ("crossref", "search"),
        ("crossref", "fetch_metadata"),
    ):
        try:
            decision = authorizer.check_literature_source(connector, action)
        except Exception:
            continue
        allowed = getattr(decision, "allowed", None)
        if allowed is None and isinstance(decision, dict):
            allowed = decision.get("allowed")
        if allowed and connector not in found:
            found.append(connector)
    return found
