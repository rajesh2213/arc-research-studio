"""LT-02 / — Opt-in external scholarly search behind literature grants. Default path uses recorded fixtures (no live sockets). Live arXiv requires a
grant plus ``ARC_ARXIV_LIVE=1`` (engineering probe) or the D57-03 product flag."""

from __future__ import annotations

import time
from typing import Any, Protocol

from connectors.fabric import ConnectorFabric, live_network_gate
from science.independent_validation import canonical_fingerprint

SOURCE_ID = "external_scholarly"
ARXIV_SOURCE_ID = "arxiv"
CACHE_KIND = "arc.scholarly_search_cache"


class LiteratureAuthorizer(Protocol):
    def check_literature_source(self, source: str, action: str) -> Any: ...


def search_scholarly(
    *,
    query: str,
    authorizer: LiteratureAuthorizer,
    recorded_responses: dict[str, list[dict[str, Any]]] | None = None,
    cache: dict[str, Any] | None = None,
    allow_network: bool = False,
    live_scholarly_connectors_enabled: bool = False,
    source: str = SOURCE_ID,
    fabric: ConnectorFabric | None = None,
) -> dict[str, Any]:
    """Search an external scholarly source behind grants. ``source="arxiv"`` uses the connector fabric (fixtures or live probe). ``source="external_scholarly"`` preserves the LT-02 recorded-response map."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query is required")

    source_id = (source or SOURCE_ID).strip() or SOURCE_ID
    if source_id == ARXIV_SOURCE_ID:
        active = fabric or ConnectorFabric(
            authorizer=authorizer,
            allow_network=allow_network,
            live_scholarly_connectors_enabled=live_scholarly_connectors_enabled,
        )
        result = active.search_arxiv(query.strip(), limit=5)
        # Align with LT-02 response keys used by callers/tests.
        return {
            "status": result.get("status") or ("ok" if result.get("found") else "empty"),
            "code": result.get("code"),
            "message": result.get("message"),
            "source": ARXIV_SOURCE_ID,
            "query": query.strip(),
            "results": list(result.get("results") or []),
            "papers": list(result.get("papers") or []),
            "cached": bool(result.get("cached")),
            "network_used": bool(result.get("network_used")),
            "evidence_span_ids": list(result.get("evidence_span_ids") or []),
            "evidence_store": result.get("evidence_store"),
            "evidence_store_fingerprint": result.get("evidence_store_fingerprint"),
            "absence_meaning": result.get("absence_meaning"),
            "live_gate": result.get("live_gate"),
            "ok": result.get("ok", True),
            "found": bool(result.get("found")),
            "error": result.get("error"),
        }

    decision = authorizer.check_literature_source(source_id, "search")
    allowed = getattr(decision, "allowed", None)
    if allowed is None and isinstance(decision, dict):
        allowed = decision.get("allowed")
    if not allowed:
        reason = getattr(decision, "reason", None) or (decision.get("reason") if isinstance(decision, dict) else "no_grant")
        return {
            "status": "refused",
            "code": "no_grant",
            "message": f"External scholarly search requires a literature_source grant ({reason}).",
            "source": source_id,
            "query": query.strip(),
            "results": [],
            "cached": False,
            "network_used": False,
            "absence_meaning": (
                "No grant for the named literature source. Refusal is not evidence that no prior art exists."
            ),
        }

    live_ok, live_reason = live_network_gate(
        allow_network=allow_network,
        live_scholarly_connectors_enabled=live_scholarly_connectors_enabled,
    )
    if allow_network and not live_ok:
        return {
            "status": "refused",
            "code": "live_network_disabled_in_connector",
            "message": (
                "Live scholarly network is disabled (D57-03 / product flag). "
                f"Gate={live_reason}. Set ARC_ARXIV_LIVE=1 only for an explicit live probe."
            ),
            "source": source_id,
            "query": query.strip(),
            "results": [],
            "cached": False,
            "network_used": False,
        }

    key = query.strip().lower()
    store = cache if isinstance(cache, dict) else {}
    if key in store:
        hit = dict(store[key])
        hit["cached"] = True
        hit["network_used"] = False
        return hit

    fixtures = recorded_responses if isinstance(recorded_responses, dict) else {}
    results = list(fixtures.get(key) or fixtures.get(query.strip()) or [])
    body = {
        "status": "ok" if results else "empty",
        "code": "fixture" if results else "no_recorded_response",
        "message": "Returned recorded scholarly fixture." if results else "No recorded response for query.",
        "source": source_id,
        "query": query.strip(),
        "results": results,
        "cached": False,
        "network_used": False,
        "absence_meaning": (
            None
            if results
            else (
                "No recorded fixture matched this query for the named source. "
                "Empty results are not proof that no prior art exists elsewhere."
            )
        ),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    body["fingerprint"] = canonical_fingerprint({k: v for k, v in body.items() if k != "fingerprint"})
    store[key] = dict(body)
    return body
