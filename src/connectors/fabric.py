"""Connector fabric: grants, live gates, EvidenceStore provenance, events (Prompts 61–62)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

from connectors.arxiv import CONNECTOR_ID as ARXIV_ID
from connectors.arxiv import ArxivConnector
from connectors.crossref import CONNECTOR_ID as CROSSREF_ID
from connectors.crossref import CrossrefConnector
from connectors.dedupe import dedupe_hits, normalize_doi
from connectors.openalex import CONNECTOR_ID as OPENALEX_ID
from connectors.openalex import OpenAlexConnector
from connectors.query_planner import connectors_from_grants, diversify_connector_plan
from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import LIVE_ENV, RecordedHttpTransport, live_probe_enabled, load_fixture_dir
from evidence.literature_bridge import attach_store_provenance, ingest_paper_catalog_hits
from evidence.store import EvidenceStore


class LiteratureAuthorizer(Protocol):
    def check_literature_source(self, source: str, action: str) -> Any: ...


DEFAULT_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "connectors" / "arxiv"
OPENALEX_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "connectors" / "openalex"
CROSSREF_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "connectors" / "crossref"
ALL_FIXTURE_DIRS = (DEFAULT_FIXTURE_DIR, OPENALEX_FIXTURE_DIR, CROSSREF_FIXTURE_DIR)


def _decision_allowed(decision: Any) -> tuple[bool, str]:
    allowed = getattr(decision, "allowed", None)
    if allowed is None and isinstance(decision, dict):
        allowed = decision.get("allowed")
    reason = getattr(decision, "reason", None) or (
        decision.get("reason") if isinstance(decision, dict) else None
    )
    return bool(allowed), str(reason or ("granted" if allowed else "no_grant"))


def live_network_gate(
    *,
    allow_network: bool = False,
    live_scholarly_connectors_enabled: bool = False,
) -> tuple[bool, str]:
    """Decide whether live sockets may open.

    Production enablement is ``live_scholarly_connectors_enabled`` (owner decision).
    Engineering probes may set ``ARC_SCHOLARLY_LIVE=1`` / ``ARC_ARXIV_LIVE=1``.
    """
    if live_probe_enabled():
        return True, "live_probe_env"
    if allow_network and live_scholarly_connectors_enabled:
        return True, "product_flag"
    if allow_network and not live_scholarly_connectors_enabled:
        return False, "live_network_disabled_in_connector"
    return False, "fixtures_only"


def _merge_fixture_dirs(dirs: list[Path] | tuple[Path, ...]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for path in dirs:
        if path and Path(path).exists():
            merged.update(load_fixture_dir(Path(path)))
    return merged


class ConnectorFabric:
    """Authorize and dispatch scholarly connector calls with provenance."""

    def __init__(
        self,
        *,
        authorizer: LiteratureAuthorizer | None = None,
        transport: RecordedHttpTransport | None = None,
        fixture_dir: Path | None = DEFAULT_FIXTURE_DIR,
        fixture_dirs: list[Path] | tuple[Path, ...] | None = None,
        allow_network: bool = False,
        live_scholarly_connectors_enabled: bool = False,
        events: Any | None = None,
        evidence_store: EvidenceStore | None = None,
        limiter: MinIntervalLimiter | None = None,
    ) -> None:
        self.authorizer = authorizer
        self.allow_network = allow_network
        self.live_scholarly_connectors_enabled = live_scholarly_connectors_enabled
        live_ok, self.live_gate_reason = live_network_gate(
            allow_network=allow_network,
            live_scholarly_connectors_enabled=live_scholarly_connectors_enabled,
        )
        dirs = list(fixture_dirs) if fixture_dirs is not None else list(ALL_FIXTURE_DIRS)
        if fixture_dir is not None and fixture_dir not in dirs:
            dirs.insert(0, fixture_dir)
        if transport is not None:
            self.transport = transport
        else:
            fixtures = _merge_fixture_dirs(dirs)
            self.transport = RecordedHttpTransport(fixtures=fixtures or None, live_allowed=live_ok)
        if live_ok and not self.transport.live_allowed:
            self.transport.live_allowed = True
        self.events = events
        self.evidence_store = evidence_store or EvidenceStore()
        shared_limiter = limiter or MinIntervalLimiter(0.0)
        self.arxiv = ArxivConnector(transport=self.transport, limiter=shared_limiter)
        self.openalex = OpenAlexConnector(transport=self.transport, limiter=shared_limiter)
        self.crossref = CrossrefConnector(transport=self.transport, limiter=shared_limiter)

    def search_arxiv(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        return self._search_connector(ARXIV_ID, self.arxiv.search, query, limit=limit, event_name="arxiv_search")

    def search_openalex(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        return self._search_connector(
            OPENALEX_ID, self.openalex.search, query, limit=limit, event_name="openalex_search"
        )

    def resolve_doi(self, doi: str) -> dict[str, Any]:
        """Resolve a DOI via Crossref behind ``crossref:fetch_metadata`` (or search)."""
        normalized = normalize_doi(doi) or (doi or "").strip()
        refused = self._refuse_if_ungranted(CROSSREF_ID, "fetch_metadata", query=normalized)
        if refused is not None:
                                                    
            refused_search = self._refuse_if_ungranted(CROSSREF_ID, "search", query=normalized)
            if refused_search is not None:
                self._emit_search_event(
                    name="crossref_resolve",
                    query=normalized,
                    hit_count=0,
                    outcome="denied",
                    code=refused_search.get("code"),
                )
                return refused_search
        raw = self.crossref.fetch(normalized)
        hit = raw.get("document") if isinstance(raw.get("document"), dict) else None
        results = [hit] if hit else []
        return self._finalize_hits(
            connector_id=CROSSREF_ID,
            query=normalized,
            raw={**raw, "results": results, "cached": bool(raw.get("from_cache"))},
            event_name="crossref_resolve",
        )

    def search_crossref(self, query: str, *, limit: int = 5) -> dict[str, Any]:
        return self._search_connector(
            CROSSREF_ID, self.crossref.search, query, limit=limit, event_name="crossref_search"
        )

    def federated_search(
        self,
        query: str,
        *,
        limit_per_connector: int = 5,
        extra_queries: list[str] | None = None,
        enabled_connectors: list[str] | None = None,
        materialize_evidence: bool = True,
        want_full_text: bool = False,
        pdf_bytes_by_id: dict[str, bytes] | None = None,
        retrieval_facade: Any | None = None,
        max_materialize_hits: int = 5,
    ) -> dict[str, Any]:
        """Run diversified connector searches and dedupe by DOI/arXiv/title.

        When ``materialize_evidence`` is true, discovered hits are fetched and
        converted into attributable abstract (default) or capped full-text
        passages. Catalog/title hits alone are never treated as assessable
        evidence passages. Full-text fetch is opt-in to keep synthesis context
        within model limits.
        """
        granted = enabled_connectors or connectors_from_grants(self.authorizer)
        plan = diversify_connector_plan(
            query,
            enabled_connectors=granted,
            limit_per_connector=limit_per_connector,
            extra_queries=extra_queries,
        )
        per_connector: dict[str, Any] = {}
        pooled: list[dict[str, Any]] = []
        any_network = False
        any_cached = False
        for assignment in plan["assignments"]:
            connector = assignment["connector_id"]
            action = assignment["action"]
            q = str(assignment.get("query") or "")
            limit = int(assignment.get("limit") or limit_per_connector)
            if action == "resolve_doi":
                result = self.resolve_doi(q)
            elif connector == ARXIV_ID:
                result = self.search_arxiv(q, limit=limit)
            elif connector == OPENALEX_ID:
                result = self.search_openalex(q, limit=limit)
            elif connector == CROSSREF_ID:
                result = self.search_crossref(q, limit=limit)
            else:
                continue
            per_connector.setdefault(connector, [])
            per_connector[connector].append(
                {
                    "query": q,
                    "action": action,
                    "status": result.get("status"),
                    "code": result.get("code"),
                    "hit_count": len(result.get("results") or []),
                }
            )
            any_network = any_network or bool(result.get("network_used"))
            any_cached = any_cached or bool(result.get("cached"))
            for hit in result.get("results") or []:
                if isinstance(hit, dict):
                    pooled.append(hit)
        unique, dedupe_stats = dedupe_hits(pooled)
        papers = [_hit_as_paper(item, connector_id=str(item.get("connector_id") or "unknown")) for item in unique]
        store, span_ids = ingest_paper_catalog_hits(
            papers,
            query=query,
            store=self.evidence_store,
            connector_id="federated_scholarly",
            from_cache=any_cached and not any_network,
            network_used=any_network,
        )
        self.evidence_store = store
        passages: list[dict[str, Any]] = []
        materialize_summary: dict[str, Any] | None = None
        if materialize_evidence and unique:
            from evidence.scholarly_materialize import materialize_hits

            materialize_summary = materialize_hits(
                unique,
                fabric=self,
                query=query,
                store=store,
                want_full_text=want_full_text,
                pdf_bytes_by_id=pdf_bytes_by_id,
                retrieval_facade=retrieval_facade,
                max_hits=max_materialize_hits,
            )
            self.evidence_store = store
            passages = list(materialize_summary.get("passages") or [])
            span_ids = list(dict.fromkeys([*span_ids, *(materialize_summary.get("evidence_span_ids") or [])]))
            any_network = any_network or bool(materialize_summary.get("network_used"))
        body = attach_store_provenance(
            {
                "ok": True,
                "found": bool(unique),
                "status": "ok" if unique else "empty",
                "code": "federated_ok" if unique else "federated_empty",
                "message": "Federated scholarly search completed."
                if unique
                else "No unique hits after federated search.",
                "source": "federated_scholarly",
                "connector_id": "federated_scholarly",
                "query": query.strip(),
                "papers": papers,
                "results": unique,
                "passages": passages,
                "materialize": materialize_summary,
                "error": None,
                "cached": any_cached and not any_network,
                "network_used": any_network,
                "live_gate": self.live_gate_reason,
                "query_plan": plan,
                "per_connector": per_connector,
                "dedupe": dedupe_stats,
                "enabled_connectors": granted,
                "absence_meaning": (
                    None
                    if unique
                    else (
                        "No unique works were retrieved from the enabled scholarly connectors "
                        "for this query plan. This is not evidence that no prior art exists elsewhere."
                    )
                ),
                "coverage_notes": [
                    f"Enabled connectors: {', '.join(granted) or '(none granted)'}.",
                    f"Unique hits after DOI/arXiv/title dedupe: {dedupe_stats['unique_count']} "
                    f"(dropped {dedupe_stats['duplicates_dropped']} duplicates).",
                    "Coverage is limited to named enabled connectors actually queried.",
                    (
                        f"Materialized assessable passages: {len(passages)} "
                        "(titles/metadata alone are not evidence)."
                        if materialize_evidence
                        else "Evidence materialization was skipped for this call."
                    ),
                ],
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            store,
            span_ids,
        )
        return body

    def _search_connector(
        self,
        connector_id: str,
        search_fn: Any,
        query: str,
        *,
        limit: int,
        event_name: str,
    ) -> dict[str, Any]:
        refused = self._refuse_if_ungranted(connector_id, "search", query=query)
        if refused is not None:
            self._emit_search_event(
                name=event_name, query=query, hit_count=0, outcome="denied", code=refused.get("code")
            )
            return refused
        raw = search_fn(query, limit=limit)
        return self._finalize_hits(connector_id=connector_id, query=query, raw=raw, event_name=event_name)

    def _finalize_hits(
        self,
        *,
        connector_id: str,
        query: str,
        raw: dict[str, Any],
        event_name: str,
    ) -> dict[str, Any]:
        results = list(raw.get("results") or [])
        papers = [_hit_as_paper(item, connector_id=connector_id) for item in results]
        store, span_ids = ingest_paper_catalog_hits(
            papers,
            query=query,
            store=self.evidence_store,
            connector_id=connector_id,
            from_cache=bool(raw.get("cached") or raw.get("from_cache")),
            network_used=bool(raw.get("network_used")),
        )
        self.evidence_store = store
        body = attach_store_provenance(
            {
                "ok": True,
                "found": bool(results),
                "status": raw.get("status"),
                "code": raw.get("code"),
                "message": raw.get("message"),
                "source": connector_id,
                "connector_id": connector_id,
                "query": query.strip(),
                "papers": papers,
                "results": results,
                "error": None if raw.get("status") in {"ok", "empty"} else raw.get("message"),
                "cached": bool(raw.get("cached") or raw.get("from_cache")),
                "network_used": bool(raw.get("network_used")),
                "live_gate": self.live_gate_reason,
                "absence_meaning": raw.get("absence_meaning"),
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            store,
            span_ids,
        )
        outcome = "succeeded" if raw.get("status") in {"ok", "empty"} else "failed"
        if raw.get("status") == "refused":
            outcome = "denied"
        self._emit_search_event(
            name=event_name,
            query=query,
            hit_count=len(results),
            outcome=outcome,
            code=str(raw.get("code") or ""),
            network_used=bool(raw.get("network_used")),
            cached=bool(raw.get("cached") or raw.get("from_cache")),
        )
        for item in results[:20]:
            self._emit_hit_event(item, connector_id=connector_id)
        return body

    def fetch_arxiv(
        self,
        arxiv_id: str,
        *,
        want_full_text: bool = False,
    ) -> dict[str, Any]:
        action = "fetch_full_text" if want_full_text else "fetch_metadata"
        refused = self._refuse_if_ungranted(ARXIV_ID, action, query=arxiv_id)
        if refused is not None:
            return refused
        return self.arxiv.fetch(arxiv_id, want_full_text=want_full_text)

    def _refuse_if_ungranted(self, source: str, action: str, *, query: str) -> dict[str, Any] | None:
        if self.authorizer is None:
            return {
                "ok": False,
                "found": False,
                "status": "refused",
                "code": "no_authorizer",
                "message": "External scholarly search requires a literature authorizer.",
                "source": source,
                "connector_id": source,
                "query": query.strip(),
                "papers": [],
                "results": [],
                "error": "no_authorizer",
                "cached": False,
                "network_used": False,
                "evidence_span_ids": [],
                "absence_meaning": (
                    "Connector was not authorized. Missing authorization is not evidence of global absence."
                ),
            }
        decision = self.authorizer.check_literature_source(source, action)
        allowed, reason = _decision_allowed(decision)
        if allowed:
            return None
        return {
            "ok": True,
            "found": False,
            "status": "refused",
            "code": "no_grant",
            "message": f"{source} access requires a literature_source grant ({reason}).",
            "source": source,
            "connector_id": source,
            "query": query.strip(),
            "papers": [],
            "results": [],
            "error": None,
            "cached": False,
            "network_used": False,
            "evidence_span_ids": [],
            "absence_meaning": (
                "No grant for the named literature source. Refusal is not evidence that no prior art exists."
            ),
        }

    def _emit_search_event(
        self,
        *,
        name: str = "arxiv_search",
        query: str,
        hit_count: int,
        outcome: str,
        code: str | None = None,
        network_used: bool = False,
        cached: bool = False,
    ) -> None:
        if self.events is None or not callable(getattr(self.events, "tool_call", None)):
            return
        from evidence.store import content_digest

        try:
            self.events.tool_call(
                name,
                outcome="succeeded" if outcome == "succeeded" else ("denied" if outcome == "denied" else "failed"),
                error_code=code,
                capability="literature",
                input_fingerprint=content_digest({"query": query.strip().lower()}),
                output_fingerprint=content_digest(
                    {"hit_count": hit_count, "network_used": network_used, "cached": cached}
                ),
            )
        except Exception:
            return

    def _emit_hit_event(self, hit: dict[str, Any], *, connector_id: str | None = None) -> None:
        if self.events is None or not callable(getattr(self.events, "tool_call", None)):
            return
        from evidence.store import content_digest

        try:
            self.events.tool_call(
                f"{connector_id or hit.get('connector_id') or 'scholarly'}_source_hit",
                outcome="succeeded",
                capability="literature",
                output_fingerprint=content_digest(
                    {
                        "doi": hit.get("doi"),
                        "arxiv_id": hit.get("arxiv_id") or hit.get("id"),
                        "title": hit.get("title"),
                    }
                ),
            )
        except Exception:
            return


def _hit_as_paper(hit: dict[str, Any], *, connector_id: str) -> dict[str, Any]:
    arxiv_id = hit.get("arxiv_id")
    doi = hit.get("doi")
    openalex_id = hit.get("openalex_id")
    paper_id = (
        f"doi:{doi}"
        if doi
        else (f"arxiv:{arxiv_id}" if arxiv_id else (str(openalex_id or hit.get("id") or "unknown")))
    )
    return {
        "id": paper_id,
        "title": hit.get("title") or paper_id,
        "authors": list(hit.get("authors") or []),
        "abstract": hit.get("abstract"),
        "arxiv_id": arxiv_id,
        "doi": doi,
        "source_url": hit.get("url"),
        "pdf_url": hit.get("pdf_url"),
        "year": hit.get("year"),
        "categories": list(hit.get("categories") or []),
        "concepts": list(hit.get("concepts") or []),
        "cited_by_count": hit.get("cited_by_count"),
        "license_expression": hit.get("license_expression"),
        "connector_id": connector_id,
        "access_status": hit.get("access_status") or "metadata_only",
    }


__all__ = [
    "ARXIV_ID",
    "CROSSREF_ID",
    "OPENALEX_ID",
    "ConnectorFabric",
    "DEFAULT_FIXTURE_DIR",
    "LIVE_ENV",
    "live_network_gate",
    "live_probe_enabled",
]
