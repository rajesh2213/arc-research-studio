"""Crossref DOI resolution connector ()."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

from connectors.dedupe import normalize_doi
from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import RecordedHttpTransport

CONNECTOR_ID = "crossref"
API_WORKS = "https://api.crossref.org/works"


class CrossrefConnector:
    connector_id = CONNECTOR_ID
    supports = ("metadata", "doi_resolution")

    def __init__(
        self,
        *,
        transport: RecordedHttpTransport | None = None,
        limiter: MinIntervalLimiter | None = None,
    ) -> None:
        self.transport = transport or RecordedHttpTransport(live_allowed=False)
        self.limiter = limiter or MinIntervalLimiter(1.0)

    def search(self, query: str, *, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        """Bibliographic search or DOI lookup when the query is a DOI."""
        q = (query or "").strip()
        if not q:
            return _empty(q, "empty_query", "query is required")
        doi = normalize_doi(q)
        if doi and " " not in q:
            fetched = self.fetch(doi)
            hit = fetched.get("document")
            results = [hit] if isinstance(hit, dict) else []
            return {
                "status": "ok" if results else fetched.get("status") or "empty",
                "code": fetched.get("code") or ("ok" if results else "empty_result"),
                "message": "Crossref DOI resolved." if results else "Crossref DOI not found.",
                "connector_id": CONNECTOR_ID,
                "query": q,
                "results": results,
                "network_used": bool(fetched.get("network_used")),
                "cached": bool(fetched.get("from_cache")),
                "absence_meaning": (
                    None
                    if results
                    else "DOI was not resolved in Crossref. That is not proof the work does not exist elsewhere."
                ),
            }
        capped = max(1, min(int(limit or 5), 20))
        self.limiter.wait()
        response = self.transport.request(
            "GET",
            API_WORKS,
            query={"query": q, "rows": capped},
        )
        return self._from_response(response, query=q, capped=capped)

    def fetch(self, external_id: str, *, want_full_text: bool = False, **kwargs: Any) -> dict[str, Any]:
        doi = normalize_doi(external_id)
        if not doi:
            return {
                "status": "error",
                "code": "invalid_doi",
                "message": "A DOI is required for Crossref resolution.",
                "connector_id": CONNECTOR_ID,
                "document": None,
                "network_used": False,
            }
        self.limiter.wait()
        response = self.transport.request("GET", f"{API_WORKS}/{quote(doi)}")
        if response.get("error") == "live_network_disabled":
            return {
                "status": "refused",
                "code": "live_network_disabled_in_connector",
                "message": "Crossref live HTTP is disabled; supply fixtures or enable a live probe.",
                "connector_id": CONNECTOR_ID,
                "document": None,
                "network_used": False,
                "from_cache": False,
            }
        if int(response.get("status") or 0) != 200:
            return {
                "status": "error",
                "code": "http_error",
                "message": "Crossref DOI lookup did not return HTTP 200.",
                "connector_id": CONNECTOR_ID,
                "document": None,
                "network_used": bool(response.get("network_used")),
                "from_cache": bool(response.get("from_cache")),
            }
        parsed = self.parse({"body": response.get("body") or b"", "single": True})
        entries = list(parsed.get("entries") or [])
        hit = entries[0] if entries else None
        return {
            "status": "ok" if hit else "empty",
            "code": "ok",
            "connector_id": CONNECTOR_ID,
            "document": hit,
            "network_used": bool(response.get("network_used")),
            "from_cache": bool(response.get("from_cache")),
        }

    def parse(self, document: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        body = document.get("body") or b""
        if isinstance(body, str):
            body = body.encode("utf-8")
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return {"entries": [], "parse_error": "json_parse_failed"}
        message = payload.get("message") if isinstance(payload, dict) else None
        entries: list[dict[str, Any]] = []
        if document.get("single") and isinstance(message, dict):
            entries.append(_item_to_hit(message))
        elif isinstance(message, dict) and isinstance(message.get("items"), list):
            for item in message["items"]:
                if isinstance(item, dict):
                    entries.append(_item_to_hit(item))
        return {"entries": entries, "parser_id": "arc.crossref_works_v1"}

    def _from_response(self, response: dict[str, Any], *, query: str, capped: int) -> dict[str, Any]:
        if response.get("error") == "live_network_disabled":
            return {
                "status": "refused",
                "code": "live_network_disabled_in_connector",
                "message": "Crossref live HTTP is disabled; supply fixtures or enable a live probe.",
                "connector_id": CONNECTOR_ID,
                "query": query,
                "results": [],
                "network_used": False,
                "cached": False,
                "absence_meaning": (
                    "No Crossref response under current network gates. Not evidence of global absence."
                ),
            }
        if int(response.get("status") or 0) != 200:
            return {
                "status": "error",
                "code": "http_error",
                "message": "Crossref query did not return HTTP 200.",
                "connector_id": CONNECTOR_ID,
                "query": query,
                "results": [],
                "network_used": bool(response.get("network_used")),
                "cached": bool(response.get("from_cache")),
                "absence_meaning": "Crossref query failed; not global absence.",
            }
        parsed = self.parse({"body": response.get("body") or b""})
        hits = list(parsed.get("entries") or [])[:capped]
        return {
            "status": "ok" if hits else "empty",
            "code": "ok" if hits else "empty_result",
            "message": "Crossref search completed." if hits else "Crossref returned no items.",
            "connector_id": CONNECTOR_ID,
            "query": query,
            "results": hits,
            "network_used": bool(response.get("network_used")),
            "cached": bool(response.get("from_cache")),
            "absence_meaning": (
                None
                if hits
                else "No Crossref items for this query. Empty results are not proof of global absence."
            ),
        }


def _item_to_hit(item: dict[str, Any]) -> dict[str, Any]:
    title_list = item.get("title") if isinstance(item.get("title"), list) else []
    title = str(title_list[0]) if title_list else str(item.get("DOI") or "Untitled")
    authors = []
    for author in item.get("author") or []:
        if not isinstance(author, dict):
            continue
        given = str(author.get("given") or "").strip()
        family = str(author.get("family") or "").strip()
        name = f"{given} {family}".strip() or family or given
        if name:
            authors.append(name)
    year = None
    issued = item.get("issued") if isinstance(item.get("issued"), dict) else {}
    parts = issued.get("date-parts") if isinstance(issued.get("date-parts"), list) else []
    if parts and isinstance(parts[0], list) and parts[0] and isinstance(parts[0][0], int):
        year = parts[0][0]
    doi = normalize_doi(str(item.get("DOI") or ""))
    abstract = item.get("abstract")
    if isinstance(abstract, str):
                                                                       
        abstract = re_sub_tags(abstract)
    return {
        "id": f"doi:{doi}" if doi else title,
        "title": title,
        "abstract": abstract if isinstance(abstract, str) else None,
        "authors": authors,
        "year": year,
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else None,
        "container_title": (item.get("container-title") or [None])[0]
        if isinstance(item.get("container-title"), list)
        else item.get("container-title"),
        "cited_by_count": item.get("is-referenced-by-count"),
        "source": CONNECTOR_ID,
        "connector_id": CONNECTOR_ID,
        "access_status": "abstract_available" if abstract else "metadata_only",
        "license_expression": None,
    }


def re_sub_tags(text: str) -> str:
    import re

    cleaned = re.sub(r"<[^>]+>", " ", text)
    return " ".join(cleaned.split())


def _empty(query: str, code: str, message: str) -> dict[str, Any]:
    return {
        "status": "error",
        "code": code,
        "message": message,
        "connector_id": CONNECTOR_ID,
        "query": query,
        "results": [],
        "network_used": False,
        "cached": False,
    }
