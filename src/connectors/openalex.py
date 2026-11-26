"""OpenAlex works connector ().

Search works by query; expose concepts, citation counts, and IDs when present.
Fixtures by default; live only through the fabric gate.
"""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

from connectors.dedupe import normalize_doi
from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import RecordedHttpTransport

CONNECTOR_ID = "openalex"
API_BASE = "https://api.openalex.org/works"


class OpenAlexConnector:
    connector_id = CONNECTOR_ID
    supports = ("metadata", "abstract", "concepts", "citations")

    def __init__(
        self,
        *,
        transport: RecordedHttpTransport | None = None,
        limiter: MinIntervalLimiter | None = None,
    ) -> None:
        self.transport = transport or RecordedHttpTransport(live_allowed=False)
        self.limiter = limiter or MinIntervalLimiter(1.0)

    def search(self, query: str, *, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return _empty(q, "empty_query", "query is required")
        capped = max(1, min(int(limit or 5), 25))
        self.limiter.wait()
        response = self.transport.request(
            "GET",
            API_BASE,
            query={"search": q, "per_page": capped},
        )
        if response.get("error") == "live_network_disabled":
            return {
                "status": "refused",
                "code": "live_network_disabled_in_connector",
                "message": "OpenAlex live HTTP is disabled; supply fixtures or enable a live probe.",
                "connector_id": CONNECTOR_ID,
                "query": q,
                "results": [],
                "network_used": False,
                "cached": False,
                "absence_meaning": (
                    "No OpenAlex response under current network gates. "
                    "This is not evidence that no matching works exist."
                ),
            }
        if int(response.get("status") or 0) != 200:
            return {
                "status": "error",
                "code": "http_error",
                "message": "OpenAlex query did not return HTTP 200.",
                "connector_id": CONNECTOR_ID,
                "query": q,
                "results": [],
                "network_used": bool(response.get("network_used")),
                "cached": bool(response.get("from_cache")),
                "absence_meaning": "OpenAlex query failed for the named connector; not global absence.",
            }
        parsed = self.parse({"body": response.get("body") or b""})
        hits = list(parsed.get("entries") or [])[:capped]
        return {
            "status": "ok" if hits else "empty",
            "code": "ok" if hits else "empty_result",
            "message": "OpenAlex search completed." if hits else "OpenAlex returned no works for this query.",
            "connector_id": CONNECTOR_ID,
            "query": q,
            "results": hits,
            "network_used": bool(response.get("network_used")),
            "cached": bool(response.get("from_cache")),
            "transport_source": response.get("source"),
            "absence_meaning": (
                None
                if hits
                else (
                    "No matching works from OpenAlex for this query. "
                    "Empty connector results are not proof that no prior art exists elsewhere."
                )
            ),
        }

    def fetch(self, external_id: str, *, want_full_text: bool = False, **kwargs: Any) -> dict[str, Any]:
        work_id = (external_id or "").strip()
        if not work_id:
            return {"status": "error", "code": "invalid_id", "message": "work id required", "document": None}
        if not work_id.startswith("http"):
            work_id = f"https://openalex.org/{work_id}" if not work_id.startswith("W") else f"https://openalex.org/{work_id}"
            if work_id.startswith("https://openalex.org/https://"):
                work_id = external_id.strip()
        url = work_id if work_id.startswith("http") else f"{API_BASE}/{quote(work_id)}"
        if "/works/" not in url and "openalex.org/W" in url:
            url = url.replace("openalex.org/", "api.openalex.org/works/")
        self.limiter.wait()
        response = self.transport.request("GET", url)
        if int(response.get("status") or 0) != 200:
            return {
                "status": "error",
                "code": "http_error",
                "connector_id": CONNECTOR_ID,
                "document": None,
                "network_used": bool(response.get("network_used")),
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
        entries: list[dict[str, Any]] = []
        if document.get("single") or (isinstance(payload, dict) and "results" not in payload and payload.get("id")):
            if isinstance(payload, dict):
                entries.append(_work_to_hit(payload))
        else:
            for item in (payload.get("results") if isinstance(payload, dict) else None) or []:
                if isinstance(item, dict):
                    entries.append(_work_to_hit(item))
        return {"entries": entries, "parser_id": "arc.openalex_works_v1"}


def _work_to_hit(work: dict[str, Any]) -> dict[str, Any]:
    ids = work.get("ids") if isinstance(work.get("ids"), dict) else {}
    doi = normalize_doi(str(ids.get("doi") or work.get("doi") or ""))
    arxiv = None
    openalex_id = str(work.get("id") or ids.get("openalex") or "")
                                                          
    for loc in work.get("locations") or []:
        if not isinstance(loc, dict):
            continue
        landing = str(loc.get("landing_page_url") or "")
        if "arxiv.org" in landing:
            from connectors.arxiv import normalize_arxiv_id

            arxiv = normalize_arxiv_id(landing)
            if arxiv:
                break
    concepts = []
    for concept in work.get("concepts") or []:
        if isinstance(concept, dict) and concept.get("display_name"):
            concepts.append(
                {
                    "id": concept.get("id"),
                    "display_name": concept.get("display_name"),
                    "score": concept.get("score"),
                }
            )
    authors = []
    for authorship in work.get("authorships") or []:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author") if isinstance(authorship.get("author"), dict) else {}
        name = author.get("display_name")
        if name:
            authors.append(str(name))
    abstract = _reconstruct_abstract(work.get("abstract_inverted_index"))
    title = str(work.get("display_name") or work.get("title") or openalex_id or "Untitled")
    year = work.get("publication_year")
    return {
        "id": openalex_id or doi or title,
        "openalex_id": openalex_id,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "year": int(year) if isinstance(year, int) else year,
        "doi": doi,
        "arxiv_id": arxiv,
        "url": ids.get("openalex") or openalex_id,
        "cited_by_count": work.get("cited_by_count"),
        "concepts": concepts[:12],
        "source": CONNECTOR_ID,
        "connector_id": CONNECTOR_ID,
        "access_status": "abstract_available" if abstract else "metadata_only",
        "license_expression": None,
    }


def _reconstruct_abstract(inverted: Any) -> str | None:
    if not isinstance(inverted, dict) or not inverted:
        return None
    positions: list[tuple[int, str]] = []
    for token, indexes in inverted.items():
        if not isinstance(indexes, list):
            continue
        for index in indexes:
            if isinstance(index, int):
                positions.append((index, str(token)))
    if not positions:
        return None
    positions.sort(key=lambda item: item[0])
    return " ".join(token for _, token in positions)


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
