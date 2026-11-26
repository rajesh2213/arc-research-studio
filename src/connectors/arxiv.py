"""arXiv Atom API connector ().

Search + metadata/abstract by default. PDF retrieval only when ``want_full_text``
is True and the fabric has a ``fetch_full_text`` grant — never a paywall bypass
(arXiv is open access).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any
from urllib.parse import quote_plus

from connectors.rate_limit import MinIntervalLimiter
from connectors.transport import RecordedHttpTransport

CONNECTOR_ID = "arxiv"
ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
API_BASE = "http://export.arxiv.org/api/query"
PDF_BASE = "https://arxiv.org/pdf"
ABS_BASE = "https://arxiv.org/abs"

_ARXIV_ID_RE = re.compile(
    r"(?:arxiv:)?(?P<id>(?:\d{4}\.\d{4,5}(?:v\d+)?)|(?:[a-z\-]+(?:\.[A-Z]{2})?/\d{7}))",
    re.IGNORECASE,
)


def normalize_arxiv_id(value: str) -> str | None:
    text = (value or "").strip()
    if not text:
        return None
    match = _ARXIV_ID_RE.search(text)
    if not match:
        return None
    return match.group("id")


class ArxivConnector:
    """Federated connector implementing search / fetch / parse for arXiv."""

    connector_id = CONNECTOR_ID
    supports = ("metadata", "abstract", "pdf")

    def __init__(
        self,
        *,
        transport: RecordedHttpTransport | None = None,
        limiter: MinIntervalLimiter | None = None,
        max_results: int = 5,
    ) -> None:
        self.transport = transport or RecordedHttpTransport(live_allowed=False)
        self.limiter = limiter or MinIntervalLimiter(3.0)
        self.max_results = max(1, min(int(max_results), 50))

    def search(self, query: str, *, limit: int = 5, **kwargs: Any) -> dict[str, Any]:
        q = (query or "").strip()
        if not q:
            return _empty_search(query=q, code="empty_query", message="query is required")
        capped = max(1, min(int(limit or self.max_results), 10))
                                                                 
        arxiv_id = normalize_arxiv_id(q)
        if arxiv_id and " " not in q.strip():
            search_query = f"id:{arxiv_id}"
        else:
            search_query = f"all:{q}"
        self.limiter.wait()
        response = self.transport.request(
            "GET",
            API_BASE,
            query={"search_query": search_query, "start": 0, "max_results": capped},
        )
        if response.get("error") == "live_network_disabled":
            return {
                "status": "refused",
                "code": "live_network_disabled_in_connector",
                "message": "arXiv live HTTP is disabled; supply recorded fixtures or set ARC_ARXIV_LIVE=1.",
                "connector_id": CONNECTOR_ID,
                "query": q,
                "results": [],
                "network_used": False,
                "cached": False,
                "absence_meaning": (
                    "No arXiv response was available for this query under current network gates. "
                    "This is not evidence that no matching papers exist on arXiv."
                ),
            }
        if int(response.get("status") or 0) != 200:
            return {
                "status": "error",
                "code": "http_error",
                "message": "arXiv query did not return HTTP 200.",
                "connector_id": CONNECTOR_ID,
                "query": q,
                "results": [],
                "network_used": bool(response.get("network_used")),
                "cached": bool(response.get("from_cache")),
                "absence_meaning": (
                    "arXiv query failed for the named connector. Failure is not global absence of literature."
                ),
            }
        parsed = self.parse({"body": response.get("body") or b"", "media_type": "application/atom+xml"})
        hits = list(parsed.get("entries") or [])[:capped]
        return {
            "status": "ok" if hits else "empty",
            "code": "ok" if hits else "empty_result",
            "message": "arXiv search completed." if hits else "arXiv returned no entries for this query.",
            "connector_id": CONNECTOR_ID,
            "query": q,
            "search_query": search_query,
            "results": hits,
            "network_used": bool(response.get("network_used")),
            "cached": bool(response.get("from_cache")),
            "transport_source": response.get("source"),
            "absence_meaning": (
                None
                if hits
                else (
                    "No matching entries were returned by arXiv for this query. "
                    "Empty connector results are not proof that no prior art exists elsewhere."
                )
            ),
        }

    def fetch(self, external_id: str, *, want_full_text: bool = False, **kwargs: Any) -> dict[str, Any]:
        arxiv_id = normalize_arxiv_id(external_id)
        if not arxiv_id:
            return {
                "status": "error",
                "code": "invalid_id",
                "message": "unrecognised arXiv id",
                "connector_id": CONNECTOR_ID,
                "document": None,
            }
                                         
        meta = self.search(arxiv_id, limit=1)
        hit = (meta.get("results") or [None])[0]
        document: dict[str, Any] = {
            "external_id": arxiv_id,
            "connector_id": CONNECTOR_ID,
            "url": f"{ABS_BASE}/{arxiv_id}",
            "pdf_url": f"{PDF_BASE}/{arxiv_id}.pdf",
            "metadata": hit or {},
            "abstract": (hit or {}).get("abstract"),
            "title": (hit or {}).get("title"),
            "pdf_bytes": None,
            "pdf_fetched": False,
            "network_used": bool(meta.get("network_used")),
            "from_cache": bool(meta.get("cached")),
        }
        if want_full_text:
            self.limiter.wait()
            pdf = self.transport.request("GET", f"{PDF_BASE}/{quote_plus(arxiv_id)}.pdf")
            document["network_used"] = document["network_used"] or bool(pdf.get("network_used"))
            if int(pdf.get("status") or 0) == 200 and pdf.get("body"):
                document["pdf_bytes"] = pdf.get("body")
                document["pdf_fetched"] = True
                document["byte_length"] = len(pdf["body"])
            else:
                document["pdf_fetch_status"] = pdf.get("status")
                document["pdf_fetch_error"] = pdf.get("error") or "not_fetched"
        return {"status": "ok", "code": "ok", "connector_id": CONNECTOR_ID, "document": document}

    def parse(self, document: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        body = document.get("body") or b""
        if isinstance(body, str):
            body = body.encode("utf-8")
        try:
            root = ET.fromstring(body)
        except ET.ParseError:
            return {"entries": [], "parse_error": "atom_parse_failed"}
        entries: list[dict[str, Any]] = []
        for entry in root.findall("atom:entry", ATOM_NS):
            entries.append(_entry_to_hit(entry))
        return {"entries": entries, "parser_id": "arc.arxiv_atom_v1"}


def _entry_to_hit(entry: ET.Element) -> dict[str, Any]:
    title = _text(entry.find("atom:title", ATOM_NS))
    summary = _text(entry.find("atom:summary", ATOM_NS))
    published = _text(entry.find("atom:published", ATOM_NS))
    updated = _text(entry.find("atom:updated", ATOM_NS))
    entry_id = _text(entry.find("atom:id", ATOM_NS))
    arxiv_id = normalize_arxiv_id(entry_id or "") or normalize_arxiv_id(entry_id.split("/abs/")[-1] if entry_id else "")
    authors = []
    for author in entry.findall("atom:author", ATOM_NS):
        name = _text(author.find("atom:name", ATOM_NS))
        if name:
            authors.append(name)
    categories = [
        (cat.get("term") or "").strip()
        for cat in entry.findall("atom:category", ATOM_NS)
        if (cat.get("term") or "").strip()
    ]
    links = {}
    for link in entry.findall("atom:link", ATOM_NS):
        href = link.get("href") or ""
        rel = link.get("rel") or ""
        title_attr = link.get("title") or ""
        if title_attr == "pdf" or href.endswith(".pdf"):
            links["pdf"] = href
        elif rel == "alternate":
            links["abs"] = href
    doi = None
    doi_el = entry.find("arxiv:doi", ATOM_NS)
    if doi_el is not None and (doi_el.text or "").strip():
        doi = doi_el.text.strip()
    year = None
    if published and len(published) >= 4 and published[:4].isdigit():
        year = int(published[:4])
    return {
        "id": arxiv_id or entry_id,
        "arxiv_id": arxiv_id,
        "title": title,
        "abstract": summary,
        "authors": authors,
        "published": published,
        "updated": updated,
        "year": year,
        "categories": categories,
        "doi": doi,
        "url": links.get("abs") or (f"{ABS_BASE}/{arxiv_id}" if arxiv_id else entry_id),
        "pdf_url": links.get("pdf") or (f"{PDF_BASE}/{arxiv_id}.pdf" if arxiv_id else None),
        "source": CONNECTOR_ID,
        "connector_id": CONNECTOR_ID,
        "license_expression": "arXiv.org perpetual non-exclusive license",
        "access_status": "abstract_available",
    }


def _text(node: ET.Element | None) -> str:
    if node is None or node.text is None:
        return ""
    return " ".join(node.text.split())


def _empty_search(*, query: str, code: str, message: str) -> dict[str, Any]:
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
