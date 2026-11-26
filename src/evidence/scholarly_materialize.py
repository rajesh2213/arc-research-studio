"""Materialize scholarly discovery hits into attributable evidence passages.

A search hit is not evidence. This module fetches metadata/abstract/full text
through the existing connector fabric, extracts passages, and records staged
provenance for the existing EvidenceStore and assessor.
"""

from __future__ import annotations

import hashlib
import io
import re
import time
from typing import Any
from urllib.parse import urlparse

from connectors.safe_fetch import SafeUrlError, validate_http_url
from evidence.literature_bridge import attach_store_provenance
from evidence.store import EvidenceStore, content_digest
from contracts.evidence import EvidenceSpan, ParsedDocument, SourceDocument, SourceHit

_ALLOWED_HOST_SUFFIXES = (
    "arxiv.org",
    "openalex.org",
    "crossref.org",
    "doi.org",
)
_CHUNK_SIZE = 1200
_CHUNK_OVERLAP = 150
# Keep materialize payloads synthesizer-safe: abstracts first; full-text capped.
MAX_FULL_TEXT_PASSAGES_PER_HIT = 8
MAX_PASSAGE_CHARS = 2000
MAX_MATERIALIZE_HITS = 5
_HEADINGS = frozenset(
    {
        "abstract",
        "introduction",
        "background",
        "related work",
        "method",
        "methods",
        "methodology",
        "experiments",
        "results",
        "discussion",
        "limitations",
        "conclusion",
        "conclusions",
        "references",
    }
)


def validate_scholarly_content_url(url: str) -> str:
    """Fail closed unless the URL is https scholarly and not private/local."""
    canonical = validate_http_url(url)
    host = (urlparse(canonical).hostname or "").lower()
    if not host or not any(host == suffix or host.endswith("." + suffix) for suffix in _ALLOWED_HOST_SUFFIXES):
        raise SafeUrlError("that scholarly host is not allowed")
    return canonical


def _stable_id(*parts: str) -> str:
    return content_digest("|".join(str(part) for part in parts))[:24]


def _paper_id_for(hit: dict[str, Any]) -> str:
    if isinstance(hit.get("arxiv_id"), str) and hit["arxiv_id"].strip():
        return f"arxiv:{hit['arxiv_id'].strip()}"
    if isinstance(hit.get("doi"), str) and hit["doi"].strip():
        return f"doi:{hit['doi'].strip()}"
    if isinstance(hit.get("id"), str) and hit["id"].strip():
        return hit["id"].strip()
    return f"hit:{_stable_id(str(hit.get('title') or 'unknown'))}"


def _chunk_pages(
    pages: list[dict[str, Any]],
    *,
    paper_id: str,
    document_key: str,
) -> list[dict[str, Any]]:
    pieces: list[str] = []
    spans: list[tuple[int, int, int | None]] = []
    cursor = 0
    for index, page in enumerate(pages):
        if index:
            pieces.append("\n")
            cursor += 1
        text = str(page.get("text") or "")
        start = cursor
        pieces.append(text)
        cursor += len(text)
        if text.strip():
            page_number = page.get("page_number")
            spans.append((start, cursor, int(page_number) if isinstance(page_number, int) else None))
    full = "".join(pieces)
    if not full.strip():
        return []
    headings: list[tuple[int, str]] = []
    offset = 0
    for line in full.splitlines(keepends=True):
        candidate = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", line.strip()).strip().rstrip(":").strip()
        if candidate.lower() in _HEADINGS:
            headings.append((offset, candidate))
        offset += len(line)
    step = max(1, _CHUNK_SIZE - _CHUNK_OVERLAP)
    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(full):
        end = min(start + _CHUNK_SIZE, len(full))
        window = full[start:end]
        if window.strip():
            ordinal = len(chunks) + 1
            digest = hashlib.sha256(window.encode("utf-8")).hexdigest()
            numbers = [
                page
                for span_start, span_end, page in spans
                if page is not None and span_start < end and span_end > start
            ]
            section = None
            for heading_at, heading in headings:
                if heading_at <= start:
                    section = heading
                else:
                    break
            chunks.append(
                {
                    "chunk_id": f"{document_key}:{ordinal:04d}:{digest[:16]}",
                    "paper_id": paper_id,
                    "text": window,
                    "text_sha256": digest,
                    "page_start": min(numbers) if numbers else None,
                    "page_end": max(numbers) if numbers else None,
                    "section": section,
                    "content_kind": "full_text",
                    "retrieval_method": "scholarly_materialize",
                }
            )
        if end >= len(full):
            break
        start += step
    return chunks


def extract_pdf_bytes(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Extract page texts from PDF bytes using pypdf (no filesystem write)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(pdf_bytes))
    if reader.is_encrypted:
        raise ValueError("encrypted PDF is not supported")
    pages: list[dict[str, Any]] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        pages.append({"page_number": page_number, "text": text})
    return pages


def _ingest_passages(
    store: EvidenceStore,
    *,
    paper_id: str,
    title: str,
    passages: list[dict[str, Any]],
    query: str,
    connector_id: str,
    external_ids: dict[str, str],
    url: str | None,
    content_kind: str,
    network_used: bool,
    from_cache: bool,
    retrieved_at: str,
) -> list[str]:
    span_ids: list[str] = []
    for passage in passages:
        text = str(passage.get("text") or "").strip()
        if not text:
            continue
        chunk_id = str(passage.get("chunk_id") or _stable_id(paper_id, text[:80]))
        hit_id = f"hit-scholarly-{_stable_id(connector_id, paper_id, chunk_id, query)}"
        access = "abstract_available" if content_kind == "abstract" else "full_text_available"
        store.add_hit(
            SourceHit(
                hit_id=hit_id,
                connector_id=connector_id,
                query=query,
                title=title,
                external_ids={**external_ids, "chunk_id": chunk_id, "content_kind": content_kind},
                url=url,
                access_status=access,  # type: ignore[arg-type]
                retrieved=True,
                cached=from_cache,
                network_used=network_used,
            )
        )
        document_id = f"doc-scholarly-{_stable_id(hit_id)}"
        store.add_document(
            SourceDocument(
                document_id=document_id,
                hit_id=hit_id,
                connector_id=connector_id,
                content_digest=content_digest(text),
                media_type="text/plain",
                access_status=access,  # type: ignore[arg-type]
                byte_length=len(text.encode("utf-8")),
                network_used=network_used,
                from_cache=from_cache,
            )
        )
        parsed_id = f"parsed-scholarly-{_stable_id(document_id)}"
        store.add_parsed(
            ParsedDocument(
                parsed_id=parsed_id,
                document_id=document_id,
                parser_id="arc.scholarly_materialize_v1",
                title=title,
                abstract=text if content_kind == "abstract" else None,
                structure={
                    "chunk_id": chunk_id,
                    "content_kind": content_kind,
                    "page_start": passage.get("page_start"),
                    "page_end": passage.get("page_end"),
                    "section": passage.get("section"),
                    "retrieved_at": retrieved_at,
                    "retrieval_method": "scholarly_materialize",
                },
                content_digest=content_digest(text),
                from_cache=from_cache,
                network_used=network_used,
            )
        )
        span_id = f"span-scholarly-{_stable_id(document_id, chunk_id)}"
        store.add_span(
            EvidenceSpan(
                span_id=span_id,
                document_id=document_id,
                evidence_class="published_extraction",
                text=text[:20_000],
                locator={
                    "paper_id": paper_id,
                    "chunk_id": chunk_id,
                    "content_kind": content_kind,
                    "page_start": passage.get("page_start"),
                    "page_end": passage.get("page_end"),
                    "section": passage.get("section"),
                },
                start_offset=0,
                end_offset=len(text),
            )
        )
        span_ids.append(span_id)
        passage["evidence_span_id"] = span_id
        passage["evidence_document_id"] = document_id
        passage["evidence_hit_id"] = hit_id
        passage["paper_title"] = title
        passage["content_kind"] = content_kind
        passage.setdefault("paper_id", paper_id)
        passage.setdefault("chunk_id", chunk_id)
    return span_ids


def materialize_hit(
    hit: dict[str, Any],
    *,
    fabric: Any,
    query: str,
    store: EvidenceStore | None = None,
    want_full_text: bool = True,
    pdf_bytes: bytes | None = None,
    retrieval_facade: Any | None = None,
) -> dict[str, Any]:
    """Discover → fetch → extract → ingest one scholarly hit.

    ``pdf_bytes`` may be supplied by tests. Live PDF bytes come only through
    connector fetch when grants and safety checks allow.
    """
    store = store or EvidenceStore()
    retrieved_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    paper_id = _paper_id_for(hit)
    title = str(hit.get("title") or paper_id)
    connector_id = str(hit.get("connector_id") or hit.get("source") or "scholarly")
    external_ids = {
        key: str(hit[key]).strip()
        for key in ("arxiv_id", "doi", "openalex_id")
        if isinstance(hit.get(key), str) and hit.get(key).strip()
    }
    stages: dict[str, Any] = {
        "discovered": True,
        "metadata_fetched": False,
        "abstract_fetched": False,
        "full_text_fetched": False,
        "passage_extraction_succeeded": False,
        "evidence_indexed": False,
        "evidence_assessable": False,
    }
    limitations: list[str] = []
    passages: list[dict[str, Any]] = []
    network_used = False
    from_cache = False
    url = hit.get("url") if isinstance(hit.get("url"), str) else None
    if url:
        try:
            url = validate_scholarly_content_url(url)
        except SafeUrlError as exc:
            limitations.append(f"source_url_rejected:{exc}")
            url = None

    abstract = hit.get("abstract") if isinstance(hit.get("abstract"), str) else None
    metadata = dict(hit)
    arxiv_id = external_ids.get("arxiv_id")
    if arxiv_id and hasattr(fabric, "fetch_arxiv"):
        fetched = fabric.fetch_arxiv(arxiv_id, want_full_text=False)
        if isinstance(fetched, dict) and fetched.get("status") == "ok":
            document = fetched.get("document") if isinstance(fetched.get("document"), dict) else {}
            stages["metadata_fetched"] = True
            network_used = network_used or bool(document.get("network_used") or fetched.get("network_used"))
            from_cache = from_cache or bool(document.get("from_cache"))
            if isinstance(document.get("abstract"), str) and document["abstract"].strip():
                abstract = document["abstract"]
                stages["abstract_fetched"] = True
            if isinstance(document.get("title"), str) and document["title"].strip():
                title = document["title"]
            metadata.update(document.get("metadata") or {})
        elif isinstance(fetched, dict) and fetched.get("status") == "refused":
            limitations.append(f"metadata_refused:{fetched.get('code') or 'refused'}")
        else:
            limitations.append("metadata_fetch_failed")

    if abstract and abstract.strip():
        stages["abstract_fetched"] = True
        abstract_passage = {
            "chunk_id": f"{paper_id}:abstract:{_stable_id(abstract[:120])}",
            "paper_id": paper_id,
            "text": abstract.strip(),
            "page_start": None,
            "page_end": None,
            "section": "Abstract",
            "content_kind": "abstract",
            "retrieval_method": "scholarly_materialize",
            "arxiv_id": external_ids.get("arxiv_id"),
            "doi": external_ids.get("doi"),
            "source_url": url,
            "connector_id": connector_id,
            "retrieved_at": retrieved_at,
        }
        passages.append(abstract_passage)
        _ingest_passages(
            store,
            paper_id=paper_id,
            title=title,
            passages=[abstract_passage],
            query=query,
            connector_id=connector_id,
            external_ids=external_ids,
            url=url,
            content_kind="abstract",
            network_used=network_used,
            from_cache=from_cache,
            retrieved_at=retrieved_at,
        )
        stages["passage_extraction_succeeded"] = True
    elif not stages["metadata_fetched"]:
        limitations.append("metadata_only_no_abstract")

    body = pdf_bytes
    if body is None and want_full_text and arxiv_id and hasattr(fabric, "fetch_arxiv"):
        fetched_pdf = fabric.fetch_arxiv(arxiv_id, want_full_text=True)
        if isinstance(fetched_pdf, dict) and fetched_pdf.get("status") == "ok":
            document = fetched_pdf.get("document") if isinstance(fetched_pdf.get("document"), dict) else {}
            network_used = network_used or bool(document.get("network_used"))
            if document.get("pdf_fetched") and isinstance(document.get("pdf_bytes"), (bytes, bytearray)):
                body = bytes(document["pdf_bytes"])
                stages["full_text_fetched"] = True
            else:
                limitations.append(
                    f"full_text_unavailable:{document.get('pdf_fetch_error') or document.get('pdf_fetch_status') or 'not_fetched'}"
                )
        elif isinstance(fetched_pdf, dict) and fetched_pdf.get("status") == "refused":
            limitations.append(f"full_text_refused:{fetched_pdf.get('code') or 'refused'}")
        else:
            limitations.append("full_text_fetch_failed")
    elif body is not None:
        stages["full_text_fetched"] = True

    if body:
        try:
            pages = extract_pdf_bytes(body)
            full_chunks = _chunk_pages(pages, paper_id=paper_id, document_key=_stable_id(paper_id, "pdf"))
            for chunk in full_chunks:
                chunk.update(
                    {
                        "arxiv_id": external_ids.get("arxiv_id"),
                        "doi": external_ids.get("doi"),
                        "source_url": url,
                        "connector_id": connector_id,
                        "retrieved_at": retrieved_at,
                        "paper_title": title,
                    }
                )
            if full_chunks:
                if len(full_chunks) > MAX_FULL_TEXT_PASSAGES_PER_HIT:
                    limitations.append(
                        f"full_text_passages_truncated:{len(full_chunks)}->{MAX_FULL_TEXT_PASSAGES_PER_HIT}"
                    )
                    full_chunks = full_chunks[:MAX_FULL_TEXT_PASSAGES_PER_HIT]
                for chunk in full_chunks:
                    text = chunk.get("text")
                    if isinstance(text, str) and len(text) > MAX_PASSAGE_CHARS:
                        chunk["text"] = text[:MAX_PASSAGE_CHARS]
                _ingest_passages(
                    store,
                    paper_id=paper_id,
                    title=title,
                    passages=full_chunks,
                    query=query,
                    connector_id=connector_id,
                    external_ids=external_ids,
                    url=url,
                    content_kind="full_text",
                    network_used=network_used,
                    from_cache=from_cache,
                    retrieved_at=retrieved_at,
                )
                passages.extend(full_chunks)
                stages["passage_extraction_succeeded"] = True
            else:
                limitations.append("full_text_extraction_empty")
        except Exception:
            limitations.append("full_text_extraction_failed")

    assessable = [
        row
        for row in passages
        if isinstance(row.get("text"), str)
        and row["text"].strip()
        and row.get("content_kind") in {"abstract", "full_text"}
        and row.get("chunk_id")
        and row.get("paper_id")
    ]
    stages["evidence_assessable"] = bool(assessable)
    if assessable and retrieval_facade is not None and hasattr(retrieval_facade, "keyword"):
        try:
            existing = {str(c.get("chunk_id")) for c in getattr(retrieval_facade.keyword, "chunks", [])}
            to_add = [row for row in assessable if str(row.get("chunk_id")) not in existing]
            if to_add:
                retrieval_facade.keyword.add_chunks(to_add)
            stages["evidence_indexed"] = True
        except Exception:
            limitations.append("retrieval_index_update_failed")
    elif assessable:
        stages["evidence_indexed"] = False

    # Title/metadata alone never become assessable passages.
    metadata_only = not assessable
    if metadata_only:
        limitations.append("metadata_only_not_evidence")

    body_out = {
        "ok": True,
        "found": bool(assessable),
        "paper_id": paper_id,
        "title": title,
        "connector_id": connector_id,
        "stages": stages,
        "passages": assessable,
        "metadata": {
            "title": title,
            "authors": list(hit.get("authors") or metadata.get("authors") or []),
            "arxiv_id": external_ids.get("arxiv_id"),
            "doi": external_ids.get("doi"),
            "source_url": url,
            "access_status": (
                "full_text_available"
                if stages["full_text_fetched"]
                else ("abstract_available" if stages["abstract_fetched"] else "metadata_only")
            ),
        },
        "limitations": limitations,
        "network_used": network_used,
        "retrieved_at": retrieved_at,
        "content_kinds": sorted({str(row.get("content_kind")) for row in assessable}),
    }
    return attach_store_provenance(body_out, store, [str(p.get("evidence_span_id")) for p in assessable if p.get("evidence_span_id")])


def materialize_hits(
    hits: list[dict[str, Any]],
    *,
    fabric: Any,
    query: str,
    store: EvidenceStore | None = None,
    want_full_text: bool = True,
    pdf_bytes_by_id: dict[str, bytes] | None = None,
    retrieval_facade: Any | None = None,
    max_hits: int = MAX_MATERIALIZE_HITS,
) -> dict[str, Any]:
    """Materialize up to ``max_hits`` unique scholarly hits into passages."""
    store = store or EvidenceStore()
    pdf_bytes_by_id = pdf_bytes_by_id or {}
    materialized: list[dict[str, Any]] = []
    passages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        paper_id = _paper_id_for(hit)
        if paper_id in seen:
            continue
        seen.add(paper_id)
        pdf = pdf_bytes_by_id.get(paper_id) or pdf_bytes_by_id.get(str(hit.get("arxiv_id") or ""))
        item = materialize_hit(
            hit,
            fabric=fabric,
            query=query,
            store=store,
            want_full_text=want_full_text,
            pdf_bytes=pdf,
            retrieval_facade=retrieval_facade,
        )
        materialized.append(item)
        passages.extend(item.get("passages") or [])
        if len(materialized) >= max_hits:
            break
    # Drop nested per-hit EvidenceStore dumps from the federated payload.
    slim_materialized = []
    for item in materialized:
        if not isinstance(item, dict):
            continue
        row = dict(item)
        row.pop("evidence_store", None)
        slim_materialized.append(row)
    full_text_count = sum(1 for row in passages if row.get("content_kind") == "full_text")
    abstract_count = sum(1 for row in passages if row.get("content_kind") == "abstract")
    return attach_store_provenance(
        {
            "ok": True,
            "found": bool(passages),
            "query": query,
            "materialized": slim_materialized,
            "passages": passages,
            "hit_count": len(materialized),
            "passage_count": len(passages),
            "full_text_passage_count": full_text_count,
            "abstract_passage_count": abstract_count,
            "stages_summary": {
                "discovered": len(materialized),
                "with_abstract": sum(1 for item in materialized if (item.get("stages") or {}).get("abstract_fetched")),
                "with_full_text": sum(1 for item in materialized if (item.get("stages") or {}).get("full_text_fetched")),
                "assessable": sum(1 for item in materialized if (item.get("stages") or {}).get("evidence_assessable")),
            },
        },
        store,
        [str(row.get("evidence_span_id")) for row in passages if row.get("evidence_span_id")],
    )
