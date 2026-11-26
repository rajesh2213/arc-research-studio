"""Bridge local literature tool outputs into EvidenceStore . Fixture catalog hits and retrieval passages become SourceHit → SourceDocument →
ParsedDocument → EvidenceSpan. Live network connectors arrive in Prompts 61–62."""

from __future__ import annotations

from typing import Any

from contracts.evidence import (
    EvidenceSpan,
    ParsedDocument,
    SourceDocument,
    SourceHit,
)
from evidence.store import EvidenceStore, content_digest


def _stable_id(*parts: str) -> str:
    return content_digest("|".join(str(part) for part in parts))[:24]


def ingest_paper_catalog_hits(
    papers: list[dict[str, Any]],
    *,
    query: str,
    store: EvidenceStore | None = None,
    connector_id: str = "local_paper_catalog",
    from_cache: bool = True,
    network_used: bool = False,
) -> tuple[EvidenceStore, list[str]]:
    """Ingest ``search_papers`` catalog rows; return store and span ids."""
    store = store or EvidenceStore()
    span_ids: list[str] = []
    q = (query or "").strip() or "(empty)"
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("id") or paper.get("paper_id") or "unknown")
        title = str(paper.get("title") or paper_id)
        abstract = paper.get("abstract") if isinstance(paper.get("abstract"), str) else None
        hit_id = f"hit-catalog-{_stable_id(connector_id, paper_id, q)}"
        external: dict[str, str] = {"paper_id": paper_id}
        for key in ("doi", "arxiv_id"):
            value = paper.get(key)
            if isinstance(value, str) and value.strip():
                external[key] = value.strip()
        access = paper.get("access_status")
        if access not in {
            "unknown",
            "metadata_only",
            "abstract_available",
            "full_text_available",
            "full_text_restricted",
            "paywalled",
            "unavailable",
            "fixture",
        }:
            if network_used:
                access = "abstract_available" if abstract else "metadata_only"
            else:
                access = "fixture" if abstract or title else "metadata_only"
        store.add_hit(
            SourceHit(
                hit_id=hit_id,
                connector_id=connector_id,
                query=q,
                title=title,
                external_ids=external,
                url=paper.get("source_url") if isinstance(paper.get("source_url"), str) else None,
                access_status=access,  # type: ignore[arg-type]
                retrieved=True,
                cached=from_cache,
                network_used=network_used,
            )
        )
        document_id = f"doc-catalog-{_stable_id(hit_id)}"
        text_blob = abstract or title
        store.add_document(
            SourceDocument(
                document_id=document_id,
                hit_id=hit_id,
                connector_id=connector_id,
                content_digest=content_digest(text_blob),
                media_type="text/plain",
                access_status="abstract_available" if abstract else "metadata_only",
                byte_length=len(text_blob.encode("utf-8")),
                network_used=network_used,
                from_cache=from_cache,
            )
        )
        parsed_id = f"parsed-catalog-{_stable_id(document_id)}"
        store.add_parsed(
            ParsedDocument(
                parsed_id=parsed_id,
                document_id=document_id,
                parser_id="arc.local_catalog_v1",
                title=title,
                abstract=abstract,
                structure={"authors": list(paper.get("authors") or []), "paper_id": paper_id},
                content_digest=content_digest({"title": title, "abstract": abstract}),
                from_cache=from_cache,
                network_used=network_used,
            )
        )
        span_id = f"span-catalog-{_stable_id(document_id, text_blob[:80])}"
        store.add_span(
            EvidenceSpan(
                span_id=span_id,
                document_id=document_id,
                evidence_class="published_extraction",
                text=text_blob[:20_000] if text_blob else title,
                locator={"paper_id": paper_id, "section": "abstract" if abstract else "title"},
                start_offset=0,
                end_offset=len(text_blob),
            )
        )
        span_ids.append(span_id)
    return store, span_ids


def ingest_retrieval_passages(
    passages: list[dict[str, Any]],
    *,
    query: str,
    store: EvidenceStore | None = None,
    connector_id: str = "local_retrieval",
    from_cache: bool = True,
    network_used: bool = False,
) -> tuple[EvidenceStore, list[str]]:
    """Ingest ``retrieve_evidence`` passage rows; return store and span ids."""
    store = store or EvidenceStore()
    span_ids: list[str] = []
    q = (query or "").strip() or "(empty)"
    for index, original in enumerate(passages):
        if not isinstance(original, dict):
            continue
        # Annotate a shallow copy when the caller reuses facade objects.
        row = original
        paper_id = str(row.get("paper_id") or "unknown")
        chunk_id = str(row.get("chunk_id") or f"chunk-{index}")
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        title = str(row.get("paper_title") or paper_id)
        hit_id = f"hit-retrieve-{_stable_id(connector_id, paper_id, chunk_id, q)}"
        store.add_hit(
            SourceHit(
                hit_id=hit_id,
                connector_id=connector_id,
                query=q,
                title=title,
                external_ids={"paper_id": paper_id, "chunk_id": chunk_id},
                access_status="fixture",
                retrieved=True,
                cached=from_cache,
                network_used=network_used,
            )
        )
        document_id = f"doc-retrieve-{_stable_id(hit_id)}"
        store.add_document(
            SourceDocument(
                document_id=document_id,
                hit_id=hit_id,
                connector_id=connector_id,
                content_digest=content_digest(text),
                media_type="text/plain",
                access_status="full_text_available",
                byte_length=len(text.encode("utf-8")),
                network_used=network_used,
                from_cache=from_cache,
            )
        )
        parsed_id = f"parsed-retrieve-{_stable_id(document_id)}"
        store.add_parsed(
            ParsedDocument(
                parsed_id=parsed_id,
                document_id=document_id,
                parser_id="arc.local_retrieval_v1",
                title=title,
                abstract=None,
                structure={
                    "chunk_id": chunk_id,
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                    "retrieval_method": row.get("retrieval_method"),
                },
                content_digest=content_digest(text),
                from_cache=from_cache,
                network_used=network_used,
            )
        )
        span_id = f"span-retrieve-{_stable_id(document_id, chunk_id)}"
        store.add_span(
            EvidenceSpan(
                span_id=span_id,
                document_id=document_id,
                evidence_class="published_extraction",
                text=text[:20_000],
                locator={
                    "paper_id": paper_id,
                    "chunk_id": chunk_id,
                    "page_start": row.get("page_start"),
                    "page_end": row.get("page_end"),
                },
                start_offset=0,
                end_offset=len(text),
            )
        )
        span_ids.append(span_id)
        # Annotate the live passage dict so gather/claims can cite spans.
        row["evidence_span_id"] = span_id
        row["evidence_document_id"] = document_id
        row["evidence_hit_id"] = hit_id
    return store, span_ids


def attach_store_provenance(
    payload: dict[str, Any],
    store: EvidenceStore,
    span_ids: list[str],
) -> dict[str, Any]:
    """Copy tool payload and attach EvidenceStore snapshot metadata."""
    out = dict(payload)
    out["evidence_span_ids"] = list(span_ids)
    out["evidence_store"] = store.summary()
    out["evidence_store_fingerprint"] = store.fingerprint()
    return out
