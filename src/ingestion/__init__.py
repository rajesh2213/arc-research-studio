"""Ingestion package.

Heavyweight modules (chunker / embeddings) are imported lazily so that
repository and service unit tests do not load transformer weights on import.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "CorpusError",
    "CorpusPathError",
    "CorpusRecord",
    "LocalCorpus",
    "PaperIngestionService",
    "ResearchCorpusRepository",
    "chunk_pages",
    "citation",
    "document_id_for",
    "embed_chunks",
    "extract_pdf",
    "fixed_size_chunks",
    "section_aware_chunks",
]


def __getattr__(name: str) -> Any:
    if name == "ResearchCorpusRepository":
        from .repository import ResearchCorpusRepository

        return ResearchCorpusRepository
    if name == "PaperIngestionService":
        from .service import PaperIngestionService

        return PaperIngestionService
    if name in {"chunk_pages", "fixed_size_chunks", "section_aware_chunks"}:
        from . import chunker

        return getattr(chunker, name)
    if name == "embed_chunks":
        from .embed_chunks import embed_chunks

        return embed_chunks
    if name == "extract_pdf":
        from .pdf_extractor import extract_pdf

        return extract_pdf
    if name in {"CorpusError", "CorpusPathError", "CorpusRecord", "LocalCorpus", "citation", "document_id_for"}:
        from . import local_corpus

        return getattr(local_corpus, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
