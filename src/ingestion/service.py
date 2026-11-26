from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from ingestion.repository import ResearchCorpusRepository

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"

ExtractPdfFn = Callable[[str | Path], dict[str, Any]]
ChunkPagesFn = Callable[..., list[dict[str, Any]]]


@dataclass(frozen=True)
class IngestResult:
    paper_id: str
    outcome: Literal["completed", "skipped", "failed"]
    chunk_count: int = 0
    pdf_sha256: str | None = None
    error: str | None = None
    reason: str | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _configs_equal(left: dict[str, Any] | None, right: dict[str, Any]) -> bool:
    if left is None:
        return False
    return json.dumps(left, sort_keys=True, separators=(",", ":")) == json.dumps(
        right, sort_keys=True, separators=(",", ":")
    )


class PaperIngestionService:
    """Ingest a catalog paper into PostgreSQL paper/chunk storage."""

    def __init__(
        self,
        repository: ResearchCorpusRepository,
        *,
        repo_root: Path | str | None = None,
        chunk_size: int = 512,
        overlap: int = 64,
        strategy: Literal["fixed_size", "section_aware"] = "fixed_size",
        tokenizer_name: str = DEFAULT_TOKENIZER,
        config_version: int = 1,
        extract_pdf_fn: ExtractPdfFn | None = None,
        chunk_pages_fn: ChunkPagesFn | None = None,
    ) -> None:
        self.repository = repository
        self.repo_root = Path(repo_root) if repo_root is not None else REPO_ROOT
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy = strategy
        self.tokenizer_name = tokenizer_name
        self.config_version = config_version
        if extract_pdf_fn is None:
            from ingestion.pdf_extractor import extract_pdf as extract_pdf_fn
        if chunk_pages_fn is None:
            from ingestion.chunker import chunk_pages as chunk_pages_fn
        self._extract_pdf = extract_pdf_fn
        self._chunk_pages = chunk_pages_fn

    def chunking_config(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "chunk_size": self.chunk_size,
            "overlap": self.overlap,
            "tokenizer_name": self.tokenizer_name,
            "config_version": self.config_version,
        }

    def resolve_pdf_path(self, pdf_path: str | None) -> Path:
        if not pdf_path or not str(pdf_path).strip():
            raise ValueError("PDF path is required")
        path = Path(str(pdf_path).strip())
        if not path.is_absolute():
            path = self.repo_root / path
        if not path.is_file():
            raise FileNotFoundError(f"PDF file not found: {path}")
        return path.resolve()

    def ingest_paper(self, paper: dict[str, Any]) -> IngestResult:
        if not isinstance(paper, dict):
            raise ValueError("Paper must be a dictionary")

        paper_id = str(paper.get("id", "")).strip()
        if not paper_id:
            raise ValueError("Paper ID is required")

        config = self.chunking_config()

        self.repository.upsert_paper(paper)
        try:
            pdf_path = self.resolve_pdf_path(paper.get("pdf_path"))
            pdf_sha256 = _sha256_file(pdf_path)
        except Exception as exc:  # noqa: BLE001
            return IngestResult(
                paper_id=paper_id,
                outcome="failed",
                chunk_count=0,
                error=f"{type(exc).__name__}: {exc}",
                reason="pre_processing",
            )

        existing = self.repository.get_paper(paper_id)
        if existing is None:
            return IngestResult(
                paper_id=paper_id,
                outcome="failed",
                chunk_count=0,
                error=f"Paper {paper_id} does not exist after upsert",
                reason="pre_processing",
            )

        existing_chunks = self.repository.get_chunks(paper_id)
        stored_config = self.repository.get_chunking_config(paper_id)

        if (
            existing.get("status") == "completed"
            and existing.get("pdf_sha256") == pdf_sha256
            and _configs_equal(stored_config, config)
            and existing_chunks
        ):
            return IngestResult(
                paper_id=paper_id,
                outcome="skipped",
                chunk_count=len(existing_chunks),
                pdf_sha256=pdf_sha256,
                reason="unchanged_pdf_and_chunking_config",
            )

        processing_started = False
        persisted_chunk_count = 0
        try:
            self.repository.set_processing(paper_id)
            processing_started = True

            extracted = self._extract_pdf(pdf_path)
            pages = extracted.get("pages") if isinstance(extracted, dict) else None
            if not isinstance(pages, list) or not pages:
                raise ValueError("PDF extraction returned no pages")

            chunks = self._chunk_pages(
                paper_id,
                pages,
                chunk_size=self.chunk_size,
                overlap=self.overlap,
                strategy=self.strategy,
                tokenizer_name=self.tokenizer_name,
            )
            if not chunks:
                raise ValueError("Chunking produced no chunks")

            persisted_chunk_count = self.repository.replace_chunks(
                paper_id,
                chunks,
                chunking_config=config,
            )
            self.repository.mark_completed(paper_id, pdf_sha256)
            return IngestResult(
                paper_id=paper_id,
                outcome="completed",
                chunk_count=persisted_chunk_count,
                pdf_sha256=pdf_sha256,
            )
        except Exception as exc:
            if processing_started:
                try:
                    self.repository.mark_failed(paper_id)
                except Exception:
                    pass
            reason = (
                "after_chunk_persist"
                if persisted_chunk_count > 0
                else "during_processing"
            )
            return IngestResult(
                paper_id=paper_id,
                outcome="failed",
                chunk_count=persisted_chunk_count,
                pdf_sha256=pdf_sha256,
                error=f"{type(exc).__name__}: {exc}",
                reason=reason,
            )
