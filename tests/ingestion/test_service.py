"""Offline PaperIngestionService tests (mocked repo / extract / chunk)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest

from ingestion.service import IngestResult, PaperIngestionService


PAPER_ID = "AdaLoRA_2023"
CONFIG = {
    "strategy": "fixed_size",
    "chunk_size": 512,
    "overlap": 64,
    "tokenizer_name": "sentence-transformers/all-MiniLM-L6-v2",
    "config_version": 1,
}


class FakeRepository:
    def __init__(self) -> None:
        self.papers: dict[str, dict[str, Any]] = {}
        self.chunks: dict[str, list[dict[str, Any]]] = {}
        self.replace_calls = 0
        self.fail_replace = False
        self.fail_mark_completed = False
        self.mark_failed_calls = 0

    def upsert_paper(self, paper: dict[str, Any]) -> str:
        paper_id = paper["id"]
        existing = self.papers.get(paper_id, {})
        self.papers[paper_id] = {
            "id": paper_id,
            "title": paper["title"],
            "authors": paper["authors"],
            "published_at": paper.get("published_at"),
            "doi": paper.get("doi"),
            "arxiv_id": paper.get("arxiv_id"),
            "source_url": paper.get("source_url"),
            "pdf_path": paper.get("pdf_path"),
            "pdf_sha256": existing.get("pdf_sha256"),
            "status": existing.get("status", "new"),
        }
        return paper_id

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        return self.papers.get(paper_id)

    def get_chunks(self, paper_id: str) -> list[dict[str, Any]]:
        return list(self.chunks.get(paper_id, []))

    def get_chunking_config(self, paper_id: str) -> dict[str, Any] | None:
        rows = self.chunks.get(paper_id) or []
        if not rows:
            return None
        first = rows[0].get("chunking_config")
        if not isinstance(first, dict):
            return None
        for row in rows[1:]:
            if row.get("chunking_config") != first:
                return None
        return dict(first)

    def set_processing(self, paper_id: str) -> str:
        self.papers[paper_id]["status"] = "processing"
        return paper_id

    def replace_chunks(
        self,
        paper_id: str,
        chunks: list[dict[str, Any]],
        *,
        chunking_config: dict[str, Any],
    ) -> int:
        if self.fail_replace:
            raise RuntimeError("replace failed")
        if not chunks:
            raise ValueError("Chunks are required")
        self.replace_calls += 1
        stored = []
        for chunk in chunks:
            row = dict(chunk)
            row["chunking_config"] = dict(chunking_config)
            stored.append(row)
        self.chunks[paper_id] = stored
        return len(stored)

    def mark_completed(self, paper_id: str, pdf_sha256: str) -> str:
        if self.fail_mark_completed:
            raise RuntimeError("mark_completed failed")
        self.papers[paper_id]["status"] = "completed"
        self.papers[paper_id]["pdf_sha256"] = pdf_sha256.strip().lower()
        return paper_id

    def mark_failed(self, paper_id: str) -> str:
        self.mark_failed_calls += 1
        self.papers[paper_id]["status"] = "failed"
        return paper_id


def _catalog(pdf_path: str) -> dict[str, Any]:
    return {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_path,
    }


def _pages() -> dict[str, Any]:
    return {
        "pages": [
            {
                "page_number": 1,
                "text": "We propose AdaLoRA for adaptive rank allocation.",
                "status": "ok",
                "warnings": [],
            }
        ]
    }


def _chunks() -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": f"{PAPER_ID}_chunk_001",
            "paper_id": PAPER_ID,
            "section": "Unknown",
            "page_start": 1,
            "page_end": 1,
            "text": "We propose AdaLoRA for adaptive rank allocation.",
            "token_count": 8,
            "strategy": "fixed_size",
        }
    ]


@pytest.fixture
def pdf_file(tmp_path: Path) -> Path:
    path = tmp_path / "paper.pdf"
    path.write_bytes(b"%PDF-1.4 fake content for hashing")
    return path


def _service(
    repo: FakeRepository,
    pdf_file: Path,
    *,
    extract_pdf_fn=None,
    chunk_pages_fn=None,
    **kwargs: Any,
) -> PaperIngestionService:
    return PaperIngestionService(
        repo,  # type: ignore[arg-type]
        repo_root=pdf_file.parent,
        extract_pdf_fn=extract_pdf_fn or (lambda _p: _pages()),
        chunk_pages_fn=chunk_pages_fn or (lambda *_a, **_k: _chunks()),
        **kwargs,
    )


def test_successful_ingestion(pdf_file: Path) -> None:
    repo = FakeRepository()
    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "completed"
    assert result.chunk_count == 1
    assert result.pdf_sha256 == hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    assert repo.papers[PAPER_ID]["status"] == "completed"
    assert len(repo.chunks[PAPER_ID]) == 1
    assert repo.replace_calls == 1


def test_unchanged_paper_skipped(pdf_file: Path) -> None:
    repo = FakeRepository()
    digest = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": digest,
        "status": "completed",
    }
    repo.chunks[PAPER_ID] = [
        {**_chunks()[0], "chunking_config": dict(CONFIG)},
    ]
    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "skipped"
    assert result.reason == "unchanged_pdf_and_chunking_config"
    assert repo.replace_calls == 0
    assert repo.papers[PAPER_ID]["status"] == "completed"


def test_changed_pdf_triggers_reprocess(pdf_file: Path) -> None:
    repo = FakeRepository()
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": "0" * 64,
        "status": "completed",
    }
    repo.chunks[PAPER_ID] = [{**_chunks()[0], "chunking_config": dict(CONFIG)}]
    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "completed"
    assert repo.replace_calls == 1
    assert repo.papers[PAPER_ID]["pdf_sha256"] != "0" * 64


def test_changed_config_triggers_reprocess(pdf_file: Path) -> None:
    repo = FakeRepository()
    digest = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": digest,
        "status": "completed",
    }
    old_config = dict(CONFIG)
    old_config["chunk_size"] = 256
    repo.chunks[PAPER_ID] = [{**_chunks()[0], "chunking_config": old_config}]
    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "completed"
    assert repo.replace_chunks  # type: ignore[truthy-function]
    assert repo.replace_calls == 1


def test_extraction_failure_preserves_previous_chunks(pdf_file: Path) -> None:
    repo = FakeRepository()
    prior = [{**_chunks()[0], "chunking_config": dict(CONFIG)}]
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": "1" * 64,
        "status": "completed",
    }
    repo.chunks[PAPER_ID] = list(prior)

    def boom(_path: Path) -> dict[str, Any]:
        raise RuntimeError("extract failed")

    service = _service(repo, pdf_file, extract_pdf_fn=boom)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "failed"
    assert "extract failed" in (result.error or "")
    assert repo.papers[PAPER_ID]["status"] == "failed"
    assert repo.chunks[PAPER_ID] == prior
    assert repo.replace_calls == 0


def test_empty_chunk_output_rejected(pdf_file: Path) -> None:
    repo = FakeRepository()
    prior = [{**_chunks()[0], "chunking_config": dict(CONFIG)}]
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "status": "new",
    }
    repo.chunks[PAPER_ID] = list(prior)

    service = _service(
        repo,
        pdf_file,
        chunk_pages_fn=lambda *_a, **_k: [],
    )
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "failed"
    assert "no chunks" in (result.error or "").lower()
    assert repo.papers[PAPER_ID]["status"] == "failed"
    assert repo.chunks[PAPER_ID] == prior
    assert repo.replace_calls == 0


def test_failed_paper_is_retried(pdf_file: Path) -> None:
    repo = FakeRepository()
    digest = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": digest,
        "status": "failed",
    }
    repo.chunks[PAPER_ID] = [{**_chunks()[0], "chunking_config": dict(CONFIG)}]
    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "completed"
    assert repo.papers[PAPER_ID]["status"] == "completed"
    assert repo.replace_calls == 1


def test_ingest_result_type(pdf_file: Path) -> None:
    repo = FakeRepository()
    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert isinstance(result, IngestResult)


def test_missing_pdf_does_not_mark_completed_paper_failed(pdf_file: Path) -> None:
    repo = FakeRepository()
    digest = hashlib.sha256(pdf_file.read_bytes()).hexdigest()
    prior_chunks = [{**_chunks()[0], "chunking_config": dict(CONFIG)}]
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": "missing.pdf",
        "pdf_sha256": digest,
        "status": "completed",
    }
    repo.chunks[PAPER_ID] = list(prior_chunks)

    service = _service(repo, pdf_file)
    result = service.ingest_paper(_catalog("missing.pdf"))
    assert result.outcome == "failed"
    assert result.reason == "pre_processing"
    assert repo.mark_failed_calls == 0
    assert repo.papers[PAPER_ID]["status"] == "completed"
    assert repo.papers[PAPER_ID]["pdf_sha256"] == digest
    assert repo.chunks[PAPER_ID] == prior_chunks


def test_chunker_exception_leaves_previous_chunks_unchanged(pdf_file: Path) -> None:
    repo = FakeRepository()
    prior = [{**_chunks()[0], "chunking_config": dict(CONFIG)}]
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": "1" * 64,
        "status": "completed",
    }
    repo.chunks[PAPER_ID] = list(prior)

    def boom_chunker(*_a: Any, **_k: Any) -> list[dict[str, Any]]:
        raise RuntimeError("chunker exploded")

    service = _service(repo, pdf_file, chunk_pages_fn=boom_chunker)
    result = service.ingest_paper(_catalog(pdf_file.name))
    assert result.outcome == "failed"
    assert result.reason == "during_processing"
    assert result.chunk_count == 0
    assert repo.papers[PAPER_ID]["status"] == "failed"
    assert repo.chunks[PAPER_ID] == prior
    assert repo.replace_calls == 0


def test_mark_completed_failure_after_replace_is_retryable(pdf_file: Path) -> None:
    repo = FakeRepository()
    old_digest = "0" * 64
    prior = [
        {
            **_chunks()[0],
            "chunk_id": f"{PAPER_ID}_chunk_old",
            "text": "old chunk text",
            "chunking_config": dict(CONFIG),
        }
    ]
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "pdf_sha256": old_digest,
        "status": "completed",
    }
    repo.chunks[PAPER_ID] = list(prior)
    repo.fail_mark_completed = True

    service = _service(repo, pdf_file)
    failed = service.ingest_paper(_catalog(pdf_file.name))
    assert failed.outcome == "failed"
    assert failed.reason == "after_chunk_persist"
    assert failed.chunk_count == 1
    assert repo.replace_calls == 1
    assert repo.papers[PAPER_ID]["status"] == "failed"
                                                                              
    assert repo.papers[PAPER_ID]["pdf_sha256"] == old_digest
    assert repo.chunks[PAPER_ID][0]["chunk_id"] == f"{PAPER_ID}_chunk_001"

    repo.fail_mark_completed = False
    recovered = service.ingest_paper(_catalog(pdf_file.name))
    assert recovered.outcome == "completed"
    assert repo.papers[PAPER_ID]["status"] == "completed"
    assert repo.papers[PAPER_ID]["pdf_sha256"] == hashlib.sha256(
        pdf_file.read_bytes()
    ).hexdigest()
    assert recovered.chunk_count == 1


def test_retry_after_failed_ingestion_completes(pdf_file: Path) -> None:
    repo = FakeRepository()
    repo.papers[PAPER_ID] = {
        "id": PAPER_ID,
        "title": "AdaLoRA",
        "authors": ["A"],
        "pdf_path": pdf_file.name,
        "status": "new",
    }

    def boom(_path: Path) -> dict[str, Any]:
        raise RuntimeError("extract failed once")

    service = _service(repo, pdf_file, extract_pdf_fn=boom)
    first = service.ingest_paper(_catalog(pdf_file.name))
    assert first.outcome == "failed"
    assert repo.papers[PAPER_ID]["status"] == "failed"

    service = _service(repo, pdf_file)                         
    second = service.ingest_paper(_catalog(pdf_file.name))
    assert second.outcome == "completed"
    assert repo.papers[PAPER_ID]["status"] == "completed"
    assert second.chunk_count == 1
