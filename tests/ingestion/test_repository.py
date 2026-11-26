"""Offline unit tests for ResearchCorpusRepository (no PostgreSQL writes)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from unittest.mock import MagicMock

import pytest

from ingestion.repository import ResearchCorpusRepository


PAPER_ID = "AdaLoRA_2023"


def _catalog_paper(**overrides: Any) -> dict[str, Any]:
    paper = {
        "id": PAPER_ID,
        "title": "AdaLoRA: Adaptive Budget Allocation",
        "authors": ["Author A", "Author B"],
        "published_at": "2023-03-18",
        "doi": " 10.48550/arXiv.2303.10512 ",
        "arxiv_id": " 2303.10512 ",
        "source_url": "https://arxiv.org/abs/2303.10512",
        "pdf_path": "datasets/research/pdfs/AdaLoRA.pdf",
    }
    paper.update(overrides)
    return paper


def _chunk(**overrides: Any) -> dict[str, Any]:
    chunk = {
        "chunk_id": f"{PAPER_ID}_chunk_001",
        "paper_id": PAPER_ID,
        "section": "Introduction",
        "page_start": 1,
        "page_end": 1,
        "text": "We propose AdaLoRA.",
        "token_count": 5,
        "strategy": "fixed_size",
    }
    chunk.update(overrides)
    return chunk


def _repo_with_session(
    *,
    paper_exists: bool = True,
    update_rowcount: int = 1,
) -> tuple[ResearchCorpusRepository, MagicMock, MagicMock]:
    session = MagicMock()
    session.get.return_value = object() if paper_exists else None
    execute_result = MagicMock()
    execute_result.rowcount = update_rowcount if paper_exists else 0
    session.execute.return_value = execute_result
    begin_cm = MagicMock()
    begin_cm.__enter__.return_value = session
    begin_cm.__exit__.return_value = None
    factory = MagicMock()
    factory.begin.return_value = begin_cm
                                                                      
    factory.return_value = begin_cm
    return ResearchCorpusRepository(factory), factory, session


class TestParseDate:
    def test_none_and_empty(self) -> None:
        assert ResearchCorpusRepository._parse_date(None) is None
        assert ResearchCorpusRepository._parse_date("") is None

    def test_iso_string_and_date_datetime(self) -> None:
        assert ResearchCorpusRepository._parse_date("2023-03-18") == date(2023, 3, 18)
        assert ResearchCorpusRepository._parse_date(date(2023, 3, 18)) == date(
            2023, 3, 18
        )
        assert ResearchCorpusRepository._parse_date(
            datetime(2023, 3, 18, 12, 0, 0)
        ) == date(2023, 3, 18)

    def test_invalid_type(self) -> None:
        with pytest.raises(ValueError, match="Invalid date"):
            ResearchCorpusRepository._parse_date(123)  # type: ignore[arg-type]


class TestUpsertPaper:
    def test_normalizes_identifiers_and_omits_status_hash(self) -> None:
        repo, factory, session = _repo_with_session()
        paper_id = repo.upsert_paper(_catalog_paper())
        assert paper_id == PAPER_ID
        factory.begin.assert_called_once()
        executed = session.execute.call_args[0][0]
        sql = str(executed)
                                                                       
                                                                                
        assert "DO UPDATE SET" in sql
        update_clause = sql.split("DO UPDATE SET", 1)[1]
        assert "status" not in update_clause
        assert "pdf_sha256" not in update_clause
        compiled = executed.compile(compile_kwargs={"literal_binds": False})
        params = compiled.params
        assert params["doi"] == "10.48550/arXiv.2303.10512"
        assert params["arxiv_id"] == "2303.10512"
        assert "pdf_sha256" not in params

    def test_rejects_bad_authors_and_missing_id(self) -> None:
        repo, factory, _session = _repo_with_session()
        with pytest.raises(ValueError, match="Paper ID"):
            repo.upsert_paper(_catalog_paper(id=" "))
        with pytest.raises(ValueError, match="Authors"):
            repo.upsert_paper(_catalog_paper(authors="not-a-list"))
        factory.begin.assert_not_called()


class TestReplaceChunks:
    def test_uses_chunk_id_key_from_chunker(self) -> None:
        repo, factory, session = _repo_with_session()
                                                               
        count = repo.replace_chunks(
            PAPER_ID,
            [_chunk(), _chunk(chunk_id=f"{PAPER_ID}_chunk_002", page_start=2, page_end=2)],
            chunking_config={"chunk_size": 512, "overlap": 64},
        )
        assert count == 2
        factory.begin.assert_called_once()
        session.execute.assert_called()
        session.add_all.assert_called_once()
        rows = session.add_all.call_args[0][0]
        assert rows[0].id == f"{PAPER_ID}_chunk_001"
        assert rows[1].id == f"{PAPER_ID}_chunk_002"

    def test_rejects_legacy_id_key_without_chunk_id(self) -> None:
        repo, factory, _session = _repo_with_session()
        bad = _chunk()
        bad.pop("chunk_id")
        bad["id"] = f"{PAPER_ID}_chunk_001"
        with pytest.raises(ValueError, match="Chunk ID is required"):
            repo.replace_chunks(PAPER_ID, [bad], chunking_config={})
        factory.begin.assert_not_called()

    def test_later_invalid_chunk_does_not_open_a_transaction(self) -> None:
        repo, factory, session = _repo_with_session()
        with pytest.raises(ValueError, match="invalid page range"):
            repo.replace_chunks(
                PAPER_ID,
                [
                    _chunk(),
                    _chunk(
                        chunk_id=f"{PAPER_ID}_chunk_002",
                        page_start=4,
                        page_end=1,
                    ),
                ],
                chunking_config={},
            )
        factory.begin.assert_not_called()
        session.add_all.assert_not_called()

    def test_repeated_replacement_uses_one_transaction_per_call(self) -> None:
        repo, factory, session = _repo_with_session()
        first = [
            _chunk(),
            _chunk(chunk_id=f"{PAPER_ID}_chunk_002", page_start=2, page_end=2),
        ]
        second = [
            _chunk(
                chunk_id=f"{PAPER_ID}_chunk_003",
                page_start=3,
                page_end=4,
                text="Replacement text.",
            )
        ]
        assert repo.replace_chunks(PAPER_ID, first, chunking_config={}) == 2
        assert repo.replace_chunks(PAPER_ID, second, chunking_config={}) == 1
        assert factory.begin.call_count == 2
        assert session.execute.call_count == 2
        assert session.add_all.call_count == 2
        latest = session.add_all.call_args[0][0]
        assert [row.id for row in latest] == [f"{PAPER_ID}_chunk_003"]
        assert latest[0].page_start == 3
        assert latest[0].page_end == 4
        assert latest[0].text == "Replacement text."

    def test_validation_completes_before_transaction(self) -> None:
        repo, factory, _session = _repo_with_session()
        with pytest.raises(ValueError, match="invalid page range"):
            repo.replace_chunks(
                PAPER_ID,
                [_chunk(page_start=3, page_end=1)],
                chunking_config={},
            )
        factory.begin.assert_not_called()

    def test_missing_paper_raises_inside_transaction(self) -> None:
        repo, factory, session = _repo_with_session(paper_exists=False)
        with pytest.raises(ValueError, match="does not exist"):
            repo.replace_chunks(PAPER_ID, [_chunk()], chunking_config={})
        factory.begin.assert_called_once()
        session.add_all.assert_not_called()

    def test_rejects_empty_chunks_and_paper_id_mismatch(self) -> None:
        repo, factory, _session = _repo_with_session()
        with pytest.raises(ValueError, match="Chunks are required"):
            repo.replace_chunks(PAPER_ID, [], chunking_config={})
        with pytest.raises(ValueError, match="invalid paper_id"):
            repo.replace_chunks(
                PAPER_ID,
                [_chunk(paper_id="other")],
                chunking_config={},
            )
        factory.begin.assert_not_called()


VALID_SHA256 = "a" * 64


class TestStatusTransitions:
    def test_set_processing_uses_rowcount(self) -> None:
        repo, factory, session = _repo_with_session(update_rowcount=1)
        assert repo.set_processing(PAPER_ID) == PAPER_ID
        factory.begin.assert_called_once()
        executed = session.execute.call_args[0][0]
        params = executed.compile(compile_kwargs={"literal_binds": False}).params
        assert params["status"] == "processing"

    def test_missing_paper_detected_via_rowcount(self) -> None:
        repo, factory, _session = _repo_with_session(update_rowcount=0)
        with pytest.raises(ValueError, match="does not exist"):
            repo.set_processing(PAPER_ID)
        with pytest.raises(ValueError, match="does not exist"):
            repo.mark_failed(PAPER_ID)
        factory.begin.assert_called()

    def test_mark_completed_requires_hex_sha256(self) -> None:
        repo, factory, _session = _repo_with_session()
        with pytest.raises(ValueError, match="PDF SHA-256 is required"):
            repo.mark_completed(PAPER_ID, " ")
        with pytest.raises(ValueError, match="64-character hexadecimal"):
            repo.mark_completed(PAPER_ID, "not-a-hash")
        with pytest.raises(ValueError, match="64-character hexadecimal"):
            repo.mark_completed(PAPER_ID, "g" * 64)
        factory.begin.assert_not_called()

    def test_mark_completed_normalizes_and_persists(self) -> None:
        repo, factory, session = _repo_with_session(update_rowcount=1)
        mixed = ("A" * 32) + ("b" * 32)
        assert repo.mark_completed(PAPER_ID, f"  {mixed}  ") == PAPER_ID
        factory.begin.assert_called_once()
        executed = session.execute.call_args[0][0]
        params = executed.compile(compile_kwargs={"literal_binds": False}).params
        assert params["pdf_sha256"] == mixed.lower()
        assert params["status"] == "completed"
