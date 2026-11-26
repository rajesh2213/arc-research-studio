"""Offline tests for ResearchCorpusRepository.get_chunks_by_ids."""

from __future__ import annotations

from unittest.mock import MagicMock

from ingestion.repository import ResearchCorpusRepository


def test_get_chunks_by_ids_batches_and_scopes_to_paper() -> None:
    row_a = MagicMock()
    row_a.id = "p_chunk_001"
    row_a.paper_id = "paper_a"
    row_a.section = "Intro"
    row_a.page_start = 1
    row_a.page_end = 1
    row_a.text = "hello"
    row_a.token_count = 1
    row_a.strategy = "fixed_size"
    row_a.chunking_config = {"chunk_size": 512}
    row_a.content_sha256 = "a" * 64

    session = MagicMock()
    session.scalars.return_value.all.return_value = [row_a]
    cm = MagicMock()
    cm.__enter__.return_value = session
    cm.__exit__.return_value = None
    factory = MagicMock()
    factory.return_value = cm

    repo = ResearchCorpusRepository(factory)
    found = repo.get_chunks_by_ids(
        "paper_a",
        ["p_chunk_001", "missing", "p_chunk_001"],
    )
    assert list(found) == ["p_chunk_001"]
    assert found["p_chunk_001"]["paper_id"] == "paper_a"
    assert found["p_chunk_001"]["page_start"] == 1

                                                
    session.scalars.assert_called_once()


def test_get_chunks_by_ids_empty_input() -> None:
    factory = MagicMock()
    repo = ResearchCorpusRepository(factory)
    assert repo.get_chunks_by_ids("paper_a", []) == {}
    factory.assert_not_called()
