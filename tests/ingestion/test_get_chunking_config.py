"""Offline tests for ResearchCorpusRepository.get_chunking_config."""

from __future__ import annotations

from unittest.mock import MagicMock

from ingestion.repository import ResearchCorpusRepository


def _repo_with_chunk_rows(configs: list[dict | None]) -> ResearchCorpusRepository:
    rows = []
    for index, config in enumerate(configs):
        row = MagicMock()
        row.id = f"paper_chunk_{index:03d}"
        row.chunking_config = config
        rows.append(row)

    session = MagicMock()
    session.scalars.return_value.all.return_value = rows
    cm = MagicMock()
    cm.__enter__.return_value = session
    cm.__exit__.return_value = None
    factory = MagicMock()
    factory.return_value = cm
    return ResearchCorpusRepository(factory)


def test_returns_none_when_no_chunks() -> None:
    repo = _repo_with_chunk_rows([])
    assert repo.get_chunking_config("paper") is None


def test_returns_shared_config_when_all_agree() -> None:
    config = {"chunk_size": 512, "overlap": 64, "strategy": "fixed_size"}
    repo = _repo_with_chunk_rows([config, dict(config), dict(config)])
    assert repo.get_chunking_config("paper") == config


def test_returns_none_when_configs_disagree() -> None:
    repo = _repo_with_chunk_rows(
        [
            {"chunk_size": 512, "overlap": 64},
            {"chunk_size": 256, "overlap": 64},
        ]
    )
    assert repo.get_chunking_config("paper") is None


def test_returns_none_when_config_not_dict() -> None:
    repo = _repo_with_chunk_rows([{"chunk_size": 512}, "bad"])  # type: ignore[list-item]
    assert repo.get_chunking_config("paper") is None
