"""Unit tests for tools.wrappers.get_paper_details (no PostgreSQL)."""

from __future__ import annotations

from typing import Any

import pytest

from tools.wrappers import get_paper_details


PAPER_ID = "AdaLoRA_2023"


def _paper(**overrides: Any) -> dict[str, Any]:
    paper = {
        "id": PAPER_ID,
        "title": "AdaLoRA: Adaptive Budget Allocation",
        "authors": ["Author A", "Author B"],
        "published_at": "2023-03-18",
        "doi": "10.48550/arXiv.2303.10512",
        "arxiv_id": "2303.10512",
        "source_url": "https://arxiv.org/abs/2303.10512",
        "pdf_path": "datasets/research/pdfs/AdaLoRA.pdf",
        "pdf_sha256": "a" * 64,
        "status": "completed",
    }
    paper.update(overrides)
    return paper


class FakePaperRepository:
    def __init__(
        self,
        paper: dict[str, Any] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self._paper = paper
        self._error = error
        self.calls: list[str] = []

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        self.calls.append(paper_id)
        if self._error is not None:
            raise self._error
        return self._paper


def test_found_paper_preserves_metadata() -> None:
    paper = _paper()
    repo = FakePaperRepository(paper)

    result = get_paper_details(PAPER_ID, repo)

    assert result == {
        "ok": True,
        "found": True,
        "paper": paper,
        "error": None,
    }
    assert result["paper"] is paper
    assert repo.calls == [PAPER_ID]


def test_missing_paper_returns_not_found() -> None:
    repo = FakePaperRepository(None)

    result = get_paper_details(PAPER_ID, repo)

    assert result == {
        "ok": True,
        "found": False,
        "paper": None,
        "error": None,
    }
    assert repo.calls == [PAPER_ID]


@pytest.mark.parametrize("paper_id", ["", "   ", "\t\n"])
def test_blank_paper_id_rejected_before_repository(paper_id: str) -> None:
    repo = FakePaperRepository(_paper())

    result = get_paper_details(paper_id, repo)

    assert result == {
        "ok": False,
        "found": False,
        "paper": None,
        "error": "Paper ID is required",
    }
    assert repo.calls == []


def test_repository_exception_returns_safe_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    repo = FakePaperRepository(error=RuntimeError(secret))

    result = get_paper_details(PAPER_ID, repo)

    assert result == {
        "ok": False,
        "found": False,
        "paper": None,
        "error": "Error getting paper details",
    }
    assert secret not in str(result)
    assert "RuntimeError" not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Error getting paper details" in caplog.text
    assert repo.calls == [PAPER_ID]


def test_surrounding_whitespace_is_stripped_before_lookup() -> None:
    paper = _paper()
    repo = FakePaperRepository(paper)

    result = get_paper_details(f"  {PAPER_ID}\n", repo)

    assert result["ok"] is True
    assert result["found"] is True
    assert result["paper"] == paper
    assert result["error"] is None
    assert repo.calls == [PAPER_ID]
