"""Unit tests for tools.wrappers.search_papers (local catalog only)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import tools.wrappers as wrappers
from tools.wrappers import search_papers


@pytest.fixture(autouse=True)
def clear_catalog_cache() -> None:
    wrappers._paper_catalog = None
    yield
    wrappers._paper_catalog = None


def test_valid_query_matches_title_and_preserves_catalog_metadata() -> None:
    result = search_papers("low-rank adaptation")

    assert result["ok"] is True
    assert result["found"] is True
    assert result["error"] is None
    ids = [paper["id"] for paper in result["papers"]]
    assert ids == ["lora_2021", "DoRA_2024"]
    lora = result["papers"][0]
    assert lora["title"] == "LoRA: Low-Rank Adaptation of Large Language Models"
    assert lora["authors"] == ["Edward J. Hu", "Yelong Shen"]
    assert lora["arxiv_id"] == "2106.09685"
    assert lora["doi"] == "10.48550/arXiv.2106.09685"
    assert "abstract" not in lora


def test_match_is_case_insensitive_across_id_author_and_arxiv() -> None:
    by_id = search_papers("ADALORA_2023")
    by_author = search_papers("dettmers")
    by_arxiv = search_papers("2402.09353")

    assert [paper["id"] for paper in by_id["papers"]] == ["AdaLoRA_2023"]
    assert [paper["id"] for paper in by_author["papers"]] == ["QLoRA_2023"]
    assert [paper["id"] for paper in by_arxiv["papers"]] == ["DoRA_2024"]


def test_results_follow_catalog_order_and_honor_limit() -> None:
    result = search_papers("lora", limit=2)

    assert [paper["id"] for paper in result["papers"]] == ["lora_2021", "AdaLoRA_2023"]


@pytest.mark.parametrize("limit", [1, 10])
def test_limit_boundaries_are_accepted(limit: int) -> None:
    result = search_papers("lora", limit=limit)

    assert result["ok"] is True
    assert len(result["papers"]) == (1 if limit == 1 else 3)


@pytest.mark.parametrize("query", ["", "   ", "\t\n"])
def test_blank_query_rejected_without_reading_catalog(query: str, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_read(path: Path) -> str:
        raise AssertionError("catalog should not be read")

    monkeypatch.setattr(wrappers, "_read_catalog_text", fail_read)

    result = search_papers(query)

    assert result == {
        "ok": False,
        "found": False,
        "papers": None,
        "error": "Query is required",
    }


@pytest.mark.parametrize("limit", [0, -1, 11, 1.5, "5", None, True, False])
def test_invalid_limit_rejected_without_reading_catalog(
    limit: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_read(path: Path) -> str:
        raise AssertionError("catalog should not be read")

    monkeypatch.setattr(wrappers, "_read_catalog_text", fail_read)

    result = search_papers("lora", limit=limit)  # type: ignore[arg-type]

    assert result == {
        "ok": False,
        "found": False,
        "papers": None,
        "error": "Limit must be a positive integer between 1 and 10",
    }


def test_no_matches_is_a_successful_empty_search() -> None:
    result = search_papers("not-in-the-catalog")

    assert result["ok"] is True
    assert result["found"] is False
    assert result["papers"] == []
    assert result["error"] is None
    assert result["evidence_span_ids"] == []
    assert result["evidence_store"]["counts"]["spans"] == 0
    assert result["evidence_store_fingerprint"]


def _valid_paper(**overrides: object) -> dict[str, object]:
    paper: dict[str, object] = {
        "id": "paper_ok",
        "title": "A valid paper",
        "authors": ["Ada Lovelace"],
    }
    paper.update(overrides)
    return paper


@pytest.mark.parametrize(
    "record",
    [
        {"id": "  ", "title": "Missing id", "authors": ["Ada Lovelace"]},
        {"id": "paper_ok", "title": "", "authors": ["Ada Lovelace"]},
        {"id": "paper_ok", "title": "Missing authors"},
        {"id": "paper_ok", "title": "Bad authors", "authors": "Ada Lovelace"},
        {"id": "paper_ok", "title": "Bad author entry", "authors": ["Ada", ""]},
        {"id": "paper_ok", "title": "Bad doi", "authors": ["Ada"], "doi": 123},
        {
            "id": "paper_ok",
            "title": "Nested metadata",
            "authors": ["Ada"],
            "metadata": {"note": "shared"},
        },
    ],
)
def test_one_malformed_record_rejects_the_whole_catalog(
    record: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = [_valid_paper(id="paper_kept", title="Kept paper about LoRA"), record]
    path = tmp_path / "papers.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(wrappers, "_PAPERS_PATH", path)

    result = search_papers("lora")

    assert result == {
        "ok": False,
        "found": False,
        "papers": None,
        "error": "Error searching papers",
    }
    assert wrappers._paper_catalog is None


def test_returned_authors_list_does_not_alias_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = {"count": 0}
    original = wrappers._read_catalog_text

    def counting_read(path: Path) -> str:
        reads["count"] += 1
        return original(path)

    monkeypatch.setattr(wrappers, "_read_catalog_text", counting_read)

    first = search_papers("QLoRA")
    first["papers"][0]["authors"].append("Mutated Author")
    second = search_papers("QLoRA")

    assert reads["count"] == 1
    assert second["papers"][0]["authors"] == [
        "Tim Dettmers",
        "Artidoro Pagnoni",
        "Ari Holtzman",
        "Luke Zettlemoyer",
    ]
    assert first["papers"][0] is not second["papers"][0]
    assert first["papers"][0]["authors"] is not second["papers"][0]["authors"]


def test_catalog_is_cached_and_not_modified(monkeypatch: pytest.MonkeyPatch) -> None:
    reads = {"count": 0}
    original = wrappers._read_catalog_text

    def counting_read(path: Path) -> str:
        reads["count"] += 1
        return original(path)

    monkeypatch.setattr(wrappers, "_read_catalog_text", counting_read)

    first = search_papers("QLoRA")
    first["papers"][0]["title"] = "mutated"
    second = search_papers("QLoRA")

    assert reads["count"] == 1
    assert second["papers"][0]["title"] == "QLoRA: Efficient Finetuning of Quantized LLMs"


def test_abstract_is_searched_only_when_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = [
        {
            "id": "paper_abs",
            "title": "Unrelated title",
            "authors": ["Ada Lovelace"],
            "abstract": "Quantized low-bit finetuning notes",
        }
    ]
    path = tmp_path / "papers.json"
    path.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.setattr(wrappers, "_PAPERS_PATH", path)

    result = search_papers("quantized low-bit")

    assert result["found"] is True
    assert result["papers"][0]["id"] == "paper_abs"
    assert result["papers"][0]["abstract"] == "Quantized low-bit finetuning notes"


@pytest.mark.parametrize(
    "payload",
    [
        {"papers": []},
        ["not-a-paper"],
        [{"id": "ok"}, "broken"],
    ],
)
def test_malformed_catalog_is_an_execution_error(
    payload: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "papers.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(wrappers, "_PAPERS_PATH", path)

    result = search_papers("lora")

    assert result == {
        "ok": False,
        "found": False,
        "papers": None,
        "error": "Error searching papers",
    }
    assert wrappers._paper_catalog is None


def test_unreadable_catalog_is_a_safe_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    missing = tmp_path / "missing.json"
    monkeypatch.setattr(wrappers, "_PAPERS_PATH", missing)

    def explode_read(_path: Path) -> str:
        raise RuntimeError(secret)

    monkeypatch.setattr(wrappers, "_read_catalog_text", explode_read)

    result = search_papers("lora")

    assert result["ok"] is False
    assert result["found"] is False
    assert result["papers"] is None
    assert secret not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Error searching papers" in caplog.text
    assert result["error"] == "Error searching papers"
    assert str(missing) not in str(result)
    assert "FileNotFoundError" not in str(result)
