"""PEFT workspace corpus preparation and BM25 provenance checks (W9 )."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.workspace import init_workspace, load_workspace, validate_config
from ingestion.peft_workspace_corpus import (
    PEFT_PAPER_IDS,
    peft_papers,
    prepare_peft_workspace_corpus,
    verify_pdf_matches_catalog,
)
from retrieval.facade import RetrievalFacade
from retrieval.keyword_search import KeywordSearch
from tools.wrappers import retrieve_evidence


REPO = Path(__file__).resolve().parents[2]


def _minimal_workspace(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "corpus").mkdir(exist_ok=True)
    (root / "corpus" / "chunk_catalog.jsonl").write_text("", encoding="utf-8")
    config = validate_config(
        {
            "schema_version": 1,
            "permissions": {"datasets": []},
            "corpus": {"catalog": "corpus/chunk_catalog.jsonl"},
        }
    )
    init_workspace(root, config, overwrite=True)
    return root


def test_catalog_pdfs_match_four_peft_papers() -> None:
    papers = peft_papers()
    assert [p["id"] for p in papers] == list(PEFT_PAPER_IDS)
    for paper in papers:
        path = verify_pdf_matches_catalog(paper, repo_root=REPO)
        assert path.is_file()
        assert path.stat().st_size > 1000


def test_prepare_indexes_four_papers_with_page_provenance(tmp_path: Path) -> None:
    root = _minimal_workspace(tmp_path / "ws")
    result = prepare_peft_workspace_corpus(root, repo_root=REPO)
    assert result["ok"] is True
    assert set(result["catalog"]["papers_indexed"]) == set(PEFT_PAPER_IDS)
    assert result["catalog"]["peft_rows"] >= 4

    # Idempotent re-run
    again = prepare_peft_workspace_corpus(root, repo_root=REPO)
    assert again["ok"] is True
    assert again["catalog"]["peft_rows"] == result["catalog"]["peft_rows"]
    for item in again["indexed"]:
        assert item["outcome"] in {"unchanged", "indexed"}
        assert item["status"] == "indexed"

    catalog_path = root / "corpus" / "chunk_catalog.jsonl"
    rows = [json.loads(line) for line in catalog_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    peft_rows = [row for row in rows if row.get("paper_id") in PEFT_PAPER_IDS]
    assert peft_rows
    for row in peft_rows:
        assert isinstance(row.get("text"), str) and len(row["text"].strip()) > 40
        assert row.get("content_kind") == "full_text"
        assert row.get("page_start") is not None
        assert row.get("arxiv_id")
        assert row.get("source_sha256")
        assert row.get("chunk_id")


@pytest.mark.parametrize(
    "query,expected_paper",
    [
        ("low-rank update matrices frozen weights", "lora_2021"),
        ("quantized fine-tuning memory efficiency", "QLoRA_2023"),
        ("adaptive rank allocation parameter budget", "AdaLoRA_2023"),
        ("weight decomposition magnitude direction", "DoRA_2024"),
    ],
)
def test_bm25_queries_return_correct_paper_passages(
    tmp_path: Path, query: str, expected_paper: str
) -> None:
    root = _minimal_workspace(tmp_path / "ws")
    prepare_peft_workspace_corpus(root, repo_root=REPO)
    catalog_path = root / "corpus" / "chunk_catalog.jsonl"
    chunks = [
        json.loads(line)
        for line in catalog_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    facade = RetrievalFacade(keyword=KeywordSearch(chunks))
    hits = facade.retrieve(query, top_k=5, mode="hybrid_rrf_rerank")
    assert hits, f"expected passages for {query!r}"
    assert facade.last_selection["selected"] == "bm25"
    paper_ids = {hit.get("paper_id") for hit in hits}
    assert expected_paper in paper_ids
    top = next(hit for hit in hits if hit.get("paper_id") == expected_paper)
    assert top.get("page_start") is not None
    assert isinstance(top.get("text"), str) and len(top["text"]) > 40

    tool = retrieve_evidence(query, facade, top_k=5)
    assert tool["ok"] is True
    assert tool["found"] is True
    assert tool["source_count"] >= 1
    assert tool["retrieval_mode_selected"] == "bm25"
    assert tool["outcome"] == "passages_retrieved"
