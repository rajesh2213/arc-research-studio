"""Deterministic local PEFT retrieve → assess chain against prepared catalog rows."""

from __future__ import annotations

import json
from pathlib import Path

from agents.evidence_refinement import assess_required_evidence, extract_evidence_records
from config.workspace import init_workspace, validate_config
from ingestion.peft_workspace_corpus import prepare_peft_workspace_corpus
from retrieval.facade import RetrievalFacade
from retrieval.keyword_search import KeywordSearch
from tools.wrappers import retrieve_evidence

REPO = Path(__file__).resolve().parents[2]


def test_local_peft_passages_reach_assessor(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    root.mkdir()
    (root / "corpus").mkdir()
    (root / "corpus" / "chunk_catalog.jsonl").write_text("", encoding="utf-8")
    init_workspace(
        root,
        validate_config(
            {
                "schema_version": 1,
                "permissions": {"datasets": []},
                "corpus": {"catalog": "corpus/chunk_catalog.jsonl"},
            }
        ),
        overwrite=True,
    )
    prepared = prepare_peft_workspace_corpus(root, repo_root=REPO)
    assert prepared["ok"] is True

    chunks = [
        json.loads(line)
        for line in (root / "corpus" / "chunk_catalog.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    facade = RetrievalFacade(keyword=KeywordSearch(chunks))
    tool = retrieve_evidence(
        "How does LoRA inject low-rank updates into frozen pretrained weights?",
        facade,
        top_k=5,
    )
    assert tool["ok"] is True
    assert tool["found"] is True
    assert tool["retrieval_mode_selected"] == "bm25"
    assert tool["source_count"] >= 1
    assert any(row.get("paper_id") == "lora_2021" for row in tool["evidence"])

    envelope = {"tool": "retrieve_evidence", "ok": True, "result": tool}
    extracted = extract_evidence_records(
        [envelope],
        [{"query": "LoRA low-rank", "round": 1}],
    )
    assessment = assess_required_evidence(
        ["low-rank adaptation of frozen pretrained weights"],
        extracted["chunks"],
        rounds_completed=1,
    )
    assert assessment["sufficient"] is True
    assert assessment["covered"]
