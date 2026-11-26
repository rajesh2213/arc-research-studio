from __future__ import annotations

import pytest

from evaluation.contradiction_judge import ContradictionJudge


def test_validate_result_accepts_valid_payload():
    payload = {
        "conflict_status": "different_conditions",
        "sources_disagree": True,
        "answer_preserves_disagreement": True,
        "findings": [
            {
                "paper_id": "lora_2021",
                "chunk_id": "lora_2021_chunk_015",
                "claim": "LoRA often adapts Wq/Wv",
                "conditions": "GPT-3 attention ablations",
            },
            {
                "paper_id": "QLoRA_2023",
                "chunk_id": "QLoRA_2023_chunk_012",
                "claim": "Q/V-only LoRA fails to match 16-bit",
                "conditions": "LLaMA instruction tuning",
            },
        ],
        "explanation": "Different models and tasks; not a direct conflict.",
        "issues": [],
    }
    ContradictionJudge._validate_result(payload)


def test_validate_result_rejects_bad_status():
    with pytest.raises(ValueError, match="conflict_status"):
        ContradictionJudge._validate_result(
            {
                "conflict_status": "maybe",
                "sources_disagree": False,
                "answer_preserves_disagreement": True,
                "findings": [],
                "explanation": "x",
                "issues": [],
            }
        )


def test_validate_direct_conflict_and_no_conflict_shapes():
    for status in ("direct_conflict", "no_conflict", "uncertain"):
        ContradictionJudge._validate_result(
            {
                "conflict_status": status,
                "sources_disagree": status == "direct_conflict",
                "answer_preserves_disagreement": True,
                "findings": [],
                "explanation": "ok",
                "issues": [],
            }
        )


def test_init_requires_model(monkeypatch):
    monkeypatch.delenv("ARC_EVAL_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with pytest.raises(ValueError, match="ARC_EVAL_MODEL"):
        ContradictionJudge()


def test_init_requires_api_key(monkeypatch):
    monkeypatch.setenv("ARC_EVAL_MODEL", "gpt-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        ContradictionJudge()
