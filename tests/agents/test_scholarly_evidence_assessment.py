"""Research-graph evidence assessment over materialized scholarly passages."""

from __future__ import annotations

from agents.evidence_refinement import assess_required_evidence, extract_evidence_records


def test_scholarly_passages_can_satisfy_requirements_without_titles() -> None:
    envelope = {
        "tool": "federated_scholarly_search",
        "ok": True,
        "result": {
            "ok": True,
            "found": True,
            "papers": [
                {
                    "id": "arxiv:2106.09685",
                    "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                }
            ],
            "passages": [
                {
                    "chunk_id": "arxiv:2106.09685:0001:abcd",
                    "paper_id": "arxiv:2106.09685",
                    "paper_title": "LoRA: Low-Rank Adaptation of Large Language Models",
                    "text": (
                        "LoRA freezes the pre-trained model weights and injects trainable "
                        "rank decomposition matrices into each layer."
                    ),
                    "content_kind": "full_text",
                    "page_start": 2,
                    "page_end": 2,
                }
            ],
        },
    }
    extracted = extract_evidence_records([envelope], [{"query": "LoRA", "round": 1}])
    assert len(extracted["chunks"]) == 1
    assert extracted["chunks"][0]["content_kind"] == "full_text"
    assessment = assess_required_evidence(
        ["trainable rank decomposition matrices and frozen pre-trained weights"],
        extracted["chunks"],
        rounds_completed=1,
    )
    assert assessment["sufficient"] is True


def test_metadata_papers_alone_remain_insufficient() -> None:
    envelope = {
        "tool": "federated_scholarly_search",
        "ok": True,
        "result": {
            "ok": True,
            "found": True,
            "papers": [
                {
                    "id": "arxiv:2106.09685",
                    "title": "LoRA: Low-Rank Adaptation of Large Language Models",
                }
            ],
            "passages": [],
        },
    }
    extracted = extract_evidence_records([envelope], [{"query": "LoRA", "round": 1}])
    assert extracted["chunks"] == []
    assessment = assess_required_evidence(
        ["trainable rank decomposition matrices"],
        extracted["chunks"],
        rounds_completed=1,
    )
    assert assessment["sufficient"] is False
    assert assessment["missing"]
