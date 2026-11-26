""" — report/surface refuse inference-as-published."""

from __future__ import annotations

from agents.research_report import assemble_research_report
from agents.research_surface import project_research_surface


def test_report_labels_unspanned_claims_as_inference_not_supported() -> None:
    report = assemble_research_report(
        project="lab",
        status={"run_id": "run-p60", "lifecycle": "completed", "state": "idle", "stop_reason": "complete"},
        stored={"question": "Compare LoRA", "lifecycle": "completed"},
        artifacts={},
        checkpoint={
            "question": "Compare LoRA",
            "claims": [
                {
                    "claim_id": "claim-1",
                    "text": "LoRA reduces trainable parameters.",
                    "support_status": "supported",
                    "cited_references": ["chunk-1"],
                    "supporting_references": ["chunk-1"],
                    "contradicting_references": [],
                    "basis": "citation only",
                    "verification": "citation_only",
                },
                {
                    "claim_id": "claim-2",
                    "text": "Passage states low-rank adaptation.",
                    "support_status": "supported",
                    "cited_references": ["chunk-1"],
                    "supporting_references": ["chunk-1"],
                    "evidence_span_ids": ["span-retrieve-abc"],
                    "basis": "quoted",
                    "verification": "quoted_in_source",
                },
            ],
            "evidence": [
                {
                    "tool": "retrieve_evidence",
                    "ok": True,
                    "result": {
                        "ok": True,
                        "found": True,
                        "evidence": [
                            {
                                "paper_id": "lora_2021",
                                "chunk_id": "chunk-1",
                                "text": "We propose low-rank adaptation.",
                                "evidence_span_id": "span-retrieve-abc",
                            }
                        ],
                        "evidence_span_ids": ["span-retrieve-abc"],
                    },
                }
            ],
        },
        events=[],
    )
    by_id = {item["claim_id"]: item for item in report["claims"]}
    assert by_id["claim-1"]["is_inference"] is True
    assert by_id["claim-1"]["presented_as"] == "inference"
    assert by_id["claim-1"]["category"] == "insufficient"
    assert by_id["claim-2"]["is_inference"] is False
    assert by_id["claim-2"]["presented_as"] == "evidence_backed_claim"
    assert by_id["claim-2"]["evidence_span_ids"] == ["span-retrieve-abc"]

    surface = report["product_surface"]
    assert surface["claim_honesty"]["inference_as_published_refused"] is True
    assert surface["claim_honesty"]["every_claim_has_spans_or_inference_label"] is True
    assert surface["claim_honesty"]["violations"] == []


def test_surface_rewrites_raw_mislabeled_claims() -> None:
    surface = project_research_surface(
        status={"lifecycle": "completed"},
        artifacts={},
        report={
            "claims": [
                {
                    "claim_id": "x",
                    "text": "Fake published",
                    "category": "supported",
                    "is_inference": True,
                    "presented_as": "published_evidence",
                    "evidence_classes": ["published_extraction"],
                }
            ]
        },
    )
    claim = surface["claim_honesty"]["claims"][0]
    assert claim["presented_as"] == "inference"
    assert claim["evidence_classes"] == ["inference"]
    assert surface["claim_honesty"]["every_claim_has_spans_or_inference_label"] is True
