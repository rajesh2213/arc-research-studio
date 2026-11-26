from __future__ import annotations

from evaluation.answer_evaluator import AnswerEvaluator
from evaluation.answer_metrics import (
    answer_schema_validity,
    citation_correctness,
    claim_groundedness,
    normalize_answer_output,
)


def test_citation_correctness_requires_retrieved_chunk():
    chunks = [
        {
            "chunk_id": "c1",
            "paper_id": "p1",
            "paper_title": "P1",
            "page_start": 1,
            "page_end": 2,
            "text": "LoRA freezes pretrained weights",
        }
    ]
    claims = [
        {
            "text": "LoRA freezes weights",
            "citations": [
                {
                    "chunk_id": "c1",
                    "paper_id": "p1",
                    "page_start": 1,
                    "page_end": 2,
                },
                {"chunk_id": "missing", "paper_id": "p1", "page_start": 1, "page_end": 1},
            ],
        }
    ]
    result = citation_correctness(claims, chunks)
    assert result["total_citations"] == 2
    assert result["valid_citations"] == 1
    assert result["citation_validity"] == 0.5


def test_claim_groundedness_supported_and_zero_claims():
    chunks = [
        {
            "chunk_id": "c1",
            "paper_id": "p1",
            "text": "QLoRA uses 4-bit NF4 quantization and double quantization",
        }
    ]
    claims = [
        {
            "text": "QLoRA uses NF4 quantization",
            "citations": [{"chunk_id": "c1", "support": "4-bit NF4 quantization"}],
        }
    ]
    grounded = claim_groundedness(claims, chunks)
    assert grounded["supported"] == 1
    assert grounded["zero_claim_answer"] is False

    empty = claim_groundedness([], chunks)
    assert empty["zero_claim_answer"] is True
    assert empty["supported_ratio"] is None


def test_arc_schema_validity_and_normalize():
    output = {
        "answer": "QLoRA reduces memory with 4-bit quantization.",
        "citations": [
            {
                "paper_ref": "QLoRA_2023",
                "chunk_id": "c1",
                "page_start": 1,
                "page_end": 1,
                "support": "4-bit",
            }
        ],
        "reported_findings": ["QLoRA uses 4-bit NF4 quantization"],
        "interpretation": [],
        "evidence_sufficient": True,
        "evidence_gaps": [],
        "disagreements": [],
    }
    assert answer_schema_validity(output)["valid"] is True
    normalized = normalize_answer_output(output)
    assert len(normalized["claims"]) == 1
    assert normalized["insufficient_evidence"] is False


def test_answer_evaluator_abstention():
    evaluator = AnswerEvaluator()
    output = {
        "answer": "Insufficient evidence.",
        "citations": [],
        "reported_findings": [],
        "evidence_sufficient": False,
        "evidence_gaps": ["no CRISPR evidence"],
        "disagreements": [],
    }
    result = evaluator.evaluate(output, retrieved_chunks=[], answerable=False)
    assert result["abstention"]["correct"] is True
    assert result["claim_groundedness"]["zero_claim_answer"] is True
