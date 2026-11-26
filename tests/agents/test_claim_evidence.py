"""Deterministic claim labels. Fixtures are not scientific findings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agents.claim_evidence import CLAIM_ANALYSIS_FAILED, UNSUPPORTED_REFERENCE, assess_claims, uncertainty_summary
from agents.research_schemas import ResearchClaim


def _envelope(chunks: list[dict[str, str]]) -> list[dict[str, object]]:
    return [
        {
            "tool": "retrieve_evidence",
            "ok": True,
            "result": {"ok": True, "found": True, "evidence": chunks, "error": None},
            "error": None,
        }
    ]


def _synthesis(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "methods": ["Low-rank adaptation"],
        "agreements": [],
        "contradictions": [],
        "limitations": [],
        "evidence_references": ["lora_2021_chunk_001"],
        "claims": [],
    }
    payload.update(overrides)
    return payload


def _chunk(chunk_id: str, text: str, paper_id: str = "lora_2021") -> dict[str, str]:
    return {"paper_id": paper_id, "chunk_id": chunk_id, "text": text}


def test_quoted_claim_cites_the_retrieved_chunk() -> None:
    claims = assess_claims(
        _synthesis(),
        _envelope([_chunk("lora_2021_chunk_001", "We propose low-rank adaptation.")]),
    )

    quoted = claims[0]
    assert quoted.claim_id == "claim-001"
    assert quoted.text == "Low-rank adaptation"
    assert quoted.support_status == "supported"
    assert quoted.verification == "quoted_in_source"
    assert "lora_2021_chunk_001" in quoted.supporting_references
    assert quoted.contradicting_references == []
    assert "does not establish entailment" in quoted.basis


def test_unknown_claim_reference_is_rejected() -> None:
    draft = ResearchClaim(
        claim_id="claim-extra",
        text="A shared budget was used.",
        support_status="supported",
        supporting_references=["fabricated_chunk"],
        basis="Draft.",
        verification="citation_only",
    )

    with pytest.raises(ValueError, match=UNSUPPORTED_REFERENCE):
        assess_claims(
            _synthesis(claims=[draft.model_dump()]),
            _envelope([_chunk("lora_2021_chunk_001", "We propose low-rank adaptation.")]),
        )


def test_negation_conflict_keeps_both_sources() -> None:
    claims = assess_claims(
        _synthesis(
            agreements=["LoRA reduces trainable parameters."],
            evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001"],
        ),
        _envelope(
            [
                _chunk("lora_2021_chunk_001", "LoRA reduces trainable parameters."),
                _chunk(
                    "qlora_2023_chunk_001",
                    "LoRA does not reduce trainable parameters.",
                    paper_id="qlora_2023",
                ),
            ]
        ),
    )

    contested = next(claim for claim in claims if claim.text == "LoRA reduces trainable parameters.")
    assert contested.support_status == "contested"
    assert contested.verification == "negation_polarity"
    assert "lora_2021_chunk_001" in contested.supporting_references
    assert "qlora_2023_chunk_001" in contested.contradicting_references
    assert "does not decide which passage is correct" in contested.basis


def test_wording_difference_stays_unresolved() -> None:
    claims = assess_claims(
        _synthesis(
            methods=["Low-rank adaptation"],
            contradictions=["The papers differ about how LoRA reduces trainable parameters."],
            evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001"],
        ),
        _envelope(
            [
                _chunk("lora_2021_chunk_001", "LoRA reduces trainable parameters on one GPU."),
                _chunk(
                    "qlora_2023_chunk_001",
                    "LoRA reduces trainable parameters across several GPUs.",
                    paper_id="qlora_2023",
                ),
            ]
        ),
    )

    conflict = next(claim for claim in claims if claim.support_status == "unresolved")
    assert conflict.verification == "unresolved_wording"
    assert "lora_2021_chunk_001" in conflict.unresolved_references
    assert "qlora_2023_chunk_001" in conflict.unresolved_references
    assert conflict.supporting_references == []
    assert conflict.contradicting_references == []


def test_citation_without_claim_text_is_insufficient() -> None:
    claims = assess_claims(
        _synthesis(agreements=["The evaluation used a multilingual benchmark."]),
        _envelope([_chunk("lora_2021_chunk_001", "We propose low-rank adaptation.")]),
    )

    missing = next(claim for claim in claims if "multilingual" in claim.text)
    assert missing.support_status == "insufficient"
    assert missing.verification == "citation_only"
    assert missing.supporting_references == []
    assert missing.contradicting_references == []
    assert "lora_2021_chunk_001" in missing.cited_references
    assert "not entailment" in missing.basis


def test_supplied_support_status_is_not_trusted() -> None:
    draft = ResearchClaim(
        claim_id="claim-extra",
        text="The evaluation used a multilingual benchmark.",
        support_status="supported",
        supporting_references=["lora_2021_chunk_001"],
        basis="The model said this was supported.",
        verification="quoted_in_source",
    )
    claims = assess_claims(
        _synthesis(claims=[draft.model_dump()]),
        _envelope([_chunk("lora_2021_chunk_001", "We propose low-rank adaptation.")]),
    )

    checked = next(claim for claim in claims if claim.claim_id == "claim-extra")
    assert checked.support_status == "insufficient"
    assert "lora_2021_chunk_001" not in checked.supporting_references
    assert "lora_2021_chunk_001" in checked.cited_references


def test_malformed_claim_fails_closed() -> None:
    with pytest.raises(ValueError, match=CLAIM_ANALYSIS_FAILED):
        assess_claims(
            _synthesis(claims=[{"claim_id": "claim-extra", "text": "x", "support_status": "certain"}]),
            _envelope([_chunk("lora_2021_chunk_001", "We propose low-rank adaptation.")]),
        )
    with pytest.raises(ValidationError):
        ResearchClaim.model_validate(
            {
                "claim_id": "claim-extra",
                "text": "x",
                "support_status": "supported",
                "basis": "x",
                "verification": "citation_only",
                "confidence": 0.9,
            }
        )


def test_uncertainty_summary_has_no_probability() -> None:
    claims = assess_claims(
        _synthesis(agreements=["The evaluation used a multilingual benchmark."]),
        _envelope([_chunk("lora_2021_chunk_001", "We propose low-rank adaptation.")]),
    )

    summary = uncertainty_summary(claims)
    assert summary["supported"] >= 1
    assert summary["insufficient"] >= 1
    assert "claim-001" not in summary["open_claim_ids"]
    assert any(claim_id != "claim-001" for claim_id in summary["open_claim_ids"])
    assert summary["scale"] == "support_status is an evidence label, not a calibrated probability."
    assert "probability" not in summary
    assert all(isinstance(summary[name], int) for name in ("supported", "contested", "insufficient", "unresolved"))
