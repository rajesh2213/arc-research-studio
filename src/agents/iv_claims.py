"""IV-02: evidence-grounded claim verification using available ARC evidence.

Does not invent quotations, citations, or external verification.
"""

from __future__ import annotations

import re
from typing import Any

from agents.iv_independence import classify_independence
from agents.iv_protocol import (
    CONTRADICTED,
    INSUFFICIENT_EVIDENCE,
    NOT_VERIFIED,
    PARTIALLY_VERIFIED,
    VERIFIED_WITHIN_SCOPE,
    build_verification_record,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NEGATION = frozenset({"not", "no", "never", "without", "unlike", "contrary", "contradict"})


def verify_claims(
    claims: list[dict[str, Any]] | None,
    evidence: list[dict[str, Any]] | None,
    *,
    max_claims: int = 20,
) -> list[dict[str, Any]]:
    """Produce one verification record per claim from retrieved evidence only."""
    passages = _passages(evidence or [])
    retrieved_ids = set(passages)
    records: list[dict[str, Any]] = []
    for index, claim in enumerate((claims or [])[:max_claims]):
        if not isinstance(claim, dict):
            continue
        records.append(_verify_one(claim, passages, retrieved_ids, index=index + 1))
    return records


def _verify_one(
    claim: dict[str, Any],
    passages: dict[str, str],
    retrieved_ids: set[str],
    *,
    index: int,
) -> dict[str, Any]:
    claim_id = str(claim.get("claim_id") or f"claim-{index:03d}")
    text = str(claim.get("text") or claim.get("statement") or "").strip()
    support_refs = _refs(claim, "supporting_references", "evidence_references", "cited_references")
    contradict_refs = _refs(claim, "contradicting_references")
    unresolved_refs = _refs(claim, "unresolved_references")

    supporting: list[dict[str, Any]] = []
    contradicting: list[dict[str, Any]] = []
    contextual: list[dict[str, Any]] = []
    missing: list[str] = []
    unavailable_content: list[str] = []
    checks: list[dict[str, Any]] = []
    findings: list[str] = []
    contradictions: list[str] = []

    for ref in support_refs + contradict_refs + unresolved_refs:
        if ref not in retrieved_ids:
            missing.append(ref)
            continue
        passage = passages.get(ref) or ""
        if not passage.strip():
            unavailable_content.append(ref)
            continue
        role = _passage_role(text, passage)
        entry = {"reference": ref, "role": role, "provenance": "retrieved_evidence"}
        if role == "direct_overlap_supportive":
            supporting.append(entry)
        elif role == "negation_conflict":
            contradicting.append(entry)
            contradictions.append(f"Passage {ref} conflicts in negation polarity with the claim.")
        else:
            contextual.append(entry)

    # Explicit contradicting refs that have content
    for ref in contradict_refs:
        if ref in retrieved_ids and passages.get(ref):
            if not any(item["reference"] == ref for item in contradicting):
                contradicting.append(
                    {"reference": ref, "role": "declared_contradicting", "provenance": "retrieved_evidence"}
                )
                contradictions.append(f"Declared contradicting reference {ref} retained.")

    checks.append(
        {
            "check": "citation_presence",
            "passed": bool(support_refs) and not missing,
            "detail": f"missing={missing}; unavailable_content={unavailable_content}",
        }
    )
    checks.append(
        {
            "check": "passage_overlap",
            "passed": bool(supporting),
            "detail": f"supporting={len(supporting)} contextual={len(contextual)} contradicting={len(contradicting)}",
        }
    )
    checks_unavailable = []
    if unavailable_content:
        checks_unavailable.append(
            {
                "check": "source_text",
                "reason": "Cited source id retrieved without usable passage text.",
                "references": unavailable_content,
            }
        )
    if missing:
        checks_unavailable.append(
            {
                "check": "cited_source_retrieval",
                "reason": "Cited identifiers were not present in retrieved evidence.",
                "references": missing,
            }
        )

    claim_class, outcome = _classify(
        text=text,
        supporting=supporting,
        contradicting=contradicting,
        contextual=contextual,
        missing=missing,
        unavailable=unavailable_content,
    )
    findings.append(f"Claim classification: {claim_class}.")
    if not text:
        findings.append("Empty claim text; cannot verify.")

    evidence_refs = supporting + contradicting + contextual
    follow_ups = []
    if outcome in {INSUFFICIENT_EVIDENCE, NOT_VERIFIED}:
        follow_ups.append({"action": "gather_existing_evidence", "claim_id": claim_id})
    if outcome == CONTRADICTED:
        follow_ups.append({"action": "preserve_contradiction", "claim_id": claim_id})
        follow_ups.append({"action": "request_human_review", "claim_id": claim_id})
    if unavailable_content or missing:
        follow_ups.append({"action": "supply_source_text_or_provenance", "claim_id": claim_id})

    return build_verification_record(
        target_id=claim_id,
        target_type="research_claim",
        target_fingerprint=claim.get("fingerprint") or claim.get("claim_fingerprint"),
        claims_under_review=[text] if text else [claim_id],
        verification_questions=[
            "Does retrieved evidence directly support the claim?",
            "Is there contradicting retrieved evidence?",
            "Are cited passages available with usable text?",
        ],
        acceptance_criteria=[
            "Direct passage overlap without negation conflict for verified_within_scope.",
            "Contradictions must remain visible and unresolved by this checker.",
        ],
        evidence_references=evidence_refs,
        procedure=(
            "Deterministic token-overlap and negation-polarity check against retrieved passages. "
            "Appearance is not entailment."
        ),
        checks_performed=checks,
        checks_unavailable=checks_unavailable,
        findings=findings,
        contradictions=contradictions,
        assumptions=["Retrieved identifiers correspond to the cited sources."],
        limitations=[
            f"Claim evidence class: {claim_class}.",
            "Token overlap is not calibrated entailment.",
            "Unavailable source text is not assumed supportive.",
        ],
        confidence_rationale=(
            "Outcome follows deterministic overlap/conflict rules over available passages only; "
            "no numeric confidence is invented."
        ),
        outcome=outcome,
        follow_up_actions=follow_ups,
        verifier_type="claim_evidence_check",
        independence=classify_independence(
            verifier_type="claim_evidence_check",
            deterministic=True,
            uses_retrieved_evidence=True,
        ),
        target_version=claim.get("version"),
    )


def _classify(
    *,
    text: str,
    supporting: list[dict[str, Any]],
    contradicting: list[dict[str, Any]],
    contextual: list[dict[str, Any]],
    missing: list[str],
    unavailable: list[str],
) -> tuple[str, str]:
    if not text:
        return "unverifiable", INSUFFICIENT_EVIDENCE
    if contradicting and supporting:
        return "contradicted", CONTRADICTED
    if contradicting and not supporting:
        return "contradicted", CONTRADICTED
    if supporting and not contradicting and not missing and not unavailable:
        if contextual:
            return "partially_supported", PARTIALLY_VERIFIED
        return "directly_supported", VERIFIED_WITHIN_SCOPE
    if supporting and (missing or unavailable):
        return "partially_supported", PARTIALLY_VERIFIED
    if contextual and not supporting:
        return "unsupported", NOT_VERIFIED
    if missing or unavailable:
        return "unverifiable", INSUFFICIENT_EVIDENCE
    return "unsupported", NOT_VERIFIED


def _passage_role(claim_text: str, passage: str) -> str:
    claim_tokens = set(_TOKEN_RE.findall(claim_text.lower()))
    passage_tokens = set(_TOKEN_RE.findall(passage.lower()))
    overlap = claim_tokens & passage_tokens
    content = {token for token in overlap if token not in _NEGATION and len(token) > 2}
    if len(content) < 2:
        return "contextual"
    claim_neg = bool(claim_tokens & _NEGATION)
    passage_neg = bool(passage_tokens & _NEGATION)
    if claim_neg != passage_neg and content:
        return "negation_conflict"
    return "direct_overlap_supportive"


def _passages(evidence: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in evidence:
        if not isinstance(item, dict):
            continue
        result = item.get("result") if isinstance(item.get("result"), dict) else item
        rows = []
        if isinstance(result, dict):
            rows = result.get("evidence") or result.get("passages") or []
        if not rows and item.get("chunk_id"):
            rows = [item]
        for row in rows:
            if not isinstance(row, dict):
                continue
            for key in ("chunk_id", "paper_id", "id"):
                ref = row.get(key)
                text = row.get("text") or row.get("passage") or ""
                if ref and isinstance(text, str):
                    out[str(ref)] = text
    return out


def _refs(claim: dict[str, Any], *keys: str) -> list[str]:
    refs: list[str] = []
    for key in keys:
        for item in claim.get(key) or []:
            if item:
                refs.append(str(item))
    # de-dupe preserve order
    seen: set[str] = set()
    unique: list[str] = []
    for ref in refs:
        if ref in seen:
            continue
        seen.add(ref)
        unique.append(ref)
    return unique
