"""IV-01: structured independent-verification protocol records.

A successful schema check or internal consistency is not scientific verification.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from agents.iv_independence import classify_independence
from science.independent_validation import canonical_fingerprint

IV_RECORD_KIND = "iv_verification_record"
IV_RECORD_VERSION = 1

VERIFIED_WITHIN_SCOPE = "verified_within_scope"
PARTIALLY_VERIFIED = "partially_verified"
NOT_VERIFIED = "not_verified"
CONTRADICTED = "contradicted"
INSUFFICIENT_EVIDENCE = "insufficient_evidence"
VERIFICATION_BLOCKED = "verification_blocked"
REQUIRES_HUMAN_REVIEW = "requires_human_review"


def build_verification_record(
    *,
    target_id: str,
    target_type: str,
    target_fingerprint: str | None,
    claims_under_review: list[str],
    verification_questions: list[str],
    acceptance_criteria: list[str],
    evidence_references: list[dict[str, Any]] | None = None,
    procedure: str,
    checks_performed: list[dict[str, Any]] | None = None,
    checks_unavailable: list[dict[str, Any]] | None = None,
    findings: list[str] | None = None,
    contradictions: list[str] | None = None,
    assumptions: list[str] | None = None,
    limitations: list[str] | None = None,
    confidence_rationale: str,
    outcome: str,
    follow_up_actions: list[dict[str, Any]] | None = None,
    verifier_type: str,
    independence: dict[str, Any] | None = None,
    target_version: int | str | None = None,
    verification_id: str | None = None,
    version: int = 1,
) -> dict[str, Any]:
    """Build a fingerprinted verification record with typed outcome."""
    independence = independence or classify_independence(
        verifier_type=verifier_type,
        deterministic=verifier_type in {"deterministic_local_check", "claim_evidence_check", "method_static_check"},
        uses_retrieved_evidence=verifier_type == "claim_evidence_check",
        same_model_as_producer=verifier_type == "llm_critique",
    )
    body: dict[str, Any] = {
        "kind": IV_RECORD_KIND,
        "schema_version": IV_RECORD_VERSION,
        "verification_id": verification_id or f"iv-{target_type}-{target_id}-v{version}",
        "version": version,
        "target": {
            "artifact_id": target_id,
            "artifact_type": target_type,
            "version": target_version,
            "fingerprint": target_fingerprint,
        },
        "claims_under_review": list(claims_under_review),
        "verification_questions": list(verification_questions),
        "acceptance_criteria": list(acceptance_criteria),
        "evidence_references": list(evidence_references or []),
        "verification_procedure": procedure,
        "checks_performed": list(checks_performed or []),
        "checks_unavailable": list(checks_unavailable or []),
        "findings": list(findings or []),
        "contradictions": list(contradictions or []),
        "assumptions": list(assumptions or []),
        "limitations": list(limitations or [])
        + [
            "This record is not a scientific validation claim.",
            "Schema consistency is not independent verification.",
        ],
        "confidence_rationale": confidence_rationale,
        "numeric_confidence": None,
        "outcome": outcome,
        "follow_up_actions": list(follow_up_actions or []),
        "verifier": {
            "identity": verifier_type,
            "type": verifier_type,
            "independence": independence,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "executed_experiment": False,
        "discovery_claim": False,
    }
    body["verification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "verification_fingerprint"}
    )
    return body


def summarize_verification_set(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        outcome = str(item.get("outcome") or "unknown")
        counts[outcome] = counts.get(outcome, 0) + 1
    return {
        "kind": "iv_verification_set",
        "count": len(records),
        "outcome_counts": counts,
        "any_contradicted": bool(counts.get(CONTRADICTED)),
        "any_insufficient": bool(counts.get(INSUFFICIENT_EVIDENCE)),
        "any_requires_human_review": bool(counts.get(REQUIRES_HUMAN_REVIEW)),
        "scientific_validation_claimed": False,
        "records": records,
    }
