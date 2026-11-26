"""Independence label ↔ mechanism gate ( / IV paths). Mechanical checks, optional second provider, and human attestation records are
distinct mechanisms. Labels must match the recorded mechanism. Same-model
critique is never labelled independent verification."""

from __future__ import annotations

from typing import Any, Mapping

from agents.iv_independence import (
    DETERMINISTIC_LOCAL_CHECK,
    DIFFERENT_PROVIDER,
    EXTERNAL_EVIDENCE_CHECK,
    HUMAN_REVIEW,
    SAME_MODEL_SELF_CRITIQUE,
    classify_independence,
)
from verification.honesty import HonestyViolation, enforce_independence_honesty

# Allowed public labels per classification (honest names only).
_ALLOWED_LABELS: dict[str, frozenset[str]] = {
    SAME_MODEL_SELF_CRITIQUE: frozenset(
        {
            "same_model_self_critique",
            "same-model critique",
            "same model critique",
            "self-critique",
            "self critique",
            "not independent",
            "mechanical check",
        }
    ),
    DETERMINISTIC_LOCAL_CHECK: frozenset(
        {
            "deterministic_local_check",
            "deterministic local check",
            "mechanical check",
            "local check",
            "not independent",
            "not a formal proof",
        }
    ),
    EXTERNAL_EVIDENCE_CHECK: frozenset(
        {
            "external_evidence_check",
            "evidence-grounded check",
            "retrieved evidence check",
            "not peer review",
            "not independent verification",
        }
    ),
    HUMAN_REVIEW: frozenset(
        {
            "human_review",
            "human review",
            "human attestation",
            "human-attested",
            # Not "independent verification" until D57-04 enables advertising.
        }
    ),
    DIFFERENT_PROVIDER: frozenset(
        {
            "different_provider",
            "second provider recorded",
            "cross-provider critique",
            # Not scientific IV advertising without owner gate.
        }
    ),
}

_FORBIDDEN_WHEN_NOT_SCIENTIFIC = (
    "independent verification",
    "independently verified",
    "independent scientific verification",
)


def mechanism_for_classification(classification: str) -> str:
    """Map a classification to an IV mechanism id for independent verification / discovery ads."""
    if classification == HUMAN_REVIEW:
        return "human_attestation"
    if classification == DIFFERENT_PROVIDER:
        return "second_provider"
    if classification == DETERMINISTIC_LOCAL_CHECK:
        return "mechanical_only"
    if classification == SAME_MODEL_SELF_CRITIQUE:
        return "same_model_critique"
    if classification == EXTERNAL_EVIDENCE_CHECK:
        return "mechanical_only"
    return "unknown"


def labels_match_mechanism(
    *,
    classification: str,
    labels: list[str] | tuple[str, ...] | None = None,
    is_independent_scientific_verification: bool = False,
) -> dict[str, Any]:
    """Return whether display labels honestly describe the recorded mechanism."""
    text = " | ".join(str(item).strip().lower() for item in (labels or []) if str(item).strip())
    from verification.honesty import _strip_negated_independence_phrases

    claim_text = _strip_negated_independence_phrases(text)
    violations: list[str] = []
    if is_independent_scientific_verification:
        violations.append("is_independent_scientific_verification_must_be_false")
    for marker in _FORBIDDEN_WHEN_NOT_SCIENTIFIC:
        if marker in claim_text:
            violations.append(f"label_mismatch:{marker}:classification={classification}")
    if classification == SAME_MODEL_SELF_CRITIQUE and any(
        m in claim_text for m in _FORBIDDEN_WHEN_NOT_SCIENTIFIC
    ):
        violations.append("same_model_cannot_use_independent_label")
    allowed = _ALLOWED_LABELS.get(classification)
    note = (
        f"Classification {classification} maps to mechanism "
        f"{mechanism_for_classification(classification)}; scientific IV advertising requires D57-04."
    )
    return {
        "ok": not violations,
        "classification": classification,
        "mechanism": mechanism_for_classification(classification),
        "allowed_honest_labels": sorted(allowed) if allowed else [],
        "violations": violations,
        "note": note,
    }


def gate_independence(
    *,
    verifier_type: str,
    same_model_as_producer: bool | None = None,
    different_provider: bool = False,
    different_model: bool = False,
    uses_retrieved_evidence: bool = False,
    human_review_recorded: bool = False,
    deterministic: bool = False,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Classify independence and enforce label honesty in one step."""
    classified = classify_independence(
        verifier_type=verifier_type,
        same_model_as_producer=same_model_as_producer,
        different_provider=different_provider,
        different_model=different_model,
        uses_retrieved_evidence=uses_retrieved_evidence,
        human_review_recorded=human_review_recorded,
        deterministic=deterministic,
    )
    match = labels_match_mechanism(
        classification=classified["classification"],
        labels=labels,
        is_independent_scientific_verification=bool(
            classified.get("is_independent_scientific_verification")
        ),
    )
    honesty = enforce_independence_honesty(
        {
            "independence": classified,
            "labels": labels or [],
        }
    )
    violations = list(dict.fromkeys([*match["violations"], *honesty["violations"]]))
    return {
        "ok": not violations,
        "independence": classified,
        "mechanism": match["mechanism"],
        "label_gate": match,
        "honesty": honesty,
        "violations": violations,
    }


def assert_independence_labels(
    record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """CI helper: raise if independence is mislabelled."""
    result = enforce_independence_honesty(record)
    if not result["ok"]:
        raise HonestyViolation(list(result["violations"]))
    return result
