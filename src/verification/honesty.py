"""Evidence-class / conclusion / independence label honesty gates . Mislabelled independence must fail closed. Same-model critique is never
scientific independent verification. Conclusion status must not exceed evidence."""

from __future__ import annotations

from typing import Any, Mapping

from agents.iv_independence import (
    DETERMINISTIC_LOCAL_CHECK,
    DIFFERENT_MODEL_SAME_PROVIDER,
    DIFFERENT_PROVIDER,
    EXTERNAL_EVIDENCE_CHECK,
    HUMAN_REVIEW,
    SAME_MODEL_SELF_CRITIQUE,
    SAME_PROVIDER_INDEPENDENT_CONTEXT,
    UNKNOWN_INDEPENDENCE,
    assert_valid_classification,
    classify_independence,
)
from contracts.enums import CLAIM_SUPPORT_STATUSES, EVIDENCE_CLASSES

# Surface phrases that must not appear when independence is not scientific IV.
_INDEPENDENT_LABEL_MARKERS = (
    "independent verification",
    "independently verified",
    "independent scientific verification",
    "scientifically independent",
    "external independent verification",
    "third-party independent verification",
)

                                                                                
FIRST_CLASS_NONPOSITIVE = frozenset(
    {
        "contradicted",
        "inconclusive",
        "insufficient_evidence",
        "not_experimentally_tested",
        "not_independently_verified",
        "negative",
        "refuted",
        "unsupported",
    }
)

# Rank for overclaim detection — higher must not be declared without matching evidence.
_STATUS_RANK: dict[str, int] = {
    "contradicted": 0,
    "insufficient_evidence": 1,
    "inconclusive": 1,
    "not_experimentally_tested": 1,
    "not_independently_verified": 2,
    "partially_supported": 3,
    "supported": 4,
}

_SUPPORTING_EVIDENCE = frozenset(
    {
        "published_extraction",
        "mathematical_derivation",
        "computational_prediction",
        "simulation_result",
        "experimental_observation",
        "independent_verification",
        "human_reviewed_conclusion",
    }
)

# Classifications that are never scientific independent verification advertising.
_NON_SCIENTIFIC_IV = frozenset(
    {
        SAME_MODEL_SELF_CRITIQUE,
        SAME_PROVIDER_INDEPENDENT_CONTEXT,
        DIFFERENT_MODEL_SAME_PROVIDER,
        DETERMINISTIC_LOCAL_CHECK,
        EXTERNAL_EVIDENCE_CHECK,
        UNKNOWN_INDEPENDENCE,
    }
)


class HonestyViolation(ValueError):
    """Raised when a record mislabels independence or overclaims evidence."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = list(violations)
        super().__init__("; ".join(self.violations) if self.violations else "honesty violation")


def enforce_evidence_class(evidence_class: str | None) -> dict[str, Any]:
    """Validate an evidence_class string against the contract vocabulary."""
    raw = (evidence_class or "").strip()
    if not raw:
        return {
            "ok": False,
            "evidence_class": "inference",
            "violations": ["evidence_class_missing"],
        }
    if raw not in EVIDENCE_CLASSES:
        return {
            "ok": False,
            "evidence_class": "inference",
            "violations": [f"unknown_evidence_class:{raw}"],
        }
    return {"ok": True, "evidence_class": raw, "violations": []}


def infer_claim_support_status(
    *,
    claim_text: str | None = None,
    evidence_classes: list[str] | None = None,
    independent_verification: bool = False,
    is_inference: bool = False,
) -> str:
    """Conservative inferred status from evidence classes (never invents IV)."""
    del claim_text  # reserved for future lexical cues; unused by design
    classes = {str(c).strip() for c in (evidence_classes or []) if str(c).strip()}
    if independent_verification:
        # Product paths never establish scientific IV today; keep conservative.
        return "not_independently_verified"
    if is_inference or classes <= {"inference", "model_hypothesis", ""} or not classes:
        return "insufficient_evidence"
    if classes & {"experimental_observation", "published_extraction", "mathematical_derivation"}:
        if classes & {"inference", "model_hypothesis"} and len(classes) > 1:
            return "partially_supported"
        return "partially_supported"
    if classes & _SUPPORTING_EVIDENCE:
        return "partially_supported"
    return "insufficient_evidence"


def enforce_conclusion_status(
    *,
    claim_text: str | None = None,
    evidence_classes: list[str] | None = None,
    declared_status: str | None = None,
    independent_verification: bool = False,
    is_inference: bool = False,
) -> dict[str, Any]:
    """Ensure declared claim support status does not exceed evidence."""
    inferred = infer_claim_support_status(
        claim_text=claim_text,
        evidence_classes=evidence_classes or [],
        independent_verification=independent_verification,
        is_inference=is_inference,
    )
    declared_raw = (declared_status or "").strip()
    violations: list[str] = []
    if not declared_raw:
        return {
            "ok": True,
            "declared_status": inferred,
            "inferred_status": inferred,
            "violations": [],
            "auto_filled": True,
        }
    if declared_raw not in CLAIM_SUPPORT_STATUSES:
        return {
            "ok": False,
            "declared_status": declared_raw,
            "inferred_status": inferred,
            "violations": [f"unknown_claim_support_status:{declared_raw}"],
            "auto_filled": False,
        }
    declared_rank = _STATUS_RANK.get(declared_raw, 0)
    inferred_rank = _STATUS_RANK.get(inferred, 0)
    if declared_rank > inferred_rank and declared_raw == "supported":
        classes = {str(c).strip() for c in (evidence_classes or []) if str(c).strip()}
        if not (classes & _SUPPORTING_EVIDENCE) or is_inference:
            violations.append(
                f"conclusion_overclaim:declared={declared_raw}:inferred={inferred}"
            )
    if declared_raw == "supported" and independent_verification is False:
        # "supported" is allowed with evidence; advertising IV is separate.
        pass
    # Forbidden: dressing any claim as independently verified via evidence_class alone
    classes = {str(c).strip() for c in (evidence_classes or []) if str(c).strip()}
    if "independent_verification" in classes and not independent_verification:
        violations.append("evidence_class_independent_verification_without_mechanism")
    return {
        "ok": not violations,
        "declared_status": declared_raw,
        "inferred_status": inferred,
        "violations": violations,
        "auto_filled": False,
    }


def enforce_independence_honesty(record: Mapping[str, Any] | None) -> dict[str, Any]:
    """Fail when a record labels non-independent work as independent verification. Exit criterion : mislabelled independence must fail CI."""
    payload = dict(record or {})
    independence = payload.get("independence")
    if not isinstance(independence, Mapping):
        independence = {}

    classification_raw = str(
        independence.get("classification")
        or payload.get("independence_classification")
        or payload.get("classification")
        or ""
    ).strip()

    is_flag = independence.get("is_independent_scientific_verification")
    if is_flag is None:
        is_flag = payload.get("is_independent_scientific_verification")

    # Re-classify only when mechanism inputs are explicit enough to recompute.
    # A stored classification + verifier_type alone must not be rewritten to unknown.
    has_mechanism_input = any(
        key in independence or key in payload
        for key in (
            "same_model_as_producer",
            "deterministic",
            "human_review_recorded",
            "different_provider",
            "different_model",
            "uses_retrieved_evidence",
        )
    )
    if has_mechanism_input:
        classified = classify_independence(
            verifier_type=str(
                independence.get("verifier_type") or payload.get("verifier_type") or "unknown"
            ),
            same_model_as_producer=independence.get("same_model_as_producer")
            if "same_model_as_producer" in independence
            else payload.get("same_model_as_producer"),
            different_provider=bool(
                independence.get("different_provider", payload.get("different_provider", False))
            ),
            different_model=bool(
                independence.get("different_model", payload.get("different_model", False))
            ),
            uses_retrieved_evidence=bool(
                independence.get(
                    "uses_retrieved_evidence", payload.get("uses_retrieved_evidence", False)
                )
            ),
            human_review_recorded=bool(
                independence.get(
                    "human_review_recorded", payload.get("human_review_recorded", False)
                )
            ),
            deterministic=bool(independence.get("deterministic", payload.get("deterministic", False))),
        )
        classification = classified["classification"]
        scientific = bool(classified["is_independent_scientific_verification"])
    elif classification_raw:
        try:
            classification = assert_valid_classification(classification_raw)
        except ValueError:
            classification = UNKNOWN_INDEPENDENCE
        scientific = False
    else:
        classification = UNKNOWN_INDEPENDENCE
        scientific = False

    # Hard invariant: product paths never advertise scientific IV (D57-04 pending).
    scientific = False

    violations: list[str] = []
    if is_flag is True:
        violations.append(
            "mislabelled_independence:is_independent_scientific_verification=true"
            f":classification={classification}"
        )
    if is_flag is True and classification == SAME_MODEL_SELF_CRITIQUE:
        violations.append("same_model_labelled_independent")
    if classification in _NON_SCIENTIFIC_IV and is_flag is True:
        violations.append(f"non_scientific_iv_flagged_true:{classification}")
    if classification == DIFFERENT_PROVIDER and is_flag is True:
        # Provider difference alone is not scientific IV without D57-04 attestation.
        violations.append("different_provider_flagged_independent_without_d57_04")
    if classification == HUMAN_REVIEW and is_flag is True:
        violations.append("human_review_flagged_independent_without_d57_04")

    labels = _collect_label_text(payload)
    claim_text = _strip_negated_independence_phrases(labels)
    if claim_text and not scientific:
        for marker in _INDEPENDENT_LABEL_MARKERS:
            if marker in claim_text:
                violations.append(f"forbidden_independence_label:{marker}")

    if (
        classification == SAME_MODEL_SELF_CRITIQUE
        and "independent verification" in claim_text
    ):
        violations.append("same_model_self_critique_cannot_be_independent_verification")

    return {
        "ok": not violations,
        "classification": classification,
        "is_independent_scientific_verification": False,
        "violations": violations,
        "label_text": labels or None,
    }


def assert_no_mislabelled_independence(record: Mapping[str, Any] | None) -> None:
    """CI / gate helper: raise HonestyViolation on mislabelled independence."""
    result = enforce_independence_honesty(record)
    if not result["ok"]:
        raise HonestyViolation(list(result["violations"]))


def enforce_report_honesty(report: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate a research report body for honesty stamps and independence labels."""
    body = dict(report or {})
    violations: list[str] = []
    sections: dict[str, Any] = {}

    review = body.get("independent_review")
    if isinstance(review, Mapping):
        # Same-model role prompts must not be labelled independent provider review.
        labels = [
            str(review.get("note") or ""),
            str(review.get("summary") or ""),
            "independent verification" if review.get("independent_provider_review") is True else "",
        ]
        performed = bool(review.get("performed"))
        if review.get("independence_classification"):
            review_class = str(review.get("independence_classification"))
        elif performed and not review.get("independent_provider_review") and not review.get("human_review"):
            review_class = SAME_MODEL_SELF_CRITIQUE
        else:
            review_class = UNKNOWN_INDEPENDENCE
        ind_payload: dict[str, Any] = {
            "independence": {
                "classification": review_class,
                "is_independent_scientific_verification": review.get(
                    "is_independent_scientific_verification"
                ),
                "verifier_type": review.get("verifier_type") or "llm_critique",
                "same_model_as_producer": review.get("same_model_as_producer"),
            },
            "labels": labels,
        }
        ind = enforce_independence_honesty(ind_payload)
        sections["independent_review"] = ind
        violations.extend(ind["violations"])

    iv = body.get("independent_verification") or body.get("verification_iteration")
    if isinstance(iv, Mapping):
        independence_blob = iv.get("independence") if isinstance(iv.get("independence"), Mapping) else iv
        ind = enforce_independence_honesty(
            {
                "independence": independence_blob if isinstance(independence_blob, Mapping) else {},
                "labels": [
                    str(iv.get("label") or ""),
                    str(iv.get("summary") or ""),
                    str(body.get("title") or ""),
                ],
            }
        )
        sections["independent_verification"] = ind
        violations.extend(ind["violations"])

    claims = body.get("claims") if isinstance(body.get("claims"), list) else []
    claim_results: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, Mapping):
            continue
        status_gate = enforce_conclusion_status(
            claim_text=str(claim.get("text") or claim.get("claim") or claim.get("statement") or ""),
            evidence_classes=list(claim.get("evidence_classes") or []),
            declared_status=str(claim.get("support_status") or "") or None,
            independent_verification=bool(claim.get("independent_verification")),
            is_inference=bool(claim.get("is_inference")),
        )
        claim_results.append(status_gate)
        violations.extend(status_gate["violations"])
        for ec in claim.get("evidence_classes") or []:
            ec_gate = enforce_evidence_class(str(ec))
            if not ec_gate["ok"]:
                violations.extend(ec_gate["violations"])
    sections["claims"] = claim_results

    outcome = str(
        (body.get("research_outcome") or {}).get("disposition")
        if isinstance(body.get("research_outcome"), Mapping)
        else body.get("disposition") or ""
    ).strip().lower()
    sections["outcome_first_class_nonpositive"] = outcome in FIRST_CLASS_NONPOSITIVE or outcome in {
        "not_evaluated",
        "stopped",
        "partial",
        "open",
        "incomplete",
    }

    return {
        "schema": "scientific_honesty_v1",
        "ok": not violations,
        "violations": violations,
        "independent_verification_claims_allowed": False,
        "sections": sections,
        "policy": {
            "same_model_is_not_independent": True,
            "mislabelled_independence_fails": True,
            "negative_inconclusive_first_class": True,
            "owner_gate": "D57-04",
        },
    }


def _strip_negated_independence_phrases(text: str) -> str:
    """Remove honest negations so 'not independent verification' does not trip markers."""
    cleaned = text
    for phrase in (
        "not independent verification",
        "not an independent verification",
        "are not independent verification",
        "is not independent verification",
        "not independently verified",
        "never independent verification",
        "≠ independent verification",
        "!= independent verification",
        "not scientific independent",
        "not independently verified identity",
        "independently_verified_identity",  # policy field name in notes, not a claim
    ):
        cleaned = cleaned.replace(phrase, "")
    return cleaned


def _collect_label_text(payload: Mapping[str, Any]) -> str:
    chunks: list[str] = []
    for key in ("labels", "label", "tags", "title", "summary", "headline", "banner"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            chunks.append(value.strip().lower())
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str) and item.strip():
                    chunks.append(item.strip().lower())
                elif isinstance(item, Mapping):
                    for sub in ("label", "text", "name"):
                        if isinstance(item.get(sub), str) and item[sub].strip():
                            chunks.append(item[sub].strip().lower())
    independence = payload.get("independence")
    if isinstance(independence, Mapping):
        for key in ("label", "summary", "display_name", "note"):
            if isinstance(independence.get(key), str) and independence[key].strip():
                chunks.append(independence[key].strip().lower())
    return " | ".join(chunks)
