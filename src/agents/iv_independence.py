"""IV-05: independence classification and human-review boundaries.

Different prompts or graph nodes do not create independence. Policy A holds:
declared names are not verified identities; authenticated remains false.
"""

from __future__ import annotations

from typing import Any

SAME_MODEL_SELF_CRITIQUE = "same_model_self_critique"
SAME_PROVIDER_INDEPENDENT_CONTEXT = "same_provider_independent_context"
DIFFERENT_MODEL_SAME_PROVIDER = "different_model_same_provider"
DIFFERENT_PROVIDER = "different_provider"
DETERMINISTIC_LOCAL_CHECK = "deterministic_local_check"
EXTERNAL_EVIDENCE_CHECK = "external_evidence_check"
HUMAN_REVIEW = "human_review"
UNKNOWN_INDEPENDENCE = "unknown_independence"

_ALL = frozenset(
    {
        SAME_MODEL_SELF_CRITIQUE,
        SAME_PROVIDER_INDEPENDENT_CONTEXT,
        DIFFERENT_MODEL_SAME_PROVIDER,
        DIFFERENT_PROVIDER,
        DETERMINISTIC_LOCAL_CHECK,
        EXTERNAL_EVIDENCE_CHECK,
        HUMAN_REVIEW,
        UNKNOWN_INDEPENDENCE,
    }
)


def classify_independence(
    *,
    verifier_type: str,
    same_model_as_producer: bool | None = None,
    different_provider: bool = False,
    different_model: bool = False,
    uses_retrieved_evidence: bool = False,
    human_review_recorded: bool = False,
    deterministic: bool = False,
) -> dict[str, Any]:
    """Return an explicit independence classification. Never invents human review."""
    if human_review_recorded:
        classification = HUMAN_REVIEW
        note = (
            "A human_review classification requires a stored human-verification action. "
            "Declared names are not authenticated (Policy A)."
        )
    elif deterministic:
        classification = DETERMINISTIC_LOCAL_CHECK
        note = (
            "Deterministic local checks are not independent scientific replication "
            "and are not formal proofs."
        )
    elif uses_retrieved_evidence and not same_model_as_producer:
        classification = EXTERNAL_EVIDENCE_CHECK
        note = "Evidence-grounded checks use retrieved corpus text; they are not external peer review."
    elif different_provider:
        classification = DIFFERENT_PROVIDER
        note = "Provider difference must be evidenced by recorded model identity; not assumed."
    elif different_model:
        classification = DIFFERENT_MODEL_SAME_PROVIDER
        note = "Same-provider different-model independence is not established without recorded identities."
    elif same_model_as_producer is True:
        classification = SAME_MODEL_SELF_CRITIQUE
        note = "Same-model critique is not independent verification."
    elif same_model_as_producer is False and verifier_type == "llm_critique":
        classification = SAME_PROVIDER_INDEPENDENT_CONTEXT
        note = "Separate context alone does not establish independence."
    else:
        classification = UNKNOWN_INDEPENDENCE
        note = "Independence is unknown; eligible for human review."

    return {
        "classification": classification,
        "verifier_type": verifier_type,
        "is_independent_scientific_verification": False,
        "is_formal_proof": False,
        "human_review_fabricated": False,
        "authenticated": False,
        "independently_verified_identity": False,
        "requires_human_review": classification
        in {UNKNOWN_INDEPENDENCE, SAME_MODEL_SELF_CRITIQUE, SAME_PROVIDER_INDEPENDENT_CONTEXT},
        "note": note,
        "policy_a": {
            "authenticated": False,
            "independently_verified": False,
            "declared_name_is_not_verified_identity": True,
        },
    }


def assert_valid_classification(value: str) -> str:
    if value not in _ALL:
        raise ValueError(f"Unknown independence classification: {value}")
    return value
