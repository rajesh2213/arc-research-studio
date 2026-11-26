"""Stamp research reports with scientific honesty enforcement ."""

from __future__ import annotations

from typing import Any, Mapping

from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS
from verification.chat_summary import chat_honesty_summary
from verification.discovery_ads import may_advertise_discovery, may_advertise_independence
from verification.honesty import enforce_report_honesty


def stamp_report_honesty(
    report: Mapping[str, Any] | None,
    *,
    independence_evidence: dict[str, Any] | None = None,
    protocol_readiness: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach ``scientific_honesty`` to a report body (mutates a shallow copy)."""
    body = dict(report or {})
    stamp = enforce_report_honesty(body)

    review = body.get("independent_review") if isinstance(body.get("independent_review"), Mapping) else {}
    performed = bool(review.get("performed"))
    if review.get("independence_classification"):
        review_class = str(review.get("independence_classification"))
    elif performed and not review.get("independent_provider_review") and not review.get("human_review"):
        review_class = "same_model_self_critique"
    else:
        review_class = "unknown_independence"
    independence_ad = may_advertise_independence(
        independence={
            "classification": review_class,
            "is_independent_scientific_verification": review.get(
                "is_independent_scientific_verification", False
            ),
            "verifier_type": review.get("verifier_type") or "llm_critique",
            "same_model_as_producer": True
            if performed
            and not review.get("independent_provider_review")
            and not review.get("human_review")
            else review.get("same_model_as_producer"),
        },
        flags=DEFAULT_UNIVERSAL_ENGINE_FLAGS,
        labels=[],
    )
    claim_id = body.get("claim_id") if isinstance(body.get("claim_id"), str) else None
    phase_blob = independence_evidence or (
        body.get("independence_evidence") if isinstance(body.get("independence_evidence"), dict) else None
    )
    protocol_blob = protocol_readiness or (
        body.get("protocol_readiness") if isinstance(body.get("protocol_readiness"), Mapping) else None
    )
    discovery_ad = may_advertise_discovery(
        independence_evidence=phase_blob,
        protocol_readiness=protocol_blob,
        flags=DEFAULT_UNIVERSAL_ENGINE_FLAGS,
        claim_id=claim_id,
    )
    from verification.independence_product import discovery_advertising_status

    discovery_status = discovery_advertising_status(
        claim_id=claim_id,
        independence_evidence=phase_blob,
        protocol_readiness=protocol_blob,
    )

    outcome = body.get("research_outcome") if isinstance(body.get("research_outcome"), Mapping) else {}
    findings = body.get("findings") if isinstance(body.get("findings"), Mapping) else {}
    chat = chat_honesty_summary(
        support_status=str(findings.get("support_status") or "") or None,
        disposition=str(outcome.get("disposition") or "") or None,
        independence={
            "classification": independence_ad.get("classification"),
            "is_independent_scientific_verification": False,
        },
        discovery_allowed=bool(discovery_ad.get("allowed")),
        question=str((body.get("overview") or {}).get("question") or "") or None,
    )

    body["scientific_honesty"] = {
        **stamp,
        "independence_advertising": independence_ad,
        "discovery_advertising": discovery_ad,
        "discovery_advertising_status": discovery_status["status"],
        "chat_summary": chat,
    }
    # Product surface never allows discovery/IV claims through the report stamp.
    if not discovery_ad.get("allowed"):
        body["discovery_claim"] = False
    body["independent_verification_claims_enabled"] = False
    return body
