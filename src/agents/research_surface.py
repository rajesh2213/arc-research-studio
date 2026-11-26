"""E2E-04: consistent product-surface status projection for API/CLI/report."""

from __future__ import annotations

from typing import Any


def project_research_surface(
    *,
    status: dict[str, Any] | None = None,
    artifacts: dict[str, Any] | None = None,
    report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten typed blockers and evidence classes without collapsing them."""
    status = status if isinstance(status, dict) else {}
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    report = report if isinstance(report, dict) else {}

    readiness = artifacts.get("exp_readiness") or report.get("experiments", {}).get("readiness") or {}
    blockers: list[dict[str, Any]] = []
    for item in readiness.get("assessments") or []:
        if not isinstance(item, dict):
            continue
        for blocker in item.get("blockers") or []:
            if isinstance(blocker, dict):
                blockers.append(
                    {
                        "source": "exp_readiness",
                        "experiment_id": item.get("experiment_id"),
                        "code": blocker.get("code"),
                        "detail": blocker.get("detail"),
                        "policy": blocker.get("policy"),
                    }
                )

    decision = artifacts.get("iv_decision") or report.get("verification_iteration", {}).get("decision") or {}
    verification = artifacts.get("iv_verification") or report.get("verification_iteration", {}).get("verification") or {}

    from evidence.claim_graph import published_evidence_violations, refuse_inference_as_published
    from verification.honesty import enforce_independence_honesty, enforce_report_honesty

    raw_claims = report.get("claims") if isinstance(report.get("claims"), list) else []
    honest_claims = refuse_inference_as_published(
        [dict(item) for item in raw_claims if isinstance(item, dict)]
    )
    claim_violations = published_evidence_violations(honest_claims)
    honesty_stamp = report.get("scientific_honesty")
    if not isinstance(honesty_stamp, dict):
        honesty_stamp = enforce_report_honesty(report)
    iv_overclaim = bool(honesty_stamp.get("violations")) or any(
        "mislabelled_independence" in str(item) or "same_model" in str(item)
        for item in (honesty_stamp.get("violations") or [])
    )
    review = report.get("independent_review") if isinstance(report.get("independent_review"), dict) else {}
    if review.get("is_independent_scientific_verification") is True:
        iv_overclaim = True
    independence_check = enforce_independence_honesty(
        {
            "independence": {
                "classification": review.get("independence_classification")
                or verification.get("independence_classification"),
                "is_independent_scientific_verification": review.get(
                    "is_independent_scientific_verification"
                )
                or verification.get("is_independent_scientific_verification"),
                "verifier_type": review.get("verifier_type") or "llm_critique",
                "same_model_as_producer": review.get("same_model_as_producer"),
            },
            "labels": [str(review.get("note") or ""), str(verification.get("label") or "")],
        }
    )
    if not independence_check["ok"]:
        iv_overclaim = True

    return {
        "kind": "research_surface_status",
        "run_status": {
            "lifecycle": status.get("lifecycle") or report.get("run_completion", {}).get("lifecycle"),
            "stop_reason": status.get("stop_reason") or report.get("run_completion", {}).get("stop_reason"),
            "research_stop_reason": status.get("research_stop_reason")
            or (
                artifacts.get("iv_decision", {}).get("action")
                if isinstance(artifacts.get("iv_decision"), dict)
                else None
            ),
            "state": status.get("state"),
        },
        "typed_blockers": blockers,
        "experiment_readiness_is_not_permission": True,
        "allows_execution": False,
        "execution_dispatcher_invoked": False,
        "evidence_classes": {
            "experiments": (report.get("experiments") or {}).get("evidence_classes")
            or _exp_classes(artifacts.get("exp_evaluations")),
            "verification": (report.get("verification_iteration") or {}).get("evidence_classes")
            or (artifacts.get("iv_lifecycle") or {}).get("evidence_classes")
            or {},
        },
        "hypothesis_versions": _hypothesis_versions(artifacts),
        "method_versions": _method_versions(artifacts),
        "verification_independence_overclaim": iv_overclaim,
        "scientific_honesty": {
            "ok": bool(honesty_stamp.get("ok")) and independence_check["ok"],
            "violations": list(
                dict.fromkeys(
                    [*(honesty_stamp.get("violations") or []), *independence_check["violations"]]
                )
            ),
            "independence_classification": independence_check["classification"],
        },
        "claim_honesty": {
            "claims": honest_claims,
            "inference_as_published_refused": True,
            "violations": claim_violations,
            "every_claim_has_spans_or_inference_label": all(
                bool(item.get("evidence_span_ids")) or bool(item.get("is_inference")) for item in honest_claims
            ),
        },
        "human_review_required": bool(
            (verification.get("any_requires_human_review") if isinstance(verification, dict) else False)
            or decision.get("action") == "request_human_review"
        ),
        "iteration": {
            "action": decision.get("action") if isinstance(decision, dict) else None,
            "stop": decision.get("stop") if isinstance(decision, dict) else None,
            "max_iterations": decision.get("max_iterations") if isinstance(decision, dict) else None,
            "iteration_index": decision.get("iteration_index") if isinstance(decision, dict) else None,
            "grants_execution": False,
        },
        "contradictions_omitted": False,
        "failed_run_inspectable": True,
        "note": (
            "Surface projection preserves typed blockers and evidence classes. "
            "Readiness is not authorization. Same-model critique is not independence. "
            "Inferences are never presented as published evidence."
        ),
    }


def _exp_classes(evaluations: Any) -> list[str]:
    return sorted(
        {
            str(item.get("evidence_class") or item.get("label"))
            for item in (evaluations or [])
            if isinstance(item, dict) and (item.get("evidence_class") or item.get("label"))
        }
    )


def _hypothesis_versions(artifacts: dict[str, Any]) -> list[dict[str, Any]]:
    hyp = artifacts.get("nmd_hypotheses") if isinstance(artifacts.get("nmd_hypotheses"), dict) else {}
    rows = []
    for item in hyp.get("candidates") or []:
        if isinstance(item, dict):
            rows.append(
                {
                    "hypothesis_id": item.get("hypothesis_id"),
                    "version": item.get("version") or 1,
                    "parent_id": item.get("parent_id"),
                    "fingerprint": item.get("fingerprint"),
                }
            )
    return rows


def _method_versions(artifacts: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in artifacts.get("nmd_methods") or []:
        if isinstance(item, dict):
            rows.append(
                {
                    "method_id": item.get("method_id"),
                    "version": item.get("version") or 1,
                    "parent_method_id": item.get("parent_method_id"),
                    "fingerprint": item.get("candidate_fingerprint") or item.get("fingerprint"),
                }
            )
    return rows
