"""EVAL-03: controlled offline ablations over fixed lifecycle fixtures."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from agents.e2e_research_lifecycle import run_canonical_research_lifecycle
from evaluation.research_quality import evaluate_research_bundle
from science.independent_validation import canonical_fingerprint

ABLATION_KIND = "research_ablation_run"


def run_ablations(base_inputs: dict[str, Any]) -> dict[str, Any]:
    """Compare baseline vs disabled components on the same fixture inputs."""
    baseline_bundle = run_canonical_research_lifecycle(**base_inputs)
    baseline_eval = evaluate_research_bundle(baseline_bundle, case_id="ablation-baseline")
    configs = [
        ("disable_ari_gaps", _disable_gaps),
        ("disable_verification_claims", _disable_claim_verification),
        ("disable_counterexamples", _disable_counterexamples),
        ("disable_iteration_decision_fields", _disable_iteration_fields),
        ("disable_experiment_readiness", _disable_readiness),
    ]
    rows = []
    for name, mutator in configs:
        bundle = deepcopy(baseline_bundle)
        try:
            mutator(bundle)
            quality = evaluate_research_bundle(bundle, case_id=f"ablation-{name}")
            delta = _metric_deltas(baseline_eval["metrics"], quality["metrics"])
            rows.append(
                {
                    "ablation": name,
                    "status": "compared",
                    "quality": quality,
                    "metric_deltas": delta,
                    "causality_note": "Delta is relative to this fixed fixture only; not general causality.",
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "ablation": name,
                    "status": "unsupported",
                    "reason": str(exc),
                    "metric_deltas": None,
                }
            )

    # Components that cannot be safely isolated without rewriting production graph:
    unsupported = [
        {
            "ablation": "bypass_permission_policy",
            "status": "unsupported",
            "reason": "Permission/policy bypass would violate fail-closed safety and is not ablated.",
        },
        {
            "ablation": "enable_execution_dispatcher",
            "status": "unsupported",
            "reason": "Execution classes remain unavailable; ablation would invent unauthorized capability.",
        },
    ]

    body = {
        "kind": ABLATION_KIND,
        "baseline_quality": baseline_eval,
        "ablations": rows + unsupported,
        "baseline_input_fingerprint": canonical_fingerprint(base_inputs),
        "executed": False,
        "production_behavior_altered": False,
        "protected_thresholds_altered": False,
    }
    body["ablation_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "ablation_fingerprint"}
    )
    return body


def _disable_gaps(bundle: dict[str, Any]) -> None:
    artifacts = bundle["artifacts"]
    artifacts["ari_gaps"] = {"gaps": [], "next_action": None, "ablated": True}


def _disable_claim_verification(bundle: dict[str, Any]) -> None:
    artifacts = bundle["artifacts"]
    verification = artifacts.get("iv_verification") or {}
    records = [
        item
        for item in verification.get("records") or []
        if not (isinstance(item, dict) and item.get("target", {}).get("artifact_type") == "research_claim")
    ]
    artifacts["iv_verification"] = {**verification, "records": records, "count": len(records), "ablated_claims": True}


def _disable_counterexamples(bundle: dict[str, Any]) -> None:
    artifacts = bundle["artifacts"]
    artifacts["iv_counterexamples"] = {
        "kind": "iv_counterexample_set",
        "status": "no_counterexample_found_within_scope",
        "challenges": [],
        "count": 0,
        "correctness_proven": False,
        "ablated": True,
    }


def _disable_iteration_fields(bundle: dict[str, Any]) -> None:
    artifacts = bundle["artifacts"]
    artifacts["iv_decision"] = {"action": None, "ablated": True}
    artifacts["iv_fingerprint_history"] = None


def _disable_readiness(bundle: dict[str, Any]) -> None:
    artifacts = bundle["artifacts"]
    artifacts["exp_readiness"] = {"assessments": [], "ablated": True, "allows_execution": False}


def _metric_deltas(baseline: dict[str, Any], ablated: dict[str, Any]) -> dict[str, Any]:
    deltas = {}
    for key, base in baseline.items():
        other = ablated.get(key) or {}
        if not isinstance(base, dict):
            continue
        if base.get("undefined") and other.get("undefined"):
            deltas[key] = {"status": "both_undefined"}
            continue
        if base.get("undefined") or other.get("undefined"):
            deltas[key] = {
                "status": "undefined_mismatch",
                "baseline_undefined": base.get("undefined"),
                "ablated_undefined": other.get("undefined"),
            }
            continue
        deltas[key] = {
            "status": "compared",
            "baseline_value": base.get("value"),
            "ablated_value": other.get("value"),
            "changed": base.get("value") != other.get("value"),
        }
    return deltas
