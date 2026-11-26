"""EXP-05: reproducibility manifests and stale-artifact detection.

A reproducibility manifest is not proof that an experiment was reproduced.
Historical results are never rewritten; upstream changes mark results stale.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

EXP_REPRO_KIND = "exp_reproducibility_manifest"
EXP_REPRO_VERSION = 1


def build_reproducibility_manifest(
    *,
    specification: dict[str, Any],
    readiness: dict[str, Any] | None = None,
    evaluation: dict[str, Any] | None = None,
    comparison: dict[str, Any] | None = None,
    environment: dict[str, Any] | None = None,
    executed: bool = False,
    execution_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dataset = specification.get("dataset_requirements") if isinstance(specification.get("dataset_requirements"), dict) else {}
    limitations = list(specification.get("limitations") or []) + [
        "Manifest records lineage; it does not prove successful reproduction.",
    ]
    if executed:
        limitations.append(
            "L1 in_process_registered execution occurred under prior gated work authorization; not a discovery claim."
        )
    else:
        limitations.append("No live experiment execution occurred in this assessment path.")
    body = {
        "kind": EXP_REPRO_KIND,
        "schema_version": EXP_REPRO_VERSION,
        "experiment_id": specification.get("experiment_id"),
        "specification_version": specification.get("version"),
        "specification_fingerprint": specification.get("specification_fingerprint"),
        "parent_run_id": specification.get("parent_run_id"),
        "parent_plan_fingerprint": specification.get("parent_plan_fingerprint"),
        "hypothesis_id": specification.get("parent_hypothesis_id"),
        "hypothesis_fingerprint": specification.get("parent_hypothesis_fingerprint"),
        "method_id": specification.get("parent_method_id"),
        "method_fingerprint": specification.get("parent_method_fingerprint"),
        "dataset_id": dataset.get("dataset_id"),
        "dataset_version": dataset.get("version"),
        "dataset_provenance": dataset.get("provenance"),
        "dataset_fingerprint": dataset.get("fingerprint"),
        "split_definition": specification.get("data_split"),
        "seed": (specification.get("data_split") or {}).get("seed")
        if isinstance(specification.get("data_split"), dict)
        else None,
        "baseline_refs": specification.get("baselines") or [],
        "ablation_refs": specification.get("ablation_requirements") or [],
        "metric_definitions": specification.get("metric_definitions"),
        "evaluator_version": None if not isinstance(evaluation, dict) else evaluation.get("evaluator_version"),
        "result_artifact_id": None if not isinstance(evaluation, dict) else evaluation.get("result_fingerprint"),
        "result_fingerprint": None if not isinstance(evaluation, dict) else evaluation.get("result_fingerprint"),
        "comparison_fingerprint": None if not isinstance(comparison, dict) else comparison.get("comparison_fingerprint"),
        "readiness_state": None if not isinstance(readiness, dict) else readiness.get("state"),
        "readiness_fingerprint": None if not isinstance(readiness, dict) else readiness.get("assessment_fingerprint"),
        "configuration_fingerprint": None
        if not isinstance(evaluation, dict)
        else evaluation.get("configuration_fingerprint"),
        "environment": environment or {"runtime": "local_offline", "experiment_budget": 0},
        "warnings": list((evaluation or {}).get("warnings") or []) if isinstance(evaluation, dict) else [],
        "exclusions": list((evaluation or {}).get("exclusions") or []) if isinstance(evaluation, dict) else [],
        "limitations": limitations,
        "stale": False,
        "executed": bool(executed),
        "execution_record_fingerprint": None
        if not isinstance(execution_record, dict)
        else execution_record.get("execution_record_fingerprint"),
        "reproduction_claimed": False,
    }
    body["manifest_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "manifest_fingerprint"}
    )
    return body


def detect_stale_result(
    *,
    specification: dict[str, Any],
    evaluation: dict[str, Any] | None,
    current_hypothesis_fingerprint: str | None = None,
    current_method_fingerprint: str | None = None,
    current_specification_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Detect upstream drift. Never rewrite the historical evaluation artifact."""
    reasons: list[str] = []
    if (
        current_specification_fingerprint
        and specification.get("specification_fingerprint")
        and current_specification_fingerprint != specification.get("specification_fingerprint")
    ):
        reasons.append("specification_fingerprint_changed")
    if (
        current_hypothesis_fingerprint
        and specification.get("parent_hypothesis_fingerprint")
        and current_hypothesis_fingerprint != specification.get("parent_hypothesis_fingerprint")
    ):
        reasons.append("hypothesis_fingerprint_changed")
    if (
        current_method_fingerprint
        and specification.get("parent_method_fingerprint")
        and current_method_fingerprint != specification.get("parent_method_fingerprint")
    ):
        reasons.append("method_fingerprint_changed")

    evaluation_copy = None if evaluation is None else dict(evaluation)
    if evaluation_copy is not None and reasons:
        # Preserve historical payload; attach staleness metadata only.
        evaluation_copy = {
            **evaluation_copy,
            "stale": True,
            "stale_reasons": reasons,
            "immutable_historical": True,
            "requires_new_version": True,
        }
    return {
        "stale": bool(reasons),
        "reasons": reasons,
        "historical_evaluation": evaluation_copy if evaluation_copy is not None else evaluation,
        "requires_new_specification_version": bool(reasons),
        "rewrote_history": False,
    }
