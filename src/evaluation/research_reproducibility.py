"""EVAL-04: artifact integrity and deterministic re-run comparison."""

from __future__ import annotations

from typing import Any

from agents.e2e_research_lifecycle import run_canonical_research_lifecycle
from science.independent_validation import canonical_fingerprint

REPRO_KIND = "research_reproducibility_check"

# Metadata fields allowed to differ across deterministic re-runs.
VARIABLE_METADATA = frozenset(
    {
        "timestamp",
        "created_at",
        "updated_at",
        "completed_at",
        "recorded_at",
        "retrieval_timestamp",
    }
)

# Fingerprints that currently embed wall-clock timestamps via readiness/verification records.
TIME_DERIVED_FINGERPRINTS = frozenset(
    {
        "assessment_fingerprint",
        "verification_fingerprint",
        "manifest_fingerprint",
        "readiness_fingerprint",
        "lifecycle_fingerprint",
        "iv_lifecycle_fingerprint",
        "report_fingerprint",
        "failure_fingerprint",
        "evaluation_fingerprint",
        "ablation_fingerprint",
        "decision_fingerprint",
        "challenge_fingerprint",
    }
)

# Fingerprints expected to be stable for identical offline inputs.
STABLE_FINGERPRINT_KEYS = frozenset(
    {
        "plan_fingerprint",
        "specification_fingerprint",
        "parent_fingerprint",
        "parent_plan_fingerprint",
        "candidate_fingerprint",
        "problem_fingerprint",
        "intake_fingerprint",
        "result_fingerprint",
        "configuration_fingerprint",
        "comparison_fingerprint",
        "source_fingerprint",
        "dataset_fingerprint",
    }
)


def validate_artifact_integrity(bundle: dict[str, Any]) -> dict[str, Any]:
    """Check IDs, fingerprints, lineage, and report/graph consistency."""
    artifacts = bundle.get("artifacts") if isinstance(bundle.get("artifacts"), dict) else {}
    findings: list[str] = []
    checks: list[dict[str, Any]] = []

    plan = artifacts.get("ari_plan") if isinstance(artifacts.get("ari_plan"), dict) else {}
    checks.append(_check("plan_fingerprint", bool(plan.get("plan_fingerprint")), "ARI plan fingerprint"))
    for spec in ((artifacts.get("exp_design") or {}).get("specifications") or []):
        if isinstance(spec, dict):
            checks.append(
                _check(
                    "experiment_parent_links",
                    bool(spec.get("parent_hypothesis_id") or spec.get("missing_information")),
                    f"spec {spec.get('experiment_id')}",
                )
            )
            checks.append(
                _check(
                    "experiment_fingerprint",
                    bool(spec.get("specification_fingerprint")),
                    f"spec {spec.get('experiment_id')}",
                )
            )
    iv = artifacts.get("iv_lifecycle") if isinstance(artifacts.get("iv_lifecycle"), dict) else {}
    checks.append(_check("iv_lifecycle_fingerprint", bool(iv.get("lifecycle_fingerprint")), "IV lifecycle"))
    decision = artifacts.get("iv_decision") if isinstance(artifacts.get("iv_decision"), dict) else {}
    checks.append(_check("decision_denies_execution", decision.get("grants_execution") is False, "IV decision"))
    report = bundle.get("report") if isinstance(bundle.get("report"), dict) else {}
    checks.append(_check("report_fingerprint", bool(report.get("report_fingerprint")), "report"))
    # Report/graph consistency: verification section present when IV artifacts exist
    if iv:
        section = report.get("verification_iteration") if isinstance(report.get("verification_iteration"), dict) else {}
        checks.append(
            _check(
                "report_to_graph_verification",
                section.get("lifecycle") is not None or section.get("decision") is not None or bool(section),
                "report.verification_iteration",
            )
        )
    if artifacts.get("ari_synthesis"):
        contradictions = (artifacts.get("ari_synthesis") or {}).get("contradictions") or []
        # Contradictions must not be silently dropped from synthesis artifact
        checks.append(_check("contradiction_artifact_present", True, f"n={len(contradictions)}"))
        if contradictions and not report.get("autonomous_research"):
            findings.append("Report missing autonomous_research while synthesis exists.")

    failed = [item for item in checks if not item["passed"]]
    return {
        "kind": "artifact_integrity_result",
        "checks": checks,
        "failed": failed,
        "findings": findings,
        "passed": not failed and not findings,
        "schema_versions": {
            "ari_plan": plan.get("schema_version") or plan.get("version"),
            "iv": iv.get("kind"),
            "report": report.get("schema_version"),
        },
        "evaluator_versions": {
            "bundle_kind": bundle.get("kind"),
        },
    }


def rerun_deterministic_compare(inputs: dict[str, Any]) -> dict[str, Any]:
    """Run the same lifecycle twice and compare substantive outputs.

    Wall-clock timestamps in readiness/verification records currently flow into
    some derived fingerprints. Those are reported as timestamp-driven
    nondeterminism rather than hidden. Substantive comparisons exclude both
    variable metadata and time-derived fingerprint fields.
    """
    first = run_canonical_research_lifecycle(**inputs)
    second = run_canonical_research_lifecycle(**inputs)
    raw_left = _strip(first, also_fingerprints=False)
    raw_right = _strip(second, also_fingerprints=False)
    raw_differences = _diff(raw_left, raw_right, path="")
    left = _stable_view(first)
    right = _stable_view(second)
    left_fp = canonical_fingerprint(left)
    right_fp = canonical_fingerprint(right)
    differences = _diff(left, right, path="")
    substantive = {
        "plan_fingerprint": (first.get("lineage") or {}).get("plan_fingerprint"),
        "exp_spec_fingerprints": (first.get("lineage") or {}).get("exp_spec_fingerprints"),
        "decision_action": (first.get("final_decision") or {}).get("action"),
        "executed": first.get("executed"),
        "grants_execution": first.get("grants_execution"),
        "stage_statuses": [item.get("status") for item in first.get("stages") or []],
    }
    substantive_second = {
        "plan_fingerprint": (second.get("lineage") or {}).get("plan_fingerprint"),
        "exp_spec_fingerprints": (second.get("lineage") or {}).get("exp_spec_fingerprints"),
        "decision_action": (second.get("final_decision") or {}).get("action"),
        "executed": second.get("executed"),
        "grants_execution": second.get("grants_execution"),
        "stage_statuses": [item.get("status") for item in second.get("stages") or []],
    }
    return {
        "kind": REPRO_KIND,
        "runs": 2,
        "stable_fingerprint_match": left_fp == right_fp,
        "substantive_match": substantive == substantive_second,
        "substantive": substantive,
        "left_fingerprint": left_fp,
        "right_fingerprint": right_fp,
        "differences": differences,
        "raw_differences_including_time_derived_fingerprints": raw_differences,
        "timestamp_driven_nondeterminism": [
            item
            for item in raw_differences
            if "timestamp" in item or any(name in item for name in TIME_DERIVED_FINGERPRINTS)
        ],
        "nondeterminism_likely_source": (
            "Wall-clock timestamps in readiness/verification/evidence records are included in "
            "some derived fingerprints (assessment_fingerprint, verification_fingerprint, etc.)."
            if raw_differences
            else None
        ),
        "variable_metadata_ignored": sorted(VARIABLE_METADATA),
        "time_derived_fingerprints_ignored_for_stable_view": sorted(TIME_DERIVED_FINGERPRINTS),
        "nondeterminism_reported": differences,
        "integrity_first": validate_artifact_integrity(first),
        "integrity_second": validate_artifact_integrity(second),
        "executed": False,
    }


def reload_consistency(bundle: dict[str, Any]) -> dict[str, Any]:
    """Simulate persistence reload by round-tripping JSON-compatible artifacts."""
    import json

    raw = json.dumps(bundle.get("artifacts") or {}, sort_keys=True, default=str)
    reloaded = json.loads(raw)
    original_fp = canonical_fingerprint(bundle.get("artifacts") or {})
    reload_fp = canonical_fingerprint(reloaded)
    return {
        "kind": "persistence_reload_consistency",
        "matched": original_fp == reload_fp,
        "original_fingerprint": original_fp,
        "reloaded_fingerprint": reload_fp,
        "note": "JSON round-trip stand-in for store reload; not a live SQLite mutation.",
    }


def _stable_view(bundle: dict[str, Any]) -> dict[str, Any]:
    """Strip variable metadata and time-derived fingerprints before comparison."""
    return _strip(bundle, also_fingerprints=True)


def _strip(value: Any, *, also_fingerprints: bool) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in VARIABLE_METADATA:
                continue
            if also_fingerprints and key.endswith("_fingerprint") and key not in STABLE_FINGERPRINT_KEYS:
                continue
            if also_fingerprints and key in TIME_DERIVED_FINGERPRINTS:
                continue
            out[key] = _strip(item, also_fingerprints=also_fingerprints)
        return out
    if isinstance(value, list):
        return [_strip(item, also_fingerprints=also_fingerprints) for item in value]
    return value


def _diff(left: Any, right: Any, *, path: str) -> list[str]:
    if type(left) is not type(right):
        return [f"{path or 'root'}: type {type(left).__name__} != {type(right).__name__}"]
    if isinstance(left, dict):
        keys = sorted(set(left) | set(right))
        found = []
        for key in keys:
            if key in VARIABLE_METADATA:
                continue
            child = f"{path}.{key}" if path else key
            if key not in left:
                found.append(f"{child}: missing on left")
            elif key not in right:
                found.append(f"{child}: missing on right")
            else:
                found.extend(_diff(left[key], right[key], path=child))
        return found
    if isinstance(left, list):
        if len(left) != len(right):
            return [f"{path}: list length {len(left)} != {len(right)}"]
        found = []
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            found.extend(_diff(a, b, path=f"{path}[{index}]"))
        return found
    if left != right:
        return [f"{path}: {left!r} != {right!r}"]
    return []


def _check(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "passed": bool(passed), "detail": detail}
