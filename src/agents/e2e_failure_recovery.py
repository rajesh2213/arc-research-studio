"""E2E-02: typed failure states that preserve prior valid artifacts."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

FAILURE_KIND = "e2e_stage_failure"


def record_stage_failure(
    *,
    stage: str,
    code: str,
    detail: str,
    prior_artifacts: dict[str, Any] | None = None,
    retryable: bool = False,
    advance_blocked: bool = True,
) -> dict[str, Any]:
    """Preserve previously committed artifacts and return a typed failure."""
    prior = {
        key: value
        for key, value in (prior_artifacts or {}).items()
        if value is not None
    }
    body = {
        "kind": FAILURE_KIND,
        "stage": stage,
        "code": code,
        "detail": detail,
        "status": "failed",
        "advance_blocked": advance_blocked,
        "retryable": retryable,
        "misleading_success": False,
        "preserved_artifact_keys": sorted(prior.keys()),
        "preserved_artifacts": prior,
        "executed": False,
        "execution_dispatcher_invoked": False,
        "allows_execution": False,
    }
    body["failure_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key not in {"failure_fingerprint", "preserved_artifacts"}}
    )
    return body


def classify_transition_failure(stage: str, error: Any) -> dict[str, Any]:
    """Map common transition errors to stable codes."""
    text = str(error or "")
    mapping = {
        "invalid_intake": "invalid_intake",
        "Planning failed": "planner_failure",
        "planning_failed": "planner_failure",
        "Evidence gathering failed": "evidence_retrieval_unavailable",
        "Insufficient evidence": "empty_evidence",
        "Hypothesis is invalid": "malformed_hypothesis",
        "Critique failed": "critique_failure",
        "experiment_lifecycle_failed": "experiment_stage_failure",
        "verification_lifecycle_failed": "verification_blocked",
        "persistence_unavailable": "persistence_failure",
    }
    code = "stage_failure"
    for needle, mapped in mapping.items():
        if needle.lower() in text.lower() or needle == stage:
            code = mapped
            break
    if stage == "intake" and "invalid" in text.lower():
        code = "invalid_intake"
    return {"stage": stage, "code": code, "detail": text or "unspecified failure"}


FAILURE_SCENARIOS = (
    "invalid_intake",
    "planner_failure",
    "evidence_retrieval_unavailable",
    "empty_evidence",
    "contradictory_evidence",
    "malformed_hypothesis",
    "method_validation_failure",
    "missing_experiment_dataset",
    "missing_baseline",
    "readiness_denial",
    "invalid_evaluation_data",
    "metric_undefined",
    "comparison_inconclusive",
    "verification_blocked",
    "counterexample_generation_failure",
    "duplicate_revision",
    "iteration_limit",
    "persistence_failure",
    "report_generation_failure",
)


def simulate_failure_matrix(prior_artifacts: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Deterministic typed failures for each named transition (offline fixtures)."""
    prior = prior_artifacts or {"ari_plan": {"kind": "ari_research_plan", "version": 1}}
    rows = []
    for code in FAILURE_SCENARIOS:
        rows.append(
            record_stage_failure(
                stage=code,
                code=code,
                detail=f"Typed failure fixture for {code}.",
                prior_artifacts=prior,
                retryable=code
                in {
                    "evidence_retrieval_unavailable",
                    "persistence_failure",
                    "planner_failure",
                },
                advance_blocked=True,
            )
        )
    return rows
