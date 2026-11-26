"""EXP-01: research-driven experiment design from ARI/NMD artifacts.

Produces versioned specifications. Does not execute experiments. Does not invent
datasets, scores, sample sizes, or statistical guarantees.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

EXP_DESIGN_KIND = "exp_experiment_specification"
EXP_DESIGN_VERSION = 1


def design_experiments(
    *,
    question: str,
    run_id: str | None = None,
    ari_plan: dict[str, Any] | None = None,
    ari_evidence: dict[str, Any] | None = None,
    ari_gaps: dict[str, Any] | None = None,
    nmd_hypotheses: dict[str, Any] | None = None,
    nmd_methods: list[dict[str, Any]] | None = None,
    nmd_assessments: dict[str, Any] | None = None,
    problem_context: dict[str, Any] | None = None,
    fixture_datasets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one specification per competing hypothesis/method pair."""
    methods_by_parent = {
        str(item.get("parent_hypothesis_id")): item
        for item in (nmd_methods or [])
        if isinstance(item, dict) and item.get("parent_hypothesis_id")
    }
    assessments = {
        str(item.get("hypothesis_id")): item
        for item in ((nmd_assessments or {}).get("assessments") or [])
        if isinstance(item, dict) and item.get("hypothesis_id")
    }
    candidates = []
    if isinstance(nmd_hypotheses, dict):
        candidates = [item for item in nmd_hypotheses.get("candidates") or [] if isinstance(item, dict)]
    specs: list[dict[str, Any]] = []
    for index, hypothesis in enumerate(candidates):
        hyp_id = str(hypothesis.get("hypothesis_id") or f"hypothesis-{index + 1:03d}")
        method = methods_by_parent.get(hyp_id)
        readiness = assessments.get(hyp_id) or {}
        specs.append(
            _design_one(
                question=question,
                run_id=run_id,
                version=1,
                hypothesis=hypothesis,
                method=method,
                readiness=readiness,
                ari_plan=ari_plan,
                ari_evidence=ari_evidence,
                ari_gaps=ari_gaps,
                problem_context=problem_context,
                fixture_datasets=fixture_datasets,
            )
        )
    if not specs and isinstance(nmd_hypotheses, dict) and nmd_hypotheses.get("empty"):
        incomplete = _incomplete_design(
            question=question,
            run_id=run_id,
            reason=str(nmd_hypotheses.get("empty_reason") or "No hypothesis candidates."),
            missing=["hypothesis_candidate"],
            ari_plan=ari_plan,
            problem_context=problem_context,
        )
        return {
            "kind": "exp_design_set",
            "specifications": [incomplete],
            "count": 1,
            "competing": False,
            "discovery_claim": False,
            "executed": False,
        }
    return {
        "kind": "exp_design_set",
        "specifications": specs,
        "count": len(specs),
        "competing": len(specs) > 1,
        "discovery_claim": False,
        "executed": False,
        "note": "Multiple designs preserve disagreements; no automatic winner.",
    }


def bump_specification_version(spec: dict[str, Any], *, reason: str) -> dict[str, Any]:
    """Create a new version; historical specs are not rewritten."""
    body = dict(spec)
    prior = int(body.get("version") or 1)
    body["version"] = prior + 1
    body["parent_specification_id"] = body.get("experiment_id")
    body["experiment_id"] = f"{body.get('experiment_id')}-v{body['version']}"
    body["revision_reason"] = reason
    body["stale"] = False
    body["specification_fingerprint"] = None
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def mark_stale(spec: dict[str, Any], *, reason: str, upstream_fingerprint: str | None = None) -> dict[str, Any]:
    marked = dict(spec)
    marked["stale"] = True
    marked["stale_reason"] = reason
    marked["upstream_fingerprint"] = upstream_fingerprint
    return marked


def _design_one(
    *,
    question: str,
    run_id: str | None,
    version: int,
    hypothesis: dict[str, Any],
    method: dict[str, Any] | None,
    readiness: dict[str, Any],
    ari_plan: dict[str, Any] | None,
    ari_evidence: dict[str, Any] | None,
    ari_gaps: dict[str, Any] | None,
    problem_context: dict[str, Any] | None,
    fixture_datasets: dict[str, Any] | None,
) -> dict[str, Any]:
    hyp_id = str(hypothesis.get("hypothesis_id") or "hypothesis-unknown")
    method_id = None if method is None else method.get("method_id")
    experiment_id = f"exp-{hyp_id}-v{version}"
    record = hypothesis.get("record") if isinstance(hypothesis.get("record"), dict) else {}
    variables = record.get("variables") if isinstance(record.get("variables"), dict) else {}
    missing: list[str] = []
    dataset_req = _dataset_requirements(ari_evidence, fixture_datasets)
    if not dataset_req.get("available"):
        missing.append("dataset")
    baselines = _baselines(method, readiness)
    if not baselines:
        missing.append("baseline")
    if readiness.get("state") not in {"ready_for_evaluation", "proposed"} and readiness.get("handoff_to_evaluation") is not True:
        if readiness.get("state") in {"needs_more_evidence", "needs_clarification", "unsupported", "refuted"}:
            missing.append(f"hypothesis_readiness:{readiness.get('state')}")
    gaps = []
    if isinstance(ari_gaps, dict):
        gaps = [item.get("gap_id") for item in ari_gaps.get("gaps") or [] if isinstance(item, dict)]
    body: dict[str, Any] = {
        "kind": EXP_DESIGN_KIND,
        "schema_version": EXP_DESIGN_VERSION,
        "experiment_id": experiment_id,
        "version": version,
        "stale": False,
        "parent_run_id": run_id,
        "parent_plan_fingerprint": None if not isinstance(ari_plan, dict) else ari_plan.get("plan_fingerprint"),
        "parent_hypothesis_id": hyp_id,
        "parent_method_id": method_id,
        "parent_hypothesis_fingerprint": hypothesis.get("fingerprint"),
        "parent_method_fingerprint": None if method is None else method.get("candidate_fingerprint"),
        "research_question": question,
        "hypothesis_statement": hypothesis.get("statement") or record.get("hypothesis"),
        "claim_under_test": hypothesis.get("statement") or record.get("hypothesis"),
        "testable_predictions": list(hypothesis.get("testable_predictions") or record.get("predictions") or []),
        "expected_observations": list(hypothesis.get("testable_predictions") or record.get("predictions") or []),
        "variables": {
            "independent": list(variables.get("independent") or []),
            "dependent": list(variables.get("dependent") or []),
            "controlled": list(variables.get("controlled") or []),
        },
        "dataset_requirements": dataset_req,
        "inclusion_exclusion": {
            "include": ["records matching declared scope"],
            "exclude": ["records without provenance"],
        },
        "data_split": {
            "split": dataset_req.get("split") or "development",
            "leakage_controls": ["no test labels in training features when a split exists"],
            "seed": 0,
        },
        "baselines": baselines,
        "comparison_methods": [method.get("method_name")] if method else [],
        "metrics": _metrics_for(method, ari_plan),
        "metric_definitions": {
            "note": "Metric formulas are defined by the deterministic evaluator; undefined ≠ zero.",
        },
        "evaluation_protocol": {
            "mode": "fixture_or_existing_evidence_only",
            "aggregation": "mean over scored items; unscored items excluded",
            "executed_experiment": False,
        },
        "ablation_requirements": _ablations(method),
        "sample_size_rationale": None,
        "sample_size_note": "No sample-size or power guarantee is invented.",
        "random_seeds": [0],
        "determinism_requirements": ["evaluator must be deterministic for identical fixture inputs"],
        "resource_estimates": None,
        "resource_note": "Resource estimates are omitted unless supported by a registered capability.",
        "failure_conditions": list(hypothesis.get("failure_conditions") or record.get("failure_conditions") or []),
        "stopping_rules": [
            "budget_exhausted",
            "blocked_execution_policy",
            "insufficient_evidence",
            "inconclusive_comparison",
        ],
        "required_capabilities": list((method or {}).get("required_capabilities") or ["deterministic_evaluator"]),
        "authorization_required": True,
        "budget_requirements": {"experiment_execution_budget": 0, "allows_execution": False},
        "reproducibility": {
            "required": True,
            "records": ["specification_fingerprint", "dataset_fingerprint", "evaluator_version"],
        },
        "known_unknowns": list((ari_plan or {}).get("uncertainty") or []) if isinstance(ari_plan, dict) else [],
        "assumptions": list(hypothesis.get("assumptions") or record.get("assumptions") or [])
        + list((problem_context or {}).get("assumptions") or []),
        "constraints": (
            list((ari_plan or {}).get("constraints") or []) if isinstance(ari_plan, dict) else []
        )
        + list((problem_context or {}).get("constraints") or []),
        "limitations": [
            "Specification is a plan, not an executed experiment.",
            "Experiment-execution budget remains zero.",
            "Generated code and proposed algorithms are not executed.",
        ],
        "related_gap_ids": [item for item in gaps if item],
        "related_subquestions": [
            item.get("subquestion_id")
            for item in ((ari_plan or {}).get("subquestions") or [])
            if isinstance(item, dict)
        ]
        if isinstance(ari_plan, dict)
        else [],
        "missing_information": missing,
        "complete": not missing,
        "executed": False,
        "discovery_claim": False,
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def _incomplete_design(
    *,
    question: str,
    run_id: str | None,
    reason: str,
    missing: list[str],
    ari_plan: dict[str, Any] | None,
    problem_context: dict[str, Any] | None,
) -> dict[str, Any]:
    body = {
        "kind": EXP_DESIGN_KIND,
        "schema_version": EXP_DESIGN_VERSION,
        "experiment_id": "exp-incomplete-v1",
        "version": 1,
        "stale": False,
        "parent_run_id": run_id,
        "research_question": question,
        "hypothesis_statement": None,
        "claim_under_test": None,
        "complete": False,
        "missing_information": missing,
        "incomplete_reason": reason,
        "budget_requirements": {"experiment_execution_budget": 0, "allows_execution": False},
        "constraints": list((problem_context or {}).get("constraints") or []),
        "limitations": ["Incomplete design preserved; nothing was executed."],
        "executed": False,
        "discovery_claim": False,
        "parent_plan_fingerprint": None if not isinstance(ari_plan, dict) else ari_plan.get("plan_fingerprint"),
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def _dataset_requirements(
    ari_evidence: dict[str, Any] | None,
    fixture_datasets: dict[str, Any] | None,
) -> dict[str, Any]:
    fixtures = fixture_datasets if isinstance(fixture_datasets, dict) else {}
    if fixtures.get("dataset_id"):
        return {
            "dataset_id": fixtures.get("dataset_id"),
            "split": fixtures.get("split") or "development",
            "provenance": fixtures.get("provenance") or {"source": "synthetic_fixture"},
            "available": True,
            "synthetic": True,
            "fingerprint": fixtures.get("fingerprint"),
        }
    sources = list((ari_evidence or {}).get("sources_searched") or []) if isinstance(ari_evidence, dict) else []
    if sources:
        return {
            "dataset_id": "retrieved_evidence_bundle",
            "split": "development",
            "provenance": {"source": "ari_evidence", "sources_searched": sources[:20]},
            "available": True,
            "synthetic": False,
            "fingerprint": None,
        }
    return {
        "dataset_id": None,
        "split": None,
        "provenance": None,
        "available": False,
        "synthetic": False,
        "fingerprint": None,
        "missing": "No dataset fixture and no retrieved evidence sources.",
    }


def _baselines(method: dict[str, Any] | None, readiness: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name in readiness.get("required_baseline_comparisons") or []:
        if name:
            rows.append({"name": name, "provenance": "critique_required", "available": False})
    for item in (method or {}).get("baselines") or []:
        if isinstance(item, dict):
            rows.append({**item, "available": item.get("available", True)})
        elif isinstance(item, str) and item.strip():
            rows.append({"name": item.strip(), "provenance": "method_artifact", "available": True})
    # Do not invent baselines; missing baseline is an explicit typed gap.
    return rows


def _ablations(method: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(method, dict):
        return []
    steps = method.get("algorithm_steps") or []
    if len(steps) < 2:
        return []
    return [
        {
            "ablation_id": "ablate-final-step",
            "parent_method_id": method.get("method_id"),
            "description": "Omit the final algorithm step for sensitivity checking.",
            "available": False,
            "note": "Ablation outcome is not fabricated.",
        }
    ]


def _metrics_for(method: dict[str, Any] | None, ari_plan: dict[str, Any] | None) -> list[str]:
    criteria = []
    if isinstance(ari_plan, dict):
        criteria = [str(item) for item in ari_plan.get("evaluation_criteria") or [] if item]
    if criteria:
        return criteria[:8]
    if method and (method.get("outputs") or []):
        return ["mae", "mse", "precision", "recall", "f1"]
    return ["recall_at_k", "precision_at_k", "reciprocal_rank", "precision", "recall", "f1", "mae", "rmse"]
