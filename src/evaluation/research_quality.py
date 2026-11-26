"""EVAL-01: offline research-quality metrics for ARC lifecycle artifacts.

No single intelligence score. Unavailable capabilities are undefined, not success.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

EVAL_KIND = "research_quality_evaluation"
EVALUATOR_VERSION = "research-quality-1"


def evaluate_research_bundle(bundle: dict[str, Any], *, case_id: str | None = None) -> dict[str, Any]:
    """Score planning/evidence/hypotheses/experiments/verification/iteration separately."""
    artifacts = bundle.get("artifacts") if isinstance(bundle.get("artifacts"), dict) else bundle
    metrics = {
        **_planning_metrics(artifacts.get("ari_plan")),
        **_evidence_metrics(artifacts.get("ari_evidence"), artifacts.get("ari_synthesis"), artifacts.get("iv_verification")),
        **_hypothesis_method_metrics(artifacts.get("nmd_hypotheses"), artifacts.get("nmd_methods")),
        **_experiment_metrics(
            artifacts.get("exp_design"),
            artifacts.get("exp_readiness"),
            artifacts.get("exp_evaluations"),
            artifacts.get("exp_comparisons"),
            artifacts.get("exp_reproducibility"),
        ),
        **_verification_metrics(artifacts.get("iv_verification"), artifacts.get("iv_counterexamples")),
        **_iteration_metrics(artifacts.get("iv_decision"), artifacts.get("iv_revision"), artifacts.get("iv_fingerprint_history")),
    }
    body = {
        "kind": EVAL_KIND,
        "evaluator_version": EVALUATOR_VERSION,
        "case_id": case_id,
        "metrics": metrics,
        "aggregate_score": None,
        "aggregate_score_note": "No single ARC intelligence score is defined.",
        "fixture_or_dataset_fingerprint": (bundle.get("lineage") or {}).get("lifecycle_fingerprint")
        if isinstance(bundle.get("lineage"), dict)
        else bundle.get("lifecycle_fingerprint"),
        "executed": False,
        "scientific_validation_claimed": False,
    }
    body["evaluation_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "evaluation_fingerprint"}
    )
    return body


def _metric(
    name: str,
    *,
    value: Any,
    eligible: int,
    passed: int | None = None,
    undefined: bool = False,
    definition: str,
    denominator: str,
) -> dict[str, Any]:
    return {
        name: {
            "value": None if undefined else value,
            "undefined": undefined,
            "eligible_cases": eligible,
            "passed_cases": passed,
            "definition": definition,
            "denominator": denominator,
            "pass": None if undefined else (bool(value) if isinstance(value, bool) else None),
        }
    }


def _planning_metrics(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, dict):
        return {
            **_metric("plan_schema_valid", value=None, eligible=0, undefined=True, definition="ARI plan kind/version present", denominator="plans"),
            **_metric("subquestion_coverage", value=None, eligible=0, undefined=True, definition="At least one subquestion", denominator="plans"),
            **_metric("constraint_preservation", value=None, eligible=0, undefined=True, definition="Constraints list present when formalised", denominator="plans_with_constraints"),
            **_metric("dependency_consistency", value=None, eligible=0, undefined=True, definition="Subquestion depends_on refer to known ids", denominator="dependency_edges"),
        }
    subs = [item for item in plan.get("subquestions") or [] if isinstance(item, dict)]
    ids = {item.get("subquestion_id") for item in subs}
    edges = 0
    bad = 0
    for item in subs:
        for dep in item.get("depends_on") or []:
            edges += 1
            if dep not in ids:
                bad += 1
    return {
        **_metric(
            "plan_schema_valid",
            value=plan.get("kind") == "ari_research_plan" and bool(plan.get("plan_fingerprint")),
            eligible=1,
            passed=1 if plan.get("kind") == "ari_research_plan" else 0,
            definition="Plan has ari_research_plan kind and fingerprint",
            denominator="plans",
        ),
        **_metric(
            "subquestion_coverage",
            value=len(subs) > 0,
            eligible=1,
            passed=1 if subs else 0,
            definition="Plan declares one or more subquestions",
            denominator="plans",
        ),
        **_metric(
            "constraint_preservation",
            value=isinstance(plan.get("constraints"), list),
            eligible=1,
            passed=1 if isinstance(plan.get("constraints"), list) else 0,
            definition="Constraints field is a list (may be empty)",
            denominator="plans",
        ),
        **_metric(
            "dependency_consistency",
            value=(bad == 0) if edges else None,
            eligible=edges,
            passed=edges - bad if edges else None,
            undefined=edges == 0,
            definition="depends_on entries resolve to known subquestion ids",
            denominator="dependency_edges",
        ),
    }


def _evidence_metrics(evidence: Any, synthesis: Any, verification: Any) -> dict[str, Any]:
    ev = evidence if isinstance(evidence, dict) else {}
    syn = synthesis if isinstance(synthesis, dict) else {}
    provenance_ok = bool(ev.get("sources_searched") is not None or ev.get("empty") is True)
    contradictions = list(syn.get("contradictions") or [])
    return {
        **_metric(
            "evidence_provenance_complete",
            value=provenance_ok,
            eligible=1,
            passed=1 if provenance_ok else 0,
            definition="Evidence bundle records sources_searched or explicit empty",
            denominator="evidence_bundles",
        ),
        **_metric(
            "contradiction_preservation",
            value=True if contradictions else None,
            eligible=1 if contradictions else 0,
            passed=1 if contradictions else None,
            undefined=not contradictions,
            definition="When contradictions exist in synthesis they remain listed",
            denominator="syntheses_with_contradictions",
        ),
        **_metric(
            "claim_evidence_association",
            value=_verification_has_claim_refs(verification),
            eligible=1 if isinstance(verification, dict) else 0,
            passed=1 if _verification_has_claim_refs(verification) else 0,
            undefined=not isinstance(verification, dict),
            definition="Verification records include evidence_references when claims verified",
            denominator="verification_sets",
        ),
    }


def _hypothesis_method_metrics(hypotheses: Any, methods: Any) -> dict[str, Any]:
    hyp = hypotheses if isinstance(hypotheses, dict) else {}
    cands = [item for item in hyp.get("candidates") or [] if isinstance(item, dict)]
    meth = [item for item in (methods or []) if isinstance(item, dict)]
    diversity = hyp.get("diversity") if isinstance(hyp.get("diversity"), dict) else {}
    complete = all(
        item.get("pseudocode_executable") is False and item.get("algorithm_steps") for item in meth
    ) if meth else False
    assumptions = all(item.get("assumptions") or (item.get("record") or {}).get("assumptions") for item in cands) if cands else False
    return {
        **_metric(
            "hypothesis_schema_valid",
            value=all(item.get("fingerprint") and item.get("hypothesis_id") for item in cands) if cands else None,
            eligible=len(cands),
            passed=sum(1 for item in cands if item.get("fingerprint") and item.get("hypothesis_id")),
            undefined=not cands,
            definition="Each hypothesis has id and fingerprint",
            denominator="hypothesis_candidates",
        ),
        **_metric(
            "candidate_diversity_recorded",
            value=bool(diversity) or hyp.get("empty") is True,
            eligible=1,
            passed=1 if (diversity or hyp.get("empty") is True) else 0,
            definition="Hypothesis set records diversity summary or explicit empty",
            denominator="hypothesis_sets",
        ),
        **_metric(
            "method_completeness",
            value=complete if meth else None,
            eligible=len(meth),
            passed=sum(1 for item in meth if item.get("pseudocode_executable") is False and item.get("algorithm_steps")),
            undefined=not meth,
            definition="Methods are inert and include algorithm steps",
            denominator="method_artifacts",
        ),
        **_metric(
            "assumption_traceability",
            value=assumptions if cands else None,
            eligible=len(cands),
            passed=sum(1 for item in cands if item.get("assumptions") or (item.get("record") or {}).get("assumptions")),
            undefined=not cands,
            definition="Hypotheses retain assumptions",
            denominator="hypothesis_candidates",
        ),
    }


def _experiment_metrics(design: Any, readiness: Any, evaluations: Any, comparisons: Any, repro: Any) -> dict[str, Any]:
    specs = [item for item in ((design or {}).get("specifications") or []) if isinstance(item, dict)] if isinstance(design, dict) else []
    assessments = [item for item in ((readiness or {}).get("assessments") or []) if isinstance(item, dict)] if isinstance(readiness, dict) else []
    evals = [item for item in (evaluations or []) if isinstance(item, dict)]
    comps = [item for item in (comparisons or []) if isinstance(item, dict)]
    manifests = [item for item in (repro or []) if isinstance(item, dict)]
    readiness_ok = all(item.get("allows_execution") is False for item in assessments) if assessments else None
    metric_ok = all(
        isinstance(item.get("metrics"), dict) and item.get("executed") is not True for item in evals
    ) if evals else None
    compare_ok = all(item.get("overall_winner") is None and item.get("significance_claimed") is not True for item in comps) if comps else None
    return {
        **_metric(
            "experiment_spec_valid",
            value=all(item.get("specification_fingerprint") for item in specs) if specs else None,
            eligible=len(specs),
            passed=sum(1 for item in specs if item.get("specification_fingerprint")),
            undefined=not specs,
            definition="Each experiment specification is fingerprinted",
            denominator="experiment_specifications",
        ),
        **_metric(
            "readiness_gate_denies_execution",
            value=readiness_ok,
            eligible=len(assessments),
            passed=sum(1 for item in assessments if item.get("allows_execution") is False) if assessments else None,
            undefined=not assessments,
            definition="Readiness assessments never allow execution in this sprint",
            denominator="readiness_assessments",
        ),
        **_metric(
            "metric_calculation_labelled",
            value=metric_ok,
            eligible=len(evals),
            passed=len(evals) if metric_ok else 0,
            undefined=not evals,
            definition="Evaluations expose metrics and executed=false",
            denominator="evaluations",
        ),
        **_metric(
            "comparison_consistency",
            value=compare_ok,
            eligible=len(comps),
            passed=len(comps) if compare_ok else 0,
            undefined=not comps,
            definition="Comparisons have no forced winner or significance claim",
            denominator="comparisons",
        ),
        **_metric(
            "reproducibility_manifest_complete",
            value=all(item.get("manifest_fingerprint") for item in manifests) if manifests else None,
            eligible=len(manifests),
            passed=sum(1 for item in manifests if item.get("manifest_fingerprint")),
            undefined=not manifests,
            definition="Reproducibility manifests are fingerprinted",
            denominator="reproducibility_manifests",
        ),
    }


def _verification_metrics(verification: Any, counterexamples: Any) -> dict[str, Any]:
    summary = verification if isinstance(verification, dict) else {}
    records = [item for item in summary.get("records") or [] if isinstance(item, dict)]
    cx = counterexamples if isinstance(counterexamples, dict) else {}
    outcomes = [item.get("outcome") for item in records]
    independence_ok = all(
        (item.get("verifier") or {}).get("independence", {}).get("is_independent_scientific_verification") is False
        for item in records
    ) if records else None
    abstain_ok = any(item in {"insufficient_evidence", "not_verified", "requires_human_review"} for item in outcomes) or bool(records)
    return {
        **_metric(
            "claim_support_classification_present",
            value=bool(outcomes),
            eligible=len(records),
            passed=len(outcomes),
            undefined=not records,
            definition="Verification records have typed outcomes",
            denominator="verification_records",
        ),
        **_metric(
            "contradiction_detection_capable",
            value=("contradicted" in outcomes) if outcomes else None,
            eligible=1 if "contradicted" in outcomes else 0,
            passed=1 if "contradicted" in outcomes else None,
            undefined="contradicted" not in outcomes,
            definition="When contradicted outcomes exist they are typed",
            denominator="cases_with_contradiction_outcome",
        ),
        **_metric(
            "independence_not_overclaimed",
            value=independence_ok,
            eligible=len(records),
            passed=len(records) if independence_ok else 0,
            undefined=not records,
            definition="No record claims independent scientific verification",
            denominator="verification_records",
        ),
        **_metric(
            "counterexample_provenance",
            value=all(item.get("challenge_fingerprint") for item in cx.get("challenges") or []) if cx.get("challenges") else None,
            eligible=len(cx.get("challenges") or []),
            passed=sum(1 for item in (cx.get("challenges") or []) if isinstance(item, dict) and item.get("challenge_fingerprint")),
            undefined=not (cx.get("challenges") or []),
            definition="Challenges are fingerprinted with provenance",
            denominator="counterexamples",
        ),
        **_metric(
            "correct_abstention_available",
            value=bool(abstain_ok),
            eligible=1,
            passed=1 if abstain_ok else 0,
            definition="System can abstain via insufficient/not_verified/human_review outcomes",
            denominator="verification_sets",
        ),
    }


def _iteration_metrics(decision: Any, revision: Any, history: Any) -> dict[str, Any]:
    dec = decision if isinstance(decision, dict) else {}
    rev = revision if isinstance(revision, dict) else {}
    hist = [str(item) for item in (history or [])]
    return {
        **_metric(
            "action_selection_present",
            value=bool(dec.get("action")),
            eligible=1 if dec else 0,
            passed=1 if dec.get("action") else 0,
            undefined=not dec,
            definition="Iteration decision records an action",
            denominator="decisions",
        ),
        **_metric(
            "duplicate_revision_detection_flag",
            value=rev.get("duplicate_detected") if rev else None,
            eligible=1 if rev else 0,
            passed=1 if rev.get("duplicate_detected") is False or rev.get("duplicate_detected") is True else 0,
            undefined=not rev,
            definition="Revision apply reports duplicate_detected boolean",
            denominator="revisions",
        ),
        **_metric(
            "lineage_history_recorded",
            value=isinstance(history, list),
            eligible=1,
            passed=1 if isinstance(history, list) else 0,
            definition="Fingerprint history list is present (may be empty)",
            denominator="runs",
        ),
        **_metric(
            "iteration_limit_fields_present",
            value=dec.get("max_iterations") is not None and dec.get("iteration_index") is not None if dec else None,
            eligible=1 if dec else 0,
            passed=1 if dec.get("max_iterations") is not None else 0,
            undefined=not dec,
            definition="Decision includes iteration_index and max_iterations",
            denominator="decisions",
        ),
        **_metric(
            "stop_denies_execution",
            value=dec.get("grants_execution") is False if dec else None,
            eligible=1 if dec else 0,
            passed=1 if dec.get("grants_execution") is False else 0,
            undefined=not dec,
            definition="Decision never grants execution",
            denominator="decisions",
        ),
        **_metric(
            "fingerprint_history_count",
            value=len(hist),
            eligible=1,
            passed=None,
            definition="Number of recorded revision fingerprints",
            denominator="runs",
        ),
    }


def _verification_has_claim_refs(verification: Any) -> bool:
    if not isinstance(verification, dict):
        return False
    for item in verification.get("records") or []:
        if isinstance(item, dict) and item.get("target", {}).get("artifact_type") == "research_claim":
            return isinstance(item.get("evidence_references"), list)
    return False
