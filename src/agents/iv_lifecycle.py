"""AI-03: orchestrate verification → counterexamples → decision → revision/stop.

Connects ARI/NMD/EXP artifacts without a parallel research framework.
"""

from __future__ import annotations

from typing import Any

from agents.ai_iteration import (
    DEFAULT_MAX_ITERATIONS,
    REVISE_EXPERIMENT_DESIGN,
    REVISE_HYPOTHESIS,
    REVISE_METHOD,
    STOP_DUPLICATE_REVISION,
    apply_revision_action,
    decide_iteration,
)
from agents.iv_claims import verify_claims
from agents.iv_counterexamples import generate_counterexamples
from agents.iv_independence import SAME_MODEL_SELF_CRITIQUE, classify_independence
from agents.iv_math_method import verify_experiment_artifacts, verify_method_artifact
from agents.iv_protocol import REQUIRES_HUMAN_REVIEW, build_verification_record, summarize_verification_set
from science.independent_validation import canonical_fingerprint

IV_LIFECYCLE_KIND = "iv_lifecycle_bundle"


def run_verification_iteration(
    *,
    question: str | None = None,
    claims: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    critique: dict[str, Any] | None = None,
    nmd_hypotheses: dict[str, Any] | None = None,
    nmd_methods: list[dict[str, Any]] | None = None,
    nmd_assessments: dict[str, Any] | None = None,
    exp_design: dict[str, Any] | None = None,
    exp_readiness: dict[str, Any] | None = None,
    exp_evaluations: list[dict[str, Any]] | None = None,
    exp_comparisons: list[dict[str, Any]] | None = None,
    fixture_evaluation: dict[str, Any] | None = None,
    iteration_index: int = 0,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    max_challenges: int = 8,
    experiment_budget: int = 0,
    execution_authorized: bool = False,
    prior_fingerprints: list[str] | None = None,
    run_id: str | None = None,
    research_lifecycle: str | None = None,
    research_stop_reason: str | None = None,
) -> dict[str, Any]:
    """Full IV+AI pass. Never invokes an execution dispatcher."""
    from agents.research_checkpoint import refuse_automation_over_approval_pause

    refuse_automation_over_approval_pause(
        lifecycle=research_lifecycle,
        stop_reason=research_stop_reason,
    )
    hyp_candidates = []
    if isinstance(nmd_hypotheses, dict):
        hyp_candidates = [item for item in nmd_hypotheses.get("candidates") or [] if isinstance(item, dict)]
    methods = [item for item in (nmd_methods or []) if isinstance(item, dict)]
    specs = []
    if isinstance(exp_design, dict):
        specs = [item for item in exp_design.get("specifications") or [] if isinstance(item, dict)]

    claim_records = verify_claims(claims, evidence)
    method_records = [verify_method_artifact(method) for method in methods]
    exp_records = verify_experiment_artifacts(
        specifications=specs,
        evaluations=exp_evaluations,
        comparisons=exp_comparisons,
    )

    critique_record = None
    if isinstance(critique, dict):
        independence = classify_independence(
            verifier_type="llm_critique",
            same_model_as_producer=True,
        )
        critique_record = build_verification_record(
            target_id="critique-bundle",
            target_type="research_critique",
            target_fingerprint=critique.get("fingerprint"),
            claims_under_review=["model critique weaknesses and counterexamples"],
            verification_questions=["Is this critique independent verification?"],
            acceptance_criteria=["Same-model critique must not be labelled independent."],
            procedure="Classify existing critique independence; do not treat it as verification.",
            checks_performed=[
                {
                    "check": "independence_boundary",
                    "passed": independence["classification"] == SAME_MODEL_SELF_CRITIQUE,
                    "detail": independence["classification"],
                }
            ],
            checks_unavailable=[
                {
                    "check": "human_review",
                    "reason": "No human verification action is fabricated.",
                }
            ],
            findings=[
                "Existing critique retained as same_model_self_critique.",
                "Critique is not independent scientific verification.",
            ],
            contradictions=[],
            assumptions=[],
            limitations=["Separate graph nodes do not create independence."],
            confidence_rationale="Independence classification is explicit and non-numeric.",
            outcome=REQUIRES_HUMAN_REVIEW,
            follow_up_actions=[{"action": "request_human_review"}],
            verifier_type="llm_critique",
            independence=independence,
        )

    all_records = claim_records + method_records + exp_records
    if critique_record is not None:
        all_records.append(critique_record)
    summary = summarize_verification_set(all_records)

    counterexamples = generate_counterexamples(
        claims=claims,
        hypotheses=hyp_candidates,
        methods=methods,
        experiment_specs=specs,
        verification_records=all_records,
        evidence=evidence,
        fixture_evaluation=fixture_evaluation,
        max_challenges=max_challenges,
        experiment_budget=experiment_budget,
    )

    decision = decide_iteration(
        verification_summary=summary,
        counterexamples=counterexamples,
        nmd_assessments=nmd_assessments,
        exp_readiness=exp_readiness,
        iteration_index=iteration_index,
        max_iterations=max_iterations,
        experiment_budget=experiment_budget,
        prior_fingerprints=prior_fingerprints,
        execution_authorized=execution_authorized,
        research_lifecycle=research_lifecycle,
        research_stop_reason=research_stop_reason,
    )

    revision = None
    fingerprint_history = list(prior_fingerprints or [])
    if decision.get("action") in {REVISE_HYPOTHESIS, REVISE_METHOD, REVISE_EXPERIMENT_DESIGN}:
        revision = apply_revision_action(
            decision,
            hypotheses=hyp_candidates,
            methods=methods,
            experiment_specs=specs,
            verification_ids=[item.get("verification_id") for item in all_records if isinstance(item, dict)],
            challenge_ids=[item.get("challenge_id") for item in counterexamples.get("challenges") or []],
            prior_fingerprints=fingerprint_history,
        )
        fingerprint_history = list(revision.get("fingerprint_history") or fingerprint_history)
        if revision.get("duplicate_detected"):
            decision = decide_iteration(
                verification_summary=summary,
                counterexamples=counterexamples,
                nmd_assessments=nmd_assessments,
                exp_readiness=exp_readiness,
                iteration_index=iteration_index,
                max_iterations=max_iterations,
                experiment_budget=experiment_budget,
                prior_fingerprints=fingerprint_history,
                latest_revision_fingerprint=(fingerprint_history[-1] if fingerprint_history else None),
                execution_authorized=execution_authorized,
            )
            if decision.get("action") != STOP_DUPLICATE_REVISION:
                decision = {
                    **decision,
                    "action": STOP_DUPLICATE_REVISION,
                    "stop": True,
                    "rationale": "Duplicate revision fingerprint detected; terminating iteration.",
                }

    evidence_classes = {
        "internal_self_critique": bool(critique_record),
        "deterministic_checks": True,
        "evidence_grounded_verification": bool(claim_records),
        "independent_external_verification": False,
        "human_verification": False,
        "fixture_only_counterexamples": bool(counterexamples.get("evaluated_fixture_ids")),
        "evaluated_counterexamples": bool(counterexamples.get("evaluated_fixture_ids")),
    }

    body = {
        "kind": IV_LIFECYCLE_KIND,
        "question": question,
        "run_id": run_id,
        "verification": summary,
        "counterexamples": counterexamples,
        "decision": decision,
        "revision": revision,
        "iteration_index": iteration_index,
        "max_iterations": max_iterations,
        "fingerprint_history": fingerprint_history,
        "evidence_classes": evidence_classes,
        "stop": bool(decision.get("stop")),
        "execution_dispatcher_invoked": False,
        "allows_execution": False,
        "experiment_budget": experiment_budget,
        "executed": False,
        "discovery_claim": False,
        "scientific_validation_claimed": False,
        "human_review_fabricated": False,
        "policy_a": {"authenticated": False, "independently_verified": False},
    }
    body["lifecycle_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "lifecycle_fingerprint"}
    )
    return body
