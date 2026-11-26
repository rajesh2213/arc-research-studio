"""AI-01/AI-02: bounded autonomous iteration policy and revision lineage.

Model outputs cannot grant permission or override deterministic gates.
Iterations never become execution requests.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

ACCEPT_WITHIN_SCOPE = "accept_within_scope"
REVISE_HYPOTHESIS = "revise_hypothesis"
REVISE_METHOD = "revise_method"
REVISE_EXPERIMENT_DESIGN = "revise_experiment_design"
GATHER_EXISTING_EVIDENCE = "gather_existing_evidence"
GENERATE_COUNTEREXAMPLES = "generate_counterexamples"
REQUEST_HUMAN_REVIEW = "request_human_review"
STOP_INSUFFICIENT_EVIDENCE = "stop_insufficient_evidence"
STOP_CONTRADICTED = "stop_contradicted"
STOP_CAPABILITY_UNAVAILABLE = "stop_capability_unavailable"
STOP_BUDGET_EXHAUSTED = "stop_budget_exhausted"
STOP_ITERATION_LIMIT = "stop_iteration_limit"
STOP_DUPLICATE_REVISION = "stop_duplicate_revision"

DEFAULT_MAX_ITERATIONS = 3


def decide_iteration(
    *,
    verification_summary: dict[str, Any] | None,
    counterexamples: dict[str, Any] | None = None,
    nmd_assessments: dict[str, Any] | None = None,
    exp_readiness: dict[str, Any] | None = None,
    iteration_index: int = 0,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    experiment_budget: int = 0,
    prior_fingerprints: list[str] | None = None,
    latest_revision_fingerprint: str | None = None,
    execution_authorized: bool = False,
    research_lifecycle: str | None = None,
    research_stop_reason: str | None = None,
) -> dict[str, Any]:
    """Deterministic iteration controller. Fail closed on budget/capability."""
    from agents.research_checkpoint import approval_pause_blocks_automation

    reasons: list[str] = []
    supporting: list[str] = []
    summary = verification_summary if isinstance(verification_summary, dict) else {}
    counts = dict(summary.get("outcome_counts") or {})
    challenges = list((counterexamples or {}).get("challenges") or []) if isinstance(counterexamples, dict) else []

    if approval_pause_blocks_automation(research_lifecycle, research_stop_reason):
        return _decision(
            REQUEST_HUMAN_REVIEW,
            rationale="Research run is paused awaiting human approval; automated iteration cannot clear the gate.",
            reasons=["approval_pause_protected"],
            supporting=supporting,
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    if experiment_budget <= 0:
        reasons.append("experiment_budget_is_zero")
    if not execution_authorized:
        reasons.append("execution_not_authorized")

    # Hard stops first
    if iteration_index >= max_iterations:
        return _decision(
            STOP_ITERATION_LIMIT,
            rationale=f"Iteration index {iteration_index} reached max_iterations={max_iterations}.",
            reasons=reasons + ["iteration_limit"],
            supporting=supporting,
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    prior = list(prior_fingerprints or [])
    if latest_revision_fingerprint and latest_revision_fingerprint in prior:
        return _decision(
            STOP_DUPLICATE_REVISION,
            rationale="Latest revision fingerprint matches a prior revision; ineffective loop detected.",
            reasons=reasons + ["duplicate_fingerprint"],
            supporting=[latest_revision_fingerprint],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    if counts.get("contradicted"):
        # Contradictions: revise once if under limit and not duplicate; else stop
        if iteration_index == 0:
            return _decision(
                REVISE_HYPOTHESIS,
                rationale="Verification reported contradicted outcomes; create a revised hypothesis version.",
                reasons=reasons + ["contradicted_verification"],
                supporting=["verification.outcome_counts.contradicted"],
                iteration_index=iteration_index,
                max_iterations=max_iterations,
                stop=False,
            )
        return _decision(
            STOP_CONTRADICTED,
            rationale="Contradiction remains after revision attempt; stopping without forced resolution.",
            reasons=reasons + ["contradicted_after_revision"],
            supporting=["verification.outcome_counts.contradicted"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    if counts.get("verification_blocked"):
        return _decision(
            STOP_CAPABILITY_UNAVAILABLE,
            rationale="Verification blocked by unavailable capability or execution policy.",
            reasons=reasons + ["verification_blocked"],
            supporting=["verification.outcome_counts.verification_blocked"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    if experiment_budget <= 0 and _requires_execution(exp_readiness):
        return _decision(
            STOP_BUDGET_EXHAUSTED,
            rationale="Experiment budget is 0; live execution path is blocked.",
            reasons=reasons + ["budget_zero"],
            supporting=["experiment_budget"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    if counts.get("insufficient_evidence") or counts.get("not_verified"):
        if iteration_index == 0:
            return _decision(
                GATHER_EXISTING_EVIDENCE,
                rationale="Claims or artifacts lack supporting evidence within retrieved scope.",
                reasons=reasons + ["insufficient_or_not_verified"],
                supporting=["verification.outcome_counts"],
                iteration_index=iteration_index,
                max_iterations=max_iterations,
                stop=False,
            )
        return _decision(
            STOP_INSUFFICIENT_EVIDENCE,
            rationale="Evidence remains insufficient after a gather/revise cycle.",
            reasons=reasons + ["insufficient_evidence_persists"],
            supporting=["verification.outcome_counts"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    # Counterexamples recommending revision
    disproofish = [
        item
        for item in challenges
        if isinstance(item, dict) and item.get("recommended_action") in {REVISE_METHOD, REVISE_HYPOTHESIS, REVISE_EXPERIMENT_DESIGN}
    ]
    if disproofish and iteration_index < max_iterations:
        action = str(disproofish[0].get("recommended_action") or REVISE_METHOD)
        return _decision(
            action,
            rationale="Counterexample set recommends a bounded revision.",
            reasons=reasons + ["counterexample_recommended_revision"],
            supporting=[str(disproofish[0].get("challenge_id"))],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=False,
        )

    if summary.get("any_requires_human_review") or _critique_needs_human(nmd_assessments):
        return _decision(
            REQUEST_HUMAN_REVIEW,
            rationale="Independence or readiness boundary requires human review; none is fabricated.",
            reasons=reasons + ["human_review_required"],
            supporting=["independence_or_nmd_readiness"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
        )

    if counts.get("partially_verified") and not counts.get("verified_within_scope"):
        return _decision(
            REVISE_EXPERIMENT_DESIGN if _exp_incomplete(exp_readiness) else REVISE_METHOD,
            rationale="Only partial verification within scope; revise design or method.",
            reasons=reasons + ["partial_verification"],
            supporting=["verification.outcome_counts.partially_verified"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=False,
        )

    if counts.get("verified_within_scope") and not counts.get("contradicted"):
        return _decision(
            ACCEPT_WITHIN_SCOPE,
            rationale=(
                "Artifacts are verified_within_scope for deterministic/evidence checks only. "
                "This is not scientific validation or independent replication."
            ),
            reasons=reasons + ["verified_within_scope"],
            supporting=["verification.outcome_counts.verified_within_scope"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=True,
            accept_scope="deterministic_and_retrieved_evidence_only",
        )

    if not challenges and (counterexamples or {}).get("status") == "no_counterexample_found_within_scope":
        return _decision(
            GENERATE_COUNTEREXAMPLES
            if iteration_index == 0
            else ACCEPT_WITHIN_SCOPE,
            rationale=(
                "No counterexample found within scope yet; generate bounded challenges once, "
                "or accept within scope without claiming correctness."
                if iteration_index == 0
                else "No counterexample found within tested scope; accept_within_scope is not proof of correctness."
            ),
            reasons=reasons + ["no_counterexample_within_scope"],
            supporting=["counterexamples.status"],
            iteration_index=iteration_index,
            max_iterations=max_iterations,
            stop=iteration_index > 0,
            accept_scope="no_counterexample_within_scope_only" if iteration_index > 0 else None,
        )

    return _decision(
        STOP_INSUFFICIENT_EVIDENCE,
        rationale="No accept path available; fail closed.",
        reasons=reasons + ["fail_closed_default"],
        supporting=[],
        iteration_index=iteration_index,
        max_iterations=max_iterations,
        stop=True,
    )


def revise_hypothesis(
    hypothesis: dict[str, Any],
    *,
    rationale: str,
    verification_ids: list[str] | None = None,
    challenge_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Create a new hypothesis version; do not overwrite history."""
    parent = dict(hypothesis)
    parent_id = str(parent.get("hypothesis_id") or "hypothesis")
    version = int(parent.get("version") or 1) + 1
    record = dict(parent.get("record") or {})
    statement = str(parent.get("statement") or record.get("hypothesis") or "")
    revised_statement = statement
    if rationale and "contradict" in rationale.lower():
        revised_statement = f"{statement} [revised: narrow scope after contradiction]"
        record["hypothesis"] = revised_statement
    body = {
        **parent,
        "hypothesis_id": f"{parent_id}-r{version}",
        "parent_id": parent_id,
        "parent_fingerprint": parent.get("fingerprint"),
        "version": version,
        "statement": revised_statement,
        "record": record,
        "revision": {
            "rationale": rationale,
            "verification_ids": list(verification_ids or []),
            "challenge_ids": list(challenge_ids or []),
            "changes": ["statement_scope_note"] if revised_statement != statement else ["metadata_only"],
        },
        "discovery_claim": False,
        "novelty_claim": False,
    }
    body["fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "fingerprint"}
    )
    return body


def revise_method(
    method: dict[str, Any],
    *,
    rationale: str,
    verification_ids: list[str] | None = None,
    challenge_ids: list[str] | None = None,
) -> dict[str, Any]:
    parent = dict(method)
    parent_id = str(parent.get("method_id") or "method")
    version = int(parent.get("version") or 1) + 1
    steps = list(parent.get("algorithm_steps") or [])
    if "Record revision rationale before evaluation." not in steps:
        steps = steps + ["Record revision rationale before evaluation."]
    body = {
        **parent,
        "method_id": f"{parent_id}-r{version}",
        "parent_method_id": parent_id,
        "parent_fingerprint": parent.get("candidate_fingerprint") or parent.get("fingerprint"),
        "version": version,
        "algorithm_steps": steps,
        "pseudocode_executable": False,
        "ready_for_code_execution": False,
        "revision": {
            "rationale": rationale,
            "verification_ids": list(verification_ids or []),
            "challenge_ids": list(challenge_ids or []),
            "changes": ["algorithm_steps_append_revision_note"],
        },
        "discovery_claim": False,
    }
    body["candidate_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key not in {"candidate_fingerprint", "fingerprint"}}
    )
    return body


def revise_experiment_spec(
    spec: dict[str, Any],
    *,
    rationale: str,
    verification_ids: list[str] | None = None,
) -> dict[str, Any]:
    from agents.exp_design import bump_specification_version

    bumped = bump_specification_version(spec, reason=rationale)
    bumped["revision"] = {
        "rationale": rationale,
        "verification_ids": list(verification_ids or []),
        "changes": ["specification_version_bump"],
    }
    return bumped


def detect_duplicate_revision(candidate_fingerprint: str, history: list[str]) -> bool:
    return candidate_fingerprint in set(history)


def apply_revision_action(
    decision: dict[str, Any],
    *,
    hypotheses: list[dict[str, Any]] | None = None,
    methods: list[dict[str, Any]] | None = None,
    experiment_specs: list[dict[str, Any]] | None = None,
    verification_ids: list[str] | None = None,
    challenge_ids: list[str] | None = None,
    prior_fingerprints: list[str] | None = None,
) -> dict[str, Any]:
    """Apply a revise_* decision once, detecting duplicates."""
    action = decision.get("action")
    rationale = str(decision.get("rationale") or "")
    prior = list(prior_fingerprints or [])
    revised_hypotheses: list[dict[str, Any]] = []
    revised_methods: list[dict[str, Any]] = []
    revised_specs: list[dict[str, Any]] = []
    duplicate = False

    if action == REVISE_HYPOTHESIS:
        for hyp in hypotheses or []:
            if not isinstance(hyp, dict):
                continue
            new = revise_hypothesis(
                hyp,
                rationale=rationale,
                verification_ids=verification_ids,
                challenge_ids=challenge_ids,
            )
            if detect_duplicate_revision(new["fingerprint"], prior):
                duplicate = True
            revised_hypotheses.append(new)
            prior.append(new["fingerprint"])
    elif action == REVISE_METHOD:
        for method in methods or []:
            if not isinstance(method, dict):
                continue
            new = revise_method(
                method,
                rationale=rationale,
                verification_ids=verification_ids,
                challenge_ids=challenge_ids,
            )
            fp = new["candidate_fingerprint"]
            if detect_duplicate_revision(fp, prior):
                duplicate = True
            revised_methods.append(new)
            prior.append(fp)
    elif action == REVISE_EXPERIMENT_DESIGN:
        for spec in experiment_specs or []:
            if not isinstance(spec, dict):
                continue
            new = revise_experiment_spec(spec, rationale=rationale, verification_ids=verification_ids)
            fp = str(new.get("specification_fingerprint") or "")
            if fp and detect_duplicate_revision(fp, prior):
                duplicate = True
            revised_specs.append(new)
            if fp:
                prior.append(fp)

    return {
        "action": action,
        "revised_hypotheses": revised_hypotheses,
        "revised_methods": revised_methods,
        "revised_experiment_specs": revised_specs,
        "fingerprint_history": prior,
        "duplicate_detected": duplicate,
        "historical_artifacts_overwritten": False,
        "execution_requested": False,
    }


def _decision(
    action: str,
    *,
    rationale: str,
    reasons: list[str],
    supporting: list[str],
    iteration_index: int,
    max_iterations: int,
    stop: bool,
    accept_scope: str | None = None,
) -> dict[str, Any]:
    body = {
        "kind": "ai_iteration_decision",
        "action": action,
        "rationale": rationale,
        "reasons": reasons,
        "supporting_artifacts": supporting,
        "iteration_index": iteration_index,
        "max_iterations": max_iterations,
        "stop": stop,
        "accept_scope": accept_scope,
        "grants_execution": False,
        "execution_dispatcher_invoked": False,
        "experiment_budget_consumed": 0,
        "model_override_denied": True,
        "scientific_validation_claimed": False,
    }
    body["decision_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "decision_fingerprint"}
    )
    return body


def _requires_execution(exp_readiness: dict[str, Any] | None) -> bool:
    if not isinstance(exp_readiness, dict):
        return False
    for item in exp_readiness.get("assessments") or []:
        if isinstance(item, dict) and item.get("allows_execution") is True:
            return True
    return False


def _exp_incomplete(exp_readiness: dict[str, Any] | None) -> bool:
    if not isinstance(exp_readiness, dict):
        return False
    for item in exp_readiness.get("assessments") or []:
        if isinstance(item, dict) and item.get("state") in {"design_incomplete", "blocked_missing_dataset", "blocked_missing_baseline"}:
            return True
    return False


def _critique_needs_human(nmd_assessments: dict[str, Any] | None) -> bool:
    if not isinstance(nmd_assessments, dict):
        return False
    for item in nmd_assessments.get("assessments") or []:
        if isinstance(item, dict) and item.get("state") in {"needs_clarification", "needs_more_evidence"}:
            return True
    return False
