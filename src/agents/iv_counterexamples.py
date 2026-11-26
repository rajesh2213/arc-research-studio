"""IV-04: bounded counterexample / adversarial challenge generator.

`no_counterexample_found_within_scope` is not proof of correctness.
Never claims disproof unless evidence actually establishes it.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

IV_CHALLENGE_KIND = "iv_counterexample_challenge"
NO_COUNTEREXAMPLE_WITHIN_SCOPE = "no_counterexample_found_within_scope"
DEFAULT_MAX_CHALLENGES = 8


def generate_counterexamples(
    *,
    claims: list[dict[str, Any]] | None = None,
    hypotheses: list[dict[str, Any]] | None = None,
    methods: list[dict[str, Any]] | None = None,
    experiment_specs: list[dict[str, Any]] | None = None,
    verification_records: list[dict[str, Any]] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    fixture_evaluation: dict[str, Any] | None = None,
    max_challenges: int = DEFAULT_MAX_CHALLENGES,
    experiment_budget: int = 0,
) -> dict[str, Any]:
    """Build bounded proposed/evaluated challenges from available artifacts only."""
    max_challenges = max(0, min(int(max_challenges), DEFAULT_MAX_CHALLENGES))
    # Budget 0 still allows challenge *proposals* and fixture-labelled evaluation only.
    challenges: list[dict[str, Any]] = []

    for hyp in hypotheses or []:
        if len(challenges) >= max_challenges:
            break
        if not isinstance(hyp, dict):
            continue
        assumptions = list(hyp.get("assumptions") or [])
        record = hyp.get("record") if isinstance(hyp.get("record"), dict) else {}
        assumptions += list(record.get("assumptions") or [])
        for assumption in assumptions[:2]:
            if len(challenges) >= max_challenges:
                break
            challenges.append(
                _challenge(
                    target_id=str(hyp.get("hypothesis_id") or "hypothesis"),
                    target_type="hypothesis",
                    violated_assumption=str(assumption),
                    rationale=f"Violate stated assumption: {assumption}",
                    kind="violated_assumption",
                    provenance={"source": "hypothesis.assumptions"},
                    expected_behavior="Claimed predictions should not be relied upon under violated assumptions.",
                    status="proposed_challenge",
                )
            )
        for condition in list(hyp.get("failure_conditions") or record.get("failure_conditions") or [])[:1]:
            if len(challenges) >= max_challenges:
                break
            challenges.append(
                _challenge(
                    target_id=str(hyp.get("hypothesis_id") or "hypothesis"),
                    target_type="hypothesis",
                    violated_assumption=str(condition),
                    rationale=f"Stated failure condition as challenge: {condition}",
                    kind="stated_failure_condition",
                    provenance={"source": "hypothesis.failure_conditions"},
                    expected_behavior="Hypothesis should be marked failed if condition is observed.",
                    status="proposed_challenge",
                )
            )

    for method in methods or []:
        if len(challenges) >= max_challenges:
            break
        if not isinstance(method, dict):
            continue
        method_id = str(method.get("method_id") or "method")
        challenges.append(
            _challenge(
                target_id=method_id,
                target_type="method_artifact",
                violated_assumption="inputs are well-formed and non-empty",
                rationale="Empty/malformed input boundary for declared inputs.",
                kind="empty_or_malformed_inputs",
                provenance={"source": "method.inputs", "inputs": method.get("inputs") or []},
                expected_behavior="Method should record failure or refuse rather than silently succeed.",
                status="proposed_challenge",
            )
        )
        if not (method.get("baselines") or []):
            if len(challenges) < max_challenges:
                challenges.append(
                    _challenge(
                        target_id=method_id,
                        target_type="method_artifact",
                        violated_assumption="baseline comparison available",
                        rationale="Missing baseline prevents superiority claims.",
                        kind="missing_baseline",
                        provenance={"source": "method.baselines"},
                        expected_behavior="No superiority claim without baseline.",
                        status="proposed_challenge",
                    )
                )

    for spec in experiment_specs or []:
        if len(challenges) >= max_challenges:
            break
        if not isinstance(spec, dict):
            continue
        challenges.append(
            _challenge(
                target_id=str(spec.get("experiment_id") or "experiment"),
                target_type="experiment_specification",
                violated_assumption="train/test leakage controls hold",
                rationale="Challenge data-leakage control statement.",
                kind="data_leakage_risk",
                provenance={"source": "experiment.data_split", "split": spec.get("data_split")},
                expected_behavior="Leakage should invalidate claimed generalization.",
                status="proposed_challenge",
            )
        )

    # Conflicting evidence challenges from verification records
    for record in verification_records or []:
        if len(challenges) >= max_challenges:
            break
        if not isinstance(record, dict):
            continue
        if record.get("outcome") == "contradicted" or record.get("contradictions"):
            challenges.append(
                _challenge(
                    target_id=str((record.get("target") or {}).get("artifact_id") or record.get("verification_id")),
                    target_type=str((record.get("target") or {}).get("artifact_type") or "claim"),
                    violated_assumption="evidence is consistent",
                    rationale="Verification found contradictions; preserve as adversarial challenge.",
                    kind="conflicting_evidence",
                    provenance={
                        "source": "verification_record",
                        "verification_id": record.get("verification_id"),
                        "contradictions": record.get("contradictions") or [],
                    },
                    expected_behavior="Contradiction remains unresolved; no forced resolution.",
                    status="proposed_challenge",
                    impact="blocks_accept_within_scope",
                    recommended_action="request_human_review",
                )
            )

    # Degenerate math from methods
    for method in methods or []:
        if len(challenges) >= max_challenges:
            break
        if not isinstance(method, dict):
            continue
        math = method.get("mathematical_definition") if isinstance(method.get("mathematical_definition"), dict) else {}
        expr = math.get("expression")
        if isinstance(expr, str) and ("/0" in expr.replace(" ", "") or "1/0" in expr.replace(" ", "")):
            challenges.append(
                _challenge(
                    target_id=str(method.get("method_id") or "method"),
                    target_type="mathematical_formulation",
                    violated_assumption="expression is defined on the stated domain",
                    rationale="Degenerate divide-by-zero style expression marker.",
                    kind="degenerate_mathematical_case",
                    provenance={"source": "method.mathematical_definition", "expression": expr},
                    expected_behavior="Formulation should be rejected or revised.",
                    status="proposed_challenge",
                    impact="requires_revision",
                    recommended_action="revise_method",
                )
            )

    # Fixture-labelled evaluation of a boundary case when a fixture is supplied
    evaluated = []
    if isinstance(fixture_evaluation, dict) and fixture_evaluation.get("predictions") is not None:
        from agents.exp_metrics import evaluate_predictions

        result = evaluate_predictions(
            task=str(fixture_evaluation.get("task") or "classification"),
            y_true=fixture_evaluation.get("y_true"),
            y_pred=fixture_evaluation.get("predictions")
            if fixture_evaluation.get("y_pred") is None
            else fixture_evaluation.get("y_pred"),
            metrics=list(fixture_evaluation.get("metrics") or ["precision", "recall", "f1"]),
            synthetic=True,
            evidence_class="evaluated_fixture_only",
            source_fingerprint=(fixture_evaluation.get("dataset") or {}).get("fingerprint")
            if isinstance(fixture_evaluation.get("dataset"), dict)
            else None,
        )
        challenge = _challenge(
            target_id="fixture-boundary",
            target_type="evaluation_fixture",
            violated_assumption="metrics remain defined under boundary/imbalanced inputs",
            rationale="Evaluate supplied synthetic fixture as an adversarial boundary case.",
            kind="imbalanced_or_boundary_fixture",
            provenance={
                "source": "synthetic_fixture",
                "dataset": fixture_evaluation.get("dataset"),
            },
            expected_behavior="Undefined metrics must not be reported as zero without an undefined flag.",
            observed_behavior={
                "metrics": result.get("metrics"),
                "warnings": result.get("warnings"),
            },
            status="evaluated_fixture",
            impact="informational",
            recommended_action="preserve_fixture_label",
            disproves=False,
        )
        challenge["fixture_evaluation_result"] = result
        challenges.append(challenge)
        evaluated.append(challenge["challenge_id"])

    # Metric trade-off challenge from comparisons implied by verification follow-ups
    for claim in claims or []:
        if len(challenges) >= max_challenges:
            break
        if isinstance(claim, dict) and claim.get("support_status") == "contested":
            challenges.append(
                _challenge(
                    target_id=str(claim.get("claim_id") or "claim"),
                    target_type="research_claim",
                    violated_assumption="single coherent support status",
                    rationale="Contested claim remains a challenge case.",
                    kind="metric_or_evidence_tradeoff",
                    provenance={"source": "claim.support_status", "claim": claim.get("text")},
                    expected_behavior="Do not collapse contested evidence into verified.",
                    status="proposed_challenge",
                )
            )

    scoped = challenges[:max_challenges]
    status = NO_COUNTEREXAMPLE_WITHIN_SCOPE if not scoped else "challenges_generated"
    return {
        "kind": "iv_counterexample_set",
        "status": status,
        "challenges": scoped,
        "count": len(scoped),
        "max_challenges": max_challenges,
        "evaluated_fixture_ids": evaluated,
        "experiment_budget": experiment_budget,
        "execution_dispatcher_invoked": False,
        "correctness_proven": False,
        "disproof_claimed": False,
        "note": (
            "no_counterexample_found_within_scope is not proof of correctness."
            if status == NO_COUNTEREXAMPLE_WITHIN_SCOPE
            else "Challenges are scoped proposals or fixture evaluations; not automatic disproof."
        ),
        "limitations": [
            "Challenge depth bounded by max_challenges.",
            "No generated-code execution.",
            "Observed behavior recorded only when a fixture was actually evaluated.",
        ],
    }


def _challenge(
    *,
    target_id: str,
    target_type: str,
    violated_assumption: str,
    rationale: str,
    kind: str,
    provenance: dict[str, Any],
    expected_behavior: str | None,
    status: str,
    observed_behavior: Any = None,
    impact: str = "requires_attention",
    recommended_action: str = "revise_hypothesis",
    disproves: bool = False,
) -> dict[str, Any]:
    body = {
        "kind": IV_CHALLENGE_KIND,
        "challenge_id": None,
        "target_id": target_id,
        "target_type": target_type,
        "challenge_kind": kind,
        "violated_assumption_or_condition": violated_assumption,
        "construction_rationale": rationale,
        "evidence_or_fixture_provenance": provenance,
        "expected_behavior": expected_behavior,
        "observed_behavior": observed_behavior,
        "status": status,  # proposed_challenge | evaluated_fixture
        "impact": impact,
        "recommended_action": recommended_action,
        "disproves_target": disproves,
        "proof_of_incorrectness": False,
        "executed_experiment": False,
    }
    # Use underscores so IDs cannot form the substring "sk-" (checkpoint secret scanner).
    digest = canonical_fingerprint({"t": target_id, "r": rationale})[:12]
    body["challenge_id"] = f"cx_{kind}_{digest}"
    body["challenge_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "challenge_fingerprint"}
    )
    return body
