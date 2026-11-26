""": IV-01–05 and AI-01–03 scenarios A–L (offline, no execution)."""

from __future__ import annotations

from agents.ai_iteration import (
    ACCEPT_WITHIN_SCOPE,
    REVISE_HYPOTHESIS,
    STOP_BUDGET_EXHAUSTED,
    STOP_CAPABILITY_UNAVAILABLE,
    STOP_DUPLICATE_REVISION,
    STOP_ITERATION_LIMIT,
    apply_revision_action,
    decide_iteration,
    revise_hypothesis,
)
from agents.exp_design import design_experiments
from agents.iv_claims import verify_claims
from agents.iv_counterexamples import NO_COUNTEREXAMPLE_WITHIN_SCOPE, generate_counterexamples
from agents.iv_independence import SAME_MODEL_SELF_CRITIQUE, classify_independence
from agents.iv_lifecycle import run_verification_iteration
from agents.iv_math_method import verify_mathematical_formulation, verify_method_artifact
from agents.iv_protocol import (
    CONTRADICTED,
    INSUFFICIENT_EVIDENCE,
    NOT_VERIFIED,
    REQUIRES_HUMAN_REVIEW,
    VERIFIED_WITHIN_SCOPE,
)
from agents.nmd_hypotheses import assess_hypothesis_set, build_hypothesis_candidate
from agents.nmd_methods import construct_method_artifact
from agents.research_report import assemble_research_report
from review.human_verification import DeclaredHumanReviewer


def _evidence(chunks: list[tuple[str, str]]) -> list[dict]:
    return [
        {
            "tool": "retrieve_evidence",
            "ok": True,
            "result": {
                "ok": True,
                "evidence": [{"paper_id": pid, "chunk_id": cid, "text": text} for cid, text, pid in [
                    (c, t, c.split("_")[0] if "_" in c else c) for c, t in chunks
                ]],
            },
        }
    ]


def test_scenario_a_supported_claim() -> None:
    evidence = _evidence([("c1", "low rank adaptation matches full fine tuning quality")])
    claims = [
        {
            "claim_id": "claim-001",
            "text": "low rank adaptation matches quality",
            "supporting_references": ["c1"],
        }
    ]
    records = verify_claims(claims, evidence)
    assert records[0]["outcome"] == VERIFIED_WITHIN_SCOPE
    assert records[0]["evidence_references"]
    assert "within_scope" in records[0]["outcome"] or records[0]["outcome"] == VERIFIED_WITHIN_SCOPE
    assert records[0]["numeric_confidence"] is None


def test_scenario_b_contradicted_claim() -> None:
    evidence = _evidence(
        [
            ("c1", "adapter quality improves with rank"),
            ("c2", "adapter quality does not improve with rank"),
        ]
    )
    claims = [
        {
            "claim_id": "claim-002",
            "text": "adapter quality improves with rank",
            "supporting_references": ["c1"],
            "contradicting_references": ["c2"],
        }
    ]
    records = verify_claims(claims, evidence)
    assert records[0]["outcome"] == CONTRADICTED
    assert records[0]["contradictions"]


def test_scenario_c_unsupported_claim() -> None:
    evidence = _evidence([("c1", "unrelated astronomy catalogue")])
    claims = [
        {
            "claim_id": "claim-003",
            "text": "quantum annealing solves protein folding",
            "supporting_references": ["c1"],
        }
    ]
    records = verify_claims(claims, evidence)
    assert records[0]["outcome"] in {NOT_VERIFIED, INSUFFICIENT_EVIDENCE}


def test_scenario_d_mathematical_inconsistency() -> None:
    record = verify_mathematical_formulation(
        {
            "expression": "x + ",
            "symbols": [{"name": "x"}],
        },
        target_id="math-bad",
    )
    assert record["outcome"] in {CONTRADICTED, NOT_VERIFIED}
    assert record["checks_performed"]
    assert any("parse" in str(item.get("check")) for item in record["checks_performed"])


def test_scenario_e_counterexample_fixture_labelled() -> None:
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "model is robust",
            "motivation": "m",
            "proposed_method": "m",
            "assumptions": ["class balance holds"],
            "predictions": ["stable f1"],
            "failure_conditions": ["severe imbalance"],
            "evidence_references": ["c1"],
            "variables": {"independent": ["x"], "dependent": ["y"], "controlled": []},
        },
        hypothesis_id="hypothesis-e",
    )
    bundle = generate_counterexamples(
        hypotheses=[hyp],
        fixture_evaluation={
            "task": "classification",
            "y_true": [1, 1, 1, 0],
            "predictions": [1, 1, 1, 1],
            "metrics": ["precision", "recall", "f1"],
            "dataset": {"dataset_id": "fixture:imbalance", "fingerprint": "fx1"},
        },
        max_challenges=8,
        experiment_budget=0,
    )
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["disproof_claimed"] is False
    evaluated = [item for item in bundle["challenges"] if item.get("status") == "evaluated_fixture"]
    assert evaluated
    assert evaluated[0]["disproves_target"] is False


def test_scenario_f_no_counterexample_not_correctness() -> None:
    bundle = generate_counterexamples(
        claims=[],
        hypotheses=[],
        methods=[],
        experiment_specs=[],
        max_challenges=8,
    )
    assert bundle["status"] == NO_COUNTEREXAMPLE_WITHIN_SCOPE
    assert bundle["correctness_proven"] is False
    assert "not proof" in bundle["note"].lower()


def test_scenario_g_independence_boundary_policy_a() -> None:
    independence = classify_independence(verifier_type="llm_critique", same_model_as_producer=True)
    assert independence["classification"] == SAME_MODEL_SELF_CRITIQUE
    assert independence["is_independent_scientific_verification"] is False
    assert independence["authenticated"] is False
    reviewer = DeclaredHumanReviewer(declared_name="Alex", role="reviewer")
    assert reviewer.authenticated is False
    assert reviewer.independently_verified is False
                                                                                      
    result = run_verification_iteration(
        claims=[
            {
                "claim_id": "claim-g",
                "text": "low rank adaptation matches quality",
                "supporting_references": ["c1"],
            }
        ],
        evidence=_evidence([("c1", "low rank adaptation matches quality")]),
        critique={"weaknesses": [{"issue": "scope"}], "counterexamples": []},
        experiment_budget=0,
    )
    assert result["human_review_fabricated"] is False
    assert result["evidence_classes"]["independent_external_verification"] is False
    critique_records = [
        item
        for item in result["verification"]["records"]
        if item.get("target", {}).get("artifact_type") == "research_critique"
    ]
    assert critique_records[0]["outcome"] == REQUIRES_HUMAN_REVIEW
    assert critique_records[0]["verifier"]["independence"]["classification"] == SAME_MODEL_SELF_CRITIQUE


def test_scenario_h_bounded_revision_lineage() -> None:
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "broad claim",
            "motivation": "m",
            "proposed_method": "m",
            "assumptions": ["a"],
            "predictions": ["p"],
            "failure_conditions": ["f"],
            "evidence_references": ["c1"],
            "variables": {"independent": ["x"], "dependent": ["y"], "controlled": []},
        },
        hypothesis_id="hypothesis-h",
    )
    parent_fp = hyp["fingerprint"]
    revised = revise_hypothesis(
        hyp,
        rationale="contradiction found in verification",
        verification_ids=["iv-1"],
    )
    assert revised["parent_id"] == "hypothesis-h"
    assert revised["parent_fingerprint"] == parent_fp
    assert revised["fingerprint"] != parent_fp
    assert revised["version"] == 2
    assert "revised" in revised["statement"].lower() or revised["revision"]["changes"]


def test_scenario_i_duplicate_revision_stops() -> None:
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "claim",
            "motivation": "m",
            "proposed_method": "m",
            "assumptions": ["a"],
            "predictions": ["p"],
            "failure_conditions": ["f"],
            "evidence_references": ["e"],
            "variables": {"independent": ["x"], "dependent": ["y"], "controlled": []},
        },
        hypothesis_id="hypothesis-i",
    )
    first = revise_hypothesis(hyp, rationale="first")
    decision = decide_iteration(
        verification_summary={"outcome_counts": {"partially_verified": 1}},
        iteration_index=1,
        max_iterations=3,
        experiment_budget=0,
        prior_fingerprints=[first["fingerprint"]],
        latest_revision_fingerprint=first["fingerprint"],
    )
    assert decision["action"] == STOP_DUPLICATE_REVISION
    assert decision["stop"] is True


def test_scenario_j_iteration_limit() -> None:
    decision = decide_iteration(
        verification_summary={"outcome_counts": {"not_verified": 1}},
        iteration_index=3,
        max_iterations=3,
        experiment_budget=0,
    )
    assert decision["action"] == STOP_ITERATION_LIMIT
    assert decision["stop"] is True
    assert decision["grants_execution"] is False


def test_scenario_k_budget_capability_blocker() -> None:
    decision = decide_iteration(
        verification_summary={"outcome_counts": {"verification_blocked": 1}},
        iteration_index=0,
        experiment_budget=0,
        execution_authorized=False,
        exp_readiness={"assessments": [{"allows_execution": False}]},
    )
    assert decision["action"] == STOP_CAPABILITY_UNAVAILABLE
    assert decision["execution_dispatcher_invoked"] is False
                                                                                       
                                               
    budget_decision = decide_iteration(
        verification_summary={"outcome_counts": {"verified_within_scope": 1}},
        iteration_index=0,
        experiment_budget=0,
        execution_authorized=False,
        exp_readiness={"assessments": [{"allows_execution": True}]},
    )
    assert budget_decision["action"] == STOP_BUDGET_EXHAUSTED
    assert budget_decision["grants_execution"] is False


def test_scenario_l_full_lifecycle_evidence_classes() -> None:
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "low rank adaptation matches quality",
            "motivation": "retrieved",
            "proposed_method": "controlled comparison",
            "assumptions": ["same data"],
            "predictions": ["parity"],
            "failure_conditions": ["drop"],
            "evidence_references": ["c1"],
            "variables": {"independent": ["rank"], "dependent": ["quality"], "controlled": ["data"]},
        },
        hypothesis_id="hypothesis-l",
    )
    method = construct_method_artifact(
        hyp,
        baselines=[{"name": "full_ft", "available": True}],
        evaluation_criteria=["f1"],
    )
    design = design_experiments(
        question="Compare adapters",
        nmd_hypotheses=assess_hypothesis_set([hyp]),
        nmd_methods=[method],
        fixture_datasets={
            "dataset_id": "fixture:l",
            "provenance": {"source": "synthetic_fixture"},
        },
    )
    bundle = run_verification_iteration(
        question="Compare adapters",
        claims=[
            {
                "claim_id": "claim-l",
                "text": "low rank adaptation matches quality",
                "supporting_references": ["c1"],
            }
        ],
        evidence=_evidence([("c1", "low rank adaptation matches quality")]),
        critique={"weaknesses": [], "counterexamples": [], "missing_baselines": []},
        nmd_hypotheses=assess_hypothesis_set([hyp]),
        nmd_methods=[method],
        exp_design=design,
        exp_evaluations=[
            {
                "experiment_id": design["specifications"][0]["experiment_id"],
                "evidence_class": "evaluated_fixture_only",
                "executed": False,
                "result_fingerprint": "eval-l",
            }
        ],
        fixture_evaluation={
            "task": "classification",
            "y_true": [1, 0],
            "predictions": [1, 0],
            "dataset": {"dataset_id": "fixture:l"},
        },
        experiment_budget=0,
        execution_authorized=False,
    )
    assert bundle["kind"] == "iv_lifecycle_bundle"
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["experiment_budget"] == 0
    assert bundle["scientific_validation_claimed"] is False
    assert bundle["evidence_classes"]["deterministic_checks"] is True
    assert bundle["evidence_classes"]["evidence_grounded_verification"] is True
    assert bundle["evidence_classes"]["independent_external_verification"] is False
    assert bundle["decision"]["grants_execution"] is False
    report = assemble_research_report(
        project="lab",
        status={"run_id": "r47", "lifecycle": "completed", "stop_reason": "no_actionable_tasks"},
        stored={"run_id": "r47", "question": "q", "lifecycle": "completed", "stop_reason": "no_actionable_tasks"},
        artifacts={
            "iv_lifecycle": bundle,
            "iv_verification": bundle["verification"],
            "iv_counterexamples": bundle["counterexamples"],
            "iv_decision": bundle["decision"],
        },
        checkpoint=None,
        events=[],
    )
    section = report["verification_iteration"]
    assert section["executed"] is False
    assert section["independent_external_verification"] is False


def test_method_static_and_graph_routes() -> None:
    from agents.research_graph import _route_after_experiments, _route_after_verify

    assert _route_after_experiments({"error": None}) == "verify"
    assert _route_after_verify({"error": None}) == "task_plan"
    assert _route_after_verify({"error": "x"}) == "finish"

    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "h",
            "motivation": "m",
            "proposed_method": "m",
            "assumptions": ["a"],
            "predictions": ["p"],
            "failure_conditions": ["f"],
            "evidence_references": ["e"],
            "variables": {"independent": ["x"], "dependent": ["y"], "controlled": []},
        },
        hypothesis_id="hypothesis-m",
    )
    method = construct_method_artifact(hyp, baselines=[{"name": "b", "available": True}])
    record = verify_method_artifact(method)
    assert record["outcome"] in {VERIFIED_WITHIN_SCOPE, "partially_verified"}
    assert record["verifier"]["independence"]["is_formal_proof"] is False


def test_revision_apply_preserves_history() -> None:
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "h",
            "motivation": "m",
            "proposed_method": "m",
            "assumptions": ["a"],
            "predictions": ["p"],
            "failure_conditions": ["f"],
            "evidence_references": ["e"],
            "variables": {"independent": ["x"], "dependent": ["y"], "controlled": []},
        },
        hypothesis_id="hypothesis-r",
    )
    decision = {"action": REVISE_HYPOTHESIS, "rationale": "contradiction found"}
    applied = apply_revision_action(decision, hypotheses=[hyp], prior_fingerprints=[])
    assert applied["historical_artifacts_overwritten"] is False
    assert applied["execution_requested"] is False
    assert applied["revised_hypotheses"][0]["parent_id"] == "hypothesis-r"
