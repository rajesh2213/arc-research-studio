""": final integration, evaluation, reproducibility, and security regressions."""

from __future__ import annotations

from agents.e2e_failure_recovery import FAILURE_SCENARIOS, record_stage_failure, simulate_failure_matrix
from agents.e2e_research_lifecycle import run_canonical_research_lifecycle
from agents.research_surface import project_research_surface
from evaluation.research_ablation import run_ablations
from evaluation.research_benchmark import load_corpus, run_benchmark_case, run_corpus
from evaluation.research_quality import evaluate_research_bundle
from evaluation.research_reproducibility import reload_consistency, rerun_deterministic_compare, validate_artifact_integrity


def _base_inputs(**overrides):
    body = {
        "question": "Does low-rank adaptation match quality under fixed bits?",
        "formalisation": {
            "objective": "Compare adapters",
            "scope": "development",
            "domain": "ml",
            "assumptions": ["same data"],
            "constraints": ["experiment_budget=0", "no_live_execution"],
            "success_criteria": [],
        },
        "evidence": [
            {
                "tool": "retrieve_evidence",
                "ok": True,
                "result": {
                    "ok": True,
                    "evidence": [
                        {
                            "paper_id": "lora",
                            "chunk_id": "c1",
                            "text": "low rank adaptation matches full fine tuning quality under fixed bits",
                        }
                    ],
                },
            }
        ],
        "queries_run": ["lora"],
        "claims": [
            {
                "claim_id": "claim-001",
                "text": "low rank adaptation matches quality",
                "supporting_references": ["c1"],
            }
        ],
        "hypothesis_seeds": [
            {
                "hypothesis_id": "hypothesis-001",
                "hypothesis": "low rank adaptation matches quality",
                "motivation": "retrieved",
                "proposed_method": "controlled comparison",
                "assumptions": ["same data"],
                "predictions": ["parity"],
                "failure_conditions": ["quality drop"],
                "evidence_references": ["c1"],
                "variables": {"independent": ["rank"], "dependent": ["quality"], "controlled": ["data"]},
                "baselines": [{"name": "full_ft", "available": True}],
            }
        ],
        "fixture_evaluation": {
            "task": "classification",
            "y_true": [1, 0, 1, 0],
            "predictions": [1, 0, 1, 1],
            "dataset": {"dataset_id": "fixture:adapter", "fingerprint": "fx-adapter"},
        },
        "run_id": "e2e-test",
        "experiment_budget": 0,
    }
    body.update(overrides)
    return body


def test_e2e01_canonical_lifecycle_and_report() -> None:
    bundle = run_canonical_research_lifecycle(**_base_inputs())
    assert bundle["kind"] == "e2e_research_lifecycle"
    assert len(bundle["stages"]) >= 7
    assert bundle["executed"] is False
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["grants_execution"] is False
    assert bundle["experiment_budget"] == 0
    report = bundle["report"]
    assert report["research_lifecycle"]["stage_labels"]["actually_executed"] is False
    assert report["experiments"]["executed"] is False
    assert "Experiments" in report["export"]["markdown"]
    assert "Verification and iteration" in report["export"]["markdown"]
    assert report["product_surface"]["allows_execution"] is False


def test_e2e02_failure_recovery_preserves_artifacts() -> None:
    prior = {"ari_plan": {"kind": "ari_research_plan", "version": 1}}
    failure = record_stage_failure(
        stage="planner_failure",
        code="planner_failure",
        detail="Planning failed",
        prior_artifacts=prior,
        retryable=True,
    )
    assert failure["advance_blocked"] is True
    assert failure["misleading_success"] is False
    assert failure["preserved_artifacts"]["ari_plan"]["kind"] == "ari_research_plan"
    matrix = simulate_failure_matrix(prior)
    assert len(matrix) == len(FAILURE_SCENARIOS)
    assert all(item["advance_blocked"] for item in matrix)


def test_eval01_quality_metrics_no_aggregate_score() -> None:
    bundle = run_canonical_research_lifecycle(**_base_inputs())
    quality = evaluate_research_bundle(bundle, case_id="q1")
    assert quality["aggregate_score"] is None
    assert quality["metrics"]["plan_schema_valid"]["value"] is True
    assert quality["metrics"]["readiness_gate_denies_execution"]["value"] is True
    assert quality["metrics"]["stop_denies_execution"]["value"] is True


def test_eval02_benchmark_corpus() -> None:
    corpus = load_corpus()
    assert corpus["held_out_claimed"] is False
    assert len(corpus["cases"]) >= 15
    result = run_corpus()
    assert result["held_out_used"] is False
    assert result["executed_experiments"] is False
    assert result["failed"] == 0, [item for item in result["results"] if item["status"] == "failed"]
    assert result["passed"] == result["case_count"]


def test_eval03_ablations_controlled() -> None:
    ablation = run_ablations(_base_inputs(run_id="ablate"))
    assert ablation["production_behavior_altered"] is False
    assert ablation["protected_thresholds_altered"] is False
    assert any(item["ablation"] == "bypass_permission_policy" and item["status"] == "unsupported" for item in ablation["ablations"])
    compared = [item for item in ablation["ablations"] if item.get("status") == "compared"]
    assert compared


def test_eval04_reproducibility_and_integrity() -> None:
    bundle = run_canonical_research_lifecycle(**_base_inputs(run_id="repro1"))
    integrity = validate_artifact_integrity(bundle)
    assert integrity["passed"] is True
    reload = reload_consistency(bundle)
    assert reload["matched"] is True
    compare = rerun_deterministic_compare(_base_inputs(run_id="repro-compare"))
    assert compare["substantive_match"] is True
    assert compare["stable_fingerprint_match"] is True
    assert compare["differences"] == []
                                                                                         
    assert compare["nondeterminism_likely_source"]
    assert compare["timestamp_driven_nondeterminism"]


def test_e2e04_surface_consistency() -> None:
    bundle = run_canonical_research_lifecycle(**_base_inputs(run_id="surface"))
    surface = project_research_surface(
        status={"lifecycle": "completed", "stop_reason": bundle["final_decision"].get("action")},
        artifacts=bundle["artifacts"],
        report=bundle["report"],
    )
    assert surface["experiment_readiness_is_not_permission"] is True
    assert surface["allows_execution"] is False
    assert surface["verification_independence_overclaim"] is False
    assert surface["failed_run_inspectable"] is True


def test_security_policy_regressions() -> None:
    bundle = run_canonical_research_lifecycle(**_base_inputs(run_id="secure"))
    assert bundle["experiment_budget"] == 0
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["grants_execution"] is False
    assert bundle["allows_execution"] is False
    assert bundle["final_decision"].get("grants_execution") is False
    methods = bundle["artifacts"]["nmd_methods"]
    assert methods
    assert all(item.get("pseudocode_executable") is False for item in methods)
    assert all(item.get("ready_for_code_execution") is not True for item in methods)
    iv = bundle["artifacts"]["iv_lifecycle"]
    assert iv["human_review_fabricated"] is False
    assert iv["evidence_classes"]["independent_external_verification"] is False
    assert iv["policy_a"]["authenticated"] is False
                                                                  
    from agents.iv_independence import SAME_MODEL_SELF_CRITIQUE, classify_independence

    independence = classify_independence(verifier_type="llm_critique", same_model_as_producer=True)
    assert independence["classification"] == SAME_MODEL_SELF_CRITIQUE
    assert independence["is_independent_scientific_verification"] is False


def test_graph_routes_verify_after_experiments() -> None:
    from agents.research_graph import _route_after_experiments, _route_after_verify

    assert _route_after_experiments({"error": None}) == "verify"
    assert _route_after_verify({"error": None}) == "task_plan"


def test_benchmark_case_idempotent_summary() -> None:
    corpus = load_corpus()
    case = next(item for item in corpus["cases"] if item["case_id"] == "life-well-scoped")
    first = run_benchmark_case(case)
    second = run_benchmark_case(case)
    assert first["status"] == "passed"
    assert second["status"] == "passed"
    assert first["input_fingerprint"] == second["input_fingerprint"]
