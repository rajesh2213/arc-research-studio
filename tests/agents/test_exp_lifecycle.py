""": EXP-01–06 scenarios A–H (deterministic, offline, no execution)."""

from __future__ import annotations

from agents.ari_evidence import link_evidence_to_plan
from agents.ari_gaps import detect_knowledge_gaps
from agents.ari_planning import build_ari_plan
from agents.exp_comparison import compare_candidates
from agents.exp_design import design_experiments
from agents.exp_lifecycle import apply_upstream_change, run_experiment_lifecycle
from agents.exp_metrics import evaluate_predictions
from agents.exp_readiness import (
    BLOCKED_BUDGET,
    BLOCKED_EXECUTION_POLICY,
    DESIGN_INCOMPLETE,
    EVALUATED_FIXTURE_ONLY,
    READY_FOR_REVIEW,
    assess_experiment_readiness,
)
from agents.nmd_critique import assess_candidate_readiness
from agents.nmd_hypotheses import assess_hypothesis_set, build_hypothesis_candidate
from agents.nmd_methods import construct_method_artifact
from agents.research_report import assemble_research_report


def _hypothesis(statement: str, hyp_id: str, *, refs: list[str] | None = None) -> dict:
    return build_hypothesis_candidate(
        {
            "hypothesis": statement,
            "motivation": "fixture",
            "proposed_method": "controlled comparison",
            "assumptions": ["iid samples"],
            "predictions": ["metric improves under declared conditions"],
            "failure_conditions": ["metric collapses"],
            "evidence_references": refs or ["paper-a"],
            "variables": {
                "independent": ["method"],
                "dependent": ["f1"],
                "controlled": ["split"],
            },
        },
        hypothesis_id=hyp_id,
    )


def _method(hyp: dict, *, baselines: list | None = None) -> dict:
    return construct_method_artifact(
        hyp,
        evaluation_criteria=["f1", "precision", "recall"],
        baselines=baselines or [],
    )


def _plan_and_evidence(*, with_sources: bool = True) -> tuple[dict, dict | None, dict]:
    plan = build_ari_plan(
        {
            "subquestions": ["Does adapter A beat B?", "Which baseline applies?"],
            "search_queries": ["adapter", "baseline"],
            "required_evidence": ["paper", "baseline"],
            "evaluation_criteria": ["precision", "recall", "f1"],
        },
        question="Compare adapters",
        formalisation={"objective": "Compare", "constraints": ["budget=0"]},
    )
    evidence = None
    gaps = detect_knowledge_gaps(
        objective="Compare adapters",
        plan=plan,
        evidence_bundle={"coverage": {"uncovered_subquestions": [], "complete": with_sources}},
        synthesis={"contradictions": [], "claims_supported": ["c1"], "claims_conflicting": []},
        model_gap={"gap": "open comparison", "why_unsolved": "needs eval", "evidence": []},
    )
    if with_sources:
        evidence = link_evidence_to_plan(
            plan=plan,
            evidence=[
                {
                    "tool": "retrieve_evidence",
                    "ok": True,
                    "result": {
                        "ok": True,
                        "evidence": [{"paper_id": "paper-a", "chunk_id": "c1", "text": "adapter"}],
                    },
                }
            ],
            metadata=[{"query": "adapter"}],
            queries_run=["adapter"],
        )
    return plan, evidence, gaps


def test_scenario_a_complete_design_execution_blocked() -> None:
    plan, evidence, gaps = _plan_and_evidence(with_sources=True)
    hyp = _hypothesis("Adapter A matches B", "hypothesis-001")
    method = _method(hyp, baselines=[{"name": "full_ft", "available": True, "provenance": "fixture"}])
    assessment = assess_candidate_readiness(
        hypothesis=hyp,
        critique={"weaknesses": [], "counterexamples": [], "missing_baselines": [], "proposed_tests": []},
        method_artifact=method,
        evidence_refs_valid=True,
    )
    hyp_set = assess_hypothesis_set([hyp])
    bundle = run_experiment_lifecycle(
        question="Compare adapters",
        run_id="run-a",
        ari_plan=plan,
        ari_evidence=evidence,
        ari_gaps=gaps,
        nmd_hypotheses=hyp_set,
        nmd_methods=[method],
        nmd_assessments={"assessments": [assessment]},
        fixture_evaluation={
            "dataset": {
                "dataset_id": "fixture:adapter_dev",
                "split": "development",
                "provenance": {"source": "synthetic_fixture"},
                "fingerprint": "fixture-ds-1",
            }
        },
        experiment_budget=0,
        execution_authorized=False,
    )
    spec = bundle["design"]["specifications"][0]
    assert spec["complete"] is True
    readiness = bundle["readiness"]["assessments"][0]
    assert readiness["state"] == READY_FOR_REVIEW
    codes = {item["code"] for item in readiness["blockers"]}
    assert BLOCKED_BUDGET in codes
    assert BLOCKED_EXECUTION_POLICY in codes
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["allows_execution"] is False
    assert bundle["executed"] is False
    assert bundle["experiment_budget"] == 0
    assert "stop_budget_zero" in bundle["stop_conditions"]["reasons"]
    assert bundle["stop_conditions"]["retry_allowed"] is False


def test_scenario_b_incomplete_missing_dataset_and_baseline() -> None:
    plan, evidence, gaps = _plan_and_evidence(with_sources=False)
    hyp = _hypothesis("Unverified claim", "hypothesis-002", refs=[])
    method = _method(hyp, baselines=[])
    hyp_set = assess_hypothesis_set([hyp])
    bundle = run_experiment_lifecycle(
        question="Incomplete case",
        ari_plan=plan,
        ari_evidence=evidence,
        ari_gaps=gaps,
        nmd_hypotheses=hyp_set,
        nmd_methods=[method],
        nmd_assessments={"assessments": []},
        experiment_budget=0,
    )
    spec = bundle["design"]["specifications"][0]
    assert spec["complete"] is False
    assert "dataset" in spec["missing_information"]
    assert "baseline" in spec["missing_information"]
    readiness = bundle["readiness"]["assessments"][0]
    assert readiness["state"] == DESIGN_INCOMPLETE
    assert any(item["action"] == "supply_missing_artifacts" for item in bundle["next_actions"])


def test_scenario_c_competing_hypotheses_no_forced_winner() -> None:
    plan, evidence, gaps = _plan_and_evidence()
    h1 = _hypothesis("A wins", "hypothesis-a")
    h2 = _hypothesis("B wins", "hypothesis-b")
    m1 = _method(h1, baselines=[{"name": "base", "available": True}])
    m2 = _method(h2, baselines=[{"name": "base", "available": True}])
    hyp_set = assess_hypothesis_set([h1, h2])
    design = design_experiments(
        question="Compete",
        ari_plan=plan,
        ari_evidence=evidence,
        ari_gaps=gaps,
        nmd_hypotheses=hyp_set,
        nmd_methods=[m1, m2],
        fixture_datasets={"dataset_id": "fixture:compete", "provenance": {"source": "synthetic_fixture"}},
    )
    assert design["count"] == 2
    assert design["competing"] is True
    assert design["discovery_claim"] is False
    assert {item["parent_hypothesis_id"] for item in design["specifications"]} == {
        "hypothesis-a",
        "hypothesis-b",
    }


def test_scenario_d_deterministic_fixture_evaluation() -> None:
    result = evaluate_predictions(
        task="classification",
        y_true=[1, 0, 1, 0],
        y_pred=[1, 0, 1, 1],
        metrics=["precision", "recall", "f1"],
        synthetic=True,
        evidence_class=EVALUATED_FIXTURE_ONLY,
        source_fingerprint="fixture-pred-1",
    )
    assert result["evidence_class"] == EVALUATED_FIXTURE_ONLY
    assert result["synthetic"] is True
    assert result["executed"] is False
    assert result["metrics"]["precision"]["value"] == 2 / 3
    assert result["metrics"]["recall"]["value"] == 1.0
    assert result["result_fingerprint"]


def test_scenario_e_contradictory_inconclusive_comparison() -> None:
    comparison = compare_candidates(
        candidates=[
            {"candidate_id": "cand-a", "metrics": {"f1": 0.9, "latency": 0.2}},
            {"candidate_id": "cand-b", "metrics": {"f1": 0.8, "latency": 0.9}},
        ],
        baselines=[{"name": "base", "available": True, "metrics": {"f1": 0.7, "latency": 0.5}}],
        metric_names=["f1", "latency"],
    )
    assert comparison["overall_winner"] is None
    assert comparison["significance_claimed"] is False
    assert comparison["overall_status"] == "inconclusive"
    assert comparison["tradeoffs"]


def test_scenario_f_ablation_and_baseline_gaps() -> None:
    comparison = compare_candidates(
        candidates=[{"candidate_id": "cand", "metrics": {"f1": 0.5}}],
        baselines=[{"name": "missing-base", "available": False, "metrics": None}],
        ablations=[{"ablation_id": "ablate-x", "available": False, "metrics": None}],
        metric_names=["f1"],
    )
    assert comparison["overall_status"] == "incomplete_missing_baseline"
    assert comparison["missing_baselines"]
    assert comparison["overall_winner"] is None


def test_scenario_g_stale_artifact_immutable_history() -> None:
    hyp = _hypothesis("Original", "hypothesis-g")
    method = _method(hyp, baselines=[{"name": "base", "available": True}])
    design = design_experiments(
        question="Stale",
        nmd_hypotheses=assess_hypothesis_set([hyp]),
        nmd_methods=[method],
        fixture_datasets={"dataset_id": "fixture:stale", "provenance": {"source": "synthetic_fixture"}},
    )
    spec = design["specifications"][0]
    evaluation = evaluate_predictions(
        task="classification",
        y_true=[1, 0],
        y_pred=[1, 0],
        synthetic=True,
        evidence_class=EVALUATED_FIXTURE_ONLY,
    )
    changed = apply_upstream_change(
        specification=spec,
        evaluation=evaluation,
        new_hypothesis_fingerprint="changed-hyp-fp",
        revise=True,
    )
    assert changed["stale"] is True
    assert changed["rewrote_history"] is False
    assert changed["historical_evaluation"]["stale"] is True
    assert changed["historical_evaluation"]["immutable_historical"] is True
    assert changed["new_specification"]["version"] == 2
    assert changed["new_specification"]["experiment_id"] != spec["experiment_id"]
    assert evaluation.get("stale") is not True                                          


def test_scenario_h_stop_conditions_no_retry() -> None:
    readiness = assess_experiment_readiness(
        {
            "kind": "exp_experiment_specification",
            "experiment_id": "exp-h",
            "complete": True,
            "missing_information": [],
            "dataset_requirements": {"available": True, "dataset_id": "d"},
            "baselines": [{"name": "b", "available": True}],
            "metrics": ["f1"],
            "required_capabilities": ["deterministic_evaluator", "supervised_worker"],
            "specification_fingerprint": "fp",
        },
        experiment_budget=0,
        execution_authorized=False,
        enabled_capabilities=set(),
    )
    codes = {item["code"] for item in readiness["blockers"]}
    assert BLOCKED_BUDGET in codes
    assert "blocked_missing_capability" in codes
    assert BLOCKED_EXECUTION_POLICY in codes
    assert readiness["allows_execution"] is False
    assert readiness["execution_dispatcher_invoked"] is False


def test_undefined_metric_not_zero_and_empty_input() -> None:
    empty = evaluate_predictions(task="classification", y_true=[], y_pred=[], metrics=["precision"])
    assert empty["metrics"]["precision"]["undefined"] is True
    assert empty["metrics"]["precision"]["value"] is None
    all_neg = evaluate_predictions(
        task="classification",
        y_true=[0, 0],
        y_pred=[0, 0],
        metrics=["precision", "recall", "f1"],
    )
    assert all_neg["metrics"]["precision"]["undefined"] is True
    assert all_neg["metrics"]["precision"]["value"] is None


def test_regression_and_ranking_metrics() -> None:
    reg = evaluate_predictions(
        task="regression",
        y_true=[1.0, 2.0, 3.0],
        y_pred=[1.0, 2.5, 2.5],
        metrics=["mae", "mse", "rmse", "r2"],
        synthetic=True,
    )
    assert reg["metrics"]["mae"]["value"] == 1.0 / 3.0
    assert reg["metrics"]["mse"]["undefined"] is False
    ranking = evaluate_predictions(
        task="ranking",
        ranking_results=[
            {"retrieved_ids": ["a", "b", "c"], "relevant_ids": ["b"]},
            {"retrieved_ids": ["x", "y"], "relevant_ids": ["x"]},
        ],
        metrics=["recall_at_k", "precision_at_k", "mrr"],
        k=2,
        synthetic=True,
    )
    assert ranking["metrics"]["mrr"]["value"] is not None
    assert ranking["sample_count"] == 2


def test_graph_experiments_node_blocks_execution() -> None:
    from agents.research_graph import _route_after_critique, _route_after_experiments
    from agents.exp_lifecycle import run_experiment_lifecycle

    assert _route_after_critique({"critique": {"kind": "critique"}, "error": None}) == "experiments"
    assert _route_after_critique({"error": "Critique failed"}) == "finish"
    assert _route_after_experiments({"error": None}) == "verify"
    assert _route_after_experiments({"error": "x"}) == "finish"

    hyp = _hypothesis("Graph path", "hypothesis-graph")
    method = _method(hyp, baselines=[{"name": "base", "available": True}])
    bundle = run_experiment_lifecycle(
        question="Graph path",
        nmd_hypotheses=assess_hypothesis_set([hyp]),
        nmd_methods=[method],
        fixture_evaluation={
            "dataset": {"dataset_id": "fixture:graph", "provenance": {"source": "synthetic_fixture"}},
            "task": "classification",
            "y_true": [1, 0, 1],
            "predictions": [1, 0, 0],
            "baseline_metrics": {"base": {"f1": {"value": 0.4, "undefined": False}}},
        },
        experiment_budget=0,
    )
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["evaluations"][0]["evidence_class"] == EVALUATED_FIXTURE_ONLY
    assert bundle["experiment_budget"] == 0


def test_report_surfaces_experiments_without_execution_claim() -> None:
    report = assemble_research_report(
        project="lab",
        status={"run_id": "r1", "lifecycle": "completed", "stop_reason": "no_actionable_tasks"},
        stored={"run_id": "r1", "question": "q", "lifecycle": "completed", "stop_reason": "no_actionable_tasks"},
        artifacts={
            "exp_lifecycle": {
                "executed": False,
                "execution_dispatcher_invoked": False,
                "experiment_budget": 0,
            },
            "exp_design": {"count": 1},
            "exp_evaluations": [{"evidence_class": EVALUATED_FIXTURE_ONLY, "synthetic": True}],
        },
        checkpoint=None,
        events=[],
    )
    section = report["experiments"]
    assert section["executed"] is False
    assert section["experiment_budget"] == 0
    assert EVALUATED_FIXTURE_ONLY in section["evidence_classes"]
