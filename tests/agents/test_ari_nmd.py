""": ARI-01–03 and NMD-01–03 scripted scenarios (no live providers)."""

from __future__ import annotations

from agents.ari_evidence import build_research_synthesis, link_evidence_to_plan
from agents.ari_gaps import detect_knowledge_gaps
from agents.ari_planning import build_ari_plan, constraints_preserved, revise_ari_plan
from agents.nmd_critique import assess_candidate_readiness, assess_candidate_set
from agents.nmd_hypotheses import assess_hypothesis_set, build_hypothesis_candidate, empty_hypothesis_set
from agents.nmd_methods import construct_method_artifact
from agents.research_report import assemble_research_report
from agents.capability_gaps import enrich_routing_gaps
from capabilities.registry import CapabilityRegistry


def test_ari01_plan_preserves_constraints_and_versions() -> None:
    formal = {
        "objective": "Bound relative error",
        "scope": "kinematics",
        "domain": "physics",
        "assumptions": ["Samples are exact."],
        "constraints": ["Use at most four parameters."],
        "success_criteria": [{"measure": "max_relative_error", "comparator": "<=", "threshold": 1e-6}],
    }
    plan = build_ari_plan(
        {
            "subquestions": ["What bound holds?", "Which baselines apply?"],
            "search_queries": ["jerk bound", "trajectory baseline"],
            "required_evidence": ["analytic bound", "baseline comparison"],
        },
        question="How does jerk affect short trajectories?",
        formalisation=formal,
    )
    assert plan["kind"] == "ari_research_plan"
    assert plan["version"] == 1
    assert constraints_preserved(plan, formal)
    assert plan["subquestions"][0]["subquestion_id"] == "sq-001"
    assert plan["subquestions"][1]["depends_on"] == ["sq-001"]
    revised, history = revise_ari_plan(plan, reason="contradiction", extra_queries=["conflict sources"])
    assert history[0]["version"] == 1
    assert revised["version"] == 2
    assert revised["parent_fingerprint"] == plan["plan_fingerprint"]
    assert "conflict sources" in revised["search_queries"]
    assert constraints_preserved(revised, formal)


def test_scenario_a_evidence_supported_linking_and_methods() -> None:
    plan = build_ari_plan(
        {"subquestions": ["Q1", "Q2"], "search_queries": ["lora", "qlora"], "required_evidence": ["paper", "ablation"]},
        question="Compare LoRA and QLoRA",
        formalisation={"objective": "Compare adapters", "constraints": []},
    )
    evidence = [
        {
            "tool": "retrieve_evidence",
            "ok": True,
            "result": {"ok": True, "evidence": [{"paper_id": "lora_2021", "chunk_id": "c1", "text": "low-rank"}]},
        },
        {
            "tool": "retrieve_evidence",
            "ok": True,
            "result": {"ok": True, "evidence": [{"paper_id": "qlora_2023", "chunk_id": "c2", "text": "quantized"}]},
        },
    ]
    bundle = link_evidence_to_plan(plan=plan, evidence=evidence, metadata=[{"query": "lora"}, {"query": "qlora"}], queries_run=["lora", "qlora"])
    assert bundle["coverage"]["evidence_count"] >= 2
    assert set(bundle["sources_searched"]) >= {"lora_2021", "qlora_2023"}
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "QLoRA matches LoRA quality under fixed bits",
            "motivation": "retrieved comparison",
            "proposed_method": "controlled adapter comparison",
            "assumptions": ["same data"],
            "predictions": ["quality within 1%"],
            "failure_conditions": ["large quality drop"],
            "evidence_references": ["lora_2021"],
            "variables": {"independent": ["bits"], "dependent": ["quality"], "controlled": ["data"]},
        },
        hypothesis_id="hypothesis-001",
    )
    method = construct_method_artifact(hyp, evaluation_criteria=["quality"])
    assert method["pseudocode_executable"] is False
    assert method["ready_for_code_execution"] is False
    assert method["parent_hypothesis_id"] == "hypothesis-001"
    assert method["discovery_claim"] is False
    critique = {
        "weaknesses": [{"issue": "scope narrow", "severity": "potential", "why_it_matters": "generalisation"}],
        "counterexamples": [],
        "missing_baselines": [{"baseline": "full FT", "reason": "standard"}],
        "proposed_tests": [{"test": "match quality", "what_it_decides": "parity", "metric": "acc"}],
    }
    assessment = assess_candidate_readiness(hypothesis=hyp, critique=critique, method_artifact=method, evidence_refs_valid=True)
    assert assessment["state"] in {"ready_for_evaluation", "proposed", "needs_clarification"}
    assert assessment["independent_verification"] is False


def test_scenario_b_contradiction_preserved_and_next_action() -> None:
    synthesis = build_research_synthesis(
        synthesis={
            "methods": ["A", "B"],
            "agreements": [],
            "contradictions": ["Source A and B disagree on scaling"],
            "limitations": ["small n"],
            "evidence_references": ["p1", "p2"],
        },
        claims=[
            {"claim_id": "c1", "text": "scales", "support_status": "supported"},
            {"claim_id": "c2", "text": "does not scale", "support_status": "conflicting"},
        ],
        evidence_bundle={"coverage": {"uncovered_subquestions": [], "complete": True}},
    )
    assert synthesis["contradictions"]
    assert synthesis["claims_conflicting"]
    catalogue = detect_knowledge_gaps(
        objective="Understand scaling",
        plan={"subquestions": [{"subquestion_id": "sq-001"}]},
        evidence_bundle={"coverage": {"uncovered_subquestions": []}},
        synthesis=synthesis,
        model_gap={"gap": "scaling conflict", "why_unsolved": "sources disagree", "evidence": []},
    )
    assert catalogue["next_action"]["action"] == "investigate_contradiction"
    assert any(item["category"] == "contradictory_results" for item in catalogue["gaps"])


def test_scenario_c_insufficient_evidence_stops_honestly() -> None:
    plan = build_ari_plan(
        {"subquestions": ["Missing facet"], "search_queries": ["unknown topic"], "required_evidence": ["foundational study"]},
        question="Open question with no corpus hit",
    )
    bundle = link_evidence_to_plan(
        plan=plan,
        evidence=[{"tool": "search_papers", "ok": False, "result": {"ok": False}}],
        metadata=[{"query": "unknown topic"}],
        queries_run=["unknown topic"],
    )
    assert bundle["sources_failed"]
    synthesis = build_research_synthesis(synthesis=None, claims=[], evidence_bundle=bundle)
    catalogue = detect_knowledge_gaps(
        objective=plan["objective"],
        plan=plan,
        evidence_bundle=bundle,
        synthesis=synthesis,
        model_gap={"gap": "insufficient evidence", "why_unsolved": "no hits", "evidence": []},
    )
    assert catalogue["next_action"]["action"] in {"gather_more_evidence", "stop_insufficient_evidence"}
    empty = empty_hypothesis_set("Insufficient evidence to justify a hypothesis.")
    assert empty["empty"] is True and empty["discovery_claim"] is False


def test_scenario_d_unavailable_capability_gap() -> None:
    routing = enrich_routing_gaps(
        {
            "status": "unsupported",
            "gaps": [{"activity": "method_development", "domain": "biology", "reason": "no_capability", "missing": ["representation"]}],
            "available": [],
        },
        registry=CapabilityRegistry(),
    )
    catalogue = detect_knowledge_gaps(
        objective="Biology method",
        plan=None,
        evidence_bundle=None,
        synthesis=None,
        model_gap=None,
        capability_gap=routing["gaps"][0],
    )
    assert catalogue["next_action"]["action"] == "declare_capability_unavailable"
    assert any(item["category"] == "unavailable_capability" for item in catalogue["gaps"])


def test_scenario_e_revision_lineage_and_budgeted_assessment() -> None:
    parent = build_hypothesis_candidate(
        {
            "hypothesis": "threshold 2 works",
            "motivation": "guess",
            "proposed_method": "threshold search",
            "assumptions": ["labels exact"],
            "predictions": ["zero errors"],
            "failure_conditions": ["mislabels"],
            "evidence_references": ["obs"],
            "variables": {"independent": ["t"], "dependent": ["errors"], "controlled": []},
        },
        hypothesis_id="hypothesis-001",
    )
    child = build_hypothesis_candidate(
        {
            "hypothesis": "threshold 4 works",
            "motivation": "revision after failure",
            "proposed_method": "threshold search with higher cut",
            "assumptions": ["labels exact"],
            "predictions": ["zero errors"],
            "failure_conditions": ["mislabels"],
            "evidence_references": ["obs"],
            "variables": {"independent": ["t"], "dependent": ["errors"], "controlled": []},
        },
        hypothesis_id="hypothesis-002",
        parent_id="hypothesis-001",
        generation_index=1,
        max_candidates=2,
    )
    assert child["parent_id"] == "hypothesis-001"
    failed = assess_candidate_readiness(
        hypothesis=parent,
        critique={
            "weaknesses": [{"issue": "fails on x=2", "severity": "demonstrated", "why_it_matters": "errors"}],
            "counterexamples": [{"scenario": "x=2", "why_it_challenges_hypothesis": "misclassified"}],
            "missing_baselines": [],
            "proposed_tests": [],
        },
        method_artifact=construct_method_artifact(parent),
        evidence_refs_valid=True,
    )
    assert failed["state"] == "refuted"
    revised = assess_candidate_readiness(
        hypothesis=child,
        critique={
            "weaknesses": [{"issue": "needs check", "severity": "potential", "why_it_matters": "scope"}],
            "counterexamples": [],
            "missing_baselines": [],
            "proposed_tests": [{"test": "recount", "what_it_decides": "errors", "metric": "errors"}],
        },
        method_artifact=construct_method_artifact(child),
        evidence_refs_valid=True,
    )
    summary = assess_candidate_set([failed, revised])
    assert summary["ready_count"] >= 1
    assert any(item["state"] == "refuted" for item in summary["blocked_or_rejected"])


def test_scenario_f_novelty_not_established() -> None:
    hyp = build_hypothesis_candidate(
        {
            "hypothesis": "new-looking adapter",
            "motivation": "gap in local corpus",
            "proposed_method": "hybrid adapter",
            "assumptions": ["local corpus complete"],
            "predictions": ["beats baseline"],
            "failure_conditions": ["no gain"],
            "evidence_references": ["local-1"],
            "variables": {"independent": ["rank"], "dependent": ["score"], "controlled": []},
        },
        hypothesis_id="hypothesis-001",
        gap_ids=["gap-incomplete_prior_art_coverage"],
    )
    assert hyp["novelty_claim"] is False
    assert hyp["discovery_claim"] is False
    assert any("Novelty is not established" in item for item in hyp["known_limitations"])
    report = assemble_research_report(
        project="lab",
        status={"run_id": "run-ari", "lifecycle": "completed", "state": "completed", "stop_reason": "no_actionable_tasks"},
        stored={"question": "q", "lifecycle": "completed", "stop_reason": "no_actionable_tasks"},
        artifacts={
            "nmd_hypotheses": assess_hypothesis_set([hyp]),
            "ari_gaps": {
                "gaps": [{"gap_id": "gap-incomplete_prior_art_coverage", "category": "incomplete_prior_art_coverage"}],
                "next_action": {"action": "gather_more_evidence"},
            },
        },
        checkpoint=None,
        events=[],
    )
    assert report["autonomous_research"]["hypotheses"]["discovery_claim"] is False
    assert "not independently assessed" in report["autonomous_research"]["note"] or "not a discovery" in report["autonomous_research"]["note"].lower()


def test_hypothesis_diversity_flags_superficial_duplicates() -> None:
    a = build_hypothesis_candidate(
        {
            "hypothesis": "use low rank adapters for efficiency",
            "motivation": "m",
            "proposed_method": "low-rank adapter",
            "assumptions": ["a"],
            "predictions": ["p"],
            "failure_conditions": ["f"],
            "evidence_references": ["e"],
            "variables": {"independent": ["r"], "dependent": ["s"], "controlled": []},
        },
        hypothesis_id="hypothesis-001",
    )
    b = build_hypothesis_candidate(
        {
            "hypothesis": "use low rank adapters for efficiency gains",
            "motivation": "m",
            "proposed_method": "low-rank adapter",
            "assumptions": ["a"],
            "predictions": ["p"],
            "failure_conditions": ["f"],
            "evidence_references": ["e"],
            "variables": {"independent": ["r"], "dependent": ["s"], "controlled": []},
        },
        hypothesis_id="hypothesis-002",
    )
    summary = assess_hypothesis_set([a, b])
    assert summary["diversity"]["distinct_mechanisms"] == 1
    assert summary["diversity"]["superficially_similar"] is True
