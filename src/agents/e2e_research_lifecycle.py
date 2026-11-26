"""E2E-01: canonical offline research lifecycle over ARI→NMD→EXP→IV→AI.

Uses the real product modules. Never executes methods/experiments. Budget stays 0.
A stage may return incomplete/blocked without aborting the whole workflow.
"""

from __future__ import annotations

from typing import Any

from agents.ari_evidence import build_research_synthesis, link_evidence_to_plan
from agents.ari_gaps import detect_knowledge_gaps
from agents.ari_planning import build_ari_plan, constraints_preserved
from agents.exp_lifecycle import run_experiment_lifecycle
from agents.iv_lifecycle import run_verification_iteration
from agents.nmd_critique import assess_candidate_readiness, assess_candidate_set
from agents.nmd_hypotheses import assess_hypothesis_set, build_hypothesis_candidate, empty_hypothesis_set
from agents.nmd_methods import construct_method_artifact
from agents.research_report import assemble_research_report
from science.independent_validation import canonical_fingerprint

E2E_KIND = "e2e_research_lifecycle"
E2E_VERSION = 1


def run_canonical_research_lifecycle(
    *,
    question: str,
    formalisation: dict[str, Any] | None = None,
    plan_seed: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    evidence_metadata: list[dict[str, Any]] | None = None,
    queries_run: list[str] | None = None,
    synthesis_seed: dict[str, Any] | None = None,
    claims: list[dict[str, Any]] | None = None,
    hypothesis_seeds: list[dict[str, Any]] | None = None,
    critique: dict[str, Any] | None = None,
    fixture_evaluation: dict[str, Any] | None = None,
    run_id: str = "e2e-canonical",
    experiment_budget: int = 0,
    max_iterations: int = 3,
) -> dict[str, Any]:
    """Drive the connected research path with honest incomplete/blocked stages."""
    stages: list[dict[str, Any]] = []
    formal = formalisation if isinstance(formalisation, dict) else {
        "objective": question,
        "scope": "offline_fixture",
        "domain": "research",
        "assumptions": [],
        "constraints": ["experiment_budget=0", "no_live_execution"],
        "success_criteria": [],
    }
    stages.append(_stage("intake_formalize", "ok", {"formalisation": formal}))

    plan = build_ari_plan(
        plan_seed
        or {
            "subquestions": ["What evidence exists?", "What baselines apply?"],
            "search_queries": ["evidence", "baseline"],
            "required_evidence": ["retrieved_passage", "baseline"],
            "evaluation_criteria": ["precision", "recall", "f1"],
        },
        question=question,
        formalisation=formal,
    )
    plan_ok = constraints_preserved(plan, formal)
    stages.append(
        _stage(
            "ari_plan",
            "ok" if plan_ok else "incomplete",
            {"ari_plan": plan, "constraints_preserved": plan_ok},
        )
    )

    evidence = list(evidence or [])
    if not evidence:
        stages.append(_stage("gather_evidence", "empty", {"evidence_count": 0}))
        ari_evidence = {
            "kind": "ari_evidence_bundle",
            "coverage": {"complete": False, "uncovered_subquestions": ["sq-001"], "evidence_count": 0},
            "sources_searched": [],
            "empty": True,
        }
    else:
        ari_evidence = link_evidence_to_plan(
            plan=plan,
            evidence=evidence,
            metadata=evidence_metadata or [],
            queries_run=queries_run or [],
        )
        stages.append(
            _stage(
                "gather_evidence",
                "ok" if (ari_evidence.get("coverage") or {}).get("evidence_count") else "empty",
                {"ari_evidence": {"coverage": ari_evidence.get("coverage"), "sources": ari_evidence.get("sources_searched")}},
            )
        )

    synthesis = build_research_synthesis(
        synthesis=synthesis_seed
        or {
            "methods": [],
            "agreements": [],
            "contradictions": [],
            "limitations": ["Offline fixture synthesis."],
            "evidence_references": list(ari_evidence.get("sources_searched") or [])[:5],
        },
        claims=claims or [],
        evidence_bundle=ari_evidence,
    )
    stages.append(
        _stage(
            "synthesize",
            "ok",
            {
                "contradictions": list(synthesis.get("contradictions") or []),
                "claims_conflicting": list(synthesis.get("claims_conflicting") or []),
            },
        )
    )

    gaps = detect_knowledge_gaps(
        objective=formal.get("objective") or question,
        plan=plan,
        evidence_bundle=ari_evidence,
        synthesis=synthesis,
        model_gap={"gap": "evaluation pending", "why_unsolved": "needs verification", "evidence": []},
    )
    stages.append(_stage("identify_gaps", "ok", {"gap_count": len(gaps.get("gaps") or []), "next_action": gaps.get("next_action")}))

    hyp_set, methods, assessments, critique_stored = _hypotheses_methods(
        hypothesis_seeds=hypothesis_seeds,
        critique=critique,
        evidence=evidence,
        ari_plan=plan,
    )
    stages.append(
        _stage(
            "nmd_hypotheses_methods_critique",
            "ok" if hyp_set.get("count") else "incomplete",
            {
                "hypothesis_count": hyp_set.get("count"),
                "method_count": len(methods),
                "assessment_summary": {
                    "ready_count": assessments.get("ready_count"),
                    "blocked_or_rejected": len(assessments.get("blocked_or_rejected") or []),
                },
            },
        )
    )

    exp = run_experiment_lifecycle(
        question=question,
        run_id=run_id,
        ari_plan=plan,
        ari_evidence=ari_evidence,
        ari_gaps=gaps,
        nmd_hypotheses=hyp_set,
        nmd_methods=methods,
        nmd_assessments=assessments,
        problem_context=formal,
        fixture_evaluation=fixture_evaluation,
        experiment_budget=experiment_budget,
        execution_authorized=False,
    )
    stages.append(
        _stage(
            "exp_design_readiness_eval",
            "blocked" if exp.get("stop_conditions", {}).get("terminate") else "ok",
            {
                "design_count": (exp.get("design") or {}).get("count"),
                "execution_dispatcher_invoked": exp.get("execution_dispatcher_invoked"),
                "experiment_budget": exp.get("experiment_budget"),
                "stop_reasons": (exp.get("stop_conditions") or {}).get("reasons"),
            },
        )
    )

    iv = run_verification_iteration(
        question=question,
        run_id=run_id,
        claims=claims or _claims_from_synthesis(synthesis),
        evidence=evidence,
        critique=critique_stored,
        nmd_hypotheses=hyp_set,
        nmd_methods=methods,
        nmd_assessments=assessments,
        exp_design=exp.get("design"),
        exp_readiness=exp.get("readiness"),
        exp_evaluations=exp.get("evaluations"),
        exp_comparisons=exp.get("comparisons"),
        fixture_evaluation=fixture_evaluation,
        iteration_index=0,
        max_iterations=max_iterations,
        experiment_budget=experiment_budget,
        execution_authorized=False,
    )
    decision = iv.get("decision") if isinstance(iv.get("decision"), dict) else {}
    stages.append(
        _stage(
            "iv_verify_counterexamples_decide",
            "stopped" if decision.get("stop") else "continue",
            {
                "decision": decision.get("action"),
                "stop": decision.get("stop"),
                "grants_execution": decision.get("grants_execution"),
                "evidence_classes": iv.get("evidence_classes"),
            },
        )
    )

    artifacts = {
        "ari_plan": plan,
        "ari_evidence": ari_evidence,
        "ari_synthesis": synthesis,
        "ari_gaps": gaps,
        "nmd_hypotheses": hyp_set,
        "nmd_methods": methods,
        "nmd_assessments": assessments,
        "exp_lifecycle": exp,
        "exp_design": exp.get("design"),
        "exp_readiness": exp.get("readiness"),
        "exp_evaluations": exp.get("evaluations"),
        "exp_comparisons": exp.get("comparisons"),
        "exp_reproducibility": exp.get("reproducibility_manifests"),
        "iv_lifecycle": iv,
        "iv_verification": iv.get("verification"),
        "iv_counterexamples": iv.get("counterexamples"),
        "iv_decision": decision,
        "iv_revision": iv.get("revision"),
        "iv_fingerprint_history": iv.get("fingerprint_history"),
        "critique": critique_stored,
    }
    stop_reason = str(decision.get("action") or "lifecycle_complete")
    report = assemble_research_report(
        project="e2e",
        status={"run_id": run_id, "lifecycle": "completed", "stop_reason": stop_reason, "state": "completed"},
        stored={
            "run_id": run_id,
            "question": question,
            "lifecycle": "completed",
            "stop_reason": stop_reason,
            "problem_context": formal,
        },
        artifacts=artifacts,
        checkpoint=None,
        events=[{"stage": item["stage"], "status": item["status"]} for item in stages],
    )

    body = {
        "kind": E2E_KIND,
        "schema_version": E2E_VERSION,
        "run_id": run_id,
        "question": question,
        "stages": stages,
        "artifacts": artifacts,
        "report": report,
        "executed": False,
        "execution_dispatcher_invoked": False,
        "allows_execution": False,
        "experiment_budget": experiment_budget,
        "grants_execution": False,
        "discovery_claim": False,
        "scientific_validation_claimed": False,
        "final_decision": decision,
        "lineage": {
            "plan_fingerprint": plan.get("plan_fingerprint"),
            "exp_spec_fingerprints": [
                item.get("specification_fingerprint")
                for item in ((exp.get("design") or {}).get("specifications") or [])
                if isinstance(item, dict)
            ],
            "iv_lifecycle_fingerprint": iv.get("lifecycle_fingerprint"),
            "report_fingerprint": report.get("report_fingerprint"),
        },
    }
    body["lifecycle_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key not in {"lifecycle_fingerprint", "report", "artifacts"}}
    )
    return body


def _hypotheses_methods(
    *,
    hypothesis_seeds: list[dict[str, Any]] | None,
    critique: dict[str, Any] | None,
    evidence: list[dict[str, Any]],
    ari_plan: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    critique_stored = critique if isinstance(critique, dict) else {
        "weaknesses": [],
        "counterexamples": [],
        "missing_baselines": [],
        "proposed_tests": [],
        "proposed_tests_executed": False,
    }
    critique_stored = {**critique_stored, "proposed_tests_executed": False}
    if not hypothesis_seeds:
        return empty_hypothesis_set(reason="No hypothesis seeds supplied."), [], assess_candidate_set([]), critique_stored

    candidates = []
    methods = []
    assessments = []
    cited = _citation_ids(evidence)
    for index, seed in enumerate(hypothesis_seeds):
        if not isinstance(seed, dict):
            continue
        hyp = build_hypothesis_candidate(
            seed.get("record") if isinstance(seed.get("record"), dict) else seed,
            hypothesis_id=str(seed.get("hypothesis_id") or f"hypothesis-{index + 1:03d}"),
        )
        candidates.append(hyp)
        method = construct_method_artifact(
            hyp,
            baselines=seed.get("baselines") if isinstance(seed.get("baselines"), list) else [{"name": "baseline", "available": True}],
            evaluation_criteria=(ari_plan.get("evaluation_criteria") if isinstance(ari_plan, dict) else None),
        )
        methods.append(method)
        refs = list(hyp.get("supporting_evidence_references") or [])
        assessments.append(
            assess_candidate_readiness(
                hypothesis=hyp,
                critique=critique_stored,
                method_artifact=method,
                evidence_refs_valid=bool(refs) and all(ref in cited for ref in refs) if cited else bool(refs),
            )
        )
    return assess_hypothesis_set(candidates), methods, assess_candidate_set(assessments), critique_stored


def _claims_from_synthesis(synthesis: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for index, text in enumerate(synthesis.get("agreements") or [], start=1):
        if isinstance(text, str) and text.strip():
            rows.append(
                {
                    "claim_id": f"claim-agree-{index:03d}",
                    "text": text.strip(),
                    "supporting_references": list(synthesis.get("evidence_references") or [])[:1],
                }
            )
    for index, text in enumerate(synthesis.get("contradictions") or [], start=1):
        if isinstance(text, str) and text.strip():
            refs = list(synthesis.get("evidence_references") or [])
            rows.append(
                {
                    "claim_id": f"claim-conflict-{index:03d}",
                    "text": text.strip(),
                    "supporting_references": refs[:1],
                    "contradicting_references": refs[1:2],
                }
            )
    return rows


def _citation_ids(evidence: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for item in evidence:
        if not isinstance(item, dict):
            continue
        result = item.get("result") if isinstance(item.get("result"), dict) else item
        rows = (result or {}).get("evidence") if isinstance(result, dict) else []
        for row in rows or []:
            if isinstance(row, dict):
                for key in ("chunk_id", "paper_id", "id"):
                    if row.get(key):
                        found.add(str(row[key]))
    return found


def _stage(name: str, status: str, detail: dict[str, Any]) -> dict[str, Any]:
    return {"stage": name, "status": status, "detail": detail, "executed_experiment": False}
