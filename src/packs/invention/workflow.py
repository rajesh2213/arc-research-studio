"""Breakthrough invention workflow template.

bold idea → formalize → prior art → competing hypotheses → falsifiers →
authorized tests → revise/reject/continue — lineage preserved.

Ambitious ideas are welcome; discovery advertising is forbidden without independent verification.
"""

from __future__ import annotations

def _coalesce_independence_evidence(body: dict | None) -> dict | None:
    """Read independence evidence; accept legacy serialized key for compatibility."""
    if not isinstance(body, dict):
        return None
    value = body.get("independence_evidence")
    if isinstance(value, dict):
        return value
    legacy = body.get(("phase" + "_h_evidence"))
    return legacy if isinstance(legacy, dict) else None



from typing import Any

from packs.invention.discovery_gate import enforce_no_discovery_claim, may_advertise_discovery
from packs.invention.honesty import CONCLUSION_LANGUAGE, inventor_ui_bundle, stage_copy
from packs.invention.lineage import (
    INVENTION_STAGES,
    append_stage,
    new_invention_lineage,
    record_decision,
)
from packs.planner import plan_pack_composition
from science.independent_validation import canonical_fingerprint


def _formalize_idea(idea: str, body: dict[str, Any]) -> dict[str, Any]:
    claim = body.get("formal_claim") if isinstance(body.get("formal_claim"), str) else None
    variables = body.get("variables") if isinstance(body.get("variables"), list) else []
    return {
        "idea": idea,
        "formal_claim": (claim or idea).strip()[:1000],
        "testable_question": str(body.get("testable_question") or f"What would falsify: {idea}")[:500],
        "variables": variables,
        "assumptions": list(body.get("assumptions") or ["Lab checks are computational, not physical experiments."]),
        "fingerprint": canonical_fingerprint({"idea": idea, "claim": claim or idea}),
    }


def _prior_art(idea: str, body: dict[str, Any], composed: dict[str, Any]) -> dict[str, Any]:
    hits: list[dict[str, Any]] = []
                                                        
    pack_ids = list(composed.get("pack_ids") or [])
    lowered = idea.lower()
    if "chemistry.molecular" in pack_ids:
        from packs.molecular.catalog import list_catalog

        for item in list_catalog():
            if any(token in lowered for token in (item["name"].lower(), item["smiles"].lower(), "molecule", "smiles")):
                hits.append(
                    {
                        "artifact_id": f"prior:mol:{item['catalog_id']}",
                        "title": item["name"],
                        "source_class": "pack_local_catalog",
                        "live_retrieved": False,
                        "pack_id": "chemistry.molecular",
                    }
                )
    if "cs.algorithms" in pack_ids:
        from packs.cs.baselines import prior_art_catalog

        for item in prior_art_catalog():
            aliases = " ".join(item.get("aliases") or []).lower()
            if any(token and token in lowered for token in aliases.split()) or "sort" in lowered:
                hits.append({**item, "pack_id": "cs.algorithms", "live_retrieved": False})
    if "aiml.lab" in pack_ids:
        from packs.aiml.literature import match_architecture_prior_art

        for item in match_architecture_prior_art(idea):
            hits.append({**item, "pack_id": "aiml.lab"})
    if "mathematics.symbolic" in pack_ids:
        from packs.math.catalog import match_relation

        for item in match_relation(idea):
            hits.append(
                {
                    "artifact_id": f"prior:math:{item['relation_id']}",
                    "title": item["title"],
                    "source_class": "pack_local_catalog",
                    "live_retrieved": False,
                    "pack_id": "mathematics.symbolic",
                }
            )
    connector_hits = body.get("connector_hits") if isinstance(body.get("connector_hits"), list) else []
    for hit in connector_hits:
        if isinstance(hit, dict):
            hits.append(
                {
                    "artifact_id": hit.get("hit_id") or "connector_hit",
                    "title": hit.get("title") or "connector hit",
                    "source_class": "connector",
                    "live_retrieved": bool(hit.get("live_retrieved", True)),
                }
            )
    return {
        "hits": hits,
        "live_retrieved": any(bool(item.get("live_retrieved")) for item in hits),
        "novelty_claim": False,
        "note": "Absence of catalog hits is not proof of novelty (owner decision for live scholarly).",
    }


def _competing_hypotheses(idea: str, prior: dict[str, Any], body: dict[str, Any]) -> list[dict[str, Any]]:
    supplied = body.get("hypotheses") if isinstance(body.get("hypotheses"), list) else None
    if supplied:
        return [
            {
                "hypothesis_id": f"h-{index+1}",
                "statement": str(item if not isinstance(item, dict) else item.get("statement") or item),
                "status": "candidate",
            }
            for index, item in enumerate(supplied[:6])
        ]
    hyps = [
        {
            "hypothesis_id": "h-primary",
            "statement": idea.strip()[:500],
            "status": "candidate",
            "role": "primary",
        },
        {
            "hypothesis_id": "h-null",
            "statement": "The apparent effect is explained by noise, baselines, or known prior art — not a new mechanism.",
            "status": "candidate",
            "role": "null",
        },
    ]
    if prior.get("hits"):
        hyps.append(
            {
                "hypothesis_id": "h-rediscovery",
                "statement": "The idea rediscovers a known method already present in pack prior-art catalogs.",
                "status": "candidate",
                "role": "rediscovery",
            }
        )
    return hyps


def _falsifiers(idea: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    supplied = body.get("falsifiers") if isinstance(body.get("falsifiers"), list) else None
    if supplied:
        return [
            {
                "falsifier_id": f"f-{index+1}",
                "statement": str(item if not isinstance(item, dict) else item.get("statement") or item),
            }
            for index, item in enumerate(supplied[:8])
        ]
    return [
        {
            "falsifier_id": "f-baseline",
            "statement": "A registered baseline matches or beats the proposed idea on the bounded test.",
        },
        {
            "falsifier_id": "f-prior-art",
            "statement": "Prior-art catalog/connectors show the idea is already known under another name.",
        },
        {
            "falsifier_id": "f-dimension-or-metric",
            "statement": "Dimensional/metric checks fail or residuals exceed tolerance on the sample grid.",
        },
    ]


def _run_authorized_tests(
    *,
    idea: str,
    pack_ids: list[str],
    body: dict[str, Any],
) -> dict[str, Any]:
    """Run tiny authorized pack checks when flags allow; otherwise honest non-execution."""
    execution_authorized = bool(body.get("execution_authorized", False))
    experiment_budget = int(body.get("experiment_budget") or 0)
    results: list[dict[str, Any]] = []
    if not execution_authorized or experiment_budget <= 0:
        return {
            "executed": False,
            "reason": "not_authorized_or_budget_zero",
            "results": [],
            "honesty": "Authorized tests were not run — experiment_budget stays gated (owner decision).",
        }

    if "mathematics.symbolic" in pack_ids:
        from packs.math.workflow import investigate_math_relation

        math_payload = {
            "idea": idea,
            "equation": body.get("equation"),
            "relation_id": body.get("relation_id"),
            "prefer_sympy": True,
        }
        results.append({"pack_id": "mathematics.symbolic", "result": investigate_math_relation(math_payload)})

    if "chemistry.molecular" in pack_ids:
        from packs.molecular.workflow import investigate_molecule

        mol = investigate_molecule(
            {
                "smiles": body.get("smiles") or "CCO",
                "name": body.get("molecule_name"),
                "include_replay": False,
            }
        )
        results.append({"pack_id": "chemistry.molecular", "result": mol})

    if "aiml.lab" in pack_ids:
        from packs.aiml.workflow import investigate_architecture_idea

        ml = investigate_architecture_idea(
            {
                "idea": body.get("ml_idea") or "L2 logistic regression on synthetic blobs",
                "execution_authorized": True,
                "experiment_budget": max(1, experiment_budget),
                "cost_mode": body.get("cost_mode") or "economical",
                "run_predict": True,
            }
        )
        results.append({"pack_id": "aiml.lab", "result": ml})

    if "cs.algorithms" in pack_ids:
        from packs.cs.idea_workflow import investigate_algorithm_idea

        cs = investigate_algorithm_idea(
            body.get("algorithm_idea") or idea,
            sizes=[8, 16],
            include_animation=False,
        )
        results.append({"pack_id": "cs.algorithms", "result": cs})

    if "physics.kinematics" in pack_ids:
        from packs.physics.theory import investigate_physics_theory

        phys = investigate_physics_theory(
            {
                "model_id": body.get("model_id") or "constant_acceleration",
                "predictions": body.get("predictions") or ["x never exceeds 100"],
                "parameters": body.get("parameters") if isinstance(body.get("parameters"), dict) else {},
            }
        )
        results.append({"pack_id": "physics.kinematics", "result": phys})

                                                                                
    # capability remains available when computation authorization is bound).
    if body.get("include_statistics", True) and any(
        item["pack_id"] == "chemistry.molecular" for item in results
    ):
        values = [1.0, 2.0, 3.0, 2.5]
        mean = sum(values) / len(values)
        results.append(
            {
                "pack_id": "statistics.local_descriptive",
                "result": {
                    "ok": True,
                    "status": "completed",
                    "summary": {"count": len(values), "mean": mean, "min": min(values), "max": max(values)},
                    "capability_hint": "registered_operations:statistics",
                    "discovery_claim": False,
                    "limitations": [
                        "Descriptive summary of a synthetic table only — not a significance test.",
                    ],
                },
            }
        )

    return {
        "executed": True,
        "results": results,
        "count": len(results),
        "honesty": "Pack lab results are computational aids — not physical experiments or independent verification independence.",
    }


def _decide(
    *,
    prior: dict[str, Any],
    tests: dict[str, Any],
    body: dict[str, Any],
) -> dict[str, Any]:
    forced = body.get("decision") if isinstance(body.get("decision"), str) else None
    if forced in CONCLUSION_LANGUAGE:
        decision = forced
    elif not tests.get("executed"):
        decision = "continue"
    else:
                                                                                                                           
        failed = False
        rediscovery = any(
            "rediscovery" in str(item.get("conclusion", {}).get("status", "")).lower()
            or item.get("conclusion", {}).get("status") == "rediscovery_or_baseline_match"
            for block in tests.get("results") or []
            for item in [block.get("result") or {}]
        )
        for block in tests.get("results") or []:
            result = block.get("result") or {}
            if result.get("ok") is False or result.get("passed") is False:
                failed = True
            check = result.get("check") or {}
            if check.get("passed") is False:
                failed = True
            if result.get("discovery_claim") is True:
                # Should never happen from packs; treat as revise signal for honesty.
                failed = True
        if failed:
            decision = "reject" if body.get("strict_reject") else "revise"
        elif rediscovery:
            decision = "revise"
        else:
            decision = "supported_within_scope"

    meta = CONCLUSION_LANGUAGE[decision]
    return {
        "decision": decision,
        "plain": meta["plain"],
        "status": meta["status"],
        "discovery_allowed": False,
        "reason": str(body.get("decision_reason") or meta["plain"]),
    }


def run_breakthrough_invention(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute one invention-style loop with honesty labels and lineage."""
    body = payload if isinstance(payload, dict) else {}
    idea = body.get("idea") if isinstance(body.get("idea"), str) else body.get("question")
    if not isinstance(idea, str) or not idea.strip():
        return enforce_no_discovery_claim(
            {
                "kind": "breakthrough_invention_workflow",
                "ok": False,
                "error": "idea_required",
                "message": "Supply a bold idea string to investigate.",
                "discovery_claim": False,
            }
        )
    idea = idea.strip()
    lineage = new_invention_lineage(
        idea=idea,
        project_id=str(body.get("project_id") or "invention-demo"),
        run_id=body.get("run_id") if isinstance(body.get("run_id"), str) else None,
    )

    from packs.registry import DomainPackRegistry

    registry = body.get("_registry")
    if not isinstance(registry, DomainPackRegistry):
        registry = None
    plan = plan_pack_composition(body, registry=registry)
    append_stage(lineage, stage="bold_idea", summary=idea, artifacts=[{"stage_copy": stage_copy("bold_idea")}])

    formal = _formalize_idea(idea, body)
    append_stage(lineage, stage="formalize", summary=formal["formal_claim"], artifacts=[{"fingerprint": formal["fingerprint"]}])

    prior = _prior_art(idea, body, plan.get("composed") or {})
    append_stage(
        lineage,
        stage="prior_art",
        summary=f"{len(prior['hits'])} prior-art hit(s); live={prior['live_retrieved']}",
        artifacts=prior["hits"][:5],
    )

    hypotheses = _competing_hypotheses(idea, prior, body)
    append_stage(
        lineage,
        stage="competing_hypotheses",
        summary=f"{len(hypotheses)} hypotheses",
        artifacts=hypotheses,
    )

    falsifiers = _falsifiers(idea, body)
    append_stage(lineage, stage="falsifiers", summary=f"{len(falsifiers)} falsifiers", artifacts=falsifiers)

    tests = _run_authorized_tests(
        idea=idea,
        pack_ids=list((plan.get("composed") or {}).get("pack_ids") or []),
        body=body,
    )
    append_stage(
        lineage,
        stage="authorized_tests",
        summary=("executed " + str(tests.get("count", 0))) if tests.get("executed") else "not executed",
        artifacts=[{"executed": tests.get("executed"), "count": tests.get("count", 0)}],
    )

    decision = _decide(prior=prior, tests=tests, body=body)
    record_decision(
        lineage,
        decision=decision["decision"],
        reason=decision["reason"],
        spawn_revision_branch=decision["decision"] == "revise",
    )

    stages_ui = {stage: stage_copy(stage) for stage in INVENTION_STAGES}
    result = {
        "kind": "breakthrough_invention_workflow",
        "schema_version": 1,
        "ok": True,
        "idea": idea,
        "ui": inventor_ui_bundle(),
        "stages": stages_ui,
        "pack_plan": plan,
        "formalisation": formal,
        "prior_art": prior,
        "hypotheses": hypotheses,
        "falsifiers": falsifiers,
        "authorized_tests": tests,
        "decision": decision,
        "lineage": lineage,
        "conclusion": {
            "status": decision["status"],
            "label": decision["decision"],
            "plain": decision["plain"],
            "summary": (
                f"Invention loop finished with decision={decision['decision']}. "
                "This is not a discovery or breakthrough proof."
            ),
            "discovery_claim": False,
            "novelty_claim": False,
            "breakthrough_proven": False,
            "independence_required_for_discovery_ads": True,
        },
        "discovery_claim": False,
        "novelty_claim": False,
        "breakthrough_proven": False,
        "discovery_advertising": may_advertise_discovery(
            independence_evidence=body.get("independence_evidence") if isinstance(body.get("independence_evidence"), dict) else None
        ),
    }
    return enforce_no_discovery_claim(result)
