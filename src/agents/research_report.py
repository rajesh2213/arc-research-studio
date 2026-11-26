"""Assemble a unified research report from a run's stored records.

The report is built when it is read. It is not a second store and it does not
run the research graph again. Passage text is included only when the stored
licence says redistribution is permitted. A finished technical lifecycle is
recorded separately from the research outcome.
"""

from __future__ import annotations

import hashlib
import html
from typing import Any

from agents.decision_inputs import checkpoint_decisions
from agents.outcome_classification import classify_research_outcome
from credentials.redaction import redact
from science.independent_validation import canonical_fingerprint

REPORT_KIND = "unified_research_report"
REPORT_VERSION = 1
_OBTAINED = {
    "search_papers": "search_result",
    "retrieve_evidence": "retrieved_passage",
    "query_research_graph": "graph_relationship",
}
_QUESTION_DISPOSITION = {
    "supported_within_scope": (
        "partially_supported",
        "Checks recorded for this question agree within their stated scope. That is not a conclusion that the research objective was achieved.",
    ),
    "refuted": (
        "contradicted",
        "A recorded check on the question failed within its stated scope. Other forms of the idea are not addressed.",
    ),
    "inconclusive": ("inconclusive", "The recorded checks neither settle nor refuse the question."),
    "conflicting": ("inconclusive", "Recorded checks disagree, and the disagreement is unresolved."),
    "promising_but_unvalidated": (
        "inconclusive",
        "Checks that ran agree, and a required kind of evidence was not checked.",
    ),
    "blocked": ("not_evaluated", "A required check did not run. Nothing about the question follows from that."),
}
_SECRET_KEYS = {"credential", "secret", "token", "api_key", "authorization", "password", "launch_token"}


def assemble_research_report(
    *,
    project: str,
    status: dict[str, Any],
    stored: dict[str, Any] | None,
    artifacts: dict[str, Any] | None,
    checkpoint: dict[str, Any] | None,
    events: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """A report for one run. Missing sections stay empty instead of being filled in."""
    run_id = str(status.get("run_id") or (stored or {}).get("run_id") or "")
    lifecycle = _text(status.get("lifecycle")) or _text((stored or {}).get("lifecycle"))
    stop = _text(status.get("stop_reason")) or _text((stored or {}).get("stop_reason"))
    question = _text((stored or {}).get("question")) or _text((checkpoint or {}).get("question")) or ""
    artifacts = artifacts if isinstance(artifacts, dict) else {}
    checkpoint = checkpoint if isinstance(checkpoint, dict) else None
    decisions = _decisions(checkpoint)
    question_decision = next((item for item in decisions if item.get("subject_id") == "question"), None)
    question_outcome = _text((question_decision or {}).get("outcome"))
    disposition, basis = _disposition(lifecycle, stop, question_outcome)
    if stop == "no_actionable_tasks":
        basis = (
            "The stored stop reason is no_actionable_tasks. "
            "A technically completed run is not a research conclusion. "
            + basis
        )
    sources = _sources(checkpoint)
    claims = _claims(checkpoint, sources)
    hypotheses = _hypotheses(artifacts, checkpoint, decisions)
    validation = _validation(artifacts, checkpoint)
    formalisation = _formalisation(stored, checkpoint, artifacts)
    prior_art = _prior_art_section(artifacts, checkpoint, sources, claims)
    classification = _outcome_classification(
        lifecycle=lifecycle,
        stop=stop,
        disposition=disposition,
        basis=basis,
        sources=sources,
        claims=claims,
        decisions=decisions,
        artifacts=artifacts,
        checkpoint=checkpoint,
        prior_art=prior_art,
    )
    limitations = _limitations(lifecycle, stop, checkpoint, decisions, sources, validation, disposition)
    candidates = _candidates(artifacts, checkpoint)
    body: dict[str, Any] = {
        "schema_version": REPORT_VERSION,
        "kind": REPORT_KIND,
        "report_id": f"report-{run_id}" if run_id else None,
        "project": project,
        "run_id": run_id or None,
        "run_completion": {
            "lifecycle": lifecycle,
            "state": _text(status.get("state")),
            "stage": _text(status.get("stage")) or _text((stored or {}).get("stage")),
            "stop_reason": stop,
            "created_at": _text((stored or {}).get("created_at")),
            "updated_at": _text((stored or {}).get("updated_at")),
            "completed_at": _text((stored or {}).get("completed_at")),
        },
        "research_outcome": {
            "disposition": disposition,
            "outcome_class": classification.get("outcome"),
            "outcome_reason": classification.get("reason"),
            "classification": classification,
            "objective_achieved": False,
            "technical_lifecycle": lifecycle,
            "basis": basis,
        },
        "overview": {
            "question": question,
            "entry_mode": formalisation.get("entry_mode"),
            "objective": formalisation.get("objective"),
            "scope": formalisation.get("scope"),
            "domain": formalisation.get("domain"),
            "assumptions": formalisation.get("assumptions") or [],
            "constraints": formalisation.get("constraints") or [],
            "success_criteria": formalisation.get("success_criteria") or [],
            "idea_artifact": formalisation.get("idea_artifact"),
            "gap_artifact": formalisation.get("gap_artifact"),
            "objective_note": formalisation.get("objective_note"),
            "workflow": _workflow(events or [], checkpoint),
        },
        "prior_art": prior_art,
        "findings": _findings(claims, hypotheses, stop),
        "methodology": _methodology(events or [], checkpoint, validation),
        "sources": sources,
        "claims": claims,
        "hypotheses": hypotheses,
        "candidates": candidates,
        "validation": validation,
        "independent_review": _independent_review(artifacts, checkpoint),
        "evaluation_evidence": _evaluation_evidence(artifacts, checkpoint),
        "autonomous_research": _ari_nmd(artifacts, checkpoint),
        "experiments": _experiments(artifacts, checkpoint),
        "verification_iteration": _verification_iteration(artifacts, checkpoint),
        "research_lifecycle": _research_lifecycle(artifacts, checkpoint, stop, formalisation),
        "limitations": limitations,
        "unresolved": _unresolved(checkpoint, claims, stop),
        "provenance": _provenance(stored, checkpoint, artifacts, events or []),
        "decisions": decisions,
        "cost_efficiency": _cost_efficiency(formalisation, events or [], artifacts),
        "non_claim": "Nothing in this report is a discovery claim. A hypothesis stays a hypothesis. A missing check is not a pass.",
    }
    from agents.research_surface import project_research_surface
    from verification.report_enforce import stamp_report_honesty

    body = stamp_report_honesty(body)
    body["product_surface"] = project_research_surface(
        status={"lifecycle": lifecycle, "stop_reason": stop, "state": _text(status.get("state"))},
        artifacts=artifacts,
        report=body,
    )
    body["report_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key not in {"report_fingerprint", "export"}}
    )
    body["export"] = {"markdown": _markdown(body), "html": _html(body)}
    redacted = redact(body)
    return redacted if isinstance(redacted, dict) else body


def public_stored_run(stored: dict[str, Any] | None) -> dict[str, Any] | None:
    """Identifiers and timestamps. Configuration and manifests stay in the workspace store."""
    if not isinstance(stored, dict):
        return None
    return {
        "question": stored.get("question") if isinstance(stored.get("question"), str) else "",
        "lifecycle": _text(stored.get("lifecycle")),
        "stage": _text(stored.get("stage")),
        "stop_reason": _text(stored.get("stop_reason")),
        "checkpoint_id": _text(stored.get("checkpoint_id")),
        "configuration_fingerprint": _text(stored.get("configuration_fingerprint")),
        "manifest_fingerprint": _text(stored.get("manifest_fingerprint")),
        "created_at": _text(stored.get("created_at")),
        "updated_at": _text(stored.get("updated_at")),
        "completed_at": _text(stored.get("completed_at")),
    }


def _disposition(lifecycle: str | None, stop: str | None, question_outcome: str | None) -> tuple[str, str]:
    mapped = _QUESTION_DISPOSITION.get(question_outcome or "")
    if mapped is not None:
        return mapped
    if lifecycle == "failed":
        return "not_achieved", "The run failed before a research conclusion was stored."
    if lifecycle == "rejected":
        return "not_evaluated", "An approval was refused. The refusal is not evidence about the question."
    if stop == "cancelled":
        return "not_evaluated", "The run was cancelled. Cancellation is not a research conclusion."
    if stop == "budget_exhausted":
        return "not_evaluated", "The run stopped because a budget was exhausted. Work after that limit was not done."
    if stop == "no_actionable_tasks":
        return "not_evaluated", "No further task was actionable. The question was not concluded."
    if lifecycle in {"paused", "interrupted", "running"}:
        return "not_evaluated", "The run has not finished, so there is no research conclusion."
    return "not_evaluated", "No research conclusion was stored for this run."


def _formalisation(
    stored: dict[str, Any] | None,
    checkpoint: dict[str, Any] | None,
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """Declared problem fields from the stored run configuration or checkpoint."""
    config = (stored or {}).get("configuration") if isinstance(stored, dict) else None
    formal = config.get("formalisation") if isinstance(config, dict) else None
    if not isinstance(formal, dict):
        formal = checkpoint.get("problem_context") if isinstance(checkpoint, dict) else None
    if not isinstance(formal, dict):
        formal = artifacts.get("problem_context") if isinstance(artifacts.get("problem_context"), dict) else None
    if not isinstance(formal, dict):
        return {
            "objective": None,
            "scope": None,
            "domain": None,
            "entry_mode": None,
            "cost_mode": "balanced",
            "assumptions": [],
            "constraints": [],
            "success_criteria": [],
            "idea_artifact": None,
            "gap_artifact": None,
            "objective_note": "Objective, scope, domain, assumptions and constraints were not stored on this run.",
        }
    assumptions = _strings(formal.get("assumptions"))
    constraints = _strings(formal.get("constraints"))
    criteria = formal.get("success_criteria") if isinstance(formal.get("success_criteria"), list) else []
    has_any = any(
        [
            _text(formal.get("objective")),
            _text(formal.get("scope")),
            _text(formal.get("domain")),
            assumptions,
            constraints,
            criteria,
        ]
    )
    return {
        "objective": _text(formal.get("objective")),
        "scope": _text(formal.get("scope")),
        "domain": _text(formal.get("domain")),
        "entry_mode": _text(formal.get("entry_mode")),
        "cost_mode": _text(formal.get("cost_mode")) or "balanced",
        "assumptions": assumptions,
        "constraints": constraints,
        "success_criteria": [item for item in criteria if isinstance(item, dict)],
        "idea_artifact": formal.get("idea_artifact") if isinstance(formal.get("idea_artifact"), dict) else None,
        "gap_artifact": formal.get("gap_artifact") if isinstance(formal.get("gap_artifact"), dict) else None,
        "objective_note": (
            "Declared objective, scope, domain, assumptions, constraints and criteria were stored with the run."
            if has_any
            else "Objective, scope, domain, assumptions and constraints were not stored on this run."
        ),
    }


def _prior_art_section(
    artifacts: dict[str, Any],
    checkpoint: dict[str, Any] | None,
    sources: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> dict[str, Any]:
    """Prefer the WF-02 inventory from the run; otherwise rebuild a thin report view."""
    for container in (artifacts, checkpoint or {}):
        if not isinstance(container, dict):
            continue
        recorded = container.get("prior_art")
        if isinstance(recorded, dict) and recorded.get("kind") == "prior_art_inventory":
            return recorded
        if isinstance(recorded, dict) and (
            recorded.get("searched_sources") is not None or recorded.get("sources_searched") is not None
        ):
            return recorded
    from agents.prior_art import build_prior_art_inventory

    searched = [
        _text(item.get("paper_id")) or _text(item.get("source_id")) or _text(item.get("chunk_id"))
        for item in sources
        if isinstance(item, dict)
    ]
    searched = [item for item in searched if item]
    synthesis = None
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("synthesis"), dict):
        synthesis = checkpoint.get("synthesis")
    elif isinstance(artifacts.get("ari_synthesis"), dict):
        synthesis = artifacts.get("ari_synthesis")
    return build_prior_art_inventory(
        question=_text((checkpoint or {}).get("question")) if checkpoint else "",
        plan=checkpoint.get("plan") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("plan"), dict) else None,
        ari_plan=(
            artifacts.get("ari_plan")
            if isinstance(artifacts.get("ari_plan"), dict)
            else (checkpoint.get("ari_plan") if isinstance(checkpoint, dict) else None)
        ),
        evidence=[{"result": {"evidence": [{"paper_id": item} for item in searched]}}],
        queries_run=list((checkpoint or {}).get("queries_run") or []) if checkpoint else None,
        synthesis=synthesis if isinstance(synthesis, dict) else None,
        claims=claims,
        ari_evidence={"sources_searched": searched},
    )


def _outcome_classification(
    *,
    lifecycle: str | None,
    stop: str | None,
    disposition: str,
    basis: str,
    sources: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    artifacts: dict[str, Any],
    checkpoint: dict[str, Any] | None,
    prior_art: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Map stored evidence into a gated WF-06 outcome class for the report."""
    gap = artifacts.get("capability_gap") if isinstance(artifacts.get("capability_gap"), dict) else None
    routing = artifacts.get("routing") if isinstance(artifacts.get("routing"), dict) else None
    if gap is None and isinstance(routing, dict) and routing.get("gaps"):
        gaps = routing.get("gaps")
        if isinstance(gaps, list) and gaps and isinstance(gaps[0], dict):
            gap = gaps[0]
    supporting = [
        {"claim_id": item.get("claim_id"), "category": item.get("category")}
        for item in claims
        if isinstance(item, dict) and item.get("category") in {"supported", "supported_within_scope"}
    ]
    contradicting = [
        {"claim_id": item.get("claim_id"), "category": item.get("category")}
        for item in claims
        if isinstance(item, dict) and item.get("category") in {"refuted", "contradicted", "conflicting"}
    ]
    checks = [
        {"status": item.get("outcome"), "subject_id": item.get("subject_id")}
        for item in decisions
        if isinstance(item, dict)
    ]
    inventory = prior_art if isinstance(prior_art, dict) else {
        "searched_sources": [
            item
            for item in (
                _text(row.get("paper_id")) or _text(row.get("source_id")) or _text(row.get("chunk_id"))
                for row in sources
                if isinstance(row, dict)
            )
            if item
        ],
        "known": [],
        "uncertain": [],
    }
    searched = list(inventory.get("searched_sources") or inventory.get("sources_searched") or [])
    requested = None
    if disposition == "contradicted":
        requested = "contradiction"
    elif gap is not None:
        requested = "capability_unavailable"
    elif stop in {"cancelled", "budget_exhausted"} or lifecycle in {"paused", "interrupted", "running", "failed", "rejected"}:
        requested = "blocked"
    elif disposition == "not_evaluated":
        requested = "inconclusive"
    record = classify_research_outcome(
        evidence=[{"source_id": item} for item in searched],
        checks=checks,
        prior_art=inventory,
        supporting=supporting,
        contradicting=contradicting,
        stop_reason=stop,
        lifecycle=lifecycle,
        capability_gap=gap,
        requested=requested,  # type: ignore[arg-type]
        scripted=True,
    )
    record["legacy_disposition"] = disposition
    record["legacy_basis"] = basis
    return record


def _ari_nmd(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    """Surface ARI/NMD artifacts when present on the run or checkpoint."""
    source = artifacts if isinstance(artifacts, dict) else {}
    check = checkpoint if isinstance(checkpoint, dict) else {}

    def _pick(key: str) -> Any:
        if key in source and source.get(key) is not None:
            return source.get(key)
        return check.get(key)

    return {
        "plan": _pick("ari_plan"),
        "plan_history_versions": [
            item.get("version")
            for item in (_pick("ari_plan_history") or [])
            if isinstance(item, dict)
        ],
        "evidence": _pick("ari_evidence"),
        "synthesis": _pick("ari_synthesis"),
        "gaps": _pick("ari_gaps"),
        "hypotheses": _pick("nmd_hypotheses"),
        "methods": _pick("nmd_methods") or [],
        "assessments": _pick("nmd_assessments"),
        "note": (
            "ARI/NMD records are engineering research-process artifacts. "
            "They are not discovery claims and novelty is not independently assessed."
        ),
    }


def _experiments(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    """Surface EXP design/readiness/evaluation without implying live execution."""
    source = artifacts if isinstance(artifacts, dict) else {}
    check = checkpoint if isinstance(checkpoint, dict) else {}

    def _pick(key: str) -> Any:
        if key in source and source.get(key) is not None:
            return source.get(key)
        return check.get(key)

    lifecycle = _pick("exp_lifecycle")
    evaluations = _pick("exp_evaluations") or []
    evidence_classes = sorted(
        {
            str(item.get("evidence_class") or item.get("label"))
            for item in evaluations
            if isinstance(item, dict) and (item.get("evidence_class") or item.get("label"))
        }
    )
    return {
        "lifecycle": lifecycle,
        "design": _pick("exp_design"),
        "readiness": _pick("exp_readiness"),
        "evaluations": evaluations,
        "comparisons": _pick("exp_comparisons") or [],
        "reproducibility_manifests": _pick("exp_reproducibility") or [],
        "evidence_classes": evidence_classes,
        "executed": False,
        "execution_dispatcher_invoked": False
        if not isinstance(lifecycle, dict)
        else bool(lifecycle.get("execution_dispatcher_invoked")),
        "experiment_budget": 0 if not isinstance(lifecycle, dict) else lifecycle.get("experiment_budget", 0),
        "note": (
            "Experiment specifications and fixture/existing-evidence evaluations are not live "
            "experiment executions. Budget remains zero unless an authorized class and budget exist."
        ),
    }


def _verification_iteration(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    """Surface IV/AI artifacts without collapsing evidence classes."""
    source = artifacts if isinstance(artifacts, dict) else {}
    check = checkpoint if isinstance(checkpoint, dict) else {}

    def _pick(key: str) -> Any:
        if key in source and source.get(key) is not None:
            return source.get(key)
        return check.get(key)

    lifecycle = _pick("iv_lifecycle")
    evidence_classes = {}
    if isinstance(lifecycle, dict) and isinstance(lifecycle.get("evidence_classes"), dict):
        evidence_classes = lifecycle.get("evidence_classes") or {}
    return {
        "lifecycle": lifecycle,
        "verification": _pick("iv_verification"),
        "counterexamples": _pick("iv_counterexamples"),
        "decision": _pick("iv_decision"),
        "revision": _pick("iv_revision"),
        "iteration_index": _pick("iv_iteration_index"),
        "fingerprint_history": _pick("iv_fingerprint_history") or [],
        "evidence_classes": evidence_classes,
        "independent_external_verification": False,
        "human_verification_fabricated": False,
        "executed": False,
        "experiment_budget": 0 if not isinstance(lifecycle, dict) else lifecycle.get("experiment_budget", 0),
        "note": (
            "Internal critique, deterministic checks, evidence-grounded verification, fixture "
            "counterexamples, and human review are distinct. Same-model critique is not "
            "independent verification. Policy A: authenticated=false."
        ),
    }


def _research_lifecycle(
    artifacts: dict[str, Any],
    checkpoint: dict[str, Any] | None,
    stop: str | None,
    formalisation: dict[str, Any],
) -> dict[str, Any]:
    """E2E-03 coherent lifecycle account with explicit evidence classes."""
    source = artifacts if isinstance(artifacts, dict) else {}
    check = checkpoint if isinstance(checkpoint, dict) else {}

    def _pick(key: str) -> Any:
        if key in source and source.get(key) is not None:
            return source.get(key)
        return check.get(key)

    ari = _ari_nmd(artifacts, checkpoint)
    exp = _experiments(artifacts, checkpoint)
    iv = _verification_iteration(artifacts, checkpoint)
    synthesis = _pick("ari_synthesis") if isinstance(_pick("ari_synthesis"), dict) else {}
    return {
        "objective": formalisation.get("objective"),
        "scope": formalisation.get("scope"),
        "constraints": formalisation.get("constraints") or [],
        "assumptions": formalisation.get("assumptions") or [],
        "plan": ari.get("plan"),
        "evidence": ari.get("evidence"),
        "supporting_contradicting_contextual": {
            "contradictions": list(synthesis.get("contradictions") or []),
            "claims_supported": list(synthesis.get("claims_supported") or []),
            "claims_conflicting": list(synthesis.get("claims_conflicting") or []),
        },
        "gaps": ari.get("gaps"),
        "hypotheses": ari.get("hypotheses"),
        "methods": ari.get("methods"),
        "experiment_specifications": (exp.get("design") or {}).get("specifications")
        if isinstance(exp.get("design"), dict)
        else None,
        "readiness_and_execution_restrictions": {
            "readiness": exp.get("readiness"),
            "allows_execution": False,
            "experiment_budget": exp.get("experiment_budget"),
            "execution_dispatcher_invoked": exp.get("execution_dispatcher_invoked"),
        },
        "evaluation_results": {
            "evaluations": exp.get("evaluations"),
            "evidence_classes": exp.get("evidence_classes"),
            "comparisons": exp.get("comparisons"),
            "actually_executed": False,
        },
        "verification": iv.get("verification"),
        "counterexamples": iv.get("counterexamples"),
        "independence": {
            "independent_external_verification": iv.get("independent_external_verification"),
            "human_verification_fabricated": iv.get("human_verification_fabricated"),
            "evidence_classes": iv.get("evidence_classes"),
        },
        "iteration_history": {
            "decision": iv.get("decision"),
            "revision": iv.get("revision"),
            "iteration_index": iv.get("iteration_index"),
            "fingerprint_history": iv.get("fingerprint_history"),
        },
        "final_conclusions_and_uncertainty": {
            "stop_reason": stop,
            "objective_achieved": False,
            "scientific_validation_claimed": False,
        },
        "stage_labels": {
            "proposed": True,
            "incomplete_possible": True,
            "blocked_possible": True,
            "fixture_evaluated_possible": True,
            "preexisting_evidence_evaluated_possible": True,
            "actually_executed": False,
        },
        "recommended_next_actions": list(((iv.get("decision") or {}) if isinstance(iv.get("decision"), dict) else {}).get("supporting_artifacts") or [])
        + list(((exp.get("lifecycle") or {}) if isinstance(exp.get("lifecycle"), dict) else {}).get("next_actions") or []),
    }


def _candidates(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Method and hypothesis candidates with lineage when stored."""
    rows: list[dict[str, Any]] = []
    method = artifacts.get("method_development")
    record = method.get("record") if isinstance(method, dict) else None
    if isinstance(record, dict):
        for item in record.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            rows.append(
                {
                    "candidate_id": _text(item.get("candidate_id")),
                    "kind": "method_candidate",
                    "origin": _text(item.get("origin")),
                    "status": _text(item.get("status")),
                    "parent_id": _text(item.get("parent_id")),
                    "canonical_key": _text(item.get("canonical_key")),
                    "duplicate_of": _text(item.get("duplicate_of")),
                    "fingerprint": _text(item.get("fingerprint")),
                }
            )
    hypotheses = artifacts.get("hypotheses") if isinstance(artifacts.get("hypotheses"), list) else None
    if hypotheses is None and isinstance(checkpoint, dict):
        hypotheses = checkpoint.get("hypotheses") if isinstance(checkpoint.get("hypotheses"), list) else []
    for item in hypotheses or []:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "candidate_id": _text(item.get("hypothesis_id")),
                "kind": "hypothesis_candidate",
                "origin": _text(item.get("kind")) or "proposed",
                "status": "proposed",
                "parent_id": _text(item.get("parent_id")),
                "canonical_key": _text(item.get("fingerprint")),
                "duplicate_of": None,
                "fingerprint": _text(item.get("fingerprint")),
            }
        )
    for item in artifacts.get("rejected_candidates") or []:
        if isinstance(item, dict):
            rows.append(
                {
                    "candidate_id": _text(item.get("candidate_id")),
                    "kind": "rejected_candidate",
                    "origin": "generation",
                    "status": _text(item.get("reason")) or "rejected",
                    "parent_id": _text(item.get("parent_id")),
                    "canonical_key": _text(item.get("fingerprint")),
                    "duplicate_of": _text(item.get("duplicate_of")),
                    "fingerprint": _text(item.get("fingerprint")),
                }
            )
    return rows


def _decisions(checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    if checkpoint is None:
        return []
    try:
        records = checkpoint_decisions(checkpoint, checkpoint.get("decision_evidence") if isinstance(checkpoint.get("decision_evidence"), dict) else None)
    except (TypeError, ValueError, KeyError):
        return []
    if not isinstance(records, dict) or records.get("status") != "decided":
        return []
    public: list[dict[str, Any]] = []
    for item in records.get("decisions") or []:
        if not isinstance(item, dict):
            continue
        subject = item.get("subject") if isinstance(item.get("subject"), dict) else {}
        public.append(
            {
                "subject_id": _text(subject.get("subject_id")),
                "subject_kind": _text(subject.get("kind")),
                "statement": _text(subject.get("statement")),
                "outcome": _text(item.get("outcome")),
                "limitations": _strings(item.get("limitations")),
                "uncertainty": _strings(item.get("uncertainty")),
                "disagreements": _descriptions(item.get("disagreements")),
            }
        )
    return public


def _sources(checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    if checkpoint is None:
        return []
    evidence = checkpoint.get("evidence") if isinstance(checkpoint.get("evidence"), list) else []
    metadata = checkpoint.get("evidence_metadata") if isinstance(checkpoint.get("evidence_metadata"), list) else []
    if len(evidence) != len(metadata):
        metadata = [{} for _ in evidence]
    found: dict[str, dict[str, Any]] = {}
    for index, envelope in enumerate(evidence):
        if not isinstance(envelope, dict):
            continue
        tool = _text(envelope.get("tool")) or "recorded"
        result = envelope.get("result") if isinstance(envelope.get("result"), dict) else {}
        obtained = _OBTAINED.get(tool, "recorded")
        rows = result.get("evidence") if isinstance(result.get("evidence"), list) else []
        if tool == "query_research_graph":
            rows = []
            for relationship in result.get("relationships") or []:
                if isinstance(relationship, dict) and isinstance(relationship.get("evidence"), list):
                    rows.extend(item for item in relationship["evidence"] if isinstance(item, dict))
        for item in rows:
            if isinstance(item, dict):
                _add_source(found, item, obtained)
        if not rows and result.get("found") is False:
            continue
    return [found[key] for key in sorted(found)]


def _add_source(found: dict[str, dict[str, Any]], item: dict[str, Any], obtained: str) -> None:
    paper_id = _text(item.get("paper_id")) or _text(item.get("document_id"))
    chunk_id = _text(item.get("chunk_id"))
    if paper_id is None and chunk_id is None:
        return
    key = chunk_id or paper_id or ""
    licence = item.get("licence") if isinstance(item.get("licence"), dict) else None
    allowed = isinstance(licence, dict) and licence.get("redistribution") == "permitted"
    passage = _text(item.get("text")) or _text(item.get("quote"))
    current = found.get(key)
    if current is None:
        current = {
            "source_id": key,
            "paper_id": paper_id,
            "document_id": _text(item.get("document_id")),
            "chunk_id": chunk_id,
            "title": _text(item.get("paper_title")) or _text(item.get("title")),
            "source_path": _text(item.get("source_path")),
            "source_sha256": _text(item.get("source_sha256")),
            "text_sha256": _text(item.get("text_sha256")),
            "page_start": item.get("page_start") if isinstance(item.get("page_start"), int) else None,
            "page_end": item.get("page_end") if isinstance(item.get("page_end"), int) else None,
            "section": _text(item.get("section")),
            "licence": _licence(licence),
            "obtained": [],
            "text_included": False,
            "omission_reason": None,
            "read": False,
            "note": "This source was recorded by the run. That does not mean the document was read or checked.",
        }
        found[key] = current
    if obtained not in current["obtained"]:
        current["obtained"].append(obtained)
    if passage and current.get("text_sha256") is None:
        current["text_sha256"] = hashlib.sha256(passage.encode("utf-8")).hexdigest()
    if passage and allowed:
        current["text"] = passage
        current["text_included"] = True
        current["omission_reason"] = None
    elif passage and not current["text_included"]:
        current["omission_reason"] = (
            "Passage text is omitted because redistribution is not permitted."
            if licence is not None
            else "Passage text is omitted because redistribution status was not stored."
        )


def _claims(checkpoint: dict[str, Any] | None, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if checkpoint is None or not isinstance(checkpoint.get("claims"), list):
        return []
    known = {item["source_id"] for item in sources}
    claims: list[dict[str, Any]] = []
    for item in checkpoint["claims"]:
        if not isinstance(item, dict) or not _text(item.get("text")):
            continue
        references = _strings(item.get("cited_references")) or _strings(item.get("supporting_references"))
        span_ids = _strings(item.get("evidence_span_ids"))
        claims.append(
            {
                "claim_id": _text(item.get("claim_id")),
                "text": _text(item.get("text")),
                "category": _text(item.get("support_status")) or "unresolved",
                "evidence_references": references,
                "evidence_span_ids": span_ids,
                "supporting_references": _strings(item.get("supporting_references")),
                "contradicting_references": _strings(item.get("contradicting_references")),
                "unresolved_references": _strings(item.get("unresolved_references")),
                "missing_references": [ref for ref in references if ref not in known],
                "basis": _text(item.get("basis")),
                "verification": _text(item.get("verification")),
                "is_inference": bool(item.get("is_inference")),
                "settled": False,
            }
        )
    from evidence.claim_graph import refuse_inference_as_published

    return refuse_inference_as_published(claims)


def _hypotheses(
    artifacts: dict[str, Any],
    checkpoint: dict[str, Any] | None,
    decisions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = artifacts.get("hypotheses") if isinstance(artifacts.get("hypotheses"), list) else []
    if not rows and checkpoint is not None and isinstance(checkpoint.get("hypotheses"), list):
        rows = checkpoint["hypotheses"]
    critique = checkpoint.get("critique") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("critique"), dict) else {}
    by_subject = {item.get("subject_id"): item for item in decisions}
    public: list[dict[str, Any]] = []
    for index, item in enumerate(rows):
        if not isinstance(item, dict):
            continue
        record = _hypothesis_record(item)
        hypothesis_id = _text(item.get("hypothesis_id")) or f"hypothesis-{index + 1:03d}"
        decision = by_subject.get(hypothesis_id) or next((entry for entry in decisions if entry.get("subject_kind") == "hypothesis"), None)
        public.append(
            {
                "hypothesis_id": hypothesis_id,
                "disposition": "hypothesis",
                "statement": _text(record.get("hypothesis")) or _text(item.get("hypothesis")),
                "motivation": _text(record.get("motivation")),
                "proposed_method": _text(record.get("proposed_method")),
                "predictions": _strings(record.get("predictions")),
                "failure_conditions": _strings(record.get("failure_conditions")),
                "assumptions": _strings(record.get("assumptions")),
                "evidence_references": _strings(record.get("evidence_references")) or _strings(item.get("unresolved_references")),
                "supporting_references": _strings(item.get("supporting_references")),
                "contradicting_references": _strings(item.get("contradicting_references")),
                "critique": _critique(critique),
                "decision_outcome": None if decision is None else decision.get("outcome"),
                "finding": False,
            }
        )
    return public


def _hypothesis_record(item: dict[str, Any]) -> dict[str, Any]:
    """The persisted row keeps the graph object inside payload.record."""
    direct = item.get("record")
    if isinstance(direct, dict):
        return direct
    payload = item.get("payload")
    if isinstance(payload, dict):
        nested = payload.get("record")
        if isinstance(nested, dict):
            return nested
        if _text(payload.get("hypothesis")):
            return payload
    return item


def _critique(critique: dict[str, Any]) -> dict[str, Any]:
    return {
        "weaknesses": [
            {"issue": _text(item.get("issue")), "severity": _text(item.get("severity"))}
            for item in critique.get("weaknesses") or []
            if isinstance(item, dict)
        ],
        "counterexamples": [
            {"scenario": _text(item.get("scenario")), "why_it_challenges_hypothesis": _text(item.get("why_it_challenges_hypothesis"))}
            for item in critique.get("counterexamples") or []
            if isinstance(item, dict)
        ],
        "missing_baselines": [
            {"baseline": _text(item.get("baseline")), "reason": _text(item.get("reason"))}
            for item in critique.get("missing_baselines") or []
            if isinstance(item, dict)
        ],
        "proposed_tests": [
            {
                "test": _text(item.get("test")),
                "what_it_decides": _text(item.get("what_it_decides")),
                "metric": _text(item.get("metric")),
                "status": "planned",
            }
            for item in critique.get("proposed_tests") or []
            if isinstance(item, dict)
        ],
    }


def _validation(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    specifications = [_spec(item) for item in artifacts.get("specifications") or [] if isinstance(item, dict)]
    computations = [_computation(item) for item in artifacts.get("computations") or [] if isinstance(item, dict)]
    evaluations = [_evaluation(item) for item in artifacts.get("evaluations") or [] if isinstance(item, dict)]
    proposed = _critique(checkpoint.get("critique") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("critique"), dict) else {}).get("proposed_tests") or []
    return {
        "specifications": specifications,
        "computations": computations,
        "evaluations": evaluations,
        "proposed_tests": proposed,
        "note": "A check listed here uses its stored status. A missing check is not a pass, and a planned test was not run.",
    }


def _spec(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "specification_id": _text(item.get("specification_id")),
        "lifecycle": _text(item.get("lifecycle")),
        "operation": _text(item.get("operation")),
        "fingerprint": _text(item.get("fingerprint")),
        "status": "stored",
    }


def _computation(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "result_id": _text(item.get("result_id")),
        "status": _text(item.get("status")) or "stored",
        "fingerprint": _text(item.get("fingerprint")) or _text(item.get("result_fingerprint")),
    }


def _evaluation(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "result_id": _text(item.get("result_id")),
        "specification_id": _text(item.get("specification_id")),
        "executed": item.get("executed") if isinstance(item.get("executed"), bool) else None,
        "status": _text(item.get("status")) or "not_recorded",
        "result_fingerprint": _text(item.get("result_fingerprint")),
        "errors": [text for text in _strings(item.get("errors")) if "Traceback" not in text],
    }


def _findings(claims: list[dict[str, Any]], hypotheses: list[dict[str, Any]], stop: str | None) -> dict[str, Any]:
    return {
        "evidence_labeled": [item for item in claims if item.get("category") == "supported"],
        "contradicted": [item for item in claims if item.get("category") == "contested" or item.get("contradicting_references")],
        "hypotheses": [item["hypothesis_id"] for item in hypotheses],
        "unanswered": [item["claim_id"] for item in claims if item.get("category") in {"insufficient", "unresolved"}],
        "note": (
            "Evidence labels are not findings that the objective was achieved. "
            + ("no_actionable_tasks is the stored stop and is not a finding." if stop == "no_actionable_tasks" else "Unsupported claims stay unresolved.")
        ),
    }


def _workflow(events: list[dict[str, Any]], checkpoint: dict[str, Any] | None) -> list[dict[str, Any]]:
    stages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for event in events:
        if not isinstance(event, dict) or event.get("event_type") != "stage":
            continue
        name = _text(event.get("stage"))
        if name is None or name in seen:
            continue
        seen.add(name)
        stages.append({"stage": name, "status": _text(event.get("status")) or "recorded"})
    if not stages and checkpoint is not None:
        stages.append({"stage": _text(checkpoint.get("stage")) or "finish", "status": "checkpoint_recorded"})
    return stages


def _methodology(events: list[dict[str, Any]], checkpoint: dict[str, Any] | None, validation: dict[str, Any]) -> list[dict[str, Any]]:
    steps = [{"stage": item["stage"], "outcome": item["status"], "note": "Recorded as a stage event."} for item in _workflow(events, checkpoint)]
    if checkpoint is not None and checkpoint.get("synthesis"):
        steps.append({"stage": "synthesis", "outcome": "stored", "note": "A synthesis record is stored. It restates retrieved material and is not itself a check."})
    if validation["computations"] or validation["evaluations"]:
        steps.append({"stage": "validation", "outcome": "stored", "note": "Computation or evaluation records are stored with their own status."})
    elif validation["proposed_tests"]:
        steps.append({"stage": "validation", "outcome": "planned", "note": "Tests were proposed and were not run."})
    else:
        steps.append({"stage": "validation", "outcome": "not_performed", "note": "No computation or evaluation record is stored."})
    return steps


def _evaluation_evidence(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    """Surface ED verification / preregistration status without inventing evidence."""
    raw = artifacts.get("evaluation_evidence")
    if not isinstance(raw, dict):
        raw = (checkpoint or {}).get("evaluation_evidence") if isinstance(checkpoint, dict) else None
    if not isinstance(raw, dict):
        return {
            "development_data_independently_verified": False,
            "held_out_data_independently_verified": False,
            "protocol_preregistered": False,
            "evaluation_authorized": False,
            "evaluation_performed": False,
            "result_independently_reviewed": False,
            "novelty_independently_confirmed": False,
            "unresolved_decisions": [],
            "note": "No evaluation-evidence record is stored for this run.",
        }
    return {
        "development_data_independently_verified": raw.get("development_data_independently_verified") is True,
        "held_out_data_independently_verified": raw.get("held_out_data_independently_verified") is True,
        "protocol_preregistered": raw.get("protocol_preregistered") is True,
        "evaluation_authorized": raw.get("evaluation_authorized") is True,
        "evaluation_performed": raw.get("evaluation_performed") is True,
        "result_independently_reviewed": raw.get("result_independently_reviewed") is True,
        "novelty_independently_confirmed": raw.get("novelty_independently_confirmed") is True,
        "unresolved_decisions": list(raw.get("unresolved_decisions") or [])
        if isinstance(raw.get("unresolved_decisions"), list)
        else [],
        "note": str(raw.get("note") or "Evaluation evidence is reported only as stored; missing items stay false."),
    }


def _independent_review(artifacts: dict[str, Any], checkpoint: dict[str, Any] | None) -> dict[str, Any]:
    """Surface stored review records without inventing independence or consensus."""
    raw = artifacts.get("independent_review")
    if not isinstance(raw, dict):
        raw = (checkpoint or {}).get("independent_review") if isinstance(checkpoint, dict) else None
    if not isinstance(raw, dict):
        return {
            "performed": False,
            "roles": [],
            "critiques": [],
            "disagreements": [],
            "independent_provider_review": False,
            "human_review": False,
            "note": "No independent review record is stored for this run.",
        }
    roles = raw.get("roles") if isinstance(raw.get("roles"), list) else []
    critiques = raw.get("critiques") if isinstance(raw.get("critiques"), list) else []
    disagreements = raw.get("disagreements") if isinstance(raw.get("disagreements"), list) else []
    independent = raw.get("independent_provider_review") is True
    human = raw.get("human_review") is True
    return {
        "performed": True,
        "roles": roles,
        "critiques": critiques,
        "disagreements": disagreements,
        "independent_provider_review": independent,
        "human_review": human,
        "note": (
            "Same-model role prompts are not independent review."
            if not independent and not human
            else "Independence follows the recorded provider or human basis only."
        ),
    }


def _limitations(
    lifecycle: str | None,
    stop: str | None,
    checkpoint: dict[str, Any] | None,
    decisions: list[dict[str, Any]],
    sources: list[dict[str, Any]],
    validation: dict[str, Any],
    disposition: str,
) -> list[str]:
    notes: list[str] = []
    if stop:
        notes.append(f"Stop reason: {stop}.")
    if lifecycle:
        notes.append(f"Technical lifecycle: {lifecycle}. Research disposition: {disposition}.")
    if not sources:
        notes.append("No source was stored. No citation was added to fill that gap.")
    if any(item.get("text_included") is False and item.get("omission_reason") for item in sources):
        notes.append("Some passage text was omitted because redistribution was not permitted or was not recorded.")
    if not validation["evaluations"] and not validation["computations"]:
        notes.append("No computational or experimental check was stored. The experiment budget remains zero and refused execution classes stay refused.")
    for item in decisions:
        notes.extend(text for text in item.get("limitations") or [] if isinstance(text, str))
    synthesis = checkpoint.get("synthesis") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("synthesis"), dict) else {}
    notes.extend(_strings(synthesis.get("limitations")))
    return list(dict.fromkeys(notes))


def _unresolved(checkpoint: dict[str, Any] | None, claims: list[dict[str, Any]], stop: str | None) -> list[str]:
    items: list[str] = []
    if stop == "no_actionable_tasks":
        items.append("The question remains unresolved: the run found no further actionable task.")
    for claim in claims:
        if claim.get("category") in {"insufficient", "unresolved", "contested"} and claim.get("text"):
            items.append(str(claim["text"]))
    gaps = checkpoint.get("gaps") if isinstance(checkpoint, dict) else None
    if isinstance(gaps, dict) and _text(gaps.get("gap")):
        items.append(f"Inferred gap, not an observed result: {gaps['gap']}")
    return items


def _provenance(
    stored: dict[str, Any] | None,
    checkpoint: dict[str, Any] | None,
    artifacts: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence = checkpoint.get("decision_evidence") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("decision_evidence"), dict) else {}
    links = artifacts.get("provenance") if isinstance(artifacts.get("provenance"), list) else []
    return {
        "checkpoint_id": _text((stored or {}).get("checkpoint_id")) or (None if checkpoint is None else _text(checkpoint.get("checkpoint_id"))),
        "checkpoint_fingerprint": None if checkpoint is None else _text(checkpoint.get("fingerprint")),
        "evidence_sha256": None if checkpoint is None else _text(checkpoint.get("evidence_sha256")),
        "configuration_fingerprint": _text((stored or {}).get("configuration_fingerprint")),
        "manifest_fingerprint": _text((stored or {}).get("manifest_fingerprint")),
        "model_identity": _text(evidence.get("model_identity")),
        "budget_used": checkpoint.get("budget_used") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("budget_used"), dict) else None,
        "budget_remaining": checkpoint.get("budget_remaining") if isinstance(checkpoint, dict) and isinstance(checkpoint.get("budget_remaining"), dict) else None,
        "artifact_links": [
            {
                "link_id": _text(item.get("link_id")),
                "artifact_type": _text(item.get("artifact_type")),
                "artifact_id": _text(item.get("artifact_id")),
                "relation": _text(item.get("relation")),
                "fingerprint": _text(item.get("fingerprint")),
            }
            for item in links
            if isinstance(item, dict)
        ],
        "stage_event_ids": [_text(item.get("event_id")) for item in events if isinstance(item, dict) and item.get("event_type") == "stage" and _text(item.get("event_id"))],
        "full_reproducibility": False,
        "reproducibility_note": "Identifiers and fingerprints that were stored are listed. Credentials, omitted passage text, and a complete software or data bundle are not. Full reproducibility is not claimed.",
    }


def _markdown(report: dict[str, Any]) -> str:
    outcome = report["research_outcome"]
    completion = report["run_completion"]
    lines = [
        f"# {report['overview']['question'] or 'Research report'}",
        "",
        f"Report {report['report_id']} for run {report['run_id']}.",
        f"Technical lifecycle: {completion['lifecycle'] or 'not recorded'}. Stop: {completion['stop_reason'] or 'not recorded'}.",
        f"Research outcome: {outcome['disposition']}. Objective achieved: no.",
        f"Outcome class: {outcome.get('outcome_class') or 'not recorded'}. {outcome.get('outcome_reason') or ''}".rstrip(),
        "",
        outcome["basis"],
        "",
        f"Objective: {report['overview'].get('objective') or 'not declared'}",
        f"Scope: {report['overview'].get('scope') or 'not declared'}",
        f"Constraints: {', '.join(report['overview'].get('constraints') or []) or 'none declared'}",
        "",
        "## Prior art",
    ]
    prior = report.get("prior_art") if isinstance(report.get("prior_art"), dict) else {}
    searched = list(prior.get("searched_sources") or prior.get("sources_searched") or [])
    known = list(prior.get("known") or [])
    uncertain = list(prior.get("uncertain") or [])
    absences = list(prior.get("absences") or [])
    caps = list(prior.get("enabled_literature_capabilities") or [])
    lines.append(
        f"Enabled literature capabilities: {', '.join(str(item) for item in caps) or 'not recorded'}."
    )
    if searched:
        lines.append(f"Sources searched: {', '.join(str(item) for item in searched)}.")
    else:
        lines.append("No source identifiers were retrieved from enabled literature capabilities.")
    if known:
        lines.append("Known (from retrieved sources):")
        for item in known:
            statement = item.get("statement") if isinstance(item, dict) else item
            lines.append(f"- {statement}")
    else:
        lines.append("Known inventory: empty.")
    if uncertain:
        lines.append("Uncertain:")
        for item in uncertain:
            statement = item.get("statement") if isinstance(item, dict) else item
            lines.append(f"- {statement}")
    else:
        lines.append("Uncertain inventory: empty.")
    if absences:
        lines.append("Absence (relative to named sources only):")
        for item in absences:
            if isinstance(item, dict):
                lines.append(
                    f"- query={item.get('query')!r}; named_sources={item.get('named_sources')}; "
                    f"{item.get('meaning') or item.get('result')}"
                )
            else:
                lines.append(f"- {item}")
    lines.extend(
        [
            "Absence from named enabled sources is not evidence that no prior art exists elsewhere.",
            "Novelty is not independently assessed.",
            "",
            "## Findings",
            report["findings"]["note"],
            "",
            "## Sources",
        ]
    )
    if not report["sources"]:
        lines.append("No source was stored.")
    for source in report["sources"]:
        lines.append(
            f"- {source['source_id']}: obtained {', '.join(source['obtained'])}. "
            f"path {source['source_path'] or 'not stored'}. "
            f"source hash {source['source_sha256'] or 'not stored'}. "
            f"text hash {source['text_sha256'] or 'not stored'}. "
            + (source["text"] if source.get("text_included") and source.get("text") else (source.get("omission_reason") or "No passage was stored."))
        )
    lines.extend(["", "## Claims"])
    if not report["claims"]:
        lines.append("No claim was stored.")
    for item in report["claims"]:
        lines.append(
            f"- {item['claim_id'] or 'claim'} ({item['category']}, not settled): {item['text']}. "
            f"Supporting: {', '.join(item['supporting_references']) or 'none'}. "
            f"Contradicting: {', '.join(item['contradicting_references']) or 'none'}. "
            f"Missing: {', '.join(item['missing_references']) or 'none'}."
        )
    lines.extend(["", "## Hypotheses"])
    if not report["hypotheses"]:
        lines.append("No hypothesis was stored.")
    for item in report["hypotheses"]:
        lines.append(f"- {item['hypothesis_id']} (hypothesis, not a finding): {item['statement'] or 'statement not stored'}")
    synthesis_bits = (report.get("research_lifecycle") or {}).get("supporting_contradicting_contextual") or {}
    contradictions = list(synthesis_bits.get("contradictions") or [])
    lines.extend(["", "## Contradictions"])
    if not contradictions:
        lines.append("No contradiction was stored in the research synthesis.")
    for item in contradictions:
        lines.append(f"- {item}")
    exp = report.get("experiments") or {}
    lines.extend(
        [
            "",
            "## Experiments",
            exp.get("note") or "No experiment section note.",
            f"Executed: {bool(exp.get('executed'))}. Budget: {exp.get('experiment_budget')}.",
            f"Evidence classes: {', '.join(exp.get('evidence_classes') or []) or 'none'}.",
        ]
    )
    iv = report.get("verification_iteration") or {}
    decision = iv.get("decision") if isinstance(iv.get("decision"), dict) else {}
    lines.extend(
        [
            "",
            "## Verification and iteration",
            iv.get("note") or "No verification section note.",
            f"Decision: {decision.get('action') or 'not recorded'}; stop={decision.get('stop')}; grants_execution=false.",
            f"Independent external verification: {bool(iv.get('independent_external_verification'))}.",
        ]
    )
    lines.extend(["", "## Validation", report["validation"]["note"], "", "## Limitations"])
    lines.extend(f"- {item}" for item in report["limitations"])
    lines.extend(["", "## Unresolved"])
    lines.extend(f"- {item}" for item in report["unresolved"])
    honesty = report.get("scientific_honesty") if isinstance(report.get("scientific_honesty"), dict) else None
    if honesty:
        chat = honesty.get("chat_summary") if isinstance(honesty.get("chat_summary"), dict) else {}
        lines.extend(
            [
                "",
                "## Scientific honesty",
                f"Stamp ok: {bool(honesty.get('ok'))}. Independent verification claims allowed: false.",
                f"Chat outcome path: {chat.get('outcome_path') or 'not recorded'}.",
                chat.get("headline") or "Non-positive outcomes are first-class.",
                "Same-model critique is not independent verification. Mislabelled independence fails closed.",
            ]
        )
        for item in honesty.get("violations") or []:
            lines.append(f"- violation: {item}")
    lines.extend(["", report["provenance"]["reproducibility_note"], "", report["non_claim"]])
    return "\n".join(lines) + "\n"


def _html(report: dict[str, Any]) -> str:
    escaped = html.escape(_markdown(report))
    return f"<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>{html.escape(report['report_id'] or 'report')}</title></head><body><pre>{escaped}</pre></body></html>\n"


def _licence(licence: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(licence, dict):
        return None
    return {
        "name": _text(licence.get("name")),
        "terms": _text(licence.get("terms")),
        "redistribution": _text(licence.get("redistribution")),
    }


def _cost_efficiency(
    formalisation: dict[str, Any],
    events: list[dict[str, Any]],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    """: cost mode + per-stage tokens + mandatory coverage disclosure."""
    from efficiency.benchmarks import build_benchmark_stub
    from efficiency.cost_policy import resolve_cost_mode_policy
    from efficiency.token_accounting import build_token_stage_table

    mode = formalisation.get("cost_mode") if isinstance(formalisation.get("cost_mode"), str) else None
    if mode is None:
        stored_policy = artifacts.get("cost_mode_policy") if isinstance(artifacts.get("cost_mode_policy"), dict) else {}
        mode = stored_policy.get("mode") if isinstance(stored_policy.get("mode"), str) else "balanced"
    policy = resolve_cost_mode_policy(mode)
    table = build_token_stage_table(events)
    benchmarks = build_benchmark_stub(events, table)
    from efficiency.quality_at_cost import build_quality_at_cost_report
    from efficiency.prompt_budget import resolve_prompt_budget

    # Single-run report cannot invent peer-mode burns; quality@cost attaches Scenario 7 fixture comparison.
    quality = build_quality_at_cost_report(
        economical_events=events if mode == "economical" else None,
        balanced_events=events if mode == "balanced" else None,
        high_rigor_events=events if mode == "high_rigor" else None,
    )
    return {
        "cost_mode": policy.mode,
        "title": policy.title,
        "coverage_label": policy.coverage_label,
        "coverage_disclosure": policy.coverage_disclosure,
        "require_coverage_disclosure": True,
        "rigor_equivalence_claimed": False,
        "tokens_by_stage": table.record(),
        "benchmarks": benchmarks.record(),
        "prompt_budget": resolve_prompt_budget(mode).record(),
        "quality_at_cost": {
            "kind": quality["kind"],
            "comparisons": quality["comparisons"],
            "rigor_equivalence_claimed": False,
            "targets_invented": False,
            "disclaimer": quality["disclaimer"],
        },
        "note": "Coverage labels are not interchangeable across cost modes.",
    }


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _descriptions(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    found: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip():
            found.append(item.strip())
        elif isinstance(item, dict) and _text(item.get("description")):
            found.append(str(item["description"]))
    return found


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip() and not _secret_key(item)]


def _secret_key(value: str) -> bool:
    return value.strip().lower() in _SECRET_KEYS
