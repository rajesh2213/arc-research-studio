"""A readable report of a run's E1 decision records, for every run that ends.

It restates the records and never adds a verdict of its own. Existing research reports are left as
they are and referenced by fingerprint.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

DECISION_REPORT_KIND = "decision_report"
                                                
OUTCOME_MEANINGS = {
    "supported_within_scope": "Supported only within the stated scope by the listed checks. It does not imply truth beyond that scope, empirical validity, novelty or an established finding.",
    "refuted": "A check failed within its stated scope. It does not imply that every variant of the idea is false.",
    "promising_but_unvalidated": "Every check that ran supports it, but a required kind of evidence was not checked. It does not imply that validation would succeed.",
    "inconclusive": "The checks neither support nor refute it. It is not weak support.",
    "conflicting": "Evidence or checks disagree and the disagreement is unresolved. It does not imply that either side is right.",
    "blocked": "A required check could not run. It says nothing about the idea.",
}
MATURITY_MEANINGS = {
    "candidate": "Proposed; not checked.",
    "checked": "Passed mechanical checks within its stated scope; not validated, reproduced or established.",
}
RUN_NOTES = {
    "completed": "The run completed its bounded pass.",
    "limited": "The run stopped at a limit; the decisions cover only the evidence gathered before it stopped.",
    "failed": "The run failed; the decisions cover only the evidence gathered before the failure.",
    "rejected": "An approval was refused. Nothing refused ran, and a refusal is not evidence about any hypothesis.",
}
NON_CLAIM = "No decision in this report establishes or validates a hypothesis, and none was reached by a vote."
METHOD_OUTCOME_MEANINGS = {
    "candidate_selected": "One candidate met every predeclared criterion and beat every comparable baseline; it is the best of those tried, within scope, and not validated.",
    "tied": "Several candidates qualified and the declared measures do not separate them; none is preferred.",
    "no_candidate_met_criteria": "No candidate tried met the predeclared criteria; untried candidates may still exist.",
    "blocked": "The capability could not obtain what evaluation needs; nothing about any candidate follows.",
    "rejected": "The problem was rejected before any candidate was evaluated.",
}


def render_decision_report(
    records: dict[str, Any],
    *,
    status: str,
    lifecycle: str,
    stop_reason: str | None,
    research_report_fingerprint: str | None = None,
    method_development: dict[str, Any] | None = None,
) -> dict[str, Any]:
    decisions = [_decision(item) for item in records.get("decisions") or []]
    body: dict[str, Any] = {
        "schema_version": 1,
        "kind": DECISION_REPORT_KIND,
        "run_status": status,
        "lifecycle": lifecycle,
        "stop_reason": stop_reason,
        "run_note": RUN_NOTES.get(lifecycle, f"Lifecycle {lifecycle}."),
        "decision_status": records.get("status"),
        "decision_source": records.get("source"),
        "research_report_fingerprint": research_report_fingerprint,
        "decisions": decisions,
        "non_claim": NON_CLAIM,
        "established": False,
        "validated": False,
    }
    if records.get("status") != "decided":
        body["unavailable_reason"] = f"Decisions could not be computed ({records.get('reason')}); no decision is implied."
    # Only present when the stage ran, so reports without it keep their fingerprints.
    if method_development is not None:
        body["method_development"] = _method_section(method_development)
    body["lines"] = _lines(body)
    return {**body, "report_fingerprint": canonical_fingerprint(body)}


def _method_section(stage: dict[str, Any]) -> dict[str, Any]:
    """Restate a method-development stage: why it did or did not run, and what its record shows."""
    seeding = stage.get("seeding") or {}
    section: dict[str, Any] = {
        "status": stage.get("status"),
        "reason": stage.get("reason"),
        "capability": stage.get("capability"),
        "budget": stage.get("budget"),
        "seeds": seeding.get("seeds") or [],
        "unconverted": seeding.get("unconverted") or [],
        "needs": seeding.get("needs") or [],
        "issues": stage.get("issues") or [],
        "stage_limitations": stage.get("limitations") or [],
        "stage_fingerprint": stage.get("stage_fingerprint"),
        "outcome": None,
    }
    generation = seeding.get("generation")
    if isinstance(generation, dict):
        section["generation"] = {
            "generator": generation.get("generator"),
            "model_used": generation.get("model_used"),
            "proposals": [
                {key: item.get(key) for key in ("strategy", "kind", "derived_from", "status", "reason", "duplicate_of")}
                for item in generation.get("proposals") or []
            ],
        }
    record = stage.get("record")
    if not isinstance(record, dict):
        return section
    problem = record["problem"]
    decisions = record["decisions"]
    ledger = next(iter(decisions.values()), {}).get("ledger") or {}
    declared = set(stage.get("declared_framing") or [])
    section.update(
        {
            "framing_source": {
                key: "declared by the problem's author" if key in declared else "capability default (proposed, not declared)"
                for key in ("success_criteria", "primary", "tie_breaks", "baselines")
            },
            "outcome": record["outcome"],
            "outcome_meaning": METHOD_OUTCOME_MEANINGS.get(record["outcome"], ""),
            "stop_reason": record["stop_reason"],
            "problem_id": problem["problem_id"],
            "problem_fingerprint": record["problem_fingerprint"],
            "objective": problem["objective"],
            "scope": problem["scope"],
            "criteria": problem["success_criteria"],
            "primary": problem["primary"],
            "tie_breaks": problem["tie_breaks"],
            "resolution": problem["resolution"],
            "selection": record["selection"],
            "candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "role": item["role"],
                    "origin": item["origin"],
                    "source": item.get("source"),
                    "parent_id": item["parent_id"],
                    "diagnosis_id": item["diagnosis_id"],
                    "depth": item["depth"],
                    "status": item["status"],
                    "issues": item["issues"],
                    "decision": (decisions.get(item["candidate_id"]) or {}).get("outcome"),
                    "measures": (record["evaluations"].get(item["candidate_id"]) or {}).get("measures"),
                }
                for item in record["candidates"]
            ],
            "comparisons": record["comparisons"],
            "failures": {cid: item["failures"] for cid, item in record["evaluations"].items() if item.get("failures")},
            "revisions": record["diagnoses"],
            "uncertainty": sorted({text for item in decisions.values() for text in item.get("uncertainty") or []}),
            "reviewers": [
                {"reviewer_id": entry["reviewer_id"], "independence": entry["independence"], "dependencies": entry["dependencies"]}
                for entry in ledger.get("entries") or []
            ],
            "generator_dependencies": ledger.get("generator") or [],
            "problem_issues": record["problem_issues"],
            "budget_used": record["budget_used"],
            "notes": record["notes"],
            "limitations": record["limitations"],
            "non_claims": record["non_claims"],
            "record_fingerprint": record["record_fingerprint"],
            "experiment_executed": False,
            "established": False,
        }
    )
    return section


def _decision(record: dict[str, Any]) -> dict[str, Any]:
    subject = record["subject"]
    return {
        "subject_id": subject["subject_id"],
        "subject_kind": subject["kind"],
        "statement": subject["statement"],
        "scope": subject["scope"],
        "required_evidence": subject["required_evidence"],
        "outcome": record["outcome"],
        "outcome_meaning": OUTCOME_MEANINGS[record["outcome"]],
        "rationale": record["rationale"],
        "deciding_checks": record["deciding_checks"],
        "checks": [_check(check) for check in record["checks"]],
        "scope_covers_subject": record["scope_covers_subject"],
        "not_assessed": record["not_assessed"],
        "uncertainty": record["uncertainty"],
        "limitations": record["limitations"],
        "open_objections": record["open_objections"],
        "disagreements": record["disagreements"],
        "separating_investigations": record["separating_investigations"],
        "investigation_note": record["investigation_note"],
        "maturity": record["maturity"],
        "maturity_meaning": MATURITY_MEANINGS.get(record["maturity"], "Not applicable to a question."),
        "independent_support": record["independent_support"],
        "reviewers": {entry["reviewer_id"]: entry["independence"] for entry in record["ledger"]["entries"]},
        "record_fingerprint": canonical_fingerprint(record),
    }


def _check(check: dict[str, Any]) -> dict[str, Any]:
    return {
        "check_id": check["check_id"],
        "purpose": check["purpose"],
        "status": check["status"],
        "evidence_kind": check["evidence_kind"],
        "category": check["category"],
        "scope": check["scope"]["description"],
        "covers_subject": check["scope"]["covers_subject"],
        "abstention_reasons": check["abstention_reasons"],
        "findings": check["findings"],
        "counterexamples": check["counterexamples"],
        "evidence": [
            {"reference": item["reference"], "role": item["role"], "source": item["source"], "verified": bool(item["verified_by"]) or check["category"] != "model"}
            for item in check["evidence"]
        ],
    }


def _lines(body: dict[str, Any]) -> list[str]:
    lines = [f"Run {body['run_status']} (lifecycle {body['lifecycle']}). {body['run_note']}"]
    if body.get("unavailable_reason"):
        lines.append(body["unavailable_reason"])
    for item in body["decisions"]:
        lines.append(f"{item['subject_id']}: {item['outcome']}. {item['outcome_meaning']}")
        lines += [f"  Rationale: {text}" for text in item["rationale"]]
        for check in item["checks"]:
            scope = "full scope" if check["covers_subject"] else "partial scope"
            reasons = f" [{', '.join(check['abstention_reasons'])}]" if check["abstention_reasons"] else ""
            lines.append(f"  Check {check['check_id']}: {check['status']}{reasons} ({check['evidence_kind']}, {check['category']}, {scope}).")
        if item["not_assessed"]:
            lines.append(f"  Not assessed: {', '.join(item['not_assessed'])}.")
        lines += [f"  Open objection ({entry['severity']}): {entry['statement']}" for entry in item["open_objections"]]
        lines += [f"  Proposed investigation (not run): {entry['investigation']}" for entry in item["separating_investigations"]]
        if item["investigation_note"]:
            lines.append(f"  {item['investigation_note']}")
        lines += [f"  Uncertainty: {text}" for text in item["uncertainty"]]
        lines += [f"  Limitation: {text}" for text in item["limitations"]]
        if item["maturity"]:
            lines.append(f"  Maturity: {item['maturity']}. {item['maturity_meaning']}")
    if "method_development" in body:
        lines += _method_lines(body["method_development"])
    lines.append(body["non_claim"])
    return lines


def _method_lines(section: dict[str, Any]) -> list[str]:
    lines = []
    if section["outcome"] is None:
        lines.append(f"Method development: {section['status']} ({section['reason']}); no candidate was evaluated.")
    else:
        lines.append(f"Method development: {section['outcome']}. {section['outcome_meaning']}")
        lines += [f"  Selection: {text}" for text in section["selection"]["basis"]]
        lines += [f"  Criterion: {item['measure']} {item['comparator']} {item['threshold']}" for item in section["criteria"]]
        lines += [f"  Framing {key}: {source}." for key, source in section["framing_source"].items()]
        for item in section["candidates"]:
            lineage = f" from {item['parent_id']} via {item['diagnosis_id']}" if item["parent_id"] else ""
            source = f" ({item['source']['kind']} {item['source']['reference']})" if item["source"] else ""
            decision = f", decision {item['decision']}" if item["decision"] else ""
            lines.append(f"  Candidate {item['candidate_id']}: {item['role']}, {item['origin']}{source}{lineage}, {item['status']}{decision}.")
            lines += [f"    Issue: {text}" for text in item["issues"]]
        for item in section["comparisons"]:
            lines.append(
                f"  Compared {item['candidate_id']} with baseline {item['baseline_id']} on {item['measure']}: {item['outcome']}."
            )
        lines += [f"  Failures of {cid} ({len(items)}): {items[0]}" for cid, items in section["failures"].items()]
        lines += [f"  Revision {item['diagnosis_id']} of {item['candidate_id']}: {item['weakness']}" for item in section["revisions"]]
        lines += [f"  Problem issue: {text}" for text in section["problem_issues"]]
        lines += [f"  Reviewer {item['reviewer_id']}: {item['independence']}." for item in section["reviewers"]]
        lines += [f"  Uncertainty: {text}" for text in section["uncertainty"]]
        lines += [f"  Limitation: {text}" for text in section["limitations"]]
        lines += [f"  Non-claim: {text}" for text in section["non_claims"]]
    if "generation" in section:
        generation = section["generation"]
        lines.append(f"  Generator {generation['generator']} (model used: {'yes' if generation['model_used'] else 'no'}):")
        for item in generation["proposals"]:
            origin = f", from {item['derived_from']}" if item["derived_from"] else ""
            reason = f": {item['reason']}" if item["reason"] else ""
            lines.append(f"    {item['strategy']} ({item['kind']}{origin}) {item['status']}{reason}")
    lines += [f"  Not converted: {item['source']}: {item['reason']}" for item in section["unconverted"]]
    lines += [f"  Needed for broader coverage: {text}" for text in section["needs"]]
    lines += [f"  Problem issue: {text}" for text in section["issues"]]
    lines += [f"  Stage limitation: {text}" for text in section["stage_limitations"]]
    return lines
