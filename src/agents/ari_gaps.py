"""ARI-03: knowledge-gap catalogue and next-action selection."""

from __future__ import annotations

from typing import Any, Literal

GapCategory = Literal[
    "missing_foundational_evidence",
    "incomplete_prior_art_coverage",
    "contradictory_results",
    "unverified_assumption",
    "missing_mathematical_derivation",
    "missing_baseline",
    "missing_evaluation_method",
    "unavailable_capability",
    "insufficient_reproducibility",
    "unresolved_failure_condition",
]

NextAction = Literal[
    "gather_more_evidence",
    "investigate_contradiction",
    "develop_method",
    "evaluate_candidate",
    "request_missing_input",
    "declare_capability_unavailable",
    "stop_insufficient_evidence",
]


def detect_knowledge_gaps(
    *,
    objective: str | None,
    plan: dict[str, Any] | None,
    evidence_bundle: dict[str, Any] | None,
    synthesis: dict[str, Any] | None,
    model_gap: dict[str, Any] | None,
    critique: dict[str, Any] | None = None,
    capability_gap: dict[str, Any] | None = None,
    evaluations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build an explicit gap catalogue from stored research state."""
    gaps: list[dict[str, Any]] = []
    coverage = (evidence_bundle or {}).get("coverage") if isinstance(evidence_bundle, dict) else {}
    uncovered = list((coverage or {}).get("uncovered_subquestions") or [])
    if uncovered:
        gaps.append(
            _gap(
                "missing_foundational_evidence",
                description="One or more planned subquestions lack linked retrieved evidence.",
                related=uncovered,
                evidence=[{"kind": "coverage", "detail": coverage}],
                why="Progress on the main objective needs evidence for each planned facet.",
                severity="high",
                unknown="Whether the corpus contains material for the uncovered subquestions.",
                next_investigation="Run additional planned queries or restate underspecified facets.",
                required="literature retrieval against an enabled corpus",
                stop="All planned subquestions have at least one linked evidence record or the budget is exhausted.",
            )
        )
    contradictions = []
    if isinstance(synthesis, dict):
        contradictions = list(synthesis.get("contradictions") or []) + list(synthesis.get("claims_conflicting") or [])
    if contradictions:
        gaps.append(
            _gap(
                "contradictory_results",
                description="Retrieved sources or assessed claims disagree.",
                related=_subquestion_ids(plan),
                evidence=[{"kind": "contradiction", "detail": item} for item in contradictions[:5]],
                why="Averaging disagreeing sources would hide an unresolved conflict.",
                severity="high",
                unknown="Which side, if either, holds under the declared scope.",
                next_investigation="Investigate the contradiction with targeted retrieval or checks.",
                required="literature or computation check that addresses both sides",
                stop="Contradiction is resolved by evidence or reported as unresolved.",
            )
        )
    if isinstance(plan, dict) and plan.get("underspecified"):
        gaps.append(
            _gap(
                "unverified_assumption",
                description="Objective or success criteria were underspecified at planning time.",
                related=_subquestion_ids(plan),
                evidence=[{"kind": "plan", "detail": plan.get("missing_information")}],
                why="Without declared criteria, evaluation readiness cannot be established.",
                severity="medium",
                unknown="The author's intended success threshold.",
                next_investigation="Request missing objective or success criteria.",
                required="user-supplied formalisation fields",
                stop="Objective and success criteria are declared or the run abstains.",
            )
        )
    if isinstance(critique, dict):
        if critique.get("missing_baselines"):
            gaps.append(
                _gap(
                    "missing_baseline",
                    description="Critique identified missing baselines.",
                    related=_subquestion_ids(plan),
                    evidence=[{"kind": "critique", "detail": critique.get("missing_baselines")}],
                    why="Improvement claims need a comparable baseline.",
                    severity="medium",
                    unknown="Baseline performance under the same scope.",
                    next_investigation="Add declared baselines or retrieve baseline methods.",
                    required="baseline candidate or literature baseline",
                    stop="A baseline is recorded or improvement is not claimed.",
                )
            )
        if critique.get("proposed_tests") and not evaluations:
            gaps.append(
                _gap(
                    "missing_evaluation_method",
                    description="Critique proposed tests that have not been executed.",
                    related=_subquestion_ids(plan),
                    evidence=[{"kind": "critique", "detail": critique.get("proposed_tests")}],
                    why="Predictions remain untested.",
                    severity="medium",
                    unknown="Outcome of the proposed tests.",
                    next_investigation="Hand eligible candidates to deterministic evaluation.",
                    required="evaluation capability for the candidate representation",
                    stop="Tests run or remain explicitly planned/not performed.",
                )
            )
    if capability_gap is not None:
        gaps.append(
            _gap(
                "unavailable_capability",
                description="A required capability is unavailable for this problem.",
                related=[],
                evidence=[{"kind": "routing", "detail": capability_gap}],
                why="Continuing would fabricate unsupported research progress.",
                severity="critical",
                unknown="Whether an installable or enableable capability can serve the request.",
                next_investigation="Declare capability unavailable and list registry matches only when real.",
                required=str((capability_gap or {}).get("activity") or "capability"),
                stop="Capability becomes available or the run terminates unsupported/blocked.",
            )
        )
    if isinstance(model_gap, dict) and model_gap.get("gap"):
        gaps.append(
            _gap(
                "incomplete_prior_art_coverage",
                description=str(model_gap.get("gap")),
                related=_subquestion_ids(plan),
                evidence=[{"kind": "model_gap", "detail": model_gap}],
                why=str(model_gap.get("why_unsolved") or "Inferred from synthesis within retrieved sources."),
                severity="medium",
                unknown="Whether material outside the searched corpus closes the gap.",
                next_investigation="Gather more evidence or develop a method addressing the gap.",
                required="literature or method-development capability",
                stop="Gap is closed by evidence or reported as unresolved within named sources.",
            )
        )
    if not gaps:
        gaps.append(
            _gap(
                "insufficient_reproducibility",
                description="No stronger gap was identified; reproducibility of any claim remains limited.",
                related=_subquestion_ids(plan),
                evidence=[],
                why="Engineering synthesis does not establish scientific closure.",
                severity="low",
                unknown="Independent verification status.",
                next_investigation="Stop with an honest incomplete report or gather more evidence.",
                required="none",
                stop="Report is written with limitations.",
            )
        )
    action = select_next_action(gaps, objective=objective, plan=plan, synthesis=synthesis)
    return {"kind": "ari_gap_catalogue", "gaps": gaps, "next_action": action}


def select_next_action(
    gaps: list[dict[str, Any]],
    *,
    objective: str | None,
    plan: dict[str, Any] | None,
    synthesis: dict[str, Any] | None,
) -> dict[str, Any]:
    """Choose a typed next action with a qualitative rationale (no invented information-gain scores)."""
    categories = {item.get("category") for item in gaps}
    if "unavailable_capability" in categories:
        return _action(
            "declare_capability_unavailable",
            rationale="A required capability is missing; fabricating progress is forbidden.",
            target_gap=_first(gaps, "unavailable_capability"),
        )
    if "contradictory_results" in categories:
        return _action(
            "investigate_contradiction",
            rationale="Disagreeing evidence must stay visible; the highest-value next step is to examine the conflict.",
            target_gap=_first(gaps, "contradictory_results"),
        )
    if "missing_foundational_evidence" in categories or "incomplete_prior_art_coverage" in categories:
        return _action(
            "gather_more_evidence",
            rationale="Coverage holes block later hypothesis and method work.",
            target_gap=_first(gaps, "missing_foundational_evidence") or _first(gaps, "incomplete_prior_art_coverage"),
        )
    if "unverified_assumption" in categories:
        return _action(
            "request_missing_input",
            rationale="Declared formalisation is incomplete for evaluation.",
            target_gap=_first(gaps, "unverified_assumption"),
        )
    if "missing_baseline" in categories or "missing_evaluation_method" in categories:
        if "missing_evaluation_method" in categories:
            return _action(
                "evaluate_candidate",
                rationale="Candidates exist as proposals; deterministic evaluation is the next justified step.",
                target_gap=_first(gaps, "missing_evaluation_method"),
            )
        return _action(
            "develop_method",
            rationale="Baselines or method structure are missing for a fair comparison.",
            target_gap=_first(gaps, "missing_baseline"),
        )
    if isinstance(synthesis, dict) and not (synthesis.get("claims_supported") or synthesis.get("established_findings")):
        return _action(
            "stop_insufficient_evidence",
            rationale="No supported findings were synthesized from retrieved material.",
            target_gap=gaps[0] if gaps else None,
        )
    return _action(
        "develop_method",
        rationale="Evidence and gaps are recorded; constructing evaluable method candidates is the next step toward the objective."
        + (f" Objective: {objective}." if objective else ""),
        target_gap=gaps[0] if gaps else None,
    )


def _gap(
    category: GapCategory,
    *,
    description: str,
    related: list[Any],
    evidence: list[dict[str, Any]],
    why: str,
    severity: str,
    unknown: str,
    next_investigation: str,
    required: str,
    stop: str,
) -> dict[str, Any]:
    return {
        "gap_id": f"gap-{category}",
        "category": category,
        "description": description,
        "related_subquestions": [item for item in related if isinstance(item, str)],
        "evidence": evidence,
        "why_it_matters": why,
        "severity": severity,
        "what_is_unknown": unknown,
        "suggested_next_investigation": next_investigation,
        "required_capability_or_input": required,
        "stopping_condition": stop,
    }


def _action(action: NextAction, *, rationale: str, target_gap: dict[str, Any] | None) -> dict[str, Any]:
    return {
        "action": action,
        "rationale": rationale,
        "information_gain": None,
        "information_gain_note": "No numerical information-gain score is claimed; rationale is qualitative.",
        "target_gap_id": None if target_gap is None else target_gap.get("gap_id"),
    }


def _first(gaps: list[dict[str, Any]], category: str) -> dict[str, Any] | None:
    return next((item for item in gaps if item.get("category") == category), None)


def _subquestion_ids(plan: dict[str, Any] | None) -> list[str]:
    if not isinstance(plan, dict):
        return []
    return [
        str(item.get("subquestion_id"))
        for item in plan.get("subquestions") or []
        if isinstance(item, dict) and item.get("subquestion_id")
    ]
