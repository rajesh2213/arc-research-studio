"""ARI-01: structured research decomposition and adaptive plan revision.

Builds a machine-readable plan from the schema-validated ``ResearchPlan`` plus
WF-01 formalisation. Revisions append to history; the original plan is kept.
"""

from __future__ import annotations

from typing import Any, Literal

from science.independent_validation import canonical_fingerprint

PlanNeed = Literal["literature", "computation", "proof", "method", "clarification"]


def build_ari_plan(
    plan: dict[str, Any],
    *,
    question: str,
    formalisation: dict[str, Any] | None = None,
    version: int = 1,
    revision_reason: str | None = None,
    parent_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Enrich a planner output into an ARI research plan record."""
    formalisation = formalisation if isinstance(formalisation, dict) else {}
    subquestions = [str(item).strip() for item in plan.get("subquestions") or [] if str(item).strip()]
    queries = [str(item).strip() for item in plan.get("search_queries") or [] if str(item).strip()]
    required = [str(item).strip() for item in plan.get("required_evidence") or [] if str(item).strip()]
    assumptions = _strings(formalisation.get("assumptions")) or _strings(plan.get("assumptions"))
    constraints = _strings(formalisation.get("constraints")) or _strings(plan.get("constraints"))
    criteria = formalisation.get("success_criteria") if isinstance(formalisation.get("success_criteria"), list) else []
    objective = _text(formalisation.get("objective")) or _text(plan.get("objective")) or question
    scope = _text(formalisation.get("scope")) or _text(plan.get("scope"))
    underspecified = not _text(formalisation.get("objective")) or not criteria
    items = []
    for index, text in enumerate(subquestions):
        need = _infer_need(text)
        items.append(
            {
                "subquestion_id": f"sq-{index + 1:03d}",
                "text": text,
                "priority": index + 1,
                "depends_on": [f"sq-{index:03d}"] if index > 0 else [],
                "requires": need,
                "search_queries": [queries[index]] if index < len(queries) else list(queries[:1]),
                "required_evidence": [required[index]] if index < len(required) else list(required[:1]),
                "failure_conditions": [
                    f"No evidence addresses: {text}",
                    "Declared constraints cannot be satisfied with available capabilities.",
                ],
                "status": "planned",
            }
        )
    body: dict[str, Any] = {
        "kind": "ari_research_plan",
        "version": version,
        "question": question,
        "objective": objective,
        "scope": scope,
        "domain": _text(formalisation.get("domain")),
        "assumptions": assumptions,
        "constraints": constraints,
        "success_criteria": [item for item in criteria if isinstance(item, dict)],
        "background_knowledge": required[:],
        "subquestions": items,
        "search_queries": queries,
        "required_evidence": required,
        "candidate_approaches": [
            "literature synthesis of retrieved sources",
            "method development when a domain capability is selected",
        ],
        "evaluation_criteria": [item.get("measure") for item in criteria if isinstance(item, dict) and item.get("measure")]
        or ["evidence coverage of each subquestion", "contradiction preservation"],
        "potential_failure_conditions": [
            "Insufficient retrieved evidence",
            "Contradictory sources without resolution",
            "Required capability unavailable",
        ],
        "uncertainty": (
            ["Objective or success criteria were underspecified; plan facets stay clarifying."]
            if underspecified
            else []
        ),
        "missing_information": (
            ["Declared objective or success criteria"]
            if underspecified
            else []
        ),
        "underspecified": underspecified,
        "revision_reason": revision_reason,
        "parent_fingerprint": parent_fingerprint,
        "planner_output": {
            "subquestions": subquestions,
            "search_queries": queries,
            "required_evidence": required,
        },
    }
    body["plan_fingerprint"] = canonical_fingerprint({key: value for key, value in body.items() if key != "plan_fingerprint"})
    return body


def revise_ari_plan(
    current: dict[str, Any],
    *,
    reason: str,
    extra_queries: list[str] | None = None,
    extra_evidence: list[str] | None = None,
    history: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Append a revision. The prior plan remains in history; it is not overwritten in place."""
    history = list(history or [])
    prior = dict(current)
    history.append(
        {
            "version": prior.get("version"),
            "plan_fingerprint": prior.get("plan_fingerprint"),
            "revision_reason": prior.get("revision_reason"),
            "snapshot": prior,
        }
    )
    planner = dict(prior.get("planner_output") or {})
    queries = list(planner.get("search_queries") or prior.get("search_queries") or [])
    required = list(planner.get("required_evidence") or prior.get("required_evidence") or [])
    for item in extra_queries or []:
        if item and item not in queries:
            queries.append(item)
    for item in extra_evidence or []:
        if item and item not in required:
            required.append(item)
    planner["search_queries"] = queries
    planner["required_evidence"] = required
    revised = build_ari_plan(
        planner,
        question=str(prior.get("question") or ""),
        formalisation={
            "objective": prior.get("objective"),
            "scope": prior.get("scope"),
            "domain": prior.get("domain"),
            "assumptions": prior.get("assumptions") or [],
            "constraints": prior.get("constraints") or [],
            "success_criteria": prior.get("success_criteria") or [],
        },
        version=int(prior.get("version") or 1) + 1,
        revision_reason=reason,
        parent_fingerprint=str(prior.get("plan_fingerprint") or "") or None,
    )
    return revised, history


def constraints_preserved(plan: dict[str, Any], formalisation: dict[str, Any] | None) -> bool:
    """True when every declared constraint still appears on the plan."""
    if not isinstance(formalisation, dict):
        return True
    declared = _strings(formalisation.get("constraints"))
    held = _strings(plan.get("constraints"))
    return all(item in held for item in declared)


def _infer_need(text: str) -> list[PlanNeed]:
    lowered = text.lower()
    needs: list[PlanNeed] = ["literature"]
    if any(token in lowered for token in ("compute", "simulate", "algorithm", "runtime", "complexity")):
        needs.append("computation")
    if any(token in lowered for token in ("proof", "derive", "theorem", "bound")):
        needs.append("proof")
    if any(token in lowered for token in ("method", "approach", "heuristic", "optimizer")):
        needs.append("method")
    return needs


def _text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    return text or None


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if isinstance(item, str) and item.strip()]
