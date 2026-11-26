"""Validate a task plan and attach a non-executed experiment spec.

The checks use ids already present in the graph state. They do not run
retrieval, code, or an experiment, and they do not treat a hypothesis as fact.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from agents.experiment_planner import plan_experiment
from agents.method_proposal import names_retrieval_mode
from agents.research_schemas import Hypothesis, ResearchTask, ResearchTaskPlan

PLANNING_FAILED = "Research task planning failed"
PLAN_INVALID = "Research task plan is invalid"
UNKNOWN_DEPENDENCY = "Unknown task dependency"
DEPENDENCY_CYCLE = "Task dependency cycle"
PLANNING_LIMIT = "Planning limit exceeded"
UNSUPPORTED_REFERENCE = "Unsupported evidence reference"

GAP_ID = "gap-001"
HYPOTHESIS_ID = "hypothesis-001"
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_OPEN_CLAIM = frozenset({"contested", "unresolved", "insufficient"})
_SPEC_WITHHELD = (
    "The only registered experiment compares retrieval modes, and the proposed method names none, "
    "so no experiment is attached."
)


class PlanningLimits(BaseModel):
    """Caps for one planning pass. These are not a refinement budget."""

    model_config = ConfigDict(extra="forbid")

    max_subquestions: int = 6
    max_tasks: int = 8
    max_dependency_depth: int = 4
    # Real providers often need a second pass after schema/semantic feedback.
    max_attempts: int = 3

    @field_validator("max_subquestions", "max_tasks", "max_dependency_depth", "max_attempts")
    @classmethod
    def _positive(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("planning limit is invalid")
        return value


def partial_task_plan(question: str, reference: str) -> ResearchTaskPlan:
    """A partial plan for scripted graph runs. It does not execute its tasks."""
    return ResearchTaskPlan(
        question=question,
        objectives=["Resolve the question using only the evidence retrieved in this run."],
        subquestions=[
            "What does the retrieved evidence state about the method?",
            "Which comparison is still missing from that evidence?",
        ],
        tasks=[
            _task(
                "step-retrieve",
                "retrieve_evidence",
                "Retrieve passages that address the missing comparison.",
                "Fill the evidence hole named by the gap.",
                [],
                reference,
            ),
            _task(
                "step-verify",
                "verify_claim",
                "Check whether the first derived claim is only a quotation.",
                "Keep quotation separate from entailment.",
                ["step-retrieve"],
                reference,
                claim_ids=["claim-001"],
            ),
            _task(
                "step-gap",
                "investigate_gap",
                "Investigate the inferred gap.",
                "Turn the gap into a concrete missing comparison.",
                ["step-retrieve"],
                reference,
                gap_id=GAP_ID,
            ),
            _task(
                "step-experiment",
                "plan_experiment",
                "Plan a comparison for the proposed hypothesis.",
                "Record an experiment plan without running it.",
                ["step-gap"],
                reference,
                hypothesis_id=HYPOTHESIS_ID,
            ),
        ],
        assumptions=["The retrieved description identifies the method."],
        unresolved_questions=["The missing comparison has not been retrieved."],
        coverage="partial",
        planning_status="validated",
        limitation="This plan does not assign a task to every derived claim.",
    )


def sanitize_task_plan_payload(
    raw: Any,
    *,
    question: str,
    citeable_ids: set[str],
    claim_status: dict[str, str],
) -> dict[str, Any]:
    """Normalize echo fields and drop invented ids before validation.

    Does not invent tasks or rewrite coverage. Unknown claim/evidence ids are
    dropped (same spirit as synthesis citeable filtering). Typed gap/hypothesis
    ids are forced to the single canonical ids the graph already established.
    """
    if isinstance(raw, ResearchTaskPlan):
        payload = raw.model_dump()
    elif isinstance(raw, dict):
        payload = dict(raw)
    else:
        raise ValueError(PLANNING_FAILED)
    payload["question"] = question
    tasks = payload.get("tasks")
    if not isinstance(tasks, list):
        return payload
    cleaned: list[dict[str, Any]] = []
    for task in tasks:
        if not isinstance(task, dict):
            continue
        row = dict(task)
        task_id = row.get("task_id")
        if isinstance(task_id, str) and task_id.strip():
            normalized = re.sub(r"[^a-z0-9]+", "-", task_id.strip().lower()).strip("-")
            if normalized and not normalized.startswith("step-"):
                normalized = f"step-{normalized.removeprefix('step').strip('-')}"
            if _TASK_ID.fullmatch(normalized):
                row["task_id"] = normalized
        refs = row.get("evidence_references")
        if isinstance(refs, list):
            row["evidence_references"] = [
                item.strip()
                for item in refs
                if isinstance(item, str) and item.strip() and item.strip() in citeable_ids
            ]
        claim_ids = row.get("claim_ids")
        if isinstance(claim_ids, list):
            row["claim_ids"] = [
                item.strip()
                for item in claim_ids
                if isinstance(item, str) and item.strip() and item.strip() in claim_status
            ]
        task_type = row.get("task_type")
        if task_type == "investigate_gap":
            row["gap_id"] = GAP_ID
        else:
            row["gap_id"] = None
        if task_type == "plan_experiment":
            row["hypothesis_id"] = HYPOTHESIS_ID
        else:
            row["hypothesis_id"] = None
        if row.get("executed") is not False:
            row["executed"] = False
        status = row.get("status")
        if status not in {"pending", "blocked", "ready"}:
            row["status"] = "pending"
        cleaned.append(row)
    payload["tasks"] = cleaned
    if payload.get("planning_status") != "validated":
        payload["planning_status"] = "validated"
    if payload.get("coverage") == "complete":
        payload["limitation"] = None
    elif payload.get("coverage") == "partial":
        _ensure_partial_markers(payload)
    return payload


def soften_task_plan_coverage(payload: dict[str, Any]) -> dict[str, Any]:
    """Downgrade an over-claimed complete plan to an honest partial plan."""
    out = dict(payload)
    out["coverage"] = "partial"
    _ensure_partial_markers(out)
    return out


def _ensure_partial_markers(payload: dict[str, Any]) -> None:
    if not isinstance(payload.get("limitation"), str) or not str(payload.get("limitation")).strip():
        payload["limitation"] = "This plan does not resolve every open claim, gap, or hypothesis."
    unresolved = payload.get("unresolved_questions")
    if not isinstance(unresolved, list) or not any(
        isinstance(item, str) and item.strip() for item in unresolved
    ):
        payload["unresolved_questions"] = [
            "Open claims, gaps, or experiment planning remain after this planning pass."
        ]


def validate_research_task_plan(
    raw: Any,
    *,
    question: str,
    cited_ids: set[str],
    claim_status: dict[str, str],
    has_gap: bool,
    has_hypothesis: bool,
    limits: PlanningLimits,
) -> ResearchTaskPlan:
    """Reject unknown ids, bad dependencies, cycles, and over-limit plans.

    A rejected plan is not rewritten into a successful one.
    """
    if not isinstance(limits, PlanningLimits):
        raise ValueError(PLAN_INVALID)
    try:
        plan = raw if isinstance(raw, ResearchTaskPlan) else ResearchTaskPlan.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(PLANNING_FAILED) from exc
    if plan.question != question:
        raise ValueError(PLAN_INVALID)
    if any(task.status in {"completed", "failed"} for task in plan.tasks):
        raise ValueError(PLAN_INVALID)
    if len(plan.subquestions) > limits.max_subquestions or len(plan.tasks) > limits.max_tasks:
        raise ValueError(PLANNING_LIMIT)
    _dependencies(plan.tasks, limits.max_dependency_depth)
    _references(plan, cited_ids, claim_status, has_gap, has_hypothesis)
    _coverage(plan, claim_status, has_gap, has_hypothesis)
    return plan


def finalize_task_plan(
    plan: ResearchTaskPlan,
    *,
    claims: list[dict[str, Any]],
    hypothesis: Hypothesis | None,
) -> dict[str, Any]:
    """Copy the plan into a result dict and attach a non-executed spec when needed."""
    stored = plan.model_dump()
    stored["experiment_executed"] = False
    stored["hypotheses_established"] = False
    stored["known_evidence"] = [
        {
            "claim_id": claim.get("claim_id"),
            "text": claim.get("text"),
            "support_status": claim.get("support_status"),
            "kind": "observed_evidence",
        }
        for claim in claims
        if isinstance(claim, dict) and claim.get("support_status") == "supported"
    ]
    needs_spec = any(task.task_type == "plan_experiment" for task in plan.tasks)
    if needs_spec and hypothesis is None:
        raise ValueError(PLAN_INVALID)
    applies = needs_spec and names_retrieval_mode(hypothesis.proposed_method)
    spec = plan_experiment(hypothesis).model_dump() if applies else None
    for task in stored["tasks"]:
        task["executed"] = False
        if task["task_type"] == "plan_experiment":
            task["experiment_spec"] = spec
            if spec is None:
                task["experiment_spec_withheld"] = _SPEC_WITHHELD
    if plan.coverage == "partial":
        tasked = {claim_id for task in plan.tasks for claim_id in task.claim_ids}
        extra = [
            f"{claim.get('claim_id')} ({claim.get('support_status')}) has no task in this plan."
            for claim in claims
            if isinstance(claim, dict)
            and claim.get("support_status") in _OPEN_CLAIM
            and claim.get("claim_id") not in tasked
        ]
        stored["unresolved_questions"] = list(stored["unresolved_questions"]) + [
            line for line in extra if line not in stored["unresolved_questions"]
        ]
    return stored


def _task(
    task_id: str,
    task_type: str,
    description: str,
    purpose: str,
    dependencies: list[str],
    reference: str,
    *,
    claim_ids: list[str] | None = None,
    gap_id: str | None = None,
    hypothesis_id: str | None = None,
) -> ResearchTask:
    return ResearchTask(
        task_id=task_id,
        task_type=task_type,  # type: ignore[arg-type]
        description=description,
        purpose=purpose,
        dependencies=dependencies,
        required_inputs=["research question", "retrieved evidence"],
        expected_outputs=["a recorded task result"],
        completion_criteria="The task is recorded with its evidence references and is not executed.",
        required_evidence=["A retrieved passage that bears on the task."],
        status="pending",
        evidence_references=[reference],
        claim_ids=[] if claim_ids is None else claim_ids,
        gap_id=gap_id,
        hypothesis_id=hypothesis_id,
        assumptions=["The cited id was retrieved in this run."],
        executed=False,
    )


def _dependencies(tasks: list[ResearchTask], max_depth: int) -> None:
    by_id: dict[str, ResearchTask] = {}
    for task in tasks:
        if _TASK_ID.fullmatch(task.task_id) is None or task.task_id in by_id:
            raise ValueError(PLAN_INVALID)
        if task.dependencies and task.status == "ready":
            raise ValueError(PLAN_INVALID)
        by_id[task.task_id] = task
    depths: dict[str, int] = {}

    def depth(task_id: str, visiting: set[str]) -> int:
        if task_id not in by_id:
            raise ValueError(UNKNOWN_DEPENDENCY)
        if task_id in depths:
            return depths[task_id]
        if task_id in visiting:
            raise ValueError(DEPENDENCY_CYCLE)
        visiting.add(task_id)
        level = 1
        for dependency in by_id[task_id].dependencies:
            level = max(level, 1 + depth(dependency, visiting))
        visiting.remove(task_id)
        if level > max_depth:
            raise ValueError(PLANNING_LIMIT)
        depths[task_id] = level
        return level

    for task_id in by_id:
        depth(task_id, set())


def _references(
    plan: ResearchTaskPlan,
    cited_ids: set[str],
    claim_status: dict[str, str],
    has_gap: bool,
    has_hypothesis: bool,
) -> None:
    for task in plan.tasks:
        if any(reference not in cited_ids for reference in task.evidence_references):
            raise ValueError(UNSUPPORTED_REFERENCE)
        if any(claim_id not in claim_status for claim_id in task.claim_ids):
            raise ValueError(PLAN_INVALID)
        if task.task_type == "verify_claim" and not task.claim_ids:
            raise ValueError(PLAN_INVALID)
        if task.task_type == "investigate_contradiction":
            if not task.claim_ids:
                raise ValueError(PLAN_INVALID)
            if any(claim_status[claim_id] not in {"contested", "unresolved"} for claim_id in task.claim_ids):
                raise ValueError(PLAN_INVALID)
        if task.task_type == "investigate_gap":
            if task.gap_id != GAP_ID or not has_gap:
                raise ValueError(PLAN_INVALID)
        if task.task_type == "plan_experiment":
            if task.hypothesis_id != HYPOTHESIS_ID or not has_hypothesis:
                raise ValueError(PLAN_INVALID)
        if task.gap_id not in (None, GAP_ID) or (task.gap_id == GAP_ID and not has_gap):
            raise ValueError(PLAN_INVALID)
        if task.hypothesis_id not in (None, HYPOTHESIS_ID) or (
            task.hypothesis_id == HYPOTHESIS_ID and not has_hypothesis
        ):
            raise ValueError(PLAN_INVALID)


def _coverage(
    plan: ResearchTaskPlan,
    claim_status: dict[str, str],
    has_gap: bool,
    has_hypothesis: bool,
) -> None:
    tasked = {claim_id for task in plan.tasks for claim_id in task.claim_ids}
    gap_task = any(task.task_type == "investigate_gap" for task in plan.tasks)
    experiment_task = any(task.task_type == "plan_experiment" for task in plan.tasks)
    if plan.coverage == "complete":
        if plan.limitation is not None:
            raise ValueError(PLAN_INVALID)
        if has_gap and not gap_task:
            raise ValueError(PLAN_INVALID)
        if has_hypothesis and not experiment_task:
            raise ValueError(PLAN_INVALID)
        for claim_id, status in claim_status.items():
            if status in _OPEN_CLAIM and claim_id not in tasked:
                raise ValueError(PLAN_INVALID)
            if status == "contested" and not any(
                task.task_type == "investigate_contradiction" and claim_id in task.claim_ids
                for task in plan.tasks
            ):
                raise ValueError(PLAN_INVALID)
        return
    if plan.limitation is None or not plan.unresolved_questions:
        raise ValueError(PLAN_INVALID)
