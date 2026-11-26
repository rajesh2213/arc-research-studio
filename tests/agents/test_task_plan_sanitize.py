"""Task-plan sanitization keeps echo fields honest and drops invented ids."""

from __future__ import annotations

from agents.research_task_planner import (
    GAP_ID,
    HYPOTHESIS_ID,
    PLAN_INVALID,
    PlanningLimits,
    sanitize_task_plan_payload,
    soften_task_plan_coverage,
    validate_research_task_plan,
)


def _raw_plan(**overrides):
    base = {
        "question": "WRONG paraphrased question",
        "objectives": ["Resolve open PEFT comparisons."],
        "subquestions": ["How do LoRA adapters allocate ranks?", "What memory claim remains untested?"],
        "tasks": [
            {
                "task_id": "Task_Retrieve_LoRA",
                "task_type": "retrieve_evidence",
                "description": "Retrieve DoRA memory passages.",
                "purpose": "Fill the gap.",
                "dependencies": [],
                "required_inputs": ["question"],
                "expected_outputs": ["passages"],
                "completion_criteria": "Passages recorded.",
                "required_evidence": ["a passage"],
                "status": "pending",
                "evidence_references": ["lora_2021", "Invented Paper"],
                "claim_ids": ["claim-001", "claim-999"],
                "gap_id": "gap-999",
                "hypothesis_id": "hypothesis-999",
                "assumptions": ["Corpus covers PEFT."],
                "executed": False,
            },
            {
                "task_id": "step-gap",
                "task_type": "investigate_gap",
                "description": "Investigate the gap.",
                "purpose": "Clarify missing comparison.",
                "dependencies": ["step-task-retrieve-lora"],
                "required_inputs": ["gap"],
                "expected_outputs": ["gap notes"],
                "completion_criteria": "Gap scoped.",
                "required_evidence": ["gap evidence"],
                "status": "pending",
                "evidence_references": ["lora_2021"],
                "claim_ids": [],
                "gap_id": None,
                "hypothesis_id": None,
                "assumptions": ["Gap is real."],
                "executed": False,
            },
            {
                "task_id": "step-experiment",
                "task_type": "plan_experiment",
                "description": "Plan a comparison.",
                "purpose": "Record experiment without running it.",
                "dependencies": ["step-gap"],
                "required_inputs": ["hypothesis"],
                "expected_outputs": ["spec"],
                "completion_criteria": "Spec recorded.",
                "required_evidence": ["hypothesis refs"],
                "status": "pending",
                "evidence_references": ["lora_2021"],
                "claim_ids": [],
                "gap_id": None,
                "hypothesis_id": None,
                "assumptions": ["Hypothesis is proposed only."],
                "executed": False,
            },
        ],
        "assumptions": ["Retrieved ids identify methods."],
        "unresolved_questions": [],
        "coverage": "partial",
        "planning_status": "validated",
        "limitation": None,
    }
    base.update(overrides)
    return base


def test_sanitize_coerces_question_ids_and_task_ids() -> None:
    question = "Compare LoRA and DoRA from primary papers."
    sanitized = sanitize_task_plan_payload(
        _raw_plan(),
        question=question,
        citeable_ids={"lora_2021"},
        claim_status={"claim-001": "insufficient"},
    )
    assert sanitized["question"] == question
    retrieve = next(task for task in sanitized["tasks"] if task["task_type"] == "retrieve_evidence")
    assert retrieve["task_id"] == "step-task-retrieve-lora"
    assert retrieve["evidence_references"] == ["lora_2021"]
    assert retrieve["claim_ids"] == ["claim-001"]
    assert retrieve["gap_id"] is None
    assert retrieve["hypothesis_id"] is None
    gap = next(task for task in sanitized["tasks"] if task["task_type"] == "investigate_gap")
    assert gap["gap_id"] == GAP_ID
    experiment = next(task for task in sanitized["tasks"] if task["task_type"] == "plan_experiment")
    assert experiment["hypothesis_id"] == HYPOTHESIS_ID
    assert sanitized["limitation"]
    assert sanitized["unresolved_questions"]


def test_soften_complete_coverage_then_validate() -> None:
    question = "Compare LoRA and DoRA from primary papers."
    sanitized = sanitize_task_plan_payload(
        _raw_plan(coverage="complete", limitation="should be cleared", unresolved_questions=[]),
        question=question,
        citeable_ids={"lora_2021"},
        claim_status={"claim-001": "insufficient", "claim-002": "contested"},
    )
    assert sanitized["coverage"] == "complete"
    assert sanitized["limitation"] is None
    softened = soften_task_plan_coverage(sanitized)
    plan = validate_research_task_plan(
        softened,
        question=question,
        cited_ids={"lora_2021"},
        claim_status={"claim-001": "insufficient", "claim-002": "contested"},
        has_gap=True,
        has_hypothesis=True,
        limits=PlanningLimits(),
    )
    assert plan.coverage == "partial"
    assert plan.limitation
    try:
        validate_research_task_plan(
            sanitized,
            question=question,
            cited_ids={"lora_2021"},
            claim_status={"claim-001": "insufficient", "claim-002": "contested"},
            has_gap=True,
            has_hypothesis=True,
            limits=PlanningLimits(),
        )
        raised = False
    except ValueError as exc:
        raised = exc.args[0] == PLAN_INVALID
    assert raised
