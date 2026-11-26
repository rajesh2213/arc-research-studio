"""Task-plan validation and graph integration. Fixtures are not findings."""

from __future__ import annotations

import pytest

from agents.research_schemas import ResearchTask, ResearchTaskPlan, SynthesisResult
from agents.research_task_planner import (
    DEPENDENCY_CYCLE,
    PLAN_INVALID,
    PLANNING_FAILED,
    PLANNING_LIMIT,
    UNKNOWN_DEPENDENCY,
    UNSUPPORTED_REFERENCE,
    PlanningLimits,
    partial_task_plan,
    validate_research_task_plan,
)
from tests.agents.test_research_graph import (
    _PLAN,
    _QUESTION,
    _graph,
    _miss,
    _ok,
    _research_plan,
    _research_tail,
    RecordingExecutor,
    SequenceExecutor,
    _matching_retrieval,
)


def _limits(**overrides: int) -> PlanningLimits:
    payload = {
        "max_subquestions": 6,
        "max_tasks": 8,
        "max_dependency_depth": 4,
        "max_attempts": 1,
    }
    payload.update(overrides)
    return PlanningLimits.model_validate(payload)


def _context(**overrides: object) -> dict[str, object]:
    context: dict[str, object] = {
        "question": _QUESTION,
        "cited_ids": {"lora_2021_chunk_001"},
        "claim_status": {"claim-001": "supported", "claim-002": "insufficient"},
        "has_gap": True,
        "has_hypothesis": True,
        "limits": _limits(),
    }
    context.update(overrides)
    return context


def _validate(plan: ResearchTaskPlan, **overrides: object) -> ResearchTaskPlan:
    context = _context(**overrides)
    return validate_research_task_plan(plan, **context)  # type: ignore[arg-type]


def _chunks() -> list[dict[str, str]]:
    return [
        {
            "paper_id": "lora_2021",
            "chunk_id": "lora_2021_chunk_001",
            "text": "LoRA reduces trainable parameters.",
        },
        {
            "paper_id": "qlora_2023",
            "chunk_id": "qlora_2023_chunk_001",
            "text": "LoRA does not reduce trainable parameters.",
        },
    ]


def test_graph_exposes_a_validated_partial_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            SynthesisResult(
                methods=["Low-rank adaptation"],
                agreements=["LoRA reduces trainable parameters"],
                contradictions=[],
                limitations=[],
                evidence_references=["lora_2021_chunk_001"],
            ),
            *_research_tail("lora_2021_chunk_001"),
        ],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )

    result = graph.invoke({"question": _QUESTION})

    plan = result["research_task_plan"]
    assert result["error"] is None
    assert result["status"] == "completed"
    assert result["planning_status"] == "validated"
    assert plan["question"] == _QUESTION
    assert plan["coverage"] == "partial"
    assert plan["experiment_executed"] is False
    assert plan["hypotheses_established"] is False
    assert len(plan["subquestions"]) >= 2
    assert [task["task_id"] for task in plan["tasks"]] == [
        "step-retrieve",
        "step-verify",
        "step-gap",
        "step-experiment",
    ]
    assert plan["tasks"][3]["dependencies"] == ["step-gap"]
    assert plan["tasks"][3]["executed"] is False
    assert plan["tasks"][3]["experiment_spec"] is None
    assert "no experiment is attached" in plan["tasks"][3]["experiment_spec_withheld"]
    assert "lora_2021_chunk_001" in plan["tasks"][0]["evidence_references"]
    assert "claim-001" in plan["tasks"][1]["claim_ids"]
    assert plan["known_evidence"][0]["kind"] == "observed_evidence"
    assert plan["known_evidence"][0]["claim_id"] == "claim-001"
    assert any("claim-002 (insufficient)" in line for line in plan["unresolved_questions"])
    assert result["hypotheses"][0]["established"] is False
    assert result["hypotheses"][0]["record"]["hypothesis"] not in str(plan["known_evidence"])


def test_broad_question_plans_each_justified_task_type(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = SynthesisResult(
        methods=["LoRA reduces trainable parameters."],
        agreements=[],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001"],
    )
    gap, hypothesis, critique, _default = _research_tail("lora_2021_chunk_001")
    plan = ResearchTaskPlan(
        question=_QUESTION,
        objectives=["Compare the two retrieved statements about trainable parameters."],
        subquestions=[
            "What does the first passage state?",
            "What does the second passage state?",
            "Which comparison is still missing?",
        ],
        tasks=[
            *_broad_tasks(),
        ],
        assumptions=["Both passages were retrieved in this run."],
        unresolved_questions=[],
        coverage="complete",
        planning_status="validated",
        limitation=None,
    )
    executor = SequenceExecutor(
        [
            _ok({"papers": [{"id": "lora_2021"}]}),
            _ok({"evidence": _chunks()}),
            _miss(),
        ]
    )
    graph, _model = _graph(
        monkeypatch,
        [_research_plan("trainable parameters"), synthesis, gap, hypothesis, critique, plan],
        executor,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["status"] == "completed"
    kinds = {task["task_type"] for task in result["research_task_plan"]["tasks"]}
    assert kinds == {
        "retrieve_evidence",
        "verify_claim",
        "investigate_contradiction",
        "investigate_gap",
        "plan_experiment",
    }
    assert len(result["research_task_plan"]["subquestions"]) == 3
    assert result["research_task_plan"]["experiment_executed"] is False
    assert all(task["executed"] is False for task in result["research_task_plan"]["tasks"])
    assert len(executor.calls) == 3
    assert result["hypotheses"][0]["established"] is False


def test_unknown_dependency_and_cycle_are_rejected() -> None:
    plan = partial_task_plan(_QUESTION, "lora_2021_chunk_001").model_dump()
    missing = _replace_dependency(plan, "step-gap", ["step-missing"])
    with pytest.raises(ValueError, match=UNKNOWN_DEPENDENCY):
        _validate(ResearchTaskPlan.model_validate(missing))

    cycle = _replace_dependency(plan, "step-retrieve", ["step-experiment"])
    with pytest.raises(ValueError, match=DEPENDENCY_CYCLE):
        _validate(ResearchTaskPlan.model_validate(cycle))


def test_limits_reject_oversize_plans() -> None:
    plan = partial_task_plan(_QUESTION, "lora_2021_chunk_001")
    with pytest.raises(ValueError, match=PLANNING_LIMIT):
        _validate(plan, limits=_limits(max_tasks=3))
    with pytest.raises(ValueError, match=PLANNING_LIMIT):
        _validate(plan, limits=_limits(max_dependency_depth=2))
    with pytest.raises(ValueError, match=PLANNING_LIMIT):
        _validate(plan, limits=_limits(max_subquestions=1))


def test_unknown_evidence_reference_is_rejected() -> None:
    dumped = partial_task_plan(_QUESTION, "lora_2021_chunk_001").model_dump()
    dumped["tasks"][0]["evidence_references"] = ["fabricated_chunk"]
    with pytest.raises(ValueError, match=UNSUPPORTED_REFERENCE):
        _validate(ResearchTaskPlan.model_validate(dumped))


def test_contradiction_task_requires_a_contested_claim() -> None:
    dumped = partial_task_plan(_QUESTION, "lora_2021_chunk_001").model_dump()
    dumped["tasks"].append(
        ResearchTask(
            task_id="step-conflict",
            task_type="investigate_contradiction",
            description="Investigate a conflict.",
            purpose="Keep both sides.",
            dependencies=["step-retrieve"],
            required_inputs=["research question"],
            expected_outputs=["a recorded relationship"],
            completion_criteria="Both source ids remain recorded.",
            required_evidence=["Two retrieved passages."],
            status="pending",
            evidence_references=["lora_2021_chunk_001"],
            claim_ids=["claim-001"],
            executed=False,
        ).model_dump()
    )
    with pytest.raises(ValueError, match=PLAN_INVALID):
        _validate(ResearchTaskPlan.model_validate(dumped))


def test_invalid_model_output_fails_the_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            SynthesisResult(
                methods=["Low-rank adaptation"],
                agreements=["LoRA reduces trainable parameters"],
                contradictions=[],
                limitations=[],
                evidence_references=["lora_2021_chunk_001"],
            ),
            *_research_tail("lora_2021_chunk_001")[:3],
            {"question": _QUESTION, "tasks": []},
        ],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == PLANNING_FAILED
    assert result["status"] == "failed"
    assert result["planning_status"] == "failed"
    assert result.get("research_task_plan") is None
    assert result["hypotheses"][0]["established"] is False
    assert "ValidationError" not in str(result)


def test_task_limit_stops_the_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            SynthesisResult(
                methods=["Low-rank adaptation"],
                agreements=["LoRA reduces trainable parameters"],
                contradictions=[],
                limitations=[],
                evidence_references=["lora_2021_chunk_001"],
            ),
            *_research_tail("lora_2021_chunk_001"),
        ],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        max_tasks=1,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["error"] == PLANNING_LIMIT
    assert result["status"] == "failed"
    assert result.get("research_task_plan") is None
    assert result["synthesis"]["evidence_references"] == ["lora_2021_chunk_001"]
    assert result["hypotheses"][0]["established"] is False


def test_second_planning_attempt_can_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    graph, model = _graph(
        monkeypatch,
        [
            _PLAN,
            SynthesisResult(
                methods=["Low-rank adaptation"],
                agreements=["LoRA reduces trainable parameters"],
                contradictions=[],
                limitations=[],
                evidence_references=["lora_2021_chunk_001"],
            ),
            *_research_tail("lora_2021_chunk_001")[:3],
            {"question": _QUESTION},
            partial_task_plan(_QUESTION, "lora_2021_chunk_001"),
        ],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        max_planning_attempts=2,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result["status"] == "completed"
    assert result["research_task_plan"]["planning_status"] == "validated"
    assert model.schemas[-2:] == [ResearchTaskPlan, ResearchTaskPlan]


def _broad_tasks() -> list[ResearchTask]:
    reference = "lora_2021_chunk_001"
    shared = {
        "required_inputs": ["research question", "retrieved evidence"],
        "expected_outputs": ["a recorded task result"],
        "completion_criteria": "The task is recorded and is not executed.",
        "required_evidence": ["A retrieved passage that bears on the task."],
        "evidence_references": [reference],
        "executed": False,
        "assumptions": ["The cited id was retrieved in this run."],
    }
    return [
        ResearchTask(
            task_id="step-retrieve",
            task_type="retrieve_evidence",
            description="Retrieve the missing comparison.",
            purpose="Fill the gap.",
            dependencies=[],
            status="pending",
            **shared,
        ),
        ResearchTask(
            task_id="step-verify",
            task_type="verify_claim",
            description="Verify the contested claim against both passages.",
            purpose="Separate quotation from entailment.",
            dependencies=["step-retrieve"],
            status="pending",
            claim_ids=["claim-001"],
            **shared,
        ),
        ResearchTask(
            task_id="step-conflict",
            task_type="investigate_contradiction",
            description="Keep both parameter statements.",
            purpose="Do not drop either source.",
            dependencies=["step-retrieve"],
            status="pending",
            claim_ids=["claim-001"],
            **shared,
        ),
        ResearchTask(
            task_id="step-gap",
            task_type="investigate_gap",
            description="Investigate the inferred gap.",
            purpose="Name the missing comparison.",
            dependencies=["step-retrieve"],
            status="pending",
            gap_id="gap-001",
            **shared,
        ),
        ResearchTask(
            task_id="step-experiment",
            task_type="plan_experiment",
            description="Plan a comparison for the proposed hypothesis.",
            purpose="Record an experiment plan.",
            dependencies=["step-gap"],
            status="pending",
            hypothesis_id="hypothesis-001",
            **shared,
        ),
    ]


def _replace_dependency(plan: dict[str, object], task_id: str, dependencies: list[str]) -> dict[str, object]:
    copied = {
        **plan,
        "tasks": [dict(task) for task in plan["tasks"]],  # type: ignore[index]
    }
    for task in copied["tasks"]:
        if task["task_id"] == task_id:
            task["dependencies"] = dependencies
            if dependencies:
                task["status"] = "pending"
    return copied
