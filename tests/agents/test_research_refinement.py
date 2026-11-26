"""Bounded refinement on the research graph. Fixtures are scripted and offline."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.research_graph import _citation_ids, build_research_graph
from agents.research_refinement import RefinementPolicy, run_refinement
from agents.research_schemas import ResearchTask, ResearchTaskPlan, SynthesisResult
from agents.research_task_planner import partial_task_plan
from tests.agents.test_research_graph import (
    _PLAN,
    _QUESTION,
    _graph,
    _matching_retrieval,
    _research_plan,
    _research_tail,
    RecordingExecutor,
)


def _release(plan: ResearchTaskPlan, *task_ids: str) -> ResearchTaskPlan:
    released = []
    for task in plan.tasks:
        data = task.model_dump()
        if task.task_id in task_ids:
            data["status"] = "ready"
            data["dependencies"] = []
        released.append(ResearchTask.model_validate(data))
    return plan.model_copy(update={"tasks": released})


def _quoted_synthesis() -> SynthesisResult:
    return SynthesisResult(
        methods=["Low-rank adaptation"],
        agreements=[],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021_chunk_001"],
    )


def _complete_plan(reference: str) -> ResearchTaskPlan:
    return partial_task_plan(_QUESTION, reference).model_copy(
        update={"coverage": "complete", "unresolved_questions": [], "limitation": None}
    )


class _SwitchingExecutor:
    def __init__(self, first: dict[str, Any], later: dict[str, Any]) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._first = first
        self._later = later

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        body = self._first if len(self.calls) <= 3 else self._later
        envelope = dict(body)
        envelope["tool"] = name
        return envelope


class _FailingExecutor:
    def __init__(self, *, explode: bool) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._explode = explode

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if len(self.calls) <= 3:
            envelope = dict(_matching_retrieval("We propose low-rank adaptation."))
            envelope["tool"] = name
            return envelope
        if self._explode:
            raise RuntimeError("sk-secret")
        return {"tool": name, "ok": False, "result": None, "error": "secret"}


def _later_hit() -> dict[str, Any]:
    return {
        "ok": True,
        "result": {
            "ok": True,
            "found": True,
            "evidence": [
                {
                    "paper_id": "qlora_2023",
                    "chunk_id": "qlora_2023_chunk_001",
                    "text": "LoRA reduces trainable parameters.",
                }
            ],
            "error": None,
        },
        "error": None,
    }


def _invoke(monkeypatch: pytest.MonkeyPatch, outputs: list[Any], executor: Any, **policy: int) -> dict[str, Any]:
    graph, _model = _graph(monkeypatch, outputs, executor, **policy)
    return graph.invoke({"question": _QUESTION})


def _refs_are_retrieved(result: dict[str, Any]) -> None:
    cited = _citation_ids(result["evidence"])
    for claim in result["claims"]:
        for key in (
            "supporting_references",
            "contradicting_references",
            "unresolved_references",
            "cited_references",
        ):
            assert set(claim[key]) <= cited


def test_pending_plan_needs_no_refinement(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")],
        executor,
    )

    assert result["status"] == "completed"
    assert result["error"] is None
    assert result["stop_reason"] == "no_actionable_tasks"
    assert result["refinement_rounds"] == 0
    assert result["refinement_history"][0]["task_id"] is None
    assert len(executor.calls) == 3
    assert "The missing comparison has not been retrieved." in result["research_task_plan"]["unresolved_questions"]
    _assert_no_execution(result, executor)


def _SYNTHESIS_WITH_AGREEMENT() -> SynthesisResult:
    return SynthesisResult(
        methods=["Low-rank adaptation"],
        agreements=["LoRA reduces trainable parameters"],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021_chunk_001"],
    )


def _assert_no_execution(result: dict[str, Any], executor: Any) -> None:
    assert result["follow_up_executed"] is False
    assert result["hypotheses"][0]["established"] is False
    assert result["hypotheses"][0]["kind"] == "proposed"
    assert all(task["executed"] is False for task in result["research_task_plan"]["tasks"])
    assert result["research_task_plan"]["experiment_executed"] is False
    assert {name for name, _arguments in executor.calls} <= {
        "search_papers",
        "retrieve_evidence",
        "query_research_graph",
    }
    spec = next(
        task["experiment_spec"]
        for task in result["research_task_plan"]["tasks"]
        if task["task_type"] == "plan_experiment"
    )
    assert spec is None or spec["constraints"]["code_execution"] == "none"


def test_one_evidence_gathering_refinement(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = _SwitchingExecutor(
        _matching_retrieval("We propose low-rank adaptation."),
        _later_hit(),
    )
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve")],
        executor,
    )

    task = next(item for item in result["research_task_plan"]["tasks"] if item["task_id"] == "step-retrieve")
    agreement = next(claim for claim in result["claims"] if "trainable parameters" in claim["text"])
    assert result["status"] == "completed"
    assert result["error"] is None
    assert result["stop_reason"] == "no_actionable_tasks"
    assert result["refinement_rounds"] == 1
    assert task["status"] == "completed"
    assert task["attempts"] == 1
    assert agreement["support_status"] == "supported"
    assert "qlora_2023_chunk_001" in str(result["evidence"])
    assert "lora_2021_chunk_001" in str(result["evidence"])
    assert result["refinement_history"][0]["claims_changed"] is True
    assert result["refinement_history"][0]["gaps_changed"] is False
    assert result["refinement_history"][0]["hypotheses_changed"] is False
    assert "The missing comparison has not been retrieved." in result["research_task_plan"]["unresolved_questions"]
    assert len(executor.calls) == 6
    _refs_are_retrieved(result)
    _assert_no_execution(result, executor)


def test_rounds_stop_at_the_configured_maximum(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = _SwitchingExecutor(
        _matching_retrieval("We propose low-rank adaptation."),
        _later_hit(),
    )
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve", "step-verify")],
        executor,
        max_refinement_rounds=1,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=2,
    )

    tasks = {task["task_id"]: task for task in result["research_task_plan"]["tasks"]}
    assert result["status"] == "limited"
    assert result["error"] is None
    assert result["stop_reason"] == "maximum_rounds_reached"
    assert result["refinement_rounds"] == 1
    assert tasks["step-retrieve"]["status"] == "completed"
    assert tasks["step-verify"]["status"] == "ready"
    assert tasks["step-verify"]["attempts"] == 0
    _assert_no_execution(result, executor)


def test_task_budget_stops_before_another_ready_task(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = _SwitchingExecutor(
        _matching_retrieval("We propose low-rank adaptation."),
        _later_hit(),
    )
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve", "step-verify")],
        executor,
        max_refinement_rounds=2,
        max_refinement_tasks=1,
        max_refinement_planning_attempts=2,
    )

    assert result["status"] == "limited"
    assert result["stop_reason"] == "budget_exhausted"
    assert result["refinement_rounds"] == 1
    assert result["refinement_history"][-1]["budget_remaining"]["tasks"] == 0


def test_planning_budget_stops_the_next_round(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = _SwitchingExecutor(
        _matching_retrieval("We propose low-rank adaptation."),
        _later_hit(),
    )
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve", "step-verify")],
        executor,
        max_refinement_rounds=2,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=1,
    )

    tasks = {task["task_id"]: task for task in result["research_task_plan"]["tasks"]}
    assert result["status"] == "failed"
    assert result["error"] == "Research task planning failed"
    assert result["stop_reason"] == "planning_failed"
    assert tasks["step-retrieve"]["attempts"] == 1
    assert tasks["step-verify"]["attempts"] == 0
    assert tasks["step-verify"]["status"] == "ready"


def test_repeated_tool_failure_does_not_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = _FailingExecutor(explode=False)
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve")],
        executor,
        max_refinement_rounds=4,
        max_refinement_tasks=4,
        max_task_attempts=2,
        max_refinement_planning_attempts=4,
    )

    task = next(item for item in result["research_task_plan"]["tasks"] if item["task_id"] == "step-retrieve")
    assert result["status"] == "limited"
    assert result["error"] is None
    assert result["stop_reason"] == "repeated_failure"
    assert task["status"] == "failed"
    assert task["attempts"] == 2
    assert len(result["evidence"]) == 3
    assert "qlora_2023_chunk_001" not in str(result["evidence"])
    assert "secret" not in str(result)
    assert len(executor.calls) == 5


def test_no_material_progress_keeps_the_contradiction(monkeypatch: pytest.MonkeyPatch) -> None:
    synthesis = SynthesisResult(
        methods=["Parameter-efficient adaptation"],
        agreements=["LoRA reduces trainable parameters."],
        contradictions=[],
        limitations=[],
        evidence_references=["lora_2021_chunk_001", "qlora_2023_chunk_001"],
    )
    tail = _research_tail("lora_2021_chunk_001")
    executor = RecordingExecutor(
        {
            "ok": True,
            "result": {
                "ok": True,
                "found": True,
                "papers": [{"id": "lora_2021"}],
                "evidence": [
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
                ],
                "relationships": [],
                "error": None,
            },
            "error": None,
        }
    )
    result = _invoke(
        monkeypatch,
        [_research_plan("trainable parameters"), synthesis, *tail[:-1], _release(tail[-1], "step-verify")],
        executor,
        max_refinement_rounds=2,
        max_stalls=1,
    )

    contested = next(claim for claim in result["claims"] if claim["text"] == "LoRA reduces trainable parameters.")
    assert result["status"] == "limited"
    assert result["error"] is None
    assert result["stop_reason"] == "no_material_progress"
    assert contested["support_status"] == "contested"
    assert "lora_2021_chunk_001" in contested["supporting_references"]
    assert "qlora_2023_chunk_001" in contested["contradicting_references"]
    assert "The missing comparison has not been retrieved." in result["research_task_plan"]["unresolved_questions"]
    assert len(executor.calls) == 3
    _refs_are_retrieved(result)


def test_sufficient_evidence_stops_before_any_action(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    result = _invoke(
        monkeypatch,
        [
            _PLAN,
            _quoted_synthesis(),
            *_research_tail("lora_2021_chunk_001")[:-1],
            _complete_plan("lora_2021_chunk_001"),
        ],
        executor,
    )

    assert result["status"] == "completed"
    assert result["error"] is None
    assert result["stop_reason"] == "sufficient_evidence"
    assert result["refinement_rounds"] == 0
    assert result["research_task_plan"]["unresolved_questions"] == []
    assert all(claim["support_status"] == "supported" for claim in result["claims"])
    assert len(executor.calls) == 3


def test_ready_experiment_task_is_not_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-experiment")],
        executor,
    )

    assert result["stop_reason"] == "no_actionable_tasks"
    assert result["status"] == "completed"
    assert len(executor.calls) == 3
    _assert_no_execution(result, executor)


def test_invalid_policy_values_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        RefinementPolicy(max_rounds=-1)
    with pytest.raises(ValidationError):
        RefinementPolicy(max_rounds=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        RefinementPolicy(max_tasks=0)
    with pytest.raises(ValidationError):
        RefinementPolicy(experiment_execution_budget=1)

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    with pytest.raises(ValidationError):
        build_research_graph(object(), object(), max_refinement_rounds=0)  # type: ignore[arg-type]


def test_dependency_blocks_a_ready_task() -> None:
    plan = partial_task_plan(_QUESTION, "lora_2021_chunk_001").model_dump()
    plan["tasks"][1]["status"] = "ready"
    executor = RecordingExecutor()
    result = run_refinement(
        {
            "research_task_plan": plan,
            "evidence": [{"ok": True, "tool": "retrieve_evidence", "result": {"found": False}}],
            "claims": [
                {
                    "claim_id": "claim-001",
                    "text": "Low-rank adaptation",
                    "support_status": "insufficient",
                    "supporting_references": [],
                    "contradicting_references": [],
                    "unresolved_references": [],
                    "cited_references": ["lora_2021_chunk_001"],
                    "basis": "A citation is not entailment.",
                    "verification": "citation_only",
                }
            ],
            "synthesis": {"methods": ["Low-rank adaptation"], "evidence_references": ["lora_2021_chunk_001"]},
        },
        executor,
        RefinementPolicy(),
    )

    assert result["stop_reason"] == "no_actionable_tasks"
    assert executor.calls == []
    assert result["research_task_plan"]["tasks"][1]["status"] == "ready"
    assert result["research_task_plan"]["tasks"][1]["attempts"] == 0


def test_refinement_exception_reaches_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    tail = _research_tail("lora_2021_chunk_001")
    executor = _FailingExecutor(explode=True)
    result = _invoke(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve")],
        executor,
    )

    task = next(item for item in result["research_task_plan"]["tasks"] if item["task_id"] == "step-retrieve")
    assert result["status"] == "failed"
    assert result["error"] == "Refinement failed"
    assert result["stop_reason"] == "refinement_failed"
    assert result["follow_up_executed"] is False
    assert task["status"] == "failed"
    assert task["attempts"] == 1
    assert len(result["evidence"]) == 3
    assert "secret" not in str(result)
    assert "RuntimeError" not in str(result)
    assert "Traceback" not in str(result)
