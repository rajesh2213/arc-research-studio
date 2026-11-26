"""Checkpoints, resume, and approval. Fixtures are scripted and offline."""

from __future__ import annotations

from typing import Any

import pytest

from agents.research_checkpoint import (
    CHECKPOINT_INCOMPATIBLE,
    CHECKPOINT_INVALID,
    DUPLICATE_APPROVAL,
    EXPERIMENT_UNAVAILABLE,
    MISMATCHED_APPROVAL,
    RESUME_UNSAFE,
    RUN_NOT_RESUMABLE,
    STALE_APPROVAL,
    UNKNOWN_APPROVAL,
    ApprovalDecision,
    FileCheckpointStore,
    MemoryCheckpointStore,
    checkpoint_fingerprint,
    create_checkpoint,
    resume_research,
    validate_checkpoint,
)
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import ResearchClaim
from agents.research_task_planner import partial_task_plan
from tests.agents.test_research_graph import (
    _PLAN,
    _QUESTION,
    _graph,
    _matching_retrieval,
    _research_tail,
    RecordingExecutor,
)
from tests.agents.test_research_refinement import (
    _SYNTHESIS_WITH_AGREEMENT,
    _SwitchingExecutor,
    _later_hit,
    _release,
)

_POLICY = RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2)


class _Spy:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        envelope = dict(_matching_retrieval("We propose low-rank adaptation."))
        envelope["tool"] = name
        return envelope


def _claim() -> dict[str, Any]:
    return ResearchClaim(
        claim_id="claim-001",
        text="LoRA reduces trainable parameters.",
        support_status="contested",
        supporting_references=["lora_2021_chunk_001"],
        contradicting_references=["qlora_2023_chunk_001"],
        unresolved_references=[],
        cited_references=["lora_2021_chunk_001", "qlora_2023_chunk_001"],
        basis="Both retrieved sides are kept.",
        verification="negation_polarity",
    ).model_dump()


def _evidence() -> list[dict[str, Any]]:
    return [
        {
            "ok": True,
            "tool": "retrieve_evidence",
            "result": {
                "ok": True,
                "found": True,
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
                "error": None,
            },
            "error": None,
        }
    ]


def _plan(**updates: Any) -> dict[str, Any]:
    plan = partial_task_plan(_QUESTION, "lora_2021_chunk_001").model_dump()
    tasks = {task["task_id"]: task for task in plan["tasks"]}
    for task_id, values in updates.items():
        tasks[task_id].update(values)
    plan["tasks"] = list(tasks.values())
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    return plan


def _state(plan: dict[str, Any] | None = None, **extra: Any) -> dict[str, Any]:
    stored = _plan() if plan is None else plan
    attempts = sum(task["attempts"] for task in stored["tasks"])
    state = {
        "question": _QUESTION,
        "evidence": _evidence(),
        "evidence_metadata": [{"query": "LoRA", "round": 1}],
        "claims": [_claim()],
        "uncertainty": {"open_claim_ids": ["claim-001"]},
        "synthesis": {
            "methods": ["Low-rank adaptation"],
            "agreements": ["LoRA reduces trainable parameters."],
            "contradictions": [],
            "limitations": [],
            "evidence_references": ["lora_2021_chunk_001"],
        },
        "gaps": {"gap": "The comparison is missing.", "kind": "inferred_gap"},
        "hypotheses": [{"kind": "proposed", "established": False, "record": {"hypothesis": "A proposal."}}],
        "critique": {"kind": "critique", "proposed_tests_executed": False, "uncertainty": {"open_claim_ids": ["claim-001"]}},
        "research_task_plan": stored,
        "refinement_history": extra.pop("refinement_history", []),
        "refinement_rounds": attempts,
        "refinement_budget_used": {
            "rounds": attempts,
            "tasks": attempts,
            "planning_attempts": attempts,
            "stalls": 0,
        },
        "stop_reason": "no_actionable_tasks",
    }
    state.update(extra)
    return state


def _checkpoint(**kwargs: Any):
    state = kwargs.pop("state", None) or _state()
    return create_checkpoint(
        state,
        policy=kwargs.pop("policy", _POLICY),
        stage=kwargs.pop("stage", "refine"),
        lifecycle=kwargs.pop("lifecycle", "interrupted"),
        run_id=kwargs.pop("run_id", "run-b5unit0001"),
        checkpoint_id=kwargs.pop("checkpoint_id", "ckpt-b5unit0001"),
        approval=kwargs.pop("approval", None),
    )


def _pending(action_type: str = "test_action", action_id: str = "act-stub") -> dict[str, Any]:
    return {
        "action_id": action_id,
        "action_type": action_type,
        "rationale": "Record the decision without running code or an experiment.",
        "evidence_references": ["lora_2021_chunk_001"],
        "task_id": "step-experiment",
        "status": "pending",
    }


def _decision(action_type: str = "test_action", action_id: str = "act-stub", decision: str = "approved", decision_id: str = "decision-one") -> ApprovalDecision:
    return ApprovalDecision(
        action_id=action_id,
        action_type=action_type,  # type: ignore[arg-type]
        decision=decision,  # type: ignore[arg-type]
        decision_id=decision_id,
    )


def test_file_checkpoint_round_trip_survives_a_new_store(tmp_path: Any) -> None:
    plan = _plan(**{"step-retrieve": {"status": "failed", "attempts": 2}})
    history = [
        {"round": 1, "task_id": "step-retrieve", "task_type": "retrieve_evidence", "actions": [{"outcome": "failed"}]},
        {"round": 2, "task_id": "step-retrieve", "task_type": "retrieve_evidence", "actions": [{"outcome": "failed"}]},
    ]
    original = _checkpoint(state=_state(plan, refinement_history=history))
    first = FileCheckpointStore(tmp_path)
    assert first.durable is True
    first.save(original)
    restored = FileCheckpointStore(tmp_path).load(original.run_id, original.checkpoint_id)

    assert restored.model_dump() == original.model_dump()
    claim = restored.claims[0]
    assert claim["support_status"] == "contested"
    assert claim["supporting_references"] == ["lora_2021_chunk_001"]
    assert claim["contradicting_references"] == ["qlora_2023_chunk_001"]
    assert "claim-001" in restored.uncertainty["open_claim_ids"]
    assert restored.research_task_plan["tasks"][0]["attempts"] == 2
    assert "The missing comparison has not been retrieved." in restored.research_task_plan["unresolved_questions"]
    assert restored.budget_remaining["rounds"] == 0
    assert restored.hypotheses[0]["established"] is False
    memory = MemoryCheckpointStore()
    assert memory.durable is False
    with pytest.raises(ValueError, match=CHECKPOINT_INVALID):
        memory.load(original.run_id, original.checkpoint_id)


def test_malformed_incompatible_and_secret_checkpoints_are_rejected() -> None:
    original = _checkpoint()
    missing = original.model_dump()
    missing.pop("question")
    with pytest.raises(ValueError, match=CHECKPOINT_INVALID):
        validate_checkpoint(missing)

    changed = original.model_dump()
    changed["schema_version"] = 2
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        validate_checkpoint(changed)

    referenced = original.model_dump()
    referenced["claims"][0]["supporting_references"] = ["missing_chunk"]
    referenced["fingerprint"] = checkpoint_fingerprint(referenced)
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        validate_checkpoint(referenced)

    finished = original.model_dump()
    finished["research_task_plan"]["tasks"][0]["status"] = "completed"
    finished["research_task_plan"]["tasks"][0]["attempts"] = 0
    finished["fingerprint"] = checkpoint_fingerprint(finished)
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        validate_checkpoint(finished)

    raised = original.model_dump()
    raised["budget_remaining"]["rounds"] = raised["policy"]["max_rounds"] + 5
    raised["fingerprint"] = checkpoint_fingerprint(raised)
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        validate_checkpoint(raised)

    secret = original.model_dump()
    secret["question"] = "sk-secret"
    with pytest.raises(ValueError, match=CHECKPOINT_INVALID) as caught:
        validate_checkpoint(secret)
    assert "secret" not in str(caught.value)


def test_resume_does_not_repeat_a_completed_task() -> None:
    plan = _plan(
        **{
            "step-retrieve": {"status": "completed", "attempts": 1},
            "step-verify": {"status": "ready", "dependencies": [], "attempts": 0},
        }
    )
    history = [
        {
            "round": 1,
            "task_id": "step-retrieve",
            "task_type": "retrieve_evidence",
            "actions": [{"outcome": "completed"}],
            "material_progress": True,
        }
    ]
    checkpoint = _checkpoint(state=_state(plan, refinement_history=history, stop_reason="interrupted"))
    spy = _Spy()
    result = resume_research(checkpoint, executor=spy)

    tasks = {task["task_id"]: task for task in result["research_task_plan"]["tasks"]}
    assert tasks["step-retrieve"]["status"] == "completed"
    assert tasks["step-retrieve"]["attempts"] == 1
    assert tasks["step-verify"]["status"] == "completed"
    assert tasks["step-verify"]["attempts"] == 1
    assert spy.calls == []
    assert result["hypotheses"][0]["established"] is False
    assert result["research_task_plan"]["experiment_executed"] is False
    assert result["follow_up_executed"] is False


def test_resume_blocks_an_incomplete_dependency_and_a_bad_checkpoint() -> None:
    plan = _plan(**{"step-verify": {"status": "ready", "dependencies": ["step-retrieve"], "attempts": 0}})
    checkpoint = _checkpoint(state=_state(plan))
    spy = _Spy()
    result = resume_research(checkpoint, executor=spy)

    verify = next(task for task in result["research_task_plan"]["tasks"] if task["task_id"] == "step-verify")
    assert result["stop_reason"] == "no_actionable_tasks"
    assert verify["status"] == "ready"
    assert verify["attempts"] == 0
    assert spy.calls == []

    tampered = checkpoint.model_dump()
    tampered["fingerprint"] = "abc"
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        resume_research(tampered, executor=spy)
    assert spy.calls == []


def test_terminal_and_unsafe_checkpoints_do_not_resume() -> None:
    spy = _Spy()
    completed = _checkpoint(lifecycle="completed", stage="finish")
    with pytest.raises(ValueError, match=RUN_NOT_RESUMABLE):
        resume_research(completed, executor=spy)
    unsafe = _checkpoint(lifecycle="running", stage="gather")
    with pytest.raises(ValueError, match=RESUME_UNSAFE):
        resume_research(unsafe, executor=spy)
    assert spy.calls == []


def test_approval_decision_paths_do_not_execute(tmp_path: Any) -> None:
    approval = _pending("experiment_execution", "act-step-experiment")
    paused = _checkpoint(
        state=_state(stop_reason="no_actionable_tasks", research_stop_reason="no_actionable_tasks"),
        stage="gate",
        lifecycle="paused",
        approval=approval,
        run_id="run-b5approve1",
        checkpoint_id="ckpt-b5approve1",
    )
    store = FileCheckpointStore(tmp_path)
    store.save(paused)
    spy = _Spy()

    rejected = resume_research(
        paused,
        store=store,
        decision=_decision("experiment_execution", "act-step-experiment", "rejected", "decision-reject"),
        executor=spy,
    )
    assert rejected["status"] == "rejected"
    assert rejected["lifecycle"] == "rejected"
    assert rejected["stop_reason"] == "approval_rejected"
    assert rejected["action_executed"] is False
    assert rejected["research_task_plan"]["experiment_executed"] is False
    assert spy.calls == []

    fresh = FileCheckpointStore(tmp_path)
    approved = resume_research(
        fresh.load(paused.run_id, paused.checkpoint_id),
        store=fresh,
        decision=_decision("experiment_execution", "act-step-experiment", "approved", "decision-approve"),
        executor=spy,
    )
    assert approved["status"] == "limited"
    assert approved["stop_reason"] == EXPERIMENT_UNAVAILABLE
    assert approved["action_executed"] is False
    assert approved["policy"]["experiment_execution_budget"] == 0
    assert approved["budget_remaining"] == paused.budget_remaining
    assert spy.calls == []
    with pytest.raises(ValueError, match=DUPLICATE_APPROVAL):
        resume_research(
            paused,
            store=FileCheckpointStore(tmp_path),
            decision=_decision("experiment_execution", "act-step-experiment", "approved", "decision-approve"),
            executor=spy,
        )
    assert spy.calls == []


def test_stale_unknown_and_mismatched_approvals_do_not_execute() -> None:
    state = _state(superseded_action_ids=["act-old"])
    paused = _checkpoint(state=state, stage="gate", lifecycle="paused", approval=_pending())
    spy = _Spy()
    with pytest.raises(ValueError, match=STALE_APPROVAL):
        resume_research(paused, decision=_decision(action_id="act-old", decision_id="decision-stale"), executor=spy)
    with pytest.raises(ValueError, match=UNKNOWN_APPROVAL):
        resume_research(paused, decision=_decision(action_id="act-missing", decision_id="decision-unknown"), executor=spy)
    with pytest.raises(ValueError, match=MISMATCHED_APPROVAL):
        resume_research(
            paused,
            decision=_decision("experiment_execution", "act-stub", "approved", "decision-mismatch"),
            executor=spy,
        )
    with pytest.raises(ValueError, match="Approval is required"):
        resume_research(paused, executor=spy)
    assert spy.calls == []


def test_approval_does_not_reset_attempts_or_raise_the_budget() -> None:
    plan = _plan(**{"step-retrieve": {"status": "ready", "attempts": 1}})
    paused = _checkpoint(
        state=_state(plan, research_stop_reason="maximum_rounds_reached"),
        stage="gate",
        lifecycle="paused",
        approval=_pending(),
        policy=RefinementPolicy(max_rounds=1, max_tasks=1, max_planning_attempts=1, max_stalls=1),
    )
    spy = _Spy()
    result = resume_research(paused, decision=_decision(), executor=spy)

    task = next(item for item in result["research_task_plan"]["tasks"] if item["task_id"] == "step-retrieve")
    assert result["status"] == "limited"
    assert result["action_executed"] is False
    assert task["status"] == "ready"
    assert task["attempts"] == 1
    assert result["budget_remaining"]["rounds"] == 0
    assert result["policy"]["max_rounds"] == 1
    assert result["policy"]["experiment_execution_budget"] == 0
    assert spy.calls == []
    assert "The missing comparison has not been retrieved." in result["research_task_plan"]["unresolved_questions"]


def test_graph_pause_interrupt_and_resume(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    store = MemoryCheckpointStore()
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")],
        executor,
        checkpoint_store=store,
        require_approval=True,
        run_id="run-b5graph001",
    )
    paused = graph.invoke({"question": _QUESTION})

    assert paused["status"] == "paused"
    assert paused["lifecycle"] == "paused"
    assert paused["stop_reason"] == "awaiting_approval"
    assert paused["research_stop_reason"] == "no_actionable_tasks"
    assert paused["follow_up_executed"] is False
    assert paused["approval"]["status"] == "pending"
    assert paused["approval"]["action_type"] == "experiment_execution"
    assert paused["research_task_plan"]["experiment_executed"] is False
    assert paused["hypotheses"][0]["established"] is False
    assert len(executor.calls) == 3
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    assert stored.lifecycle == "paused"
    assert stored.claims

    interrupted_executor = _SwitchingExecutor(
        _matching_retrieval("We propose low-rank adaptation."),
        _later_hit(),
    )
    interrupted_graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")[:-1], _release(_research_tail("lora_2021_chunk_001")[-1], "step-retrieve", "step-verify")],
        interrupted_executor,
        max_refinement_rounds=2,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=2,
        max_stalls=2,
        checkpoint_store=FileCheckpointStore(tmp_path),
        run_id="run-b5graph002",
    )
    interrupted = interrupted_graph.invoke({"question": _QUESTION, "interrupt_after_rounds": 1})
    tasks = {task["task_id"]: task for task in interrupted["research_task_plan"]["tasks"]}
    assert interrupted["status"] == "interrupted"
    assert interrupted["lifecycle"] == "interrupted"
    assert interrupted["follow_up_executed"] is False
    assert tasks["step-retrieve"]["status"] == "completed"
    assert tasks["step-retrieve"]["attempts"] == 1
    assert tasks["step-verify"]["status"] == "ready"
    assert tasks["step-verify"]["attempts"] == 0

    resume_executor = _Spy()
    resumed = resume_research(
        FileCheckpointStore(tmp_path).load(interrupted["run_id"], interrupted["saved_checkpoint_id"]),
        store=FileCheckpointStore(tmp_path),
        executor=resume_executor,
    )
    resumed_tasks = {task["task_id"]: task for task in resumed["research_task_plan"]["tasks"]}
    assert resumed["lifecycle"] in {"completed", "limited"}
    assert resumed["follow_up_executed"] is False
    assert resumed_tasks["step-retrieve"]["attempts"] == 1
    assert resumed_tasks["step-verify"]["attempts"] == 1
    assert resume_executor.calls == []
    assert resumed["research_task_plan"]["experiment_executed"] is False
    assert resumed["hypotheses"][0]["established"] is False


def test_graph_test_action_approval_is_not_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")],
        executor,
        run_id="run-b5graph003",
    )
    request = _pending()
    paused = graph.invoke({"question": _QUESTION, "approval_request": request})
    assert paused["status"] == "paused"
    assert paused["approval"]["action_type"] == "test_action"
    spy = _Spy()
    resumed = resume_research(paused["saved_checkpoint"], decision=_decision(), executor=spy)

    assert resumed["status"] == "completed"
    assert resumed["approval_outcome"] == "acknowledged"
    assert resumed["action_executed"] is False
    assert resumed["stop_reason"] == "no_actionable_tasks"
    assert spy.calls == []
    assert len(executor.calls) == 3
    assert "The missing comparison has not been retrieved." in resumed["research_task_plan"]["unresolved_questions"]


def test_existing_completion_still_finishes_without_a_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")],
        executor,
    )
    result = graph.invoke({"question": _QUESTION})

    assert result["status"] == "completed"
    assert result["lifecycle"] == "completed"
    assert result["error"] is None
    assert result["stop_reason"] == "no_actionable_tasks"
    assert result["follow_up_executed"] is False
    assert len(executor.calls) == 3
