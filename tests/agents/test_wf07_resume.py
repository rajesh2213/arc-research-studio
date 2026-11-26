"""WF-07 — pause/resume end-to-end coverage for recoverable checkpoint kinds."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from agents.ai_iteration import REQUEST_HUMAN_REVIEW, decide_iteration
from agents.research_checkpoint import (
    APPROVAL_PAUSE_PROTECTED,
    APPROVAL_REQUIRED,
    CAPABILITY_UNAVAILABLE,
    DUPLICATE_APPROVAL,
    PERMISSIONS_CHANGED,
    RUN_NOT_RESUMABLE,
    FileCheckpointStore,
    MemoryCheckpointStore,
    create_checkpoint,
    refuse_automation_over_approval_pause,
    resume_research,
)
from agents.research_intake import ResearchEntryPoint
from agents.research_refinement import RefinementPolicy
from tests.agents.test_research_checkpoint import _checkpoint, _decision, _pending, _plan, _state
from tests.agents.test_research_intake import _QUESTION, _entry, _physics_outputs


def test_pause_and_inspect_carries_provisional_decisions() -> None:
    store = MemoryCheckpointStore()
    entry = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-wf07pause01")
    assert paused["run"]["lifecycle"] == "paused"
    assert paused["run"]["approval"]["status"] == "pending"
    assert paused["artifacts"]["decision_records"].get("provisional") is True
    loaded = store.load(paused["run"]["run_id"], paused["run"]["checkpoint_id"])
    assert loaded.stage == "gate" and loaded.lifecycle == "paused"


def test_resume_valid_research_only_approval() -> None:
    store = MemoryCheckpointStore()
    entry = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-wf07resume1")
    action = paused["run"]["approval"]["action_id"]
    resumed = entry.resume(
        paused,
        {
            "action_id": action,
            "action_type": "experiment_execution",
            "decision": "approved",
            "decision_id": "decision-wf07-ok",
        },
    )
    assert resumed["run"]["lifecycle"] == "limited"
    assert resumed["run"]["resumed_from"] == paused["run"]["checkpoint_id"]
    assert resumed["experiment_executed"] is False


def test_resume_with_missing_input_refuses() -> None:
    checkpoint = create_checkpoint(
        _state(),
        policy=RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2),
        stage="gate",
        lifecycle="paused",
        run_id="run-wf07miss01",
        checkpoint_id="ckpt-wf07miss01",
        approval=_pending(action_type="experiment_execution", action_id="act-step-experiment"),
    )
    with pytest.raises(ValueError, match=APPROVAL_REQUIRED):
        resume_research(checkpoint, store=MemoryCheckpointStore(), decision=None)


def test_resume_with_unavailable_capability_refuses() -> None:
    checkpoint = _checkpoint(stage="refine", lifecycle="interrupted", run_id="run-wf07cap01", checkpoint_id="ckpt-wf07cap01")
    with pytest.raises(ValueError, match=CAPABILITY_UNAVAILABLE):
        resume_research(checkpoint, store=MemoryCheckpointStore(), executor=None)


def test_resume_with_changed_permissions_refuses() -> None:
    store = MemoryCheckpointStore()
    entry = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-wf07perm01")
    paused = {**paused, "permissions": {"envelope": "strict-a"}}
    action = paused["run"]["approval"]["action_id"]
                                                                                    
    checkpoint = store.load(paused["run"]["run_id"], paused["run"]["checkpoint_id"])
    with pytest.raises(ValueError, match=PERMISSIONS_CHANGED):
        resume_research(
            checkpoint,
            store=store,
            decision={
                "action_id": action,
                "action_type": "experiment_execution",
                "decision": "approved",
                "decision_id": "decision-wf07-perm",
            },
            permissions_prior={"envelope": "strict-a"},
            permissions_current={"envelope": "strict-b"},
        )


def test_resume_completed_run_refuses() -> None:
    checkpoint = _checkpoint(stage="finish", lifecycle="completed", run_id="run-wf07done01", checkpoint_id="ckpt-wf07done01")
    with pytest.raises(ValueError, match=RUN_NOT_RESUMABLE):
        resume_research(checkpoint, store=MemoryCheckpointStore(), decision=_decision())


def test_duplicate_resume_refuses() -> None:
    store = MemoryCheckpointStore()
    entry = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-wf07dup01")
    action = paused["run"]["approval"]["action_id"]
    decision = {
        "action_id": action,
        "action_type": "experiment_execution",
        "decision": "approved",
        "decision_id": "decision-wf07-dup",
    }
    entry.resume(paused, decision)
    with pytest.raises(ValueError, match=DUPLICATE_APPROVAL):
        entry.resume(paused, decision)


def test_file_store_survives_restart_between_pause_and_resume(tmp_path: Any) -> None:
    first = FileCheckpointStore(tmp_path)
    entry = _entry(_physics_outputs(), checkpoint_store=first, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-wf07file01")
    action = paused["run"]["approval"]["action_id"]
                                                        
    second = FileCheckpointStore(tmp_path)
    entry2 = _entry(_physics_outputs(), checkpoint_store=second, require_approval=True)
    resumed = entry2.resume(
        paused,
        {
            "action_id": action,
            "action_type": "experiment_execution",
            "decision": "approved",
            "decision_id": "decision-wf07-file",
        },
    )
    assert resumed["run"]["lifecycle"] == "limited"
    assert resumed["artifacts"]["method_development"] == paused["artifacts"]["method_development"]


def test_iv_and_ai_cannot_override_approval_pause() -> None:
    with pytest.raises(ValueError, match=APPROVAL_PAUSE_PROTECTED):
        refuse_automation_over_approval_pause(lifecycle="paused", stop_reason="awaiting_approval")
    decision = decide_iteration(
        verification_summary={"outcome_counts": {}},
        research_lifecycle="paused",
        research_stop_reason="awaiting_approval",
    )
    assert decision["action"] == REQUEST_HUMAN_REVIEW
    assert decision["stop"] is True
