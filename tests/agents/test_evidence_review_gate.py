"""E2.3 — Core evidence review gate for empty/failed/partial gather outcomes."""

from __future__ import annotations

from typing import Any, Callable

import pytest

from agents.research_checkpoint import (
    MISMATCHED_APPROVAL,
    ApprovalDecision,
    MemoryCheckpointStore,
    create_checkpoint,
    evidence_review_approval,
    evidence_review_placeholder_plan,
    resume_research,
)
from agents.research_graph import (
    _classify_gather_outcome,
    _needs_evidence_review,
    _route_after_gather,
)
from agents.research_refinement import RefinementPolicy
from tests.agents.test_research_graph import (
    _PLAN,
    _QUESTION,
    _graph,
    RecordingExecutor,
)


def _ok(tool: str, *, found: bool = True, paper: str = "p1", chunk: str = "c1") -> dict[str, Any]:
    return {
        "tool": tool,
        "ok": True,
        "result": {
            "ok": True,
            "found": found,
            "evidence": ([{"paper_id": paper, "chunk_id": chunk, "text": "hit"}] if found else []),
            "papers": ([{"id": paper}] if found and tool == "search_papers" else []),
            "error": None,
        },
        "error": None,
    }


def _fail(tool: str) -> dict[str, Any]:
    return {"tool": tool, "ok": False, "result": None, "error": "source unavailable"}


def _empty_core() -> list[dict[str, Any]]:
    return [
        _ok("search_papers", found=False),
        _ok("retrieve_evidence", found=False),
        _ok("query_research_graph", found=False),
    ]


def _failed_core() -> list[dict[str, Any]]:
    return [
        _ok("search_papers", found=True),
        _fail("retrieve_evidence"),
    ]


def _partial_core() -> list[dict[str, Any]]:
    return [
        _ok("search_papers", found=True),
        _ok("retrieve_evidence", found=True),
        _fail("query_research_graph"),
    ]


class _ScriptedTools:
    """Deterministic gather envelopes without FakeGraphRepository side effects."""

    def __init__(self, handler: Callable[[str, dict[str, Any]], dict[str, Any]]) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        envelope = self.handler(name, arguments)
        out = dict(envelope)
        out.setdefault("tool", name)
        return out


def _empty_handler(name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "tool": name,
        "ok": True,
        "result": {
            "ok": True,
            "found": False,
            "papers": [],
            "evidence": [],
            "relationships": [],
            "error": None,
        },
        "error": None,
    }


def _fail_retrieve_handler(name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "retrieve_evidence":
        return {
            "tool": name,
            "ok": True,
            "result": {"ok": False, "found": False, "evidence": [], "error": "retrieve failed"},
            "error": None,
        }
    if name == "search_papers":
        return {
            "tool": name,
            "ok": True,
            "result": {"ok": True, "found": True, "papers": [{"id": "p1"}], "error": None},
            "error": None,
        }
    return _empty_handler(name, _arguments)


def test_classify_empty_failed_partial() -> None:
    empty = _classify_gather_outcome(_empty_core(), core_failed=False)
    assert empty["status"] == "empty"
    assert empty["found_evidence"] is False
    assert empty["core_failed"] is False

                                                                          
    mixed = _classify_gather_outcome(_failed_core(), core_failed=True)
    assert mixed["status"] == "failed"
    assert mixed["found_evidence"] is False
    assert mixed["core_failed"] is True

    failed_only = _classify_gather_outcome([_fail("retrieve_evidence")], core_failed=True)
    assert failed_only["status"] == "failed"
    assert failed_only["found_evidence"] is False
    assert failed_only["core_failed"] is True

                                                                
    partial = _classify_gather_outcome(_partial_core(), core_failed=True)
    assert partial["status"] == "partial"
    assert partial["found_evidence"] is True
    assert partial["core_failed"] is True


def test_needs_evidence_review_matrix() -> None:
    empty = {"gather_outcome": {"status": "empty", "core_failed": False}}
    failed = {"gather_outcome": {"status": "failed", "core_failed": True}}
    partial_core = {"gather_outcome": {"status": "partial", "core_failed": True, "found_evidence": True}}
    optional_partial = {"gather_outcome": {"status": "partial", "core_failed": False, "found_evidence": True}}
    succeeded = {"gather_outcome": {"status": "succeeded", "core_failed": False}}

    assert _needs_evidence_review(empty, True) is True
    assert _needs_evidence_review(failed, True) is True
    assert _needs_evidence_review(partial_core, True) is True
    assert _needs_evidence_review(optional_partial, True) is False
    assert _needs_evidence_review(succeeded, True) is False
    assert _needs_evidence_review(empty, False) is False
    assert _route_after_gather({"evidence": _empty_core(), "error": None}) == "assess"
    assert _route_after_gather({"evidence": _failed_core(), "error": "Evidence gathering failed"}) == "finish"


def test_evidence_review_approval_purpose_and_context() -> None:
    state = {
        "question": _QUESTION,
        "run_id": "run-e23empty001",
        "evidence": _empty_core(),
        "gather_outcome": {"status": "empty", "core_failed": False, "found_evidence": False},
        "error": None,
    }
    approval = evidence_review_approval(state)
    assert approval is not None
    assert approval.action_type == "evidence_review"
    assert approval.status == "pending"
    assert approval.gather_outcome["status"] == "empty"
    assert approval.review_context["purpose"] == "evidence_review"
    assert approval.review_context["core_evidence_count"] == 0
    assert approval.evidence_references == []


def test_purpose_mismatch_rejected() -> None:
    state = {
        "question": _QUESTION,
        "run_id": "run-e23mismatch1",
        "evidence": _empty_core(),
        "gather_outcome": {"status": "empty", "core_failed": False},
        "research_task_plan": evidence_review_placeholder_plan(
            {"question": _QUESTION, "gather_outcome": {"status": "empty"}}
        ),
        "claims": [],
    }
    approval = evidence_review_approval(state)
    assert approval is not None
    store = MemoryCheckpointStore()
    checkpoint = create_checkpoint(
        state,
        policy=RefinementPolicy(max_rounds=1, max_tasks=1, max_planning_attempts=1, max_stalls=1),
        stage="gate",
        lifecycle="paused",
        run_id="run-e23mismatch1",
        approval=approval,
    )
    store.save(checkpoint)
    with pytest.raises(ValueError, match=MISMATCHED_APPROVAL):
        resume_research(
            checkpoint,
            store=store,
            decision=ApprovalDecision(
                action_id=approval.action_id,
                action_type="experiment_execution",
                decision="approved",
                decision_id="decision-e23mismatch",
            ),
            executor=object(),
        )


def test_empty_core_pauses_at_evidence_review(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    tools = _ScriptedTools(_empty_handler)
    recorded = RecordingExecutor(inner=tools)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN],
        recorded,
        checkpoint_store=store,
        require_approval=True,
        run_id="run-e23empty0001",
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["lifecycle"] == "paused"
    assert paused["status"] == "paused"
    assert paused["stop_reason"] == "awaiting_approval"
    assert paused["gather_outcome"]["status"] == "empty"
    assert paused["approval"]["action_type"] == "evidence_review"
    assert paused["approval"]["status"] == "pending"
    assert paused["approval"]["review_context"]["core_evidence_count"] == 0
    assert paused["research_task_plan"]["kind"] == "evidence_review"
    assert paused["claims"] == []
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    assert stored.lifecycle == "paused"
    assert stored.approval is not None
    assert stored.approval.action_type == "evidence_review"
    calls_before = len(recorded.calls)

    resumed = resume_research(
        stored,
        store=store,
        decision=ApprovalDecision(
            action_id=stored.approval.action_id,
            action_type="evidence_review",
            decision="approved",
            decision_id="decision-e23emptyack",
        ),
        executor=recorded,
    )
    assert resumed["lifecycle"] == "limited"
    assert resumed["stop_reason"] == "insufficient_evidence_acknowledged"
    assert resumed["gather_outcome"]["status"] == "empty"
    assert resumed["evidence_review"]["evidence_invented"] is False
    assert resumed["evidence_review"]["experiment_authorized"] is False
    assert resumed["evidence_review"]["grant_issued"] is False
    assert resumed["experiment_executed"] is False
    assert len(recorded.calls) == calls_before


def test_empty_without_approval_does_not_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    tools = _ScriptedTools(_empty_handler)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN],
        RecordingExecutor(inner=tools),
        require_approval=False,
        run_id="run-e23empty0002",
    )
    result = graph.invoke({"question": _QUESTION})
    assert result["lifecycle"] != "paused"
    assert result.get("approval") in (None, {})
    assert result.get("gather_outcome", {}).get("status") == "empty"


def test_reviewable_failure_pauses_and_preserves_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    tools = _ScriptedTools(_fail_retrieve_handler)
    recorded = RecordingExecutor(inner=tools)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN],
        recorded,
        checkpoint_store=store,
        require_approval=True,
        run_id="run-e23failed001",
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["lifecycle"] == "paused"
    assert paused["gather_outcome"]["status"] in {"failed", "partial"}
    assert paused["approval"]["action_type"] == "evidence_review"
    assert paused["approval"]["review_context"]["original_error"] == "Evidence gathering failed"
    assert paused["gather_outcome"]["core_failed"] is True
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    calls_before = len(recorded.calls)
    resumed = resume_research(
        stored,
        store=store,
        decision={
            "action_id": stored.approval.action_id,
            "action_type": "evidence_review",
            "decision": "approved",
            "decision_id": "decision-e23failack",
        },
        executor=recorded,
    )
    assert resumed["lifecycle"] == "limited"
    assert resumed["gather_outcome"]["status"] in {"failed", "partial"}
    assert resumed["evidence_review"]["original_gather_status"] in {"failed", "partial"}
    assert resumed["evidence_review"]["evidence_invented"] is False
    assert len(recorded.calls) == calls_before


def test_stop_decision_preserves_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    tools = _ScriptedTools(_empty_handler)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN],
        RecordingExecutor(inner=tools),
        checkpoint_store=store,
        require_approval=True,
        run_id="run-e23stop0001",
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["lifecycle"] == "paused"
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    stopped = resume_research(
        stored,
        store=store,
        decision={
            "action_id": stored.approval.action_id,
            "action_type": "evidence_review",
            "decision": "rejected",
            "decision_id": "decision-e23stop1",
        },
        executor=tools,
    )
    assert stopped["lifecycle"] == "rejected"
    assert stopped["stop_reason"] == "evidence_review_stopped"
    assert stopped["gather_outcome"]["status"] == "empty"
    assert stopped["evidence_review"]["grant_issued"] is False


def test_idempotent_decision_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    tools = _ScriptedTools(_empty_handler)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN],
        RecordingExecutor(inner=tools),
        checkpoint_store=store,
        require_approval=True,
        run_id="run-e23idem0001",
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["lifecycle"] == "paused"
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    decision = {
        "action_id": stored.approval.action_id,
        "action_type": "evidence_review",
        "decision": "approved",
        "decision_id": "decision-e23idem1",
    }
    first = resume_research(stored, store=store, decision=decision, executor=tools)
    assert first["lifecycle"] == "limited"
    with pytest.raises(ValueError):
        resume_research(stored, store=store, decision=decision, executor=tools)
