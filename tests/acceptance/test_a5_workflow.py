"""End-to-end acceptance for the bounded research workflow.

The graph and the SQLite persistence layer are the real implementations.
Scripted model outputs and local tool fixtures stand in only for the
external model and retrieval calls. These tests do not open PostgreSQL.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.research_checkpoint import MISMATCHED_APPROVAL, ApprovalDecision
from agents.research_refinement import RefinementPolicy
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import FingerprintConflict, LifecycleError, ResultNotPersisted
from persistence.manifest import build_run_manifest, validate_manifest
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService
from science.evaluation import evaluate_experiment
from tests.agents.test_research_checkpoint import _Spy
from tests.agents.test_research_graph import (
    _PLAN,
    _QUESTION,
    _graph,
    _matching_retrieval,
    _research_tail,
    RecordingExecutor,
)
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT, _SwitchingExecutor, _later_hit, _release
from tests.persistence.test_reproducible_runs import (
    _dispose,
    _evaluation_request,
    _prepared_checkpoint,
    _science_hypothesis,
    _service,
    _settings,
    _specification,
)

_REFERENCE = "lora_2021_chunk_001"


def test_successful_and_limited_runs_persist_terminal_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    completed = _invoke(
        monkeypatch,
        service,
        "run-a5success1",
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )
    assert completed["status"] == "completed"
    assert completed["lifecycle"] == "completed"
    assert completed["stop_reason"] == "no_actionable_tasks"
    assert completed["follow_up_executed"] is False
    assert completed["research_task_plan"]["experiment_executed"] is False
    assert completed["hypotheses"][0]["established"] is False
    _assert_terminal_row(service, "run-a5success1", "completed", "no_actionable_tasks")
    _dispose(factory)

    factory, service = _service(tmp_path / "limited")
    tail = _research_tail(_REFERENCE)
    limited = _invoke(
        monkeypatch,
        service,
        "run-a5limited1",
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve", "step-verify")],
        _SwitchingExecutor(_matching_retrieval("We propose low-rank adaptation."), _later_hit()),
        max_refinement_rounds=1,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=2,
    )
    assert limited["status"] == "limited"
    assert limited["stop_reason"] == "maximum_rounds_reached"
    assert limited["research_task_plan"]["experiment_executed"] is False
    _assert_terminal_row(service, "run-a5limited1", "limited", "maximum_rounds_reached")
    _dispose(factory)


def test_science_artifacts_persist_without_graph_execution(tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    policy = RefinementPolicy().model_dump()
    service.begin_run(
        run_id="run-a5science1",
        question=_QUESTION,
        configuration=service.run_configuration(policy),
        stage="plan",
    )
    service.repository.upsert_hypothesis("run-a5science1", _science_hypothesis())
    spec = _specification()
    simulation = service.execute_registered(
        "run-a5science1",
        "simulate_constant_acceleration",
        {"request_id": "sim-a5science1", "x0": 0.0, "v0": 0.0, "acceleration": 2.0, "duration": 1.0, "sample_count": 2},
        task_id="step-experiment",
    )
    request = _evaluation_request(spec)
    evaluation = evaluate_experiment({"request": request, "specification": spec})
    service.repository.upsert_specification("run-a5science1", spec)
    service.repository.upsert_evaluation("run-a5science1", evaluation.model_dump(mode="json"), task_id="step-experiment")
    artifacts = service.repository.list_artifacts("run-a5science1")
    assert artifacts["hypotheses"][0]["established"] is False
    assert artifacts["specifications"][0]["executed"] is False
    assert artifacts["computations"][0]["executed"] is True
    assert artifacts["evaluations"][0]["executed"] is True
    assert {link["relation"] for link in artifacts["provenance"]} >= {"part_of", "produced"}
    assert service.repository.get_run("run-a5science1")["configuration"]["experiment_execution_budget"] == 0
    manifest = build_run_manifest(
        run_id="run-a5science1",
        question=_QUESTION,
        configuration=service.run_configuration(policy),
        refinement_policy=policy,
        artifacts=artifacts,
    )
    agreement = verify_reproduction(manifest, manifest, scope="computation")
    rerun = service.compare_registered_rerun(
        "run-a5science1",
        "simulate_constant_acceleration",
        {"request_id": "sim-a5science1", "x0": 0.0, "v0": 0.0, "acceleration": 2.0, "duration": 1.0, "sample_count": 2},
        simulation["result"],
    )
    assert agreement["status"] == REPRODUCIBLE_CONFIGURATION
    assert agreement["execution_reproduced"] is False
    assert rerun["execution_reproduced"] is True
    assert len(service.repository.list_artifacts("run-a5science1")["computations"]) == 1
    _dispose(factory)


def test_restarted_resume_reaches_the_workflow_lifecycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    run_id = "run-a5resume001"
    paused = _invoke(
        monkeypatch,
        service,
        run_id,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        approval_request=_pending(),
    )
    assert paused["lifecycle"] == "paused"
    attempts = {task["task_id"]: task["attempts"] for task in paused["research_task_plan"]["tasks"]}
    manifest_fingerprint = service.repository.get_manifest(run_id)["fingerprint"]
    _dispose(factory)

    _reopened, restored = _service(tmp_path)
    with pytest.raises(FingerprintConflict):
        restored.resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint="ab" * 32,
            decision=_decision("experiment_execution"),
            executor=_Spy(),
        )
    assert restored.repository.get_run(run_id)["lifecycle"] == "paused"
    spy = _Spy()
    with pytest.raises(ValueError, match=MISMATCHED_APPROVAL):
        restored.resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=manifest_fingerprint,
            decision=_decision("experiment_execution"),
            executor=spy,
        )
    assert spy.calls == []
    resumed = restored.resume_persisted(
        run_id=run_id,
        checkpoint_id=paused["saved_checkpoint_id"],
        manifest_fingerprint=manifest_fingerprint,
        decision=_decision(),
        executor=spy,
    )
    stored = restored.repository.get_run(run_id)
    assert resumed["lifecycle"] == "completed"
    assert stored["lifecycle"] == "completed"
    assert stored["completed_at"] is not None
    assert stored["provenance"]["lifecycle_history"][0]["lifecycle"] == "paused"
    assert stored["provenance"]["lifecycle_history"][0]["stop_reason"] == "awaiting_approval"
    event = next(item for item in restored.repository.list_events(run_id) if item["status"] == "resumed")
    assert event["payload"]["prior_lifecycle"] == "paused"
    resumed_attempts = {task["task_id"]: task["attempts"] for task in resumed["research_task_plan"]["tasks"]}
    for task_id, count in attempts.items():
        assert resumed_attempts[task_id] == count
    assert resumed["action_executed"] is False
    assert resumed["research_task_plan"]["experiment_executed"] is False
    assert resumed["hypotheses"][0]["established"] is False
    calls = len(spy.calls)
    with pytest.raises(ValueError, match="Duplicate resume"):
        restored.resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=manifest_fingerprint,
            decision=_decision(),
            executor=spy,
        )
    assert len(spy.calls) == calls
    assert restored.repository.get_run(run_id)["lifecycle"] == "completed"
    _dispose(_reopened)


def test_interrupted_resume_keeps_history_and_matches_the_result(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    run_id = "run-a5interrupt"
    tail = _research_tail(_REFERENCE)
    interrupted = _invoke(
        monkeypatch,
        service,
        run_id,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *tail[:-1], _release(tail[-1], "step-retrieve", "step-verify")],
        _SwitchingExecutor(_matching_retrieval("We propose low-rank adaptation."), _later_hit()),
        max_refinement_rounds=2,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=2,
        max_stalls=2,
        interrupt_after_rounds=1,
    )
    assert interrupted["lifecycle"] == "interrupted"
    _dispose(factory)

    _reopened, restored = _service(tmp_path)
    manifest = restored.repository.get_manifest(run_id)
    resumed = restored.resume_persisted(
        run_id=run_id,
        checkpoint_id=interrupted["saved_checkpoint_id"],
        manifest_fingerprint=manifest["fingerprint"],
        executor=_Spy(),
    )
    stored = restored.repository.get_run(run_id)
    assert stored["lifecycle"] == resumed["lifecycle"]
    assert stored["lifecycle"] in {"completed", "limited"}
    assert stored["provenance"]["lifecycle_history"][0]["lifecycle"] == "interrupted"
    assert stored["provenance"]["lifecycle_history"][0]["stop_reason"] == "interrupted"
    tasks = {task["task_id"]: task for task in resumed["research_task_plan"]["tasks"]}
    assert tasks["step-retrieve"]["status"] == "completed"
    assert tasks["step-retrieve"]["attempts"] == 1
    assert resumed["research_task_plan"]["experiment_executed"] is False
    with pytest.raises(ValueError, match="Duplicate resume"):
        restored.resume_persisted(
            run_id=run_id,
            checkpoint_id=interrupted["saved_checkpoint_id"],
            manifest_fingerprint=manifest["fingerprint"],
            executor=_Spy(),
        )
    _dispose(_reopened)


def test_rejected_approval_persists_without_execution(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    run_id = "run-a5reject01"
    paused = _invoke(
        monkeypatch,
        service,
        run_id,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        approval_request=_pending(),
    )
    fingerprint = service.repository.get_manifest(run_id)["fingerprint"]
    _dispose(factory)
    reopened, restored = _service(tmp_path)
    decision = _decision()
    decision["decision"] = "rejected"
    decision["decision_id"] = "decision-a5reject"
    spy = _Spy()
    resumed = restored.resume_persisted(
        run_id=run_id,
        checkpoint_id=paused["saved_checkpoint_id"],
        manifest_fingerprint=fingerprint,
        decision=decision,
        executor=spy,
    )
    stored = restored.repository.get_run(run_id)
    assert resumed["lifecycle"] == "rejected"
    assert resumed["stop_reason"] == "approval_rejected"
    assert resumed["action_executed"] is False
    assert resumed["research_task_plan"]["experiment_executed"] is False
    assert spy.calls == []
    assert stored["lifecycle"] == "rejected"
    assert stored["stop_reason"] == "approval_rejected"
    assert stored["completed_at"] is not None
    assert stored["provenance"]["lifecycle_history"][0]["lifecycle"] == "paused"
    assert restored.repository.list_events(run_id)[-1]["status"] == "resumed"
    with pytest.raises(ValueError, match="Duplicate resume"):
        restored.resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=fingerprint,
            decision=decision,
            executor=spy,
        )
    assert restored.repository.get_run(run_id)["lifecycle"] == "rejected"
    _dispose(reopened)


def test_failures_do_not_report_a_durable_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    evidence_factory, evidence_service = _service(tmp_path / "evidence")
    evidence = _invoke(
        monkeypatch,
        evidence_service,
        "run-a5evidence1",
        [_PLAN],
        RecordingExecutor({"ok": False, "result": None, "error": "Tool is not configured"}),
    )
    assert evidence["error"] == "Evidence gathering failed"
    failed = evidence_service.repository.get_run("run-a5evidence1")
    assert failed["lifecycle"] == "failed"
    assert failed["completed_at"] is not None
    assert evidence_service.repository.list_events("run-a5evidence1")[-1]["status"] == "failed"
    assert evidence_service.repository.list_artifacts("run-a5evidence1")["hypotheses"] == []
    _dispose(evidence_factory)

    reference_factory, reference_service = _service(tmp_path / "reference")
    cited = _SYNTHESIS_WITH_AGREEMENT().model_copy(update={"evidence_references": ["missing_chunk"]})
    reference = _invoke(
        monkeypatch,
        reference_service,
        "run-a5reference",
        [_PLAN, cited],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )
    assert reference["error"] == "Invalid evidence reference"
    assert reference_service.repository.get_run("run-a5reference")["lifecycle"] == "failed"
    _dispose(reference_factory)

    conflict_factory, conflict_service = _service(tmp_path / "conflict")
    policy = RefinementPolicy().model_dump()
    conflict_service.begin_run(
        run_id="run-a5conflict",
        question=_QUESTION,
        configuration=conflict_service.run_configuration(policy),
        stage="plan",
    )
    seeded = build_run_manifest(
        run_id="run-a5conflict",
        question="A different question",
        configuration=conflict_service.run_configuration(policy),
        refinement_policy=policy,
    )
    conflict_service.repository.save_manifest("run-a5conflict", seeded)
    conflict = _invoke(
        monkeypatch,
        conflict_service,
        "run-a5conflict",
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
    )
    assert conflict["error"] == "persistence_unavailable"
    kept = conflict_service.repository.get_run("run-a5conflict")
    # Finish persistence failed closed: not a durable success, and not left
    # running after submit returns.
    assert kept["lifecycle"] == "failed"
    assert kept["lifecycle"] != "completed"
    assert kept["manifest_fingerprint"] == seeded["fingerprint"]
    _dispose(conflict_factory)

    intent_factory, intent_service = _service(tmp_path / "intent")
    intent_service.begin_run(
        run_id="run-a5uncertain",
        question=_QUESTION,
        configuration={"experiment_execution_budget": 0},
        stage="plan",
    )
    intent = intent_service.begin_computation(
        "run-a5uncertain",
        "verify_mathematics",
        {"request_id": "calc-a5uncertain", "expression": "2 + 3 * 4", "operations": ["numeric"]},
    )
    with pytest.raises(ResultNotPersisted):
        intent_service.complete_computation(
            "run-a5uncertain",
            {"result_id": "not-a-result"},
            intent_fingerprint=intent["fingerprint"],
        )
    assert intent_service.computation_outcome("run-a5uncertain", intent["fingerprint"]) == "uncertain"
    assert intent_service.repository.list_artifacts("run-a5uncertain")["computations"] == []
    _dispose(intent_factory)

    checkpoint_factory, checkpoint_service = _service(tmp_path / "checkpoint")
    checkpoint_service.begin_run(
        run_id="run-a5checkpoint",
        question=_QUESTION,
        configuration=checkpoint_service.run_configuration(policy),
        stage="plan",
    )
    payload = _prepared_checkpoint("run-a5checkpoint", "ckpt-a5checkpoint")
    checkpoint_service.repository.save_checkpoint(payload)
    conflicting = dict(payload)
    conflicting["fingerprint"] = "b" * 64
    with pytest.raises(FingerprintConflict):
        checkpoint_service.repository.save_checkpoint(conflicting)
    assert checkpoint_service.repository.load_checkpoint("run-a5checkpoint", "ckpt-a5checkpoint")["fingerprint"] == payload["fingerprint"]
    checkpoint_service.repository.transition_run("run-a5checkpoint", "interrupted", stage="refine", stop_reason="process_stopped")
    with pytest.raises(LifecycleError):
        checkpoint_service.repository.transition_run("run-a5checkpoint", "completed")
    preserved = checkpoint_service.repository.get_run("run-a5checkpoint")
    assert preserved["lifecycle"] == "interrupted"
    assert preserved["stop_reason"] == "process_stopped"
    assert "lifecycle_history" not in preserved["provenance"]
    _dispose(checkpoint_factory)


def _invoke(
    monkeypatch: pytest.MonkeyPatch,
    service: ResearchPersistenceService,
    run_id: str,
    outputs: list[Any],
    executor: Any,
    *,
    approval_request: dict[str, Any] | None = None,
    interrupt_after_rounds: int | None = None,
    max_refinement_rounds: int = 1,
    max_refinement_tasks: int = 2,
    max_refinement_planning_attempts: int = 1,
    max_stalls: int = 1,
) -> dict[str, Any]:
    graph, _model = _graph(
        monkeypatch,
        outputs,
        executor,
        checkpoint_store=SqlCheckpointStore(service.repository, durable=True),
        run_id=run_id,
        persistence=service,
        max_refinement_rounds=max_refinement_rounds,
        max_refinement_tasks=max_refinement_tasks,
        max_refinement_planning_attempts=max_refinement_planning_attempts,
        max_stalls=max_stalls,
    )
    state: dict[str, Any] = {"question": _QUESTION}
    if approval_request is not None:
        state["approval_request"] = approval_request
    if interrupt_after_rounds is not None:
        state["interrupt_after_rounds"] = interrupt_after_rounds
    return graph.invoke(state)


def _assert_terminal_row(service: ResearchPersistenceService, run_id: str, lifecycle: str, stop_reason: str) -> None:
    stored = service.repository.get_run(run_id)
    manifest = service.repository.get_manifest(run_id)
    validate_manifest(manifest)
    checkpoint = service.repository.load_checkpoint(run_id, stored["checkpoint_id"])
    artifacts = service.repository.list_artifacts(run_id)
    agreement = verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts, checkpoint=checkpoint)
    assert stored["lifecycle"] == lifecycle
    assert stored["stop_reason"] == stop_reason
    assert stored["completed_at"] is not None
    assert stored["configuration"]["experiment_execution_budget"] == 0
    assert checkpoint["lifecycle"] == lifecycle
    assert isinstance(checkpoint["uncertainty"], dict)
    assert "open_claim_ids" in checkpoint["uncertainty"]
    assert "The missing comparison has not been retrieved." in checkpoint["research_task_plan"]["unresolved_questions"]
    assert checkpoint["research_task_plan"]["experiment_executed"] is False
    assert _REFERENCE in checkpoint["citation_ids"]
    hypothesis = artifacts["hypotheses"][0]
    assert hypothesis["established"] is False
    assert hypothesis["kind"] == "proposed"
    assert _REFERENCE in hypothesis["payload"]["record"]["evidence_references"]
    assert _REFERENCE in hypothesis["unresolved_references"]
    assert agreement["status"] == REPRODUCIBLE_CONFIGURATION
    assert agreement["execution_reproduced"] is False
    assert service.repository.list_events(run_id)[-1]["status"] == lifecycle
    changed = dict(manifest["manifest"])
    changed["question"] = "A changed question"
    assert verify_reproduction(manifest, {"manifest": changed}, scope="computation")["status"] == "configuration_mismatch"


def _pending() -> dict[str, Any]:
    return {
        "action_id": "act-step-experiment",
        "action_type": "test_action",
        "rationale": "Record the decision without running code or an experiment.",
        "evidence_references": [_REFERENCE],
        "task_id": "step-experiment",
        "status": "pending",
    }


def _decision(action_type: str = "test_action") -> dict[str, str]:
    return ApprovalDecision(
        action_id="act-step-experiment",
        action_type=action_type,  # type: ignore[arg-type]
        decision="approved",
        decision_id="decision-a5accept",
    ).model_dump()
