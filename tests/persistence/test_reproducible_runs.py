"""Reproducible runs, opt-in persistence, and resume after reopening SQLite.

These tests use scripted models and local fixtures. They do not open
PostgreSQL, read environment files, or call a live model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agents.research_checkpoint import (
    CHECKPOINT_INCOMPATIBLE,
    MISMATCHED_APPROVAL,
    STALE_APPROVAL,
    UNKNOWN_APPROVAL,
    ApprovalDecision,
    ApprovalRequest,
    checkpoint_fingerprint,
    validate_checkpoint,
)
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import Hypothesis, HypothesisVariables
from agents.research_task_planner import partial_task_plan
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import FingerprintConflict, LifecycleError, PayloadInvalid, PersistenceUnavailable, RecordNotFound, ResultNotPersisted
from persistence.manifest import build_run_manifest, validate_manifest
from persistence.models import ResearchCheckpointRow, ResearchSpecificationRow
from persistence.repository import ResearchRunRepository, canonical_fingerprint
from persistence.reproduction import (
    ARTIFACT_INTEGRITY_FAILURE,
    CONFIGURATION_MISMATCH,
    INSUFFICIENT_METADATA,
    REPRODUCIBLE_CONFIGURATION,
    UNSUPPORTED_REPRODUCTION,
    verify_reproduction,
)
from persistence.service import ResearchPersistenceService
from persistence.sqlite import isolated_sqlite_factory
from science.evaluation import evaluate_experiment
from science.experiment_specification import generate_experiment_specification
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
from tests.persistence.test_research_runs import _checkpoint as _gate_checkpoint

_RUN = "run-a4gate0001"
_REFERENCE = "lora_2021_chunk_001"


def test_manifest_fingerprint_is_stable_and_distinct() -> None:
    policy = RefinementPolicy().model_dump()
    configuration = {
        "experiment_execution_budget": 0,
        "workflow_version": "b5.c5",
        "refinement_policy": policy,
    }
    first = build_run_manifest(
        run_id=_RUN,
        question=_QUESTION,
        configuration=configuration,
        refinement_policy=policy,
    )
    second = build_run_manifest(
        run_id=_RUN,
        question=_QUESTION,
        configuration=configuration,
        refinement_policy=policy,
    )
    body = dict(first["manifest"])
    shuffled = {key: body[key] for key in sorted(body, reverse=True)}

    assert first["fingerprint"] == second["fingerprint"]
    assert canonical_fingerprint(shuffled) == first["fingerprint"]
    assert "fingerprint" not in body
    validate_manifest(first)
    changed = build_run_manifest(
        run_id=_RUN,
        question="A different question",
        configuration=configuration,
        refinement_policy=policy,
    )
    assert changed["fingerprint"] != first["fingerprint"]
    assert first["manifest"]["model"] == {"status": "unavailable"}
    assert "model" in first["manifest"]["unavailable"]
    assert first["manifest"]["experiment_execution_budget"] == 0
    with pytest.raises(PayloadInvalid):
        build_run_manifest(
            run_id=_RUN,
            question=_QUESTION,
            configuration={"api_key": "secret", "experiment_execution_budget": 0, "refinement_policy": policy},
            refinement_policy=policy,
        )


def test_reproduction_distinguishes_mismatch_metadata_and_integrity() -> None:
    policy = RefinementPolicy().model_dump()
    configuration = {
        "experiment_execution_budget": 0,
        "workflow_version": "b5.c5",
        "refinement_policy": policy,
    }
    saved = build_run_manifest(
        run_id=_RUN,
        question=_QUESTION,
        configuration=configuration,
        refinement_policy=policy,
        artifacts={
            "specifications": [
                {
                    "fingerprint": "a" * 64,
                    "template_id": "constant_acceleration",
                    "template_version": "1",
                    "operation": "simulate_constant_acceleration",
                }
            ]
        },
        checkpoint={"checkpoint_id": "ckpt-a4integ01", "fingerprint": "d" * 64, "stage": "gate", "run_id": _RUN},
    )
    same = verify_reproduction(saved, saved, scope="computation")
    assert same["status"] == REPRODUCIBLE_CONFIGURATION
    assert same["execution_reproduced"] is False

    changed = dict(saved["manifest"])
    changed["question"] = "Another question"
    mismatch = verify_reproduction(saved, {"manifest": changed}, scope="computation")
    assert mismatch["status"] == CONFIGURATION_MISMATCH
    assert "question" in mismatch["differences"]

    missing = verify_reproduction(saved, saved, scope="full_research")
    assert missing["status"] == INSUFFICIENT_METADATA
    assert "corpus_sha256" in missing["missing"]
    assert missing["execution_reproduced"] is False

    broken = verify_reproduction(
        saved,
        saved,
        scope="resume",
        artifacts={"specifications": [], "computations": [], "evaluations": []},
        checkpoint={
            "fingerprint": saved["manifest"]["checkpoint_fingerprint"],
            "checkpoint_id": "ckpt-a4integ01",
            "run_id": _RUN,
            "stage": "gate",
        },
    )
    assert broken["status"] == ARTIFACT_INTEGRITY_FAILURE

    proposed = dict(saved["manifest"])
    proposed["workflow_version"] = "a5"
    assert verify_reproduction(saved, {"manifest": proposed}, scope="computation")["status"] == UNSUPPORTED_REPRODUCTION
    proposed = dict(saved["manifest"])
    proposed["resumable_stage"] = "plan"
    assert verify_reproduction(saved, {"manifest": proposed}, scope="resume")["status"] == UNSUPPORTED_REPRODUCTION


def test_required_persistence_does_not_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    service = ResearchPersistenceService(None, enabled=True)
    with pytest.raises(PersistenceUnavailable):
        service.begin_run(run_id=_RUN, question=_QUESTION, configuration={"experiment_execution_budget": 0})
    graph, _model = _graph(
        monkeypatch,
        [_PLAN],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        persistence=service,
        require_approval=True,
        run_id=_RUN,
    )
    result = graph.invoke({"question": _QUESTION})
    assert result["error"] == "persistence_unavailable"
    assert result["lifecycle"] == "failed"
    assert result.get("status") != "paused"


def test_graph_pause_resumes_after_sqlite_reopen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    policy = RefinementPolicy().model_dump()
    service.begin_run(
        run_id=_RUN,
        question=_QUESTION,
        configuration=service.run_configuration(policy),
        stage="plan",
    )
    service.repository.upsert_hypothesis(_RUN, _science_hypothesis())
    spec = _specification()
    simulation = service.execute_registered(
        _RUN,
        "simulate_constant_acceleration",
        {
            "request_id": "sim-a4gate0001",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
        },
        task_id="step-experiment",
    )
    evaluation_request = _evaluation_request(spec)
    evaluation = evaluate_experiment({"request": evaluation_request, "specification": spec})
    assert evaluation.status == "completed"
    service.repository.upsert_specification(_RUN, spec)
    service.repository.upsert_evaluation(_RUN, evaluation.model_dump(mode="json"), task_id="step-experiment")
    replayed = service.execute_registered(
        _RUN,
        "simulate_constant_acceleration",
        {
            "request_id": "sim-a4gate0001",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
        },
        task_id="step-experiment",
    )
    assert replayed["stored"]["replayed"] is True

    store = SqlCheckpointStore(service.repository, durable=True)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        checkpoint_store=store,
        require_approval=True,
        run_id=_RUN,
        persistence=service,
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["status"] == "paused"
    assert paused["lifecycle"] == "paused"
    assert paused["hypotheses"][0]["established"] is False
    assert paused["research_task_plan"]["experiment_executed"] is False
    assert paused["approval"]["status"] == "pending"
    attempts = {task["task_id"]: task["attempts"] for task in paused["research_task_plan"]["tasks"]}
    _dispose(factory)

    reopened, restored = _service(tmp_path)
    run = restored.repository.get_run(_RUN)
    manifest = restored.repository.get_manifest(_RUN)
    validate_manifest(manifest)
    checkpoint = restored.repository.load_checkpoint(_RUN, paused["saved_checkpoint_id"])
    validate_checkpoint(checkpoint)
    artifacts = restored.repository.list_artifacts(_RUN)
    assert run["lifecycle"] == "paused"
    assert run["manifest_fingerprint"] == manifest["fingerprint"]
    assert manifest["fingerprint"] != checkpoint["fingerprint"]
    assert manifest["fingerprint"] != spec["reproducibility"]["fingerprint"]
    assert {item["hypothesis_id"]: item["established"] for item in artifacts["hypotheses"]} == {
        "hypothesis-001": False,
        "hypothesis-002": False,
    }
    assert artifacts["specifications"][0]["executed"] is False
    assert any(link["relation"] == "produced" for link in artifacts["provenance"])
    assert run["configuration"]["experiment_execution_budget"] == 0

    spy = _Spy()
    with pytest.raises(ValueError, match=MISMATCHED_APPROVAL):
        restored.resume_persisted(
            run_id=_RUN,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=manifest["fingerprint"],
            decision=_decision("test_action"),
            executor=spy,
        )
    assert spy.calls == []
    resumed = restored.resume_persisted(
        run_id=_RUN,
        checkpoint_id=paused["saved_checkpoint_id"],
        manifest_fingerprint=manifest["fingerprint"],
        decision=_decision(),
        executor=spy,
    )
    resumed_attempts = {task["task_id"]: task["attempts"] for task in resumed["research_task_plan"]["tasks"]}
    assert resumed["lifecycle"] == "limited"
    assert resumed["action_executed"] is False
    assert resumed["research_task_plan"]["experiment_executed"] is False
    assert resumed["research_task_plan"]["hypotheses_established"] is False
    assert resumed["policy"]["experiment_execution_budget"] == 0
    for task_id, attempt_count in attempts.items():
        if attempt_count:
            assert resumed_attempts[task_id] >= attempt_count
    calls_after_resume = len(spy.calls)
    with pytest.raises(ValueError, match="Duplicate resume"):
        restored.resume_persisted(
            run_id=_RUN,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=manifest["fingerprint"],
            decision=_decision(),
            executor=spy,
        )
    assert len(spy.calls) == calls_after_resume
    finished = restored.repository.get_run(_RUN)
    assert finished["lifecycle"] == "limited"
    hypotheses = restored.repository.list_artifacts(_RUN)["hypotheses"]
    assert all(item["established"] is False for item in hypotheses)
    configuration = verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts, checkpoint=checkpoint)
    assert configuration["status"] == REPRODUCIBLE_CONFIGURATION
    assert configuration["execution_reproduced"] is False
    rerun = restored.compare_registered_rerun(
        _RUN,
        "simulate_constant_acceleration",
        {
            "request_id": "sim-a4gate0001",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
        },
        simulation["result"],
    )
    evaluation_rerun = restored.compare_evaluation_rerun(
        _RUN,
        evaluation_request,
        spec,
        evaluation.model_dump(mode="json"),
    )
    assert rerun["execution_reproduced"] is True
    assert evaluation_rerun["execution_reproduced"] is True
    assert rerun["cross_platform_bitwise_reproducibility"] is False
    events = restored.repository.list_events(_RUN)
    assert [event["status"] for event in events if event["event_type"] == "reproduction_rerun"] == ["matched", "matched"]
    assert len([item for item in restored.repository.list_artifacts(_RUN)["computations"] if item["operation"] == "simulate_constant_acceleration"]) == 1
    _dispose(reopened)


def test_graph_interruption_resumes_after_sqlite_reopen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path / "refine")
    policy = RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2)
    run_id = "run-a4refine01"
    service.begin_run(
        run_id=run_id,
        question=_QUESTION,
        configuration=service.run_configuration(policy.model_dump()),
        stage="plan",
    )
    graph, _model = _graph(
        monkeypatch,
        [
            _PLAN,
            _SYNTHESIS_WITH_AGREEMENT(),
            *_research_tail(_REFERENCE)[:-1],
            _release(_research_tail(_REFERENCE)[-1], "step-retrieve", "step-verify"),
        ],
        _SwitchingExecutor(_matching_retrieval("We propose low-rank adaptation."), _later_hit()),
        max_refinement_rounds=2,
        max_refinement_tasks=2,
        max_refinement_planning_attempts=2,
        max_stalls=2,
        checkpoint_store=SqlCheckpointStore(service.repository, durable=True),
        run_id=run_id,
        persistence=service,
    )
    interrupted = graph.invoke({"question": _QUESTION, "interrupt_after_rounds": 1})
    tasks = {task["task_id"]: task for task in interrupted["research_task_plan"]["tasks"]}
    assert interrupted["lifecycle"] == "interrupted"
    assert tasks["step-retrieve"]["status"] == "completed"
    assert tasks["step-retrieve"]["attempts"] == 1
    assert tasks["step-verify"]["attempts"] == 0
    _dispose(factory)

    _reopened, restored = _service(tmp_path / "refine")
    manifest = restored.repository.get_manifest(run_id)
    spy = _Spy()
    resumed = restored.resume_persisted(
        run_id=run_id,
        checkpoint_id=interrupted["saved_checkpoint_id"],
        manifest_fingerprint=manifest["fingerprint"],
        executor=spy,
    )
    resumed_tasks = {task["task_id"]: task for task in resumed["research_task_plan"]["tasks"]}
    assert resumed_tasks["step-retrieve"]["status"] == "completed"
    assert resumed_tasks["step-retrieve"]["attempts"] == 1
    assert resumed["research_task_plan"]["experiment_executed"] is False
    assert resumed["hypotheses"][0]["established"] is False
    calls = len(spy.calls)
    with pytest.raises(ValueError, match="Duplicate resume"):
        restored.resume_persisted(
            run_id=run_id,
            checkpoint_id=interrupted["saved_checkpoint_id"],
            manifest_fingerprint=manifest["fingerprint"],
            executor=spy,
        )
    assert len(spy.calls) == calls


def test_c1_and_c3_reruns_are_compared_separately(tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    policy = RefinementPolicy().model_dump()
    service.begin_run(run_id=_RUN, question=_QUESTION, configuration=service.run_configuration(policy), stage="plan")
    service.repository.upsert_hypothesis(_RUN, _science_hypothesis())
    request = {"request_id": "calc-a4rerun01", "expression": "2 + 3 * 4", "operations": ["numeric"]}
    mathematics = service.execute_registered(_RUN, "verify_mathematics", request)
    assert mathematics["result"]["executed"] is True
    assert mathematics["result"]["status"] == "completed"
    spec = _specification()
    assert spec["executed"] is False
    service.repository.upsert_specification(_RUN, spec)
    rerun = service.compare_registered_rerun(_RUN, "verify_mathematics", request, mathematics["result"])
    fresh = generate_experiment_specification({"state": _science_state(), "request": {
        "specification_id": "spec-a4gate0001",
        "hypothesis_id": "hypothesis-002",
        "task_id": "step-experiment",
        "template_id": "constant_acceleration",
        "planned_settings": _settings(),
    }})
    assert fresh.specification is not None
    assert fresh.specification.reproducibility.fingerprint == spec["reproducibility"]["fingerprint"]
    service.repository.record_event(
        _RUN,
        "reproduction_rerun",
        "matched",
        fingerprint=spec["reproducibility"]["fingerprint"],
        payload={
            "operation": "generate_experiment_specification",
            "execution_reproduced": True,
            "configuration_agreement_is_not_execution": True,
            "cross_platform_bitwise_reproducibility": False,
        },
    )
    artifacts = service.repository.list_artifacts(_RUN)
    assert len(artifacts["computations"]) == 1
    assert len(artifacts["specifications"]) == 1
    assert artifacts["specifications"][0]["executed"] is False
    assert rerun["execution_reproduced"] is True
    assert rerun["configuration_agreement_is_not_execution"] is True
    manifest = build_run_manifest(
        run_id=_RUN,
        question=_QUESTION,
        configuration=service.run_configuration(policy),
        refinement_policy=policy,
        artifacts=artifacts,
    )
    agreement = verify_reproduction(manifest, manifest, scope="computation")
    assert agreement["status"] == REPRODUCIBLE_CONFIGURATION
    assert agreement["execution_reproduced"] is False
    _dispose(factory)


def test_uncertain_computation_is_not_rerun(tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    service.begin_run(run_id=_RUN, question=_QUESTION, configuration={"experiment_execution_budget": 0}, stage="plan")
    intent = service.begin_computation(
        _RUN,
        "verify_mathematics",
        {"request_id": "calc-a4uncertain", "expression": "2 + 3 * 4", "operations": ["numeric"]},
    )
    assert service.computation_outcome(_RUN, intent["fingerprint"]) == "uncertain"
    _dispose(factory)
    _reopened, restored = _service(tmp_path)
    assert restored.computation_outcome(_RUN, intent["fingerprint"]) == "uncertain"
    assert restored.repository.list_artifacts(_RUN)["computations"] == []
    with pytest.raises(ResultNotPersisted) as caught:
        restored.complete_computation(
            _RUN,
            {"result_id": "not-a-result", "operation": "verify_mathematics"},
            intent_fingerprint=intent["fingerprint"],
        )
    assert caught.value.result["result_id"] == "not-a-result"
    assert restored.computation_outcome(_RUN, intent["fingerprint"]) == "uncertain"
    assert restored.repository.list_artifacts(_RUN)["computations"] == []


def test_conflicts_rollback_corruption_and_missing_artifacts(tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    policy = RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2).model_dump()
    configuration = service.run_configuration(policy)
    _boundary(service, "run-a4failure1", "ckpt-a4failure1", policy, configuration)
    checkpoint = _prepared_checkpoint("run-a4failure1", "ckpt-a4failure1")
    manifest = service.repository.get_manifest("run-a4failure1")
    conflicting = dict(checkpoint)
    conflicting["fingerprint"] = "b" * 64
    with pytest.raises(FingerprintConflict):
        service.repository.save_resumable_boundary(
            "run-a4failure1",
            manifest,
            conflicting,
            "paused",
            "gate",
            "awaiting_approval",
            [{"hypothesis_id": "hypothesis-003", "kind": "proposed", "established": False, "record": {"hypothesis": "A new statement."}}],
        )
    with pytest.raises(RecordNotFound):
        service.repository.get_artifact("run-a4failure1", "hypothesis", "hypothesis-003")
    stored = service.repository.get_artifact("run-a4failure1", "hypothesis", "hypothesis-002")
    assert stored["established"] is False
    with pytest.raises(FingerprintConflict):
        service.resume_persisted(
            run_id="run-a4failure1",
            checkpoint_id=checkpoint["checkpoint_id"],
            manifest_fingerprint="c" * 64,
            decision=_decision(),
        )

    stale = _prepared_checkpoint("run-a4stale001", "ckpt-a4stale001")
    stale["superseded_action_ids"] = ["act-step-experiment"]
    stale["fingerprint"] = checkpoint_fingerprint(stale)
    validate_checkpoint(stale)
    _boundary(service, "run-a4stale001", "ckpt-a4stale001", policy, configuration, checkpoint=stale)
    with pytest.raises(ValueError, match=STALE_APPROVAL):
        service.resume_persisted(
            run_id="run-a4stale001",
            checkpoint_id=stale["checkpoint_id"],
            manifest_fingerprint=service.repository.get_manifest("run-a4stale001")["fingerprint"],
            decision=_decision(),
        )

    _boundary(service, "run-a4corrupt1", "ckpt-a4corrupt1", policy, configuration)
    corrupt_manifest = service.repository.get_manifest("run-a4corrupt1")
    with service.repository.session_factory.begin() as session:
        row = session.get(ResearchCheckpointRow, ("run-a4corrupt1", "ckpt-a4corrupt1"))
        assert row is not None
        payload = dict(row.payload)
        payload["question"] = "tampered"
        row.payload = payload
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        service.resume_persisted(
            run_id="run-a4corrupt1",
            checkpoint_id="ckpt-a4corrupt1",
            manifest_fingerprint=corrupt_manifest["fingerprint"],
            decision=_decision(),
        )

    spec = _specification()
    service.begin_run(run_id="run-a4missing1", question=_QUESTION, configuration=configuration, stage="plan")
    service.repository.upsert_specification("run-a4missing1", spec)
    missing_checkpoint = _prepared_checkpoint("run-a4missing1", "ckpt-a4missing1")
    missing_manifest = build_run_manifest(
        run_id="run-a4missing1",
        question=_QUESTION,
        configuration=configuration,
        refinement_policy=policy,
        artifacts=service.repository.list_artifacts("run-a4missing1"),
        checkpoint=missing_checkpoint,
    )
    service.repository.save_resumable_boundary(
        "run-a4missing1",
        missing_manifest,
        missing_checkpoint,
        "paused",
        "gate",
        "awaiting_approval",
    )
    with service.repository.session_factory.begin() as session:
        session.delete(session.get(ResearchSpecificationRow, ("run-a4missing1", spec["specification_id"])))
    with pytest.raises(ValueError, match=ARTIFACT_INTEGRITY_FAILURE):
        service.resume_persisted(
            run_id="run-a4missing1",
            checkpoint_id="ckpt-a4missing1",
            manifest_fingerprint=missing_manifest["fingerprint"],
            decision=_decision(),
        )
    _dispose(factory)


def test_terminal_run_and_unknown_approval_are_rejected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    factory, service = _service(tmp_path)
    policy = RefinementPolicy().model_dump()
    run_id = "run-a4terminal1"
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=service.run_configuration(policy), stage="plan")
    store = SqlCheckpointStore(service.repository, durable=True)
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        checkpoint_store=store,
        require_approval=True,
        run_id=run_id,
        persistence=service,
    )
    paused = graph.invoke({"question": _QUESTION})
    manifest = service.repository.get_manifest(run_id)
    with pytest.raises(ValueError, match=UNKNOWN_APPROVAL):
        service.resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=manifest["fingerprint"],
            decision=_decision(action_id="act-unknown"),
            executor=_Spy(),
        )
    service.repository.transition_run(run_id, "rejected", stage="gate", stop_reason="approval_rejected")
    with pytest.raises(LifecycleError, match="terminal"):
        service.resume_persisted(
            run_id=run_id,
            checkpoint_id=paused["saved_checkpoint_id"],
            manifest_fingerprint=manifest["fingerprint"],
            decision=_decision(),
            executor=_Spy(),
        )
    _dispose(factory)


def _service(path: Path) -> tuple[Any, ResearchPersistenceService]:
    path.mkdir(parents=True, exist_ok=True)
    url = "sqlite:///" + str(path / "research.sqlite").replace("\\", "/")
    factory, _label = isolated_sqlite_factory(url)
    return factory, ResearchPersistenceService(ResearchRunRepository(factory, backend_label="sqlite-file"), enabled=True)


def _dispose(factory: Any) -> None:
    factory.kw["bind"].dispose()


def _decision(action_type: str = "experiment_execution", action_id: str = "act-step-experiment") -> dict[str, str]:
    return ApprovalDecision(
        action_id=action_id,
        action_type=action_type,
        decision="approved",
        decision_id="decision-a4gate",
    ).model_dump()


def _specification() -> dict[str, Any]:
    result = generate_experiment_specification(
        {
            "state": _science_state(),
            "request": {
                "specification_id": "spec-a4gate0001",
                "hypothesis_id": "hypothesis-002",
                "task_id": "step-experiment",
                "template_id": "constant_acceleration",
                "planned_settings": _settings(),
            },
        }
    )
    assert result.specification is not None
    return result.specification.model_dump(mode="json")


def _evaluation_request(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_id": "eval-a4gate0001",
        "specification_id": spec["specification_id"],
        "specification_fingerprint": spec["reproducibility"]["fingerprint"],
        "template_id": spec["template_id"],
        "template_version": spec["template_version"],
        "simulator_version": spec["operation_version"],
        "baseline": spec["baseline"],
        "candidate": spec["planned_settings"],
        "metrics": ["final_position", "final_velocity"],
        "sensitivity": None,
        "uncertainty": None,
    }


def _science_state() -> dict[str, Any]:
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    for task in plan["tasks"]:
        if task.get("task_id") == "step-experiment":
            task["hypothesis_id"] = "hypothesis-002"
    return {
        "question": _QUESTION,
        "run_id": _RUN,
        "hypotheses": [_science_hypothesis()],
        "claims": [
            {
                "claim_id": "claim-001",
                "support_status": "contested",
                "supporting_references": [_REFERENCE],
                "contradicting_references": ["qlora_2023_chunk_001"],
                "unresolved_references": ["gap_chunk_001"],
            }
        ],
        "evidence": [
            {"chunk_id": _REFERENCE, "text": "A retrieved passage."},
            {"chunk_id": "qlora_2023_chunk_001", "text": "A second passage."},
            {"chunk_id": "gap_chunk_001", "text": "A third passage."},
        ],
        "research_task_plan": plan,
    }


def _science_hypothesis() -> dict[str, Any]:
    return {
        "hypothesis_id": "hypothesis-002",
        "kind": "proposed",
        "established": False,
        "record": Hypothesis(
            hypothesis="Under constant acceleration, position follows the closed form.",
            motivation="The analytical model gives a definite position and velocity.",
            proposed_method="simulate_constant_acceleration",
            variables=HypothesisVariables(
                independent=["acceleration"],
                dependent=["position", "velocity"],
                controlled=["x0", "v0", "duration", "sample_count"],
            ),
            assumptions=["Acceleration is constant."],
            predictions=["Final velocity changes in proportion to acceleration."],
            failure_conditions=["A sample differs from the closed form by more than the tolerance."],
            evidence_references=[_REFERENCE, "qlora_2023_chunk_001", "gap_chunk_001"],
        ).model_dump(),
    }


def _settings() -> list[dict[str, Any]]:
    return [
        {"name": "x0", "value": 0, "unit": "m"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": 2, "unit": "m/s^2"},
        {"name": "duration", "value": 1, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ]


def _prepared_checkpoint(run_id: str, checkpoint_id: str, **changes: Any) -> dict[str, Any]:
    checkpoint = _gate_checkpoint().model_dump(mode="json")
    checkpoint["run_id"] = run_id
    checkpoint["checkpoint_id"] = checkpoint_id
    checkpoint.update(changes)
    checkpoint["fingerprint"] = checkpoint_fingerprint(checkpoint)
    validate_checkpoint(checkpoint)
    return checkpoint


def _boundary(
    service: ResearchPersistenceService,
    run_id: str,
    checkpoint_id: str,
    policy: dict[str, Any],
    configuration: dict[str, Any],
    checkpoint: dict[str, Any] | None = None,
) -> dict[str, Any]:
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=configuration, stage="plan")
    payload = checkpoint or _prepared_checkpoint(run_id, checkpoint_id)
    manifest = build_run_manifest(
        run_id=run_id,
        question=_QUESTION,
        configuration=configuration,
        refinement_policy=policy,
        checkpoint=payload,
    )
    service.repository.save_resumable_boundary(
        run_id,
        manifest,
        payload,
        "paused",
        "gate",
        "awaiting_approval",
        [_science_hypothesis()],
    )
    return manifest
