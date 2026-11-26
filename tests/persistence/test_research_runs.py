"""Research-run persistence on an isolated SQLite database.

These tests do not open PostgreSQL and do not read environment variables.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from agents.research_checkpoint import (
    CHECKPOINT_INCOMPATIBLE,
    ApprovalRequest,
    FileCheckpointStore,
    MemoryCheckpointStore,
    create_checkpoint,
)
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import Hypothesis, HypothesisVariables, ResearchClaim
from agents.research_task_planner import partial_task_plan
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import (
    DatabaseWriteError,
    FingerprintConflict,
    LifecycleError,
    PayloadInvalid,
    PersistenceUnavailable,
    RecordNotFound,
)
from persistence.models import ResearchHypothesisRow, ResearchRunRow
from persistence.repository import ResearchRunRepository
from persistence.service import ResearchPersistenceService
from persistence.sqlite import isolated_sqlite_factory
from science.evaluation import evaluate_experiment
from science.experiment_specification import generate_experiment_specification
from science.registry import run_registered_computation

_RUN = "run-a3000001"
_OTHER = "run-a3000002"
_QUESTION = "How does constant acceleration change position and velocity?"
_REFERENCE = "lora_2021_chunk_001"


def _repository(url: str) -> tuple[ResearchRunRepository, str]:
    factory, label = isolated_sqlite_factory(url)
    return ResearchRunRepository(factory, backend_label=label), label


def _memory_repo() -> ResearchRunRepository:
    repository, _label = _repository("sqlite://")
    return repository


def _run(run_id: str = _RUN, **updates: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "run_id": run_id,
        "question": _QUESTION,
        "configuration": {"experiment_execution_budget": 0, "template_id": "constant_acceleration"},
        "stage": "plan",
    }
    payload.update(updates)
    return payload


def _hypothesis(**updates: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "hypothesis_id": "hypothesis-001",
        "kind": "proposed",
        "established": False,
        "task_id": "step-experiment",
        "supporting_references": [_REFERENCE],
        "contradicting_references": ["qlora_2023_chunk_001"],
        "unresolved_references": ["gap_chunk_001"],
        "record": {
            "hypothesis": "Under constant acceleration, position follows the closed form.",
            "evidence_references": [_REFERENCE, "qlora_2023_chunk_001", "gap_chunk_001"],
        },
    }
    payload.update(updates)
    return payload


def _specification(fingerprint: str = "a" * 64) -> dict[str, object]:
    return {
        "specification_id": "spec-a3000001",
        "schema_version": 1,
        "task_id": "step-experiment",
        "template_id": "constant_acceleration",
        "template_version": "1",
        "operation": "simulate_constant_acceleration",
        "operation_version": "c2.1",
        "executed": False,
        "reproducibility": {"fingerprint": fingerprint},
    }


def test_sqlite_helper_refuses_postgresql() -> None:
    with pytest.raises(PersistenceUnavailable):
        isolated_sqlite_factory("postgresql+psycopg://localhost/arc")


def test_run_creation_retrieval_and_lifecycle(tmp_path: Path) -> None:
    repository, label = _repository(f"sqlite:///{tmp_path / 'runs.sqlite'}")
    created = repository.create_run(_run())
    assert created["lifecycle"] == "running"
    assert created["completed_at"] is None
    assert created["persisted_result_is_scientific_validation"] is False
    assert label == "sqlite-file"
    loaded = repository.get_run(_RUN)
    assert loaded["configuration_fingerprint"] == created["configuration_fingerprint"]
    assert loaded["question"] == _QUESTION

    paused = repository.transition_run(_RUN, "paused", stage="gate", stop_reason="awaiting_approval")
    assert paused["lifecycle"] == "paused"
    assert paused["completed_at"] is None
    with pytest.raises(LifecycleError):
        repository.transition_run(_RUN, "completed", stage="finish")
    running = repository.transition_run(_RUN, "running", stage="refine")
    assert running["lifecycle"] == "running"
    finished = repository.transition_run(_RUN, "limited", stage="finish", stop_reason="experiment_execution_unavailable")
    assert finished["lifecycle"] == "limited"
    assert finished["completed_at"] is not None
    with pytest.raises(LifecycleError):
        repository.transition_run(_RUN, "completed")
    with pytest.raises(RecordNotFound):
        repository.get_run("run-a3000099")


def test_interrupted_run_is_not_completed() -> None:
    repository = _memory_repo()
    repository.create_run(_run())
    interrupted = repository.transition_run(_RUN, "interrupted", stage="refine", stop_reason="process_stopped")
    assert interrupted["lifecycle"] == "interrupted"
    assert interrupted["completed_at"] is None
    with pytest.raises(LifecycleError):
        repository.transition_run(_RUN, "completed")


def test_hypothesis_stays_proposed_and_references_round_trip() -> None:
    repository = _memory_repo()
    repository.create_run(_run())
    stored = repository.upsert_hypothesis(_RUN, _hypothesis())
    assert stored["kind"] == "proposed"
    assert stored["established"] is False
    assert stored["supporting_references"] == [_REFERENCE]
    assert stored["contradicting_references"] == ["qlora_2023_chunk_001"]
    assert stored["unresolved_references"] == ["gap_chunk_001"]
    replayed = repository.upsert_hypothesis(_RUN, _hypothesis())
    assert replayed["replayed"] is True
    changed = _hypothesis()
    changed["record"] = {"hypothesis": "A different statement."}
    with pytest.raises(FingerprintConflict):
        repository.upsert_hypothesis(_RUN, changed)
    fetched = repository.get_artifact(_RUN, "hypothesis", "hypothesis-001")
    assert fetched["established"] is False
    assert fetched["payload"]["record"]["hypothesis"].startswith("Under constant")


def test_specification_computation_and_evaluation_are_linked() -> None:
    repository = _memory_repo()
    repository.create_run(_run())
    mathematics = run_registered_computation(
        "verify_mathematics",
        {"request_id": "calc-a3000001", "expression": "2 + 3 * 4", "operations": ["numeric"]},
    ).model_dump(mode="json")
    mathematics["operation"] = "verify_mathematics"
    simulation = run_registered_computation(
        "simulate_constant_acceleration",
        {
            "request_id": "sim-a3000001",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
        },
    ).model_dump(mode="json")
    simulation["operation"] = "simulate_constant_acceleration"
    spec = _live_specification()
    evaluation = _live_evaluation(spec)
    repository.upsert_specification(_RUN, spec)
    repository.record_computation_with_provenance(_RUN, mathematics, task_id="step-experiment")
    repository.record_computation_with_provenance(_RUN, simulation, task_id="step-experiment")
    repository.upsert_evaluation(_RUN, evaluation, task_id="step-experiment")
    failed = repository.upsert_computation(
        _RUN,
        {
            "result_id": "simres-a3fail001",
            "request_id": "sim-a3fail001",
            "schema_version": 1,
            "operation": "simulate_constant_acceleration",
            "executed": False,
            "status": "failed",
            "errors": [{"code": "simulation_failed", "message": "Simulation did not complete"}],
            "samples": [],
        },
    )
    assert failed["executed"] is False
    assert failed["errors"][0]["code"] == "simulation_failed"
    artifacts = repository.list_artifacts(_RUN)
    assert [item["hypothesis_id"] for item in artifacts["hypotheses"]] == []
    assert artifacts["specifications"][0]["fingerprint"] == spec["reproducibility"]["fingerprint"]
    assert artifacts["specifications"][0]["executed"] is False
    operations = {item["operation"] for item in artifacts["computations"]}
    assert operations == {"verify_mathematics", "simulate_constant_acceleration"}
    math_row = next(item for item in artifacts["computations"] if item["operation"] == "verify_mathematics")
    assert math_row["executed"] is True
    assert math_row["payload"]["numeric"]["samples"][0]["left"] == 14
    assert math_row["task_id"] == "step-experiment"
    stored_evaluation = artifacts["evaluations"][0]
    assert stored_evaluation["specification_fingerprint"] == spec["reproducibility"]["fingerprint"]
    assert len({stored_evaluation["specification_fingerprint"], stored_evaluation["request_fingerprint"], stored_evaluation["result_fingerprint"]}) == 3
    assert stored_evaluation["payload"]["hypothesis_established"] is False
    relations = {item["artifact_type"] for item in artifacts["provenance"]}
    assert "computation" in relations
    assert "evaluation" in relations
    assert "specification" in relations
    with pytest.raises(RecordNotFound):
        repository.upsert_evaluation(_OTHER, evaluation)
    repository.create_run(_run(_OTHER))
    with pytest.raises(PayloadInvalid):
        repository.upsert_evaluation(_OTHER, evaluation)


def test_transaction_rolls_back_when_the_specification_conflicts() -> None:
    repository = _memory_repo()
    repository.create_run(_run())
    repository.upsert_specification(_RUN, _specification("a" * 64))
    with pytest.raises(FingerprintConflict):
        repository.record_hypothesis_and_specification(_RUN, _hypothesis(), _specification("b" * 64))
    with pytest.raises(RecordNotFound):
        repository.get_artifact(_RUN, "hypothesis", "hypothesis-001")
    assert repository.get_artifact(_RUN, "specification", "spec-a3000001")["fingerprint"] == "a" * 64


def test_duplicate_retry_and_schema_rejection() -> None:
    repository = _memory_repo()
    created = repository.create_run(_run())
    replayed = repository.create_run(_run())
    assert replayed["replayed"] is True
    assert replayed["configuration_fingerprint"] == created["configuration_fingerprint"]
    with pytest.raises(FingerprintConflict):
        repository.create_run(_run(question="A different question."))
    with pytest.raises(PayloadInvalid):
        repository.create_run(_run(schema_version=2))
    with pytest.raises(RecordNotFound):
        repository.get_run("run-a3000008")
    repository.create_run(_run("run-a3000008"))
    with pytest.raises(PayloadInvalid):
        repository.upsert_hypothesis("run-a3000008", _hypothesis(schema_version=99))
    with pytest.raises(PayloadInvalid):
        repository.create_run(_run(configuration={"database_url": "postgresql+psycopg://localhost/arc"}))
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(
            _RUN,
            {
                "result_id": "calcres-a3000009",
                "request_id": "calc-a3000009",
                "schema_version": 1,
                "operation": "run_experiment",
                "executed": False,
                "status": "failed",
                "errors": [],
            },
        )


def test_database_failure_is_not_reported_as_success() -> None:
    class _Broken:
        def begin(self):
            raise OperationalError("INSERT", {}, Exception("database unavailable"))

    repository = ResearchRunRepository(_Broken(), backend_label="unavailable")  # type: ignore[arg-type]
    with pytest.raises(DatabaseWriteError):
        repository.create_run(_run())


def test_deleting_a_run_removes_child_artifacts() -> None:
    repository = _memory_repo()
    repository.create_run(_run())
    repository.upsert_hypothesis(_RUN, _hypothesis())
    with repository.session_factory.begin() as session:
        row = session.get(ResearchRunRow, _RUN)
        assert row is not None
        session.delete(row)
    with pytest.raises(RecordNotFound):
        repository.get_artifact(_RUN, "hypothesis", "hypothesis-001")
    with repository.session_factory() as session:
        remaining = session.scalars(select(ResearchHypothesisRow).where(ResearchHypothesisRow.run_id == _RUN)).all()
    assert remaining == []


def test_checkpoint_survives_reopening_the_same_sqlite_file(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'checkpoint.sqlite'}"
    repository, label = _repository(url)
    assert label == "sqlite-file"
    repository.create_run(_run())
    checkpoint = _checkpoint()
    store = SqlCheckpointStore(repository, durable=True)
    assert store.durable is True
    store.save(checkpoint)
    repository.transition_run(_RUN, "paused", stage="gate", stop_reason="awaiting_approval")
    repository.session_factory.kw["bind"].dispose()
    reopened, _label = _repository(url)
    restored = SqlCheckpointStore(reopened, durable=True).load(_RUN, checkpoint.checkpoint_id)
    assert restored.lifecycle == "paused"
    assert restored.lifecycle != "completed"
    assert restored.budget_used == {"rounds": 1, "tasks": 1, "planning_attempts": 1, "stalls": 0}
    assert restored.research_task_plan["tasks"][0]["attempts"] == 1
    assert restored.research_task_plan["tasks"][0]["status"] == "completed"
    assert restored.approval is not None
    assert restored.approval.action_id == "act-step-experiment"
    assert restored.approval.action_type == "experiment_execution"
    assert restored.policy["experiment_execution_budget"] == 0
    assert reopened.get_run(_RUN)["checkpoint_id"] == checkpoint.checkpoint_id
    assert reopened.get_run(_RUN)["lifecycle"] == "paused"
    reopened.transition_run(_RUN, "limited", stage="finish", stop_reason="experiment_execution_unavailable")
    with pytest.raises(LifecycleError):
        reopened.save_checkpoint(checkpoint.model_dump(mode="json"))


def test_corrupted_checkpoint_is_rejected(tmp_path: Path) -> None:
    repository, _label = _repository(f"sqlite:///{tmp_path / 'corrupt.sqlite'}")
    repository.create_run(_run())
    checkpoint = _checkpoint()
    store = SqlCheckpointStore(repository, durable=True)
    store.save(checkpoint)
    from persistence.models import ResearchCheckpointRow

    with repository.session_factory.begin() as session:
        row = session.get(ResearchCheckpointRow, (_RUN, checkpoint.checkpoint_id))
        assert row is not None
        payload = dict(row.payload)
        payload["fingerprint"] = "b" * 64
        row.payload = payload
        row.fingerprint = "b" * 64
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        store.load(_RUN, checkpoint.checkpoint_id)


def test_service_persists_only_when_enabled_and_does_not_promote_hypotheses() -> None:
    repository = _memory_repo()
    disabled = ResearchPersistenceService(repository, enabled=False)
    assert disabled.begin_run(run_id=_RUN, question=_QUESTION, configuration={"experiment_execution_budget": 0}) is None
    missing = ResearchPersistenceService(None, enabled=True)
    with pytest.raises(PersistenceUnavailable):
        missing.begin_run(run_id=_RUN, question=_QUESTION, configuration={"experiment_execution_budget": 0})
    service = ResearchPersistenceService(repository, enabled=True)
    started = service.begin_run(
        run_id=_RUN,
        question=_QUESTION,
        configuration={"experiment_execution_budget": 0},
        stage="hypothesize",
    )
    assert started is not None
    assert started["durable"] is False
    assert started["backend"] == "sqlite-memory"
    hypothesis = _hypothesis()
    state = {"hypotheses": [hypothesis], "specification_result": {"specification": _specification()}}
    report = service.persist_available(_RUN, state)
    assert report["persisted"] is True
    assert report["hypotheses_established"] == [False]
    assert hypothesis["established"] is False
    assert state["hypotheses"][0] is hypothesis
    stored = repository.get_artifact(_RUN, "hypothesis", "hypothesis-001")
    assert stored["established"] is False
    closed = service.transition(_RUN, "limited", stage="finish", stop_reason="experiment_execution_unavailable")
    assert closed is not None
    assert closed["lifecycle"] == "limited"


def test_existing_checkpoint_stores_still_round_trip(tmp_path: Path) -> None:
    checkpoint = _checkpoint()
    memory = MemoryCheckpointStore()
    assert memory.durable is False
    memory.save(checkpoint)
    assert memory.load(checkpoint.run_id, checkpoint.checkpoint_id).fingerprint == checkpoint.fingerprint
    files = FileCheckpointStore(tmp_path / "checkpoints")
    assert files.durable is True
    files.save(checkpoint)
    reopened = FileCheckpointStore(tmp_path / "checkpoints")
    assert reopened.load(checkpoint.run_id, checkpoint.checkpoint_id).question == checkpoint.question


def test_research_graph_does_not_call_the_persistence_service() -> None:
    source = Path(__file__).resolve().parents[2].joinpath("src", "agents", "research_graph.py").read_text(encoding="utf-8")
    assert "ResearchPersistenceService" not in source
    assert "isolated_sqlite_factory" not in source
    assert "persistence: Any = None" in source


def _live_specification() -> dict[str, object]:
    result = generate_experiment_specification(
        {
            "state": _science_state(),
            "request": {
                "specification_id": "spec-a3000001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "constant_acceleration",
                "planned_settings": _settings(2),
            },
        }
    )
    assert result.specification is not None
    return result.specification.model_dump(mode="json")


def _live_evaluation(spec: dict[str, object]) -> dict[str, object]:
    request = {
        "evaluation_id": "eval-a3000001",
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
    result = evaluate_experiment({"request": request, "specification": spec})
    assert result.status == "completed"
    return result.model_dump(mode="json")


def _science_state() -> dict[str, object]:
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    return {
        "question": _QUESTION,
        "run_id": _RUN,
        "hypotheses": [
            {
                "hypothesis_id": "hypothesis-001",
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
        ],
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
        "refinement_budget_used": {"rounds": 0, "tasks": 0, "planning_attempts": 0, "stalls": 0},
    }


def _settings(acceleration: int) -> list[dict[str, object]]:
    return [
        {"name": "x0", "value": 0, "unit": "m"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": acceleration, "unit": "m/s^2"},
        {"name": "duration", "value": 1, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ]


def _checkpoint():
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    plan["tasks"][0]["attempts"] = 1
    plan["tasks"][0]["status"] = "completed"
    state = {
        "question": _QUESTION,
        "evidence": [
            {
                "ok": True,
                "tool": "retrieve_evidence",
                "result": {
                    "ok": True,
                    "found": True,
                    "evidence": [{"paper_id": "lora_2021", "chunk_id": _REFERENCE, "text": "A retrieved passage."}],
                    "error": None,
                },
                "error": None,
            }
        ],
        "claims": [
            ResearchClaim(
                claim_id="claim-001",
                text="Constant acceleration determines position.",
                support_status="contested",
                supporting_references=[_REFERENCE],
                contradicting_references=[],
                unresolved_references=[],
                cited_references=[_REFERENCE],
                basis="The passage is the cited support.",
                verification="negation_polarity",
            ).model_dump()
        ],
        "hypotheses": [_hypothesis()],
        "research_task_plan": plan,
        "refinement_history": [],
        "refinement_budget_used": {"rounds": 1, "tasks": 1, "planning_attempts": 1, "stalls": 0},
    }
    return create_checkpoint(
        state,
        policy=RefinementPolicy(max_rounds=2, max_tasks=2, max_planning_attempts=2, max_stalls=2),
        stage="gate",
        lifecycle="paused",
        run_id=_RUN,
        checkpoint_id="ckpt-a3000001",
        approval=ApprovalRequest(
            action_id="act-step-experiment",
            action_type="experiment_execution",
            rationale="Experiment execution requires approval. This run cannot execute it.",
            task_id="step-experiment",
            status="pending",
        ),
    )
