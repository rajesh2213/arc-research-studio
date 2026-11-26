from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agents.research_refinement import RefinementPolicy
from config.workspace import init_workspace, load_workspace, validate_config
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import PayloadInvalid
from persistence.manifest import build_run_manifest, run_configuration, validate_manifest
from persistence.models import RESEARCH_WORKFLOW_VERSION
from persistence.repository import ResearchRunRepository, canonical_fingerprint
from persistence.service import ResearchPersistenceService
from persistence.sqlite import isolated_sqlite_factory
from tests.agents.test_research_graph import _PLAN, _QUESTION, RecordingExecutor, _graph, _matching_retrieval, _research_tail
from tests.agents.test_research_checkpoint import _Spy
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tests.persistence.test_reproducible_runs import _decision

_REFERENCE = "lora_2021_chunk_001"


def _service(path: Path, workspace: dict[str, Any] | None) -> tuple[Any, ResearchPersistenceService]:
    path.mkdir(parents=True, exist_ok=True)
    url = "sqlite:///" + str(path / "research.sqlite").replace("\\", "/")
    factory, _label = isolated_sqlite_factory(url)
    repository = ResearchRunRepository(factory, backend_label="sqlite-file")
    return factory, ResearchPersistenceService(repository, enabled=True, workspace=workspace)


def _workspace(root: Path, **budgets: Any) -> Any:
    return init_workspace(root, validate_config({"schema_version": 1, "budgets": budgets}))


def test_without_a_workspace_the_run_configuration_is_unchanged() -> None:
    policy = RefinementPolicy().model_dump()
    legacy = {"experiment_execution_budget": 0, "workflow_version": RESEARCH_WORKFLOW_VERSION, "refinement_policy": policy}
    assert run_configuration(policy) == legacy
    assert ResearchPersistenceService(None, enabled=False).run_configuration(policy) == legacy


def test_the_workspace_fingerprint_enters_the_configuration_fingerprint(tmp_path: Path) -> None:
    policy = RefinementPolicy().model_dump()
    first = _workspace(tmp_path / "a")
    second = _workspace(tmp_path / "b", max_model_calls=7)
    with_first = run_configuration(policy, first.manifest_record())
    assert with_first["workspace"] == {"config_schema_version": 1, "config_fingerprint": first.fingerprint}
    assert canonical_fingerprint(with_first) != canonical_fingerprint(run_configuration(policy))
    assert canonical_fingerprint(with_first) != canonical_fingerprint(run_configuration(policy, second.manifest_record()))
    manifest = build_run_manifest(run_id="run-rt01direct1", question=_QUESTION, configuration=with_first, refinement_policy=policy)
    assert manifest["manifest"]["configuration"]["workspace"]["config_fingerprint"] == first.fingerprint
    assert manifest["manifest"]["configuration_fingerprint"] == canonical_fingerprint(with_first)


@pytest.mark.parametrize(
    "record",
    [
        {"config_schema_version": 1},
        {"config_schema_version": 1, "config_fingerprint": "abc"},
        {"config_schema_version": True, "config_fingerprint": "a" * 64},
        {"config_schema_version": 1, "config_fingerprint": "a" * 64, "providers": {}},
        "a" * 64,
    ],
)
def test_a_malformed_workspace_record_is_refused(record: Any) -> None:
    policy = RefinementPolicy().model_dump()
    with pytest.raises(PayloadInvalid, match="Workspace configuration record"):
        run_configuration(policy, record)
    with pytest.raises(PayloadInvalid, match="Workspace configuration record"):
        ResearchPersistenceService(None, enabled=True, workspace=record)


def test_validate_manifest_checks_the_workspace_record(tmp_path: Path) -> None:
    policy = RefinementPolicy().model_dump()
    configuration = run_configuration(policy, _workspace(tmp_path / "ws").manifest_record())
    manifest = build_run_manifest(run_id="run-rt01direct2", question=_QUESTION, configuration=configuration, refinement_policy=policy)
    tampered = {**manifest, "manifest": {**manifest["manifest"]}}
    tampered["manifest"]["configuration"] = {**configuration, "workspace": {"config_schema_version": 1, "config_fingerprint": "x"}}
    tampered["fingerprint"] = canonical_fingerprint(tampered["manifest"])
    with pytest.raises(PayloadInvalid, match="Workspace configuration record"):
        validate_manifest(tampered)


def test_every_manifest_of_a_workspace_run_records_its_fingerprint(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    workspace = load_workspace(_workspace(tmp_path / "ws").root)
    factory, service = _service(tmp_path / "store", workspace.manifest_record())
    policy = RefinementPolicy().model_dump()
    run_id = "run-rt01graph01"
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=service.run_configuration(policy), stage="plan")
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)],
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        checkpoint_store=SqlCheckpointStore(service.repository, durable=True),
        require_approval=True,
        run_id=run_id,
        persistence=service,
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["status"] == "paused"

    run = service.repository.get_run(run_id)
    boundary = service.repository.get_manifest(run_id)
    validate_manifest(boundary)
    expected = {"config_schema_version": 1, "config_fingerprint": workspace.fingerprint}
    assert run["configuration"]["workspace"] == expected
    assert boundary["manifest"]["configuration"]["workspace"] == expected
    assert run["configuration_fingerprint"] == boundary["manifest"]["configuration_fingerprint"]

    resumed = service.resume_persisted(
        run_id=run_id,
        checkpoint_id=paused["saved_checkpoint_id"],
        manifest_fingerprint=boundary["fingerprint"],
        decision=_decision(),
        executor=_Spy(),
    )
    assert resumed["lifecycle"] == "limited"
    assert service.repository.get_run(run_id)["lifecycle"] == "limited"
    assert service.repository.get_manifest(run_id)["manifest"]["configuration"]["workspace"] == expected
    factory.kw["bind"].dispose()


def test_a_terminal_only_run_records_the_fingerprint(tmp_path: Path) -> None:
    workspace = _workspace(tmp_path / "ws", max_retries=0)
    factory, service = _service(tmp_path / "store", workspace.manifest_record())
    policy = RefinementPolicy().model_dump()
    run_id = "run-rt01term001"
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=service.run_configuration(policy), stage="plan")
    service.complete_run(run_id=run_id, question=_QUESTION, policy=policy, lifecycle="completed", stop_reason=None)
    manifest = service.repository.get_manifest(run_id)
    validate_manifest(manifest)
    assert manifest["manifest"]["configuration"]["workspace"]["config_fingerprint"] == workspace.fingerprint
    assert service.repository.get_run(run_id)["configuration_fingerprint"] == manifest["manifest"]["configuration_fingerprint"]
    factory.kw["bind"].dispose()
