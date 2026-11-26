"""ST-01 + OB-01 + ST-03 together: one workspace, one store, one run.

Open the workspace store, run the scripted graph with events, persist its
checkpoint and terminal state, store a report artifact, close, reopen and
verify the run, manifest, events and artifact, its digest, and that a planted
secret never reached the database or artifact files.
"""

from __future__ import annotations

import hashlib
import json
import socket
from pathlib import Path
from typing import Any

import pytest

from agents.research_graph import build_research_graph
from agents.research_schemas import ResearchPlan
from config.workspace import init_workspace, validate_config
from credentials import Credential
from persistence.errors import RecordNotFound, StorePathInvalid
from persistence.manifest import validate_manifest
from persistence.workspace_store import STORE_DIRECTORY, open_workspace_store
from providers import ProviderError
from providers.scripted import ScriptedFailure, ScriptedModelProvider
from tests.agents.test_research_checkpoint import _Spy
from tests.agents.test_research_graph import _PLAN, _QUESTION, FakeStructuredModel, RecordingExecutor, _matching_retrieval, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tests.persistence.test_reproducible_runs import _decision

_REFERENCE = "lora_2021_chunk_001"
_PLANTED = "fake-PLANTED-integration-secret-91be"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_one_workspace_keeps_a_run_its_events_checkpoint_and_report_across_reopen(tmp_path: Path) -> None:
    credential = Credential(_PLANTED)
    workspace = init_workspace(tmp_path / "ws", validate_config({"schema_version": 1, "budgets": {"max_model_calls": 20}}))
    run_id = "run-intgr8test01"

    store = open_workspace_store(workspace.root)
    recorder = store.events(run_id)
    model = FakeStructuredModel([_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)])
    recorder.observe_provider(model)
    graph = build_research_graph(
        model,
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        evidence_judgement=False,
        checkpoint_store=store.checkpoint_store(),
        require_approval=True,
        run_id=run_id,
        persistence=store.persistence(),
        events=recorder,
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["status"] == "paused"
    service = store.persistence()
    boundary = store.repository.get_manifest(run_id)
    resumed = service.resume_persisted(
        run_id=run_id,
        checkpoint_id=paused["saved_checkpoint_id"],
        manifest_fingerprint=boundary["fingerprint"],
        decision=_decision(),
        executor=_Spy(),
    )
    recorder.terminal(resumed["lifecycle"], stop_reason=resumed.get("stop_reason"))
    leaky = ScriptedModelProvider([ScriptedFailure("server_error", f"upstream echoed {_PLANTED}")])
    recorder.observe_provider(leaky, role="critic")
    with pytest.raises(ProviderError):
        leaky.with_structured_output(ResearchPlan).invoke({"question": _PLANTED})
    recorder.check("secret_probe", "passed", stage="finish", metadata={"note": f"value {_PLANTED} embedded"})
    report = json.dumps({"run_id": run_id, "lifecycle": resumed["lifecycle"], "note": "report body"}, sort_keys=True).encode("utf-8")
    stored = store.artifacts.put(
        run_id,
        report,
        media_type="application/json",
        kind="report",
        producer="arc.integration",
        stage="finish",
        manifest_fingerprint=boundary["fingerprint"],
        provenance=[{"type": "checkpoint", "id": paused["saved_checkpoint_id"]}],
    )
    recorder.require_persisted()
    root = store.root
    store.close()

    with open_workspace_store(root, create=False) as reopened:
        run = reopened.repository.get_run(run_id)
        assert run["lifecycle"] == "limited"
        assert run["configuration"]["workspace"]["config_fingerprint"] == workspace.fingerprint
        manifest = reopened.repository.get_manifest(run_id)
        validate_manifest(manifest)
        assert manifest["manifest"]["configuration"]["workspace"]["config_fingerprint"] == workspace.fingerprint
        assert run["configuration_fingerprint"] == manifest["manifest"]["configuration_fingerprint"]
        checkpoint = reopened.repository.load_checkpoint(run_id, paused["saved_checkpoint_id"])
        assert checkpoint["run_id"] == run_id

        events = reopened.repository.list_events(run_id)
        kinds = [event["event_type"] for event in events]
        assert [event["sequence"] for event in events] == list(range(len(events)))
        assert {"stage", "model_call", "approval", "resume", "artifact"} <= set(kinds)
        assert kinds.count("model_call") == len(model.calls) + 1
        probe = [event for event in events if event["event_type"] == "check"][0]
        assert probe["payload"]["metadata"]["note"] == "value <redacted> embedded"
        assert [event["status"] for event in events if event["event_type"] == "terminal"] == ["paused", "limited"]
        artifact_events = [event for event in events if event["event_type"] == "artifact"]
        assert artifact_events[0]["payload"]["artifacts"] == [stored.reference()]

        [listed] = reopened.artifacts.list_run(run_id)
        assert listed.artifact_id == stored.artifact_id and listed.stage == "finish" and listed.producer == "arc.integration"
        assert listed.manifest_fingerprint == boundary["fingerprint"]
        assert listed.provenance == [{"type": "checkpoint", "id": paused["saved_checkpoint_id"], "fingerprint": None}]
        data = reopened.artifacts.read(stored.artifact_id)
        assert data == report and hashlib.sha256(data).hexdigest() == stored.digest == listed.digest
        assert reopened.artifacts.audit().clean

    raw = b"".join(path.read_bytes() for path in (root / STORE_DIRECTORY).rglob("*") if path.is_file())
    assert _PLANTED.encode() not in raw
    del credential


def test_invalid_runs_and_workspaces_fail_clearly(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws")
    with open_workspace_store(workspace.root) as store:
        with pytest.raises(RecordNotFound):
            store.artifacts.put("run-intgr8absent", b"x", media_type="text/plain", kind="log", producer="arc.test")
        orphan_events = store.events("run-intgr8absent")
        orphan_events.stage("plan", "started")
        assert len(orphan_events.pending) == 1 and orphan_events.failures == []
        with pytest.raises(RecordNotFound):
            store.repository.list_events("run-intgr8absent")
    with pytest.raises(StorePathInvalid):
        open_workspace_store(init_workspace(tmp_path / "fresh").root, create=False)
