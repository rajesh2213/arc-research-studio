"""Enforcement at each protected boundary: a refusal happens before the side effect, with a typed outcome."""

from __future__ import annotations

import json
import socket
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

import agents.research_intake as research_intake
from agents.experiment_planner import plan_experiment
from agents.experiment_sandbox import run_experiment
from agents.research_graph import build_research_graph
from agents.research_schemas import ResearchPlan
from config.workspace import Workspace, WorkspaceError, init_workspace, validate_config
from permissions import (
    DatasetAccess,
    DownloadGate,
    ExecutionGate,
    GuardedLiteratureSource,
    PermissionAuthorizer,
    PermissionDenied,
    PermissionPolicy,
)
from permissions.authorization import (
    AuthorizationJournal,
    AuthorizationPersistenceError,
    ExplicitAuthorization,
    ExecutionScope,
    fingerprint_inputs,
    workspace_label,
)
from persistence.errors import PayloadInvalid
from persistence.manifest import build_run_manifest, validate_manifest
from persistence.service import ResearchPersistenceService
from providers import ProviderError, ScriptedModelProvider
from providers.openai_compatible import Credential, OpenAICompatibleProvider
from tests.agents.test_experiment_critic import _hypothesis
from tests.agents.test_method_stage import _QUESTION
from tests.agents.test_research_graph import _PLAN, FakeStructuredModel, RecordingExecutor, _matching_retrieval, _research_tail
from tests.agents.test_research_intake import _entry, _physics_outputs
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tests.tools.test_retrieve_evidence import FakeRetrievalFacade, _hit
from tools.executor import ToolDependencies, ToolExecutor

FAKE_KEY = "fake-PLANTED-cred-0002"
_GRAPH_DATA = ["research_question", "retrieved_literature", "generated_artifacts"]
_WEIGHTS = "model_weights:sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)


def _config(permissions: dict[str, Any] | None = None) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": {
                "cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.invalid/v1", "credential": "cloud-key"},
                "local": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"},
                "scripted": {"kind": "scripted", "locality": "local"},
            },
            "permissions": permissions or {},
        }
    )


def _authorizer(permissions: dict[str, Any] | None = None, **scopes: Any) -> PermissionAuthorizer:
    return PermissionAuthorizer(PermissionPolicy(_config(permissions), **scopes))


class _Endpoint:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        message = {"role": "assistant", "content": _PLAN.model_dump_json()}
        return httpx.Response(200, json={"model": "m", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def _openai(name: str, endpoint: _Endpoint, authorizer: PermissionAuthorizer) -> OpenAICompatibleProvider:
    remote = name == "cloud"
    return OpenAICompatibleProvider(
        provider=name,
        model="m",
        locality="remote" if remote else "local",
        base_url="https://api.example.invalid/v1" if remote else "http://127.0.0.1:8000/v1",
        credential=Credential(FAKE_KEY) if remote else None,
        http_client=endpoint.client(),
        authorizer=authorizer,
    )


                                                                                  


def test_an_ungranted_provider_is_refused_before_any_request() -> None:
    endpoint = _Endpoint()
    authorizer = _authorizer()
    provider = _openai("local", endpoint, authorizer)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})
    assert caught.value.code == "permission_denied"
    assert caught.value.permission["reason"] == "no_grant"
    assert caught.value.permission["required_grant"] == {"providers": ["local"]}
    assert endpoint.requests == []
    assert provider.last_call is not None and provider.last_call.error_code == "permission_denied"
    assert [decision.reason for decision in authorizer.decisions] == ["no_grant"]


def test_a_remote_provider_is_refused_under_local_only_even_when_a_run_grants_it() -> None:
    endpoint = _Endpoint()
    authorizer = _authorizer({"local_only": True}, run={"providers": ["cloud"], "provider_data": {"cloud": _GRAPH_DATA}})
    provider = _openai("cloud", endpoint, authorizer)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})
    assert (caught.value.permission["reason"], caught.value.permission["scope"]) == ("local_only", "workspace")
    assert endpoint.requests == []
    assert FAKE_KEY not in json.dumps(authorizer.record()) and FAKE_KEY not in str(caught.value)


def test_data_classes_restrict_what_a_granted_provider_receives() -> None:
    endpoint = _Endpoint()
    authorizer = _authorizer({"providers": ["local"], "provider_data": {"local": ["research_question"]}})
    provider = _openai("local", endpoint, authorizer)

    assert provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"}) == _PLAN
    assert len(endpoint.requests) == 1

    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Synthesize.", "question": "q", "evidence": [{"text": "passage"}]})
    assert caught.value.permission["reason"] == "data_class_not_granted"
    assert caught.value.permission["required_grant"] == {"provider_data": {"local": ["retrieved_literature"]}}
    with pytest.raises(ProviderError) as unclassified:
        provider.with_structured_output(ResearchPlan).invoke("free text the policy cannot classify")
    assert unclassified.value.permission["reason"] == "unclassified_data"
    assert len(endpoint.requests) == 1
    assert "passage" not in json.dumps(authorizer.record())


def test_the_graph_stops_at_the_first_call_whose_data_is_not_granted() -> None:
    authorizer = _authorizer({"providers": ["scripted"], "provider_data": {"scripted": ["research_question"]}})
    outputs = [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")]
    model = FakeStructuredModel(outputs, authorizer=authorizer)
    graph = build_research_graph(model, RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")), evidence_judgement=False)

    result = graph.invoke({"question": "Compare LoRA and QLoRA"})

    assert result["error"] == "Synthesis failed"
    assert [(call.schema, call.status, call.error_code) for call in model.calls] == [
        ("ResearchPlan", "succeeded", None),
        ("SynthesisResult", "failed", "permission_denied"),
    ]
    assert model.remaining == len(outputs) - 1
    assert [decision.reason for decision in authorizer.decisions] == ["granted", "data_class_not_granted"]


def test_direct_calls_on_the_provider_go_through_the_same_check() -> None:
    authorizer = _authorizer()
    provider = ScriptedModelProvider([_PLAN], authorizer=authorizer)
    for call in (
        lambda: provider.generate(ResearchPlan, {"question": "q"}),
        lambda: provider.with_structured_output(ResearchPlan).invoke_with_metadata({"question": "q"}),
    ):
        with pytest.raises(ProviderError) as caught:
            call()
        assert caught.value.code == "permission_denied"
    assert provider.remaining == 1 and provider.consumed == []


                                                                                                          


class _HttpConnector:
    """A literature connector over a mocked transport; any request is recorded."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.client = httpx.Client(transport=httpx.MockTransport(self._handle), base_url="https://api.openalex.invalid")

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"results": [{"id": "W1"}]})

    def search(self, query: str) -> Any:
        return self.client.get("/works", params={"search": query}).json()

    def fetch_full_text(self, identifier: str) -> Any:
        return self.client.get(f"/works/{identifier}/text").json()


def test_an_external_source_is_refused_before_any_request() -> None:
    connector = _HttpConnector()
    source = GuardedLiteratureSource("openalex", connector, _authorizer())
    with pytest.raises(PermissionDenied) as caught:
        source.search("low-rank adaptation")
    assert caught.value.decision.reason == "no_grant"
    assert caught.value.decision.approval_request()["required_grant"] == {"literature_sources": ["openalex"], "source_actions": {"openalex": ["search"]}}
    assert connector.requests == []
    assert not hasattr(source, "connector")


def test_a_granted_action_does_not_grant_the_others() -> None:
    connector = _HttpConnector()
    source = GuardedLiteratureSource("openalex", connector, _authorizer({"literature_sources": ["openalex"], "source_actions": {"openalex": ["search"]}}))
    assert source.search("lora") == {"results": [{"id": "W1"}]}
    with pytest.raises(PermissionDenied):
        source.fetch_full_text("W1")
    assert len(connector.requests) == 1


def test_the_local_corpus_works_without_any_network_grant() -> None:
    authorizer = _authorizer({"capability_classes": ["literature"], "local_only": True})
    facade = FakeRetrievalFacade([_hit()])
    executor = ToolExecutor(ToolDependencies(retrieval_facade=facade), authorizer=authorizer)
    envelope = executor.execute("retrieve_evidence", {"question": "What is LoRA?"})
    assert envelope["ok"] is True and envelope["result"]["found"] is True
    assert len(facade.calls) == 1
    with pytest.raises(PermissionDenied):
        GuardedLiteratureSource("openalex", _HttpConnector(), authorizer).search("lora")


def test_a_tool_outside_the_granted_capabilities_is_not_called() -> None:
    facade = FakeRetrievalFacade([_hit()])
    executor = ToolExecutor(ToolDependencies(retrieval_facade=facade), authorizer=_authorizer())
    envelope = executor.execute("retrieve_evidence", {"question": "What is LoRA?"})
    assert (envelope["ok"], envelope["error"], envelope["permission"]["reason"]) == (False, "Permission denied", "no_grant")
    assert facade.calls == []


                                                                                         


def test_only_granted_datasets_are_read_and_nothing_is_opened_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    workspace = init_workspace(tmp_path / "ws")
    (workspace.root / "data").mkdir()
    (workspace.root / "data" / "train.csv").write_bytes(b"a,b\n1,2\n")
    (workspace.root / "data" / "private.csv").write_bytes(b"secret row\n")
    access = DatasetAccess(workspace, _authorizer({"datasets": ["data/train.csv"]}))

    assert access.read_text("./data//train.csv") == "a,b\n1,2\n"

    def never(self: Any, relative: str) -> Any:
        raise AssertionError("a refused dataset was resolved")

    monkeypatch.setattr(Workspace, "resolve", never)
    for identifier in ("data/private.csv", "../outside.csv"):
        with pytest.raises(PermissionDenied) as caught:
            access.read_bytes(identifier)
        assert "secret row" not in str(caught.value)


def test_a_granted_dataset_path_still_cannot_leave_the_workspace(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.csv").write_text("x", encoding="utf-8")
    workspace = init_workspace(tmp_path / "ws")
    try:
        (workspace.root / "linked").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("creating a symbolic link is not permitted here")
    with pytest.raises(WorkspaceError):
        DatasetAccess(workspace, _authorizer({"datasets": ["linked/x.csv"]})).read_bytes("linked/x.csv")


def test_downloads_run_only_for_a_granted_target() -> None:
    fetched: list[str] = []
    refused = DownloadGate(_authorizer())
    with pytest.raises(PermissionDenied) as caught:
        refused.download(_WEIGHTS, lambda: fetched.append("fetched"))
    assert caught.value.decision.reason == "no_grant" and fetched == []

    allowed = DownloadGate(_authorizer({"downloads": True, "download_targets": [_WEIGHTS]}))
    allowed.download(_WEIGHTS, lambda: fetched.append("fetched"))
    with pytest.raises(PermissionDenied):
        allowed.download("model_weights:other/model", lambda: fetched.append("other"))
    assert fetched == ["fetched"]


                                                                            


def test_unavailable_execution_classes_never_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a process was started")

    monkeypatch.setattr(subprocess, "Popen", never)
    authorizer = _authorizer({"execution_classes": ["supervised_worker", "container"]})
    started: list[str] = []
    gate = ExecutionGate(authorizer)
    for execution_class in ("supervised_worker", "container", "generated_code"):
        with pytest.raises(AuthorizationPersistenceError):
            gate.run(execution_class, lambda: started.append("ran"))
    assert started == []

    spec = plan_experiment(_hypothesis())
    for backend in (None, object()):
        result = run_experiment(spec, workspace=tmp_path, authorizer=authorizer, container_backend=backend)
        assert (result["status"], result["failure_category"]) == ("permission_denied", "permission")
        assert result["permission"]["reason"] == "authorization_missing"
        assert result["permission"]["target"] == ("supervised_worker" if backend is None else "container")
        assert result["worker_pid"] is None
    assert list(tmp_path.iterdir()) == []


def test_a_granted_in_process_class_runs_only_with_its_capability(tmp_path: Path) -> None:
    started: list[str] = []
    gate = ExecutionGate(_authorizer({"execution_classes": ["in_process_registered"], "capability_classes": ["computation"]}))
    with pytest.raises(AuthorizationPersistenceError):
        gate.run("in_process_registered", lambda: started.append("ran"), capability_class="computation")
    with pytest.raises(PermissionDenied):
        gate.run("in_process_registered", lambda: started.append("other"), capability_class="method_development")
    scope = ExecutionScope(
        workspace_id=workspace_label(tmp_path),
        execution_class="in_process_registered",
        input_fingerprint=fingerprint_inputs({"capability": "computation"}),
        capability_class="computation",
    )
    gate.run(
        "in_process_registered",
        lambda: started.append("ran"),
        capability_class="computation",
        journal=AuthorizationJournal(tmp_path),
        scope=scope,
        explicit=ExplicitAuthorization.explicit(principal="operator.local", decision="approved", scope=scope),
    )
    assert started == ["ran"]


                                                                                      


_FULL_GRANTS = {
    "providers": ["scripted"],
    "provider_data": {"scripted": _GRAPH_DATA},
    "capability_classes": ["literature", "computation", "method_development"],
    "execution_classes": ["in_process_registered"],
}


def _gated_entry(permissions: dict[str, Any] | None, **scopes: Any) -> tuple[Any, PermissionAuthorizer]:
    authorizer = _authorizer(permissions, **scopes)
    return _entry(_physics_outputs(), adapter=FakeStructuredModel(_physics_outputs(), authorizer=authorizer), permissions=authorizer), authorizer


def test_intake_refuses_before_the_graph_with_actionable_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no investigation should start")

    monkeypatch.setattr(research_intake, "build_research_graph", never)
    entry, authorizer = _gated_entry({"providers": ["scripted"], "provider_data": {"scripted": ["research_question"]}, "capability_classes": ["literature"]})
    result = entry.submit({"question": _QUESTION, "domain": "physics"})

    assert result["status"] == "refused" and result["run"] is None
    codes = {(item["field"], item["code"]) for item in result["errors"]}
    assert codes == {
        ("permissions.capability", "no_grant"),
        ("permissions.execution", "no_grant"),
        ("permissions.model_call", "data_class_not_granted"),
    }
    pending = result["permissions"]["pending_approvals"]
    assert {json.dumps(item["required_grant"], sort_keys=True) for item in pending} == {
        json.dumps({"capability_classes": ["computation"]}),
        json.dumps({"capability_classes": ["method_development"]}),
        json.dumps({"execution_classes": ["in_process_registered"]}),
        json.dumps({"provider_data": {"scripted": ["generated_artifacts", "retrieved_literature"]}}, sort_keys=True),
    }
    assert all(item["grantable"] and item["grant_scope"] == "run" for item in pending)
    assert any(line.startswith("Permission refused for capability computation") for line in result["lines"])
    assert result["permissions"]["grants"]["fingerprint"] == authorizer.policy.record()["fingerprint"]
    assert entry.adapter.consumed == []


def test_a_granted_run_records_every_decision_and_matches_the_ungated_run() -> None:
    entry, authorizer = _gated_entry(_FULL_GRANTS)
    gated = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-permit00001")
    ungated = _entry(_physics_outputs()).submit({"question": _QUESTION, "domain": "physics"}, run_id="run-permit00001")

    assert gated["status"] == ungated["status"] == "investigated"
    for key in ("research_report", "decision_records", "decision_report", "method_development", "hypotheses", "synthesis"):
        assert gated["artifacts"][key] == ungated["artifacts"][key], key
    decisions = gated["permissions"]["decisions"]
    model_calls = [item for item in decisions if item["action"] == "model_call"]
    assert len(model_calls) == len(entry.adapter.calls) + 1
    assert all(item["allowed"] for item in decisions)
    assert gated["permissions"]["pending_approvals"] == []
    assert "permissions" not in ungated
    rendered = json.dumps(gated["permissions"])
    assert _QUESTION not in rendered and "cloud-key" not in rendered


def test_a_run_scope_denial_stops_an_otherwise_granted_intake() -> None:
    entry, _ = _gated_entry(_FULL_GRANTS, run={"deny": {"capability_classes": ["computation"]}})
    result = entry.submit({"question": _QUESTION, "domain": "physics"})
    assert result["status"] == "refused"
    assert [(item["field"], item["code"]) for item in result["errors"]] == [("permissions.capability", "explicitly_denied")]
    assert result["permissions"]["pending_approvals"][0]["grantable"] is False


def test_the_entry_point_refuses_an_adapter_the_policy_does_not_gate() -> None:
    authorizer = _authorizer(_FULL_GRANTS)
    with pytest.raises(ValueError, match="same authorizer"):
        _entry([], permissions=authorizer)
    with pytest.raises(ValueError, match="same authorizer"):
        _entry([], adapter=FakeStructuredModel([], authorizer=_authorizer(_FULL_GRANTS)), permissions=authorizer)


def test_ungated_intake_behaviour_is_unchanged() -> None:
    result = _entry(_physics_outputs()).submit({"question": _QUESTION, "domain": "physics"})
    assert result["status"] == "investigated" and "permissions" not in result


def test_manifests_record_the_grants_without_secrets() -> None:
    policy = PermissionPolicy(_config(_FULL_GRANTS), run={"datasets": ["data/train.csv"]})
    service = ResearchPersistenceService(None, enabled=False, permissions=policy.record())
    configuration = service.run_configuration({"experiment_execution_budget": 0})
    assert configuration["permissions"] == policy.record()
    manifest = build_run_manifest(run_id="run-permit00002", question="q", configuration=configuration, refinement_policy={"experiment_execution_budget": 0})
    validate_manifest(manifest)
    assert manifest["manifest"]["configuration"]["permissions"]["scopes"]["run"]["datasets"] == ["data/train.csv"]
    assert "cloud-key" not in json.dumps(manifest) and FAKE_KEY not in json.dumps(manifest)
    assert service.run_configuration({}) != ResearchPersistenceService(None, enabled=False).run_configuration({})

    tampered = policy.record()
    tampered["scopes"]["run"]["datasets"] = ["data/other.csv"]
    with pytest.raises(PayloadInvalid):
        ResearchPersistenceService(None, enabled=False, permissions=tampered)
    with pytest.raises(PayloadInvalid):
        ResearchPersistenceService(None, enabled=False, permissions={"version": 1})
