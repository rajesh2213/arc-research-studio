"""OB-01: typed, redacted run events persisted in ``research_run_events``.

Assertions read the events back from the SQLite workspace store (and, for
secrets, the raw database bytes), not from in-memory objects.
"""

from __future__ import annotations

import json
import re
import socket
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agents.research_graph import build_research_graph
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import ResearchPlan
from config.workspace import init_workspace, validate_config
from credentials import Credential, CredentialManager, CredentialResolver, InMemoryCredentialStore
from observability import BudgetEvent, EventsNotPersisted, MemoryEventSink, RunEvent, RunEventRecorder
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.errors import PayloadInvalid
from persistence.workspace_store import open_workspace_store
from providers import ProviderError
from providers.base import Usage
from providers.openai_compatible import provider_from_config
from providers.scripted import ScriptedFailure, ScriptedModelProvider, ScriptedResponse
from tests.agents.test_research_graph import _PLAN, _QUESTION, FakeStructuredModel, RecordingExecutor, _matching_retrieval, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tools.executor import ToolDependencies, ToolExecutor

_DEPENDENCIES = ToolDependencies(corpus_repository=object(), graph_repository=object(), retrieval_facade=object())
_POLICY = RefinementPolicy().model_dump()
_REFERENCE = "lora_2021_chunk_001"
_EVENT_ID = re.compile(r"^event-[a-f0-9]{32}$")
_PLANTED = "fake-PLANTED-ob01-credential-4d2a9c"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture()
def store(tmp_path: Path) -> Any:
    opened = open_workspace_store(init_workspace(tmp_path / "ws").root)
    yield opened
    opened.close()


def _run(store: Any, run_id: str) -> RunEventRecorder:
    service = store.persistence()
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=service.run_configuration(_POLICY), stage="plan")
    return store.events(run_id)


def _events(store: Any, run_id: str, kind: str | None = None) -> list[dict[str, Any]]:
    events = store.repository.list_events(run_id)
    return [event for event in events if kind is None or event["event_type"] == kind]


                                                                               


def test_stage_start_and_end_are_persisted_in_order(store: Any) -> None:
    recorder = _run(store, "run-ob01stage001")
    recorder.stage("gather", "started")
    recorder.stage("gather", "completed")
    recorder.stage("synthesize", "started")
    recorder.stage("synthesize", "failed", error="Synthesis failed")
    events = _events(store, "run-ob01stage001")
    assert [(e["event_type"], e["status"], e["payload"]["stage"]) for e in events] == [
        ("stage", "started", "gather"),
        ("stage", "completed", "gather"),
        ("stage", "started", "synthesize"),
        ("stage", "failed", "synthesize"),
    ]
    assert events[-1]["payload"]["stop_reason"] == {"code": "synthesis_failed", "category": "workflow", "details": {}}
    assert all(e["payload"]["schema"] == "arc.event.v1" and _EVENT_ID.fullmatch(e["event_id"]) for e in events)
    assert recorder.failures == [] and recorder.pending == []


                                                                                    


def test_a_model_call_with_reported_usage_records_counts_and_no_cost(store: Any) -> None:
    recorder = _run(store, "run-ob01usage001")
    provider = ScriptedModelProvider([ScriptedResponse(_PLAN, usage=Usage.from_counts(12, 7, 19), response_model="served-model")])
    recorder.observe_provider(provider, role="planner")
    provider.with_structured_output(ResearchPlan).invoke({"instructions": "plan", "question": _QUESTION})
    [event] = _events(store, "run-ob01usage001", "model_call")
    metadata = event["payload"]["metadata"]
    assert event["status"] == "succeeded" and event["payload"]["operation"] == "researchplan"
    assert {key: metadata[key] for key in ("provider", "model", "locality", "role", "schema", "usage_status")} == {
        "provider": "scripted",
        "model": "scripted",
        "locality": "local",
        "role": "planner",
        "schema": "ResearchPlan",
        "usage_status": "reported",
    }
    assert (metadata["input_tokens"], metadata["output_tokens"], metadata["total_tokens"]) == (12, 7, 19)
    assert metadata["response_model"] == "served-model" and metadata["latency_ms"] >= 0
    assert not any("cost" in key or "spend" in key for key in metadata)


def test_a_model_call_without_usage_records_no_counts_and_no_role(store: Any) -> None:
    recorder = _run(store, "run-ob01nousage1")
    provider = ScriptedModelProvider([_PLAN])
    recorder.observe_provider(provider)
    provider.with_structured_output(ResearchPlan).invoke({"question": _QUESTION})
    metadata = _events(store, "run-ob01nousage1", "model_call")[0]["payload"]["metadata"]
    assert metadata["usage_status"] == "unavailable"
    assert not {"input_tokens", "output_tokens", "total_tokens", "role", "response_model"} & set(metadata)


@pytest.mark.parametrize(
    ("entry", "code", "category"),
    [
        (ScriptedFailure("timeout", "upstream said sk-leaky-message"), "timeout", "provider_failure"),
        ("this is not json at all", "malformed_output", "schema_failure"),
        ({"unexpected": "shape"}, "schema_mismatch", "schema_failure"),
        ("", "empty_output", "schema_failure"),
        (RuntimeError("defect with prompt text inside"), "unexpected_error", "provider_failure"),
    ],
)
def test_provider_and_schema_failures_are_recorded_without_text(store: Any, entry: Any, code: str, category: str) -> None:
    recorder = _run(store, "run-ob01failure1")
    provider = ScriptedModelProvider([entry])
    recorder.observe_provider(provider)
    with pytest.raises((ProviderError, RuntimeError)):
        provider.with_structured_output(ResearchPlan).invoke({"question": "QUESTION-TEXT-MARKER"})
    [event] = _events(store, "run-ob01failure1", "model_call")
    assert event["status"] == "failed"
    assert event["payload"]["metadata"]["error_code"] == code
    assert event["payload"]["stop_reason"]["code"] == code and event["payload"]["stop_reason"]["category"] == category
    text = json.dumps(event)
    for fragment in ("QUESTION-TEXT-MARKER", "not json", '"shape"', "sk-leaky", "prompt text", "upstream said"):
        assert fragment not in text


                                                                              


class _Denying:
    def check_capability(self, capability: str) -> Any:
        class Decision:
            allowed = False

            def describe(self) -> dict[str, Any]:
                return {"action": "capability", "target": capability, "allowed": False, "reason": "no_grant", "message": "denied: literature is not granted"}

        return Decision()


def _registry() -> dict[str, Any]:
    schema = {"input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}

    def ok(query: str) -> dict[str, Any]:
        return {"found": True, "evidence": [{"text": "DOCUMENT-BODY-MARKER"}]}

    def broken(query: str, **_injected: Any) -> dict[str, Any]:
        raise RuntimeError(f"failed while reading {query} with token sk-tool-leak")

    return {"search_papers": {"schema": schema, "function": ok}, "retrieve_evidence": {"schema": schema, "function": broken}}


def test_tool_successes_and_failures_are_recorded_with_fingerprints_only(store: Any) -> None:
    recorder = _run(store, "run-ob01tools001")
    executor = ToolExecutor(_DEPENDENCIES, registry=_registry(), events=recorder)
    assert executor.execute("search_papers", {"query": "QUERY-MARKER"})["ok"]
    assert not executor.execute("retrieve_evidence", {"query": "QUERY-MARKER"})["ok"]
    assert not executor.execute("search_papers", {"query": 3})["ok"]
    assert not executor.execute("no_such_tool", {})["ok"]
    assert not ToolExecutor(registry=_registry(), authorizer=_Denying(), events=recorder).execute("search_papers", {"query": "q"})["ok"]

    events = _events(store, "run-ob01tools001", "tool_call")
    summary = [(e["status"], e["payload"]["metadata"]["tool"], e["payload"]["metadata"].get("error_code")) for e in events]
    assert summary == [
        ("succeeded", "search_papers", None),
        ("failed", "retrieve_evidence", "execution_failed"),
        ("failed", "search_papers", "invalid_arguments"),
        ("failed", "no_such_tool", "unknown_tool"),
        ("denied", "search_papers", "permission_denied"),
    ]
    success = events[0]["payload"]["metadata"]
    assert re.fullmatch(r"[0-9a-f]{64}", success["input_fingerprint"]) and re.fullmatch(r"[0-9a-f]{64}", success["output_fingerprint"])
    assert success["capability"] == "literature" and success["duration_ms"] >= 0
    assert "output_fingerprint" not in events[1]["payload"]["metadata"]
    denied = events[4]["payload"]["stop_reason"]
    assert denied == {"code": "permission_denied", "category": "permission_denied", "details": {"action": "capability", "target": "literature", "reason": "no_grant"}}
    text = json.dumps(events)
    for fragment in ("QUERY-MARKER", "DOCUMENT-BODY-MARKER", "sk-tool-leak", "not granted"):
        assert fragment not in text


                                                                                                                        


def test_decisions_approvals_refusals_errors_and_cancellations_are_typed(store: Any) -> None:
    recorder = _run(store, "run-ob01kinds001")
    recorder.decision({"version": "e1.v1", "status": "recorded", "decisions": [{"outcome": "x"}, {"outcome": "y"}]})
    recorder.approval("requested", action_id="action-1", action_type="experiment_execution", stage="gate")
    recorder.approval("rejected", action_id="action-1", action_type="experiment_execution", decision_id="decision-no")
    recorder.refusal("permission_denied", category="permission_denied", stage="plan", details={"target": "cloud"})
    recorder.error("checkpoint_invalid", stage="gate")
    recorder.cancellation(stage="refine")
    recorder.check("citation_check", "passed", stage="synthesize", metadata={"cited": 3})
    rows = [(e["event_type"], e["status"]) for e in _events(store, "run-ob01kinds001")]
    assert rows == [
        ("decision", "recorded"),
        ("approval", "requested"),
        ("approval", "rejected"),
        ("refusal", "refused"),
        ("error", "failed"),
        ("cancellation", "cancelled"),
        ("check", "passed"),
    ]
    events = _events(store, "run-ob01kinds001")
    assert events[0]["payload"]["metadata"] == {"count": 2, "status": "recorded", "version": "e1.v1"}
    assert events[2]["payload"]["stop_reason"]["category"] == "approval"
    assert events[3]["payload"]["stop_reason"] == {"code": "permission_denied", "category": "permission_denied", "details": {"target": "cloud"}}
    with pytest.raises(ValidationError):
        RunEvent(kind="approval", outcome="maybe")


def test_budget_events_have_a_schema_and_persist(store: Any) -> None:
    recorder = _run(store, "run-ob01budget01")
    recorder.budget(BudgetEvent(outcome="reserved", resource="model_calls", amount=1, limit=100, remaining=99, reservation_id="res-1", stage="plan"))
    recorder.budget(BudgetEvent(outcome="reconciled", resource="input_tokens", amount=120, reservation_id="res-1"))
    recorder.budget(BudgetEvent(outcome="denied", resource="spend_usd", amount=0.5, limit=0.0, remaining=0.0))
    recorder.budget(BudgetEvent(outcome="exhausted", resource="wall_clock_seconds", limit=3600))
    events = _events(store, "run-ob01budget01", "budget")
    assert [e["status"] for e in events] == ["reserved", "reconciled", "denied", "exhausted"]
    assert events[0]["payload"]["metadata"] == {"resource": "model_calls", "amount": 1, "limit": 100, "remaining": 99, "reservation_id": "res-1"}
    assert events[1]["payload"]["metadata"] == {"resource": "input_tokens", "amount": 120, "reservation_id": "res-1"}
    assert events[2]["payload"]["stop_reason"] == {"code": "budget_denied", "category": "budget", "details": {"resource": "spend_usd"}}
    assert events[3]["payload"]["stop_reason"]["code"] == "budget_exhausted"
    for invalid in ({"outcome": "reserved", "resource": "model_calls", "amount": -1}, {"outcome": "reserved", "resource": "gpu_hours"}, {"outcome": "spent", "resource": "retries"}):
        with pytest.raises(ValidationError):
            BudgetEvent(**invalid)


                                                                                                          


def test_events_stay_with_their_run_in_order_and_survive_reopen(store: Any) -> None:
    first, second = _run(store, "run-ob01ordera01"), _run(store, "run-ob01orderb01")
    for index in range(5):
        first.stage(f"stage_{index}", "started")
        second.stage(f"other_{index}", "started")
    root = store.root
    store.close()
    with open_workspace_store(root, create=False) as reopened:
        a, b = reopened.repository.list_events("run-ob01ordera01"), reopened.repository.list_events("run-ob01orderb01")
    assert [e["payload"]["stage"] for e in a] == [f"stage_{index}" for index in range(5)]
    assert [e["payload"]["stage"] for e in b] == [f"other_{index}" for index in range(5)]
    assert [e["sequence"] for e in a] == list(range(5)) and all(e["run_id"] == "run-ob01ordera01" for e in a)
    assert len({e["event_id"] for e in a + b}) == 10


def test_events_before_the_run_exists_are_held_then_written_in_order(store: Any) -> None:
    recorder = store.events("run-ob01pending1")
    recorder.stage("plan", "started")
    assert len(recorder.pending) == 1 and recorder.failures == []
    with pytest.raises(EventsNotPersisted):
        recorder.require_persisted()
    service = store.persistence()
    service.begin_run(run_id="run-ob01pending1", question=_QUESTION, configuration=service.run_configuration(_POLICY), stage="plan")
    recorder.stage("plan", "completed")
    recorder.require_persisted()
    assert [e["status"] for e in _events(store, "run-ob01pending1")] == ["started", "completed"]


def test_a_rejected_write_is_reported_not_hidden(store: Any) -> None:
    recorder = _run(store, "run-ob01reject01")
    recorder.emit(RunEvent(kind="check", outcome="passed", metadata={key: ["x" * 199] * 32 for key in ("a", "b", "c")}))
    assert recorder.failures == ["invalid"]
    with pytest.raises(EventsNotPersisted):
        recorder.require_persisted()
    recorder.stage("x", "unknown-outcome")
    assert recorder.failures == ["invalid", "invalid_event"]


# ---------------------------------------------------------------------- secrets and content


def test_a_planted_secret_is_redacted_before_it_is_stored(store: Any) -> None:
    credential = Credential(_PLANTED)
    recorder = _run(store, "run-ob01secret01")
    recorder.check(
        "probe",
        "failed",
        metadata={
            "note": f"embedded {_PLANTED} inside a longer string",
            "nested": {"items": [f"x{_PLANTED}y"]},
            "header": "Bearer abc.def",
            "dsn": "postgresql://user:pw@host/db",
            "openai": "key sk-abcdefghijklmnop",
            "api_key": "anything",
        },
    )
    [event] = _events(store, "run-ob01secret01", "check")
    metadata = event["payload"]["metadata"]
    assert metadata["note"] == "embedded <redacted> inside a longer string"
    assert metadata["nested"] == {"items": ["x<redacted>y"]}
    assert metadata["header"] == metadata["dsn"] == metadata["openai"] == "<redacted>"
    assert "api_key" not in metadata and metadata["redacted_fields"] == 1
    store.close()
    raw = b"".join(path.read_bytes() for path in store.database_path.parent.glob("research.sqlite*"))
    assert _PLANTED.encode() not in raw and b"sk-abcdefghijklmnop" not in raw
    del credential


def test_permission_and_credential_failures_are_recorded_safely(store: Any) -> None:
    recorder = _run(store, "run-ob01denied01")
    config = validate_config(
        {
            "schema_version": 1,
            "providers": {"cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.invalid/v1", "credential": "cloud-key"}},
            "permissions": {},
        }
    )
    credentials = InMemoryCredentialStore()
    CredentialManager(credentials).store("cloud-key", _PLANTED)
    denied = provider_from_config("cloud", config.providers["cloud"], model="gpt-test", credentials=CredentialResolver(credentials), authorizer=PermissionAuthorizer(PermissionPolicy(config)))
    recorder.observe_provider(denied)
    with pytest.raises(ProviderError):
        denied.with_structured_output(ResearchPlan).invoke({"question": "QUESTION-MARKER"})

    granted = validate_config({**config.model_dump(mode="json"), "permissions": {"providers": ["cloud"], "provider_data": {"cloud": ["research_question", "retrieved_literature", "generated_artifacts"]}}})
    unavailable = provider_from_config("cloud", granted.providers["cloud"], model="gpt-test", credentials=CredentialResolver(credentials), authorizer=PermissionAuthorizer(PermissionPolicy(granted)))
    CredentialManager(credentials).delete("cloud-key")
    recorder.observe_provider(unavailable)
    with pytest.raises(ProviderError):
        unavailable.with_structured_output(ResearchPlan).invoke({"question": "QUESTION-MARKER"})

    first, second = _events(store, "run-ob01denied01", "model_call")
    assert first["payload"]["stop_reason"]["code"] == "permission_denied"
    assert first["payload"]["stop_reason"]["category"] == "permission_denied"
    assert first["payload"]["stop_reason"]["details"]["target"] == "cloud"
    assert second["payload"]["stop_reason"] == {"code": "credential_unavailable", "category": "credential_unavailable", "details": {}}
    text = json.dumps([first, second])
    for fragment in (_PLANTED, "QUESTION-MARKER", "cloud-key", "not_found", "api.example.invalid"):
        assert fragment not in text


def test_the_scripted_graph_leaves_a_typed_trail_without_prompts_responses_or_documents(store: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    run_id = "run-ob01trail001"
    recorder = store.events(run_id)
    model = FakeStructuredModel([_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)])
    recorder.observe_provider(model)
    tools = ("search_papers", "retrieve_evidence", "query_research_graph", "get_paper_details")
    executor = RecordingExecutor(inner=ToolExecutor(_DEPENDENCIES, registry={name: _retrieval_entry() for name in tools}, events=recorder))
    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no client")))
    graph = build_research_graph(
        model,
        executor,
        evidence_judgement=False,
        checkpoint_store=store.checkpoint_store(),
        require_approval=True,
        run_id=run_id,
        persistence=store.persistence(),
        events=recorder,
    )
    result = graph.invoke({"question": _QUESTION})
    recorder.require_persisted()
    events = _events(store, run_id)
    kinds = [e["event_type"] for e in events]
    assert kinds[0] == "stage" and events[0]["status"] == "started" and events[0]["payload"]["stage"] == "plan"
    assert {"stage", "model_call", "tool_call", "approval", "terminal"} <= set(kinds)
    assert kinds.count("model_call") == len(model.calls)
    assert kinds.count("tool_call") == len(executor.calls) > 0
    terminal = [e for e in events if e["event_type"] == "terminal"]
    assert len(terminal) == 1 and terminal[0]["status"] == result["lifecycle"]
    started = [e["payload"]["stage"] for e in events if e["event_type"] == "stage" and e["status"] == "started"]
    ended = [e["payload"]["stage"] for e in events if e["event_type"] == "stage" and e["status"] != "started"]
    assert started == ended
    assert [e["sequence"] for e in events] == list(range(len(events)))
    text = json.dumps([e["payload"] for e in events])
    for fragment in (_QUESTION, "We propose low-rank adaptation", "shared budget comparison", "instructions"):
        assert fragment not in text


def _retrieval_entry() -> dict[str, Any]:
    names = ("query", "question", "entity", "paper_id")
    schema = {"input_schema": {"type": "object", "properties": {name: {"type": "string"} for name in names}, "additionalProperties": True}}

    def run(**_kwargs: Any) -> dict[str, Any]:
        return _matching_retrieval("We propose low-rank adaptation.")["result"]

    return {"schema": schema, "function": run}


def test_a_memory_sink_keeps_events_for_runs_without_persistence() -> None:
    sink = MemoryEventSink()
    recorder = RunEventRecorder(sink, "run-ob01memory01")
    recorder.stage("plan", "started")
    assert sink.events == [("run-ob01memory01", {"schema": "arc.event.v1", "kind": "stage", "outcome": "started", "stage": "plan", "operation": None, "metadata": {}, "artifacts": [], "stop_reason": None})]
    with pytest.raises(ValueError):
        RunEventRecorder(sink, "not-a-run")


def test_the_repository_refuses_an_oversized_or_secret_event(store: Any) -> None:
    _run(store, "run-ob01refuse01")
    with pytest.raises(PayloadInvalid, match="too large"):
        store.repository.record_event("run-ob01refuse01", "check", "passed", payload={"blob": "x" * 20_000})
    with pytest.raises(PayloadInvalid, match="forbidden"):
        store.repository.record_event("run-ob01refuse01", "check", "passed", payload={"api_key": "x"})
    assert _events(store, "run-ob01refuse01") == []
