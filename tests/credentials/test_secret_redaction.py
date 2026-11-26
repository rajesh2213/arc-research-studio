"""A planted credential, resolved from a store into a real provider, must not surface anywhere ARC records.

Every boundary is checked on its serialized output: provider errors and
tracebacks, call records, logs at DEBUG, permission decisions, intake results,
workspace records, manifests, checkpoints and events in a SQLite file (read as
raw bytes), and the research report. No socket is opened; the endpoint is an
``httpx.MockTransport`` and the store is in memory.
"""

from __future__ import annotations

import gc
import io
import json
import logging
import socket
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from agents.research_graph import build_research_graph
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import ResearchPlan
from config.workspace import init_workspace, load_workspace, validate_config
from credentials import (
    Credential,
    CredentialManager,
    CredentialNotFound,
    CredentialResolver,
    InMemoryCredentialStore,
    contains_known_secret,
    install_log_redaction,
    redact,
)
from credentials.redaction import REDACTED, RedactingLogFilter
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.checkpoint_store import SqlCheckpointStore
from persistence.errors import PayloadInvalid
from persistence.manifest import build_run_manifest
from persistence.repository import ResearchRunRepository
from persistence.service import ResearchPersistenceService
from persistence.sqlite import isolated_sqlite_factory
from providers import ProviderError
from providers.openai_compatible import NO_CREDENTIAL, provider_from_config
from tests.agents.test_research_graph import _PLAN, _QUESTION, RecordingExecutor, _matching_retrieval, _research_tail
from tests.agents.test_research_intake import _entry, _physics_outputs
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT

SENTINEL = "fake-SENTINEL-mp02-provider-c81e5b"
ENV_KEY = "fake-SENTINEL-mp02-environment-0d77"
_REFERENCE = "lora_2021_chunk_001"
_GRAPH_DATA = ["research_question", "retrieved_literature", "generated_artifacts"]
_LOCAL_URL = "http://127.0.0.1:8000/v1"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)


class CountingResolver(CredentialResolver):
    def __init__(self, store: Any) -> None:
        super().__init__(store)
        self.resolved: list[str] = []
        self.checked: list[str] = []

    def exists(self, reference: str) -> bool:
        self.checked.append(reference)
        return super().exists(reference)

    def resolve(self, reference: str) -> Credential:
        self.resolved.append(reference)
        return super().resolve(reference)


def _resolver(value: str | None = SENTINEL) -> CountingResolver:
    store = InMemoryCredentialStore()
    if value is not None:
        CredentialManager(store).store("cloud-key", value)
    return CountingResolver(store)


def _config(permissions: dict[str, Any] | None = None) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": {
                "cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.invalid/v1", "credential": "cloud-key"},
                "local": {"kind": "openai_compatible", "locality": "local", "base_url": _LOCAL_URL},
            },
            "permissions": permissions or {},
        }
    )


_CLOUD_GRANTS = {"providers": ["cloud"], "provider_data": {"cloud": _GRAPH_DATA}}


def _authorizer(permissions: dict[str, Any] | None = None) -> PermissionAuthorizer:
    return PermissionAuthorizer(PermissionPolicy(_config(permissions)))


def _completion(output: Any) -> httpx.Response:
    content = output.model_dump_json() if isinstance(output, BaseModel) else json.dumps(output)
    message = {"role": "assistant", "content": content}
    usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    return httpx.Response(200, json={"model": "served", "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": usage})


class Endpoint:
    def __init__(self, replies: list[Callable[[httpx.Request], httpx.Response] | httpx.Response] | None = None) -> None:
        self.replies = list(replies or [])
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("unexpected request")
        reply = self.replies.pop(0)
        return reply(request) if callable(reply) else reply

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))


def _cloud(config: Any, endpoint: Endpoint, resolver: Any, authorizer: Any) -> Any:
    return provider_from_config("cloud", config.providers["cloud"], model="gpt-test", credentials=resolver, http_client=endpoint.client(), authorizer=authorizer)


def _rendered(*items: Any) -> str:
    parts = []
    for item in items:
        if isinstance(item, BaseException):
            parts += [str(item), repr(item), repr(item.args), "".join(traceback.format_exception(type(item), item, item.__traceback__))]
        else:
            parts.append(json.dumps(item, default=repr, sort_keys=True))
    return "\n".join(parts)


                                                                                              


def test_a_workspace_reference_is_resolved_through_the_store_on_the_first_authorised_call(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    config, resolver, authorizer = _config(_CLOUD_GRANTS), _resolver(), _authorizer(_CLOUD_GRANTS)
    endpoint = Endpoint([_completion(_PLAN), _completion(_PLAN)])
    provider = _cloud(config, endpoint, resolver, authorizer)
    assert (resolver.checked, resolver.resolved) == (["cloud-key"], [])
    assert provider.credential_reference == "cloud-key"

    for _ in range(2):
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})

    assert resolver.resolved == ["cloud-key"]
    assert [request.headers["authorization"] for request in endpoint.requests] == [f"Bearer {SENTINEL}"] * 2
    exposed = _rendered(
        [call.describe() for call in provider.calls],
        provider.identity.describe(),
        repr(provider),
        authorizer.record(),
        config.model_dump(mode="json"),
        provider.build_request(ResearchPlan, {"instructions": "Plan.", "question": "q"}),
    )
    assert SENTINEL not in exposed and SENTINEL not in caplog.text
    assert "cloud-key" in json.dumps(config.model_dump(mode="json"))


def test_a_refused_call_never_resolves_the_credential() -> None:
    resolver, authorizer, endpoint = _resolver(), _authorizer(), Endpoint()
    provider = _cloud(_config(), endpoint, resolver, authorizer)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})
    assert caught.value.code == "permission_denied"
    assert resolver.resolved == [] and endpoint.requests == []
    assert SENTINEL not in _rendered(caught.value, authorizer.record(), [call.describe() for call in provider.calls])


def test_holding_a_credential_grants_no_permission() -> None:
    resolver, endpoint = _resolver(), Endpoint()
    authorizer = _authorizer({"local_only": True})
    provider = _cloud(_config(), endpoint, resolver, authorizer)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert caught.value.permission["reason"] == "local_only"
    assert resolver.resolved == []


def test_a_missing_reference_fails_explicitly_and_never_falls_back_to_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    resolver = _resolver(None)
    with pytest.raises(CredentialNotFound) as caught:
        _cloud(_config(_CLOUD_GRANTS), Endpoint(), resolver, _authorizer(_CLOUD_GRANTS))
    assert caught.value.reference == "cloud-key"
    assert "cloud" in str(caught.value) and "cloud-key" in str(caught.value)
    assert ENV_KEY not in _rendered(caught.value)
    with pytest.raises(ValueError, match="pass credentials="):
        provider_from_config("cloud", _config().providers["cloud"], model="m")
    with pytest.raises(TypeError, match="credentials="):
        provider_from_config("cloud", _config().providers["cloud"], model="m", credential=Credential(SENTINEL))


def test_the_store_value_is_used_even_when_an_environment_key_is_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", ENV_KEY)
    endpoint = Endpoint([_completion(_PLAN)])
    provider = _cloud(_config(_CLOUD_GRANTS), endpoint, _resolver(), _authorizer(_CLOUD_GRANTS))
    provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert endpoint.requests[0].headers["authorization"] == f"Bearer {SENTINEL}"
    assert ENV_KEY not in str(endpoint.requests[0].headers)


def test_a_credential_deleted_after_construction_fails_the_call_without_a_request() -> None:
    store = InMemoryCredentialStore()
    CredentialManager(store).store("cloud-key", SENTINEL)
    endpoint = Endpoint()
    provider = _cloud(_config(_CLOUD_GRANTS), endpoint, CredentialResolver(store), _authorizer(_CLOUD_GRANTS))
    CredentialManager(store).delete("cloud-key")
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert caught.value.code == "credential_unavailable"
    assert "cloud-key" in caught.value.message and "not_found" in caught.value.message
    assert endpoint.requests == [] and provider.last_call is not None and provider.last_call.error_code == "credential_unavailable"


def test_a_local_provider_without_a_reference_needs_no_credential() -> None:
    grants = {"providers": ["local"], "provider_data": {"local": _GRAPH_DATA}}
    endpoint = Endpoint([_completion(_PLAN)])
    resolver = _resolver()
    provider = provider_from_config(
        "local", _config().providers["local"], model="llama", credentials=resolver, http_client=endpoint.client(), authorizer=_authorizer(grants)
    )
    provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert endpoint.requests[0].headers["authorization"] == f"Bearer {NO_CREDENTIAL}"
    assert (resolver.checked, resolver.resolved) == ([], [])
    bare = provider_from_config("local", _config().providers["local"], model="llama", http_client=Endpoint().client())
    assert bare.credential_reference is None


def test_provider_errors_tracebacks_and_debug_logs_carry_no_credential(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    echo = {"error": {"message": f"Incorrect API key provided: {SENTINEL}", "type": "invalid_request_error"}}
    endpoint = Endpoint([httpx.Response(401, json=echo), httpx.Response(200, content=f"not json {SENTINEL}".encode())])
    provider = _cloud(_config(_CLOUD_GRANTS), endpoint, _resolver(), _authorizer(_CLOUD_GRANTS))
    errors = []
    for _ in range(2):
        with pytest.raises(ProviderError) as caught:
            provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
        errors.append(caught.value)
    assert [error.code for error in errors] == ["authentication", "malformed_response"]
    assert all(error.__context__ is None and error.__cause__ is None for error in errors)
    assert SENTINEL not in _rendered(*errors, [call.describe() for call in provider.calls])
    assert SENTINEL not in caplog.text
    assert all("cloud" in str(error.identity.describe()) for error in errors)


                                                                                  


def test_the_log_filter_redacts_known_values_in_messages_tracebacks_and_stacks() -> None:
    credential = Credential(SENTINEL)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger = logging.getLogger("tests.credentials.redaction")
    logger.addHandler(handler)
    logger.propagate = False
    try:
        installed = install_log_redaction(logger)
        assert isinstance(installed, RedactingLogFilter)
        install_log_redaction(logger)
        assert sum(isinstance(item, RedactingLogFilter) for item in handler.filters) == 1
        logger.warning("calling with %s", credential.reveal())
        logger.warning("dict %s", {"authorization": f"Bearer {credential.reveal()}"})
        try:
            raise RuntimeError(f"server echoed {credential.reveal()}")
        except RuntimeError:
            logger.exception("request failed")
        logger.warning("stack", stack_info=True, extra={"unused": credential.reveal()})
    finally:
        logger.removeHandler(handler)
    output = stream.getvalue()
    assert SENTINEL not in output
    assert output.count(REDACTED) >= 3 and "RuntimeError: server echoed <redacted>" in output


def test_known_values_are_found_only_while_their_credential_lives() -> None:
    value = "fake-SENTINEL-mp02-ephemeral-55aa"
    credential = Credential(value)
    record = {"report": [f"text {value}"], value: 1}
    assert contains_known_secret(record) and contains_known_secret((value,))
    assert redact(record) == {"report": [f"text {REDACTED}"], REDACTED: 1}
    del credential
    gc.collect()
    assert not contains_known_secret(record) and redact(record) == record


def test_persistence_refuses_a_record_holding_a_live_credential_value() -> None:
    credential = Credential(SENTINEL)
    policy = RefinementPolicy().model_dump()
    with pytest.raises(PayloadInvalid) as caught:
        build_run_manifest(run_id="run-mp02secret1", question=f"What about {credential.reveal()}?", configuration={"experiment_execution_budget": 0}, refinement_policy=policy)
    assert SENTINEL not in _rendered(caught.value)
    build_run_manifest(run_id="run-mp02secret2", question=_QUESTION, configuration={"experiment_execution_budget": 0}, refinement_policy=policy)


def test_storing_or_replacing_a_credential_leaves_the_workspace_record_unchanged(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", _config(_CLOUD_GRANTS))
    before = (workspace.fingerprint, (workspace.root / "arc-workspace.json").read_bytes())
    store = InMemoryCredentialStore()
    manager = CredentialManager(store)
    manager.store("cloud-key", SENTINEL)
    manager.store("cloud-key", SENTINEL + "-rotated", replace=True)
    reloaded = load_workspace(workspace.root)
    assert (reloaded.fingerprint, (reloaded.root / "arc-workspace.json").read_bytes()) == before
    assert SENTINEL not in json.dumps(reloaded.manifest_record()) + json.dumps(reloaded.config.model_dump(mode="json"))


                                                                                   


def test_a_persisted_run_on_a_store_resolved_provider_leaves_no_trace_of_the_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no ChatOpenAI")))
    config = _config(_CLOUD_GRANTS)
    workspace = init_workspace(tmp_path / "ws", config)
    authorizer = PermissionAuthorizer(PermissionPolicy(workspace.config))
    outputs = [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE)]
    endpoint = Endpoint([_completion(output) for output in outputs])
    resolver = _resolver()
    provider = _cloud(workspace.config, endpoint, resolver, authorizer)

    database = tmp_path / "store" / "research.sqlite"
    database.parent.mkdir()
    factory, _label = isolated_sqlite_factory("sqlite:///" + str(database).replace("\\", "/"))
    service = ResearchPersistenceService(
        ResearchRunRepository(factory, backend_label="sqlite-file"),
        enabled=True,
        workspace=workspace.manifest_record(),
        permissions=authorizer.policy.record(),
    )
    run_id = "run-mp02graph01"
    policy = RefinementPolicy().model_dump()
    service.begin_run(run_id=run_id, question=_QUESTION, configuration=service.run_configuration(policy), stage="plan")
    graph = build_research_graph(
        provider,
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        evidence_judgement=False,
        max_refinement_rounds=1,
        max_refinement_tasks=2,
        checkpoint_store=SqlCheckpointStore(service.repository, durable=True),
        require_approval=True,
        run_id=run_id,
        persistence=service,
    )
    result = graph.invoke({"question": _QUESTION})
    assert result["status"] == "paused"
    assert resolver.resolved == ["cloud-key"]
    assert all(request.headers["authorization"] == f"Bearer {SENTINEL}" for request in endpoint.requests)
    assert len(provider.calls) == len(endpoint.requests) > 0

    manifest = service.repository.get_manifest(run_id)
    run = service.repository.get_run(run_id)
    factory.kw["bind"].dispose()
    raw = database.read_bytes()
    assert SENTINEL.encode() not in raw and SENTINEL.encode("utf-16-le") not in raw
    exposed = _rendered(result, manifest, run, [call.describe() for call in provider.calls], authorizer.record())
    assert SENTINEL not in exposed and SENTINEL not in caplog.text
    assert manifest["manifest"]["configuration"]["permissions"]["fingerprint"] == authorizer.policy.record()["fingerprint"]


def test_an_intake_result_and_its_report_carry_no_credential(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    grants = {
        **_CLOUD_GRANTS,
        "capability_classes": ["literature", "computation", "method_development"],
        "execution_classes": ["in_process_registered"],
    }
    authorizer = _authorizer(grants)
    endpoint = Endpoint([_completion(output) for output in _physics_outputs()])
    resolver = _resolver()
    provider = _cloud(_config(grants), endpoint, resolver, authorizer)
    result = _entry([], adapter=provider, permissions=authorizer).submit({"question": _QUESTION, "domain": "physics"}, run_id="run-mp02intake1")

    assert result["status"] == "investigated", result.get("errors")
    assert resolver.resolved == ["cloud-key"] and endpoint.requests
    assert SENTINEL not in _rendered(result, result["lines"], authorizer.record())
    assert SENTINEL not in caplog.text

    refused_resolver = _resolver()
    refused_authorizer = _authorizer({"providers": ["cloud"]})
    refused = _entry([], adapter=_cloud(_config(), Endpoint(), refused_resolver, refused_authorizer), permissions=refused_authorizer).submit(
        {"question": _QUESTION, "domain": "physics"}
    )
    assert refused["status"] == "refused" and refused_resolver.resolved == []
    assert SENTINEL not in _rendered(refused)
