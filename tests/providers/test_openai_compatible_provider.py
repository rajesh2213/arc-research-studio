"""The OpenAI-compatible provider against a mocked HTTP transport. No socket is opened."""

from __future__ import annotations

import json
import logging
import pickle
import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from agents.research_graph import build_research_graph, load_planner_prompt
from agents.research_schemas import ResearchPlan
from config.workspace import ProviderConfig
from credentials import CredentialNotFound, CredentialResolver, InMemoryCredentialStore
from providers import ProviderError, Usage
from providers.openai_compatible import NO_CREDENTIAL, Credential, OpenAICompatibleProvider, chat_messages, provider_from_config
from tests.agents.test_research_graph import _PLAN, _QUESTION, RecordingExecutor, _matching_retrieval, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT

_FAKE_KEY = "fake-PLANTED-cred-0001"
_LOCAL_URL = "http://127.0.0.1:8000/v1"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)


class Endpoint:
    """A mocked chat-completions endpoint that records each request."""

    def __init__(self, *replies: Callable[[httpx.Request], httpx.Response] | httpx.Response) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("unexpected extra request")
        reply = self.replies.pop(0)
        return reply(request) if callable(reply) else reply

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self))

    def body(self, index: int = 0) -> dict[str, Any]:
        return json.loads(self.requests[index].content)


def _completion(
    content: Any,
    *,
    usage: Any = None,
    model: str = "served-model",
    finish_reason: str = "stop",
    refusal: str | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    payload: dict[str, Any] = {
        "id": "cmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def _ok(payload: Any) -> httpx.Response:
    return httpx.Response(200, json=payload)


_USAGE = {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150}


class _Allowed:
    allowed = True


class _AllowAll:
    """Transport tests only; permission behaviour is covered in tests/permissions."""

    def authorize_model_call(self, identity: Any, value: Any) -> _Allowed:
        return _Allowed()


_ALLOW = _AllowAll()


def _remote(endpoint: Endpoint, **options: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        provider="cloud",
        model="gpt-test",
        locality="remote",
        base_url="https://api.example.test/v1",
        credential=Credential(_FAKE_KEY),
        http_client=endpoint.client(),
        authorizer=_ALLOW,
        **options,
    )


def _local(endpoint: Endpoint, **options: Any) -> OpenAICompatibleProvider:
    return OpenAICompatibleProvider(
        provider="local",
        model="qwen2.5:7b",
        locality="local",
        base_url=_LOCAL_URL,
        http_client=endpoint.client(),
        authorizer=_ALLOW,
        **options,
    )


def test_without_an_authorizer_every_call_is_refused_before_any_request() -> None:
    endpoint = Endpoint()
    provider = OpenAICompatibleProvider(provider="local", model="m", locality="local", base_url=_LOCAL_URL, http_client=endpoint.client())
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})
    assert caught.value.code == "permission_denied"
    assert caught.value.permission is not None and caught.value.permission["reason"] == "no_policy"
    assert endpoint.requests == []
    assert provider.last_call is not None and provider.last_call.error_code == "permission_denied"


def test_a_structured_response_is_validated_with_usage_identity_and_served_model() -> None:
    endpoint = Endpoint(_ok(_completion(_PLAN.model_dump_json(), usage=_USAGE, model="gpt-test-2026-01")))
    provider = _remote(endpoint, context_length=128000)

    result = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"instructions": "Plan.", "question": "q"})

    assert result.output == _PLAN
    assert result.call.status == "succeeded"
    assert result.call.usage == Usage("reported", input_tokens=120, output_tokens=30, total_tokens=150)
    assert result.call.response_model == "gpt-test-2026-01"
    assert result.call.identity.describe() == {
        "provider": "cloud",
        "kind": "openai_compatible",
        "model": "gpt-test",
        "locality": "remote",
        "context_length": 128000,
    }
    assert provider.model_name == "gpt-test"
    assert provider.identity.label == "cloud/gpt-test"
    assert str(endpoint.requests[0].url) == "https://api.example.test/v1/chat/completions"


def test_a_local_endpoint_request_carries_the_schema_messages_and_timeout() -> None:
    endpoint = Endpoint(_ok(_completion(_PLAN.model_dump_json())))
    provider = _local(endpoint, timeout_seconds=12.5, temperature=0.2, max_output_tokens=512)

    provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan the research.", "question": _QUESTION, "round": 1})

    request = endpoint.requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{_LOCAL_URL}/chat/completions"
    assert request.headers["authorization"] == f"Bearer {NO_CREDENTIAL}"
    assert "openai-organization" not in request.headers and "openai-project" not in request.headers
    assert request.extensions["timeout"] == {"connect": 12.5, "read": 12.5, "write": 12.5, "pool": 12.5}
    body = endpoint.body()
    assert body["model"] == "qwen2.5:7b"
    assert body["temperature"] == 0.2
    assert body["max_tokens"] == 512
    assert body["messages"] == [
        {"role": "system", "content": "Plan the research."},
        {"role": "user", "content": json.dumps({"question": _QUESTION, "round": 1}, sort_keys=True)},
    ]
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "ResearchPlan", "schema": ResearchPlan.model_json_schema(), "strict": False},
    }
    assert provider.identity.locality == "local"


def test_json_object_mode_states_the_schema_in_the_system_message() -> None:
    endpoint = Endpoint(_ok(_completion(_PLAN.model_dump_json())), _ok(_completion(_PLAN.model_dump_json())))
    provider = _local(endpoint, structured_output="json_object")

    provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})
    provider.with_structured_output(ResearchPlan).invoke("just text")

    first, second = endpoint.body(0), endpoint.body(1)
    assert first["response_format"] == {"type": "json_object"}
    assert "max_tokens" not in first
    schema_text = json.dumps(ResearchPlan.model_json_schema(), sort_keys=True)
    assert first["messages"][0]["role"] == "system"
    assert first["messages"][0]["content"].startswith("Plan.\n\n")
    assert schema_text in first["messages"][0]["content"]
    assert second["messages"][0]["role"] == "system" and schema_text in second["messages"][0]["content"]
    assert second["messages"][1] == {"role": "user", "content": "just text"}


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (None, Usage.unavailable()),
        ("not an object", Usage.unavailable()),
        ({}, Usage.unavailable()),
        ({"prompt_tokens": 9}, Usage("reported", input_tokens=9)),
        ({"prompt_tokens": None, "completion_tokens": 4, "total_tokens": None}, Usage("reported", output_tokens=4)),
        ({"prompt_tokens": -1, "completion_tokens": "7"}, Usage.unavailable()),
    ],
    ids=["absent", "not-object", "empty", "prompt-only", "completion-only", "invalid-values"],
)
def test_missing_or_partial_usage_is_reported_honestly(usage: Any, expected: Usage) -> None:
    payload = _completion(_PLAN.model_dump_json())
    if usage is not None:
        payload["usage"] = usage
    provider = _local(Endpoint(_ok(payload)))
    result = provider.with_structured_output(ResearchPlan).invoke_with_metadata("q")
    assert result.output == _PLAN
    assert result.call.usage == expected


def test_a_timeout_fails_with_the_timeout_code_and_no_usage() -> None:
    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    endpoint = Endpoint(hang)
    provider = _local(endpoint, timeout_seconds=3)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == "timeout"
    assert "3 seconds" in caught.value.message
    assert caught.value.usage == Usage.unavailable()
    assert caught.value.identity == provider.identity
    assert len(endpoint.requests) == 1
    assert provider.last_call is not None
    assert (provider.last_call.status, provider.last_call.error_code) == ("failed", "timeout")


def test_an_unreachable_endpoint_fails_with_the_connection_code() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    endpoint = Endpoint(refuse)
    with pytest.raises(ProviderError) as caught:
        _local(endpoint).with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == "connection"
    assert len(endpoint.requests) == 1


@pytest.mark.parametrize(
    ("response", "code"),
    [
        (httpx.Response(200, content=b"<html>gateway</html>"), "malformed_response"),
        (httpx.Response(200, json=["not", "an", "object"]), "malformed_response"),
        (_ok({"id": "x", "model": "m", "choices": []}), "malformed_response"),
        (_ok({"id": "x", "model": "m", "choices": [{"index": 0, "finish_reason": "stop"}]}), "malformed_response"),
        (_ok({"error": {"message": "model overloaded"}}), "server_error"),
        (_ok(_completion("Here is your plan: subquestions...")), "malformed_output"),
        (_ok(_completion(json.dumps({"subquestions": "one"}))), "schema_mismatch"),
        (_ok(_completion("")), "empty_output"),
        (_ok(_completion(None)), "empty_output"),
        (_ok(_completion(42)), "malformed_response"),
        (_ok(_completion('{"subquestions": ["a"', finish_reason="length")), "truncated"),
        (_ok(_completion(None, refusal="I cannot help with that.")), "refused"),
    ],
    ids=[
        "html-body",
        "json-array",
        "no-choices",
        "no-message",
        "error-object-with-200",
        "prose-content",
        "schema-mismatch",
        "empty-content",
        "null-content",
        "non-text-content",
        "truncated",
        "refusal",
    ],
)
def test_malformed_replies_fail_with_a_code_and_never_an_invented_answer(response: httpx.Response, code: str) -> None:
    provider = _local(Endpoint(response))
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == code
    assert provider.last_call is not None and provider.last_call.status == "failed"
    assert provider.last_call.error_code == code


def test_usage_and_served_model_survive_output_failures() -> None:
    payload = _completion(json.dumps({"subquestions": "one"}), usage=_USAGE, model="served-x")
    provider = _local(Endpoint(_ok(payload)))
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == "schema_mismatch"
    assert "subquestions" in caught.value.message
    assert "'one'" not in caught.value.message
    assert caught.value.usage.total_tokens == 150
    assert provider.last_call is not None
    assert (provider.last_call.usage.total_tokens, provider.last_call.response_model) == (150, "served-x")


def test_content_parts_and_fenced_json_are_accepted() -> None:
    parts = [{"type": "text", "text": "```json\n"}, {"type": "text", "text": _PLAN.model_dump_json()}, {"type": "text", "text": "\n```"}]
    provider = _local(Endpoint(_ok(_completion(parts))))
    assert provider.with_structured_output(ResearchPlan).invoke("q") == _PLAN


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (400, "bad_request"),
        (401, "authentication"),
        (403, "authentication"),
        (404, "not_found"),
        (409, "http_error"),
        (422, "bad_request"),
        (429, "rate_limited"),
        (500, "server_error"),
        (503, "server_error"),
    ],
)
def test_http_failures_map_to_codes_with_the_status(status: int, code: str) -> None:
    endpoint = Endpoint(httpx.Response(status, json={"error": {"message": "nope"}}))
    with pytest.raises(ProviderError) as caught:
        _local(endpoint).with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == code
    assert caught.value.status_code == status
    assert len(endpoint.requests) == 1


def test_a_rejected_json_schema_request_suggests_json_object_mode() -> None:
    with pytest.raises(ProviderError) as caught:
        _local(Endpoint(httpx.Response(400, json={"error": "response_format unsupported"}))).with_structured_output(ResearchPlan).invoke("q")
    assert "json_object" in caught.value.message


def test_a_fake_credential_is_sent_but_never_exposed(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    echo = {"error": {"message": f"Incorrect API key provided: {_FAKE_KEY}", "type": "invalid_request_error"}}
    endpoint = Endpoint(httpx.Response(401, json=echo))
    provider = _remote(endpoint)

    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})

    assert endpoint.requests[0].headers["authorization"] == f"Bearer {_FAKE_KEY}"
    error = caught.value
    assert error.__context__ is None and error.__cause__ is None
    exposed = [
        str(error),
        repr(error),
        repr(error.args),
        repr(provider),
        repr(Credential(_FAKE_KEY)),
        str(Credential(_FAKE_KEY)),
        json.dumps(provider.build_request(ResearchPlan, {"instructions": "Plan.", "question": "q"})),
        json.dumps([call.describe() for call in provider.calls]),
        json.dumps(provider.identity.describe()),
        caplog.text,
    ]
    assert all(_FAKE_KEY not in text for text in exposed)
    with pytest.raises(TypeError):
        pickle.dumps(Credential(_FAKE_KEY))


def test_openai_environment_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-PLANTED-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://env.example.test/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-planted")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-planted")
    endpoint = Endpoint(_ok(_completion(_PLAN.model_dump_json())))

    _local(endpoint).with_structured_output(ResearchPlan).invoke("q")

    request = endpoint.requests[0]
    assert str(request.url).startswith(_LOCAL_URL)
    assert request.headers["authorization"] == f"Bearer {NO_CREDENTIAL}"
    assert "openai-organization" not in request.headers
    assert "openai-project" not in request.headers
    assert "env-PLANTED-key" not in str(request.headers)


def test_custom_headers_from_the_environment_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-Leak: 1")
    with pytest.raises(ValueError, match="OPENAI_CUSTOM_HEADERS"):
        _local(Endpoint())


@pytest.mark.parametrize(
    "options",
    [
        {"locality": "local", "base_url": None},
        {"model": " "},
        {"timeout_seconds": 0},
        {"timeout_seconds": float("inf")},
        {"timeout_seconds": True},
        {"structured_output": "tools"},
        {"max_output_tokens": 0},
        {"context_length": 0},
        {"locality": "nearby"},
    ],
)
def test_invalid_construction_is_refused(options: dict[str, Any]) -> None:
    settings: dict[str, Any] = {"provider": "local", "model": "m", "locality": "local", "base_url": _LOCAL_URL, **options}
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(**settings)


def test_a_raw_string_credential_is_refused() -> None:
    with pytest.raises(TypeError):
        OpenAICompatibleProvider(provider="p", model="m", locality="remote", credential=_FAKE_KEY)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Credential("  ")


@pytest.mark.parametrize(
    "value",
    [42, [], [{"role": "tool", "content": "x"}], [{"role": "user", "content": 1}], {"instructions": 3}],
)
def test_invalid_input_fails_before_any_request(value: Any) -> None:
    endpoint = Endpoint()
    provider = _local(endpoint)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke(value)
    assert caught.value.code == "invalid_input"
    assert caught.value.identity == provider.identity
    assert endpoint.requests == []


def test_chat_messages_shapes() -> None:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert chat_messages(messages) == messages
    assert chat_messages({"question": "q"}) == [{"role": "user", "content": '{"question": "q"}'}]
    assert chat_messages({"instructions": "i", "plan": _PLAN, "tags": {"b", "a"}}) == [
        {"role": "system", "content": "i"},
        {"role": "user", "content": json.dumps({"plan": _PLAN.model_dump(mode="json"), "tags": ["a", "b"]}, sort_keys=True)},
    ]


def test_a_workspace_provider_declaration_builds_the_provider() -> None:
    endpoint = Endpoint(_ok(_completion(_PLAN.model_dump_json())))
    local = provider_from_config(
        "local",
        ProviderConfig(kind="openai_compatible", locality="local", base_url=_LOCAL_URL),
        model="llama3.1:8b",
        context_length=8192,
        http_client=endpoint.client(),
        authorizer=_ALLOW,
    )
    assert local.identity.describe() == {
        "provider": "local",
        "kind": "openai_compatible",
        "model": "llama3.1:8b",
        "locality": "local",
        "context_length": 8192,
    }
    local.with_structured_output(ResearchPlan).invoke("q")
    assert str(endpoint.requests[0].url) == f"{_LOCAL_URL}/chat/completions"

    remote = ProviderConfig(kind="openai_compatible", locality="remote", base_url="https://api.example.test/v1", credential="cloud_key")
    with pytest.raises(ValueError, match="pass credentials="):
        provider_from_config("cloud", remote, model="m")
    with pytest.raises(TypeError, match="credentials="):
        provider_from_config("cloud", remote, model="m", credential=Credential(_FAKE_KEY))
    store = InMemoryCredentialStore()
    store.put("cloud_key", _FAKE_KEY)
    built = provider_from_config("cloud", remote, model="m", credentials=CredentialResolver(store), http_client=Endpoint().client())
    assert built.identity.locality == "remote" and built.credential_reference == "cloud_key"
    with pytest.raises(CredentialNotFound):
        provider_from_config("cloud", remote, model="m", credentials=CredentialResolver(InMemoryCredentialStore()))
    unreferenced = ProviderConfig(kind="openai_compatible", locality="local", base_url=_LOCAL_URL)
    assert provider_from_config("local", unreferenced, model="m", credentials=CredentialResolver(store)).credential_reference is None
    with pytest.raises(ValueError, match="not openai_compatible"):
        provider_from_config("s", ProviderConfig(kind="scripted", locality="local"), model="m")


def test_structured_output_comes_from_workspace_config() -> None:
    endpoint = Endpoint(_ok(_completion(_PLAN.model_dump_json())))
    with_schema = ProviderConfig(
        kind="openai_compatible",
        locality="local",
        base_url=_LOCAL_URL,
        structured_output="json_schema",
    )
    with_object = ProviderConfig(
        kind="openai_compatible",
        locality="local",
        base_url=_LOCAL_URL,
        structured_output="json_object",
    )
    default_cfg = ProviderConfig(kind="openai_compatible", locality="local", base_url=_LOCAL_URL)
    schema_provider = provider_from_config("a", with_schema, model="m", http_client=endpoint.client(), authorizer=_ALLOW)
    object_provider = provider_from_config("b", with_object, model="m", http_client=endpoint.client(), authorizer=_ALLOW)
    default_provider = provider_from_config("c", default_cfg, model="m", http_client=endpoint.client(), authorizer=_ALLOW)
    assert schema_provider.structured_output == "json_schema"
    assert object_provider.structured_output == "json_object"
    assert default_provider.structured_output == "json_schema"
    object_provider.with_structured_output(ResearchPlan).invoke("q")
    body = endpoint.body(0)
    assert body["response_format"]["type"] == "json_object"


def test_a_provider_without_a_mocked_transport_cannot_reach_the_network() -> None:
    provider = OpenAICompatibleProvider(provider="local", model="m", locality="local", base_url=_LOCAL_URL, timeout_seconds=1, authorizer=_ALLOW)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke("q")
    assert caught.value.code == "connection"


def test_the_graph_runs_on_the_provider_over_the_mocked_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    outputs = [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")]

    def reply_for(output: Any) -> Callable[[httpx.Request], httpx.Response]:
        def reply(request: httpx.Request) -> httpx.Response:
            schema_name = json.loads(request.content)["response_format"]["json_schema"]["name"]
            assert schema_name == type(output).__name__
            return _ok(_completion(output.model_dump_json(), usage=_USAGE))

        return reply

    endpoint = Endpoint(*[reply_for(output) for output in outputs])
    provider = _local(endpoint)
    graph = build_research_graph(
        provider,
        RecordingExecutor(_matching_retrieval("We propose low-rank adaptation.")),
        evidence_judgement=False,
        max_planning_attempts=1,
        max_refinement_rounds=1,
        max_refinement_tasks=2,
        max_task_attempts=1,
        max_refinement_planning_attempts=1,
        max_stalls=1,
    )

    result = graph.invoke({"question": _QUESTION})

    assert result.get("error") is None
    assert endpoint.replies == []
    assert len(provider.calls) == len(outputs)
    assert all(call.status == "succeeded" and call.usage.total_tokens == 150 for call in provider.calls)
    first = endpoint.body(0)
    assert first["messages"][0]["role"] == "system"
    assert load_planner_prompt().strip()[:80] in first["messages"][0]["content"]
    assert json.loads(first["messages"][1]["content"])["question"] == _QUESTION
    assert "local/qwen2.5:7b" in json.dumps(result["decision_records"], default=str)


def test_langchain_chat_openai_rejects_the_graph_dict_input_before_any_request() -> None:
    from langchain_openai import ChatOpenAI

    endpoint = Endpoint()
    model = ChatOpenAI(model="gpt-test", api_key=_FAKE_KEY, base_url=_LOCAL_URL, http_client=endpoint.client(), max_retries=0)
    with pytest.raises(ValueError, match="Invalid input type"):
        model.with_structured_output(ResearchPlan).invoke({"instructions": "Plan.", "question": "q"})
    assert endpoint.requests == []
