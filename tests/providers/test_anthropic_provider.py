"""Native Anthropic Messages adapter against mocked HTTP. No live API, no paid calls."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from credentials.secret import Credential
from providers import ProviderError, Usage
from providers.anthropic import AnthropicProvider, anthropic_provider_from_config
from config.workspace import ProviderConfig

_FAKE_KEY = "fake-ANTHROPIC-cred-0001"


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


class Endpoint:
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


class _Answer(BaseModel):
    answer: str


class _Allowed:
    allowed = True


class _AllowAll:
    def authorize_model_call(self, identity: Any, value: Any) -> _Allowed:
        return _Allowed()


_ALLOW = _AllowAll()


def _messages_ok(text: str = '{"answer":"ok"}', *, usage: dict[str, int] | None = None) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-test",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": usage or {"input_tokens": 40, "output_tokens": 12},
    }


def _provider(endpoint: Endpoint, **options: Any) -> AnthropicProvider:
    return AnthropicProvider(
        provider="claude",
        model="claude-test",
        locality="remote",
        base_url="https://api.anthropic.test",
        credential=Credential(_FAKE_KEY),
        http_client=endpoint.client(),
        authorizer=_ALLOW,
        **options,
    )


def test_structured_generate_uses_messages_api_not_chat_completions() -> None:
    endpoint = Endpoint(httpx.Response(200, json=_messages_ok()))
    result = _provider(endpoint).with_structured_output(_Answer).invoke("hello")
    assert result.answer == "ok"
    assert endpoint.requests[0].url.path.endswith("/v1/messages")
    assert endpoint.requests[0].headers.get("x-api-key") == _FAKE_KEY
    assert endpoint.requests[0].headers.get("anthropic-version") == "2023-06-01"
    body = endpoint.body()
    assert "response_format" not in body
    assert body["messages"][0]["role"] == "user"
    assert "JSON schema" in body["system"]
    assert _provider(Endpoint(httpx.Response(200, json=_messages_ok()))).identity.kind == "anthropic"


def test_system_and_content_blocks_and_usage() -> None:
    endpoint = Endpoint(httpx.Response(200, json=_messages_ok('{"answer":"yes"}')))
    provider = _provider(endpoint)
    out = provider.with_structured_output(_Answer).invoke(
        {"instructions": "Be brief.", "question": "q"}
    )
    assert out.answer == "yes"
    body = endpoint.body()
    assert "Be brief." in body["system"]
    call = provider.calls[-1]
    assert call.status == "succeeded"
    assert call.usage == Usage("reported", 40, 12, None)
    assert call.identity.kind == "anthropic"


def test_errors_timeouts_and_auth_map_to_codes() -> None:
    auth = Endpoint(httpx.Response(401, json={"error": {"type": "authentication_error"}}))
    with pytest.raises(ProviderError) as refused:
        _provider(auth).with_structured_output(_Answer).invoke("q")
    assert refused.value.code == "authentication"

    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(ProviderError) as timed:
        _provider(Endpoint(hang)).with_structured_output(_Answer).invoke("q")
    assert timed.value.code == "timeout"

    truncated = _messages_ok()
    truncated["stop_reason"] = "max_tokens"
    with pytest.raises(ProviderError) as cut:
        _provider(Endpoint(httpx.Response(200, json=truncated))).with_structured_output(_Answer).invoke("q")
    assert cut.value.code == "truncated"


def test_factory_from_config_and_rejects_wrong_kind() -> None:
    config = ProviderConfig(kind="anthropic", locality="remote", credential="anth-key")
    store = type("R", (), {"exists": lambda self, r: True, "resolve": lambda self, r: Credential(_FAKE_KEY)})()
    provider = anthropic_provider_from_config("anth", config, model="claude-test", credentials=store, authorizer=_ALLOW)
    assert provider.identity.kind == "anthropic"
    with pytest.raises(ValueError, match="not anthropic"):
        anthropic_provider_from_config(
            "x",
            ProviderConfig(kind="openai_compatible", locality="remote"),
            model="m",
        )


def test_adapter_implements_text_and_structured_only() -> None:
    provider = _provider(Endpoint(httpx.Response(200, json=_messages_ok())))
    assert provider.adapter_implements == frozenset({"text", "structured_json"})
    assert "tools" not in provider.adapter_implements
    assert "streaming" not in provider.adapter_implements
