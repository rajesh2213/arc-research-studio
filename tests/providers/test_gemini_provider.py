"""Native Gemini generateContent adapter against mocked HTTP. No live API, no paid calls."""

from __future__ import annotations

import json
import socket
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from config.workspace import ProviderConfig
from credentials.secret import Credential
from providers import ProviderError, Usage
from providers.gemini import GeminiProvider, gemini_provider_from_config

_FAKE_KEY = "fake-GEMINI-cred-0001"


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


def _generate_ok(text: str = '{"answer":"ok"}') -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 22,
            "candidatesTokenCount": 8,
            "totalTokenCount": 30,
        },
        "modelVersion": "gemini-test",
    }


def _provider(endpoint: Endpoint, **options: Any) -> GeminiProvider:
    return GeminiProvider(
        provider="google",
        model="gemini-test",
        locality="remote",
        base_url="https://generativelanguage.googleapis.test",
        credential=Credential(_FAKE_KEY),
        http_client=endpoint.client(),
        authorizer=_ALLOW,
        **options,
    )


def test_structured_generate_uses_generate_content_not_chat_completions() -> None:
    endpoint = Endpoint(httpx.Response(200, json=_generate_ok()))
    result = _provider(endpoint).with_structured_output(_Answer).invoke("hello")
    assert result.answer == "ok"
    path = str(endpoint.requests[0].url.path)
    assert ":generateContent" in path
    assert "/chat/completions" not in path
    assert endpoint.requests[0].headers.get("x-goog-api-key") == _FAKE_KEY
    body = endpoint.body()
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert "response_format" not in body
    assert body["contents"][0]["role"] == "user"
    assert "JSON schema" in body["systemInstruction"]["parts"][0]["text"]


def test_system_instruction_usage_and_identity() -> None:
    endpoint = Endpoint(httpx.Response(200, json=_generate_ok('{"answer":"yes"}')))
    provider = _provider(endpoint)
    out = provider.with_structured_output(_Answer).invoke({"instructions": "Be brief.", "q": 1})
    assert out.answer == "yes"
    assert "Be brief." in endpoint.body()["systemInstruction"]["parts"][0]["text"]
    call = provider.calls[-1]
    assert call.status == "succeeded"
    assert call.usage == Usage("reported", 22, 8, 30)
    assert call.identity.kind == "gemini"


def test_errors_map_to_stable_codes() -> None:
    with pytest.raises(ProviderError) as auth:
        _provider(Endpoint(httpx.Response(403, json={"error": {"message": "denied"}}))).with_structured_output(
            _Answer
        ).invoke("q")
    assert auth.value.code == "authentication"

    blocked = _generate_ok()
    blocked["candidates"][0]["finishReason"] = "SAFETY"
    with pytest.raises(ProviderError) as refused:
        _provider(Endpoint(httpx.Response(200, json=blocked))).with_structured_output(_Answer).invoke("q")
    assert refused.value.code == "refused"

    def hang(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(ProviderError) as conn:
        _provider(Endpoint(hang)).with_structured_output(_Answer).invoke("q")
    assert conn.value.code == "connection"


def test_factory_from_config_and_rejects_wrong_kind() -> None:
    config = ProviderConfig(kind="gemini", locality="remote", credential="gem-key")
    store = type("R", (), {"exists": lambda self, r: True, "resolve": lambda self, r: Credential(_FAKE_KEY)})()
    provider = gemini_provider_from_config("gem", config, model="gemini-test", credentials=store, authorizer=_ALLOW)
    assert provider.identity.kind == "gemini"
    with pytest.raises(ValueError, match="not gemini"):
        gemini_provider_from_config(
            "x",
            ProviderConfig(kind="openai_compatible", locality="remote"),
            model="m",
        )


def test_adapter_implements_text_and_structured_only() -> None:
    provider = _provider(Endpoint(httpx.Response(200, json=_generate_ok())))
    assert provider.adapter_implements == frozenset({"text", "structured_json"})
    assert "vision" not in provider.adapter_implements
    assert "streaming" not in provider.adapter_implements
