"""Offline tests for the OpenAI Responses adapter (no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from agents.openai_adapter import OpenAIAdapter
from knowledge_graph.models import RelationshipType
from tools.registry import TOOLS_REGISTRY


class FakeResponses:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.response


class FakeClient:
    def __init__(self, response: Any) -> None:
        self.responses = FakeResponses(response)


def test_format_tools_converts_all_registered_schemas() -> None:
    adapter = OpenAIAdapter(model_name="fake-model", client=FakeClient(None))

    tools = adapter.format_tools()

    assert len(tools) == len(TOOLS_REGISTRY)
    assert [tool["type"] for tool in tools] == ["function"] * len(TOOLS_REGISTRY)
    assert [tool["name"] for tool in tools] == list(TOOLS_REGISTRY)
    for tool, entry in zip(tools, TOOLS_REGISTRY.values()):
        assert tool["description"] == entry["schema"]["description"]
        assert tool["parameters"] == entry["schema"]["input_schema"]
        assert tool["strict"] is False
        assert "function" not in tool
    graph = next(tool for tool in tools if tool["name"] == "query_research_graph")
    assert graph["parameters"]["properties"]["relationship_type"]["enum"] == [item.value for item in RelationshipType]


def test_complete_returns_response_with_function_call() -> None:
    function_call = SimpleNamespace(
        type="function_call",
        name="search_papers",
        arguments='{"query":"LoRA"}',
        call_id="call_1",
    )
    response = SimpleNamespace(id="resp_1", output=[function_call])
    client = FakeClient(response)
    adapter = OpenAIAdapter(model_name="fake-model", client=client)
    messages = [{"role": "user", "content": "Find LoRA papers"}]

    result = adapter.complete(messages)

    assert result is response
    assert result.output[0].call_id == "call_1"
    assert result.output[0].type == "function_call"
    call = client.responses.calls[0]
    assert call["model"] == "fake-model"
    assert call["input"] == messages
    assert call["temperature"] == 0.0
    assert call["store"] is False
    assert [tool["name"] for tool in call["tools"]] == list(TOOLS_REGISTRY)
    assert "messages" not in call
    assert "previous_response_id" not in call


def test_complete_forwards_previous_response_id_only_when_provided() -> None:
    response = SimpleNamespace(id="resp_2", output=[SimpleNamespace(type="message")])
    client = FakeClient(response)
    adapter = OpenAIAdapter(model_name="fake-model", client=client)

    adapter.complete(
        [{"type": "function_call_output", "call_id": "call_1", "output": "{}"}],
        previous_response_id="resp_1",
    )

    assert client.responses.calls[0]["previous_response_id"] == "resp_1"


def test_missing_api_key_raises_without_a_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        OpenAIAdapter(model_name="fake-model")
