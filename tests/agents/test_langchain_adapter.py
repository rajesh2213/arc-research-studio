"""Offline tests for LangChainModelAdapter (no network or API key)."""

from __future__ import annotations

from typing import Any

import pytest

from agents.langchain_adapter import LangChainModelAdapter
from agents.research_schemas import ResearchPlan, SynthesisResult

_MODEL_ENV = ("ARC_EVAL_MODEL", "ARC_ANSWER_MODEL", "OPENAI_MODEL", "OPENAI_API_KEY")


class RecordingChatOpenAI:
    """Stand-in constructor. Records arguments and never contacts OpenAI."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs

    def bind_tools(self, tools: list[Any]) -> Any:
        raise AssertionError("bind_tools was not expected on the constructed model")


class FakeModel:
    def __init__(self) -> None:
        self.tools: list[Any] | None = None
        self.bound = object()
        self.schemas: list[type] = []
        self.runnables: dict[type, object] = {}

    def bind_tools(self, tools: list[Any]) -> Any:
        self.tools = tools
        return self.bound

    def with_structured_output(self, schema: type) -> object:
        self.schemas.append(schema)
        runnable = object()
        self.runnables[schema] = runnable
        return runnable


def _clear_model_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _MODEL_ENV:
        monkeypatch.delenv(name, raising=False)


def _set_model_env(monkeypatch: pytest.MonkeyPatch, values: dict[str, str]) -> None:
    _clear_model_env(monkeypatch)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


def test_injected_model_does_not_construct_chat_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    _clear_model_env(monkeypatch)
    fake = FakeModel()

    adapter = LangChainModelAdapter(model=fake)

    assert adapter.model is fake


def test_bind_tools_returns_the_underlying_model_result() -> None:
    fake = FakeModel()
    adapter = LangChainModelAdapter(model=fake)
    tools = [{"name": "search_papers"}, {"name": "retrieve_evidence"}]

    bound = adapter.bind_tools(tools)

    assert bound is fake.bound
    assert fake.tools is tools


def test_with_structured_output_delegates_both_schema_classes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    _clear_model_env(monkeypatch)
    fake = FakeModel()
    adapter = LangChainModelAdapter(model=fake)

    plan = adapter.with_structured_output(ResearchPlan)
    synthesis = adapter.with_structured_output(SynthesisResult)

    assert fake.schemas == [ResearchPlan, SynthesisResult]
    assert plan is fake.runnables[ResearchPlan]
    assert synthesis is fake.runnables[SynthesisResult]


@pytest.mark.parametrize(
    ("explicit_name", "environment", "expected"),
    [
        (
            "explicit-model",
            {
                "ARC_EVAL_MODEL": "eval-model",
                "ARC_ANSWER_MODEL": "answer-model",
                "OPENAI_MODEL": "openai-model",
            },
            "explicit-model",
        ),
        (
            None,
            {
                "ARC_EVAL_MODEL": "eval-model",
                "ARC_ANSWER_MODEL": "answer-model",
                "OPENAI_MODEL": "openai-model",
            },
            "eval-model",
        ),
        (
            None,
            {
                "ARC_ANSWER_MODEL": "answer-model",
                "OPENAI_MODEL": "openai-model",
            },
            "answer-model",
        ),
        (None, {"OPENAI_MODEL": "openai-model"}, "openai-model"),
        (None, {}, "gpt-4o-mini"),
    ],
)
def test_model_name_precedence(
    monkeypatch: pytest.MonkeyPatch,
    explicit_name: str | None,
    environment: dict[str, str],
    expected: str,
) -> None:
    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", RecordingChatOpenAI)
    _set_model_env(monkeypatch, environment)

    adapter = LangChainModelAdapter(model_name=explicit_name)

    assert adapter.model_name == expected
    assert isinstance(adapter.model, RecordingChatOpenAI)
    assert adapter.model.kwargs == {"model": expected, "temperature": 0}
