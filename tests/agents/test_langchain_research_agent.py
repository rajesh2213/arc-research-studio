"""Offline tests for LangChainResearchAgent (no network or database)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import tool_call

from agents.langchain_adapter import LangChainModelAdapter
from agents.langchain_research_agent import LangChainResearchAgent
from tests.tools.test_langchain_tools import FakeGraphRepository, RecordingExecutor
from tests.tools.test_retrieve_evidence import (
    FakeRetrievalFacade,
    _hit,
    expected_retrieve_call,
)
from tools.executor import ToolDependencies, ToolExecutor

_QUESTION = "Compare LoRA and QLoRA"
_LORA_ID = "lora_2021_chunk_001"
_QLORA_ID = "QLoRA_2023_chunk_001"
_ANSWER = f"LoRA and QLoRA differ ({_LORA_ID}, {_QLORA_ID})."


class ScriptedModel:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.invocations: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> Any:
        self.invocations.append(list(messages))
        if not self._responses:
            raise RuntimeError("model exhausted")
        return self._responses.pop(0)


class FakeChatModel:
    def __init__(self, responses: list[Any]) -> None:
        self.script = ScriptedModel(responses)
        self.bound_tools: list[Any] | None = None

    def bind_tools(self, tools: list[Any]) -> ScriptedModel:
        self.bound_tools = list(tools)
        return self.script


def _message(content: str = "", calls: list[dict[str, Any]] | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=calls or [])


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return tool_call(name=name, args=args, id=call_id)


def _agent(
    responses: list[Any],
    executor: Any,
    monkeypatch: pytest.MonkeyPatch,
    **kwargs: Any,
) -> tuple[LangChainResearchAgent, FakeChatModel]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    model = FakeChatModel(responses)
    adapter = LangChainModelAdapter(model=model)
    return LangChainResearchAgent(adapter, executor, **kwargs), model


def _tool_messages(invocation: list[Any]) -> list[ToolMessage]:
    return [message for message in invocation if isinstance(message, ToolMessage)]


def test_bind_tools_failure_returns_a_safe_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailingBindModel:
        def bind_tools(self, tools: list[Any]) -> Any:
            raise RuntimeError("postgresql://arc_user:password@localhost/arc")

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    agent = LangChainResearchAgent(
        LangChainModelAdapter(model=FailingBindModel()),
        RecordingExecutor(),
    )

    result = agent.run(_QUESTION)

    assert result == {
        "ok": False,
        "answer": None,
        "steps": 0,
        "error": "An unexpected error occurred",
    }
    assert "password" not in str(result)
    assert "NameError" not in str(result)


def test_retrieve_evidence_then_final_answer_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = [
        _hit(chunk_id=_LORA_ID, paper_id="lora_2021", text="LoRA uses low rank."),
        _hit(
            chunk_id=_QLORA_ID,
            paper_id="QLoRA_2023",
            page_start=3,
            page_end=4,
            text="QLoRA quantizes the base model.",
        ),
    ]
    facade = FakeRetrievalFacade(evidence)
    executor = ToolExecutor(ToolDependencies(retrieval_facade=facade))
    agent, model = _agent(
        [
            _message(
                calls=[
                    _call(
                        "retrieve_evidence",
                        {"question": _QUESTION, "top_k": 2},
                        "call_evidence",
                    )
                ]
            ),
            _message(_ANSWER),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(f"  {_QUESTION}  ")

    assert result == {"ok": True, "answer": _ANSWER, "steps": 2, "error": None}
    assert facade.calls == [expected_retrieve_call(_QUESTION, 2)]
    assert len(model.script.invocations) == 2
    delivered = _tool_messages(model.script.invocations[1])
    assert [message.tool_call_id for message in delivered] == ["call_evidence"]
    assert _LORA_ID in delivered[0].content
    assert _QLORA_ID in delivered[0].content
    assert _LORA_ID in result["answer"]
    assert _QLORA_ID in result["answer"]


def test_multiple_tool_calls_each_get_a_matching_tool_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    agent, model = _agent(
        [
            _message(
                calls=[
                    _call("search_papers", {"query": "LoRA", "limit": 1}, "call_a"),
                    _call(
                        "retrieve_evidence",
                        {"question": _QUESTION, "top_k": 1},
                        "call_b",
                    ),
                ]
            ),
            _message(_ANSWER),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result["ok"] is True
    assert result["answer"] == _ANSWER
    assert [call[0] for call in executor.calls] == ["search_papers", "retrieve_evidence"]
    assert executor.calls[0][1] == {"query": "LoRA", "limit": 1}
    assert executor.calls[1][1] == {"question": _QUESTION, "top_k": 1}
    delivered = _tool_messages(model.script.invocations[1])
    assert [message.tool_call_id for message in delivered] == ["call_a", "call_b"]
    assert len(model.script.invocations) == 2


def test_unknown_tool_returns_a_safe_failure_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    agent, _ = _agent(
        [_message(calls=[_call("not_a_tool", {}, "call_unknown")])],
        executor,
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result["ok"] is False
    assert result["answer"] is None
    assert result["error"] == "Unknown tool: not_a_tool"
    assert executor.calls == []
    assert "Traceback" not in str(result)


def test_tool_invocation_exception_is_a_safe_tool_envelope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "postgresql://arc_user:password@localhost/arc"

    class RaisingExecutor:
        def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError(secret)

    agent, model = _agent(
        [
            _message(
                calls=[_call("retrieve_evidence", {"question": _QUESTION}, "call_err")]
            ),
            _message("I could not retrieve evidence."),
        ],
        RaisingExecutor(),
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result == {
        "ok": True,
        "answer": "I could not retrieve evidence.",
        "steps": 2,
        "error": None,
    }
    delivered = _tool_messages(model.script.invocations[1])
    assert delivered[0].tool_call_id == "call_err"
    payload = json.loads(delivered[0].content)
    assert payload["ok"] is False
    assert secret not in delivered[0].content
    assert "RuntimeError" not in delivered[0].content


def test_tool_call_on_the_last_step_is_not_executed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    agent, model = _agent(
        [_message(calls=[_call("search_papers", {"query": "LoRA"}, "call_last")])],
        executor,
        monkeypatch,
        max_steps=1,
    )

    result = agent.run(_QUESTION)

    assert result == {
        "ok": False,
        "answer": None,
        "steps": 1,
        "error": "Tool step limit reached",
    }
    assert executor.calls == []
    assert len(model.script.invocations) == 1


def test_failed_tool_result_stays_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor(
        {
            "tool": "retrieve_evidence",
            "ok": False,
            "result": None,
            "error": "Tool is not configured",
        }
    )
    agent, model = _agent(
        [
            _message(
                calls=[_call("retrieve_evidence", {"question": _QUESTION}, "call_fail")]
            ),
            _message("I could not retrieve evidence."),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result["ok"] is True
    assert result["answer"] == "I could not retrieve evidence."
    delivered = _tool_messages(model.script.invocations[1])
    payload = json.loads(delivered[0].content)
    assert payload["ok"] is False
    assert payload["error"] == "Tool is not configured"
    assert payload["result"] is None


def _tool_payload(message: ToolMessage) -> dict[str, Any]:
    return json.loads(message.content)


def test_answerable_question_returns_only_retrieved_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evidence = [
        _hit(chunk_id=_LORA_ID, paper_id="lora_2021", text="LoRA uses low rank."),
        _hit(
            chunk_id=_QLORA_ID,
            paper_id="QLoRA_2023",
            page_start=3,
            page_end=4,
            text="QLoRA quantizes the base model.",
        ),
    ]
    facade = FakeRetrievalFacade(evidence)
    executor = ToolExecutor(ToolDependencies(retrieval_facade=facade))
    agent, model = _agent(
        [
            _message(
                calls=[
                    _call(
                        "retrieve_evidence",
                        {"question": _QUESTION, "top_k": 2},
                        "call_evidence",
                    )
                ]
            ),
            _message(_ANSWER),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(f"  {_QUESTION}  ")

    assert result == {"ok": True, "answer": _ANSWER, "steps": 2, "error": None}
    assert len(model.script.invocations) == 2
    first, second = model.script.invocations
    assert [type(message).__name__ for message in first] == ["HumanMessage"]
    assert first[0].content == _QUESTION
    assert [type(message).__name__ for message in second] == [
        "HumanMessage",
        "AIMessage",
        "ToolMessage",
    ]
    assert second[1].tool_calls[0]["name"] == "retrieve_evidence"
    assert second[1].tool_calls[0]["id"] == "call_evidence"
    assert second[1].tool_calls[0]["args"] == {"question": _QUESTION, "top_k": 2}
    delivered = second[2]
    assert delivered.tool_call_id == "call_evidence"
    payload = _tool_payload(delivered)
    assert payload["ok"] is True
    assert payload["result"]["found"] is True
    returned_ids = [item["chunk_id"] for item in payload["result"]["evidence"]]
    assert returned_ids == [_LORA_ID, _QLORA_ID]
    assert "DoRA_2024" not in result["answer"]
    assert all(chunk_id in result["answer"] for chunk_id in returned_ids)


def test_multi_tool_investigation_continues_in_execution_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facade = FakeRetrievalFacade(
        [_hit(chunk_id=_LORA_ID, paper_id="lora_2021", text="LoRA uses low rank.")]
    )
    graph = FakeGraphRepository()
    executor = ToolExecutor(
        ToolDependencies(retrieval_facade=facade, graph_repository=graph)
    )
    agent, model = _agent(
        [
            _message(
                calls=[_call("search_papers", {"query": "QLoRA", "limit": 1}, "call_search")]
            ),
            _message(
                calls=[
                    _call(
                        "retrieve_evidence",
                        {"question": _QUESTION, "top_k": 1},
                        "call_evidence",
                    )
                ]
            ),
            _message(
                calls=[
                    _call(
                        "query_research_graph",
                        {"entity": "LoRA", "relationship_type": "USES"},
                        "call_graph",
                    )
                ]
            ),
            _message(f"QLoRA_2023 relates to LoRA ({_LORA_ID}, rel_uses)."),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result == {
        "ok": True,
        "answer": f"QLoRA_2023 relates to LoRA ({_LORA_ID}, rel_uses).",
        "steps": 4,
        "error": None,
    }
    assert len(model.script.invocations) == 4
    assert facade.calls == [expected_retrieve_call(_QUESTION, 1)]
    assert graph.calls[0] == ("get_entity", "LoRA")
    histories = model.script.invocations
    assert [message.tool_call_id for message in _tool_messages(histories[1])] == ["call_search"]
    assert [message.tool_call_id for message in _tool_messages(histories[2])] == [
        "call_search",
        "call_evidence",
    ]
    assert [message.tool_call_id for message in _tool_messages(histories[3])] == [
        "call_search",
        "call_evidence",
        "call_graph",
    ]
    search_call, evidence_call, graph_call = (
        histories[1][1].tool_calls[0],
        histories[2][3].tool_calls[0],
        histories[3][5].tool_calls[0],
    )
    assert search_call["args"] == {"query": "QLoRA", "limit": 1}
    assert evidence_call["name"] == "retrieve_evidence"
    assert evidence_call["args"] == {"question": _QUESTION, "top_k": 1}
    assert graph_call["name"] == "query_research_graph"
    assert graph_call["args"] == {"entity": "LoRA", "relationship_type": "USES"}
    search_payload = _tool_payload(_tool_messages(histories[1])[0])
    evidence_payload = _tool_payload(_tool_messages(histories[2])[1])
    graph_payload = _tool_payload(_tool_messages(histories[3])[2])
    assert search_payload["result"]["papers"][0]["id"] == "QLoRA_2023"
    assert search_payload["result"]["papers"][0]["title"] == (
        "QLoRA: Efficient Finetuning of Quantized LLMs"
    )
    assert evidence_payload["result"]["evidence"][0]["chunk_id"] == _LORA_ID
    assert graph_payload["result"]["relationships"][0]["id"] == "rel_uses"
    assert graph_payload["result"]["relationships"][0]["relationship_type"] == "USES"
    assert "DoRA_2024" not in result["answer"]


def test_insufficient_evidence_abstains_without_fabricated_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facade = FakeRetrievalFacade([])
    executor = ToolExecutor(ToolDependencies(retrieval_facade=facade))
    abstention = "The available evidence is insufficient to answer this question."
    agent, model = _agent(
        [
            _message(
                calls=[
                    _call(
                        "retrieve_evidence",
                        {"question": _QUESTION, "top_k": 2},
                        "call_evidence",
                    )
                ]
            ),
            _message(abstention),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result == {"ok": True, "answer": abstention, "steps": 2, "error": None}
    assert len(model.script.invocations) == 2
    payload = _tool_payload(_tool_messages(model.script.invocations[1])[0])
    assert payload["ok"] is True
    assert payload["result"]["found"] is False
    assert payload["result"]["evidence"] is None
    assert facade.calls == [expected_retrieve_call(_QUESTION, 2)]
    for fabricated in (
        "lora_2021",
        "QLoRA_2023",
        "DoRA_2024",
        "AdaLoRA_2023",
        _LORA_ID,
        _QLORA_ID,
        "LoRA: Low-Rank Adaptation of Large Language Models",
        "QLoRA: Efficient Finetuning of Quantized LLMs",
    ):
        assert fabricated not in result["answer"]


def test_repeated_tool_call_executes_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    agent, model = _agent(
        [
            _message(
                calls=[
                    _call("search_papers", {"query": "LoRA", "limit": 2}, "call_1"),
                    _call("search_papers", {"limit": 2, "query": "LoRA"}, "call_2"),
                ]
            ),
            _message("One search was enough."),
        ],
        executor,
        monkeypatch,
    )

    result = agent.run(_QUESTION)

    assert result["ok"] is True
    assert executor.calls == [("search_papers", {"query": "LoRA", "limit": 2})]
    delivered = _tool_messages(model.script.invocations[1])
    assert [message.tool_call_id for message in delivered] == ["call_1", "call_2"]
    repeated = json.loads(delivered[1].content)
    assert repeated["ok"] is False
    assert repeated["error"] == "Repeated tool call"


def test_same_tool_with_different_arguments_is_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    agent, _ = _agent(
        [
            _message(
                calls=[
                    _call("search_papers", {"query": "LoRA"}, "call_1"),
                    _call("search_papers", {"query": "QLoRA"}, "call_2"),
                ]
            ),
            _message("Both searches ran."),
        ],
        executor,
        monkeypatch,
    )

    assert agent.run(_QUESTION)["ok"] is True
    assert executor.calls == [
        ("search_papers", {"query": "LoRA", "limit": 5}),
        ("search_papers", {"query": "QLoRA", "limit": 5}),
    ]


def test_repeat_detection_resets_between_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    executor = RecordingExecutor()
    agent, _ = _agent(
        [
            _message(calls=[_call("search_papers", {"query": "LoRA"}, "call_1")]),
            _message("First answer."),
            _message(calls=[_call("search_papers", {"query": "LoRA"}, "call_9")]),
            _message("Second answer."),
        ],
        executor,
        monkeypatch,
    )

    assert agent.run(_QUESTION)["ok"] is True
    assert agent.run(_QUESTION)["ok"] is True
    assert executor.calls == [
        ("search_papers", {"query": "LoRA", "limit": 5}),
        ("search_papers", {"query": "LoRA", "limit": 5}),
    ]
