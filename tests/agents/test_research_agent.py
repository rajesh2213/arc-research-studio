"""Offline tests for ResearchAgent (no network or database)."""

from __future__ import annotations

import json
from datetime import date
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from agents.research_agent import ResearchAgent, serialize_tool_result
from tools.executor import ToolExecutor
from tools.registry import TOOLS_REGISTRY


def _response(
    response_id: str,
    output: list[Any],
    output_text: str = "",
) -> SimpleNamespace:
    return SimpleNamespace(id=response_id, output=output, output_text=output_text)


def _call(name: str, arguments: str, call_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        type="function_call",
        name=name,
        arguments=arguments,
        call_id=call_id,
    )


class FakeAdapter:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages, *, tools=None, previous_response_id=None, temperature=0.0):
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "previous_response_id": previous_response_id,
                "temperature": temperature,
            }
        )
        if not self._responses:
            raise RuntimeError("adapter exhausted")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeExecutor:
    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.result = result or {
            "tool": "search_papers",
            "ok": True,
            "result": {"found": True, "papers": [{"id": "lora_2021"}]},
            "error": None,
        }

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        result = dict(self.result)
        result["tool"] = name
        return result


def _agent(
    responses: list[Any],
    executor: Any | None = None,
    **kwargs: Any,
) -> tuple[ResearchAgent, FakeAdapter, Any]:
    adapter = FakeAdapter(responses)
    tool_executor = executor if executor is not None else FakeExecutor()
    return ResearchAgent(adapter, tool_executor, **kwargs), adapter, tool_executor


def test_blank_question_is_rejected() -> None:
    agent, adapter, executor = _agent([])

    assert agent.run("   ")["error"] == "Question is required"
    assert agent.run("")["steps"] == 0
    assert adapter.calls == []
    assert executor.calls == []


def test_final_answer_without_tool_calls() -> None:
    agent, adapter, executor = _agent([_response("resp_1", [], "LoRA uses low rank.")])

    result = agent.run(" What is LoRA? ")

    assert result == {
        "ok": True,
        "answer": "LoRA uses low rank.",
        "steps": 1,
        "error": None,
    }
    assert executor.calls == []
    assert adapter.calls[0]["messages"] == [
        {"role": "user", "content": "What is LoRA?"}
    ]
    assert adapter.calls[0]["previous_response_id"] is None
    assert [schema["name"] for schema in adapter.calls[0]["tools"]] == list(TOOLS_REGISTRY)


def test_function_call_parses_arguments_and_continues_with_response_id() -> None:
    executor = FakeExecutor()
    agent, adapter, _ = _agent(
        [
            _response("resp_1", [_call("search_papers", '{"query":"LoRA","limit":2}', "call_1")]),
            _response("resp_2", [], "Found LoRA."),
        ],
        executor,
    )

    result = agent.run("Find LoRA")

    assert result["ok"] is True
    assert result["answer"] == "Found LoRA."
    assert result["steps"] == 2
    assert executor.calls == [("search_papers", {"query": "LoRA", "limit": 2})]
    follow_up = adapter.calls[1]
    assert follow_up["previous_response_id"] == "resp_1"
    assert follow_up["messages"] == [
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": follow_up["messages"][0]["output"],
        }
    ]
    payload = json.loads(follow_up["messages"][0]["output"])
    assert payload["ok"] is True
    assert payload["result"]["papers"][0]["id"] == "lora_2021"


def test_multiple_function_calls_get_one_output_each() -> None:
    executor = FakeExecutor()
    agent, adapter, _ = _agent(
        [
            _response(
                "resp_1",
                [
                    _call("search_papers", '{"query":"LoRA"}', "call_a"),
                    _call("get_paper_details", '{"paper_id":"lora_2021"}', "call_b"),
                ],
            ),
            _response("resp_2", [], "Done."),
        ],
        executor,
    )

    result = agent.run("Compare")

    assert result["ok"] is True
    outputs = adapter.calls[1]["messages"]
    assert [item["call_id"] for item in outputs] == ["call_a", "call_b"]
    assert [item["type"] for item in outputs] == ["function_call_output"] * 2
    assert [call[0] for call in executor.calls] == ["search_papers", "get_paper_details"]


def test_executor_failure_is_returned_to_the_model() -> None:
    executor = FakeExecutor(
        {"ok": False, "result": None, "error": "Tool is not configured"}
    )
    agent, adapter, _ = _agent(
        [
            _response("resp_1", [_call("retrieve_evidence", '{"question":"LoRA"}', "call_9")]),
            _response("resp_2", [], "I could not retrieve evidence."),
        ],
        executor,
    )

    result = agent.run("Need evidence")

    assert result["ok"] is True
    payload = json.loads(adapter.calls[1]["messages"][0]["output"])
    assert payload["ok"] is False
    assert payload["error"] == "Tool is not configured"
    assert adapter.calls[1]["messages"][0]["call_id"] == "call_9"


def test_malformed_arguments_do_not_crash() -> None:
    executor = FakeExecutor()
    agent, adapter, _ = _agent(
        [
            _response("resp_1", [_call("search_papers", "{not-json", "call_bad")]),
            _response("resp_2", [], "Please retry."),
        ],
        executor,
    )

    result = agent.run("Find papers")

    assert result["ok"] is True
    assert executor.calls == []
    payload = json.loads(adapter.calls[1]["messages"][0]["output"])
    assert payload["ok"] is False
    assert payload["error"] == "Invalid tool arguments"
    assert "not-json" not in adapter.calls[1]["messages"][0]["output"]


def test_unknown_tool_uses_executor_safe_error() -> None:
    agent, adapter, executor = _agent(
        [
            _response("resp_1", [_call("not_a_tool", "{}", "call_u")]),
            _response("resp_2", [], "That tool is unavailable."),
        ],
        ToolExecutor(),
    )

    result = agent.run("Do something unknown")

    assert result["ok"] is True
    payload = json.loads(adapter.calls[1]["messages"][0]["output"])
    assert payload == {
        "tool": "not_a_tool",
        "ok": False,
        "result": None,
        "error": "Unknown tool",
    }


def test_empty_or_malformed_response_is_not_success() -> None:
    empty = ResearchAgent(FakeAdapter([_response("resp_1", [], "  ")]), FakeExecutor())
    malformed = ResearchAgent(FakeAdapter([SimpleNamespace(id="resp_1")]), FakeExecutor())

    assert empty.run("Question") == {
        "ok": False,
        "answer": None,
        "steps": 1,
        "error": "Model response did not include an answer",
    }
    assert malformed.run("Question") == {
        "ok": False,
        "answer": None,
        "steps": 1,
        "error": "Model response was malformed",
    }


def test_max_steps_stops_without_another_model_request() -> None:
    adapter = FakeAdapter(
        [_response("resp_1", [_call("search_papers", '{"query":"LoRA"}', "call_1")])]
    )
    agent = ResearchAgent(adapter, FakeExecutor(), max_steps=1)

    result = agent.run("Find LoRA")

    assert result == {
        "ok": False,
        "answer": None,
        "steps": 1,
        "error": "Tool step limit reached",
    }
    assert len(adapter.calls) == 1


def test_adapter_exception_returns_safe_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    agent, _, _ = _agent([RuntimeError(secret)])

    result = agent.run("Find LoRA")

    assert result["ok"] is False
    assert result["answer"] is None
    assert result["error"] == "Model request failed"
    assert secret not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Research agent model request failed" in caplog.text
    assert "RuntimeError" not in str(result)


def test_dates_and_numpy_values_serialize_with_provenance() -> None:
    envelope = {
        "tool": "retrieve_evidence",
        "ok": True,
        "result": {
            "found": True,
            "evidence": [
                {
                    "chunk_id": "lora_2021_chunk_001",
                    "paper_id": "lora_2021",
                    "page_start": 1,
                    "page_end": 2,
                    "quote": "We introduce LoRA.",
                    "published_at": date(2021, 6, 17),
                    "embedding": np.asarray([0.25, -0.5], dtype=np.float32),
                }
            ],
        },
        "error": None,
    }

    encoded = serialize_tool_result(envelope, 4000)
    payload = json.loads(encoded)

    evidence = payload["result"]["evidence"][0]
    assert evidence["chunk_id"] == "lora_2021_chunk_001"
    assert evidence["paper_id"] == "lora_2021"
    assert evidence["quote"] == "We introduce LoRA."
    assert evidence["published_at"] == "2021-06-17"
    assert evidence["embedding"] == [0.25, -0.5]


def test_oversized_result_keeps_provenance_within_limit() -> None:
    envelope = {
        "tool": "retrieve_evidence",
        "ok": True,
        "result": {
            "evidence": [
                {
                    "chunk_id": "lora_2021_chunk_001",
                    "paper_id": "lora_2021",
                    "text": "x" * 5000,
                }
            ]
        },
        "error": None,
    }

    encoded = serialize_tool_result(envelope, 180)
    payload = json.loads(encoded)

    assert len(encoded) <= 180
    assert payload["truncated"] is True
    assert payload["provenance"][0]["chunk_id"] == "lora_2021_chunk_001"
    assert payload["provenance"][0]["paper_id"] == "lora_2021"


def test_identical_calls_with_different_ids_execute_once() -> None:
    executor = FakeExecutor()
    agent, adapter, _ = _agent(
        [
            _response(
                "resp_1",
                [
                    _call("search_papers", '{"query":"LoRA"}', "call_1"),
                    _call("search_papers", '{"query":"LoRA"}', "call_2"),
                ],
            ),
            _response("resp_2", [], "One search was enough."),
        ],
        executor,
    )

    result = agent.run("Find LoRA")

    assert result["ok"] is True
    assert executor.calls == [("search_papers", {"query": "LoRA"})]
    outputs = adapter.calls[1]["messages"]
    assert [item["call_id"] for item in outputs] == ["call_1", "call_2"]
    first = json.loads(outputs[0]["output"])
    second = json.loads(outputs[1]["output"])
    assert first["ok"] is True
    assert second["ok"] is False
    assert second["error"] == "Repeated tool call"


def test_key_order_does_not_change_the_signature() -> None:
    executor = FakeExecutor()
    agent, adapter, _ = _agent(
        [
            _response(
                "resp_1",
                [_call("search_papers", '{"query":"LoRA","limit":2}', "call_1")],
            ),
            _response(
                "resp_2",
                [_call("search_papers", '{"limit":2,"query":"LoRA"}', "call_2")],
            ),
            _response("resp_3", [], "Same search."),
        ],
        executor,
    )

    result = agent.run("Find LoRA")

    assert result["ok"] is True
    assert result["steps"] == 3
    assert executor.calls == [("search_papers", {"query": "LoRA", "limit": 2})]
    repeated = json.loads(adapter.calls[2]["messages"][0]["output"])
    assert adapter.calls[2]["messages"][0]["call_id"] == "call_2"
    assert repeated["error"] == "Repeated tool call"


def test_same_tool_with_different_arguments_is_allowed() -> None:
    executor = FakeExecutor()
    agent, _, _ = _agent(
        [
            _response(
                "resp_1",
                [
                    _call("search_papers", '{"query":"LoRA"}', "call_1"),
                    _call("search_papers", '{"query":"QLoRA"}', "call_2"),
                ],
            ),
            _response("resp_2", [], "Both searches ran."),
        ],
        executor,
    )

    assert agent.run("Compare adapters")["ok"] is True
    assert executor.calls == [
        ("search_papers", {"query": "LoRA"}),
        ("search_papers", {"query": "QLoRA"}),
    ]


def test_different_tools_with_the_same_arguments_are_distinct() -> None:
    executor = FakeExecutor()
    agent, _, _ = _agent(
        [
            _response(
                "resp_1",
                [
                    _call("search_papers", '{"query":"LoRA"}', "call_1"),
                    _call("retrieve_evidence", '{"query":"LoRA"}', "call_2"),
                ],
            ),
            _response("resp_2", [], "Both tools ran."),
        ],
        executor,
    )

    assert agent.run("Look up LoRA")["ok"] is True
    assert executor.calls == [
        ("search_papers", {"query": "LoRA"}),
        ("retrieve_evidence", {"query": "LoRA"}),
    ]


def test_repeat_across_responses_stops_at_max_steps() -> None:
    executor = FakeExecutor()
    responses = [
        _response("resp_1", [_call("search_papers", '{"query":"LoRA"}', "call_1")]),
        _response("resp_2", [_call("search_papers", '{"query":"LoRA"}', "call_2")]),
        _response("resp_3", [_call("search_papers", '{"query":"LoRA"}', "call_3")]),
    ]
    agent, adapter, _ = _agent(responses, executor, max_steps=3)

    result = agent.run("Find LoRA")

    assert result == {
        "ok": False,
        "answer": None,
        "steps": 3,
        "error": "Tool step limit reached",
    }
    assert executor.calls == [("search_papers", {"query": "LoRA"})]
    assert len(adapter.calls) == 3
    repeated = json.loads(adapter.calls[2]["messages"][0]["output"])
    assert adapter.calls[2]["messages"][0]["call_id"] == "call_2"
    assert repeated["error"] == "Repeated tool call"


def test_repeat_detection_resets_between_runs() -> None:
    executor = FakeExecutor()
    agent, _, _ = _agent(
        [
            _response("resp_1", [_call("search_papers", '{"query":"LoRA"}', "call_1")]),
            _response("resp_2", [], "First answer."),
            _response("resp_3", [_call("search_papers", '{"query":"LoRA"}', "call_9")]),
            _response("resp_4", [], "Second answer."),
        ],
        executor,
    )

    first = agent.run("Find LoRA")
    second = agent.run("Find LoRA again")

    assert first["ok"] is True
    assert second["ok"] is True
    assert executor.calls == [
        ("search_papers", {"query": "LoRA"}),
        ("search_papers", {"query": "LoRA"}),
    ]


def test_unrelated_malformed_arguments_are_not_the_same_repeat() -> None:
    executor = FakeExecutor()
    agent, adapter, _ = _agent(
        [
            _response(
                "resp_1",
                [
                    _call("search_papers", "{not-json", "call_bad"),
                    _call("search_papers", "[1, 2]", "call_also_bad"),
                ],
            ),
            _response("resp_2", [], "Neither call could run."),
        ],
        executor,
    )

    result = agent.run("Find papers")

    assert result["ok"] is True
    assert executor.calls == []
    outputs = adapter.calls[1]["messages"]
    assert [item["call_id"] for item in outputs] == ["call_bad", "call_also_bad"]
    assert [json.loads(item["output"])["error"] for item in outputs] == [
        "Invalid tool arguments",
        "Invalid tool arguments",
    ]


@pytest.mark.parametrize("max_steps", [0, -1, True, 1.5, "5"])
def test_invalid_max_steps_is_rejected(max_steps: object) -> None:
    with pytest.raises(ValueError, match="max_steps"):
        ResearchAgent(FakeAdapter([]), FakeExecutor(), max_steps=max_steps)  # type: ignore[arg-type]
