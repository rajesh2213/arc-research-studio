"""Unit tests for one-shot tool execution (no database or models)."""

from __future__ import annotations

from typing import Any

import pytest

from tools.executor import ToolDependencies, ToolExecutor
from tools.registry import TOOLS_REGISTRY
from tools.schemas import GET_PAPER_DETAILS_SCHEMA, SEARCH_PAPERS_SCHEMA


class FakeCorpusRepository:
    def __init__(self, paper: dict[str, Any] | None) -> None:
        self.paper = paper
        self.calls: list[str] = []

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        self.calls.append(paper_id)
        return self.paper


def test_valid_search_papers_call_returns_tool_result() -> None:
    executor = ToolExecutor()

    result = executor.execute("search_papers", {"query": "QLoRA", "limit": 1})

    assert result["tool"] == "search_papers"
    assert result["ok"] is True
    assert result["error"] is None
    assert result["result"]["ok"] is True
    assert result["result"]["found"] is True
    assert result["result"]["papers"][0]["id"] == "QLoRA_2023"


def test_unknown_tool_does_not_execute() -> None:
    called = {"count": 0}

    def fail(**kwargs: Any) -> dict[str, Any]:
        called["count"] += 1
        return {}

    executor = ToolExecutor(
        registry={"search_papers": {"schema": SEARCH_PAPERS_SCHEMA, "function": fail}}
    )

    result = executor.execute("missing_tool", {"query": "LoRA"})

    assert result == {
        "tool": "missing_tool",
        "ok": False,
        "result": None,
        "error": "Unknown tool",
    }
    assert called["count"] == 0


def test_invalid_arguments_are_rejected_before_execution() -> None:
    called = {"count": 0}

    def fail(**kwargs: Any) -> dict[str, Any]:
        called["count"] += 1
        return {}

    executor = ToolExecutor(
        registry={
            "get_paper_details": {
                "schema": GET_PAPER_DETAILS_SCHEMA,
                "function": fail,
            }
        }
    )

    missing = executor.execute("get_paper_details", {})
    unexpected = executor.execute(
        "get_paper_details",
        {"paper_id": "lora_2021", "repository": "from-the-model"},
    )
    wrong_type = executor.execute("get_paper_details", {"paper_id": 12})
    out_of_range = ToolExecutor().execute("search_papers", {"query": "LoRA", "limit": 11})
    boolean_limit = ToolExecutor().execute(
        "search_papers",
        {"query": "LoRA", "limit": True},
    )
    not_object = ToolExecutor().execute("search_papers", ["LoRA"])

    assert missing["ok"] is False
    assert missing["error"] == "Missing required argument"
    assert unexpected["error"] == "Unexpected argument"
    assert wrong_type["error"] == "Invalid argument type"
    assert out_of_range["error"] == "Invalid argument value"
    assert boolean_limit["error"] == "Invalid argument type"
    assert not_object["error"] == "Arguments must be an object"
    assert called["count"] == 0


def test_tool_exception_returns_safe_error(caplog: pytest.LogCaptureFixture) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")

    def explode(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError(secret)

    executor = ToolExecutor(
        registry={
            "search_papers": {"schema": SEARCH_PAPERS_SCHEMA, "function": explode}
        }
    )

    result = executor.execute("search_papers", {"query": "LoRA"})

    assert result["ok"] is False
    assert result["result"] is None
    assert result["error"] == "Tool execution failed"
    assert secret not in str(result)
    assert "RuntimeError" not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Tool execution failed" in caplog.text


def test_not_found_paper_is_successful_execution() -> None:
    repo = FakeCorpusRepository(None)
    executor = ToolExecutor(ToolDependencies(corpus_repository=repo))

    result = executor.execute("get_paper_details", {"paper_id": "missing"})

    assert result["tool"] == "get_paper_details"
    assert result["ok"] is True
    assert result["error"] is None
    assert result["result"]["ok"] is True
    assert result["result"]["found"] is False
    assert result["result"]["paper"] is None
    assert repo.calls == ["missing"]


def test_model_cannot_override_injected_repository() -> None:
    repo = FakeCorpusRepository({"id": "lora_2021", "title": "LoRA"})
    executor = ToolExecutor(ToolDependencies(corpus_repository=repo))

    result = executor.execute(
        "get_paper_details",
        {"paper_id": "lora_2021", "repository": {"id": "injected-by-model"}},
    )

    assert result["ok"] is False
    assert result["error"] == "Unexpected argument"
    assert repo.calls == []


def test_registry_contains_the_four_tools() -> None:
    assert {
        "search_papers",
        "retrieve_evidence",
        "get_paper_details",
        "query_research_graph",
    } <= set(TOOLS_REGISTRY)


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("retrieve_evidence", {"question": "What is LoRA?"}),
        ("get_paper_details", {"paper_id": "lora_2021"}),
    ],
)
def test_missing_trusted_dependency_is_not_taken_from_arguments(
    tool_name: str,
    arguments: dict[str, Any],
) -> None:
    executor = ToolExecutor()

    result = executor.execute(tool_name, arguments)

    assert result["ok"] is False
    assert result["error"] == "Tool is not configured"
    assert "sentence" not in str(result).lower()


def test_query_research_graph_without_repository_returns_empty_lookup() -> None:
    executor = ToolExecutor()
    result = executor.execute("query_research_graph", {"entity": "LoRA"})
    assert result["ok"] is True
    assert result["error"] is None
    assert result["result"]["found"] is False
    assert result["result"]["entity"] is None
    assert result["result"]["relationships"] is None
