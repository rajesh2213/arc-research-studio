"""Offline tests for LangChain tool wrappers (no network or database)."""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from agents.research_agent import serialize_tool_result
from knowledge_graph.models import RelationshipType
from tests.tools.test_retrieve_evidence import expected_retrieve_call
from tools.executor import ToolDependencies, ToolExecutor
from tools.langchain_tools import build_langchain_tools
from tools.registry import TOOLS_REGISTRY
from tools.schemas import SEARCH_PAPERS_SCHEMA


class RecordingExecutor:
    def __init__(self, result: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.result = result

    def execute(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        if self.result is not None:
            return self.result
        return {"tool": name, "ok": True, "result": {"arguments": arguments}, "error": None}


class FakeCorpusRepository:
    def __init__(self, paper: dict[str, Any] | None) -> None:
        self.paper = paper
        self.calls: list[str] = []

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        self.calls.append(paper_id)
        return self.paper


class FakeRetrievalFacade:
    def __init__(self, evidence: list[dict[str, Any]]) -> None:
        self.evidence = evidence
        self.calls: list[dict[str, Any]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        self.calls.append({"query": query, "top_k": top_k, **kwargs})
        return self.evidence


class FakeGraphRepository:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        self.calls.append(("get_entity", entity_id))
        return {"id": "lora", "type": "Method", "canonical_name": entity_id, "attributes": {}}

    def find_entities(self, name: str, entity_type: str | None = None) -> list[dict[str, Any]]:
        self.calls.append(("find_entities", name))
        return []

    def get_outgoing_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        self.calls.append(("get_outgoing_relationships", entity_id))
        return [
            {
                "id": "rel_uses",
                "source_id": entity_id,
                "relationship_type": "USES",
                "target_id": "adapter",
                "confidence": 1.0,
                "evidence": [],
            }
        ]

    def get_incoming_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        self.calls.append(("get_incoming_relationships", entity_id))
        return []


def _tools(executor: Any) -> dict[str, Any]:
    built = build_langchain_tools(executor)
    return {tool.name: tool for tool in built}


def test_builds_one_tool_per_registry_entry() -> None:
    tools = _tools(RecordingExecutor())

    assert list(tools) == list(TOOLS_REGISTRY)
    for name, tool in tools.items():
        assert tool.description == TOOLS_REGISTRY[name]["schema"]["description"]


def test_required_arguments_are_rejected_before_execution() -> None:
    executor = RecordingExecutor()
    tools = _tools(executor)

    for name, payload in (
        ("search_papers", {}),
        ("retrieve_evidence", {}),
        ("get_paper_details", {}),
        ("query_research_graph", {}),
    ):
        with pytest.raises(ValidationError):
            tools[name].invoke(payload)

    assert executor.calls == []


def test_optional_integer_defaults_are_applied() -> None:
    executor = RecordingExecutor()
    tools = _tools(executor)

    tools["search_papers"].invoke({"query": "LoRA"})
    tools["retrieve_evidence"].invoke({"question": "How does LoRA work?"})

    assert executor.calls == [
        ("search_papers", {"query": "LoRA", "limit": 5}),
        ("retrieve_evidence", {"question": "How does LoRA work?", "top_k": 5}),
    ]


@pytest.mark.parametrize("limit", [0, 11])
def test_integer_bounds_are_enforced(limit: int) -> None:
    executor = RecordingExecutor()
    tool = _tools(executor)["search_papers"]

    with pytest.raises(ValidationError):
        tool.invoke({"query": "LoRA", "limit": limit})

    assert executor.calls == []


def test_boolean_is_not_accepted_as_an_integer() -> None:
    executor = RecordingExecutor()
    tool = _tools(executor)["search_papers"]

    with pytest.raises(ValidationError):
        tool.invoke({"query": "LoRA", "limit": True})

    assert executor.calls == []


def test_relationship_type_schema_advertises_the_enum() -> None:
    tool = _tools(RecordingExecutor())["query_research_graph"]
    schema = tool.args_schema.model_json_schema()

    assert schema["properties"]["relationship_type"]["enum"] == [
        item.value for item in RelationshipType
    ]


def test_invalid_relationship_type_does_not_call_the_repository() -> None:
    repository = FakeGraphRepository()
    executor = ToolExecutor(ToolDependencies(graph_repository=repository))
    tool = _tools(executor)["query_research_graph"]

    with pytest.raises(ValidationError):
        tool.invoke({"entity": "LoRA", "relationship_type": "NOT_A_TYPE"})

    assert repository.calls == []


def test_omitted_relationship_type_queries_every_relationship() -> None:
    repository = FakeGraphRepository()
    executor = ToolExecutor(ToolDependencies(graph_repository=repository))
    tool = _tools(executor)["query_research_graph"]

    payload = json.loads(tool.invoke({"entity": "LoRA"}))

    assert payload["ok"] is True
    assert payload["result"]["found"] is True
    assert [row["relationship_type"] for row in payload["result"]["relationships"]] == ["USES"]
    assert ("get_entity", "LoRA") in repository.calls


def test_unexpected_argument_is_rejected() -> None:
    repository = FakeCorpusRepository({"id": "lora_2021", "title": "LoRA"})
    executor = ToolExecutor(ToolDependencies(corpus_repository=repository))
    tool = _tools(executor)["get_paper_details"]

    with pytest.raises(ValidationError):
        tool.invoke({"paper_id": "lora_2021", "repository": "from-the-model"})

    assert repository.calls == []


def test_search_papers_uses_the_local_catalog() -> None:
    tool = _tools(ToolExecutor())["search_papers"]

    payload = json.loads(tool.invoke({"query": "QLoRA", "limit": 1}))

    assert payload["ok"] is True
    assert payload["error"] is None
    assert payload["result"]["papers"][0]["id"] == "QLoRA_2023"


def test_retrieve_evidence_uses_the_injected_facade() -> None:
    facade = FakeRetrievalFacade(
        [
            {
                "chunk_id": "lora_2021_chunk_001",
                "paper_id": "lora_2021",
                "page_start": 1,
                "page_end": 2,
                "text": "We propose low-rank adaptation.",
            }
        ]
    )
    executor = ToolExecutor(ToolDependencies(retrieval_facade=facade))
    tool = _tools(executor)["retrieve_evidence"]

    payload = json.loads(tool.invoke({"question": "How does LoRA work?", "top_k": 1}))

    assert payload["ok"] is True
    assert payload["result"]["evidence"][0]["chunk_id"] == "lora_2021_chunk_001"
    assert facade.calls == [
        expected_retrieve_call("How does LoRA work?", 1)
    ]


def test_get_paper_details_uses_the_injected_repository() -> None:
    repository = FakeCorpusRepository({"id": "lora_2021", "title": "LoRA"})
    executor = ToolExecutor(ToolDependencies(corpus_repository=repository))
    tool = _tools(executor)["get_paper_details"]

    payload = json.loads(tool.invoke({"paper_id": "lora_2021"}))

    assert payload["ok"] is True
    assert payload["result"]["found"] is True
    assert payload["result"]["paper"]["id"] == "lora_2021"
    assert repository.calls == ["lora_2021"]


def test_query_research_graph_uses_the_injected_repository() -> None:
    repository = FakeGraphRepository()
    executor = ToolExecutor(ToolDependencies(graph_repository=repository))
    tool = _tools(executor)["query_research_graph"]

    payload = json.loads(tool.invoke({"entity": "LoRA", "relationship_type": "USES"}))

    assert payload["ok"] is True
    assert payload["result"]["entity"]["id"] == "lora"
    assert repository.calls[0] == ("get_entity", "LoRA")


def test_missing_dependency_returns_the_executor_error() -> None:
    tool = _tools(ToolExecutor())["get_paper_details"]

    payload = json.loads(tool.invoke({"paper_id": "lora_2021"}))

    assert payload == {
        "tool": "get_paper_details",
        "ok": False,
        "result": None,
        "error": "Tool is not configured",
    }


def test_tool_exception_returns_a_safe_error_envelope() -> None:
    def explode(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("postgresql://arc_user:secret@localhost/arc_db")

    executor = ToolExecutor(
        registry={"search_papers": {"schema": SEARCH_PAPERS_SCHEMA, "function": explode}}
    )
    tool = _tools(executor)["search_papers"]

    payload = json.loads(tool.invoke({"query": "LoRA"}))

    assert payload["ok"] is False
    assert payload["error"] == "Tool execution failed"
    assert "secret" not in json.dumps(payload)
    assert "RuntimeError" not in json.dumps(payload)


def test_not_found_paper_is_a_successful_envelope() -> None:
    repository = FakeCorpusRepository(None)
    executor = ToolExecutor(ToolDependencies(corpus_repository=repository))
    tool = _tools(executor)["get_paper_details"]

    payload = json.loads(tool.invoke({"paper_id": "missing"}))

    assert payload["ok"] is True
    assert payload["result"]["found"] is False
    assert payload["result"]["paper"] is None


def test_provenance_identifiers_survive_serialization() -> None:
    envelope = {
        "tool": "retrieve_evidence",
        "ok": True,
        "result": {
            "evidence": [
                {
                    "chunk_id": "lora_2021_chunk_001",
                    "paper_id": "lora_2021",
                    "page_start": 1,
                    "page_end": 2,
                    "quote": "We introduce LoRA.",
                }
            ]
        },
        "error": None,
    }
    tool = _tools(RecordingExecutor(envelope))["search_papers"]

    evidence = json.loads(tool.invoke({"query": "LoRA"}))["result"]["evidence"][0]

    assert evidence["chunk_id"] == "lora_2021_chunk_001"
    assert evidence["paper_id"] == "lora_2021"
    assert evidence["quote"] == "We introduce LoRA."
    assert evidence["page_start"] == 1
    assert evidence["page_end"] == 2


def test_tool_output_matches_research_agent_serializer() -> None:
    envelope = {
        "tool": "retrieve_evidence",
        "ok": True,
        "result": {
            "evidence": [
                {
                    "chunk_id": "lora_2021_chunk_001",
                    "paper_id": "lora_2021",
                    "published_at": date(2021, 6, 17),
                    "created_at": datetime(2021, 6, 17, 1, 2, 3),
                    "embedding": np.asarray([0.25, -0.5], dtype=np.float32),
                    "score": np.float32(0.5),
                }
            ]
        },
        "error": None,
    }
    tool = _tools(RecordingExecutor(envelope))["search_papers"]

    assert tool.invoke({"query": "LoRA"}) == serialize_tool_result(envelope, 10000)
