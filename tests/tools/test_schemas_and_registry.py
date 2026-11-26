"""Schema shape and registry wiring tests (no tool execution)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import pytest

from knowledge_graph.models import RelationshipType
from tools.registry import TOOLS_REGISTRY
from tools.schemas import (
    GET_PAPER_DETAILS_SCHEMA,
    QUERY_RESEARCH_GRAPH_SCHEMA,
    RETRIEVE_EVIDENCE_SCHEMA,
    SEARCH_PAPERS_SCHEMA,
)
from tools.wrappers import (
    get_paper_details,
    query_research_graph,
    retrieve_evidence,
    search_papers,
)

ALL_TOOL_SCHEMAS = (
    SEARCH_PAPERS_SCHEMA,
    RETRIEVE_EVIDENCE_SCHEMA,
    GET_PAPER_DETAILS_SCHEMA,
    QUERY_RESEARCH_GRAPH_SCHEMA,
)

EXPECTED_TOOL_NAMES = frozenset(
    {
        "search_papers",
        "retrieve_evidence",
        "get_paper_details",
        "query_research_graph",
    }
)

RELATIONSHIP_ENUM_VALUES = [item.value for item in RelationshipType]


def _input_schema(schema: dict[str, Any]) -> dict[str, Any]:
    return schema["input_schema"]


def _property(schema: dict[str, Any], field: str) -> dict[str, Any]:
    return _input_schema(schema)["properties"][field]


@pytest.mark.parametrize("schema", ALL_TOOL_SCHEMAS, ids=lambda s: s["name"])
def test_tool_schema_top_level_structure(schema: dict[str, Any]) -> None:
    assert isinstance(schema["name"], str) and schema["name"].strip()
    assert isinstance(schema["description"], str) and schema["description"].strip()
    input_schema = schema["input_schema"]
    assert input_schema["type"] == "object"
    assert isinstance(input_schema["properties"], dict)
    assert isinstance(input_schema["required"], list)
    assert input_schema["additionalProperties"] is False


def test_tool_schema_names_are_unique() -> None:
    names = [schema["name"] for schema in ALL_TOOL_SCHEMAS]
    assert len(names) == len(set(names))


def test_search_papers_schema_required_fields_and_limit() -> None:
    schema = SEARCH_PAPERS_SCHEMA
    assert _input_schema(schema)["required"] == ["query"]
    limit = _property(schema, "limit")
    assert limit["type"] == "integer"
    assert limit["minimum"] == 1
    assert limit["maximum"] == 10
    assert limit["default"] == 5
    assert _property(schema, "query")["type"] == "string"


def test_retrieve_evidence_schema_required_fields_and_top_k() -> None:
    schema = RETRIEVE_EVIDENCE_SCHEMA
    assert _input_schema(schema)["required"] == ["question"]
    top_k = _property(schema, "top_k")
    assert top_k["type"] == "integer"
    assert top_k["minimum"] == 1
    assert top_k["maximum"] == 10
    assert top_k["default"] == 5
    assert _property(schema, "question")["type"] == "string"


def test_get_paper_details_schema_requires_paper_id() -> None:
    schema = GET_PAPER_DETAILS_SCHEMA
    assert _input_schema(schema)["required"] == ["paper_id"]
    assert _property(schema, "paper_id")["type"] == "string"


def test_query_research_graph_schema_entity_and_relationship_enum() -> None:
    schema = QUERY_RESEARCH_GRAPH_SCHEMA
    assert _input_schema(schema)["required"] == ["entity"]
    assert _property(schema, "entity")["type"] == "string"
    rel = _property(schema, "relationship_type")
    assert rel["type"] == "string"
    assert rel["enum"] == RELATIONSHIP_ENUM_VALUES
    assert set(rel["enum"]) == {item.value for item in RelationshipType}


def test_registry_keys_match_expected_tools() -> None:
    # Core literature tools remain registered; scholarly connector tools may
    # also appear in the product registry.
    assert EXPECTED_TOOL_NAMES <= frozenset(TOOLS_REGISTRY)


def test_registry_tool_names_are_unique_and_match_schema_names() -> None:
    for name, entry in TOOLS_REGISTRY.items():
        assert entry["schema"]["name"] == name


def test_registry_entries_expose_callable_functions() -> None:
    expected: dict[str, Callable[..., Any]] = {
        "search_papers": search_papers,
        "retrieve_evidence": retrieve_evidence,
        "get_paper_details": get_paper_details,
        "query_research_graph": query_research_graph,
    }
    for name, fn in expected.items():
        entry = TOOLS_REGISTRY[name]
        assert "schema" in entry
        assert "function" in entry
        assert callable(entry["function"])
        assert entry["function"] is fn
        assert inspect.isfunction(entry["function"])
    for name, entry in TOOLS_REGISTRY.items():
        assert callable(entry["function"])
        assert inspect.isfunction(entry["function"])
