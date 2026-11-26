"""Unit tests for tools.wrappers.query_research_graph (no PostgreSQL)."""

from __future__ import annotations

from typing import Any

import pytest

from knowledge_graph.models import RelationshipType
from tools.wrappers import query_research_graph


def _entity(entity_id: str, name: str, entity_type: str = "Method") -> dict[str, Any]:
    return {
        "id": entity_id,
        "type": entity_type,
        "canonical_name": name,
        "attributes": {},
    }


def _relationship(
    rel_id: str,
    source_id: str,
    relationship_type: str,
    target_id: str,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": rel_id,
        "source_id": source_id,
        "relationship_type": relationship_type,
        "target_id": target_id,
        "confidence": 0.9,
        "evidence": evidence
        if evidence is not None
        else [
            {
                "id": f"{rel_id}_ev",
                "paper_id": "lora_2021",
                "chunk_id": "lora_2021_chunk_001",
                "page_start": 1,
                "page_end": 2,
                "quote": "We introduce LoRA.",
                "role": "general",
            }
        ],
    }


class FakeGraphRepository:
    def __init__(
        self,
        *,
        by_id: dict[str, dict[str, Any]] | None = None,
        by_name: dict[str, list[dict[str, Any]]] | None = None,
        outgoing: dict[str, list[dict[str, Any]]] | None = None,
        incoming: dict[str, list[dict[str, Any]]] | None = None,
        error_on: str | None = None,
        error: Exception | None = None,
    ) -> None:
        self.by_id = by_id or {}
        self.by_name = by_name or {}
        self.outgoing = outgoing or {}
        self.incoming = incoming or {}
        self.error_on = error_on
        self.error = error or RuntimeError("db secret")
        self.calls: list[tuple[Any, ...]] = []

    def _record(self, call: tuple[Any, ...]) -> None:
        self.calls.append(call)
        if self.error_on == call[0]:
            raise self.error

    def get_entity(self, entity_id: str) -> dict[str, Any] | None:
        self._record(("get_entity", entity_id))
        return self.by_id.get(entity_id)

    def find_entities(
        self, name: str, entity_type: str | None = None
    ) -> list[dict[str, Any]]:
        self._record(("find_entities", name, entity_type))
        return list(self.by_name.get(name, []))

    def get_outgoing_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        self._record(("get_outgoing_relationships", entity_id))
        return list(self.outgoing.get(entity_id, []))

    def get_incoming_relationships(self, entity_id: str) -> list[dict[str, Any]]:
        self._record(("get_incoming_relationships", entity_id))
        return list(self.incoming.get(entity_id, []))


def test_lookup_by_id_does_not_search_by_name() -> None:
    lora = _entity("method_lora", "LoRA")
    uses = _relationship("rel_uses", "paper_lora", "USES", "method_lora")
    repo = FakeGraphRepository(
        by_id={"method_lora": lora},
        outgoing={"method_lora": [uses]},
    )

    result = query_research_graph("method_lora", repo)

    assert result["ok"] is True
    assert result["found"] is True
    assert result["entity"] is lora
    assert result["relationships"] == [uses]
    assert ("find_entities", "method_lora", None) not in repo.calls
    assert ("get_entity", "method_lora") in repo.calls


def test_lookup_by_name_uses_find_entities_after_id_miss() -> None:
    lora = _entity("method_lora", "LoRA")
    repo = FakeGraphRepository(by_name={"LoRA": [lora]})

    result = query_research_graph("  LoRA  ", repo)

    assert result["entity"] is lora
    assert repo.calls[:2] == [
        ("get_entity", "LoRA"),
        ("find_entities", "LoRA", None),
    ]


@pytest.mark.parametrize("entity", ["", "   ", "\t\n"])
def test_blank_entity_rejected_before_repository(entity: str) -> None:
    repo = FakeGraphRepository(by_id={"method_lora": _entity("method_lora", "LoRA")})

    result = query_research_graph(entity, repo)

    assert result == {
        "ok": False,
        "found": False,
        "entity": None,
        "relationships": None,
        "error": "Entity is required",
    }
    assert repo.calls == []


def test_missing_entity_is_successful_lookup_with_no_matches() -> None:
    repo = FakeGraphRepository()

    result = query_research_graph("GraphNet", repo)

    assert result == {
        "ok": True,
        "found": False,
        "entity": None,
        "relationships": [],
        "error": None,
    }
    assert [call[0] for call in repo.calls] == ["get_entity", "find_entities"]


def test_known_entity_with_no_relationships_returns_empty_list() -> None:
    lora = _entity("method_lora", "LoRA")
    repo = FakeGraphRepository(by_id={"method_lora": lora})

    result = query_research_graph("method_lora", repo)

    assert result == {
        "ok": True,
        "found": True,
        "entity": lora,
        "relationships": [],
        "error": None,
    }


def test_filters_by_valid_relationship_type_and_preserves_evidence() -> None:
    lora = _entity("method_lora", "LoRA")
    evidence = [
        {
            "id": "ev1",
            "paper_id": "lora_2021",
            "chunk_id": "lora_2021_chunk_001",
            "page_start": 3,
            "page_end": 4,
            "quote": "LoRA freezes the pretrained weights.",
            "role": "general",
        }
    ]
    uses = _relationship("rel_uses", "paper_qlora", "USES", "method_lora", evidence)
    introduces = _relationship(
        "rel_intro", "paper_lora", "INTRODUCES", "method_lora"
    )
    repo = FakeGraphRepository(
        by_id={"method_lora": lora},
        outgoing={"method_lora": [introduces]},
        incoming={"method_lora": [uses]},
    )

    result = query_research_graph("method_lora", repo, relationship_type=" USES ")

    assert result["ok"] is True
    assert result["found"] is True
    assert result["relationships"] == [uses]
    assert result["relationships"][0] is uses
    assert result["relationships"][0]["evidence"] is evidence
    assert result["relationships"][0]["evidence"][0]["chunk_id"] == "lora_2021_chunk_001"
    assert result["relationships"][0]["evidence"][0]["quote"] == (
        "LoRA freezes the pretrained weights."
    )


def test_none_relationship_type_returns_outgoing_and_incoming() -> None:
    lora = _entity("method_lora", "LoRA")
    introduces = _relationship("rel_intro", "method_lora", "INTRODUCES", "method_adalora")
    uses = _relationship("rel_uses", "paper_qlora", "USES", "method_lora")
    repo = FakeGraphRepository(
        by_id={"method_lora": lora},
        outgoing={"method_lora": [introduces]},
        incoming={"method_lora": [uses]},
    )

    result = query_research_graph("method_lora", repo, relationship_type=None)

    assert result["ok"] is True
    assert result["found"] is True
    assert result["relationships"] == [introduces, uses]
    assert {row["relationship_type"] for row in result["relationships"]} == {
        "INTRODUCES",
        "USES",
    }


@pytest.mark.parametrize("relationship_type", [item.value for item in RelationshipType])
def test_every_relationship_type_enum_value_is_accepted(relationship_type: str) -> None:
    lora = _entity("method_lora", "LoRA")
    edge = _relationship("rel", "method_lora", relationship_type, "other")
    repo = FakeGraphRepository(
        by_id={"method_lora": lora},
        outgoing={"method_lora": [edge]},
    )

    result = query_research_graph("method_lora", repo, relationship_type=relationship_type)

    assert result["ok"] is True
    assert result["relationships"] == [edge]


def test_invalid_relationship_type_rejected_before_relationship_query() -> None:
    lora = _entity("method_lora", "LoRA")
    repo = FakeGraphRepository(by_id={"method_lora": lora})

    result = query_research_graph("method_lora", repo, relationship_type="NOT_A_TYPE")

    assert result == {
        "ok": False,
        "found": False,
        "entity": None,
        "relationships": None,
        "error": "Unknown relationship type",
    }
    assert repo.calls == []


def test_ambiguous_name_returns_matches_without_querying_relationships() -> None:
    method = _entity("method_lora", "LoRA", "Method")
    paper = _entity("paper_lora", "LoRA", "Paper")
    repo = FakeGraphRepository(by_name={"LoRA": [method, paper]})

    result = query_research_graph("LoRA", repo)

    assert result["ok"] is False
    assert result["found"] is False
    assert result["entity"] is None
    assert result["relationships"] is None
    assert result["error"] == "Ambiguous entity name"
    assert result["matches"][0] is method
    assert result["matches"][1] is paper
    assert "get_outgoing_relationships" not in [call[0] for call in repo.calls]
    assert "get_incoming_relationships" not in [call[0] for call in repo.calls]


def test_repository_exception_returns_safe_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "sk-sentinel-secret"
    caplog.set_level("DEBUG")
    repo = FakeGraphRepository(
        by_id={"method_lora": _entity("method_lora", "LoRA")},
        error_on="get_outgoing_relationships",
        error=RuntimeError(secret),
    )

    result = query_research_graph("method_lora", repo, relationship_type="USES")

    assert result == {
        "ok": False,
        "found": False,
        "entity": None,
        "relationships": None,
        "error": "Error querying research graph",
    }
    assert secret not in str(result)
    assert "RuntimeError" not in str(result)
    assert secret not in caplog.text
    assert "Traceback" not in caplog.text
    assert "Error querying research graph" in caplog.text
