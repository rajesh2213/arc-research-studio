"""Service orchestration and offline graph-build integration tests."""

from __future__ import annotations

import pytest

from knowledge_graph.service import build_research_graph, make_generate_json
from tests.knowledge_graph.helpers import (
    InMemoryKnowledgeGraphRepository,
    PAPER_ID,
    PAPER_TITLE,
    valid_extraction_payload,
)


class _FakeGenerator:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[dict] = []

    def generate(self, prompt: str, max_new_tokens: int = 0, temperature: float = 0.0) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            }
        )
        return self.text


def test_make_generate_json_adapts_text_generator() -> None:
    model = _FakeGenerator('{"entities":[],"relationships":[]}')
    generate = make_generate_json(model, max_new_tokens=512, temperature=0.1)
    assert generate("hello") == '{"entities":[],"relationships":[]}'
    assert model.calls[0]["max_new_tokens"] == 512
    assert model.calls[0]["temperature"] == 0.1


def test_graph_build_from_mocked_chunks_is_idempotent(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    stats1 = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    entity_count = len(repo.entities)
    rel_count = len(repo.relationships)
    evidence_count = len(repo.evidence)

    stats2 = build_research_graph(
        repository=repo,
        paper_id=PAPER_ID,
        paper_title=PAPER_TITLE,
        chunks=sample_chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    assert stats1["relationships_persisted"] >= 1
    assert stats2["relationships_persisted"] >= 1
    assert stats1["relationships_skipped"] == 0
    assert stats1["skipped_relationship_errors"] == []
    assert stats2["relationships_skipped"] == 0
    assert len(repo.entities) == entity_count
    assert len(repo.relationships) == rel_count
    assert len(repo.evidence) == evidence_count

    known_ids = set(repo.entities)
    for rel in repo.relationships.values():
        assert rel["source_id"] in known_ids
        assert rel["target_id"] in known_ids
    chunk_ids = {c["chunk_id"] for c in sample_chunks}
    for ev in repo.evidence.values():
        assert ev["chunk_id"] in chunk_ids
        assert ev["paper_id"] == PAPER_ID


def test_malformed_extraction_does_not_persist(sample_chunks) -> None:
    repo = InMemoryKnowledgeGraphRepository()
    with pytest.raises(ValueError, match="invalid JSON"):
        build_research_graph(
            repository=repo,
            paper_id=PAPER_ID,
            paper_title=PAPER_TITLE,
            chunks=sample_chunks,
            generate_json=lambda _p: "{bad",
        )
    assert repo.entities == {}
    assert repo.relationships == {}
