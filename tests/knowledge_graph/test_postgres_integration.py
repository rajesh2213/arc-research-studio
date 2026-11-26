"""Opt-in PostgreSQL integration tests.

Skipped unless BOTH are set:
  ARC_KG_PG_TEST=1
  DATABASE_URL=postgresql+psycopg://...  (confirmed dedicated test/dev database)

These tests do not create or drop databases. They require migrations already
applied. They write rows under a reserved ``kg_test_`` paper_id prefix.
"""

from __future__ import annotations

import os
import uuid

import pytest

from knowledge_graph.database import create_database_engine, get_session_factory
from knowledge_graph.models import EntityType, RelationshipType
from knowledge_graph.repository import KnowledgeGraphRepository
from knowledge_graph.service import build_research_graph
from tests.knowledge_graph.helpers import (
    make_entity,
    make_evidence,
    make_relationship,
    valid_extraction_payload,
)

def _postgres_integration_enabled() -> bool:
    if os.environ.get("ARC_KG_PG_TEST") != "1":
        return False
    if os.environ.get("DATABASE_URL"):
        return True
    try:
        from config import load_env
        from config.settings import clear_settings_cache, get_settings

        load_env()
        clear_settings_cache()
        return bool(get_settings().database_url)
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_integration_enabled(),
    reason="Set ARC_KG_PG_TEST=1 and configure DATABASE_URL for PostgreSQL integration",
)


@pytest.fixture
def pg_repo() -> KnowledgeGraphRepository:
    engine = create_database_engine()
    factory = get_session_factory(engine)
    return KnowledgeGraphRepository(factory)


def test_postgres_entity_relationship_evidence_roundtrip(
    pg_repo: KnowledgeGraphRepository,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    paper_id = f"kg_test_paper_{suffix}"
    method_id = f"kg_test_method_{suffix}"
    paper = make_entity(paper_id, EntityType.PAPER, f"KG Test Paper {suffix}")
    method = make_entity(method_id, EntityType.METHOD, f"KG Test Method {suffix}")
    pg_repo.upsert_entity(paper)
    pg_repo.upsert_entity(method)
    assert pg_repo.upsert_entity(paper) == paper_id

    rel = make_relationship(
        paper_id,
        RelationshipType.INTRODUCES,
        method_id,
        (
            make_evidence(
                "We introduce GraphNet.",
                paper_id=paper_id,
                chunk_id=f"{paper_id}_chunk_001",
            ),
        ),
    )
    rel_id = pg_repo.upsert_relationship(rel)
    assert pg_repo.upsert_relationship(rel) == rel_id

    got = pg_repo.get_entity(paper_id)
    assert got is not None
    assert got["canonical_name"] == paper.canonical_name

    outgoing = pg_repo.get_outgoing_relationships(paper_id)
    assert len(outgoing) == 1
    assert outgoing[0]["evidence"][0]["quote"] == "We introduce GraphNet."


def test_postgres_build_research_graph_idempotent(
    pg_repo: KnowledgeGraphRepository,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    paper_id = f"kg_test_build_{suffix}"
    chunks = [
        {
            "chunk_id": "DemoPaper_2024_chunk_001",
            "paper_id": paper_id,
            "page_start": 1,
            "page_end": 1,
            "text": (
                "We introduce GraphNet. GraphNet extends PriorNet. "
                "We evaluate GraphNet on ImageNet. Accuracy is 91.2%. "
                "GraphNet fails on long documents. "
                "Claim A asserts X. Claim B asserts not X."
            ),
        },
        {
            "chunk_id": "DemoPaper_2024_chunk_002",
            "paper_id": paper_id,
            "page_start": 2,
            "page_end": 2,
            "text": "Claim B asserts not X. Prior work claimed X holds.",
        },
    ]
    stats1 = build_research_graph(
        repository=pg_repo,
        paper_id=paper_id,
        paper_title=f"Build {suffix}",
        chunks=chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    stats2 = build_research_graph(
        repository=pg_repo,
        paper_id=paper_id,
        paper_title=f"Build {suffix}",
        chunks=chunks,
        generate_json=lambda _p: valid_extraction_payload(),
    )
    assert stats1["relationships_persisted"] == stats2["relationships_persisted"]
    paper = pg_repo.get_entity(paper_id)
    assert paper is not None
    assert paper["type"] == "Paper"
