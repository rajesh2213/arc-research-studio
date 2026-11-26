"""Database layer must be importable without connecting to PostgreSQL."""

from __future__ import annotations

import knowledge_graph
import knowledge_graph.database as database
import knowledge_graph.db_models as db_models


def test_package_exports_expected_symbols() -> None:
    assert hasattr(knowledge_graph, "KnowledgeGraphRepository")
    assert hasattr(knowledge_graph, "extract_graph")
    assert hasattr(knowledge_graph, "build_research_graph")
    assert hasattr(knowledge_graph, "find_papers_using_method")


def test_create_engine_validates_lazily_without_connecting(monkeypatch) -> None:
    from config.settings import Settings

    empty = Settings.model_construct(database_url=None)
    monkeypatch.setattr("config.settings.get_settings", lambda: empty)
    with __import__("pytest").raises(ValueError, match="DATABASE_URL is not set"):
        database.create_database_engine(None)


def test_orm_tables_defined() -> None:
    names = {t.name for t in db_models.Base.metadata.tables.values()}
    assert names == {
        "research_papers",
        "research_chunks",
        "research_chunk_embeddings",
        "research_entities",
        "research_relationships",
        "relationship_evidence",
    }
    rel_table = db_models.Base.metadata.tables["research_relationships"]
    check_sql = " ".join(
        str(c.sqltext) for c in rel_table.constraints if hasattr(c, "sqltext")
    )
    assert "IDENTIFIES_LIMITATION" in check_sql
    assert "IDENTIFIED_LIMITATION" not in check_sql
