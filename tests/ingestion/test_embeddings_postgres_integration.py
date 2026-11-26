"""Opt-in PostgreSQL integration tests for chunk embedding persistence.

Skipped unless BOTH are set:
  ARC_KG_PG_TEST=1
  DATABASE_URL=postgresql+psycopg://...  (confirmed dedicated test/dev database)

These tests do not create or drop databases. They require migrations already
applied through ``d1e2f3a4b5c6``. They write rows under a reserved
``emb_test_`` paper_id prefix and clean up by deleting the paper.
"""

from __future__ import annotations

import hashlib
import os
import uuid

import numpy as np
import pytest
from sqlalchemy import select, text

from embeddings.vector_codec import encode_float32_le
from ingestion.repository import ResearchCorpusRepository
from knowledge_graph.database import create_database_engine, get_session_factory
from knowledge_graph.db_models import ResearchChunkEmbeddingRow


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

MODEL = "emb-test-model"


def _sha(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


@pytest.fixture
def corpus_repo() -> ResearchCorpusRepository:
    engine = create_database_engine()
    factory = get_session_factory(engine)
    return ResearchCorpusRepository(factory)


def _cleanup_paper(repo: ResearchCorpusRepository, paper_id: str) -> None:
    with repo.session_factory.begin() as session:
        session.execute(
            text("DELETE FROM research_papers WHERE id = :paper_id"),
            {"paper_id": paper_id},
        )


def _seed_paper_with_chunk(
    repo: ResearchCorpusRepository,
    *,
    paper_id: str,
    chunk_id: str,
    text: str = "embedding persistence probe",
) -> str:
    repo.upsert_paper(
        {
            "id": paper_id,
            "title": f"Embedding Test {paper_id}",
            "authors": ["ARC Tester"],
        }
    )
    repo.replace_chunks(
        paper_id,
        [
            {
                "chunk_id": chunk_id,
                "paper_id": paper_id,
                "section": None,
                "page_start": 1,
                "page_end": 1,
                "text": text,
                "token_count": max(1, len(text.split())),
                "strategy": "fixed",
            }
        ],
        chunking_config={"chunk_size": 64, "overlap": 0},
    )
    return _sha(text)


def test_postgres_embedding_upsert_readback_and_unique_key(
    corpus_repo: ResearchCorpusRepository,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    paper_id = f"emb_test_paper_{suffix}"
    chunk_id = f"{paper_id}_chunk_001"
    try:
        content_sha = _seed_paper_with_chunk(corpus_repo, paper_id=paper_id, chunk_id=chunk_id)
        vector = [0.25, -0.5, 0.0, 1.0]
        written = corpus_repo.upsert_embeddings(
            [
                {
                    "chunk_id": chunk_id,
                    "model_name": MODEL,
                    "content_sha256": content_sha,
                    "vector": vector,
                }
            ]
        )
        assert written == 1

        # Idempotent update of the same composite key
        updated = corpus_repo.upsert_embeddings(
            [
                {
                    "chunk_id": chunk_id,
                    "model_name": MODEL,
                    "content_sha256": content_sha,
                    "vector": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        )
        assert updated == 1

        result = corpus_repo.get_embeddings([chunk_id], model_name=MODEL)
        assert set(result["embeddings"]) == {chunk_id}
        assert result["missing"] == []
        assert result["stale"] == []
        got = result["embeddings"][chunk_id]
        assert got["dimension"] == 4
        assert got["model_name"] == MODEL
        np.testing.assert_allclose(
            got["vector"],
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            rtol=0,
            atol=0,
        )

        with corpus_repo.session_factory() as session:
            rows = session.scalars(
                select(ResearchChunkEmbeddingRow).where(
                    ResearchChunkEmbeddingRow.chunk_id == chunk_id,
                    ResearchChunkEmbeddingRow.model_name == MODEL,
                )
            ).all()
            assert len(rows) == 1
    finally:
        _cleanup_paper(corpus_repo, paper_id)


def test_postgres_replace_chunks_cascades_embeddings_only_for_that_paper(
    corpus_repo: ResearchCorpusRepository,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    paper_a = f"emb_test_cascade_a_{suffix}"
    paper_b = f"emb_test_cascade_b_{suffix}"
    chunk_a = f"{paper_a}_chunk_001"
    chunk_b = f"{paper_b}_chunk_001"
    try:
        hash_a = _seed_paper_with_chunk(
            corpus_repo, paper_id=paper_a, chunk_id=chunk_a, text="paper A chunk"
        )
        hash_b = _seed_paper_with_chunk(
            corpus_repo, paper_id=paper_b, chunk_id=chunk_b, text="paper B chunk"
        )
        corpus_repo.upsert_embeddings(
            [
                {
                    "chunk_id": chunk_a,
                    "model_name": MODEL,
                    "content_sha256": hash_a,
                    "vector": [0.1, 0.2],
                },
                {
                    "chunk_id": chunk_b,
                    "model_name": MODEL,
                    "content_sha256": hash_b,
                    "vector": [0.3, 0.4],
                },
            ]
        )

                                                                                   
        new_text = "paper A replacement"
        corpus_repo.replace_chunks(
            paper_a,
            [
                {
                    "chunk_id": chunk_a,
                    "paper_id": paper_a,
                    "section": None,
                    "page_start": 1,
                    "page_end": 1,
                    "text": new_text,
                    "token_count": 3,
                    "strategy": "fixed",
                }
            ],
            chunking_config={"chunk_size": 64, "overlap": 0},
        )

        result_a = corpus_repo.get_embeddings([chunk_a], model_name=MODEL)
        assert result_a["embeddings"] == {}
        assert result_a["missing"] == [chunk_a]

        result_b = corpus_repo.get_embeddings([chunk_b], model_name=MODEL)
        assert set(result_b["embeddings"]) == {chunk_b}
        assert result_b["stale"] == []
        np.testing.assert_allclose(
            result_b["embeddings"][chunk_b]["vector"],
            np.asarray([0.3, 0.4], dtype=np.float32),
            rtol=0,
            atol=1e-6,
        )
    finally:
        _cleanup_paper(corpus_repo, paper_a)
        _cleanup_paper(corpus_repo, paper_b)


def test_postgres_stale_hash_not_returned_as_current(
    corpus_repo: ResearchCorpusRepository,
) -> None:
    suffix = uuid.uuid4().hex[:8]
    paper_id = f"emb_test_stale_{suffix}"
    chunk_id = f"{paper_id}_chunk_001"
    try:
        content_sha = _seed_paper_with_chunk(
            corpus_repo, paper_id=paper_id, chunk_id=chunk_id, text="original"
        )
        payload, dimension = encode_float32_le([1.0, 2.0, 3.0])
                                                                       
        with corpus_repo.session_factory.begin() as session:
            session.add(
                ResearchChunkEmbeddingRow(
                    chunk_id=chunk_id,
                    model_name=MODEL,
                    dimension=dimension,
                    vector=payload,
                    content_sha256="f" * 64,
                )
            )

        result = corpus_repo.get_embeddings([chunk_id], model_name=MODEL)
        assert result["embeddings"] == {}
        assert result["stale"] == [chunk_id]
        assert content_sha != "f" * 64
    finally:
        _cleanup_paper(corpus_repo, paper_id)
