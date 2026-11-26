"""Offline tests for ResearchCorpusRepository embedding persistence."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from embeddings.vector_codec import encode_float32_le
from ingestion.repository import ResearchCorpusRepository


MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_ID = "paper_chunk_001"
HASH = "a" * 64


def _chunk_row(
    chunk_id: str = CHUNK_ID,
    content_sha256: str = HASH,
) -> MagicMock:
    row = MagicMock()
    row.id = chunk_id
    row.content_sha256 = content_sha256
    return row


def _emb_row(
    *,
    chunk_id: str,
    model_name: str,
    vector: list[float],
    content_sha256: str,
) -> MagicMock:
    payload, dimension = encode_float32_le(vector)
    row = MagicMock()
    row.chunk_id = chunk_id
    row.model_name = model_name
    row.dimension = dimension
    row.vector = payload
    row.content_sha256 = content_sha256
    return row


def _repo_session(
    *,
    chunk_rows: list[Any] | None = None,
    emb_rows: list[Any] | None = None,
    delete_rowcount: int = 0,
) -> tuple[ResearchCorpusRepository, MagicMock, MagicMock]:
    session = MagicMock()

    def _scalars(statement: Any) -> MagicMock:
        result = MagicMock()
        text = str(statement).lower()
        if "research_chunk_embeddings" in text:
            result.all.return_value = list(emb_rows or [])
        else:
            result.all.return_value = list(chunk_rows or [])
        return result

    session.scalars.side_effect = _scalars
    exec_result = MagicMock()
    exec_result.rowcount = delete_rowcount
    session.execute.return_value = exec_result

    begin_cm = MagicMock()
    begin_cm.__enter__.return_value = session
    begin_cm.__exit__.return_value = None
    read_cm = MagicMock()
    read_cm.__enter__.return_value = session
    read_cm.__exit__.return_value = None

    factory = MagicMock()
    factory.begin.return_value = begin_cm
    factory.return_value = read_cm
    return ResearchCorpusRepository(factory), factory, session


def test_upsert_embeddings_idempotent_and_validates_chunk() -> None:
    repo, factory, session = _repo_session(chunk_rows=[_chunk_row()])
    vector = [0.1, 0.2, 0.3, 0.4]
    count = repo.upsert_embeddings(
        [
            {
                "chunk_id": CHUNK_ID,
                "model_name": MODEL,
                "content_sha256": HASH,
                "vector": vector,
            }
        ]
    )
    assert count == 1
    factory.begin.assert_called_once()
    session.execute.assert_called_once()
                                      
    repo.upsert_embeddings(
        [
            {
                "chunk_id": CHUNK_ID,
                "model_name": MODEL,
                "content_sha256": HASH,
                "vector": vector,
            }
        ]
    )
    assert factory.begin.call_count == 2


def test_upsert_rejects_missing_chunk_and_stale_hash() -> None:
    repo, factory, _session = _repo_session(chunk_rows=[])
    with pytest.raises(ValueError, match="does not exist"):
        repo.upsert_embeddings(
            [
                {
                    "chunk_id": CHUNK_ID,
                    "model_name": MODEL,
                    "content_sha256": HASH,
                    "vector": [1.0, 2.0],
                }
            ]
        )

    repo2, factory2, _s2 = _repo_session(chunk_rows=[_chunk_row(content_sha256="b" * 64)])
    with pytest.raises(ValueError, match="does not match"):
        repo2.upsert_embeddings(
            [
                {
                    "chunk_id": CHUNK_ID,
                    "model_name": MODEL,
                    "content_sha256": HASH,
                    "vector": [1.0, 2.0],
                }
            ]
        )
                                                                              
                                 
    factory.begin.assert_called()
    factory2.begin.assert_called()


def test_upsert_rejects_empty_model_name() -> None:
    repo, factory, _session = _repo_session(chunk_rows=[_chunk_row()])
    with pytest.raises(ValueError, match="model_name"):
        repo.upsert_embeddings(
            [
                {
                    "chunk_id": CHUNK_ID,
                    "model_name": " ",
                    "content_sha256": HASH,
                    "vector": [1.0],
                }
            ]
        )
    factory.begin.assert_not_called()


def test_upsert_rejects_duplicate_chunk_model_in_batch() -> None:
    """Same (chunk_id, model_name) twice would fail Postgres ON CONFLICT unpredictably."""
    repo, factory, _session = _repo_session(chunk_rows=[_chunk_row()])
    record = {
        "chunk_id": CHUNK_ID,
        "model_name": MODEL,
        "content_sha256": HASH,
        "vector": [1.0, 2.0],
    }
    with pytest.raises(ValueError, match="Duplicate embedding record"):
        repo.upsert_embeddings([record, dict(record)])
    factory.begin.assert_not_called()


def test_get_embeddings_separates_missing_and_stale() -> None:
    emb_ok = _emb_row(
        chunk_id="c1",
        model_name=MODEL,
        vector=[1.0, 0.0],
        content_sha256=HASH,
    )
    emb_stale = _emb_row(
        chunk_id="c2",
        model_name=MODEL,
        vector=[0.0, 1.0],
        content_sha256="c" * 64,
    )
    repo, _factory, _session = _repo_session(
        chunk_rows=[
            _chunk_row("c1", HASH),
            _chunk_row("c2", HASH),
        ],
        emb_rows=[emb_ok, emb_stale],
    )
    result = repo.get_embeddings(["c1", "c2", "c3"], model_name=MODEL)
    assert set(result["embeddings"]) == {"c1"}
    assert result["missing"] == ["c3"]
    assert result["stale"] == ["c2"]
    assert result["embeddings"]["c1"]["vector"].dtype == np.float32
    assert result["embeddings"]["c1"]["dimension"] == 2


def test_get_embeddings_dedupes_requested_ids() -> None:
    emb_ok = _emb_row(
        chunk_id="c1",
        model_name=MODEL,
        vector=[1.0, 0.0],
        content_sha256=HASH,
    )
    repo, _factory, _session = _repo_session(
        chunk_rows=[_chunk_row("c1", HASH)],
        emb_rows=[emb_ok],
    )
    result = repo.get_embeddings(["c1", "c1", "  c1  "], model_name=MODEL)
    assert list(result["embeddings"]) == ["c1"]
    assert result["missing"] == []
    assert result["stale"] == []


def test_get_embeddings_orphan_embedding_reported_stale() -> None:
    """Embedding row without a matching chunk is never returned as current."""
    emb = _emb_row(
        chunk_id="orphan",
        model_name=MODEL,
        vector=[1.0],
        content_sha256=HASH,
    )
    repo, _factory, _session = _repo_session(chunk_rows=[], emb_rows=[emb])
    result = repo.get_embeddings(["orphan"], model_name=MODEL)
    assert result["embeddings"] == {}
    assert result["stale"] == ["orphan"]
    assert result["missing"] == []


def test_replace_chunks_delete_is_scoped_to_paper() -> None:
    """Chunk replacement deletes only the target paper's rows (embeddings rely on FK CASCADE)."""
    from knowledge_graph.db_models import ResearchChunkRow

    session = MagicMock()
    session.get.return_value = MagicMock()                
    begin_cm = MagicMock()
    begin_cm.__enter__.return_value = session
    begin_cm.__exit__.return_value = None
    factory = MagicMock()
    factory.begin.return_value = begin_cm
    repo = ResearchCorpusRepository(factory)

    paper_a = "paper_a"
    chunk = {
        "chunk_id": f"{paper_a}_chunk_001",
        "paper_id": paper_a,
        "section": None,
        "page_start": 1,
        "page_end": 1,
        "text": "replacement text",
        "token_count": 2,
        "strategy": "fixed",
    }
    repo.replace_chunks(paper_a, [chunk], chunking_config={"chunk_size": 64})

    delete_stmt = session.execute.call_args[0][0]
    compiled = delete_stmt.compile(compile_kwargs={"literal_binds": False})
    assert "research_chunks" in str(compiled).lower()
    assert paper_a in compiled.params.values()
                                                                                      
    assert delete_stmt.table.name == ResearchChunkRow.__tablename__


def test_get_embeddings_different_models_are_isolated() -> None:
    emb_a = _emb_row(
        chunk_id=CHUNK_ID,
        model_name="model-a",
        vector=[1.0, 2.0],
        content_sha256=HASH,
    )
    repo, _factory, session = _repo_session(
        chunk_rows=[_chunk_row()],
        emb_rows=[emb_a],
    )
                                                                               
                                                                             
                                         
    session.scalars.side_effect = None

    def _scalars(statement: Any) -> MagicMock:
        result = MagicMock()
        text = str(statement).lower()
        if "research_chunk_embeddings" in text:
            result.all.return_value = []
        else:
            result.all.return_value = [_chunk_row()]
        return result

    session.scalars.side_effect = _scalars
    result = repo.get_embeddings([CHUNK_ID], model_name="model-b")
    assert result["embeddings"] == {}
    assert result["missing"] == [CHUNK_ID]


def test_delete_embeddings_for_chunks() -> None:
    repo, factory, session = _repo_session(delete_rowcount=2)
    deleted = repo.delete_embeddings_for_chunks(
        [CHUNK_ID, "other"], model_name=MODEL
    )
    assert deleted == 2
    factory.begin.assert_called_once()
    session.execute.assert_called_once()


def test_decoded_vector_is_compatible_with_precomputed_shape() -> None:
    """Persistence decode output matches what VectorSearch accepts as embedding."""
    payload, dimension = encode_float32_le([0.25, -0.5, 0.0, 1.0])
    from embeddings.vector_codec import decode_float32_le

    vector = decode_float32_le(payload, dimension)
    assert vector.shape == (4,)
    assert vector.dtype == np.float32
                                                    
    matrix = np.asarray([vector], dtype=np.float32)
    assert matrix.shape == (1, 4)
