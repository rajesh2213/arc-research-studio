"""PostgreSQL repository for research papers and chunks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session, sessionmaker

from embeddings.vector_codec import decode_float32_le, encode_float32_le
from knowledge_graph.db_models import (
    ResearchChunkEmbeddingRow,
    ResearchChunkRow,
    ResearchPaperRow,
)

_SHA256_HEX = re.compile(r"^[0-9a-fA-F]{64}$")


class ResearchCorpusRepository:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    @staticmethod
    def _parse_date(value: str | date | datetime | None) -> date | None:
        if value is None or value == "":
            return None
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if isinstance(value, str):
            return date.fromisoformat(value)
        raise ValueError(f"Invalid date value: {value!r}")

    @staticmethod
    def _normalize_identifier(value: Any) -> str | None:
        if value is None:
            return None
        normalized = str(value).strip()
        return normalized or None

    @staticmethod
    def _validate_pdf_sha256(value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("PDF SHA-256 is required")
        digest = value.strip().lower()
        if _SHA256_HEX.fullmatch(digest) is None:
            raise ValueError(
                "PDF SHA-256 must be a 64-character hexadecimal digest"
            )
        return digest

    def _update_paper(self, paper_id: str, **values: Any) -> str:
        """Atomically update a paper row; raise if no row matched."""
        paper_id = str(paper_id).strip()
        if not paper_id:
            raise ValueError("Paper ID is required")

        with self.session_factory.begin() as session:
            result = session.execute(
                update(ResearchPaperRow)
                .where(ResearchPaperRow.id == paper_id)
                .values(**values)
            )
            if result.rowcount == 0:
                raise ValueError(f"Paper {paper_id} does not exist")
        return paper_id

    def upsert_paper(self, paper: dict[str, Any]) -> str:
        """Upsert catalog metadata. Does not modify status or pdf_sha256."""
        paper_id = str(paper.get("id", "")).strip()
        title = str(paper.get("title", "")).strip()

        if not paper_id:
            raise ValueError("Paper ID is required")
        if not title:
            raise ValueError("Title is required")

        authors = paper.get("authors")
        if not isinstance(authors, list) or not all(
            isinstance(author, str) for author in authors
        ):
            raise ValueError("Authors must be a list of strings")

        values = {
            "id": paper_id,
            "title": title,
            "authors": authors,
            "published_at": self._parse_date(paper.get("published_at")),
            "doi": self._normalize_identifier(paper.get("doi")),
            "arxiv_id": self._normalize_identifier(paper.get("arxiv_id")),
            "source_url": self._normalize_identifier(paper.get("source_url")),
            "pdf_path": self._normalize_identifier(paper.get("pdf_path")),
        }

        # Intentionally omit status and pdf_sha256 so metadata upserts
        # do not clobber ingestion state or content hashes.
        update_values = {key: value for key, value in values.items() if key != "id"}

        with self.session_factory.begin() as session:
            statement = insert(ResearchPaperRow).values(**values)
            statement = statement.on_conflict_do_update(
                index_elements=[ResearchPaperRow.id],
                set_=update_values,
            )
            session.execute(statement)

        return paper_id

    def get_paper(self, paper_id: str) -> dict[str, Any] | None:
        with self.session_factory() as session:
            row = session.get(ResearchPaperRow, paper_id)
            if row is None:
                return None

            return {
                "id": row.id,
                "title": row.title,
                "authors": row.authors,
                "published_at": row.published_at,
                "doi": row.doi,
                "arxiv_id": row.arxiv_id,
                "source_url": row.source_url,
                "pdf_path": row.pdf_path,
                "pdf_sha256": row.pdf_sha256,
                "status": row.status,
            }

    def replace_chunks(
        self,
        paper_id: str,
        chunks: list[dict[str, Any]],
        *,
        chunking_config: dict[str, Any],
    ) -> int:
        """Replace all chunks for a paper atomically.

        Validates every chunk before opening a transaction, then deletes and
        inserts in one ``begin()`` block. Chunk identity key is ``chunk_id``
        (matches ``ingestion.chunker``).
        """
        if not chunks:
            raise ValueError("Chunks are required")
        if not isinstance(chunking_config, dict):
            raise ValueError("chunking_config must be a dictionary")

        prepared: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Each chunk must be a dictionary")

            chunk_id = str(chunk.get("chunk_id", "")).strip()
            text = chunk.get("text")

            if not chunk_id:
                raise ValueError("Chunk ID is required")
            if chunk_id in seen_ids:
                raise ValueError(f"Chunk ID {chunk_id} is duplicated")
            seen_ids.add(chunk_id)

            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Chunk {chunk_id} has invalid text")

            page_start = chunk.get("page_start")
            page_end = chunk.get("page_end")
            token_count = chunk.get("token_count")

            if (
                not isinstance(page_start, int)
                or isinstance(page_start, bool)
                or not isinstance(page_end, int)
                or isinstance(page_end, bool)
                or page_start < 1
                or page_end < page_start
            ):
                raise ValueError(f"Chunk {chunk_id} has an invalid page range")

            if (
                not isinstance(token_count, int)
                or isinstance(token_count, bool)
                or token_count < 0
            ):
                raise ValueError(f"Chunk {chunk_id} has an invalid token_count")

            if chunk.get("paper_id") != paper_id:
                raise ValueError(f"Chunk {chunk_id} has an invalid paper_id")

            prepared.append(
                {
                    "id": chunk_id,
                    "paper_id": paper_id,
                    "section": chunk.get("section"),
                    "page_start": page_start,
                    "page_end": page_end,
                    "text": text,
                    "token_count": token_count,
                    "strategy": chunk.get("strategy"),
                    "chunking_config": chunking_config,
                    "content_sha256": hashlib.sha256(
                        text.strip().encode("utf-8")
                    ).hexdigest(),
                }
            )

        with self.session_factory.begin() as session:
            if session.get(ResearchPaperRow, paper_id) is None:
                raise ValueError(f"Paper {paper_id} does not exist")

            session.execute(
                delete(ResearchChunkRow).where(ResearchChunkRow.paper_id == paper_id)
            )
            session.add_all([ResearchChunkRow(**values) for values in prepared])

        return len(prepared)

    def get_chunks(self, paper_id: str) -> list[dict[str, Any]]:
        with self.session_factory() as session:
            rows = session.scalars(
                select(ResearchChunkRow)
                .where(ResearchChunkRow.paper_id == paper_id)
                .order_by(ResearchChunkRow.id)
            ).all()

            return [
                {
                    "chunk_id": row.id,
                    "paper_id": row.paper_id,
                    "section": row.section,
                    "page_start": row.page_start,
                    "page_end": row.page_end,
                    "text": row.text,
                    "token_count": row.token_count,
                    "strategy": row.strategy,
                    "chunking_config": row.chunking_config,
                    "content_sha256": row.content_sha256,
                }
                for row in rows
            ]

    def get_chunks_by_ids(
        self,
        paper_id: str,
        chunk_ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        """Batch-fetch persisted chunks for ``paper_id`` by chunk ID.

        Missing IDs are omitted. Chunks that belong to another paper are never
        returned (query is scoped to ``paper_id``).
        """
        unique_ids = sorted({str(chunk_id).strip() for chunk_id in chunk_ids if chunk_id})
        if not unique_ids:
            return {}

        with self.session_factory() as session:
            rows = session.scalars(
                select(ResearchChunkRow).where(
                    ResearchChunkRow.paper_id == paper_id,
                    ResearchChunkRow.id.in_(unique_ids),
                )
            ).all()
            return {
                row.id: {
                    "chunk_id": row.id,
                    "paper_id": row.paper_id,
                    "section": row.section,
                    "page_start": row.page_start,
                    "page_end": row.page_end,
                    "text": row.text,
                    "token_count": row.token_count,
                    "strategy": row.strategy,
                    "chunking_config": row.chunking_config,
                    "content_sha256": row.content_sha256,
                }
                for row in rows
            }

    def upsert_embeddings(
        self,
        records: Sequence[dict[str, Any]],
    ) -> int:
        """Batch-upsert embedding rows keyed by ``(chunk_id, model_name)``.

        Each record must include:
        - ``chunk_id``
        - ``model_name``
        - ``content_sha256`` matching the current persisted chunk hash
        - ``vector`` as a 1-d numeric sequence (encoded to little-endian float32)

        Returns the number of records written. Does not invent vectors.
        """
        if not records:
            return 0

        prepared: list[dict[str, Any]] = []
        chunk_ids: set[str] = set()
        seen_keys: set[tuple[str, str]] = set()
        for item in records:
            if not isinstance(item, dict):
                raise ValueError("Each embedding record must be a dictionary")
            chunk_id = str(item.get("chunk_id", "")).strip()
            model_name = str(item.get("model_name", "")).strip()
            content_sha256 = str(item.get("content_sha256", "")).strip().lower()
            if not chunk_id:
                raise ValueError("chunk_id is required")
            if not model_name:
                raise ValueError("model_name is required")
            if not _SHA256_HEX.fullmatch(content_sha256):
                raise ValueError(
                    f"content_sha256 for chunk {chunk_id!r} must be a "
                    "64-character hexadecimal digest"
                )
            key = (chunk_id, model_name)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate embedding record for chunk {chunk_id!r} "
                    f"and model {model_name!r}"
                )
            seen_keys.add(key)
            payload, dimension = encode_float32_le(item.get("vector"))
            prepared.append(
                {
                    "chunk_id": chunk_id,
                    "model_name": model_name,
                    "dimension": dimension,
                    "vector": payload,
                    "content_sha256": content_sha256,
                }
            )
            chunk_ids.add(chunk_id)

        with self.session_factory.begin() as session:
            chunk_rows = session.scalars(
                select(ResearchChunkRow).where(ResearchChunkRow.id.in_(sorted(chunk_ids)))
            ).all()
            by_id = {row.id: row for row in chunk_rows}
            for item in prepared:
                chunk = by_id.get(item["chunk_id"])
                if chunk is None:
                    raise ValueError(
                        f"Cannot persist embedding: chunk {item['chunk_id']!r} "
                        "does not exist"
                    )
                if chunk.content_sha256.lower() != item["content_sha256"]:
                    raise ValueError(
                        f"Cannot persist embedding: content_sha256 for chunk "
                        f"{item['chunk_id']!r} does not match the canonical chunk"
                    )

            statement = insert(ResearchChunkEmbeddingRow).values(prepared)
            statement = statement.on_conflict_do_update(
                index_elements=[
                    ResearchChunkEmbeddingRow.chunk_id,
                    ResearchChunkEmbeddingRow.model_name,
                ],
                set_={
                    "dimension": statement.excluded.dimension,
                    "vector": statement.excluded.vector,
                    "content_sha256": statement.excluded.content_sha256,
                    "updated_at": func.now(),
                },
            )
            session.execute(statement)

        return len(prepared)

    def get_embeddings(
        self,
        chunk_ids: Sequence[str],
        *,
        model_name: str,
    ) -> dict[str, Any]:
        """Batch-load embeddings for ``model_name``.

        Returns a dict with:
        - ``embeddings``: ``{chunk_id: {model_name, dimension, vector, content_sha256}}``
          where ``vector`` is a 1-d ``float32`` NumPy array. Only rows whose stored
          ``content_sha256`` matches the current chunk hash are included.
        - ``missing``: requested ids with no row for this model.
        - ``stale``: ids whose stored hash no longer matches the chunk.

        Does not run the embedding model.
        """
        model = str(model_name or "").strip()
        if not model:
            raise ValueError("model_name is required")

        unique_ids = sorted({str(cid).strip() for cid in chunk_ids if cid})
        if not unique_ids:
            return {"embeddings": {}, "missing": [], "stale": []}

        with self.session_factory() as session:
            emb_rows = session.scalars(
                select(ResearchChunkEmbeddingRow).where(
                    ResearchChunkEmbeddingRow.model_name == model,
                    ResearchChunkEmbeddingRow.chunk_id.in_(unique_ids),
                )
            ).all()
            emb_by_id = {row.chunk_id: row for row in emb_rows}

            chunk_rows = session.scalars(
                select(ResearchChunkRow).where(ResearchChunkRow.id.in_(unique_ids))
            ).all()
            chunk_hash = {row.id: row.content_sha256.lower() for row in chunk_rows}

            embeddings: dict[str, dict[str, Any]] = {}
            missing: list[str] = []
            stale: list[str] = []
            dimensions: set[int] = set()

            for chunk_id in unique_ids:
                row = emb_by_id.get(chunk_id)
                if row is None:
                    missing.append(chunk_id)
                    continue
                current_hash = chunk_hash.get(chunk_id)
                if current_hash is None or current_hash != row.content_sha256.lower():
                    stale.append(chunk_id)
                    continue
                vector = decode_float32_le(bytes(row.vector), row.dimension)
                dimensions.add(row.dimension)
                embeddings[chunk_id] = {
                    "chunk_id": chunk_id,
                    "model_name": row.model_name,
                    "dimension": row.dimension,
                    "vector": vector,
                    "content_sha256": row.content_sha256,
                }

            if len(dimensions) > 1:
                raise ValueError(
                    "Loaded embeddings for a single model_name have inconsistent "
                    f"dimensions: {sorted(dimensions)}"
                )

            return {
                "embeddings": embeddings,
                "missing": missing,
                "stale": stale,
            }

    def delete_embeddings_for_chunks(
        self,
        chunk_ids: Sequence[str],
        *,
        model_name: str | None = None,
    ) -> int:
        """Delete embedding rows for the given chunk IDs.

        When ``model_name`` is set, only that model is removed. Returns the
        number of rows deleted. Prefer relying on CASCADE from
        ``replace_chunks`` for full paper re-chunking; use this for targeted
        invalidation.
        """
        unique_ids = sorted({str(cid).strip() for cid in chunk_ids if cid})
        if not unique_ids:
            return 0

        with self.session_factory.begin() as session:
            statement = delete(ResearchChunkEmbeddingRow).where(
                ResearchChunkEmbeddingRow.chunk_id.in_(unique_ids)
            )
            if model_name is not None:
                name = str(model_name).strip()
                if not name:
                    raise ValueError("model_name is required when provided")
                statement = statement.where(
                    ResearchChunkEmbeddingRow.model_name == name
                )
            result = session.execute(statement)
            return int(result.rowcount or 0)

    def set_processing(self, paper_id: str) -> str:
        return self._update_paper(paper_id, status="processing")

    def mark_completed(self, paper_id: str, pdf_sha256: str) -> str:
        digest = self._validate_pdf_sha256(pdf_sha256)
        return self._update_paper(
            paper_id, status="completed", pdf_sha256=digest
        )

    def mark_failed(self, paper_id: str) -> str:
        return self._update_paper(paper_id, status="failed")

    def get_chunking_config(self, paper_id: str) -> dict[str, Any] | None:
        """Return the shared chunking_config for a paper's chunks.

        Returns None when no chunks exist or when stored configs disagree.
        """
        with self.session_factory() as session:
            rows = session.scalars(
                select(ResearchChunkRow)
                .where(ResearchChunkRow.paper_id == paper_id)
                .order_by(ResearchChunkRow.id)
            ).all()

            if not rows:
                return None

            fingerprints: set[str] = set()
            first: dict[str, Any] | None = None
            for row in rows:
                config = row.chunking_config
                if not isinstance(config, dict):
                    return None
                fingerprint = json.dumps(
                    config, sort_keys=True, separators=(",", ":"), ensure_ascii=False
                )
                fingerprints.add(fingerprint)
                if first is None:
                    first = dict(config)

            if len(fingerprints) != 1 or first is None:
                return None
            return first
