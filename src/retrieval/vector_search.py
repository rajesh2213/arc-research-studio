from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .ranking import ranked_indices

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _default_encoder() -> Any:
    """Load EmbeddingModel only when document/query encoding is required."""
    from embeddings.encoder import EmbeddingModel

    return EmbeddingModel(MODEL_NAME)


@dataclass
class VectorSearch:
    embeddings: np.ndarray | None = None
    chunks: list[dict[str, Any]] = field(default_factory=list)
    _chunk_ids: set[str] = field(default_factory=set, repr=False)
    encoder: Any = None

    def _require_encoder(self) -> Any:
        if self.encoder is None:
            self.encoder = _default_encoder()
        return self.encoder

    def add_chunks(self, chunks: list[dict[str, Any]], batch_size: int = 32) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")

        if not chunks:
            return

        prepared: list[dict[str, Any]] = []
        seen_ids = set(self._chunk_ids)

        for chunk in chunks:
            text = chunk.get("text")

            if not isinstance(text, str) or not text.strip():
                raise ValueError("chunk text is required")

            chunk_id = chunk.get("chunk_id")
            if not chunk_id:
                raise ValueError("chunk_id is required")

            if chunk_id in seen_ids:
                raise ValueError("chunk id already exists")

            seen_ids.add(chunk_id)
            prepared.append(dict(chunk))

        if all("embedding" in chunk for chunk in prepared):
            new_embeddings = np.asarray(
                [chunk["embedding"] for chunk in prepared],
                dtype=np.float32,
            )
            if new_embeddings.ndim == 1:
                new_embeddings = new_embeddings.reshape(1, -1)
            elif new_embeddings.ndim != 2:
                raise ValueError("embedding must be a 1-d vector per chunk")
        else:
            texts = [chunk["text"] for chunk in prepared]
            new_embeddings = np.asarray(
                self._require_encoder().encode(texts), dtype=np.float32
            )
            if new_embeddings.ndim == 1:
                new_embeddings = new_embeddings.reshape(1, -1)

        if (
            self.embeddings is not None
            and new_embeddings.shape[1] != self.embeddings.shape[1]
        ):
            raise ValueError(
                "embedding dimension mismatch: existing index has dimension "
                f"{self.embeddings.shape[1]}, new vectors have "
                f"{new_embeddings.shape[1]}"
            )

        norms = np.linalg.norm(new_embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        new_embeddings = new_embeddings / norms

        if self.embeddings is None:
            self.embeddings = new_embeddings
        else:
            self.embeddings = np.concatenate([self.embeddings, new_embeddings], axis=0)

        self.chunks.extend(prepared)
        self._chunk_ids = seen_ids

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("query is required")

        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        if min_score is not None and (min_score < 0 or min_score > 1):
            raise ValueError("min_score must be between 0 and 1")

        if self.embeddings is None or not self.chunks:
            return []

        query_embedding = np.asarray(
            self._require_encoder().encode(query), dtype=np.float32
        ).reshape(-1)
        if query_embedding.shape[0] != self.embeddings.shape[1]:
            raise ValueError(
                "query embedding dimension "
                f"{query_embedding.shape[0]} does not match index dimension "
                f"{self.embeddings.shape[1]}"
            )
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm

        scores = self.embeddings @ query_embedding
        chunk_ids = [str(chunk["chunk_id"]) for chunk in self.chunks]
        order = ranked_indices(scores, chunk_ids, top_k)

        results: list[dict[str, Any]] = []

        for idx in order:
            score = float(scores[idx])

            if min_score is not None and score < min_score:
                continue

            result = dict(self.chunks[int(idx)])
            result["score"] = score
            result["retrieval_method"] = "vector"
            results.append(result)

        return results

    def clear(self) -> None:
        self.embeddings = None
        self.chunks.clear()
        self._chunk_ids.clear()

    def __len__(self) -> int:
        return len(self.chunks)
