from __future__ import annotations

from typing import Any, Sequence

from embeddings.encoder import EmbeddingModel


def embed_chunks(
    chunks: Sequence[dict[str, Any]],
    encoder: EmbeddingModel | None = None,
    text_key: str = "text",
    embedding_key: str = "embedding",
) -> list[dict[str, Any]]:
    if not chunks:
        return []

    encoder = encoder or EmbeddingModel()
    texts = [chunk[text_key] for chunk in chunks]
    vectors = encoder.encode(texts)

    enriched: list[dict[str, Any]] = []
    for chunk, vector in zip(chunks, vectors):
        row = dict(chunk)
        row[embedding_key] = vector.tolist()
        enriched.append(row)
    return enriched
