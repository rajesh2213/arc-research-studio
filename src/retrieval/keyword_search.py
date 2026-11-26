from __future__ import annotations

import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from .ranking import ranked_indices

TOKEN_PATTERN = re.compile(
    r"""
    [a-zA-Z]+(?:[+#]+)?(?:[-_][a-zA-Z0-9+#]+)*  # words, C++, GPT-4, state-of-the-art
    |
    \d+(?:\.\d+)+(?:[eE][+-]?\d+)?               # 3.14, 1.2.3
    |
    \d+(?:[eE][+-]?\d+)?                         # 4, 1e-5
    |
    [<>]=?|!=|==                                  # Comparison operators
    """,
    re.VERBOSE,
)


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


class KeywordSearch:
    def __init__(self, chunks: list[dict[str, Any]] | None = None):
        self.chunks: list[dict[str, Any]] = []
        self.tokenized_chunks: list[list[str]] = []
        self.index: BM25Okapi | None = None
        self._chunk_ids: set[str] = set()
        if chunks:
            self.add_chunks(chunks)

    def add_chunks(self, chunks: list[dict[str, Any]]) -> None:
        if not chunks:
            return

        prepared: list[dict[str, Any]] = []
        for chunk in chunks:
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("chunk text is required")
            chunk_id = chunk.get("chunk_id")
            if not chunk_id:
                raise ValueError("chunk_id is required")
            if chunk_id in self._chunk_ids:
                raise ValueError("chunk id already exists")
            self._chunk_ids.add(chunk_id)
            prepared.append(dict(chunk))

        self.chunks.extend(prepared)
        self.tokenized_chunks.extend(tokenize(c["text"]) for c in prepared)
        # BM25Okapi divides by df; empty token lists crash — use a placeholder token.
        safe_docs = [toks if toks else ["__empty__"] for toks in self.tokenized_chunks]
        self.index = BM25Okapi(safe_docs)

    def search(
        self,
        query: str,
        top_k: int = 10,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("Top_k must be greater than 0")

        if min_score is not None and min_score < 0:
            raise ValueError("Min_score must be >= 0")

        if self.index is None or not self.chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = np.asarray(self.index.get_scores(query_tokens), dtype=np.float32)
        chunk_ids = [str(chunk["chunk_id"]) for chunk in self.chunks]
        order = ranked_indices(scores, chunk_ids, top_k)
        query_token_set = set(query_tokens)

        results: list[dict[str, Any]] = []
        for i in order:
            idx = int(i)
            score = float(scores[idx])
            if min_score is not None and score < min_score:
                continue
            # BM25 IDF can be <= 0 on tiny corpora; keep docs with lexical overlap.
            if score <= 0 and not (query_token_set & set(self.tokenized_chunks[idx])):
                continue
            result = dict(self.chunks[idx])
            result["score"] = score
            result["retrieval_method"] = "bm25"
            results.append(result)
        return results

    def clear(self) -> None:
        self.chunks.clear()
        self.tokenized_chunks.clear()
        self._chunk_ids.clear()
        self.index = None

    def __len__(self) -> int:
        return len(self.chunks)
