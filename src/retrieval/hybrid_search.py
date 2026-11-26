from __future__ import annotations

import re
from typing import Any, Sequence

from .keyword_search import KeywordSearch
from .ranking import ranked_indices
from .reranker import ResearchReranker
from .vector_search import VectorSearch

# Empirically tuned on research_eval (28 labelled queries, 2026-10-13 sweep).
# API defaults remain k0=60 / equal weights / expand=False for stability.
# Use this preset when optimizing Recall@5; MRR may drop vs unexpanded hybrid.
TUNED_HYBRID: dict[str, Any] = {
    "k0": 30,
    "candidate_k": 40,
    "bm25_weight": 1.5,
    "vector_weight": 1.0,
    "expand": True,
}

# Lightweight domain expansions for PEFT papers in this corpus.
# Applied only when the short form appears and the expansion phrase does not.
_QUERY_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\blora\b", re.I), "low-rank adaptation"),
    (re.compile(r"\bqlora\b", re.I), "4-bit quantization NF4 double quantization"),
    (re.compile(r"\badalora\b", re.I), "adaptive rank allocation importance SVD"),
    (re.compile(r"\bdora\b", re.I), "magnitude direction weight decomposition"),
)


def expand_query(query: str) -> str:
    """Append missing domain phrases for methods named in the query."""
    if not query or not query.strip():
        return query
    extras: list[str] = []
    lower = query.lower()
    for pattern, phrase in _QUERY_EXPANSIONS:
        if pattern.search(query) and phrase.lower() not in lower:
            extras.append(phrase)
    if not extras:
        return query.strip()
    return f"{query.strip()} {' '.join(extras)}"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[dict[str, Any]]],
    top_k: int = 10,
    k0: int = 60,
    weights: Sequence[float] | None = None,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        raise ValueError("Top_k must be greater than 0")
    if k0 <= 0:
        raise ValueError("k0 must be greater than 0")
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError("weights length must match ranked_lists")

    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, dict[str, Any]] = {}

    for list_idx, ranked_list in enumerate(ranked_lists):
        weight = 1.0 if weights is None else float(weights[list_idx])
        if weight <= 0:
            continue
        seen_in_list: set[str] = set()

        for rank, chunk in enumerate(ranked_list, start=1):
            chunk_id = chunk.get("chunk_id")
            if not chunk_id or chunk_id in seen_in_list:
                continue

            seen_in_list.add(chunk_id)
            # Prefer first-seen metadata; later lists only contribute rank.
            if chunk_id not in chunk_by_id:
                chunk_by_id[chunk_id] = dict(chunk)

            fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + weight / (
                k0 + rank
            )

    chunk_ids = list(fused_scores)
    ranked_ids = [
        chunk_ids[index]
        for index in ranked_indices(
            [fused_scores[chunk_id] for chunk_id in chunk_ids],
            chunk_ids,
            top_k,
        )
    ]

    results: list[dict[str, Any]] = []
    for chunk_id in ranked_ids:
        result = dict(chunk_by_id[chunk_id])
        result["score"] = fused_scores[chunk_id]
        result["retrieval_method"] = "hybrid_rrf"
        results.append(result)
    return results


class HybridSearch:
    """Vector + BM25 retrieval with optional RRF fusion and cross-encoder reranking."""

    def __init__(
        self,
        vector: VectorSearch | None = None,
        keyword: KeywordSearch | None = None,
        reranker: ResearchReranker | None = None,
    ):
        self.vector = VectorSearch() if vector is None else vector
        self.keyword = KeywordSearch() if keyword is None else keyword
        self.reranker = reranker

    def add_chunks(self, chunks: list[dict[str, Any]], batch_size: int = 32) -> None:
        self.vector.add_chunks(chunks, batch_size=batch_size)
        self.keyword.add_chunks(chunks)

    def search_vector(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        results = self.vector.search(query, top_k=top_k, min_score=min_score)
        for row in results:
            row.setdefault("retrieval_method", "vector")
        return results

    def search_bm25(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        return self.keyword.search(query, top_k=top_k, min_score=min_score)

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
        *,
        k0: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        expand: bool = False,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("Top_k must be greater than 0")
        if bm25_weight < 0 or vector_weight < 0:
            raise ValueError("fusion weights must be >= 0")

        q = expand_query(query) if expand else query
        search_k = candidate_k if candidate_k is not None else max(top_k * 2, 10)
        vector_results = self.search_vector(q, top_k=search_k)
        keyword_results = self.search_bm25(q, top_k=search_k)
        return reciprocal_rank_fusion(
            [vector_results, keyword_results],
            top_k=top_k,
            k0=k0,
            weights=(vector_weight, bm25_weight),
        )

    def search_hybrid_reranked(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int | None = None,
        reranker: ResearchReranker | None = None,
        *,
        k0: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        expand: bool = False,
        pre_fusion_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        if top_k <= 0:
            raise ValueError("Top_k must be greater than 0")
        if pre_fusion_k is not None and pre_fusion_k <= 0:
            raise ValueError("pre_fusion_k must be greater than 0")

        if pre_fusion_k is None:
            # Historical contract: candidate_k is the fused pool, and each
            # retriever is asked for max(pool * 2, 20).
            search_k = candidate_k if candidate_k is not None else max(top_k * 2, 10)
            list_k = max(search_k * 2, 20)
            pool_k = search_k
        else:
            # Selected contract: pre_fusion_k is the BM25 and dense depth.
            # candidate_k is only the fused pool shown to the reranker.
            pool_k = candidate_k if candidate_k is not None else max(top_k * 2, 10)
            list_k = pre_fusion_k
        if pool_k <= 0:
            raise ValueError("candidate_k must be greater than 0 when provided")
        hybrid_pool = self.search_hybrid(
            query,
            top_k=pool_k,
            candidate_k=list_k,
            k0=k0,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            expand=expand,
        )
        pool_ids = [row.get("chunk_id") for row in hybrid_pool]
        if any(not chunk_id for chunk_id in pool_ids) or len(pool_ids) != len(set(pool_ids)):
            raise ValueError("fused candidate pool contains a duplicate or blank chunk_id")
        active = reranker or self.reranker
        if active is None:
            active = ResearchReranker()
            self.reranker = active
        # Rerank with the original user query (not expanded) for relevance scoring.
        return active.rerank(query, hybrid_pool, top_k=top_k)

    def clear(self) -> None:
        self.vector.clear()
        self.keyword.clear()

    def __len__(self) -> int:
        return len(self.vector)


def hybrid_search(
    query: str,
    vector_search: VectorSearch,
    keyword_search: KeywordSearch,
    top_k: int = 5,
    *,
    rerank: bool = False,
    reranker: ResearchReranker | None = None,
    candidate_k: int | None = None,
    k0: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    expand: bool = False,
    pre_fusion_k: int | None = None,
) -> list[dict[str, Any]]:
    """Fuse vector + BM25 with RRF; optionally cross-encoder rerank."""
    hs = HybridSearch(vector=vector_search, keyword=keyword_search, reranker=reranker)
    if rerank:
        return hs.search_hybrid_reranked(
            query,
            top_k=top_k,
            candidate_k=candidate_k,
            reranker=reranker,
            k0=k0,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            expand=expand,
            pre_fusion_k=pre_fusion_k,
        )
    return hs.search_hybrid(
        query,
        top_k=top_k,
        candidate_k=candidate_k,
        k0=k0,
        bm25_weight=bm25_weight,
        vector_weight=vector_weight,
        expand=expand,
    )
