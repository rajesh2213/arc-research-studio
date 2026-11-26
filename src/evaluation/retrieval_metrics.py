"""Retrieval ranking metrics independent of retriever implementation.

Conventions
-----------
- ``relevant_ids`` are treated as a set (lists are coerced).
- Empty ``relevant_ids`` → metric is **unscored** (``None``), not 0.0.
  Unanswerable / unlabeled queries must be excluded from mean aggregates.
- Precision@K uses denominator **K** even when fewer than K results are
  returned (missing slots count as non-relevant).
- Duplicate IDs in ``retrieved_ids`` collapse under set intersection for
  Recall@K / Precision@K. Reciprocal Rank uses the **first** occurrence.
"""

from __future__ import annotations

from collections.abc import Sequence


def _as_relevant_set(relevant_ids: Sequence[str] | set[str]) -> set[str]:
    return relevant_ids if isinstance(relevant_ids, set) else set(relevant_ids)


def recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | Sequence[str],
    k: int = 5,
) -> float | None:
    if k <= 0:
        raise ValueError("k must be greater than 0")
    relevant = _as_relevant_set(relevant_ids)
    if not relevant:
        return None  # unscored / invalid label set
    retrieved = set(retrieved_ids[:k])
    return len(retrieved & relevant) / len(relevant)


def precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | Sequence[str],
    k: int = 5,
) -> float | None:
    if k <= 0:
        raise ValueError("k must be greater than 0")
    relevant = _as_relevant_set(relevant_ids)
    if not relevant:
        return None  # unscored / invalid label set
    relevant_retrieved = set(retrieved_ids[:k]) & relevant
    return len(relevant_retrieved) / k


def reciprocal_rank(
    retrieved_ids: list[str],
    relevant_ids: set[str] | Sequence[str],
) -> float | None:
    relevant = _as_relevant_set(relevant_ids)
    if not relevant:
        return None  # unscored / invalid label set
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def hit_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | Sequence[str],
    k: int = 5,
) -> float | None:
    """Success@K / Hit@K: 1.0 if any relevant ID appears in the top-k, else 0.0."""
    if k <= 0:
        raise ValueError("k must be greater than 0")
    relevant = _as_relevant_set(relevant_ids)
    if not relevant:
        return None
    return 1.0 if relevant & set(retrieved_ids[:k]) else 0.0


def ndcg_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str] | Sequence[str],
    k: int = 5,
) -> float | None:
    """Binary NDCG@K (relevant=1, non-relevant=0).

    Graded labels are not available in research_eval.json, so this uses binary
    relevance only. Duplicate IDs in the ranking contribute at most once (first
    occurrence) to the DCG gain.
    """
    import math

    if k <= 0:
        raise ValueError("k must be greater than 0")
    relevant = _as_relevant_set(relevant_ids)
    if not relevant:
        return None

    seen: set[str] = set()
    dcg = 0.0
    for i, chunk_id in enumerate(retrieved_ids[:k], start=1):
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        if chunk_id in relevant:
            dcg += 1.0 / math.log2(i + 1)

    ideal_hits = min(k, len(relevant))
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_ceiling_at_k(n_relevant: int, k: int = 5) -> float | None:
    """Maximum Recall@K given label set size: min(k, n) / n."""
    if k <= 0:
        raise ValueError("k must be greater than 0")
    if n_relevant <= 0:
        return None
    return min(k, n_relevant) / n_relevant


def _mean_scored(values: Sequence[float | None]) -> tuple[float | None, int, int]:
    scored = [v for v in values if v is not None]
    n_excluded = len(values) - len(scored)
    if not scored:
        return None, 0, n_excluded
    return sum(scored) / len(scored), len(scored), n_excluded


def mean_recall_at_k(
    query_results: list[tuple[list[str], set[str] | Sequence[str]]],
    k: int = 5,
) -> float | None:
    values = [recall_at_k(r, rel, k) for r, rel in query_results]
    mean, _, _ = _mean_scored(values)
    return mean


def mean_precision_at_k(
    query_results: list[tuple[list[str], set[str] | Sequence[str]]],
    k: int = 5,
) -> float | None:
    values = [precision_at_k(r, rel, k) for r, rel in query_results]
    mean, _, _ = _mean_scored(values)
    return mean


def mean_reciprocal_rank(
    query_results: list[tuple[list[str], set[str] | Sequence[str]]],
) -> float | None:
    if not query_results:
        return None
    values = [reciprocal_rank(r, rel) for r, rel in query_results]
    mean, _, _ = _mean_scored(values)
    return mean


def summarize_retrieval_metrics(
    query_results: list[tuple[list[str], set[str] | Sequence[str]]],
    k: int = 5,
) -> dict[str, float | int | None]:
    """Aggregate R@k / P@k / Hit@k / NDCG@k / MRR over eligible queries."""
    recalls = [recall_at_k(r, rel, k) for r, rel in query_results]
    precisions = [precision_at_k(r, rel, k) for r, rel in query_results]
    hits = [hit_at_k(r, rel, k) for r, rel in query_results]
    ndcgs = [ndcg_at_k(r, rel, k) for r, rel in query_results]
    rrs = [reciprocal_rank(r, rel) for r, rel in query_results]
    mean_r, n_scored, n_excluded = _mean_scored(recalls)
    mean_p, _, _ = _mean_scored(precisions)
    mean_h, _, _ = _mean_scored(hits)
    mean_n, _, _ = _mean_scored(ndcgs)
    mean_rr, _, _ = _mean_scored(rrs)
    return {
        "k": k,
        "n_queries": len(query_results),
        "n_scored": n_scored,
        "n_excluded": n_excluded,
        f"mean_recall@{k}": mean_r,
        f"mean_precision@{k}": mean_p,
        f"mean_hit@{k}": mean_h,
        f"mean_ndcg@{k}": mean_n,
        "mrr": mean_rr,
    }
