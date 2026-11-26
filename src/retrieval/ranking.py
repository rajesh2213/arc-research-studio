"""Score order with an explicit tie-break.

Higher scores stay ahead of lower scores. Equal scores are ordered by chunk id
ascending. Top-k keeps that same order. This does not use NumPy's argsort.
"""

from __future__ import annotations

from typing import Sequence


def ranked_indices(scores: Sequence[float], chunk_ids: Sequence[str], top_k: int) -> list[int]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than 0")
    if len(scores) != len(chunk_ids):
        raise ValueError("scores and chunk_ids must have the same length")
    order = sorted(
        range(len(chunk_ids)),
        key=lambda index: (-float(scores[index]), chunk_ids[index]),
    )
    return order[:top_k]
