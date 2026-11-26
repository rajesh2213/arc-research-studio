"""Retrieval package.

Heavyweight transformer imports (``sentence_transformers``) are deferred until
vector encoding or cross-encoder reranking is actually constructed/used.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "TUNED_HYBRID",
    "HybridSearch",
    "KeywordSearch",
    "ResearchReranker",
    "RetrievalFacade",
    "VectorSearch",
    "expand_query",
    "hybrid_search",
    "reciprocal_rank_fusion",
]


def __getattr__(name: str) -> Any:
    if name == "KeywordSearch":
        from .keyword_search import KeywordSearch

        return KeywordSearch
    if name in {
        "TUNED_HYBRID",
        "HybridSearch",
        "expand_query",
        "hybrid_search",
        "reciprocal_rank_fusion",
    }:
        from . import hybrid_search as _hybrid_search

        return getattr(_hybrid_search, name)
    if name == "ResearchReranker":
        from .reranker import ResearchReranker

        return ResearchReranker
    if name == "VectorSearch":
        from .vector_search import VectorSearch

        return VectorSearch
    if name == "RetrievalFacade":
        from .facade import RetrievalFacade

        return RetrievalFacade
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
