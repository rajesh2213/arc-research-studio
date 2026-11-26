from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import numpy as np

from .hybrid_search import HybridSearch
from .keyword_search import KeywordSearch
from .vector_search import VectorSearch

RetrievalMode = Literal[
    "bm25",
    "keyword",
    "vector",
    "hybrid_rrf",
    "hybrid_rrf_rerank",
]

_SUPPORTED_MODES: frozenset[str] = frozenset(
    {"bm25", "keyword", "vector", "hybrid_rrf", "hybrid_rrf_rerank"}
)

_MODE_ALIASES: dict[str, str] = {
    "keyword": "bm25",
}


class RetrievalFacade:
    """Stable entry point for indexing and multi-mode retrieval.

    Parameters
    ----------
    hybrid / vector / keyword / reranker
        Injected search components. When omitted, a ``HybridSearch`` is built
        lazily on first use that needs it (constructing the default vector
        encoder only then).
    repository
        Optional object exposing ``get_embeddings(chunk_ids, *, model_name)``
    model_name
        Embedding model identity for persisted vectors and encoder checks.
    encode_missing
        When loading persisted embeddings, if True encode chunks that are
        missing or stale. Default False: raise instead of silently encoding.
    k0, bm25_weight, vector_weight, expand, candidate_k
        Default fusion knobs matching ``HybridSearch.search_hybrid`` API
        defaults (not ``TUNED_HYBRID``).
    """

    def __init__(
        self,
        *,
        hybrid: HybridSearch | None = None,
        vector: VectorSearch | None = None,
        keyword: KeywordSearch | None = None,
        reranker: Any | None = None,
        repository: Any | None = None,
        model_name: str | None = None,
        encode_missing: bool = False,
        k0: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        expand: bool = False,
        candidate_k: int | None = None,
    ) -> None:
        if bm25_weight < 0 or vector_weight < 0:
            raise ValueError("fusion weights must be >= 0")
        if k0 <= 0:
            raise ValueError("k0 must be greater than 0")
        if candidate_k is not None and candidate_k <= 0:
            raise ValueError("candidate_k must be greater than 0 when provided")

        self._hybrid = hybrid
        self._vector = vector
        self._reranker = reranker
        self.repository = repository
        self.model_name = str(model_name).strip() if model_name else None
        self.encode_missing = bool(encode_missing)
        self.k0 = k0
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight
        self.expand = expand
        self.candidate_k = candidate_k
        self._indexed_model_name: str | None = None
        self._indexed_dimension: int | None = None

        if hybrid is not None:
            self._vector = hybrid.vector
            self._keyword = hybrid.keyword
            if reranker is None:
                self._reranker = hybrid.reranker
        elif keyword is not None:
            self._keyword = keyword
        else:
            self._keyword = KeywordSearch()

        # Last capability-aware mode decision from ``retrieve`` / ``select_retrieval_mode``.
        self.last_selection: dict[str, Any] | None = None

    def capabilities(self) -> dict[str, Any]:
        """Report which retrieval backends are actually usable right now.

        Keyword search is always present. Vector/hybrid are usable only when at
        least one vector-indexed document exists — constructing an empty
        ``VectorSearch`` lazily does not count as capability.
        """
        keyword_documents = len(self._keyword)
        vector_documents = self._vector_document_count()
        has_vector = vector_documents > 0
        return {
            "keyword": True,
            "keyword_documents": keyword_documents,
            "vector": has_vector,
            "vector_documents": vector_documents,
            "hybrid": has_vector,
            "rerank": has_vector and self._reranker is not None,
        }

    def _vector_document_count(self) -> int:
        if self._hybrid is not None:
            return len(self._hybrid.vector)
        if self._vector is not None:
            return len(self._vector)
        return 0

    def select_retrieval_mode(self, requested: str | None = None) -> dict[str, Any]:
        """Choose an executable mode from a requested mode and live capabilities.

        Hybrid / vector / rerank requests fall back to BM25 when no vector index
        is available. Explicitly unsupported mode names are reported without
        fabricating a selection.
        """
        raw = "bm25" if requested is None else str(requested).strip()
        try:
            resolved = self.normalize_mode(raw)
        except ValueError:
            selection = {
                "requested": raw,
                "selected": None,
                "reason": "unsupported_mode",
                "fallback": False,
                "error": "unsupported_mode",
                "capabilities": self.capabilities(),
            }
            self.last_selection = selection
            return selection

        caps = self.capabilities()
        needs_vector = resolved in {"vector", "hybrid_rrf", "hybrid_rrf_rerank"}
        if needs_vector and not caps["vector"]:
            selection = {
                "requested": resolved,
                "selected": "bm25",
                "reason": "missing_vector_capability",
                "fallback": True,
                "error": None,
                "capabilities": caps,
            }
            self.last_selection = selection
            return selection

        selection = {
            "requested": resolved,
            "selected": resolved,
            "reason": "requested",
            "fallback": False,
            "error": None,
            "capabilities": caps,
        }
        self.last_selection = selection
        return selection

    def _ensure_hybrid(self) -> HybridSearch:
        if self._hybrid is None:
            self._hybrid = HybridSearch(
                vector=self._vector if self._vector is not None else VectorSearch(),
                keyword=self._keyword,
                reranker=self._reranker,
            )
            self._vector = self._hybrid.vector
            self._keyword = self._hybrid.keyword
        return self._hybrid

    @property
    def hybrid(self) -> HybridSearch:
        return self._ensure_hybrid()

    @property
    def vector(self) -> VectorSearch:
        return self._ensure_hybrid().vector

    @property
    def keyword(self) -> KeywordSearch:
        return self._keyword

    @staticmethod
    def normalize_mode(mode: str) -> str:
        key = str(mode or "").strip().lower()
        if key not in _SUPPORTED_MODES:
            supported = ", ".join(sorted(_SUPPORTED_MODES))
            raise ValueError(
                f"Unsupported retrieval mode {mode!r}. Supported modes: {supported}"
            )
        return _MODE_ALIASES.get(key, key)

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        batch_size: int = 32,
    ) -> None:
        """Index chunks in-memory via the existing hybrid stack."""
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        prepared = [dict(chunk) for chunk in chunks]
        self._validate_chunks_for_index(prepared)
        if prepared and all("embedding" in chunk for chunk in prepared):
            self._remember_embedding_geometry(prepared)
        self._ensure_hybrid().add_chunks(prepared, batch_size=batch_size)

    def index_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        *,
        batch_size: int = 32,
        use_persisted_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Index chunks, optionally attaching persisted embeddings first.

        Returns a summary::

            {
              "indexed": int,
              "with_persisted": int,
              "encoded": int,
              "missing": list[str],
              "stale": list[str],
            }
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be greater than 0")
        prepared = [dict(chunk) for chunk in chunks]
        self._validate_chunks_for_index(prepared)
        if not prepared:
            return {
                "indexed": 0,
                "with_persisted": 0,
                "encoded": 0,
                "missing": [],
                "stale": [],
            }

        missing: list[str] = []
        stale: list[str] = []
        with_persisted = 0
        encoded = 0

        if use_persisted_embeddings:
            attached, missing, stale = self._attach_persisted_embeddings(prepared)
            with_emb = [c for c in attached if "embedding" in c]
            without = [c for c in attached if "embedding" not in c]
            with_persisted = len(with_emb)

            if without and not self.encode_missing:
                detail = sorted({str(c["chunk_id"]) for c in without})
                raise ValueError(
                    "Persisted embeddings unavailable for chunk_ids "
                    f"{detail}; missing={missing!r}, stale={stale!r}. "
                    "Pass encode_missing=True to encode those documents, "
                    "or supply precomputed embedding fields."
                )

            if with_emb:
                self._remember_embedding_geometry(with_emb)
                self._ensure_hybrid().add_chunks(with_emb, batch_size=batch_size)
            if without:
                encoded = len(without)
                self._ensure_hybrid().add_chunks(without, batch_size=batch_size)
        else:
            if all("embedding" in chunk for chunk in prepared):
                self._remember_embedding_geometry(prepared)
                with_persisted = len(prepared)
            else:
                encoded = len(prepared)
            self._ensure_hybrid().add_chunks(prepared, batch_size=batch_size)

        return {
            "indexed": len(prepared),
            "with_persisted": with_persisted,
            "encoded": encoded,
            "missing": missing,
            "stale": stale,
        }

    def _validate_chunks_for_index(self, chunks: list[dict[str, Any]]) -> None:
        seen: set[str] = set()
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Each chunk must be a dictionary")
            chunk_id = chunk.get("chunk_id")
            if not chunk_id or not str(chunk_id).strip():
                raise ValueError("chunk_id is required")
            chunk_id = str(chunk_id)
            if chunk_id in seen:
                raise ValueError(f"chunk id already exists: {chunk_id}")
            seen.add(chunk_id)
            text = chunk.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("chunk text is required")

    def _attach_persisted_embeddings(
        self,
        chunks: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        if self.repository is None:
            raise ValueError(
                "repository is required when use_persisted_embeddings=True"
            )
        if not self.model_name:
            raise ValueError(
                "model_name is required when use_persisted_embeddings=True"
            )

        chunk_ids = [str(chunk["chunk_id"]) for chunk in chunks]
        payload = self.repository.get_embeddings(
            chunk_ids, model_name=self.model_name
        )
        if not isinstance(payload, dict):
            raise ValueError("repository.get_embeddings must return a dict")

        embeddings = payload.get("embeddings") or {}
        missing = [str(x) for x in (payload.get("missing") or [])]
        stale = [str(x) for x in (payload.get("stale") or [])]
        if not isinstance(embeddings, dict):
            raise ValueError("repository embeddings payload must be a dict")

        self._check_encoder_model_compatibility()

        dimensions: set[int] = set()
        attached: list[dict[str, Any]] = []
        for chunk in chunks:
            chunk_id = str(chunk["chunk_id"])
            row = embeddings.get(chunk_id)
            out = dict(chunk)
            if row is None:
                attached.append(out)
                continue
            if not isinstance(row, dict):
                raise ValueError(
                    f"Embedding record for chunk {chunk_id!r} must be a dict"
                )
            vector = row.get("vector")
            dimension = row.get("dimension")
            row_model = str(row.get("model_name", "")).strip()
            if row_model and row_model != self.model_name:
                raise ValueError(
                    f"Embedding model mismatch for chunk {chunk_id!r}: "
                    f"repository has {row_model!r}, facade expects "
                    f"{self.model_name!r}"
                )
            arr = np.asarray(vector, dtype=np.float32)
            if arr.ndim != 1:
                raise ValueError(
                    f"Persisted embedding for chunk {chunk_id!r} must be 1-d"
                )
            if dimension is not None and int(dimension) != int(arr.shape[0]):
                raise ValueError(
                    f"Persisted embedding dimension mismatch for chunk "
                    f"{chunk_id!r}: dimension={dimension}, vector_len={arr.shape[0]}"
                )
            dimensions.add(int(arr.shape[0]))
            out["embedding"] = arr
            if "content_sha256" not in out and row.get("content_sha256"):
                out["content_sha256"] = row["content_sha256"]
            attached.append(out)

        if len(dimensions) > 1:
            raise ValueError(
                "Cannot mix persisted embedding dimensions in one index batch: "
                f"{sorted(dimensions)}"
            )
        if dimensions:
            dim = next(iter(dimensions))
            if (
                self._indexed_dimension is not None
                and self._indexed_dimension != dim
            ):
                raise ValueError(
                    "Persisted embedding dimension "
                    f"{dim} is incompatible with the existing index dimension "
                    f"{self._indexed_dimension}"
                )
            if self._indexed_model_name is None:
                self._indexed_model_name = self.model_name
            elif self._indexed_model_name != self.model_name:
                raise ValueError(
                    f"Cannot mix embedding models: index uses "
                    f"{self._indexed_model_name!r}, requested {self.model_name!r}"
                )
            self._indexed_dimension = dim

        return attached, missing, stale

    def _check_encoder_model_compatibility(self) -> None:
        if not self.model_name:
            return
        encoder = None
        if self._hybrid is not None:
            encoder = self._hybrid.vector.encoder
        elif self._vector is not None:
            encoder = self._vector.encoder
        if encoder is None:
            return
        encoder_name = getattr(encoder, "model_name", None)
        if encoder_name and str(encoder_name) != self.model_name:
            raise ValueError(
                f"Encoder model_name {encoder_name!r} does not match "
                f"facade model_name {self.model_name!r}"
            )

    def _remember_embedding_geometry(self, chunks: list[dict[str, Any]]) -> None:
        dims: set[int] = set()
        for chunk in chunks:
            emb = np.asarray(chunk["embedding"], dtype=np.float32)
            if emb.ndim != 1:
                raise ValueError("embedding must be a 1-d vector per chunk")
            dims.add(int(emb.shape[0]))
        if len(dims) > 1:
            raise ValueError(
                f"Cannot mix embedding dimensions in one batch: {sorted(dims)}"
            )
        if not dims:
            return
        dim = next(iter(dims))
        if self._indexed_dimension is not None and self._indexed_dimension != dim:
            raise ValueError(
                f"embedding dimension {dim} is incompatible with existing "
                f"index dimension {self._indexed_dimension}"
            )
        self._indexed_dimension = dim
        if self.model_name:
            if (
                self._indexed_model_name is not None
                and self._indexed_model_name != self.model_name
            ):
                raise ValueError(
                    f"Cannot mix embedding models: index uses "
                    f"{self._indexed_model_name!r}, requested {self.model_name!r}"
                )
            self._indexed_model_name = self.model_name

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        *,
        mode: str = "hybrid_rrf",
        min_score: float | None = None,
        candidate_k: int | None = None,
        k0: int | None = None,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
        expand: bool | None = None,
        reranker: Any | None = None,
        pre_fusion_k: int | None = None,
    ) -> list[dict[str, Any]]:
        """Run retrieval for ``mode`` and return existing result dicts.

        When the requested mode needs a vector index that is not present, the
        facade selects BM25 instead of building an empty hybrid stack. The
        decision is stored on ``last_selection`` for callers and events.
        """
        if not query or not str(query).strip():
            raise ValueError("query is required")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")

        selection = self.select_retrieval_mode(mode)
        if selection.get("error") == "unsupported_mode":
            raise ValueError(
                f"Unsupported retrieval mode {mode!r}. Supported modes: "
                f"{', '.join(sorted(_SUPPORTED_MODES))}"
            )
        resolved = str(selection["selected"])
        fusion_k0 = self.k0 if k0 is None else k0
        fusion_bm25 = self.bm25_weight if bm25_weight is None else bm25_weight
        fusion_vector = self.vector_weight if vector_weight is None else vector_weight
        fusion_expand = self.expand if expand is None else expand
        fusion_candidate = self.candidate_k if candidate_k is None else candidate_k
        if pre_fusion_k is not None and pre_fusion_k <= 0:
            raise ValueError("pre_fusion_k must be greater than 0")

        if resolved == "bm25":
            return self._keyword.search(query, top_k=top_k, min_score=min_score)

        hybrid = self._ensure_hybrid()
        if resolved == "vector":
            return hybrid.search_vector(query, top_k=top_k, min_score=min_score)
        if resolved == "hybrid_rrf":
            list_k = pre_fusion_k if pre_fusion_k is not None else fusion_candidate
            return hybrid.search_hybrid(
                query,
                top_k=top_k,
                candidate_k=list_k,
                k0=fusion_k0,
                bm25_weight=fusion_bm25,
                vector_weight=fusion_vector,
                expand=fusion_expand,
            )
        # hybrid_rrf_rerank
        return hybrid.search_hybrid_reranked(
            query,
            top_k=top_k,
            candidate_k=fusion_candidate,
            reranker=reranker if reranker is not None else self._reranker,
            k0=fusion_k0,
            bm25_weight=fusion_bm25,
            vector_weight=fusion_vector,
            expand=fusion_expand,
            pre_fusion_k=pre_fusion_k,
        )

    def as_retriever(
        self,
        mode: str = "hybrid_rrf",
        **retrieve_kwargs: Any,
    ) -> Callable[[str, int], list[dict[str, Any]]]:
        """Return a ``(query, top_k) -> hits`` callable for RAG evaluators."""
        resolved = self.normalize_mode(mode)

        def _retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
            return self.retrieve(query, top_k=top_k, mode=resolved, **retrieve_kwargs)

        return _retrieve

    def clear(self) -> None:
        if self._hybrid is not None:
            self._hybrid.clear()
        else:
            self._keyword.clear()
            if self._vector is not None:
                self._vector.clear()
        self._indexed_model_name = None
        self._indexed_dimension = None

    def __len__(self) -> int:
        if self._hybrid is not None:
            return len(self._hybrid)
        return len(self._keyword)
