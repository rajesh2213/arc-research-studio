from __future__ import annotations

from typing import Any

from .ranking import ranked_indices


class ResearchReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        model: Any | None = None,
        device: str = "cpu",
    ):
        # `model` lets unit tests inject a stub without downloading weights.
        self.model_name = model_name
        if model is not None:
            self.model = model
        else:
            from sentence_transformers import CrossEncoder

            try:
                self.model = CrossEncoder(model_name, device=device)
            except Exception as exc:
                raise OSError(
                    f"Local model is unavailable: {model_name} ({type(exc).__name__})"
                ) from None

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        if not candidates:
            return []

        if top_k <= 0:
            raise ValueError("Top_k must be greater than 0")

        chunk_ids = [chunk.get("chunk_id") for chunk in candidates]
        if any(not chunk_id for chunk_id in chunk_ids) or len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("rerank candidates must have unique chunk_ids")

        pairs = [(query, chunk["text"]) for chunk in candidates]
        scores = [float(score) for score in self.model.predict(pairs)]
        order = ranked_indices(
            scores,
            [str(chunk["chunk_id"]) for chunk in candidates],
            top_k,
        )

        results: list[dict[str, Any]] = []
        for index in order:
            chunk = candidates[index]
            score = scores[index]
            result = dict(chunk)
            result["rerank_score"] = float(score)
            result["score"] = float(score)
            result["retrieval_method"] = "hybrid_rrf_rerank"
            results.append(result)
        return results
