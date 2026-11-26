from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    recall_ceiling_at_k,
    reciprocal_rank,
    summarize_retrieval_metrics,
)

Retriever = Callable[[str, int], list[dict[str, Any]]]


class RagEvaluator:
    def __init__(
        self,
        retrievers: dict[str, Retriever],
        ks: tuple[int, ...] = (5,),
    ):
        if not retrievers:
            raise ValueError("At least one retriever is required.")
        if not ks or any(k <= 0 for k in ks):
            raise ValueError("All k values must be positive.")
        self.retrievers = retrievers
        self.ks = tuple(sorted(set(ks)))

    def evaluate(
        self,
        dataset: list[dict[str, Any]],
        top_k: int | None = None,
    ) -> dict[str, Any]:
        if not dataset:
            raise ValueError("Evaluation dataset cannot be empty.")

        retrieval_k = top_k if top_k is not None else max(self.ks)
        if retrieval_k <= 0:
            raise ValueError(f"Invalid top_k value: {top_k}")

        query_ids = [item["query_id"] for item in dataset]
        if len(query_ids) != len(set(query_ids)):
            raise ValueError("Duplicate query IDs found in dataset.")

        per_query: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        failures: list[dict[str, Any]] = []

        for item in dataset:
            question = item["question"]
            relevant_ids = list(item.get("relevant_chunk_ids") or [])
            qid = item["query_id"]

            if not relevant_ids:
                excluded.append(
                    {
                        "query_id": qid,
                        "reason": "empty_relevant_chunk_ids",
                        "answerable": item.get("answerable"),
                    }
                )
                continue

            for name, retriever in self.retrievers.items():
                started = time.perf_counter()
                error: str | None = None
                results: list[dict[str, Any]] = []
                try:
                    results = retriever(question, retrieval_k)
                except Exception as exc:  # noqa: BLE001 - capture for report
                    error = f"{type(exc).__name__}: {exc}"
                    failures.append(
                        {"query_id": qid, "retriever": name, "error": error}
                    )
                latency_ms = (time.perf_counter() - started) * 1000.0
                retrieved_ids = [
                    r.get("chunk_id") for r in results if r.get("chunk_id")
                ]

                metrics: dict[str, float | None] = {}
                for k in self.ks:
                    metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
                    metrics[f"precision@{k}"] = precision_at_k(
                        retrieved_ids, relevant_ids, k
                    )
                    metrics[f"hit@{k}"] = hit_at_k(retrieved_ids, relevant_ids, k)
                    metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k)
                metrics["reciprocal_rank"] = reciprocal_rank(retrieved_ids, relevant_ids)
                metrics["recall_at_5_ceiling"] = recall_ceiling_at_k(
                    len(set(relevant_ids)), 5
                )

                per_query.append(
                    {
                        "query_id": qid,
                        "question": question,
                        "retriever": name,
                        "relevant_chunk_ids": relevant_ids,
                        "n_relevant": len(set(relevant_ids)),
                        "retrieved_ids": retrieved_ids,
                        "latency_ms": round(latency_ms, 2),
                        "error": error,
                        "metrics": metrics,
                    }
                )

        summary = self._aggregate_metrics(per_query)

        return {
            "query_count": len(dataset),
            "eligible_query_count": len(dataset) - len(excluded),
            "evaluated_query_count": len({row["query_id"] for row in per_query}),
            "excluded_query_count": len(excluded),
            "failure_count": len(failures),
            "excluded": excluded,
            "failures": failures,
            "top_k": retrieval_k,
            "ks": list(self.ks),
            "per_query": per_query,
            "summary": summary,
        }

    def _aggregate_metrics(self, per_query_results: list[dict[str, Any]]) -> dict[str, Any]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in per_query_results:
            if row.get("error"):
                continue
            grouped.setdefault(row["retriever"], []).append(row)

        summary: dict[str, Any] = {}
        for name, rows in grouped.items():
            pairs = [
                (row["retrieved_ids"], set(row["relevant_chunk_ids"])) for row in rows
            ]
            latencies = [row["latency_ms"] for row in rows]
            agg: dict[str, Any] = {}
            for k in self.ks:
                stats = summarize_retrieval_metrics(pairs, k=k)
                agg[f"mean_recall@{k}"] = stats[f"mean_recall@{k}"]
                agg[f"mean_precision@{k}"] = stats[f"mean_precision@{k}"]
                agg[f"mean_hit@{k}"] = stats[f"mean_hit@{k}"]
                agg[f"mean_ndcg@{k}"] = stats[f"mean_ndcg@{k}"]
            mrr_stats = summarize_retrieval_metrics(pairs, k=max(self.ks))
            agg["mrr"] = mrr_stats["mrr"]
            agg["n_scored"] = mrr_stats["n_scored"]
            agg["n_excluded_labels"] = mrr_stats["n_excluded"]
            agg["n_evaluated"] = len(rows)
            agg["mean_latency_ms"] = (
                round(sum(latencies) / len(latencies), 2) if latencies else None
            )
            summary[name] = agg
        return summary

    @staticmethod
    def save_report(report: dict[str, Any], output_path: Path | str) -> None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
