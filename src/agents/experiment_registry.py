"""Capabilities an experiment specification may name.

A registered name means the repository already implements that dataset, metric,
or retrieval mode. It does not mean this process can run the experiment.

Not registered, and therefore rejected:
- held-out or train/test splits (``research_eval`` was used for development)
- paper-level question files, prompt fixtures, and contradiction samples
- LLM-judge, RAGAS, and answer-generation metrics
- code execution, network access, and live model calls
"""

from __future__ import annotations

DATASETS: dict[str, dict[str, object]] = {
    "research_eval": {
        "path": "datasets/research/research_eval.json",
        "splits": frozenset({"development"}),
        "task": "chunk_retrieval",
        "label_field": "relevant_chunk_ids",
        "max_queries": 32,
        "held_out": False,
        "catalog": "datasets/research/chunk_catalog.jsonl",
    }
}

METRICS: frozenset[str] = frozenset(
    {
        "recall_at_k",
        "precision_at_k",
        "reciprocal_rank",
        "hit_at_k",
        "ndcg_at_k",
    }
)

_HYBRID_PARAMETERS = frozenset(
    {"final_k", "pre_fusion_k", "k0", "bm25_weight", "vector_weight", "expand"}
)

METHODS: dict[str, frozenset[str]] = {
    "bm25": frozenset({"final_k"}),
    "vector": frozenset({"final_k"}),
    "hybrid_rrf": _HYBRID_PARAMETERS,
    "hybrid_rrf_rerank": _HYBRID_PARAMETERS | frozenset({"rerank_pool"}),
}

OUTPUTS: frozenset[str] = frozenset({"retrieved_ids", "metric_summary"})


def dataset_splits(dataset_id: str) -> frozenset[str]:
    record = DATASETS.get(dataset_id)
    if record is None:
        raise ValueError(f"Unknown dataset {dataset_id}")
    splits = record["splits"]
    if not isinstance(splits, frozenset):
        raise ValueError(f"Unknown dataset {dataset_id}")
    return splits


def dataset_catalog(dataset_id: str) -> str:
    record = DATASETS.get(dataset_id)
    if record is None:
        raise ValueError(f"Unknown dataset {dataset_id}")
    catalog = record.get("catalog")
    if not isinstance(catalog, str) or not catalog.strip():
        raise ValueError(f"Unknown dataset {dataset_id}")
    return catalog


def dataset_max_queries(dataset_id: str) -> int:
    record = DATASETS.get(dataset_id)
    if record is None:
        raise ValueError(f"Unknown dataset {dataset_id}")
    limit = record["max_queries"]
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError(f"Unknown dataset {dataset_id}")
    return limit
