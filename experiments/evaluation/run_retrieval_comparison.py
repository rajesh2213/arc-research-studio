"""Compare BM25, dense, hybrid RRF, and hybrid+rerank on the stored catalog.

Reads datasets/research/research_eval.json and chunk_catalog.jsonl.
Writes experiments/evaluation/results/retrieval_comparison.json and .md.
Does not modify production retrieval code, benchmark scripts, or datasets.
Does not call an answer model or an LLM judge.
"""

from __future__ import annotations

import json
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.rag_evaluator import RagEvaluator
from evaluation.retrieval_metrics import hit_at_k, recall_at_k
from retrieval.hybrid_search import HybridSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.vector_search import MODEL_NAME, VectorSearch

EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CATALOG_PATH = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"
OUT_DIR = ROOT / "experiments" / "evaluation" / "results"
JSON_PATH = OUT_DIR / "retrieval_comparison.json"
MD_PATH = OUT_DIR / "retrieval_comparison.md"

K = 5
POOL_K = 20
EXCLUDED_IDS = ("q017", "q018", "q019", "q031")
RECORDED_BM25 = {
    "mean_recall@5": 0.4029761904761905,
    "mean_precision@5": 0.22142857142857153,
    "mrr": 0.48988095238095236,
    "n_scored": 28,
    "n_excluded": 4,
    "failure_count": 0,
    "catalog_size": 190,
}
                                                                         
HYBRID_K0 = 60
HYBRID_BM25_WEIGHT = 1.0
HYBRID_VECTOR_WEIGHT = 1.0
HYBRID_EXPAND = False
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_DEVICE = "cpu"

Retriever = Callable[[str, int], list[dict[str, Any]]]


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_catalog(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def validate_inputs(
    dataset: list[dict[str, Any]], chunks: list[dict[str, Any]]
) -> dict[str, Any]:
    chunk_ids = [row.get("chunk_id") for row in chunks]
    if any(not isinstance(cid, str) or not cid.strip() for cid in chunk_ids):
        raise ValueError("Catalog contains an empty chunk_id")
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Catalog chunk_id values are not unique")
    if any(not isinstance(row.get("text"), str) or not row["text"].strip() for row in chunks):
        raise ValueError("Catalog contains empty chunk text")

    catalog_ids = set(chunk_ids)
    missing: list[dict[str, str]] = []
    answerable_ids: list[str] = []
    excluded_ids: list[str] = []
    questions: list[str] = []
    for row in dataset:
        questions.append(row["question"])
        relevant = list(row.get("relevant_chunk_ids") or [])
        if not relevant:
            excluded_ids.append(row["query_id"])
            continue
        answerable_ids.append(row["query_id"])
        for cid in relevant:
            if cid not in catalog_ids:
                missing.append({"query_id": row["query_id"], "chunk_id": cid})

    if len(questions) != len(set(questions)):
        raise ValueError("Dataset questions are not unique")
    if missing:
        raise ValueError(f"Relevant chunk IDs missing from catalog: {missing}")
    if tuple(excluded_ids) != EXCLUDED_IDS:
        raise ValueError(f"Unexpected excluded query IDs: {excluded_ids}")
    if len(answerable_ids) != RECORDED_BM25["n_scored"]:
        raise ValueError(f"Expected 28 labelled queries, found {len(answerable_ids)}")
    if len(chunks) != RECORDED_BM25["catalog_size"]:
        raise ValueError(f"Expected 190 catalog chunks, found {len(chunks)}")

    embedding_rows = sum(1 for row in chunks if "embedding" in row)
    return {
        "n_questions": len(dataset),
        "n_chunks": len(chunks),
        "labelled_query_ids": answerable_ids,
        "excluded_query_ids": excluded_ids,
        "missing_relevant_ids": missing,
        "catalog_rows_with_embedding": embedding_rows,
    }


def prepare_chunks(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool, str]:
    """Reuse catalog vectors only when every row names this embedding model."""
    import numpy as np

    vectors: list[Any] = []
    for row in chunks:
        model_name = row.get("embedding_model") or row.get("model_name")
        embedding = row.get("embedding")
        if model_name != MODEL_NAME or embedding is None:
            reason = (
                "Catalog rows do not carry an embedding for "
                f"{MODEL_NAME}. Embeddings are generated in memory. "
                "The catalog file is not modified."
            )
            cleaned = []
            for item in chunks:
                copy = dict(item)
                copy.pop("embedding", None)
                cleaned.append(copy)
            return cleaned, False, reason
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vector.size == 0 or not np.isfinite(vector).all():
            raise ValueError(f"Invalid embedding for {row.get('chunk_id')}")
        vectors.append(vector)
    dimensions = {int(vector.shape[0]) for vector in vectors}
    if len(dimensions) != 1:
        raise ValueError(f"Catalog embedding dimensions disagree: {sorted(dimensions)}")
    reused = []
    for row, vector in zip(chunks, vectors):
        item = dict(row)
        item["embedding"] = vector.tolist()
        reused.append(item)
    return reused, True, f"Reused catalog embeddings for {MODEL_NAME}."


def evaluate(name: str, retriever: Retriever, dataset: list[dict[str, Any]]) -> dict[str, Any]:
    report = RagEvaluator({name: retriever}, ks=(K,)).evaluate(dataset, top_k=K)
    summary = report["summary"].get(name)
    per_query = []
    empty_ids: list[str] = []
    duplicate_ids: list[str] = []
    invalid_ids: list[str] = []
    for row in report["per_query"]:
        retrieved = list(row["retrieved_ids"])
        if row.get("error") is None and not retrieved:
            empty_ids.append(row["query_id"])
        if len(retrieved) != len(set(retrieved)):
            duplicate_ids.append(row["query_id"])
        if any(not isinstance(cid, str) or not cid.strip() for cid in retrieved):
            invalid_ids.append(row["query_id"])
        per_query.append(
            {
                "query_id": row["query_id"],
                "retriever": row["retriever"],
                "relevant_chunk_ids": row["relevant_chunk_ids"],
                "retrieved_ids": retrieved,
                "n_retrieved": len(retrieved),
                "latency_ms": row["latency_ms"],
                "error": row["error"],
                "metrics": row["metrics"],
            }
        )
    return {
        "status": "ok" if summary is not None else "unavailable",
        "query_count": report["query_count"],
        "eligible_query_count": report["eligible_query_count"],
        "evaluated_query_count": report["evaluated_query_count"],
        "excluded_query_count": report["excluded_query_count"],
        "failure_count": report["failure_count"],
        "excluded": report["excluded"],
        "failures": report["failures"],
        "summary": summary,
        "per_query": per_query,
        "empty_result_query_ids": empty_ids,
        "duplicate_chunk_id_query_ids": duplicate_ids,
        "invalid_chunk_id_query_ids": invalid_ids,
        "top_k": report["top_k"],
        "ks": report["ks"],
    }


def metric(summary: dict[str, Any] | None, key: str) -> float | None:
    if not summary:
        return None
    value = summary.get(key)
    if value is None:
        return None
    return float(value)


def close_enough(left: float, right: float) -> bool:
    return abs(left - right) <= 1e-12


def compare_to_baseline(summary: dict[str, Any] | None) -> dict[str, Any]:
    keys = ("mean_recall@5", "mean_precision@5", "mrr")
    changes: dict[str, Any] = {}
    for key in keys:
        base = RECORDED_BM25[key]
        observed = metric(summary, key)
        if observed is None:
            changes[key] = {
                "baseline": base,
                "observed": None,
                "absolute": None,
                "relative": None,
                "comparison": "unavailable",
            }
            continue
        absolute = observed - base
        if absolute > 1e-12:
            comparison = "improves"
        elif absolute < -1e-12:
            comparison = "regresses"
        else:
            comparison = "unchanged"
        changes[key] = {
            "baseline": base,
            "observed": observed,
            "absolute": absolute,
            "relative": absolute / base,
            "comparison": comparison,
        }
    return changes


def compare_pair(
    left_name: str,
    left: dict[str, Any] | None,
    right_name: str,
    right: dict[str, Any] | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("mean_recall@5", "mean_precision@5", "mrr"):
        a = metric(left, key)
        b = metric(right, key)
        if a is None or b is None:
            comparison = "unavailable"
            absolute = None
        else:
            absolute = b - a
            if absolute > 1e-12:
                comparison = "improves"
            elif absolute < -1e-12:
                comparison = "regresses"
            else:
                comparison = "unchanged"
        out[key] = {
            "reference": left_name,
            "method": right_name,
            "absolute": absolute,
            "comparison": comparison,
        }
    return out


def pool_recall(
    dataset: list[dict[str, Any]],
    pools: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    per_query = []
    recalls: list[float] = []
    sizes: list[int] = []
    missing_any = 0
    pool_hit_top5_miss = 0
    for row in dataset:
        relevant = list(row.get("relevant_chunk_ids") or [])
        if not relevant:
            continue
        question = row["question"]
        pool = pools.get(question, [])
        ids = [item.get("chunk_id") for item in pool if item.get("chunk_id")]
        ids = [cid for cid in ids if isinstance(cid, str)]
        score = recall_at_k(ids, relevant, POOL_K)
        hit20 = hit_at_k(ids, relevant, POOL_K)
        hit5 = hit_at_k(ids, relevant, K)
        if score is None:
            continue
        recalls.append(score)
        sizes.append(len(ids))
        if score < 1.0:
            missing_any += 1
        if hit20 == 1.0 and hit5 == 0.0:
            pool_hit_top5_miss += 1
        per_query.append(
            {
                "query_id": row["query_id"],
                "pool_ids": ids,
                "pool_size": len(ids),
                "recall@20": score,
                "hit@20": hit20,
                "hit@5_within_pool_order": hit5,
            }
        )
    mean = sum(recalls) / len(recalls) if recalls else None
    return {
        "metric": "recall_at_k",
        "k": POOL_K,
        "mean_recall@20": mean,
        "n_scored": len(recalls),
        "pool_size_min": min(sizes) if sizes else None,
        "pool_size_max": max(sizes) if sizes else None,
        "n_queries_missing_any_relevant_from_pool": missing_any,
        "n_queries_hit_in_pool20_but_not_in_first5_of_pool": pool_hit_top5_miss,
        "per_query": per_query,
        "note": (
            "Recall@20 is the hybrid candidate pool before reranking. "
            "It is not a Recall@5 score. A relevant id absent from this pool "
            "cannot appear in the reranked top 5."
        ),
    }


def fairness(
    checks: dict[str, dict[str, Any]],
    labelled_ids: list[str],
) -> dict[str, Any]:
    issues: list[str] = []
    scored_sets: dict[str, list[str]] = {}
    for name, report in checks.items():
        if report.get("status") != "ok":
            continue
        excluded = [row["query_id"] for row in report["excluded"]]
        if excluded != list(EXCLUDED_IDS):
            issues.append(f"{name}: excluded IDs {excluded}")
        if any(row.get("reason") != "empty_relevant_chunk_ids" for row in report["excluded"]):
            issues.append(f"{name}: exclusion reason changed")
        per_query = report["per_query"]
        query_ids = [row["query_id"] for row in per_query]
        if len(query_ids) != len(set(query_ids)):
            issues.append(f"{name}: duplicate query rows")
        errored = {row["query_id"] for row in per_query if row.get("error")}
        scored = [qid for qid in query_ids if qid not in errored]
        scored_sets[name] = scored
        if scored != labelled_ids:
            issues.append(f"{name}: scored query IDs differ from the labelled set")
        if report["duplicate_chunk_id_query_ids"]:
            issues.append(f"{name}: duplicate chunk IDs in {report['duplicate_chunk_id_query_ids']}")
        if report["invalid_chunk_id_query_ids"]:
            issues.append(f"{name}: invalid chunk IDs in {report['invalid_chunk_id_query_ids']}")
        if report["failure_count"] != len(report["failures"]):
            issues.append(f"{name}: failure_count does not match failure rows")
        summary = report.get("summary") or {}
        if report["failure_count"] == 0 and summary.get("n_scored") != len(labelled_ids):
            issues.append(f"{name}: n_scored is {summary.get('n_scored')}")
        if summary.get("n_excluded_labels") not in (0, None) and report["failure_count"] == 0:
            issues.append(
                f"{name}: summary n_excluded_labels is {summary.get('n_excluded_labels')}; "
                "empty labels are excluded before aggregation"
            )
    common = None
    for ids in scored_sets.values():
        common = ids if common is None else common
        if ids != common:
            issues.append("scored query IDs differ across completed methods")
            break
    return {"passed": not issues, "issues": issues, "scored_query_ids_by_method": scored_sets}


def fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "unavailable"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def winner(methods: dict[str, dict[str, Any]], key: str) -> str:
    best_value = None
    tied: list[str] = []
    for name, report in methods.items():
        summary = report.get("summary") or {}
        if report.get("status") != "ok" or report.get("failure_count") not in (0, None):
            continue
        if summary.get("n_scored") != RECORDED_BM25["n_scored"]:
            continue
        value = metric(summary, key)
        if value is None:
            continue
        if best_value is None or value > best_value + 1e-12:
            best_value = value
            tied = [name]
        elif abs(value - best_value) <= 1e-12:
            tied.append(name)
    if not tied:
        return "unavailable"
    if len(tied) == 1:
        return tied[0]
    return "tie: " + ", ".join(tied)


def render_markdown(report: dict[str, Any]) -> str:
    methods = report["methods"]
    order = ("bm25", "dense", "hybrid", "hybrid_rerank")
    labels = {
        "bm25": "BM25 baseline",
        "dense": "Dense",
        "hybrid": "Hybrid",
        "hybrid_rerank": "Hybrid + reranker",
    }
    lines = [
        "# Retrieval comparison",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Dataset: `datasets/research/research_eval.json` ({report['dataset']['n_questions']} questions)",
        f"- Catalog: `datasets/research/chunk_catalog.jsonl` ({report['dataset']['n_chunks']} chunks)",
        "- Metrics: existing `RagEvaluator` at k=5. Empty `relevant_chunk_ids` are excluded before retrieval.",
        "- No answer generation and no LLM judge.",
        "",
        "## Comparison",
        "",
        "| Method | Recall@5 | Precision@5 | MRR | Scored | Failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in order:
        item = methods[name]
        summary = item.get("summary") or {}
        if name == "bm25":
            lines.append("| BM25 baseline | 0.4030 | 0.2214 | 0.4899 | 28 | 0 |")
            continue
        if item.get("status") != "ok":
            lines.append(f"| {labels[name]} | unavailable | unavailable | unavailable | unavailable | unavailable |")
            continue
        lines.append(
            "| {label} | {r} | {p} | {m} | {n} | {f} |".format(
                label=labels[name],
                r=fmt(summary.get("mean_recall@5")),
                p=fmt(summary.get("mean_precision@5")),
                m=fmt(summary.get("mrr")),
                n=summary.get("n_scored"),
                f=item.get("failure_count"),
            )
        )
    lines.extend(
        [
            "",
            "Table values are rounded to 4 decimal places. Full precision is in the JSON report.",
            (
                "The BM25 row is the recorded baseline, which the reproduced run matched."
                if report["baseline_bm25_reproduced"]
                else "The BM25 row is the recorded baseline. The reproduced run did not match it; comparisons still use the recorded values."
            ),
            "",
            "## Change versus recorded BM25",
            "",
            "| Method | Recall@5 | Precision@5 | MRR |",
            "|---|---|---|---|",
        ]
    )
    for name in ("dense", "hybrid", "hybrid_rerank"):
        changes = report["versus_bm25"][name]
        cells = []
        for key in ("mean_recall@5", "mean_precision@5", "mrr"):
            item = changes[key]
            if item["comparison"] == "unavailable":
                cells.append("unavailable")
            else:
                cells.append(
                    f"{item['comparison']} ({item['absolute']:+.4f}, {item['relative']:+.1%})"
                )
        lines.append(f"| {labels[name]} | {cells[0]} | {cells[1]} | {cells[2]} |")

    dense_vs = report["hybrid_versus_dense"]
    lines.extend(["", "## Hybrid versus dense", ""])
    for key, label in (
        ("mean_recall@5", "Recall@5"),
        ("mean_precision@5", "Precision@5"),
        ("mrr", "MRR"),
    ):
        item = dense_vs[key]
        lines.append(f"- {label}: hybrid {item['comparison']} versus dense.")

    pool = report["candidate_pool"]
    lines.extend(
        [
            "",
            "## Candidate pool before reranking",
            "",
            f"- Pool: hybrid RRF top {POOL_K}, with each list retrieved at {POOL_K}.",
            f"- Mean Recall@20: {fmt(pool.get('mean_recall@20'))}",
            f"- Scored pools: {pool.get('n_scored')}",
            f"- Pool size min/max: {pool.get('pool_size_min')} / {pool.get('pool_size_max')}",
            f"- Queries missing at least one relevant chunk from the pool: {pool.get('n_queries_missing_any_relevant_from_pool')}",
            f"- Queries with a relevant hit in the fused pool of 20 but not in its first 5: {pool.get('n_queries_hit_in_pool20_but_not_in_first5_of_pool')}",
            "",
            pool.get("note", ""),
            "",
            "## Configuration",
            "",
            f"- Embedding model: `{report['models']['embedding_model']}`",
            f"- Embedding dimension: {report['models']['embedding_dimension']}",
            f"- Similarity: {report['models']['similarity']}",
            f"- Embeddings reused from catalog: {report['dataset']['embeddings_reused']}",
            f"- RRF k0={HYBRID_K0}, vector_weight={HYBRID_VECTOR_WEIGHT}, bm25_weight={HYBRID_BM25_WEIGHT}, expand={HYBRID_EXPAND}",
            f"- Hybrid k=5 candidate list size: {report['models']['hybrid_k5_list_size']} (the `search_hybrid` default, `max(top_k * 2, 10)`).",
            f"- Reranker: `{report['models']['reranker_model']}` on `{report['models']['reranker_device']}`",
            f"- Reranker status: {methods['hybrid_rerank']['status']}",
            "",
            "## Fairness",
            "",
            f"- Passed: {report['fairness']['passed']}",
        ]
    )
    if report["fairness"]["issues"]:
        for issue in report["fairness"]["issues"]:
            lines.append(f"- {issue}")
    else:
        lines.append("- Completed methods scored the same 28 labelled query IDs.")
        lines.append("- q017, q018, q019, and q031 were excluded for empty relevant labels.")
    lines.extend(
        [
            "",
            "## Winners on this 28-query set",
            "",
            f"- Recall@5: {winner(methods, 'mean_recall@5')}",
            f"- Precision@5: {winner(methods, 'mean_precision@5')}",
            f"- MRR: {winner(methods, 'mrr')}",
            "",
            "These are separate metric winners on a 28-question labelled set. They are not a universal ranking of the methods.",
            "",
        ]
    )
    if report["warnings"]:
        lines.append("## Warnings")
        lines.append("")
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    return "\n".join(lines)


def pin_cpu(encoder: Any) -> str:
    model = encoder._model
    before = str(getattr(model, "device", "unknown"))
    model.to(RERANKER_DEVICE)
    after = str(getattr(model, "device", "cpu"))
    if before != after:
        return f"encoder device moved from {before} to {after}"
    return f"encoder device {after}"


def build_dense(
    chunks: list[dict[str, Any]], *, reused: bool
) -> tuple[VectorSearch, dict[str, Any], list[str]]:
    from embeddings.encoder import EmbeddingModel

    warnings: list[str] = []
    encoder = EmbeddingModel(MODEL_NAME)
    if encoder.model_name != MODEL_NAME:
        raise RuntimeError(
            f"Embedding model name {encoder.model_name!r} does not match {MODEL_NAME!r}"
        )
    warnings.append(pin_cpu(encoder))
    vector = VectorSearch(encoder=encoder)
    vector.add_chunks(chunks)
    if vector.embeddings is None:
        raise RuntimeError("Vector index was not built")
    dimension = int(vector.embeddings.shape[1])
    if vector.embeddings.shape[0] != len(chunks):
        raise RuntimeError("Vector index row count does not match the catalog")
    meta = {
        "embedding_model": encoder.model_name,
        "embedding_dimension": dimension,
        "similarity": "cosine via dot product of L2-normalized vectors",
        "embeddings_generated": not reused,
        "embeddings_reused": reused,
        "index_built_once": True,
        "encoder_device": str(getattr(encoder._model, "device", "cpu")),
    }
    return vector, meta, warnings


def main() -> None:
    if not EVAL_PATH.is_file() or not CATALOG_PATH.is_file():
        raise SystemExit("Dataset or catalog file is missing")

    dataset = load_json(EVAL_PATH)
    chunks = load_catalog(CATALOG_PATH)
    dataset_meta = validate_inputs(dataset, chunks)
    prepared, embeddings_reused, reuse_reason = prepare_chunks(chunks)
    dataset_meta["embeddings_reused"] = embeddings_reused
    dataset_meta["embedding_reuse_reason"] = reuse_reason
    warnings: list[str] = []

    print("BM25 ...")
    keyword = KeywordSearch(prepared)
    bm25 = evaluate("bm25", keyword.search, dataset)
    summary = bm25["summary"] or {}
    reproduced = all(
        close_enough(float(summary[key]), float(RECORDED_BM25[key]))
        for key in ("mean_recall@5", "mean_precision@5", "mrr")
    ) and summary.get("n_scored") == RECORDED_BM25["n_scored"] and bm25["failure_count"] == 0
    if not reproduced:
        warnings.append(
            "Reproduced BM25 did not match the recorded baseline. "
            "Comparisons below still use the recorded baseline values."
        )

    dense_meta: dict[str, Any] = {
        "embedding_model": None,
        "embedding_dimension": None,
        "similarity": None,
        "embeddings_generated": False,
        "embeddings_reused": False,
    }
    dense: dict[str, Any]
    hybrid: dict[str, Any]
    rerank: dict[str, Any]
    vector: VectorSearch | None = None
    search: HybridSearch | None = None
    try:
        print("Dense index ...")
        vector, dense_meta, dense_warnings = build_dense(prepared, reused=embeddings_reused)
        warnings.extend(dense_warnings)
        print("Dense retrieval ...")
        dense = evaluate("dense", vector.search, dataset)
    except Exception as exc:  # noqa: BLE001 - keep the BM25 result
        warnings.append(f"Dense retrieval unavailable: {type(exc).__name__}: {exc}")
        dense = {
            "status": "unavailable",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "summary": None,
            "failure_count": None,
            "per_query": [],
            "excluded": [],
            "failures": [],
        }

    if vector is not None:
        search = HybridSearch(vector=vector, keyword=keyword)
        print("Hybrid ...")
        hybrid = evaluate(
            "hybrid",
            lambda question, top_k: search.search_hybrid(
                question,
                top_k=top_k,
                k0=HYBRID_K0,
                bm25_weight=HYBRID_BM25_WEIGHT,
                vector_weight=HYBRID_VECTOR_WEIGHT,
                expand=HYBRID_EXPAND,
            ),
            dataset,
        )
        hybrid["configuration"] = {
            "fusion": "reciprocal_rank_fusion",
            "list_order": ["vector", "bm25"],
            "k0": HYBRID_K0,
            "vector_weight": HYBRID_VECTOR_WEIGHT,
            "bm25_weight": HYBRID_BM25_WEIGHT,
            "expand": HYBRID_EXPAND,
            "k5_list_size": max(K * 2, 10),
            "tuned_preset_used": False,
        }
    else:
        hybrid = {
            "status": "unavailable",
            "error": "Hybrid retrieval requires the dense index",
            "summary": None,
            "failure_count": None,
            "per_query": [],
            "excluded": [],
            "failures": [],
        }

    pools: dict[str, list[dict[str, Any]]] = {}
    reranker_meta: dict[str, Any] = {
        "reranker_model": RERANKER_MODEL,
        "reranker_device": RERANKER_DEVICE,
        "loaded": False,
    }
    if search is not None:
        print("Hybrid candidate pools ...")

        def hybrid_pool(question: str) -> list[dict[str, Any]]:
            if question not in pools:
                pools[question] = search.search_hybrid(
                    question,
                    top_k=POOL_K,
                    candidate_k=POOL_K,
                    k0=HYBRID_K0,
                    bm25_weight=HYBRID_BM25_WEIGHT,
                    vector_weight=HYBRID_VECTOR_WEIGHT,
                    expand=HYBRID_EXPAND,
                )
            return pools[question]

        try:
            from retrieval.reranker import ResearchReranker

            reranker = ResearchReranker(model_name=RERANKER_MODEL, device=RERANKER_DEVICE)
            if reranker.model_name != RERANKER_MODEL:
                raise RuntimeError(
                    f"Reranker model {reranker.model_name!r} does not match {RERANKER_MODEL!r}"
                )
            reranker_meta["loaded"] = True
            print("Rerank ...")

            def rerank_retrieve(question: str, top_k: int) -> list[dict[str, Any]]:
                return reranker.rerank(question, hybrid_pool(question), top_k=top_k)

            rerank = evaluate("hybrid_rerank", rerank_retrieve, dataset)
            rerank["configuration"] = {
                "candidate_pool": POOL_K,
                "candidate_list_size": POOL_K,
                "rerank_top_k": K,
                "model": RERANKER_MODEL,
                "device": RERANKER_DEVICE,
                "fallback_to_hybrid_order": False,
            }
        except Exception as exc:  # noqa: BLE001 - dense and hybrid results stay
            warnings.append(f"Reranking unavailable: {type(exc).__name__}: {exc}")
            rerank = {
                "status": "unavailable",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "summary": None,
                "failure_count": None,
                "per_query": [],
                "excluded": [],
                "failures": [],
            }
            for row in dataset:
                if row.get("relevant_chunk_ids"):
                    hybrid_pool(row["question"])
    else:
        rerank = {
            "status": "unavailable",
            "error": "Reranking requires the hybrid index",
            "summary": None,
            "failure_count": None,
            "per_query": [],
            "excluded": [],
            "failures": [],
        }

    methods = {
        "bm25": bm25,
        "dense": dense,
        "hybrid": hybrid,
        "hybrid_rerank": rerank,
    }
    pool_report = pool_recall(dataset, pools) if pools else {
        "mean_recall@20": None,
        "n_scored": 0,
        "note": "Candidate pools were not built.",
        "per_query": [],
    }
    fairness_report = fairness(methods, dataset_meta["labelled_query_ids"])
    if not reproduced:
        fairness_report["passed"] = False
        fairness_report["issues"].append("BM25 reproduction did not match the recorded baseline")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(EVAL_PATH.relative_to(ROOT)),
            "catalog_path": str(CATALOG_PATH.relative_to(ROOT)),
            **dataset_meta,
        },
        "baseline_bm25_recorded": RECORDED_BM25,
        "baseline_bm25_reproduced": reproduced,
        "models": {
            **dense_meta,
            **reranker_meta,
            "hybrid_k0": HYBRID_K0,
            "hybrid_bm25_weight": HYBRID_BM25_WEIGHT,
            "hybrid_vector_weight": HYBRID_VECTOR_WEIGHT,
            "hybrid_expand": HYBRID_EXPAND,
            "hybrid_k5_list_size": max(K * 2, 10),
            "tuned_hybrid_used": False,
        },
        "methods": methods,
        "candidate_pool": pool_report,
        "versus_bm25": {
            "dense": compare_to_baseline(dense.get("summary")),
            "hybrid": compare_to_baseline(hybrid.get("summary")),
            "hybrid_rerank": compare_to_baseline(rerank.get("summary")),
        },
        "hybrid_versus_dense": compare_pair(
            "dense", dense.get("summary"), "hybrid", hybrid.get("summary")
        ),
        "rerank_versus_hybrid": compare_pair(
            "hybrid", hybrid.get("summary"), "hybrid_rerank", rerank.get("summary")
        ),
        "fairness": fairness_report,
        "warnings": warnings,
        "reproducibility": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "command": r".\.venv\Scripts\python.exe experiments\evaluation\run_retrieval_comparison.py",
            "llm_calls": False,
            "production_code_modified": False,
            "datasets_modified": False,
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    if not fairness_report["passed"] or not reproduced:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
