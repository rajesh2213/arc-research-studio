"""Development-set confirmation of the production retrieval configuration.

Uses datasets/research/research_eval.json, which selected this configuration.
The report is not an independent held-out validation. No answer model is called.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config.settings import RetrievalSettings, production_retrieval_kwargs
from evaluation.rag_evaluator import RagEvaluator
from evaluation.retrieval_metrics import recall_at_k
from retrieval.hybrid_search import HybridSearch, reciprocal_rank_fusion
from retrieval.keyword_search import KeywordSearch
from retrieval.vector_search import MODEL_NAME, VectorSearch

EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CATALOG_PATH = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"
ABLATION_PATH = ROOT / "experiments" / "evaluation" / "results" / "candidate_depth_ablation.json"
OUT_JSON = ROOT / "experiments" / "evaluation" / "results" / "production_baseline.json"
OUT_MD = ROOT / "experiments" / "evaluation" / "results" / "production_baseline.md"
EXCLUDED = ("q017", "q018", "q019", "q031")
SELECTED = {
    "mode": "hybrid_rrf_rerank",
    "candidate_k": 20,
    "pre_fusion_k": 30,
    "k0": 60,
    "bm25_weight": 1.0,
    "vector_weight": 1.0,
    "expand": False,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_catalog(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def prepare_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for item in chunks:
        copy = dict(item)
        copy.pop("embedding", None)
        cleaned.append(copy)
    return cleaned


def redact(report: dict[str, Any]) -> None:
    for row in report.get("failures") or []:
        error = str(row.get("error") or "")
        row["error"] = error.split(":", 1)[0] or "retrieval_failed"
    for row in report.get("per_query") or []:
        if row.get("error"):
            row["error"] = str(row["error"]).split(":", 1)[0]


def render(report: dict[str, Any]) -> str:
    summary = report["retrieval"]["summary"].get("production", {})
    lines = [
        "# Production retrieval baseline (development set)",
        "",
        "This file confirms the production retrieval path on `research_eval.json`.",
        "That dataset was used to select depth 30 and to reject `k0=10`.",
        "It is not an independent held-out test.",
        "",
        f"- Status: `{report['status']}`",
        f"- Generated: `{report['generated_at']}`",
        f"- Dataset sha256: `{report['dataset_sha256']}`",
        f"- Catalog sha256: `{report['catalog_sha256']}`",
        f"- Configuration: `{json.dumps(report['retrieval_configuration'], sort_keys=True)}`",
        f"- Embedding model: `{report['models']['embedding_model']}`",
        f"- Reranker: `{report['models']['reranker_model']}` on `{report['models']['reranker_device']}`",
        f"- Eligible questions: {report['eligible_query_count']}",
        f"- Excluded: {', '.join(report['excluded_query_ids'])}",
        f"- Failures: {report['retrieval']['failure_count']}",
        f"- Depth-30 fused top 20 reproduced: {report['validation']['fused_top20_matches_depth30']}",
        f"- Depth-30 reranked top 5 reproduced: {report['validation']['reranked_top5_matches_depth30']}",
        "",
        "## Retrieval",
        "",
        "| Recall@5 | Precision@5 | MRR | Recall@20 | Scored |",
        "|---:|---:|---:|---:|---:|",
        "| {r5} | {p5} | {mrr} | {r20} | {n} |".format(
            r5=summary.get("mean_recall@5"),
            p5=summary.get("mean_precision@5"),
            mrr=summary.get("mrr"),
            r20=report["mean_recall@20"],
            n=summary.get("n_scored"),
        ),
        "",
        "Recall@20 is the fused pool of 20 before reranking. Recall@5, Precision@5, and MRR are the reranked top 5.",
        "",
        "## Answer quality",
        "",
        "No answer model was called. Citation correctness, claim groundedness, and abstention are unavailable in this file.",
        "Scripted workflow results are in `e2e_workflow_eval.json` and are not corpus or live-model quality.",
        "",
        "## Per query",
        "",
        "| Query | Recall@5 | Precision@5 | MRR | Recall@20 | Error |",
        "|---|---:|---:|---:|---:|---|",
    ]
    pool = {row["query_id"]: row for row in report["pool_per_query"]}
    for row in report["retrieval"]["per_query"]:
        metrics = row["metrics"]
        lines.append(
            "| {qid} | {r5} | {p5} | {mrr} | {r20} | {error} |".format(
                qid=row["query_id"],
                r5=metrics.get("recall@5"),
                p5=metrics.get("precision@5"),
                mrr=metrics.get("reciprocal_rank"),
                r20=pool[row["query_id"]]["recall@20"],
                error=row["error"] or "",
            )
        )
    lines.extend(
        [
            "",
            "## Reproduction",
            "",
            r"Command: `.\.venv\Scripts\python.exe experiments\evaluation\run_production_baseline.py`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    actual = production_retrieval_kwargs()
    settings = RetrievalSettings()
    dataset = load_json(EVAL_PATH)
    labelled = [row for row in dataset if row.get("relevant_chunk_ids")]
    excluded = [row["query_id"] for row in dataset if not row.get("relevant_chunk_ids")]
    if actual != SELECTED or tuple(excluded) != EXCLUDED or len(labelled) != 28:
        report = {
            "status": "failed",
            "reason": "configuration or dataset split does not match the selected development baseline",
            "retrieval_configuration": actual,
            "excluded_query_ids": excluded,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise SystemExit(1)

    chunks = prepare_chunks(load_catalog(CATALOG_PATH))
    if len(chunks) != 190:
        raise SystemExit(f"Expected 190 chunks, found {len(chunks)}")
    ablation = load_json(ABLATION_PATH)
    saved = next(row for row in ablation["settings"] if row.get("depth") == 30 and "per_query" in row)
    saved_by_id = {row["query_id"]: row for row in saved["per_query"]}

    from embeddings.encoder import EmbeddingModel
    from retrieval.facade import RetrievalFacade
    from retrieval.reranker import ResearchReranker

    encoder = EmbeddingModel(MODEL_NAME)
    if encoder.model_name != settings.embedding_model:
        raise SystemExit(f"Unexpected embedding model {encoder.model_name}")
    encoder._model.to(settings.reranker_device)
    vector = VectorSearch(encoder=encoder)
    vector.add_chunks(chunks)
    keyword = KeywordSearch(chunks)
    reranker = ResearchReranker(model_name=settings.reranker_model, device=settings.reranker_device)
    hybrid = HybridSearch(vector=vector, keyword=keyword, reranker=reranker)
    facade = RetrievalFacade(hybrid=hybrid, reranker=reranker, model_name=settings.embedding_model)
    retriever = facade.as_retriever("hybrid_rrf_rerank", **{k: v for k, v in actual.items() if k != "mode"})
    evaluation = RagEvaluator({"production": retriever}, ks=(5,)).evaluate(dataset, top_k=5)
    redact(evaluation)

    pool_rows = []
    top20_mismatches = []
    top5_mismatches = []
    recalls20 = []
    for row in labelled:
        qid = row["query_id"]
        question = row["question"]
        relevant = list(row["relevant_chunk_ids"])
        dense_hits = hybrid.search_vector(question, top_k=settings.pre_fusion_k)
        bm25_hits = hybrid.search_bm25(question, top_k=settings.pre_fusion_k)
        fused = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            top_k=settings.rerank_pool,
            k0=settings.k0,
            weights=(settings.vector_weight, settings.bm25_weight),
        )
        fused_ids = [item["chunk_id"] for item in fused]
        if fused_ids != list(saved_by_id[qid]["fused_ids"][: settings.rerank_pool]):
            top20_mismatches.append(qid)
        produced = next(item for item in evaluation["per_query"] if item["query_id"] == qid)
        if produced["retrieved_ids"] != list(saved_by_id[qid]["reranked_ids"]):
            top5_mismatches.append(qid)
        recall20 = recall_at_k(fused_ids, relevant, 20) if len(fused_ids) >= 20 else None
        recalls20.append(recall20)
        pool_rows.append(
            {
                "query_id": qid,
                "fused_top20": fused_ids,
                "recall@20": recall20,
                "bm25_count": len(bm25_hits),
                "dense_count": len(dense_hits),
            }
        )
    scored20 = [value for value in recalls20 if value is not None]
    mean20 = sum(scored20) / len(scored20) if len(scored20) == 28 else None
    status = "completed"
    if evaluation["failure_count"] or top20_mismatches or top5_mismatches or mean20 is None:
        status = "failed"
    report = {
        "status": status,
        "measurement": "development_set_production_retrieval_confirmation",
        "held_out": False,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "dataset_sha256": sha256(EVAL_PATH),
        "catalog_sha256": sha256(CATALOG_PATH),
        "dataset_path": "datasets/research/research_eval.json",
        "catalog_path": "datasets/research/chunk_catalog.jsonl",
        "eligible_query_ids": [row["query_id"] for row in labelled],
        "eligible_query_count": len(labelled),
        "excluded_query_ids": list(EXCLUDED),
        "retrieval_configuration": actual,
        "models": {
            "embedding_model": settings.embedding_model,
            "embedding_dimension": 384,
            "similarity": "cosine via dot product of L2-normalized vectors",
            "reranker_model": settings.reranker_model,
            "reranker_device": settings.reranker_device,
        },
        "metric_definitions": {
            "recall@5": "relevant chunks in the reranked top 5 divided by the label count",
            "precision@5": "relevant chunks in the reranked top 5 divided by 5",
            "mrr": "reciprocal rank of the first relevant reranked hit; 0 when none",
            "recall@20": "relevant chunks in the fused top 20 divided by the label count",
            "unavailable": "empty relevant labels are excluded before retrieval and are not zeros",
        },
        "validation": {
            "fused_top20_matches_depth30": not top20_mismatches,
            "reranked_top5_matches_depth30": not top5_mismatches,
            "fused_top20_mismatch_query_ids": top20_mismatches,
            "reranked_top5_mismatch_query_ids": top5_mismatches,
        },
        "mean_recall@20": mean20,
        "recall@20_scored": len(scored20),
        "retrieval": evaluation,
        "pool_per_query": pool_rows,
        "answer_quality": {
            "citation_correctness": None,
            "claim_groundedness": None,
            "abstention_correctness": None,
            "reason": "No answer model was called.",
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(render(report), encoding="utf-8")
    summary = evaluation["summary"]["production"]
    print(
        f"status={status} recall@5={summary.get('mean_recall@5')} "
        f"precision@5={summary.get('mean_precision@5')} mrr={summary.get('mrr')} "
        f"recall@20={mean20} top20_mismatches={len(top20_mismatches)} "
        f"top5_mismatches={len(top5_mismatches)} failures={evaluation['failure_count']}"
    )
    if status != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
