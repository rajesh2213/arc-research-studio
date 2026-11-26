"""Compare RRF k0=60 with k0=10 at pre-fusion depth 30.

BM25 and dense lists are retrieved once. Only the fusion constant changes.
Writes experiments/evaluation/results/rrf_k0_ablation.json and .md.
Does not modify production retrieval, prior results, or datasets.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.retrieval_metrics import precision_at_k, recall_at_k, reciprocal_rank
from retrieval.hybrid_search import HybridSearch, reciprocal_rank_fusion
from retrieval.keyword_search import KeywordSearch
from retrieval.vector_search import MODEL_NAME, VectorSearch

EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CATALOG_PATH = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"
ABLATION_PATH = ROOT / "experiments" / "evaluation" / "results" / "candidate_depth_ablation.json"
OUT_DIR = ROOT / "experiments" / "evaluation" / "results"
JSON_PATH = OUT_DIR / "rrf_k0_ablation.json"
MD_PATH = OUT_DIR / "rrf_k0_ablation.md"

DEPTH = 30
FUSION_TOP_K = 60
RERANK_CAP = 20
FINAL_K = 5
RECALL_CUTOFFS = (20, 30)
K0_VALUES = (60, 10)
VECTOR_WEIGHT = 1.0
BM25_WEIGHT = 1.0
EXPAND = False
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEVICE = "cpu"
EXCLUDED_IDS = ("q017", "q018", "q019", "q031")
DIAGNOSED_LOSSES = (
    {"query_id": "q001", "chunk_id": "lora_2021_chunk_003", "control_fused_rank": 35},
    {"query_id": "q006", "chunk_id": "AdaLoRA_2023_chunk_006", "control_fused_rank": 28},
    {"query_id": "q007", "chunk_id": "DoRA_2024_chunk_008", "control_fused_rank": 28},
    {"query_id": "q012", "chunk_id": "QLoRA_2023_chunk_009", "control_fused_rank": 32},
    {"query_id": "q014", "chunk_id": "AdaLoRA_2023_chunk_003", "control_fused_rank": 30},
    {"query_id": "q028", "chunk_id": "QLoRA_2023_chunk_003", "control_fused_rank": 27},
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_catalog(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def prepare_chunks(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    for row in chunks:
        model_name = row.get("embedding_model") or row.get("model_name")
        if model_name != MODEL_NAME or row.get("embedding") is None:
            cleaned = []
            for item in chunks:
                copy = dict(item)
                copy.pop("embedding", None)
                cleaned.append(copy)
            return cleaned, (
                f"Catalog rows do not carry an embedding for {MODEL_NAME}. "
                "Embeddings are generated in memory."
            )
    return [dict(row) for row in chunks], f"Reused catalog embeddings for {MODEL_NAME}."


def mean(values: list[float | None]) -> tuple[float | None, int, int]:
    scored = [value for value in values if value is not None]
    if not scored:
        return None, 0, len(values)
    return sum(scored) / len(scored), len(scored), len(values) - len(scored)


def first_mismatch(saved: list[str], reproduced: list[str]) -> dict[str, Any] | None:
    limit = max(len(saved), len(reproduced))
    for rank in range(1, limit + 1):
        left = saved[rank - 1] if rank <= len(saved) else None
        right = reproduced[rank - 1] if rank <= len(reproduced) else None
        if left != right:
            return {"rank": rank, "saved": left, "reproduced": right}
    return None


def fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "unavailable"
    return f"{value:.{digits}f}"


def signed(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "unavailable"
    return f"{value:+.{digits}f}"


def delta(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return value - baseline


def relative(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline == 0:
        return None
    return (value - baseline) / baseline


def ids_of(rows: list[dict[str, Any]]) -> list[str]:
    return [row["chunk_id"] for row in rows if row.get("chunk_id")]


def prefix_recall(fused_ids: list[str], relevant: list[str], k: int) -> float | None:
    if len(fused_ids) < k:
        return None
    return recall_at_k(fused_ids, relevant, k)


def recommend(
    reproduced: bool,
    control: dict[str, Any],
    experiment: dict[str, Any],
    query_changes: list[dict[str, Any]],
    losses: list[dict[str, Any]],
) -> str:
    if not reproduced:
        return (
            "Reject k0=10 as a replacement. The k0=60 fused top 20 does not match the saved "
            "depth-30 ablation, so the comparison is not interpreted."
        )
    if control["failure_count"] or experiment["failure_count"]:
        return (
            "Reject k0=10. A query failed during fusion or reranking, and a failed metric "
            "is unavailable."
        )
    if control["n_scored_rerank"] != 28 or experiment["n_scored_rerank"] != 28:
        return "Reject k0=10. Reranked metrics are not available for all 28 labelled questions."
    recall5 = delta(experiment["mean_recall@5"], control["mean_recall@5"])
    precision5 = delta(experiment["mean_precision@5"], control["mean_precision@5"])
    mrr = delta(experiment["mrr"], control["mrr"])
    recall20 = delta(experiment["mean_recall@20"], control["mean_recall@20"])
    regressed = [row["query_id"] for row in query_changes if row["recall@5_delta"] is not None and row["recall@5_delta"] < -1e-12]
    improved = [row["query_id"] for row in query_changes if row["recall@5_delta"] is not None and row["recall@5_delta"] > 1e-12]
    entered = sum(1 for row in losses if row["entered_fused_top20"])
    if (
        recall5 is not None
        and recall5 > 1e-12
        and precision5 is not None
        and precision5 >= -1e-12
        and mrr is not None
        and mrr >= -1e-12
        and not regressed
    ):
        return (
            f"Retain k0=10 for a later default change. Reranked Recall@5 changes by {recall5:+.4f}, "
            f"Precision@5 by {precision5:+.4f}, and MRR by {mrr:+.4f}. No labelled question loses "
            f"Recall@5. {entered} of the 6 diagnosed single-list losses enter the fused top 20. "
            "This run does not change the production default."
        )
    parts = [
        "Reject k0=10 as a replacement for k0=60.",
        f"Reranked Recall@5 changes by {signed(recall5)}, Precision@5 by {signed(precision5)}, "
        f"MRR by {signed(mrr)}, and fused Recall@20 by {signed(recall20)}.",
        f"Recall@5 rises on {len(improved)} questions and falls on {len(regressed)}.",
        f"{entered} of the 6 diagnosed single-list losses enter the fused top 20.",
        "This run does not change the production default.",
    ]
    return " ".join(parts)


def render(report: dict[str, Any]) -> str:
    control = report["settings"][0]
    experiment = report["settings"][1]
    versus = report["versus_control"]
    lines = [
        "# RRF k0 ablation at candidate depth 30",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Embedding model: `{report['models']['embedding_model']}`",
        f"- Embedding dimension: {report['models']['embedding_dimension']}",
        f"- Encoder device: `{report['models']['encoder_device']}`",
        f"- Similarity: {report['models']['similarity']}",
        f"- Reranker: `{report['models']['reranker_model']}` on `{report['models']['reranker_device']}`",
        f"- Candidate depth: {DEPTH} from BM25 and {DEPTH} from dense retrieval",
        f"- Fusion weights: dense {VECTOR_WEIGHT}, BM25 {BM25_WEIGHT}. Query expansion: {EXPAND}",
        f"- Reranker input: fused top {RERANK_CAP}. Final cutoff: {FINAL_K}",
        "- Excluded before retrieval: q017, q018, q019, q031.",
        "",
        "## Validation",
        "",
        f"- Eligible questions: {report['validation']['n_eligible']}",
        f"- Catalog chunks: {report['validation']['n_chunks']}",
        f"- k0=60 fused top 20 matches the saved depth-30 ablation: {report['validation']['control_matches_saved_depth30']}",
        f"- Mismatches: {len(report['validation']['control_mismatches'])}",
        f"- Diagnosed loss ranks reproduced at k0=60: {report['validation']['diagnosed_ranks_match']}",
        f"- Fused candidate sets are identical across k0: {report['validation']['fused_sets_identical']}",
        f"- Duplicate fused chunk IDs: {report['validation']['duplicate_lists']}",
        f"- Retrieval, fusion, or rerank failures: {report['validation']['failure_count']}",
        "",
    ]
    if report["validation"]["control_mismatches"]:
        lines.append("The control ranking disagrees with the saved depth-30 fused top 20. The k0=10 numbers below are recorded and are not interpreted as an improvement.")
        lines.append("")
        for row in report["validation"]["control_mismatches"]:
            lines.append(
                f"- {row['query_id']}: rank {row['rank']}, saved `{row['saved']}`, reproduced `{row['reproduced']}`"
            )
        lines.append("")
    lines.extend(
        [
            "Recall@K is the mean over questions whose fused list contains at least K chunks. A shorter list is unscored at that cutoff. A failed reranking leaves Recall@5, Precision@5, and MRR unavailable for that question.",
            "",
            "## Comparison",
            "",
            "| Setting | Recall@20 | Recall@30 | Reranked Recall@5 | Precision@5 | MRR | Relevant in fused top 20 | Scored | Failures | Fusion and rerank s |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["settings"]:
        lines.append(
            "| k0={k0} | {r20} | {r30} | {r5} | {p5} | {mrr} | {relevant} | {scored} | {failures} | {runtime} |".format(
                k0=row["k0"],
                r20=fmt(row["mean_recall@20"]),
                r30=fmt(row["mean_recall@30"]),
                r5=fmt(row["mean_recall@5"]),
                p5=fmt(row["mean_precision@5"]),
                mrr=fmt(row["mrr"]),
                relevant=row["relevant_in_fused_top20"],
                scored=row["n_scored_rerank"],
                failures=row["failure_count"],
                runtime=fmt(row["fusion_rerank_seconds"], 2),
            )
        )
    lines.extend(
        [
            "",
            f"BM25 and dense retrieval ran once in {report['shared_retrieval_seconds']:.2f}s. Both settings use those lists.",
            "Table values are rounded to 4 decimal places, and runtime to 2. Full precision is in the JSON report.",
            "",
            "## Change versus k0=60",
            "",
            "| Metric | Absolute | Relative |",
            "|---|---:|---:|",
            f"| Recall@20 | {signed(versus['recall@20'])} | {signed(versus['recall@20_relative'])} |",
            f"| Recall@30 | {signed(versus['recall@30'])} | {signed(versus['recall@30_relative'])} |",
            f"| Reranked Recall@5 | {signed(versus['recall@5'])} | {signed(versus['recall@5_relative'])} |",
            f"| Reranked Precision@5 | {signed(versus['precision@5'])} | {signed(versus['precision@5_relative'])} |",
            f"| Reranked MRR | {signed(versus['mrr'])} | {signed(versus['mrr_relative'])} |",
            f"| Relevant chunks in fused top 20 | {signed(versus['relevant_in_fused_top20'], 0)} | {signed(versus['relevant_in_fused_top20_relative'])} |",
            "",
            "## Diagnosed single-list losses",
            "",
            "These six chunks were inside an individual top 20 and outside the fused top 20 at k0=60. Individual ranks come from the shared depth-30 lists.",
            "",
            "| Query | Chunk | BM25 rank | Dense rank | Fused rank k0=60 | Fused rank k0=10 | Enters fused top 20 | Reranked rank k0=10 |",
            "|---|---|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in report["diagnosed_losses"]:
        lines.append(
            "| {qid} | `{chunk}` | {bm25} | {dense} | {r60} | {r10} | {entered} | {rerank} |".format(
                qid=row["query_id"],
                chunk=row["chunk_id"],
                bm25=row["bm25_rank"] if row["bm25_rank"] is not None else "absent",
                dense=row["dense_rank"] if row["dense_rank"] is not None else "absent",
                r60=row["fused_rank_k0_60"] if row["fused_rank_k0_60"] is not None else "absent",
                r10=row["fused_rank_k0_10"] if row["fused_rank_k0_10"] is not None else "absent",
                entered="yes" if row["entered_fused_top20"] else "no",
                rerank=row["reranked_rank_k0_10"] if row["reranked_rank_k0_10"] is not None else "absent",
            )
        )
    recovered = report["recovered_relevant"]
    lines.extend(
        [
            "",
            f"Relevant chunks in the fused top 20: {recovered['k0_60']} at k0=60 and {recovered['k0_10']} at k0=10.",
            f"Relevant chunks that enter the fused top 20 at k0=10: {len(recovered['entered'])}.",
            f"Relevant chunks that leave the fused top 20 at k0=10: {len(recovered['left'])}.",
            "",
        ]
    )
    if recovered["entered"]:
        lines.append("Entered:")
        lines.append("")
        for row in recovered["entered"]:
            lines.append(f"- {row['query_id']} `{row['chunk_id']}`")
        lines.append("")
    if recovered["left"]:
        lines.append("Left:")
        lines.append("")
        for row in recovered["left"]:
            lines.append(f"- {row['query_id']} `{row['chunk_id']}`")
        lines.append("")
    lines.extend(
        [
            "## Per-query outcome",
            "",
            f"- Higher reranked Recall@5: {', '.join(report['query_outcome']['recall@5_up']) or 'none'}",
            f"- Lower reranked Recall@5: {', '.join(report['query_outcome']['recall@5_down']) or 'none'}",
            f"- Higher Precision@5: {', '.join(report['query_outcome']['precision@5_up']) or 'none'}",
            f"- Lower Precision@5: {', '.join(report['query_outcome']['precision@5_down']) or 'none'}",
            f"- Higher MRR: {', '.join(report['query_outcome']['mrr_up']) or 'none'}",
            f"- Lower MRR: {', '.join(report['query_outcome']['mrr_down']) or 'none'}",
            f"- Higher fused Recall@20: {', '.join(report['query_outcome']['recall@20_up']) or 'none'}",
            f"- Lower fused Recall@20: {', '.join(report['query_outcome']['recall@20_down']) or 'none'}",
            "",
            "| Query | Recall@20 k0=60 | Recall@20 k0=10 | Recall@30 k0=60 | Recall@30 k0=10 | Recall@5 k0=60 | Recall@5 k0=10 | Precision@5 k0=60 | Precision@5 k0=10 | MRR k0=60 | MRR k0=10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["query_changes"]:
        lines.append(
            "| {qid} | {r20a} | {r20b} | {r30a} | {r30b} | {r5a} | {r5b} | {p5a} | {p5b} | {mrra} | {mrrb} |".format(
                qid=row["query_id"],
                r20a=fmt(row["recall@20_k0_60"]),
                r20b=fmt(row["recall@20_k0_10"]),
                r30a=fmt(row["recall@30_k0_60"]),
                r30b=fmt(row["recall@30_k0_10"]),
                r5a=fmt(row["recall@5_k0_60"]),
                r5b=fmt(row["recall@5_k0_10"]),
                p5a=fmt(row["precision@5_k0_60"]),
                p5b=fmt(row["precision@5_k0_10"]),
                mrra=fmt(row["mrr_k0_60"]),
                mrrb=fmt(row["mrr_k0_10"]),
            )
        )
    lines.extend(["", "## Retrieved ids", ""])
    by_k0 = {row["k0"]: row for row in report["settings"]}
    queries_60 = {row["query_id"]: row for row in by_k0[60]["per_query"]}
    queries_10 = {row["query_id"]: row for row in by_k0[10]["per_query"]}
    for qid in report["validation"]["eligible_query_ids"]:
        left = queries_60[qid]
        right = queries_10[qid]
        lines.append(f"### {qid}")
        lines.append("")
        if left["error"] or right["error"]:
            lines.append(f"- k0=60 error: {left['error'] or 'none'}")
            lines.append(f"- k0=10 error: {right['error'] or 'none'}")
        lines.append("- k0=60 fused top 20: " + ", ".join(f"`{cid}`" for cid in left["fused_ids"][:RERANK_CAP]))
        lines.append("- k0=60 reranked top 5: " + ", ".join(f"`{cid}`" for cid in left["reranked_ids"]))
        lines.append("- k0=10 fused top 20: " + ", ".join(f"`{cid}`" for cid in right["fused_ids"][:RERANK_CAP]))
        lines.append("- k0=10 reranked top 5: " + ", ".join(f"`{cid}`" for cid in right["reranked_ids"]))
        lines.append("")
    lines.extend(
        [
            "## Recommendation",
            "",
            report["recommendation"],
            "",
            "## Limitations",
            "",
            "- The saved depth-30 file stores fused ids. This run checks the fused top 20 against that file and retrieves BM25 and dense ranks from the same index configuration.",
            "- k0 changes fused order. With fusion returning up to 60 ids and at most 60 unique inputs, the full fused set can stay the same while Recall@20 and Recall@30 change.",
            "- The reranker sees only the fused top 20. A diagnosed loss that remains below rank 20 is not passed to the reranker.",
            "- A higher score for a rank-1 single-list chunk is a formula consequence. It is not by itself a retrieval improvement.",
            "- No candidate depth, fusion weight, embedding model, reranker, query text, corpus, or label was changed. Production defaults stay at k0=60.",
            "",
            "## Reproducibility",
            "",
            f"- Python: {report['python']}",
            f"- Platform: {report['platform']}",
            "- Command: `.\\.venv\\Scripts\\python.exe experiments\\evaluation\\ablate_rrf_k0.py`",
            "",
        ]
    )
    return "\n".join(lines)


def saved_depth30_top20(ablation: dict[str, Any]) -> dict[str, list[str]]:
    setting = next(
        row
        for row in ablation["settings"]
        if row.get("depth") == DEPTH and "per_query" in row
    )
    return {
        row["query_id"]: list(row["fused_ids"][:RERANK_CAP])
        for row in setting["per_query"]
    }


def evaluate_setting(
    k0: int,
    labelled: list[dict[str, Any]],
    retrieved: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    started = time.perf_counter()
    per_query: list[dict[str, Any]] = []
    recalls = {cutoff: [] for cutoff in RECALL_CUTOFFS}
    recalls5: list[float | None] = []
    precisions: list[float | None] = []
    reciprocal: list[float | None] = []
    failures = 0
    relevant_in_top20 = 0
    for row in labelled:
        qid = row["query_id"]
        relevant = list(row["relevant_chunk_ids"])
        source = retrieved[qid]
        error = source["error"]
        fused: list[dict[str, Any]] = []
        reranked: list[dict[str, Any]] = []
        if error is None:
            try:
                fused = reciprocal_rank_fusion(
                    [source["dense_hits"], source["bm25_hits"]],
                    top_k=FUSION_TOP_K,
                    k0=k0,
                    weights=(VECTOR_WEIGHT, BM25_WEIGHT),
                )
                fused_ids_check = ids_of(fused)
                if len(fused_ids_check) != len(set(fused_ids_check)):
                    raise ValueError("fused list contains a duplicate chunk_id")
                reranked = source["reranker"].rerank(
                    row["question"],
                    fused[:RERANK_CAP],
                    top_k=FINAL_K,
                )
                rerank_ids_check = ids_of(reranked)
                if len(rerank_ids_check) != len(set(rerank_ids_check)):
                    raise ValueError("reranked list contains a duplicate chunk_id")
                if source["reranker"].model_name != RERANKER_MODEL:
                    raise RuntimeError(f"Unexpected reranker model {source['reranker'].model_name}")
            except Exception as exc:  # noqa: BLE001 - record the failure and keep the other questions
                error = f"{type(exc).__name__}: {exc}"
                fused = []
                reranked = []
        if error:
            failures += 1
        fused_ids = ids_of(fused)
        top5_ids = ids_of(reranked) if error is None else []
        relevant_set = set(relevant)
        in_top20 = [cid for cid in fused_ids[:RERANK_CAP] if cid in relevant_set]
        relevant_in_top20 += len(in_top20)
        recall_values = {
            cutoff: prefix_recall(fused_ids, relevant, cutoff) if error is None else None
            for cutoff in RECALL_CUTOFFS
        }
        if error:
            recall5 = precision = rr = None
        else:
            recall5 = recall_at_k(top5_ids, relevant, FINAL_K)
            precision = precision_at_k(top5_ids, relevant, FINAL_K)
            rr = reciprocal_rank(top5_ids, relevant)
        for cutoff in RECALL_CUTOFFS:
            recalls[cutoff].append(recall_values[cutoff])
        recalls5.append(recall5)
        precisions.append(precision)
        reciprocal.append(rr)
        per_query.append(
            {
                "query_id": qid,
                "error": error,
                "bm25_count": source["bm25_count"],
                "dense_count": source["dense_count"],
                "fused_count": len(fused_ids),
                "fused_ids": fused_ids,
                "reranked_ids": top5_ids,
                "relevant_in_fused_top20": in_top20,
                "relevant_in_top5": [cid for cid in top5_ids if cid in relevant_set],
                "recall@20": recall_values[20],
                "recall@30": recall_values[30],
                "recall@5": recall5,
                "precision@5": precision,
                "reciprocal_rank": rr,
            }
        )
    mean20, n20, miss20 = mean(recalls[20])
    mean30, n30, miss30 = mean(recalls[30])
    mean5, n5, _ = mean(recalls5)
    mean_p, _, _ = mean(precisions)
    mean_rr, _, _ = mean(reciprocal)
    if n5 != len(labelled):
        mean5 = mean_p = mean_rr = None
    if n20 != len(labelled):
        mean20 = None
    if n30 != len(labelled):
        mean30 = None
    return {
        "k0": k0,
        "fusion_rerank_seconds": time.perf_counter() - started,
        "failure_count": failures,
        "n_scored_rerank": n5,
        "mean_recall@20": mean20,
        "recall@20_scored": n20,
        "recall@20_unscored": miss20,
        "mean_recall@30": mean30,
        "recall@30_scored": n30,
        "recall@30_unscored": miss30,
        "mean_recall@5": mean5,
        "mean_precision@5": mean_p,
        "mrr": mean_rr,
        "relevant_in_fused_top20": relevant_in_top20,
        "per_query": per_query,
    }


def main() -> None:
    dataset = load_json(EVAL_PATH)
    chunks = load_catalog(CATALOG_PATH)
    ablation = load_json(ABLATION_PATH)
    prepared, embedding_note = prepare_chunks(chunks)
    labelled = [row for row in dataset if row.get("relevant_chunk_ids")]
    excluded = [row["query_id"] for row in dataset if not row.get("relevant_chunk_ids")]
    if tuple(excluded) != EXCLUDED_IDS:
        raise SystemExit(f"Unexpected excluded queries: {excluded}")
    if len(labelled) != 28 or len(chunks) != 190:
        raise SystemExit(f"Expected 28 labelled queries and 190 chunks, found {len(labelled)} and {len(chunks)}")
    catalog_ids = {row["chunk_id"] for row in chunks}
    missing_labels = [
        {"query_id": row["query_id"], "chunk_id": chunk_id}
        for row in labelled
        for chunk_id in row["relevant_chunk_ids"]
        if chunk_id not in catalog_ids
    ]
    if missing_labels:
        raise SystemExit(f"Relevant chunk IDs missing from the catalog: {missing_labels}")
    saved_top20 = saved_depth30_top20(ablation)
    eligible_ids = [row["query_id"] for row in labelled]
    if set(saved_top20) != set(eligible_ids):
        raise SystemExit("Saved depth-30 fused lists do not cover the 28 labelled questions")

    from embeddings.encoder import EmbeddingModel
    from retrieval.reranker import ResearchReranker

    encoder = EmbeddingModel(MODEL_NAME)
    if encoder.model_name != MODEL_NAME:
        raise SystemExit(f"Unexpected embedding model {encoder.model_name}")
    encoder._model.to(DEVICE)
    vector = VectorSearch(encoder=encoder)
    vector.add_chunks(prepared)
    if vector.embeddings is None or int(vector.embeddings.shape[1]) != 384 or vector.embeddings.shape[0] != 190:
        raise SystemExit("Dense index does not match the 190 by 384 comparison index")
    keyword = KeywordSearch(prepared)
    hybrid = HybridSearch(vector=vector, keyword=keyword)
    reranker = ResearchReranker(model_name=RERANKER_MODEL, device=DEVICE)
    if reranker.model_name != RERANKER_MODEL:
        raise SystemExit(f"Unexpected reranker model {reranker.model_name}")

    retrieval_started = time.perf_counter()
    retrieved: dict[str, dict[str, Any]] = {}
    retrieval_failures = 0
    for row in labelled:
        error = None
        dense_hits: list[dict[str, Any]] = []
        bm25_hits: list[dict[str, Any]] = []
        try:
            dense_hits = hybrid.search_vector(row["question"], top_k=DEPTH)
            bm25_hits = hybrid.search_bm25(row["question"], top_k=DEPTH)
        except Exception as exc:  # noqa: BLE001 - record the failure and keep the other questions
            error = f"{type(exc).__name__}: {exc}"
            retrieval_failures += 1
        retrieved[row["query_id"]] = {
            "dense_hits": dense_hits,
            "bm25_hits": bm25_hits,
            "bm25_count": len(bm25_hits),
            "dense_count": len(dense_hits),
            "error": error,
            "reranker": reranker,
        }
    shared_retrieval_seconds = time.perf_counter() - retrieval_started

    settings = [evaluate_setting(k0, labelled, retrieved) for k0 in K0_VALUES]
    by_k0 = {row["k0"]: row for row in settings}
    control = by_k0[60]
    experiment = by_k0[10]
    mismatches = []
    duplicate_lists = []
    sets_identical = True
    compared = 0
    for row in labelled:
        qid = row["query_id"]
        left = next(item for item in control["per_query"] if item["query_id"] == qid)
        right = next(item for item in experiment["per_query"] if item["query_id"] == qid)
        if left["error"] is None:
            compared += 1
            mismatch = first_mismatch(saved_top20[qid], left["fused_ids"][:RERANK_CAP])
            if mismatch:
                mismatches.append({"query_id": qid, **mismatch})
            if len(left["fused_ids"]) != len(set(left["fused_ids"])):
                duplicate_lists.append(f"k0=60 {qid}")
        if right["error"] is None and len(right["fused_ids"]) != len(set(right["fused_ids"])):
            duplicate_lists.append(f"k0=10 {qid}")
        if set(left["fused_ids"]) != set(right["fused_ids"]):
            sets_identical = False

    control_by_query = {row["query_id"]: row for row in control["per_query"]}
    experiment_by_query = {row["query_id"]: row for row in experiment["per_query"]}
    diagnosed_rows = []
    diagnosed_match = True
    for item in DIAGNOSED_LOSSES:
        qid = item["query_id"]
        chunk_id = item["chunk_id"]
        source = retrieved[qid]
        bm25_rank = next(
            (rank for rank, hit in enumerate(source["bm25_hits"], start=1) if hit.get("chunk_id") == chunk_id),
            None,
        )
        dense_rank = next(
            (rank for rank, hit in enumerate(source["dense_hits"], start=1) if hit.get("chunk_id") == chunk_id),
            None,
        )
        fused60 = control_by_query[qid]["fused_ids"]
        fused10 = experiment_by_query[qid]["fused_ids"]
        rank60 = fused60.index(chunk_id) + 1 if chunk_id in fused60 else None
        rank10 = fused10.index(chunk_id) + 1 if chunk_id in fused10 else None
        reranked10 = experiment_by_query[qid]["reranked_ids"]
        rerank_rank = reranked10.index(chunk_id) + 1 if chunk_id in reranked10 else None
        if rank60 != item["control_fused_rank"]:
            diagnosed_match = False
        diagnosed_rows.append(
            {
                "query_id": qid,
                "chunk_id": chunk_id,
                "bm25_rank": bm25_rank,
                "dense_rank": dense_rank,
                "expected_fused_rank_k0_60": item["control_fused_rank"],
                "fused_rank_k0_60": rank60,
                "fused_rank_k0_10": rank10,
                "in_fused_top20_k0_60": rank60 is not None and rank60 <= RERANK_CAP,
                "in_fused_top20_k0_10": rank10 is not None and rank10 <= RERANK_CAP,
                "entered_fused_top20": (rank60 is None or rank60 > RERANK_CAP) and rank10 is not None and rank10 <= RERANK_CAP,
                "reranked_rank_k0_10": rerank_rank,
            }
        )

    entered = []
    left = []
    query_changes = []
    for row in labelled:
        qid = row["query_id"]
        before = set(control_by_query[qid]["relevant_in_fused_top20"])
        after = set(experiment_by_query[qid]["relevant_in_fused_top20"])
        for chunk_id in sorted(after - before):
            entered.append({"query_id": qid, "chunk_id": chunk_id})
        for chunk_id in sorted(before - after):
            left.append({"query_id": qid, "chunk_id": chunk_id})
        query_changes.append(
            {
                "query_id": qid,
                "recall@20_k0_60": control_by_query[qid]["recall@20"],
                "recall@20_k0_10": experiment_by_query[qid]["recall@20"],
                "recall@30_k0_60": control_by_query[qid]["recall@30"],
                "recall@30_k0_10": experiment_by_query[qid]["recall@30"],
                "recall@5_k0_60": control_by_query[qid]["recall@5"],
                "recall@5_k0_10": experiment_by_query[qid]["recall@5"],
                "precision@5_k0_60": control_by_query[qid]["precision@5"],
                "precision@5_k0_10": experiment_by_query[qid]["precision@5"],
                "mrr_k0_60": control_by_query[qid]["reciprocal_rank"],
                "mrr_k0_10": experiment_by_query[qid]["reciprocal_rank"],
                "recall@5_delta": delta(experiment_by_query[qid]["recall@5"], control_by_query[qid]["recall@5"]),
                "precision@5_delta": delta(experiment_by_query[qid]["precision@5"], control_by_query[qid]["precision@5"]),
                "mrr_delta": delta(experiment_by_query[qid]["reciprocal_rank"], control_by_query[qid]["reciprocal_rank"]),
                "recall@20_delta": delta(experiment_by_query[qid]["recall@20"], control_by_query[qid]["recall@20"]),
                "reranked_ids_k0_60": control_by_query[qid]["reranked_ids"],
                "reranked_ids_k0_10": experiment_by_query[qid]["reranked_ids"],
            }
        )

    def direction(key: str) -> dict[str, list[str]]:
        up = [row["query_id"] for row in query_changes if row[key] is not None and row[key] > 1e-12]
        down = [row["query_id"] for row in query_changes if row[key] is not None and row[key] < -1e-12]
        return {"up": up, "down": down}

    recall5_dir = direction("recall@5_delta")
    precision_dir = direction("precision@5_delta")
    mrr_dir = direction("mrr_delta")
    recall20_dir = direction("recall@20_delta")
    versus = {
        "recall@20": delta(experiment["mean_recall@20"], control["mean_recall@20"]),
        "recall@20_relative": relative(experiment["mean_recall@20"], control["mean_recall@20"]),
        "recall@30": delta(experiment["mean_recall@30"], control["mean_recall@30"]),
        "recall@30_relative": relative(experiment["mean_recall@30"], control["mean_recall@30"]),
        "recall@5": delta(experiment["mean_recall@5"], control["mean_recall@5"]),
        "recall@5_relative": relative(experiment["mean_recall@5"], control["mean_recall@5"]),
        "precision@5": delta(experiment["mean_precision@5"], control["mean_precision@5"]),
        "precision@5_relative": relative(experiment["mean_precision@5"], control["mean_precision@5"]),
        "mrr": delta(experiment["mrr"], control["mrr"]),
        "mrr_relative": relative(experiment["mrr"], control["mrr"]),
        "relevant_in_fused_top20": experiment["relevant_in_fused_top20"] - control["relevant_in_fused_top20"],
        "relevant_in_fused_top20_relative": relative(
            float(experiment["relevant_in_fused_top20"]),
            float(control["relevant_in_fused_top20"]),
        ),
    }
    reproduced = compared == len(labelled) and not mismatches
    failure_count = control["failure_count"] + experiment["failure_count"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "models": {
            "embedding_model": MODEL_NAME,
            "embedding_dimension": 384,
            "encoder_device": DEVICE,
            "similarity": "cosine via dot product of L2-normalized vectors",
            "embedding_note": embedding_note,
            "reranker_model": RERANKER_MODEL,
            "reranker_device": DEVICE,
        },
        "configuration": {
            "depth": DEPTH,
            "fusion_top_k": FUSION_TOP_K,
            "rerank_cap": RERANK_CAP,
            "final_k": FINAL_K,
            "vector_weight": VECTOR_WEIGHT,
            "bm25_weight": BM25_WEIGHT,
            "expand": EXPAND,
            "k0_values": list(K0_VALUES),
            "rrf_formula": "score += weight / (k0 + rank), rank starts at 1; lists ordered dense then BM25",
        },
        "shared_retrieval_seconds": shared_retrieval_seconds,
        "validation": {
            "n_eligible": len(labelled),
            "n_chunks": len(chunks),
            "eligible_query_ids": eligible_ids,
            "excluded_query_ids": list(EXCLUDED_IDS),
            "control_matches_saved_depth30": reproduced and not mismatches,
            "control_mismatches": mismatches,
            "diagnosed_ranks_match": diagnosed_match,
            "fused_sets_identical": sets_identical,
            "duplicate_lists": duplicate_lists,
            "failure_count": failure_count,
        },
        "settings": settings,
        "versus_control": versus,
        "diagnosed_losses": diagnosed_rows,
        "recovered_relevant": {
            "k0_60": control["relevant_in_fused_top20"],
            "k0_10": experiment["relevant_in_fused_top20"],
            "entered": entered,
            "left": left,
        },
        "query_changes": query_changes,
        "query_outcome": {
            "recall@5_up": recall5_dir["up"],
            "recall@5_down": recall5_dir["down"],
            "precision@5_up": precision_dir["up"],
            "precision@5_down": precision_dir["down"],
            "mrr_up": mrr_dir["up"],
            "mrr_down": mrr_dir["down"],
            "recall@20_up": recall20_dir["up"],
            "recall@20_down": recall20_dir["down"],
        },
        "recommendation": "",
    }
    report["recommendation"] = recommend(
        reproduced and not mismatches,
        control,
        experiment,
        query_changes,
        diagnosed_rows,
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    MD_PATH.write_text(render(report), encoding="utf-8")
    print(
        f"control_match={report['validation']['control_matches_saved_depth30']} "
        f"recall@20 {control['mean_recall@20']} -> {experiment['mean_recall@20']} "
        f"recall@5 {control['mean_recall@5']} -> {experiment['mean_recall@5']} "
        f"precision@5 {control['mean_precision@5']} -> {experiment['mean_precision@5']} "
        f"mrr {control['mrr']} -> {experiment['mrr']} "
        f"relevant_top20 {control['relevant_in_fused_top20']} -> {experiment['relevant_in_fused_top20']} "
        f"entered_losses={sum(1 for row in diagnosed_rows if row['entered_fused_top20'])} "
        f"failures={failure_count}"
    )
    if mismatches or not diagnosed_match:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
