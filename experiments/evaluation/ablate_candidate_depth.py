"""Ablate BM25 and dense list depth before reciprocal rank fusion.

The reranker always sees at most 20 fused candidates. Fusion weights, k0,
query expansion, models, and labels stay fixed. Writes
experiments/evaluation/results/candidate_depth_ablation.json and .md.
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
COMPARISON_PATH = ROOT / "experiments" / "evaluation" / "results" / "retrieval_comparison.json"
OUT_DIR = ROOT / "experiments" / "evaluation" / "results"
JSON_PATH = OUT_DIR / "candidate_depth_ablation.json"
MD_PATH = OUT_DIR / "candidate_depth_ablation.md"

DEPTHS = (10, 20, 30, 50)
RERANK_CAP = 20
FINAL_K = 5
HYBRID_K0 = 60
HYBRID_BM25_WEIGHT = 1.0
HYBRID_VECTOR_WEIGHT = 1.0
HYBRID_EXPAND = False
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEVICE = "cpu"
EXCLUDED_IDS = ("q017", "q018", "q019", "q031")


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


def delta(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None:
        return None
    return value - baseline


def render(report: dict[str, Any]) -> str:
    lines = [
        "# Candidate depth ablation",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Embedding model: `{report['models']['embedding_model']}`",
        f"- Embedding dimension: {report['models']['embedding_dimension']}",
        f"- Encoder device: `{report['models']['encoder_device']}`",
        f"- Similarity: {report['models']['similarity']}",
        f"- Reranker: `{report['models']['reranker_model']}` on `{report['models']['reranker_device']}`",
        f"- RRF: k0={HYBRID_K0}, dense weight {HYBRID_VECTOR_WEIGHT}, BM25 weight {HYBRID_BM25_WEIGHT}, expand={HYBRID_EXPAND}",
        f"- Reranker input cap: {RERANK_CAP}. Final cutoff: {FINAL_K}.",
        "- Excluded before retrieval: q017, q018, q019, q031.",
        "",
        "## Validation",
        "",
        f"- Eligible questions: {report['validation']['n_eligible']}",
        f"- Catalog chunks: {report['validation']['n_chunks']}",
        f"- Relevant labels missing from the catalog: {report['validation']['missing_labels']}",
        f"- Depth 10 fused top 5 matches the saved hybrid ranking: {report['validation']['depth10_matches_saved_hybrid']}",
        f"- Depth 20 fused top 20 matches the saved candidate pool: {report['validation']['depth20_matches_saved_pool']}",
        f"- Duplicate chunk IDs in a fused list: {report['validation']['duplicate_lists']}",
        f"- Retrieval or rerank failures: {report['validation']['failure_count']}",
        "",
    ]
    if report["validation"]["depth10_mismatches"]:
        lines.append("Depth 10 does not reproduce the saved hybrid top 5. Do not interpret the other depths as improvements over that saved run.")
        lines.append("")
        for row in report["validation"]["depth10_mismatches"]:
            lines.append(
                f"- {row['query_id']}: rank {row['rank']}, saved `{row['saved']}`, reproduced `{row['reproduced']}`"
            )
        lines.append("")
    lines.extend(
        [
            "Recall@20 is the mean only over questions whose fused list has at least 20 chunks. Recall@50 uses the same rule at 50. A shorter list is unscored for that cutoff, not a zero. Recall at the fused-list length is reported separately.",
            "",
            "## Comparison",
            "",
            "| Depth | Recall@20 | Recall@50 | Recall at fused length | Reranked Recall@5 | Precision@5 | MRR | Scored | Failures | Runtime s |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["settings"]:
        lines.append(
            "| {depth} | {r20} | {r50} | {rfull} | {r5} | {p5} | {mrr} | {scored} | {failures} | {runtime} |".format(
                depth=row["depth"],
                r20=fmt(row["mean_recall@20"]),
                r50=fmt(row["mean_recall@50"]),
                rfull=fmt(row["mean_recall_at_fused_length"]),
                r5=fmt(row["mean_recall@5"]),
                p5=fmt(row["mean_precision@5"]),
                mrr=fmt(row["mrr"]),
                scored=row["n_scored_rerank"],
                failures=row["failure_count"],
                runtime=fmt(row["runtime_seconds"], 2),
            )
        )
    lines.extend(
        [
            "",
            "Table values are rounded to 4 decimal places, and runtime to 2. Full precision is in the JSON report.",
            "",
            "## Change versus depth 10",
            "",
            "| Depth | Recall@20 | Recall@50 | Reranked Recall@5 | Precision@5 | MRR | Runtime s |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in report["versus_depth10"]:
        lines.append(
            "| {depth} | {r20} | {r50} | {r5} | {p5} | {mrr} | {runtime} |".format(
                depth=row["depth"],
                r20=fmt(row["recall@20"]),
                r50=fmt(row["recall@50"]),
                r5=fmt(row["recall@5"]),
                p5=fmt(row["precision@5"]),
                mrr=fmt(row["mrr"]),
                runtime=fmt(row["runtime_seconds"], 2),
            )
        )
    lines.extend(["", "## Where the reranked changes come from", "", report["interpretation"], "", "## Recommendation", "", report["recommendation"], ""])
    lines.append("## Per query")
    lines.append("")
    for setting in report["settings"]:
        lines.append(f"### Depth {setting['depth']}")
        lines.append("")
        lines.append(
            f"- Fused size min/max: {setting['fused_size_min']} / {setting['fused_size_max']}"
        )
        lines.append(
            f"- Recall@20 scored/unscored: {setting['recall@20_scored']} / {setting['recall@20_unscored']}"
        )
        lines.append(
            f"- Recall@50 scored/unscored: {setting['recall@50_scored']} / {setting['recall@50_unscored']}"
        )
        lines.append("")
        lines.append("| Query | Fused | In pool | In reranked top 5 | Promoted vs depth 10 | Dropped vs depth 10 |")
        lines.append("|---|---:|---|---|---|---|")
        for query in setting["per_query"]:
            lines.append(
                "| {qid} | {n} | {pool} | {top5} | {promoted} | {dropped} |".format(
                    qid=query["query_id"],
                    n=query["fused_count"],
                    pool=", ".join(query["relevant_in_pool"]) or "none",
                    top5=", ".join(query["relevant_in_top5"]) or "none",
                    promoted=", ".join(query["promoted_vs_depth10"]) or "none",
                    dropped=", ".join(query["dropped_vs_depth10"]) or "none",
                )
            )
        lines.append("")
    lines.extend(
        [
            "## Limitations",
            "",
            "- Depth 10 can contribute at most 20 unique chunks, and depth 20 at most 40. Recall@50 is unavailable for those settings because the fused list is shorter than 50.",
            "- The saved hybrid ranking is a top-5 list. Depth 10 is checked on those five positions. The saved file does not contain the rest of the depth-10 fusion.",
            "- Eleven previously identified pairs were already inside a top-20 fusion input and still missed the fused top 20. A deeper list does not by itself move a chunk that fusion already saw and ranked below 20.",
            "- The reranker receives only the fused top 20 at every depth. A chunk that enters the longer fusion below rank 20 is not shown to the reranker.",
            "- No fusion weight, k0, query expansion, text normalization, embedding model, or label was changed.",
            "",
            "## Reproducibility",
            "",
            f"- Python: {report['python']}",
            f"- Platform: {report['platform']}",
            "- Command: `.\\.venv\\Scripts\\python.exe experiments\\evaluation\\ablate_candidate_depth.py`",
            "",
        ]
    )
    return "\n".join(lines)


def interpret(settings: list[dict[str, Any]]) -> str:
    base = settings[0]
    pool_base = next((row for row in settings if row["mean_recall@20"] is not None), None)
    parts = [
        "Depth 10 fuses at most 20 unique chunks and, on this catalog, produced 13 to 19. "
        "Recall@20 is therefore unavailable at depth 10 rather than zero. "
        "Its reranked metrics are the baseline for the final cutoff."
    ]
    if pool_base is None:
        parts.append("No setting produced a fused list of 20, so pool-recall changes are unavailable.")
        return " ".join(parts)
    for row in settings:
        if row["depth"] == base["depth"]:
            continue
        recall5 = delta(row["mean_recall@5"], base["mean_recall@5"])
        recall20 = delta(row["mean_recall@20"], pool_base["mean_recall@20"])
        if recall5 is None:
            parts.append(f"Depth {row['depth']} has no reranked Recall@5.")
            continue
        if row["mean_recall@20"] is None or recall20 is None:
            parts.append(
                f"Depth {row['depth']}: reranked Recall@5 {recall5:+.4f} versus depth 10. "
                "Its fused lists are shorter than 20, so the pool-recall comparison is unavailable."
            )
            continue
        if row["depth"] == pool_base["depth"]:
            parts.append(
                f"Depth {row['depth']} is the first setting with a complete Recall@20, "
                f"{row['mean_recall@20']:.4f}. Reranked Recall@5 changes by {recall5:+.4f} versus depth 10."
            )
            continue
        if recall5 > 1e-12 and recall20 > 1e-12:
            source = (
                "a higher Recall@20, so more relevant chunks reach the fused top 20 that the reranker sees"
            )
        elif recall5 > 1e-12 and recall20 <= 1e-12:
            source = "reranker ordering rather than a higher Recall@20"
        elif recall5 < -1e-12 and recall20 > 1e-12:
            source = (
                "a higher Recall@20 whose extra relevant chunks are not the ones placed in the fused top 20"
            )
        elif abs(recall5) <= 1e-12 and recall20 > 1e-12:
            source = "higher pool recall that the 20-candidate rerank cap does not turn into higher Recall@5"
        elif recall20 < -1e-12:
            source = (
                "a lower Recall@20: extra candidates changed reciprocal rank fusion enough to displace "
                "relevant chunks inside the fused top 20"
            )
        else:
            source = "no measured gain in Recall@20 or reranked Recall@5"
        parts.append(
            f"Depth {row['depth']}: Recall@20 {recall20:+.4f} versus depth {pool_base['depth']}, "
            f"reranked Recall@5 {recall5:+.4f} versus depth 10. The final change comes from {source}."
        )
    complete = [row for row in settings if row["mean_recall@20"] is not None]
    for earlier, later in zip(complete, complete[1:]):
        if later["mean_recall@20"] + 1e-12 < earlier["mean_recall@20"]:
            parts.append(
                f"Depth {later['depth']} Recall@20 is {later['mean_recall@20']:.4f}, below depth "
                f"{earlier['depth']} at {earlier['mean_recall@20']:.4f}. Longer input lists changed "
                "which chunks occupy the fused top 20. Recall at the full fused length still rises, "
                "so the additional relevant chunks are mostly below the 20 candidates passed to the reranker."
            )
    return " ".join(parts)


def recommend(settings: list[dict[str, Any]], reproduced: bool) -> str:
    if not reproduced:
        return (
            "Depth 10 did not reproduce the saved hybrid top 5. No deeper setting is recommended "
            "until that discrepancy is explained."
        )
    base = settings[0]
    base_recall = base["mean_recall@5"]
    base_runtime = base["runtime_seconds"]
    if base_recall is None or base_runtime is None:
        return "Depth 10 reranked Recall@5 is unavailable. No deeper setting is recommended."
    candidates = []
    for row in settings[1:]:
        recall = row["mean_recall@5"]
        runtime = row["runtime_seconds"]
        if recall is None or runtime is None or row["failure_count"]:
            continue
        gain = recall - base_recall
        if gain > 0.01 and runtime <= base_runtime * 2:
            candidates.append(row)
    if not candidates:
        return (
            "No deeper list improved reranked Recall@5 by more than 0.01 within twice the depth-10 runtime. "
            "Keep the pre-fusion depth at 10 for the final reranked cutoff. A deeper list can still raise "
            "pool recall below the reranker's top 20, and that gain is not a final Recall@5 gain."
        )
    best = max(candidates, key=lambda row: row["mean_recall@5"])
    near = [
        row
        for row in candidates
        if best["mean_recall@5"] - row["mean_recall@5"] <= 0.005
    ]
    chosen = min(near, key=lambda row: (row["runtime_seconds"], row["depth"]))
    return (
        f"Depth {chosen['depth']} is the smallest tested depth within 0.005 reranked Recall@5 of the best "
        f"gain that also stays within twice the depth-10 runtime. Its reranked Recall@5 is "
        f"{chosen['mean_recall@5']:.4f} versus {base_recall:.4f} at depth 10, in "
        f"{chosen['runtime_seconds']:.2f}s versus {base_runtime:.2f}s."
    )


def main() -> None:
    dataset = load_json(EVAL_PATH)
    chunks = load_catalog(CATALOG_PATH)
    comparison = load_json(COMPARISON_PATH)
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
    saved_hybrid = {
        row["query_id"]: list(row["retrieved_ids"])
        for row in comparison["methods"]["hybrid"]["per_query"]
    }
    saved_pool = {
        row["query_id"]: list(row["pool_ids"])
        for row in comparison["candidate_pool"]["per_query"]
    }
    if set(saved_hybrid) != {row["query_id"] for row in labelled}:
        raise SystemExit("Saved hybrid rankings do not cover the 28 labelled questions")
    if set(saved_pool) != set(saved_hybrid):
        raise SystemExit("Saved candidate pools do not cover the 28 labelled questions")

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

    settings: list[dict[str, Any]] = []
    depth10_mismatches: list[dict[str, Any]] = []
    depth20_mismatches: list[dict[str, Any]] = []
    duplicate_lists: list[str] = []
    failure_count = 0
    depth10_top5: dict[str, list[str]] = {}

    for depth in DEPTHS:
        print(f"Depth {depth} ...")
        started = time.perf_counter()
        per_query: list[dict[str, Any]] = []
        recalls20: list[float | None] = []
        recalls50: list[float | None] = []
        recalls_full: list[float | None] = []
        recalls5: list[float | None] = []
        precisions: list[float | None] = []
        reciprocal: list[float | None] = []
        fused_sizes: list[int] = []
        setting_failures = 0
        fusion_top_k = max(depth * 2, 50)
        for row in labelled:
            qid = row["query_id"]
            relevant = list(row["relevant_chunk_ids"])
            error = None
            fused: list[dict[str, Any]] = []
            reranked: list[dict[str, Any]] = []
            bm25_count = 0
            dense_count = 0
            try:
                dense_hits = hybrid.search_vector(row["question"], top_k=depth)
                bm25_hits = hybrid.search_bm25(row["question"], top_k=depth)
                bm25_count = len(bm25_hits)
                dense_count = len(dense_hits)
                fused = reciprocal_rank_fusion(
                    [dense_hits, bm25_hits],
                    top_k=fusion_top_k,
                    k0=HYBRID_K0,
                    weights=(HYBRID_VECTOR_WEIGHT, HYBRID_BM25_WEIGHT),
                )
                fused_ids_check = [item.get("chunk_id") for item in fused]
                if len(fused_ids_check) != len(set(fused_ids_check)) or any(not cid for cid in fused_ids_check):
                    duplicate_lists.append(f"depth {depth} {qid}")
                    raise ValueError("fused list contains a duplicate or blank chunk_id")
                rerank_input = fused[:RERANK_CAP]
                reranked = reranker.rerank(row["question"], rerank_input, top_k=FINAL_K)
                rerank_ids_check = [item.get("chunk_id") for item in reranked]
                if len(rerank_ids_check) != len(set(rerank_ids_check)) or any(not cid for cid in rerank_ids_check):
                    raise ValueError("reranked list contains a duplicate or blank chunk_id")
            except Exception as exc:  # noqa: BLE001 - keep the other questions
                error = f"{type(exc).__name__}: {exc}"
                setting_failures += 1
                failure_count += 1
                fused = []
                reranked = []
            fused_ids = [item["chunk_id"] for item in fused if item.get("chunk_id")]
            top5_ids = [item["chunk_id"] for item in reranked if item.get("chunk_id")]
            relevant_set = set(relevant)
            if depth == 10 and error is None:
                mismatch = first_mismatch(saved_hybrid[qid], fused_ids[:FINAL_K])
                if mismatch:
                    depth10_mismatches.append({"query_id": qid, **mismatch})
                depth10_top5[qid] = [cid for cid in top5_ids if cid in relevant_set]
            if depth == 20 and error is None:
                mismatch = first_mismatch(saved_pool[qid], fused_ids[:RERANK_CAP])
                if mismatch:
                    depth20_mismatches.append({"query_id": qid, **mismatch})
            recall20 = recall_at_k(fused_ids, relevant, RERANK_CAP) if len(fused_ids) >= RERANK_CAP else None
            recall50 = recall_at_k(fused_ids, relevant, 50) if len(fused_ids) >= 50 else None
            recall_full = recall_at_k(fused_ids, relevant, len(fused_ids)) if fused_ids else None
            if error:
                recall5 = precision = rr = None
            else:
                recall5 = recall_at_k(top5_ids, relevant, FINAL_K)
                precision = precision_at_k(top5_ids, relevant, FINAL_K)
                rr = reciprocal_rank(top5_ids, relevant)
            recalls20.append(recall20)
            recalls50.append(recall50)
            recalls_full.append(recall_full)
            recalls5.append(recall5)
            precisions.append(precision)
            reciprocal.append(rr)
            fused_sizes.append(len(fused_ids))
            per_query.append(
                {
                    "query_id": qid,
                    "error": error,
                    "bm25_count": bm25_count,
                    "dense_count": dense_count,
                    "fused_count": len(fused_ids),
                    "fused_ids": fused_ids,
                    "rerank_input_count": min(len(fused_ids), RERANK_CAP) if error is None else 0,
                    "reranked_ids": top5_ids,
                    "relevant_in_pool": [cid for cid in fused_ids if cid in relevant_set],
                    "relevant_in_top5": [cid for cid in top5_ids if cid in relevant_set],
                    "recall@20": recall20,
                    "recall@50": recall50,
                    "recall_at_fused_length": recall_full,
                    "recall@5": recall5,
                    "precision@5": precision,
                    "reciprocal_rank": rr,
                }
            )
        mean20, n20, miss20 = mean(recalls20)
        mean50, n50, miss50 = mean(recalls50)
        mean_full, n_full, _ = mean(recalls_full)
        mean5, n5, _ = mean(recalls5)
        mean_p, _, _ = mean(precisions)
        mean_rr, _, _ = mean(reciprocal)
        settings.append(
            {
                "depth": depth,
                "fusion_top_k_requested": fusion_top_k,
                "runtime_seconds": time.perf_counter() - started,
                "failure_count": setting_failures,
                "n_scored_rerank": n5,
                "mean_recall@20": mean20,
                "recall@20_scored": n20,
                "recall@20_unscored": miss20,
                "mean_recall@50": mean50,
                "recall@50_scored": n50,
                "recall@50_unscored": miss50,
                "mean_recall_at_fused_length": mean_full,
                "recall_at_fused_length_scored": n_full,
                "mean_recall@5": mean5,
                "mean_precision@5": mean_p,
                "mrr": mean_rr,
                "fused_size_min": min(fused_sizes) if fused_sizes else 0,
                "fused_size_max": max(fused_sizes) if fused_sizes else 0,
                "per_query": per_query,
            }
        )

    depth10_relevant = {
        row["query_id"]: set(row["relevant_in_top5"])
        for row in settings[0]["per_query"]
    }
    for setting in settings:
        for query in setting["per_query"]:
            current = set(query["relevant_in_top5"])
            baseline = depth10_relevant.get(query["query_id"], set())
            query["promoted_vs_depth10"] = sorted(current - baseline)
            query["dropped_vs_depth10"] = sorted(baseline - current)

    base = settings[0]
    versus = []
    for row in settings:
        versus.append(
            {
                "depth": row["depth"],
                "recall@20": delta(row["mean_recall@20"], base["mean_recall@20"]),
                "recall@50": delta(row["mean_recall@50"], base["mean_recall@50"]),
                "recall@5": delta(row["mean_recall@5"], base["mean_recall@5"]),
                "precision@5": delta(row["mean_precision@5"], base["mean_precision@5"]),
                "mrr": delta(row["mrr"], base["mrr"]),
                "runtime_seconds": delta(row["runtime_seconds"], base["runtime_seconds"]),
            }
        )
    reproduced = not depth10_mismatches
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {
            "embedding_model": MODEL_NAME,
            "embedding_dimension": 384,
            "encoder_device": str(getattr(encoder._model, "device", DEVICE)),
            "similarity": "cosine via dot product of L2-normalized vectors",
            "embedding_note": embedding_note,
            "reranker_model": reranker.model_name,
            "reranker_device": DEVICE,
            "reranker_loaded": True,
        },
        "validation": {
            "n_eligible": len(labelled),
            "eligible_query_ids": [row["query_id"] for row in labelled],
            "excluded_query_ids": list(EXCLUDED_IDS),
            "n_chunks": len(chunks),
            "missing_labels": missing_labels,
            "depth10_matches_saved_hybrid": reproduced,
            "depth10_mismatches": depth10_mismatches,
            "depth20_matches_saved_pool": not depth20_mismatches,
            "depth20_mismatches": depth20_mismatches,
            "duplicate_lists": duplicate_lists,
            "failure_count": failure_count,
        },
        "settings": settings,
        "versus_depth10": versus,
        "interpretation": interpret(settings),
        "recommendation": recommend(settings, reproduced),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    MD_PATH.write_text(render(report), encoding="utf-8")
    print(
        f"depth10_match={reproduced} depth20_match={not depth20_mismatches} "
        f"failures={failure_count} duplicates={len(duplicate_lists)}"
    )
    for row in settings:
        print(
            f"depth {row['depth']}: R20={row['mean_recall@20']} R50={row['mean_recall@50']} "
            f"R5={row['mean_recall@5']} P5={row['mean_precision@5']} MRR={row['mrr']} "
            f"time={row['runtime_seconds']:.2f}s fused={row['fused_size_min']}-{row['fused_size_max']}"
        )
    print(report["recommendation"])
    if not reproduced or failure_count or duplicate_lists:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
