"""Diagnose whether known pool misses are absent from BM25 and dense lists.

Reads the saved comparison and the stored catalog. Rebuilds the same indexes
and writes experiments/evaluation/results/candidate_generation_diagnostic.md.
Does not modify production retrieval, the comparison script, datasets, or
prior result files. Does not call an answer model or an LLM judge.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "src"))

from retrieval.hybrid_search import HybridSearch
from retrieval.keyword_search import KeywordSearch
from retrieval.vector_search import MODEL_NAME, VectorSearch

EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CATALOG_PATH = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"
COMPARISON_PATH = ROOT / "experiments" / "evaluation" / "results" / "retrieval_comparison.json"
OUT_PATH = ROOT / "experiments" / "evaluation" / "results" / "candidate_generation_diagnostic.md"

TOP_K = 50
POOL_K = 20
FUSION_LIST_K = 20
HYBRID_K0 = 60
HYBRID_BM25_WEIGHT = 1.0
HYBRID_VECTOR_WEIGHT = 1.0
HYBRID_EXPAND = False
EXCLUDED_IDS = ("q017", "q018", "q019", "q031")
DEVICE = "cpu"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_catalog(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def prepare_chunks(chunks: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    """Match the comparison: reuse a vector only when the catalog names this model."""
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


def known_missing_pairs(comparison: dict[str, Any], dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {row["query_id"]: row for row in dataset}
    pairs: list[dict[str, Any]] = []
    for pool in comparison["candidate_pool"]["per_query"]:
        question = by_id[pool["query_id"]]
        relevant = list(question["relevant_chunk_ids"])
        fused = list(pool["pool_ids"])
        for chunk_id in relevant:
            if chunk_id not in fused:
                pairs.append(
                    {
                        "query_id": pool["query_id"],
                        "question": question["question"],
                        "chunk_id": chunk_id,
                        "saved_pool_ids": fused,
                    }
                )
    return pairs


def rank_map(results: list[dict[str, Any]]) -> dict[str, int]:
    return {row["chunk_id"]: rank for rank, row in enumerate(results, start=1)}


def classify(bm25_rank: int | None, dense_rank: int | None) -> str:
    in_bm25 = bm25_rank is not None
    in_dense = dense_rank is not None
    if in_bm25 and in_dense:
        presence = "present in both top 50 lists"
    elif in_bm25:
        presence = "present in BM25 top 50 only"
    elif in_dense:
        presence = "present in dense top 50 only"
    else:
        presence = "absent from both top 50 lists"
    ranks = [rank for rank in (bm25_rank, dense_rank) if rank is not None]
    if not ranks:
        return f"{presence}; deep-retrieval miss at cutoff 50"
    best = min(ranks)
    if best <= FUSION_LIST_K:
        return (
            f"{presence}; present in an individual list but absent from fused top 20; "
            "inside the top 20 fusion input"
        )
    return (
        f"{presence}; present in an individual list but absent from fused top 20; "
        "outside the top 20 fusion input and inside top 50"
    )


def diagnosis(pair_rows: list[dict[str, Any]]) -> str:
    inside_fusion = sum(1 for row in pair_rows if row["best_unfused_rank"] is not None and row["best_unfused_rank"] <= FUSION_LIST_K)
    cutoff = sum(
        1
        for row in pair_rows
        if row["best_unfused_rank"] is not None and row["best_unfused_rank"] > FUSION_LIST_K
    )
    deep = sum(1 for row in pair_rows if row["best_unfused_rank"] is None)
    total = len(pair_rows)
    if total == 0:
        return "No missing pairs were found, so none of the follow-ups is justified by this diagnostic."
    return (
        f"{cutoff} of {total} missing pairs appear only in ranks {FUSION_LIST_K + 1}-{TOP_K}. "
        f"The strongest next experiment is to increase the candidate cutoff used before fusion "
        f"and measure pool recall again, with fusion weights and the reranker unchanged. "
        f"{inside_fusion} pairs are already inside a top-{FUSION_LIST_K} fusion input and remain "
        f"absent from the fused top {POOL_K}. A larger cutoff does not address those pairs. "
        f"{deep} pairs are absent from both top-{TOP_K} lists. That group is too small to justify "
        "text normalization before the cutoff experiment. Absence from top 50 does not mean those "
        "chunks are absent from the full 190-chunk ranking."
    )


def render(report: dict[str, Any]) -> str:
    lines = [
        "# Candidate generation diagnostic",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Embedding model: `{report['embedding_model']}`",
        f"- Embedding dimension: {report['embedding_dimension']}",
        f"- Encoder device: `{report['encoder_device']}`",
        f"- Embeddings: {report['embedding_note']}",
        "- Dense score: cosine similarity, the dot product of L2-normalized vectors. Higher is better.",
        "- BM25 score: the `BM25Okapi` score returned by `KeywordSearch.search`. Higher is better. It is not a probability.",
        f"- BM25 can return fewer than {TOP_K} hits. Non-positive scores without lexical overlap are omitted by that API.",
        f"- Fusion checked for reproduction: reciprocal rank fusion, k0={HYBRID_K0}, vector weight {HYBRID_VECTOR_WEIGHT}, BM25 weight {HYBRID_BM25_WEIGHT}, expand={HYBRID_EXPAND}.",
        f"- Each fusion input list is top {FUSION_LIST_K}. The fused result compared with the saved report is top {POOL_K}.",
        "- Excluded queries were not retrieved: q017, q018, q019, q031.",
        "",
        "## Validation",
        "",
        f"- Eligible questions retrieved: {report['n_eligible']}",
        f"- Eligible query IDs accounted for: {report['eligible_ids_accounted']}",
        f"- Known missing pairs from the saved fused top 20: {report['n_missing_pairs']}",
        f"- Hybrid pools identical to the saved comparison: {report['hybrid_reproduced']}",
        f"- Pool mismatches: {report['n_pool_mismatches']}",
        f"- Retrieval failures: {report['n_failures']}",
        "",
    ]
    if report["pool_mismatches"]:
        lines.append("Saved and reproduced fused ids differ. Counts below use the saved missing pairs and the newly retrieved unfused lists.")
        lines.append("")
        for row in report["pool_mismatches"]:
            lines.append(
                f"- {row['query_id']}: first difference at rank {row['rank']}; "
                f"saved `{row['saved']}`; reproduced `{row['reproduced']}`"
            )
        lines.append("")
    lines.extend(
        [
            "## Aggregate classification of the 34 saved misses",
            "",
            "A pair is one labelled chunk absent from that question's saved fused top 20.",
            "",
            f"- Present in BM25 top {TOP_K}: {report['counts']['bm25_top50']}",
            f"- Present in dense top {TOP_K}: {report['counts']['dense_top50']}",
            f"- Present in both top {TOP_K} lists: {report['counts']['both_top50']}",
            f"- Absent from both top {TOP_K} lists: {report['counts']['neither_top50']}",
            f"- Present in an individual top {TOP_K} list but absent from the fused top 20: {report['counts']['individual_not_fused']}",
            f"- Of those, inside a fusion input list (rank 1-{FUSION_LIST_K} on BM25 or dense): {report['counts']['inside_fusion_input']}",
            f"- Of those, only in ranks {FUSION_LIST_K + 1}-{TOP_K}: {report['counts']['cutoff_before_fusion']}",
            "",
            "## Diagnosis",
            "",
            report["diagnosis"],
            "",
            "## Missing pairs",
            "",
            "| Query | Chunk | BM25 rank | Dense rank | Best unfused rank | Classification |",
            "|---|---|---:|---:|---:|---|",
        ]
    )
    for row in report["pairs"]:
        lines.append(
            "| {query} | `{chunk}` | {bm25} | {dense} | {best} | {kind} |".format(
                query=row["query_id"],
                chunk=row["chunk_id"],
                bm25=row["bm25_rank"] if row["bm25_rank"] is not None else "absent",
                dense=row["dense_rank"] if row["dense_rank"] is not None else "absent",
                best=row["best_unfused_rank"] if row["best_unfused_rank"] is not None else "absent",
                kind=row["classification"],
            )
        )
    lines.extend(["", "## Per-query retrieval", ""])
    for row in report["queries"]:
        lines.append(f"### {row['query_id']}")
        lines.append("")
        lines.append(row["question"])
        lines.append("")
        lines.append(
            f"- BM25 returned {row['bm25_count']}. Dense returned {row['dense_count']}. "
            f"Fused top 20 matches saved pool: {row['pool_match']}."
        )
        if row["error"]:
            lines.append(f"- Retrieval error: {row['error']}")
        lines.append(f"- Relevant chunks missing from the saved fused top 20: {', '.join(row['missing']) or 'none'}.")
        lines.append("")
        lines.append("BM25 top 50:")
        lines.append("")
        for item in row["bm25"]:
            lines.append(f"{item['rank']}. `{item['chunk_id']}` score={item['score']:.6f}")
        if not row["bm25"]:
            lines.append("(no results)")
        lines.append("")
        lines.append("Dense top 50:")
        lines.append("")
        for item in row["dense"]:
            lines.append(f"{item['rank']}. `{item['chunk_id']}` score={item['score']:.6f}")
        if not row["dense"]:
            lines.append("(no results)")
        lines.append("")
        lines.append("Reproduced fused top 20:")
        lines.append("")
        for item in row["fused"]:
            lines.append(f"{item['rank']}. `{item['chunk_id']}` rrf={item['score']:.6f}")
        if not row["fused"]:
            lines.append("(no results)")
        lines.append("")
    lines.extend(
        [
            "## Limitations",
            "",
            f"- Top {TOP_K} is a diagnostic cutoff. Absence from both lists does not mean the chunk is absent from the full ranking of all 190 chunks.",
            "- BM25 ranks are the ranks returned by `KeywordSearch.search`, after its non-positive score filter. A short BM25 list means the API omitted later candidates, not that the corpus was smaller.",
            f"- Fusion input membership is inferred from those returned ranks. A chunk ranked 1-{FUSION_LIST_K} was eligible for the same `candidate_k={FUSION_LIST_K}` call used by the saved comparison. A chunk ranked {FUSION_LIST_K + 1}-{TOP_K} was not in that input.",
            "- RRF scores are the fused scores from `reciprocal_rank_fusion`. They are not BM25 or cosine scores.",
            "- No fusion weight, cutoff, reranker, or text normalization was changed.",
            "",
            "## Reproducibility",
            "",
            f"- Python: {report['python']}",
            f"- Platform: {report['platform']}",
            "- Command: `.\\.venv\\Scripts\\python.exe experiments\\evaluation\\diagnose_candidate_generation.py`",
            "",
        ]
    )
    return "\n".join(lines)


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
    pairs = known_missing_pairs(comparison, dataset)
    if len(pairs) != 34:
        raise SystemExit(f"Expected 34 saved missing pairs, found {len(pairs)}")
    saved_pools = {
        row["query_id"]: list(row["pool_ids"])
        for row in comparison["candidate_pool"]["per_query"]
    }
    if set(saved_pools) != {row["query_id"] for row in labelled}:
        raise SystemExit("Saved pools do not cover the 28 labelled questions")

    from embeddings.encoder import EmbeddingModel

    encoder = EmbeddingModel(MODEL_NAME)
    if encoder.model_name != MODEL_NAME:
        raise SystemExit(f"Unexpected embedding model {encoder.model_name}")
    encoder._model.to(DEVICE)
    vector = VectorSearch(encoder=encoder)
    vector.add_chunks(prepared)
    if vector.embeddings is None or vector.embeddings.shape[0] != 190:
        raise SystemExit("Dense index does not contain 190 chunks")
    keyword = KeywordSearch(prepared)
    hybrid = HybridSearch(vector=vector, keyword=keyword)

    query_rows: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    failures: list[str] = []
    missing_by_query = {}
    for pair in pairs:
        missing_by_query.setdefault(pair["query_id"], []).append(pair["chunk_id"])

    for row in labelled:
        qid = row["query_id"]
        question = row["question"]
        error = None
        try:
            bm25 = keyword.search(question, TOP_K)
            dense = vector.search(question, TOP_K)
            fused = hybrid.search_hybrid(
                question,
                top_k=POOL_K,
                candidate_k=FUSION_LIST_K,
                k0=HYBRID_K0,
                bm25_weight=HYBRID_BM25_WEIGHT,
                vector_weight=HYBRID_VECTOR_WEIGHT,
                expand=HYBRID_EXPAND,
            )
        except Exception as exc:  # noqa: BLE001 - record the question and continue
            error = f"{type(exc).__name__}: {exc}"
            failures.append(qid)
            bm25, dense, fused = [], [], []
        bm25_ranks = rank_map(bm25)
        dense_ranks = rank_map(dense)
        fused_ids = [item["chunk_id"] for item in fused]
        saved_ids = saved_pools[qid]
        match = fused_ids == saved_ids
        if not match:
            limit = max(len(fused_ids), len(saved_ids))
            for rank in range(1, limit + 1):
                saved = saved_ids[rank - 1] if rank <= len(saved_ids) else None
                reproduced = fused_ids[rank - 1] if rank <= len(fused_ids) else None
                if saved != reproduced:
                    mismatches.append(
                        {
                            "query_id": qid,
                            "rank": rank,
                            "saved": saved,
                            "reproduced": reproduced,
                        }
                    )
                    break
        query_rows.append(
            {
                "query_id": qid,
                "question": question,
                "bm25_count": len(bm25),
                "dense_count": len(dense),
                "pool_match": match and error is None,
                "error": error,
                "missing": missing_by_query.get(qid, []),
                "bm25": [
                    {"rank": rank, "chunk_id": item["chunk_id"], "score": float(item["score"])}
                    for rank, item in enumerate(bm25, start=1)
                ],
                "dense": [
                    {"rank": rank, "chunk_id": item["chunk_id"], "score": float(item["score"])}
                    for rank, item in enumerate(dense, start=1)
                ],
                "fused": [
                    {"rank": rank, "chunk_id": item["chunk_id"], "score": float(item["score"])}
                    for rank, item in enumerate(fused, start=1)
                ],
            }
        )
        for chunk_id in missing_by_query.get(qid, []):
            bm25_rank = bm25_ranks.get(chunk_id)
            dense_rank = dense_ranks.get(chunk_id)
            available = [rank for rank in (bm25_rank, dense_rank) if rank is not None]
            pair_rows.append(
                {
                    "query_id": qid,
                    "chunk_id": chunk_id,
                    "bm25_rank": bm25_rank,
                    "dense_rank": dense_rank,
                    "best_unfused_rank": min(available) if available else None,
                    "classification": (
                        "retrieval failure; classification unavailable"
                        if error
                        else classify(bm25_rank, dense_rank)
                    ),
                }
            )

    counts = {
        "bm25_top50": sum(1 for row in pair_rows if row["bm25_rank"] is not None),
        "dense_top50": sum(1 for row in pair_rows if row["dense_rank"] is not None),
        "both_top50": sum(
            1 for row in pair_rows if row["bm25_rank"] is not None and row["dense_rank"] is not None
        ),
        "neither_top50": sum(
            1 for row in pair_rows if row["bm25_rank"] is None and row["dense_rank"] is None
        ),
        "individual_not_fused": sum(1 for row in pair_rows if row["best_unfused_rank"] is not None),
        "inside_fusion_input": sum(
            1
            for row in pair_rows
            if row["best_unfused_rank"] is not None and row["best_unfused_rank"] <= FUSION_LIST_K
        ),
        "cutoff_before_fusion": sum(
            1
            for row in pair_rows
            if row["best_unfused_rank"] is not None and row["best_unfused_rank"] > FUSION_LIST_K
        ),
    }
    accounted = [row["query_id"] for row in query_rows]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": MODEL_NAME,
        "embedding_dimension": int(vector.embeddings.shape[1]),
        "encoder_device": str(getattr(encoder._model, "device", DEVICE)),
        "embedding_note": embedding_note,
        "n_eligible": len(query_rows),
        "eligible_ids_accounted": accounted == [row["query_id"] for row in labelled],
        "n_missing_pairs": len(pair_rows),
        "hybrid_reproduced": not mismatches and not failures,
        "n_pool_mismatches": len(mismatches),
        "n_failures": len(failures),
        "pool_mismatches": mismatches,
        "counts": counts,
        "diagnosis": diagnosis(pair_rows),
        "pairs": pair_rows,
        "queries": query_rows,
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    OUT_PATH.write_text(render(report), encoding="utf-8")
    print(
        f"pairs={len(pair_rows)} bm25={counts['bm25_top50']} dense={counts['dense_top50']} "
        f"both={counts['both_top50']} neither={counts['neither_top50']} "
        f"inside_fusion={counts['inside_fusion_input']} cutoff={counts['cutoff_before_fusion']} "
        f"reproduced={report['hybrid_reproduced']} mismatches={len(mismatches)} failures={len(failures)}"
    )
    print(report["diagnosis"])
    if mismatches or failures or not report["eligible_ids_accounted"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
