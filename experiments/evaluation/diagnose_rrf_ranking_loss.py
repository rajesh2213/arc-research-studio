"""Explain relevant chunks that miss the fused top 20 at pre-fusion depth 30.

Rebuilds the BM25 and dense lists, fuses them with the existing RRF function,
and checks the fused top 20 against the saved depth-30 ablation. Writes
experiments/evaluation/results/rrf_ranking_loss.md. Does not modify production
code, prior results, or datasets, and does not try an alternate fusion.
"""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from retrieval.hybrid_search import HybridSearch, reciprocal_rank_fusion
from retrieval.keyword_search import KeywordSearch
from retrieval.vector_search import MODEL_NAME, VectorSearch

EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CATALOG_PATH = ROOT / "datasets" / "research" / "chunk_catalog.jsonl"
ABLATION_PATH = ROOT / "experiments" / "evaluation" / "results" / "candidate_depth_ablation.json"
OUT_PATH = ROOT / "experiments" / "evaluation" / "results" / "rrf_ranking_loss.md"

DEPTH = 30
FUSED_TOP = 20
FUSION_TOP_K = 60
K0 = 60
VECTOR_WEIGHT = 1.0
BM25_WEIGHT = 1.0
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


def prepare_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in chunks:
        model_name = row.get("embedding_model") or row.get("model_name")
        if model_name != MODEL_NAME or row.get("embedding") is None:
            cleaned = []
            for item in chunks:
                copy = dict(item)
                copy.pop("embedding", None)
                cleaned.append(copy)
            return cleaned
    return [dict(row) for row in chunks]


def contribution(rank: int | None, weight: float) -> float | None:
    if rank is None:
        return None
    return weight / (K0 + rank)


def first_mismatch(saved: list[str], reproduced: list[str]) -> dict[str, Any] | None:
    limit = max(len(saved), len(reproduced))
    for rank in range(1, limit + 1):
        left = saved[rank - 1] if rank <= len(saved) else None
        right = reproduced[rank - 1] if rank <= len(reproduced) else None
        if left != right:
            return {"rank": rank, "saved": left, "reproduced": right}
    return None


def fmt_rank(rank: int | None) -> str:
    return "absent" if rank is None else str(rank)


def fmt_score(score: float | None) -> str:
    return "absent" if score is None else f"{score:.6f}"


def proposal(single_losses: int, dual_losses: int, dominance_holds: bool) -> str:
    if single_losses == 0 and dual_losses == 0:
        return (
            "No relevant chunk from the depth-30 inputs missed the fused top 20. "
            "A fusion-parameter ablation is not supported by these rankings."
        )
    if dominance_holds and single_losses >= dual_losses:
        return (
            "Run one ablation at pre-fusion depth 30. Keep both fusion weights at 1.0, "
            "leave query expansion off, and keep the reranker input at 20. Change only "
            "k0 from 60 to 10. At k0=60, every chunk present in both top-30 lists scores "
            "at least 2/90, which is greater than the best single-list score, 1/61. "
            "At k0=10, a single-list rank-1 score of 1/11 exceeds a dual-list rank-30 "
            "score of 2/40, while a chunk at rank 1 in both lists still scores more. "
            "Do not change weights, depth, or the reranker in that same run, and do not "
            "treat this formula comparison as a measured recall gain."
        )
    return (
        "Run one ablation at pre-fusion depth 30. Keep k0 at 60, leave query expansion "
        "off, and keep the reranker input at 20. Change only the list weights from "
        "equal weights to vector weight 1.0 and BM25 weight 1.5, the direction already "
        "named by the unused TUNED_HYBRID preset, without adopting that preset's other "
        "changes. Most of the observed fusion losses are chunks that already appear in "
        "both lists, so giving the higher-ranked list more weight is the single change "
        "that matches that pattern. Do not report a recall change until that ablation is run."
    )


def render(report: dict[str, Any]) -> str:
    lines = [
        "# RRF ranking loss at pre-fusion depth 30",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Embedding model: `{MODEL_NAME}`",
        f"- Embedding dimension: {report['embedding_dimension']}",
        f"- Encoder device: `{report['encoder_device']}`",
        f"- RRF parameters: k0={K0}, dense weight {VECTOR_WEIGHT}, BM25 weight {BM25_WEIGHT}, expand=False",
        f"- List order passed to RRF: dense results, then BM25 results",
        f"- Pre-fusion depth: {DEPTH}. Fused cutoff under study: {FUSED_TOP}. Fusion returned up to {FUSION_TOP_K} ids.",
        "- Excluded before retrieval: q017, q018, q019, q031.",
        "",
        "## Formula checked in code",
        "",
        "`reciprocal_rank_fusion` adds `weight / (k0 + rank)` for each list. Rank starts at 1. "
        "Duplicate ids inside one list are skipped. The fused order is `sorted` by that score, descending. "
        "Python's sort is stable, so equal scores keep the order in which chunk ids were first inserted: "
        "dense list from top to bottom, then BM25 list from top to bottom. "
        f"Score recomputation matched the function output on {report['score_checks']} chunk scores "
        f"and disagreed on {report['score_mismatches']}. "
        f"Questions with at least one tied fused score: {report['tie_count']}.",
        "",
        "## Validation",
        "",
        f"- Eligible questions: {report['n_eligible']}",
        f"- Catalog chunks: {report['n_chunks']}",
        f"- Depth-30 fused top 20 matches the saved ablation: {report['reproduced']}",
        f"- Mismatches: {len(report['mismatches'])}",
        "",
    ]
    for row in report["mismatches"]:
        lines.append(
            f"- {row['query_id']}: rank {row['rank']}, saved `{row['saved']}`, reproduced `{row['reproduced']}`"
        )
    if report["mismatches"]:
        lines.append("")
        lines.append("The loss tables below are the reproduced rankings. They are not a silent substitute for a mismatched saved list.")
    lines.extend(
        [
            "",
            "## Counts",
            "",
            "Each count is a relevant query/chunk pair on the 28 labelled questions.",
            "",
            f"- Relevant pairs: {report['n_relevant']}",
            f"- In the fused top 20: {report['in_fused_top20']}",
            f"- Absent from both top-{DEPTH} inputs: {report['absent_both_inputs']}",
            f"- Present in a top-{DEPTH} input but outside the fused top 20: {report['fusion_losses']}",
            f"- Of those fusion losses, present in an individual top 20: {report['losses_in_individual_top20']}",
            f"- Of those fusion losses, present only at individual ranks 21-{DEPTH}: {report['losses_only_after_rank20']}",
            f"- Individual-top-20 losses found by only one retriever: {report['single_list_top20_losses']}",
            f"- Individual-top-20 losses found by both retrievers: {report['dual_list_top20_losses']}",
            f"- Single-list chunk ranked above a dual-list chunk: {report['single_above_dual']}",
            "",
            "## Relevant chunks in an individual top 20 and outside the fused top 20",
            "",
            "BM25 and dense contributions are `1 / (60 + rank)` when that list contains the chunk. "
            "The displacing chunks are the fused top 20 for the same question. Their scores were higher, "
            "or they tied and the stable sort placed them earlier.",
            "",
            "| Query | Chunk | Paper | BM25 rank | BM25 contribution | Dense rank | Dense contribution | Fused rank | Outside fused top 20 | Lists |",
            "|---|---|---|---:|---:|---:|---:|---:|---|---|",
        ]
    )
    for row in report["top20_input_losses"]:
        lines.append(
            "| {query} | `{chunk}` | {paper} | {bm25} | {bscore} | {dense} | {dscore} | {fused} | yes | {lists} |".format(
                query=row["query_id"],
                chunk=row["chunk_id"],
                paper=row["paper_id"],
                bm25=fmt_rank(row["bm25_rank"]),
                bscore=fmt_score(row["bm25_contribution"]),
                dense=fmt_rank(row["dense_rank"]),
                dscore=fmt_score(row["dense_contribution"]),
                fused=row["fused_rank"],
                lists=row["lists"],
            )
        )
    if not report["top20_input_losses"]:
        lines.append("| none |  |  |  |  |  |  |  |  |  |")
    lines.extend(["", "## Displacing fused top 20", ""])
    for query in report["queries"]:
        if not query["top20_input_losses"]:
            continue
        lines.append(f"### {query['query_id']}")
        lines.append("")
        lines.append(query["question"])
        lines.append("")
        lines.append("| Fused rank | Chunk | Paper | Score | BM25 rank | Dense rank | Relevant |")
        lines.append("|---:|---|---|---:|---:|---:|---|")
        for item in query["fused_top20"]:
            lines.append(
                "| {rank} | `{chunk}` | {paper} | {score:.6f} | {bm25} | {dense} | {relevant} |".format(
                    rank=item["fused_rank"],
                    chunk=item["chunk_id"],
                    paper=item["paper_id"],
                    score=item["score"],
                    bm25=fmt_rank(item["bm25_rank"]),
                    dense=fmt_rank(item["dense_rank"]),
                    relevant="yes" if item["relevant"] else "no",
                )
            )
        lines.append("")
        for loss in query["top20_input_losses"]:
            lines.append(
                f"- `{loss['chunk_id']}` is fused rank {loss['fused_rank']} with score {loss['fused_score']:.6f}. "
                f"The rank-20 score is {loss['rank20_score']:.6f}. "
                "The 20 chunks above displaced it."
            )
        lines.append("")
    lines.extend(
        [
            "## Relevant chunks absent from both top-30 inputs",
            "",
        ]
    )
    if report["absent_rows"]:
        for row in report["absent_rows"]:
            lines.append(f"- {row['query_id']} `{row['chunk_id']}` ({row['paper_id']})")
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Relevant chunks only at individual ranks 21-30",
            "",
            "These entered the depth-30 fusion input and still missed the fused top 20. They are not in an individual top 20.",
            "",
        ]
    )
    if report["late_input_losses"]:
        for row in report["late_input_losses"]:
            lines.append(
                f"- {row['query_id']} `{row['chunk_id']}` ({row['paper_id']}): "
                f"BM25 rank {fmt_rank(row['bm25_rank'])}, dense rank {fmt_rank(row['dense_rank'])}, "
                f"fused rank {row['fused_rank']}"
            )
    else:
        lines.append("None.")
    lines.extend(
        [
            "",
            "## Patterns",
            "",
            report["patterns"],
            "",
            "## Proposed follow-up",
            "",
            report["proposal"],
            "",
            "## Limitations",
            "",
            "- The saved ablation stores fused ids at depth 30, not BM25 or dense ranks. Those ranks were retrieved again from the same index configuration.",
            "- Fusion exclusion is a rank after the current formula. It is not evidence that another k0 or another weight would raise Recall@5.",
            "- Chunks absent from both top-30 lists are outside this fusion input. This diagnostic does not claim they are absent from the full 190-chunk ranking.",
            "- No candidate depth, embedding model, reranker, k0, or fusion weight was changed.",
            "",
            "## Reproducibility",
            "",
            f"- Python: {report['python']}",
            f"- Platform: {report['platform']}",
            "- Command: `.\\.venv\\Scripts\\python.exe experiments\\evaluation\\diagnose_rrf_ranking_loss.py`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    dataset = load_json(EVAL_PATH)
    chunks = load_catalog(CATALOG_PATH)
    ablation = load_json(ABLATION_PATH)
    prepared = prepare_chunks(chunks)
    labelled = [row for row in dataset if row.get("relevant_chunk_ids")]
    excluded = [row["query_id"] for row in dataset if not row.get("relevant_chunk_ids")]
    if tuple(excluded) != EXCLUDED_IDS or len(labelled) != 28 or len(chunks) != 190:
        raise SystemExit("Dataset or catalog does not match the 28-question, 190-chunk setup")
    saved_setting = next(row for row in ablation["settings"] if row["depth"] == DEPTH)
    saved_fused = {row["query_id"]: list(row["fused_ids"]) for row in saved_setting["per_query"]}
    if set(saved_fused) != {row["query_id"] for row in labelled}:
        raise SystemExit("Saved depth-30 rows do not cover the 28 labelled questions")
    by_chunk = {row["chunk_id"]: row for row in chunks}

    from embeddings.encoder import EmbeddingModel

    encoder = EmbeddingModel(MODEL_NAME)
    if encoder.model_name != MODEL_NAME:
        raise SystemExit(f"Unexpected embedding model {encoder.model_name}")
    encoder._model.to(DEVICE)
    vector = VectorSearch(encoder=encoder)
    vector.add_chunks(prepared)
    if vector.embeddings is None or int(vector.embeddings.shape[1]) != 384:
        raise SystemExit("Dense index dimension is not 384")
    keyword = KeywordSearch(prepared)
    hybrid = HybridSearch(vector=vector, keyword=keyword)

    mismatches: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    top20_input_losses: list[dict[str, Any]] = []
    late_input_losses: list[dict[str, Any]] = []
    absent_rows: list[dict[str, Any]] = []
    score_checks = 0
    score_mismatches = 0
    tie_count = 0
    single_above_dual = 0
    n_relevant = 0
    in_fused_top20 = 0

    for row in labelled:
        qid = row["query_id"]
        question = row["question"]
        relevant = list(row["relevant_chunk_ids"])
        n_relevant += len(relevant)
        dense_hits = hybrid.search_vector(question, top_k=DEPTH)
        bm25_hits = hybrid.search_bm25(question, top_k=DEPTH)
        fused = reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            top_k=FUSION_TOP_K,
            k0=K0,
            weights=(VECTOR_WEIGHT, BM25_WEIGHT),
        )
        dense_rank = {item["chunk_id"]: rank for rank, item in enumerate(dense_hits, start=1)}
        bm25_rank = {item["chunk_id"]: rank for rank, item in enumerate(bm25_hits, start=1)}
        fused_ids = [item["chunk_id"] for item in fused]
        mismatch = first_mismatch(saved_fused[qid][:FUSED_TOP], fused_ids[:FUSED_TOP])
        if mismatch:
            mismatches.append({"query_id": qid, **mismatch})
        scores = [float(item["score"]) for item in fused]
        for score in scores:
            if scores.count(score) > 1:
                tie_count += 1
                break
        recomputed = []
        for item in fused:
            cid = item["chunk_id"]
            expected = 0.0
            if cid in dense_rank:
                expected += VECTOR_WEIGHT / (K0 + dense_rank[cid])
            if cid in bm25_rank:
                expected += BM25_WEIGHT / (K0 + bm25_rank[cid])
            score_checks += 1
            if abs(expected - float(item["score"])) > 1e-9:
                score_mismatches += 1
            recomputed.append(expected)
        dual_ids = [cid for cid in fused_ids if cid in dense_rank and cid in bm25_rank]
        single_ids = [cid for cid in fused_ids if cid not in dual_ids]
        if dual_ids and single_ids:
            last_dual = max(fused_ids.index(cid) for cid in dual_ids)
            first_single = min(fused_ids.index(cid) for cid in single_ids)
            if first_single <= last_dual:
                single_above_dual += 1
        fused_rank = {cid: rank for rank, cid in enumerate(fused_ids, start=1)}
        rank20_score = float(fused[FUSED_TOP - 1]["score"]) if len(fused) >= FUSED_TOP else None
        fused_top20 = []
        for item in fused[:FUSED_TOP]:
            cid = item["chunk_id"]
            fused_top20.append(
                {
                    "fused_rank": fused_rank[cid],
                    "chunk_id": cid,
                    "paper_id": by_chunk[cid]["paper_id"],
                    "score": float(item["score"]),
                    "bm25_rank": bm25_rank.get(cid),
                    "dense_rank": dense_rank.get(cid),
                    "relevant": cid in relevant,
                }
            )
        query_losses = []
        for cid in relevant:
            b_rank = bm25_rank.get(cid)
            d_rank = dense_rank.get(cid)
            f_rank = fused_rank.get(cid)
            in_top20_input = (b_rank is not None and b_rank <= FUSED_TOP) or (
                d_rank is not None and d_rank <= FUSED_TOP
            )
            in_depth_input = b_rank is not None or d_rank is not None
            in_fused = f_rank is not None and f_rank <= FUSED_TOP
            if in_fused:
                in_fused_top20 += 1
            record = {
                "query_id": qid,
                "question": question,
                "chunk_id": cid,
                "paper_id": by_chunk[cid]["paper_id"],
                "bm25_rank": b_rank,
                "bm25_contribution": contribution(b_rank, BM25_WEIGHT),
                "dense_rank": d_rank,
                "dense_contribution": contribution(d_rank, VECTOR_WEIGHT),
                "fused_rank": f_rank,
                "fused_score": float(fused[f_rank - 1]["score"]) if f_rank else None,
                "rank20_score": rank20_score,
                "lists": "both" if b_rank and d_rank else "BM25" if b_rank else "dense" if d_rank else "neither",
            }
            if in_top20_input and not in_fused:
                top20_input_losses.append(record)
                query_losses.append(record)
            elif in_depth_input and not in_top20_input and not in_fused:
                late_input_losses.append(record)
            elif not in_depth_input:
                absent_rows.append(record)
        queries.append(
            {
                "query_id": qid,
                "question": question,
                "fused_top20": fused_top20,
                "top20_input_losses": query_losses,
            }
        )

    single_losses = sum(1 for row in top20_input_losses if row["lists"] != "both")
    dual_losses = sum(1 for row in top20_input_losses if row["lists"] == "both")
    dominance_holds = single_above_dual == 0
    if dominance_holds and single_losses:
        pattern = (
            f"{len(top20_input_losses)} relevant chunks sit in an individual top 20 and outside the fused top 20. "
            f"{single_losses} of them appear in only one retriever. {dual_losses} appear in both. "
            "No single-list chunk outranked a dual-list chunk in any fused list. "
            "That matches the current formula: with k0=60 and list length 30, the weakest dual-list score is "
            "2/90 = 0.022222 and the strongest single-list score is 1/61 = 0.016393. "
            "A relevant chunk found by only one retriever cannot enter the fused top 20 ahead of any chunk found by both. "
            f"{len(absent_rows)} relevant chunks are absent from both top-30 inputs, so fusion did not remove them. "
            f"{len(late_input_losses)} others enter only at ranks 21-30 and also miss the fused top 20."
        )
    else:
        pattern = (
            f"{len(top20_input_losses)} relevant chunks sit in an individual top 20 and outside the fused top 20. "
            f"{single_losses} are single-list and {dual_losses} are dual-list. "
            f"Single-list chunks ranked above a dual-list chunk in {single_above_dual} questions. "
            f"{len(absent_rows)} relevant chunks never entered either top-30 list. "
            f"{len(late_input_losses)} entered only at ranks 21-30."
        )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_dimension": int(vector.embeddings.shape[1]),
        "encoder_device": str(getattr(encoder._model, "device", DEVICE)),
        "n_eligible": len(labelled),
        "n_chunks": len(chunks),
        "reproduced": not mismatches,
        "mismatches": mismatches,
        "score_checks": score_checks,
        "score_mismatches": score_mismatches,
        "tie_count": tie_count,
        "n_relevant": n_relevant,
        "in_fused_top20": in_fused_top20,
        "absent_both_inputs": len(absent_rows),
        "fusion_losses": len(top20_input_losses) + len(late_input_losses),
        "losses_in_individual_top20": len(top20_input_losses),
        "losses_only_after_rank20": len(late_input_losses),
        "single_list_top20_losses": single_losses,
        "dual_list_top20_losses": dual_losses,
        "single_above_dual": single_above_dual,
        "top20_input_losses": top20_input_losses,
        "late_input_losses": late_input_losses,
        "absent_rows": absent_rows,
        "queries": queries,
        "patterns": pattern,
        "proposal": proposal(single_losses, dual_losses, dominance_holds),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(render(report), encoding="utf-8")
    print(
        f"reproduced={report['reproduced']} mismatches={len(mismatches)} "
        f"fusion_losses={report['fusion_losses']} top20_input_losses={len(top20_input_losses)} "
        f"single={single_losses} dual={dual_losses} absent_both={len(absent_rows)} "
        f"late={len(late_input_losses)} score_mismatches={score_mismatches} ties={tie_count} "
        f"single_above_dual={single_above_dual}"
    )
    if mismatches or score_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
