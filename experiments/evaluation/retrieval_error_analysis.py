"""Per-query retrieval error analysis for answerable research_eval questions.

Classifies each labelled relevant chunk that misses top-K as:
  - candidate_generation: never appears in the BM25∪vector pool used by hybrid
  - ranking: present in the pool / deep list but not in the reported top-K
  - questionable_label: weak lexical overlap with the question (heuristic flag only)

Does not overwrite historical benchmark reports.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.retrieval_metrics import (  # noqa: E402
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from ingestion.chunker import chunk_pages  # noqa: E402
from ingestion.pdf_extractor import extract_pdf  # noqa: E402
from retrieval.hybrid_search import HybridSearch, reciprocal_rank_fusion  # noqa: E402
from retrieval.keyword_search import tokenize  # noqa: E402
from retrieval.reranker import ResearchReranker  # noqa: E402

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
OUT_DIR = ROOT / "experiments" / "evaluation"

STOP = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "of",
    "to",
    "in",
    "on",
    "for",
    "with",
    "how",
    "what",
    "does",
    "do",
    "is",
    "are",
    "be",
    "by",
    "from",
    "than",
    "that",
    "this",
    "these",
    "those",
    "as",
    "it",
    "its",
    "their",
    "they",
    "when",
    "where",
    "which",
    "who",
    "why",
    "about",
    "into",
    "over",
    "under",
    "between",
    "across",
    "using",
    "use",
    "used",
    "according",
    "paper",
    "papers",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_chunks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    papers = load_json(PAPERS_PATH)
    all_chunks: list[dict[str, Any]] = []
    per_paper: dict[str, int] = {}
    for paper in papers:
        extracted = extract_pdf(ROOT / paper["pdf_path"])
        chunks = chunk_pages(
            paper["id"],
            extracted["pages"],
            chunk_size=512,
            overlap=64,
            strategy="fixed_size",
        )
        for chunk in chunks:
            chunk["paper_title"] = paper["title"]
        all_chunks.extend(chunks)
        per_paper[paper["id"]] = len(chunks)
        print(f"  {paper['id']}: {len(chunks)} chunks")
    return all_chunks, {
        "n_papers": len(papers),
        "n_chunks": len(all_chunks),
        "chunks_per_paper": per_paper,
    }


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOP}


def lexical_overlap(question: str, chunk_text: str) -> float:
    q = content_tokens(question)
    if not q:
        return 0.0
    c = content_tokens(chunk_text)
    return len(q & c) / len(q)


def first_rank(ranked_ids: list[str], chunk_id: str) -> int | None:
    try:
        return ranked_ids.index(chunk_id) + 1
    except ValueError:
        return None


def ids_of(hits: list[dict[str, Any]]) -> list[str]:
    return [h["chunk_id"] for h in hits if h.get("chunk_id")]


def classify_miss(
    *,
    chunk_id: str,
    question: str,
    chunk_text: str,
    pool_ids: set[str],
    ranked_ids: list[str],
    top_k: int,
    deep_k: int,
) -> str:
    """Return failure class for a labelled relevant chunk missing from top_k."""
    overlap = lexical_overlap(question, chunk_text)
    in_pool = chunk_id in pool_ids
    deep_rank = first_rank(ranked_ids[:deep_k], chunk_id)
    top_rank = first_rank(ranked_ids[:top_k], chunk_id)

    if top_rank is not None:
        return "hit"

                                                                   
    if overlap < 0.15 and not in_pool:
        return "questionable_label"

    if not in_pool:
        return "candidate_generation"

    if deep_rank is not None:
        return "ranking"

                                                                              
                                                                           
    return "ranking"


def analyze_query(
    q: dict[str, Any],
    hybrid: HybridSearch,
    chunk_by_id: dict[str, dict[str, Any]],
    *,
    top_k: int,
    deep_k: int,
    candidate_k: int,
    reranker: ResearchReranker | None,
) -> dict[str, Any]:
    question = q["question"]
    relevant = list(q.get("relevant_chunk_ids") or [])
    relevant_set = set(relevant)

    t0 = time.perf_counter()
    bm25_deep = hybrid.search_bm25(question, top_k=deep_k)
    bm25_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    vector_deep = hybrid.search_vector(question, top_k=deep_k)
    vector_ms = (time.perf_counter() - t0) * 1000.0

                                                                                       
    bm25_cand = hybrid.search_bm25(question, top_k=candidate_k)
    vector_cand = hybrid.search_vector(question, top_k=candidate_k)
    hybrid_pool_ids = {c["chunk_id"] for c in bm25_cand + vector_cand if c.get("chunk_id")}

    t0 = time.perf_counter()
    hybrid_deep = reciprocal_rank_fusion(
        [vector_cand, bm25_cand],
        top_k=deep_k,
    )
                                                                                        
    if len(hybrid_deep) < deep_k:
        hybrid_deep = hybrid.search_hybrid(
            question, top_k=deep_k, candidate_k=max(candidate_k, deep_k)
        )
        hybrid_pool_ids = {
            c["chunk_id"]
            for c in hybrid.search_bm25(question, top_k=max(candidate_k, deep_k))
            + hybrid.search_vector(question, top_k=max(candidate_k, deep_k))
            if c.get("chunk_id")
        }
    hybrid_ms = (time.perf_counter() - t0) * 1000.0

    rerank_ms = None
    rerank_deep: list[dict[str, Any]] = []
    if reranker is not None:
        pool_for_rerank = hybrid.search_hybrid(
            question,
            top_k=candidate_k,
            candidate_k=max(candidate_k * 2, 20),
        )
        t0 = time.perf_counter()
        rerank_deep = reranker.rerank(question, pool_for_rerank, top_k=min(top_k, len(pool_for_rerank)))
                                                                       
        rerank_full = reranker.rerank(
            question, pool_for_rerank, top_k=len(pool_for_rerank)
        )
        rerank_ms = (time.perf_counter() - t0) * 1000.0
                                                                  
        rerank_deep = rerank_full

    strategies = {
        "bm25": {
            "ids": ids_of(bm25_deep),
            "latency_ms": round(bm25_ms, 2),
                                                                        
            "pool_ids": set(ids_of(bm25_deep)),
        },
        "hybrid_rrf": {
            "ids": ids_of(hybrid_deep),
            "latency_ms": round(hybrid_ms, 2),
            "pool_ids": hybrid_pool_ids,
        },
    }
    if reranker is not None:
        strategies["hybrid_rrf_rerank"] = {
            "ids": ids_of(rerank_deep),
            "latency_ms": round(rerank_ms or 0.0, 2),
            "pool_ids": {c["chunk_id"] for c in pool_for_rerank if c.get("chunk_id")},
        }

    per_strategy: dict[str, Any] = {}
    miss_classes: dict[str, Counter] = defaultdict(Counter)

    for name, info in strategies.items():
        ranked = info["ids"]
        metrics = {
            "recall@5": recall_at_k(ranked, relevant_set, k=top_k),
            "precision@5": precision_at_k(ranked, relevant_set, k=top_k),
            "hit@5": hit_at_k(ranked, relevant_set, k=top_k),
            "mrr": reciprocal_rank(ranked, relevant_set),
            "recall@10": recall_at_k(ranked, relevant_set, k=min(10, deep_k)),
            "latency_ms": info["latency_ms"],
            "top5": ranked[:top_k],
        }

        chunk_rows = []
        for cid in relevant:
            text = (chunk_by_id.get(cid) or {}).get("text") or ""
            rank = first_rank(ranked, cid)
            klass = classify_miss(
                chunk_id=cid,
                question=question,
                chunk_text=text,
                pool_ids=info["pool_ids"],
                ranked_ids=ranked,
                top_k=top_k,
                deep_k=deep_k,
            )
            if klass != "hit":
                miss_classes[name][klass] += 1
            chunk_rows.append(
                {
                    "chunk_id": cid,
                    "rank": rank,
                    "in_top5": rank is not None and rank <= top_k,
                    "in_pool": cid in info["pool_ids"],
                    "lexical_overlap": round(lexical_overlap(question, text), 3),
                    "class": klass,
                }
            )

        metrics["relevant_chunks"] = chunk_rows
                                                                          
        classes = {row["class"] for row in chunk_rows}
        if classes <= {"hit"}:
            query_class = "full_hit"
        elif "candidate_generation" in classes:
            query_class = "candidate_generation"
        elif "ranking" in classes:
            query_class = "ranking"
        elif "questionable_label" in classes:
            query_class = "questionable_label"
        else:
            query_class = "partial"
        metrics["query_miss_class"] = query_class
        metrics["miss_class_counts"] = dict(miss_classes[name])
        per_strategy[name] = metrics

                                                        
    bm25_top = set(per_strategy["bm25"]["top5"])
    hybrid_top = set(per_strategy["hybrid_rrf"]["top5"])
    contrasts = {
        "bm25_hits_hybrid_misses": sorted(
            (bm25_top & relevant_set) - hybrid_top
        ),
        "hybrid_hits_bm25_misses": sorted(
            (hybrid_top & relevant_set) - bm25_top
        ),
        "all_miss_top5": sorted(
            relevant_set
            - bm25_top
            - hybrid_top
            - set(per_strategy.get("hybrid_rrf_rerank", {}).get("top5") or [])
        ),
    }
    if "hybrid_rrf_rerank" in per_strategy:
        rerank_top = set(per_strategy["hybrid_rrf_rerank"]["top5"])
        contrasts["hybrid_hits_rerank_drops"] = sorted(
            (hybrid_top & relevant_set) - rerank_top
        )
        contrasts["rerank_recovers"] = sorted(
            (rerank_top & relevant_set) - hybrid_top
        )

    return {
        "query_id": q["query_id"],
        "question_type": q.get("question_type"),
        "question": question,
        "n_relevant": len(relevant),
        "relevant_chunk_ids": relevant,
        "relevance_note": q.get("relevance_note"),
        "strategies": per_strategy,
        "contrasts": contrasts,
        "vector_top5": ids_of(vector_deep)[:top_k],
        "vector_latency_ms": round(vector_ms, 2),
    }


def summarize(rows: list[dict[str, Any]], strategy: str) -> dict[str, Any]:
    recalls, precs, hits, mrrs, lats = [], [], [], [], []
    class_counts: Counter = Counter()
    chunk_class: Counter = Counter()
    for row in rows:
        s = row["strategies"][strategy]
        if s["recall@5"] is not None:
            recalls.append(s["recall@5"])
        if s["precision@5"] is not None:
            precs.append(s["precision@5"])
        if s["hit@5"] is not None:
            hits.append(s["hit@5"])
        if s["mrr"] is not None:
            mrrs.append(s["mrr"])
        lats.append(s["latency_ms"])
        class_counts[s["query_miss_class"]] += 1
        for ch in s["relevant_chunks"]:
            chunk_class[ch["class"]] += 1

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "n_queries": len(rows),
        "mean_recall@5": mean(recalls),
        "mean_precision@5": mean(precs),
        "mean_hit@5": mean(hits),
        "mrr": mean(mrrs),
        "mean_latency_ms": mean(lats),
        "query_miss_class_counts": dict(class_counts),
        "chunk_miss_class_counts": dict(chunk_class),
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# Retrieval error analysis",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Answerable labelled queries: `{report['n_queries']}`",
        f"- Corpus chunks: `{report['corpus']['n_chunks']}`",
        f"- top_k=`{report['top_k']}`, deep_k=`{report['deep_k']}`, "
        f"candidate_k=`{report['candidate_k']}`",
        "",
        "## Aggregate metrics",
        "",
        "| Strategy | R@5 | P@5 | Hit@5 | MRR | Latency ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in report["summary"]:
        s = report["summary"][name]
        lines.append(
            f"| {name} | {s.get('mean_recall@5')} | {s.get('mean_precision@5')} | "
            f"{s.get('mean_hit@5')} | {s.get('mrr')} | {s.get('mean_latency_ms')} |"
        )

    lines.extend(["", "## Miss-class counts (query-level)", ""])
    lines.append("| Strategy | full_hit | ranking | candidate_generation | questionable_label |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, s in report["summary"].items():
        c = s.get("query_miss_class_counts") or {}
        lines.append(
            f"| {name} | {c.get('full_hit', 0)} | {c.get('ranking', 0)} | "
            f"{c.get('candidate_generation', 0)} | {c.get('questionable_label', 0)} |"
        )

    lines.extend(["", "## Miss-class counts (chunk-level)", ""])
    lines.append("| Strategy | hit | ranking | candidate_generation | questionable_label |")
    lines.append("|---|---:|---:|---:|---:|")
    for name, s in report["summary"].items():
        c = s.get("chunk_miss_class_counts") or {}
        lines.append(
            f"| {name} | {c.get('hit', 0)} | {c.get('ranking', 0)} | "
            f"{c.get('candidate_generation', 0)} | {c.get('questionable_label', 0)} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation guide",
            "",
            "- **candidate_generation**: labelled chunk never enters BM25∪vector "
            "(or BM25 deep list). RRF tuning alone cannot recover it.",
            "- **ranking**: chunk is in the pool / deep list but outside top-5. "
            "RRF `k0`, candidate_k, or reranking can help.",
            "- **questionable_label**: weak lexical overlap and absent from pool; "
            "review label before tuning retrieval.",
            "",
            "## RRF vs BM25 contrasts",
            "",
        ]
    )
    bm25_win = sum(len(r["contrasts"]["bm25_hits_hybrid_misses"]) for r in report["per_query"])
    hybrid_win = sum(len(r["contrasts"]["hybrid_hits_bm25_misses"]) for r in report["per_query"])
    all_miss = sum(len(r["contrasts"]["all_miss_top5"]) for r in report["per_query"])
    lines.append(f"- Relevant chunks BM25@5 hits but hybrid@5 misses: `{bm25_win}`")
    lines.append(f"- Relevant chunks hybrid@5 hits but BM25@5 misses: `{hybrid_win}`")
    lines.append(f"- Relevant chunks missed by all strategies @5: `{all_miss}`")
    if any("hybrid_hits_rerank_drops" in r["contrasts"] for r in report["per_query"]):
        drops = sum(len(r["contrasts"].get("hybrid_hits_rerank_drops") or []) for r in report["per_query"])
        recovers = sum(len(r["contrasts"].get("rerank_recovers") or []) for r in report["per_query"])
        lines.append(f"- Relevant chunks hybrid@5 hits that rerank drops: `{drops}`")
        lines.append(f"- Relevant chunks rerank recovers vs hybrid@5: `{recovers}`")

    lines.extend(["", "## Per-query detail", ""])
    for row in report["per_query"]:
        lines.append(f"### {row['query_id']} ({row.get('question_type')})")
        lines.append("")
        lines.append(f"- Q: {row['question']}")
        lines.append(
            f"- n_relevant: `{row['n_relevant']}` -> `{', '.join(row['relevant_chunk_ids'])}`"
        )
        if row.get("relevance_note"):
            lines.append(f"- Label note: {row['relevance_note']}")
        for name, s in row["strategies"].items():
            lines.append(
                f"- **{name}**: R@5={s['recall@5']} Hit@5={s['hit@5']} "
                f"MRR={s['mrr']} class=`{s['query_miss_class']}` "
                f"lat={s['latency_ms']}ms"
            )
            for ch in s["relevant_chunks"]:
                if ch["class"] != "hit":
                    lines.append(
                        f"  - miss `{ch['chunk_id']}`: class=`{ch['class']}` "
                        f"rank={ch['rank']} overlap={ch['lexical_overlap']} "
                        f"in_pool={ch['in_pool']}"
                    )
        c = row["contrasts"]
        if c["bm25_hits_hybrid_misses"]:
            lines.append(f"- BM25>hybrid: `{c['bm25_hits_hybrid_misses']}`")
        if c["hybrid_hits_bm25_misses"]:
            lines.append(f"- hybrid>BM25: `{c['hybrid_hits_bm25_misses']}`")
        if c.get("hybrid_hits_rerank_drops"):
            lines.append(f"- rerank drops: `{c['hybrid_hits_rerank_drops']}`")
        if c.get("rerank_recovers"):
            lines.append(f"- rerank recovers: `{c['rerank_recovers']}`")
        if c["all_miss_top5"]:
            lines.append(f"- all miss @5: `{c['all_miss_top5']}`")
        lines.append("")

    lines.extend(["", "## Recommendation", ""])
    for item in report.get("recommendations", []):
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_recommendations(summary: dict[str, Any], contrasts: dict[str, int]) -> list[str]:
    recs: list[str] = []
    hybrid = summary.get("hybrid_rrf") or {}
    bm25 = summary.get("bm25") or {}
    hq = hybrid.get("query_miss_class_counts") or {}
    hc = hybrid.get("chunk_miss_class_counts") or {}
    ranking = hq.get("ranking", 0) + hc.get("ranking", 0)
    cand = hq.get("candidate_generation", 0) + hc.get("candidate_generation", 0)
    quest = hq.get("questionable_label", 0) + hc.get("questionable_label", 0)

    if cand > ranking and cand > 0:
        recs.append(
            "Candidate-generation failures dominate hybrid misses -> prefer query "
            "expansion / larger BM25+vector pools before RRF k0 tuning."
        )
    elif ranking > cand and ranking > 0:
        recs.append(
            "Ranking failures dominate -> RRF k0 / candidate_k sweeps and reranking "
            "are justified; keep BM25 as the latency baseline."
        )
    else:
        recs.append(
            "Mixed candidate and ranking failures -> try modestly larger candidate "
            "pools first, then a small RRF k0 grid."
        )

    if contrasts.get("bm25_hits_hybrid_misses", 0) > contrasts.get("hybrid_hits_bm25_misses", 0):
        recs.append(
            "BM25 uniquely recovers more relevant top-5 hits than hybrid -> hybrid "
            "fusion is diluting BM25; try smaller RRF k0 or BM25-weighted fusion."
        )
    if contrasts.get("hybrid_hits_rerank_drops", 0) > contrasts.get("rerank_recovers", 0):
        recs.append(
            "Reranker drops more relevant hits than it recovers -> do not treat "
            "rerank as default; measure quality/latency trade-off explicitly."
        )
    if quest > 0:
        recs.append(
            f"Flagged {quest} questionable-label chunk instances (weak overlap + "
            "absent from pool); review before further retrieval tuning."
        )
    recs.append(
        f"Current means — BM25 R@5={bm25.get('mean_recall@5')}, "
        f"hybrid R@5={hybrid.get('mean_recall@5')}, "
        f"latencies BM25={bm25.get('mean_latency_ms')}ms / "
        f"hybrid={hybrid.get('mean_latency_ms')}ms."
    )
    return recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--deep-k", type=int, default=50)
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--skip-rerank", action="store_true")
    args = parser.parse_args()

    dataset = load_json(EVAL_PATH)
    eligible = [
        q
        for q in dataset
        if q.get("answerable", True) and (q.get("relevant_chunk_ids") or [])
    ]
    print(f"Eligible answerable labelled queries: {len(eligible)}")
    print("Building corpus ...")
    chunks, corpus_meta = build_chunks()
    chunk_by_id = {c["chunk_id"]: c for c in chunks}

    hybrid = HybridSearch()
    hybrid.add_chunks(chunks)
    reranker = None
    if not args.skip_rerank:
        print("Loading reranker ...")
        reranker = ResearchReranker(device="cpu")

    rows = []
    for q in eligible:
        print(f"  analyze {q['query_id']} ...")
        rows.append(
            analyze_query(
                q,
                hybrid,
                chunk_by_id,
                top_k=args.top_k,
                deep_k=args.deep_k,
                candidate_k=args.candidate_k,
                reranker=reranker,
            )
        )

    strategy_names = ["bm25", "hybrid_rrf"] + (
        ["hybrid_rrf_rerank"] if reranker is not None else []
    )
    summary = {name: summarize(rows, name) for name in strategy_names}
    contrast_totals = {
        "bm25_hits_hybrid_misses": sum(
            len(r["contrasts"]["bm25_hits_hybrid_misses"]) for r in rows
        ),
        "hybrid_hits_bm25_misses": sum(
            len(r["contrasts"]["hybrid_hits_bm25_misses"]) for r in rows
        ),
        "all_miss_top5": sum(len(r["contrasts"]["all_miss_top5"]) for r in rows),
        "hybrid_hits_rerank_drops": sum(
            len(r["contrasts"].get("hybrid_hits_rerank_drops") or []) for r in rows
        ),
        "rerank_recovers": sum(
            len(r["contrasts"].get("rerank_recovers") or []) for r in rows
        ),
    }
    recommendations = build_recommendations(summary, contrast_totals)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "dataset": str(EVAL_PATH.relative_to(ROOT)),
        "n_queries": len(rows),
        "corpus": corpus_meta,
        "top_k": args.top_k,
        "deep_k": args.deep_k,
        "candidate_k": args.candidate_k,
        "summary": summary,
        "contrast_totals": contrast_totals,
        "recommendations": recommendations,
        "per_query": rows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"retrieval_error_analysis_{stamp}.json"
    md_path = OUT_DIR / f"retrieval_error_analysis_{stamp}.md"
    latest_json = OUT_DIR / "retrieval_error_analysis_latest.json"
    latest_md = OUT_DIR / "retrieval_error_analysis_latest.md"
    payload = json.dumps(report, indent=2) + "\n"
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    write_markdown(report, md_path)
    write_markdown(report, latest_md)

    print("\n=== Summary ===")
    for name, s in summary.items():
        print(
            f"{name}: R@5={s['mean_recall@5']} Hit@5={s['mean_hit@5']} "
            f"MRR={s['mrr']} classes={s['query_miss_class_counts']}"
        )
    print("Recommendations:")
    for rec in recommendations:
        print(f"  - {rec}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
