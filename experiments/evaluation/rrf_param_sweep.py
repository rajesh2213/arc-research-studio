"""Controlled RRF / query-expansion sweep after retrieval error analysis.

Varies one primary knob at a time relative to baseline hybrid (k0=60,
candidate_k=20, equal weights, no expansion). Keeps BM25 as the fast baseline
and optionally measures one rerank configuration for latency comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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
from retrieval.hybrid_search import HybridSearch  # noqa: E402
from retrieval.reranker import ResearchReranker  # noqa: E402

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
OUT_DIR = ROOT / "experiments" / "evaluation"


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
    return all_chunks, {
        "n_papers": len(papers),
        "n_chunks": len(all_chunks),
        "chunks_per_paper": per_paper,
    }


def eval_strategy(
    dataset: list[dict[str, Any]],
    search_fn: Callable[[str, int], list[dict[str, Any]]],
    *,
    top_k: int = 5,
) -> dict[str, Any]:
    recalls, precs, hits, mrrs, lats = [], [], [], [], []
    per_query = []
    for q in dataset:
        relevant = set(q.get("relevant_chunk_ids") or [])
        if not relevant:
            continue
        t0 = time.perf_counter()
        hits_list = search_fn(q["question"], top_k)
        lat = (time.perf_counter() - t0) * 1000.0
        ids = [h["chunk_id"] for h in hits_list if h.get("chunk_id")]
        r = recall_at_k(ids, relevant, k=top_k)
        p = precision_at_k(ids, relevant, k=top_k)
        h = hit_at_k(ids, relevant, k=top_k)
        m = reciprocal_rank(ids, relevant)
        if r is not None:
            recalls.append(r)
        if p is not None:
            precs.append(p)
        if h is not None:
            hits.append(h)
        if m is not None:
            mrrs.append(m)
        lats.append(lat)
        per_query.append(
            {
                "query_id": q["query_id"],
                "recall@5": r,
                "precision@5": p,
                "hit@5": h,
                "mrr": m,
                "latency_ms": round(lat, 2),
                "retrieved": ids[:top_k],
            }
        )

    def mean(xs: list[float]) -> float | None:
        return sum(xs) / len(xs) if xs else None

    return {
        "n_scored": len(recalls),
        "mean_recall@5": mean(recalls),
        "mean_precision@5": mean(precs),
        "mean_hit@5": mean(hits),
        "mrr": mean(mrrs),
        "mean_latency_ms": round(mean(lats) or 0.0, 2),
        "per_query": per_query,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-rerank", action="store_true")
    parser.add_argument("--candidate-k-default", type=int, default=20)
    args = parser.parse_args()

    dataset = [
        q
        for q in load_json(EVAL_PATH)
        if q.get("answerable", True) and (q.get("relevant_chunk_ids") or [])
    ]
    print(f"Eligible queries: {len(dataset)}")
    print("Building corpus ...")
    chunks, corpus_meta = build_chunks()
    hybrid = HybridSearch()
    hybrid.add_chunks(chunks)

    configs: list[dict[str, Any]] = [
        {"name": "bm25", "kind": "bm25"},
        {
            "name": "hybrid_baseline_k0=60_ck=20",
            "kind": "hybrid",
            "k0": 60,
            "candidate_k": args.candidate_k_default,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": False,
        },
                                      
        {
            "name": "hybrid_k0=10_ck=20",
            "kind": "hybrid",
            "k0": 10,
            "candidate_k": 20,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": False,
        },
        {
            "name": "hybrid_k0=30_ck=20",
            "kind": "hybrid",
            "k0": 30,
            "candidate_k": 20,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": False,
        },
        {
            "name": "hybrid_k0=90_ck=20",
            "kind": "hybrid",
            "k0": 90,
            "candidate_k": 20,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": False,
        },
                                      
        {
            "name": "hybrid_k0=60_ck=10",
            "kind": "hybrid",
            "k0": 60,
            "candidate_k": 10,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": False,
        },
        {
            "name": "hybrid_k0=60_ck=40",
            "kind": "hybrid",
            "k0": 60,
            "candidate_k": 40,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": False,
        },
                                                                           
        {
            "name": "hybrid_k0=60_ck=20_bm25w=1.5",
            "kind": "hybrid",
            "k0": 60,
            "candidate_k": 20,
            "bm25_weight": 1.5,
            "vector_weight": 1.0,
            "expand": False,
        },
        {
            "name": "hybrid_k0=30_ck=20_bm25w=1.5",
            "kind": "hybrid",
            "k0": 30,
            "candidate_k": 20,
            "bm25_weight": 1.5,
            "vector_weight": 1.0,
            "expand": False,
        },
                               
        {
            "name": "hybrid_k0=60_ck=20_expand",
            "kind": "hybrid",
            "k0": 60,
            "candidate_k": 20,
            "bm25_weight": 1.0,
            "vector_weight": 1.0,
            "expand": True,
        },
                                           
        {
            "name": "hybrid_k0=30_ck=40_bm25w=1.5_expand",
            "kind": "hybrid",
            "k0": 30,
            "candidate_k": 40,
            "bm25_weight": 1.5,
            "vector_weight": 1.0,
            "expand": True,
        },
    ]

    results: dict[str, Any] = {}
    for cfg in configs:
        name = cfg["name"]
        print(f"  eval {name} ...")
        if cfg["kind"] == "bm25":

            def fn(q: str, k: int, _h=hybrid) -> list[dict[str, Any]]:
                return _h.search_bm25(q, top_k=k)

        else:

            def fn(  # noqa: B023
                q: str,
                k: int,
                _h=hybrid,
                _cfg=cfg,
            ) -> list[dict[str, Any]]:
                return _h.search_hybrid(
                    q,
                    top_k=k,
                    candidate_k=_cfg["candidate_k"],
                    k0=_cfg["k0"],
                    bm25_weight=_cfg["bm25_weight"],
                    vector_weight=_cfg["vector_weight"],
                    expand=_cfg["expand"],
                )

        results[name] = {"config": cfg, **eval_strategy(dataset, fn)}

    rerank_result = None
    if args.with_rerank:
        print("Loading reranker ...")
        reranker = ResearchReranker(device="cpu")
                                                                        
        best_hybrid_name = max(
            (n for n in results if n.startswith("hybrid_")),
            key=lambda n: (
                results[n].get("mean_recall@5") or 0.0,
                results[n].get("mrr") or 0.0,
            ),
        )
        best_cfg = results[best_hybrid_name]["config"]
        print(f"  rerank on pool from {best_hybrid_name}")

        def rerank_fn(q: str, k: int, _h=hybrid, _r=reranker, _c=best_cfg):
            return _h.search_hybrid_reranked(
                q,
                top_k=k,
                candidate_k=_c.get("candidate_k", 20),
                reranker=_r,
                k0=_c.get("k0", 60),
                bm25_weight=_c.get("bm25_weight", 1.0),
                vector_weight=_c.get("vector_weight", 1.0),
                expand=_c.get("expand", False),
            )

        rerank_result = {
            "config": {
                "name": f"rerank_over_{best_hybrid_name}",
                "pool_config": best_cfg,
            },
            **eval_strategy(dataset, rerank_fn),
        }
        results[f"rerank_over_{best_hybrid_name}"] = rerank_result

    baseline = results["hybrid_baseline_k0=60_ck=20"]
    bm25 = results["bm25"]
    ranked = sorted(
        (
            (n, r)
            for n, r in results.items()
            if n != "bm25" and not n.startswith("rerank_")
        ),
        key=lambda item: (
            item[1].get("mean_recall@5") or 0.0,
            item[1].get("mrr") or 0.0,
        ),
        reverse=True,
    )
    best_name, best = ranked[0]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "n_queries": len(dataset),
        "corpus": corpus_meta,
        "error_analysis_basis": (
            "hybrid misses dominated by ranking failures; BM25 uniquely recovered "
            "more top-5 relevant hits than default hybrid (9 vs 6)."
        ),
        "baseline_hybrid": {
            "name": "hybrid_baseline_k0=60_ck=20",
            "mean_recall@5": baseline.get("mean_recall@5"),
            "mrr": baseline.get("mrr"),
            "mean_latency_ms": baseline.get("mean_latency_ms"),
        },
        "bm25_baseline": {
            "mean_recall@5": bm25.get("mean_recall@5"),
            "mrr": bm25.get("mrr"),
            "mean_latency_ms": bm25.get("mean_latency_ms"),
        },
        "best_hybrid": {
            "name": best_name,
            "mean_recall@5": best.get("mean_recall@5"),
            "mrr": best.get("mrr"),
            "mean_precision@5": best.get("mean_precision@5"),
            "mean_hit@5": best.get("mean_hit@5"),
            "mean_latency_ms": best.get("mean_latency_ms"),
            "delta_recall@5_vs_baseline": (
                (best.get("mean_recall@5") or 0)
                - (baseline.get("mean_recall@5") or 0)
            ),
            "delta_recall@5_vs_bm25": (
                (best.get("mean_recall@5") or 0) - (bm25.get("mean_recall@5") or 0)
            ),
            "config": best.get("config"),
        },
        "configurations": {
            name: {
                k: v
                for k, v in row.items()
                if k != "per_query"
            }
            for name, row in results.items()
        },
        "per_configuration_queries": {
            name: row.get("per_query") for name, row in results.items()
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"rrf_param_sweep_{stamp}.json"
    md_path = OUT_DIR / f"rrf_param_sweep_{stamp}.md"
    latest_json = OUT_DIR / "rrf_param_sweep_latest.json"
    latest_md = OUT_DIR / "rrf_param_sweep_latest.md"

    lines = [
        "# RRF / query-expansion parameter sweep",
        "",
        f"- Generated: `{stamp}`",
        f"- Queries: `{len(dataset)}` answerable labelled",
        f"- Basis: {report['error_analysis_basis']}",
        "",
        "## Results",
        "",
        "| Config | R@5 | P@5 | Hit@5 | MRR | Latency ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in results.items():
        lines.append(
            f"| {name} | {row.get('mean_recall@5')} | {row.get('mean_precision@5')} | "
            f"{row.get('mean_hit@5')} | {row.get('mrr')} | {row.get('mean_latency_ms')} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- Best hybrid config: `{best_name}`",
            f"- R@5={best.get('mean_recall@5')} "
            f"(delta vs hybrid baseline "
            f"{report['best_hybrid']['delta_recall@5_vs_baseline']:+.4f}; "
            f"vs BM25 {report['best_hybrid']['delta_recall@5_vs_bm25']:+.4f})",
            f"- Latency: BM25 `{bm25.get('mean_latency_ms')}ms`, "
            f"best hybrid `{best.get('mean_latency_ms')}ms`",
        ]
    )
    if rerank_result:
        lines.append(
            f"- Rerank over best hybrid: R@5={rerank_result.get('mean_recall@5')} "
            f"lat={rerank_result.get('mean_latency_ms')}ms"
        )
    lines.append(
        "- Prefer BM25 when latency << 10ms is required; use tuned hybrid when "
        "R@5/MRR gains justify ~20-50ms; use rerank only if quality gain offsets "
        "multi-second CPU cost."
    )

    payload = json.dumps(report, indent=2) + "\n"
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    md = "\n".join(lines) + "\n"
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")

    print("\n=== Sweep summary ===")
    for name, row in results.items():
        print(
            f"{name}: R@5={row.get('mean_recall@5')} MRR={row.get('mrr')} "
            f"lat={row.get('mean_latency_ms')}"
        )
    print(f"Best hybrid: {best_name}")
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
