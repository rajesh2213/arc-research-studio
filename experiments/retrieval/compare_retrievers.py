"""Compare vector, BM25, hybrid RRF, and hybrid+rerank on the research PDF corpus."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ingestion.chunker import chunk_pages
from ingestion.pdf_extractor import extract_pdf
from retrieval.hybrid_search import HybridSearch
from retrieval.reranker import ResearchReranker

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
QUESTIONS_PATH = ROOT / "datasets" / "research" / "rag_eval_questions.json"
REPORT_PATH = ROOT / "experiments" / "retrieval" / "compare_report.json"

TOP_K = 5
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
STRATEGIES = ("vector", "bm25", "hybrid_rrf", "hybrid_rrf_rerank")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_chunks() -> list[dict[str, Any]]:
    papers = load_json(PAPERS_PATH)
    all_chunks: list[dict[str, Any]] = []
    for paper in papers:
        pdf_path = ROOT / paper["pdf_path"]
        if not pdf_path.is_file():
            raise FileNotFoundError(f"Missing PDF: {pdf_path}")
        extracted = extract_pdf(pdf_path)
        chunks = chunk_pages(
            paper["id"],
            extracted["pages"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
            strategy="fixed_size",
        )
        for chunk in chunks:
            chunk["paper_title"] = paper["title"]
        all_chunks.extend(chunks)
        print(f"  {paper['id']}: {len(chunks)} chunks")
    return all_chunks


def paper_hit_rate(hits: list[dict[str, Any]], expected_paper_ids: list[str]) -> float | None:
    if not expected_paper_ids:
        return None
    expected = set(expected_paper_ids)
    hit_papers = {h.get("paper_id") for h in hits}
    return 1.0 if expected & hit_papers else 0.0


def run_strategy(
    name: str,
    fn: Callable[[str, int], list[dict[str, Any]]],
    query: str,
    top_k: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    error: str | None = None
    hits: list[dict[str, Any]] = []
    try:
        hits = fn(query, top_k)
    except Exception as exc:  # noqa: BLE001 - report failure in comparison output
        error = f"{type(exc).__name__}: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000.0
    return {
        "strategy": name,
        "latency_ms": round(latency_ms, 2),
        "chunk_ids": [h.get("chunk_id") for h in hits],
        "paper_ids": [h.get("paper_id") for h in hits],
        "scores": [h.get("score") for h in hits],
        "error": error,
        "hits": [
            {
                "chunk_id": h.get("chunk_id"),
                "paper_id": h.get("paper_id"),
                "paper_title": h.get("paper_title"),
                "page_start": h.get("page_start"),
                "page_end": h.get("page_end"),
                "score": h.get("score"),
                "retrieval_method": h.get("retrieval_method"),
            }
            for h in hits
        ],
    }


def main() -> None:
    if not PAPERS_PATH.is_file():
        print(f"MISSING corpus catalog: {PAPERS_PATH}")
        sys.exit(1)
    if not QUESTIONS_PATH.is_file():
        print(f"MISSING evaluation questions: {QUESTIONS_PATH}")
        sys.exit(1)

    questions = load_json(QUESTIONS_PATH)
    print("Building corpus from papers.json + PDFs ...")
    chunks = build_chunks()
    print(f"Total chunks: {len(chunks)}")

                                                                                 
    has_chunk_qrels = any(
        isinstance(q.get("expected_chunk_ids"), list) and q.get("expected_chunk_ids")
        for q in questions
    )
    limitations = [
        "No chunk-level relevance judgments (qrels) in rag_eval_questions.json; "
        "only paper-level expected_paper_ids for answerable questions.",
        "Metrics reported: paper_hit@5 (1 if any top-5 hit matches expected paper_id).",
        "Unanswerable questions have empty expected_paper_ids; paper_hit is reported as null.",
    ]
    if not has_chunk_qrels:
        limitations.append(
            "Chunk-level Precision/Recall/nDCG cannot be computed without labeled chunk IDs."
        )

    print("Loading hybrid indexes (vector + BM25) ...")
    hybrid = HybridSearch()
    hybrid.add_chunks(chunks)

    print("Loading cross-encoder reranker (CPU) ...")
    reranker = ResearchReranker(device="cpu")
    hybrid.reranker = reranker

    strategy_fns: dict[str, Callable[[str, int], list[dict[str, Any]]]] = {
        "vector": hybrid.search_vector,
        "bm25": hybrid.search_bm25,
        "hybrid_rrf": hybrid.search_hybrid,
        "hybrid_rrf_rerank": lambda q, k: hybrid.search_hybrid_reranked(
            q, top_k=k, reranker=reranker
        ),
    }

    case_rows: list[dict[str, Any]] = []
    strategy_totals: dict[str, dict[str, Any]] = {
        name: {
            "paper_hits": 0,
            "paper_scored": 0,
            "failures": 0,
            "latency_ms": [],
        }
        for name in STRATEGIES
    }

    print(f"\nEvaluating {len(questions)} queries x {len(STRATEGIES)} strategies (top_k={TOP_K})\n")

    for case in questions:
        qid = case["id"]
        question = case["question"]
        expected = list(case.get("expected_paper_ids") or [])
        print(f"[{qid}] {question}")

        strategy_results: dict[str, Any] = {}
        for name in STRATEGIES:
            result = run_strategy(name, strategy_fns[name], question, TOP_K)
            hit = paper_hit_rate(
                [{"paper_id": pid} for pid in result["paper_ids"]],
                expected,
            )
            result["paper_hit"] = hit
            strategy_results[name] = result

            totals = strategy_totals[name]
            totals["latency_ms"].append(result["latency_ms"])
            if result["error"]:
                totals["failures"] += 1
                print(f"  {name}: FAIL {result['error']}")
            else:
                if hit is not None:
                    totals["paper_scored"] += 1
                    totals["paper_hits"] += int(hit)
                print(
                    f"  {name}: chunk_ids={result['chunk_ids']} "
                    f"paper_hit={hit} latency_ms={result['latency_ms']}"
                )

        case_rows.append(
            {
                "id": qid,
                "question": question,
                "answerable": case.get("answerable"),
                "expected_paper_ids": expected,
                "strategies": strategy_results,
            }
        )
        print()

    summary_strategies: dict[str, Any] = {}
    for name, totals in strategy_totals.items():
        scored = totals["paper_scored"]
        summary_strategies[name] = {
            "failures": totals["failures"],
            "paper_hit_at_5": (
                round(totals["paper_hits"] / scored, 4) if scored else None
            ),
            "paper_scored_queries": scored,
            "mean_latency_ms": (
                round(sum(totals["latency_ms"]) / len(totals["latency_ms"]), 2)
                if totals["latency_ms"]
                else None
            ),
        }

    report = {
        "top_k": TOP_K,
        "n_chunks": len(chunks),
        "n_questions": len(questions),
        "corpus": str(PAPERS_PATH.relative_to(ROOT)),
        "questions": str(QUESTIONS_PATH.relative_to(ROOT)),
        "limitations": limitations,
        "summary": summary_strategies,
        "cases": case_rows,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("=== Summary ===")
    for name, stats in summary_strategies.items():
        print(
            f"{name}: paper_hit@5={stats['paper_hit_at_5']} "
            f"mean_latency_ms={stats['mean_latency_ms']} "
            f"failures={stats['failures']}"
        )
    print("Limitations:")
    for item in limitations:
        print(f"  - {item}")
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
