"""Compare four retrieval strategies on research_eval.json and optional answer checks.

Timing boundary
---------------
- Retrieval latency: question → top_k hits only (excludes corpus build / encoder init
  after the shared index is warm).
- End-to-end latency: retrieval + answer generation (+ optional judges when enabled).
Cold-start model loads are reported separately under ``init_latency_ms``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.answer_evaluator import AnswerEvaluator
from evaluation.rag_evaluator import RagEvaluator
from ingestion.chunker import chunk_pages
from ingestion.pdf_extractor import extract_pdf
from rag.answerer import answer_question, parse_rag_response
from retrieval.hybrid_search import HybridSearch
from retrieval.reranker import ResearchReranker

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
OUT_DIR = ROOT / "experiments" / "evaluation"

TOP_K = 5
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64
STRATEGIES = ("vector", "bm25", "hybrid_rrf", "hybrid_rrf_rerank")


class EvidenceBoundStub:
    """Deterministic evidence-bound answerer for offline e2e checks."""

    def generate(
        self,
        prompt: str | None = None,
        *,
        messages: list[dict[str, str]] | None = None,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str:
        user = ""
        if messages:
            for message in messages:
                if message.get("role") == "user":
                    user = message.get("content") or ""
                    break
        elif prompt:
            user = prompt

        if "evidence:\n" not in user:
            return json.dumps(
                {
                    "answer": "Retrieved evidence is insufficient.",
                    "citations": [],
                    "reported_findings": [],
                    "interpretation": [],
                    "evidence_sufficient": False,
                    "evidence_gaps": ["No evidence block"],
                    "disagreements": [],
                }
            )
        question_part, evidence_part = user.split("evidence:\n", 1)
        question = question_part.replace("question:\n", "", 1).strip().lower()
        if evidence_part.strip() == "(no retrieved passages)":
            return json.dumps(
                {
                    "answer": "Retrieved evidence is insufficient.",
                    "citations": [],
                    "reported_findings": [],
                    "interpretation": [],
                    "evidence_sufficient": False,
                    "evidence_gaps": ["No retrieved passages"],
                    "disagreements": [],
                }
            )

        import re

        blocks = []
        for piece in re.split(r"\n\n(?=\[\d+\])", evidence_part.strip()):
            header, _, body = piece.partition("\n")
            m_paper = re.search(r"paper_ref=('([^']*)'|\"([^\"]*)\")", header)
            m_chunk = re.search(r"chunk_id=('([^']*)'|\"([^\"]*)\")", header)
            m_pages = re.search(r"pages=([0-9]+)-([0-9]+)", header)
            paper_ref = (m_paper.group(2) or m_paper.group(3)) if m_paper else "unknown"
            chunk_id = (m_chunk.group(2) or m_chunk.group(3)) if m_chunk else "unknown"
            page_start = int(m_pages.group(1)) if m_pages else 0
            page_end = int(m_pages.group(2)) if m_pages else 0
            blocks.append(
                {
                    "paper_ref": paper_ref,
                    "chunk_id": chunk_id,
                    "page_start": page_start,
                    "page_end": page_end,
                    "text": body.strip(),
                }
            )

        q_toks = set(re.findall(r"[a-z0-9]+", question))
        stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "how", "what", "does"}
        q_toks = {t for t in q_toks if len(t) > 2 and t not in stop}
        scored = []
        for b in blocks:
            overlap = len(q_toks & set(re.findall(r"[a-z0-9]+", b["text"].lower())))
            scored.append((overlap, b))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored or scored[0][0] < 2:
            return json.dumps(
                {
                    "answer": "The retrieved passages do not contain sufficient evidence.",
                    "citations": [],
                    "reported_findings": [],
                    "interpretation": [],
                    "evidence_sufficient": False,
                    "evidence_gaps": ["No lexical support in retrieved passages"],
                    "disagreements": [],
                }
            )
        best = scored[0][1]
        citation = {
            "paper_ref": best["paper_ref"],
            "chunk_id": best["chunk_id"],
            "page_start": best["page_start"],
            "page_end": best["page_end"],
            "support": best["text"][:220],
        }
        finding = best["text"]
        return json.dumps(
            {
                "answer": f"According to {best['paper_ref']} ({best['chunk_id']}): {finding[:400]}",
                "citations": [citation],
                "reported_findings": [finding[:500]],
                "interpretation": [],
                "evidence_sufficient": True,
                "evidence_gaps": [],
                "disagreements": [],
            }
        )


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def validate_dataset(
    dataset: list[dict[str, Any]],
    chunk_ids: set[str],
    paper_ids: set[str],
) -> dict[str, Any]:
    errors: list[str] = []
    ids = [q["query_id"] for q in dataset]
    if len(ids) != len(set(ids)):
        errors.append("duplicate query_id values")
    type_counts: dict[str, int] = {}
    for q in dataset:
        qtype = q.get("question_type") or "unknown"
        type_counts[qtype] = type_counts.get(qtype, 0) + 1
        for cid in q.get("relevant_chunk_ids") or []:
            if cid not in chunk_ids:
                errors.append(f"{q['query_id']}: unknown chunk_id {cid}")
        for pid in q.get("expected_citations") or []:
            if pid not in paper_ids:
                errors.append(f"{q['query_id']}: unknown paper_id {pid}")
        if q.get("answerable") and not (q.get("relevant_chunk_ids") or []):
            errors.append(f"{q['query_id']}: answerable but empty relevant_chunk_ids")
        if q.get("answerable") is False and (q.get("relevant_chunk_ids") or []):
            errors.append(f"{q['query_id']}: unanswerable but has relevant_chunk_ids")
    return {
        "valid": not errors,
        "n_questions": len(dataset),
        "type_counts": type_counts,
        "errors": errors,
    }


def build_chunks() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    papers = load_json(PAPERS_PATH)
    all_chunks: list[dict[str, Any]] = []
    per_paper: dict[str, int] = {}
    for paper in papers:
        pdf_path = ROOT / paper["pdf_path"]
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
        per_paper[paper["id"]] = len(chunks)
        print(f"  {paper['id']}: {len(chunks)} chunks")
    meta = {
        "n_papers": len(papers),
        "n_chunks": len(all_chunks),
        "chunks_per_paper": per_paper,
        "chunk_size": CHUNK_SIZE,
        "overlap": CHUNK_OVERLAP,
        "papers_path": str(PAPERS_PATH.relative_to(ROOT)),
    }
    return all_chunks, meta


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# ARC retrieval comparison",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Dataset: `{report['dataset']['path']}` ({report['dataset']['n_questions']} questions)",
        f"- Corpus chunks: `{report['corpus']['n_chunks']}`",
        f"- Eligible (non-empty labels): `{report['retrieval']['eligible_query_count']}`",
        f"- Excluded (empty labels): `{report['retrieval']['excluded_query_count']}`",
        "",
        "## Retrieval summary (top_k=5)",
        "",
        "| Strategy | Recall@5 | Precision@5 | MRR | Mean latency ms | Failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in STRATEGIES:
        s = report["retrieval"]["summary"].get(name, {})
        lines.append(
            "| {name} | {r} | {p} | {m} | {lat} | {f} |".format(
                name=name,
                r=s.get("mean_recall@5"),
                p=s.get("mean_precision@5"),
                m=s.get("mrr"),
                lat=s.get("mean_latency_ms"),
                f=sum(
                    1
                    for row in report["retrieval"]["per_query"]
                    if row["retriever"] == name and row.get("error")
                ),
            )
        )
    lines.extend(
        [
            "",
            "## Answer evaluation",
            "",
            f"- Answerer: `{report['answer']['answerer']}`",
            f"- Status: `{report['answer']['status']}`",
            f"- Notes: {report['answer'].get('notes')}",
            "",
            "## Limitations",
            "",
        ]
    )
    for item in report.get("limitations", []):
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def maybe_run_llm_judges(
    enabled: bool,
    sample: list[dict[str, Any]],
) -> dict[str, Any]:
    if not enabled:
        return {
            "status": "not_run",
            "reason": "Pass --with-llm-judges to enable RAGAS/contradiction API eval",
            "results": [],
        }
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("ARC_EVAL_MODEL"):
        return {
            "status": "blocked",
            "reason": "OPENAI_API_KEY or ARC_EVAL_MODEL missing",
            "results": [],
        }

    results: list[dict[str, Any]] = []
    ragas = None
    judge = None
    blocked_parts: list[str] = []
    try:
        from evaluation.ragas_evaluator import RagasAnswerEvaluator

        ragas = RagasAnswerEvaluator()
    except Exception as exc:  # noqa: BLE001
        blocked_parts.append(f"ragas:{type(exc).__name__}: {exc}")
    try:
        from evaluation.contradiction_judge import ContradictionJudge

        judge = ContradictionJudge()
    except Exception as exc:  # noqa: BLE001
        blocked_parts.append(f"contradiction:{type(exc).__name__}: {exc}")

    if ragas is None and judge is None:
        return {
            "status": "blocked",
            "reason": "; ".join(blocked_parts),
            "results": [],
        }

    for row in sample:
        entry: dict[str, Any] = {"query_id": row["query_id"], "strategy": row["strategy"]}
        if ragas is None:
            entry["ragas"] = {
                "status": "blocked",
                "error": next((p for p in blocked_parts if p.startswith("ragas:")), None),
                "faithfulness": None,
                "answer_relevancy": None,
            }
        else:
            entry["ragas"] = await ragas.evaluate_one(
                row["question"], row["answer"], row["hits"]
            )
        if row.get("run_contradiction"):
            if judge is None:
                entry["contradiction"] = {
                    "status": "blocked",
                    "error": next(
                        (p for p in blocked_parts if p.startswith("contradiction:")),
                        None,
                    ),
                }
            else:
                try:
                    entry["contradiction"] = await judge.evaluate(
                        row["question"], row["answer"], row["hits"]
                    )
                    entry["contradiction"]["status"] = "ok"
                except Exception as exc:  # noqa: BLE001
                    entry["contradiction"] = {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        results.append(entry)

    status = "ok" if not blocked_parts else "partial"
    return {"status": status, "blocked": blocked_parts, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--with-llm-judges",
        action="store_true",
        help="Run RAGAS + contradiction judge on a small sample (requires API key)",
    )
    parser.add_argument("--skip-answers", action="store_true")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")

    dataset = load_json(EVAL_PATH)
    papers = load_json(PAPERS_PATH)
    paper_ids = {p["id"] for p in papers}

    print("Building corpus from papers.json + PDFs ...")
    init_start = time.perf_counter()
    chunks, corpus_meta = build_chunks()
    chunk_ids = {c["chunk_id"] for c in chunks}

    validation = validate_dataset(dataset, chunk_ids, paper_ids)
    print(
        f"Dataset validation: valid={validation['valid']} "
        f"n={validation['n_questions']} types={validation['type_counts']}"
    )
    if validation["errors"]:
        print("Validation errors:")
        for err in validation["errors"][:20]:
            print(f"  - {err}")
        if not validation["valid"]:
            raise SystemExit(1)

    print("Loading hybrid indexes ...")
    hybrid = HybridSearch()
    hybrid.add_chunks(chunks)
    print("Loading cross-encoder reranker (CPU) ...")
    reranker = ResearchReranker(device="cpu")
    hybrid.reranker = reranker
    init_latency_ms = (time.perf_counter() - init_start) * 1000.0

    strategy_fns = {
        "vector": hybrid.search_vector,
        "bm25": hybrid.search_bm25,
        "hybrid_rrf": hybrid.search_hybrid,
        "hybrid_rrf_rerank": lambda q, k: hybrid.search_hybrid_reranked(
            q, top_k=k, reranker=reranker
        ),
    }

    evaluator = RagEvaluator(strategy_fns, ks=(TOP_K,))
    print(f"\nEvaluating retrieval on {len(dataset)} questions ...")
    retrieval_report = evaluator.evaluate(dataset, top_k=TOP_K)

    answer_report: dict[str, Any] = {
        "status": "skipped" if args.skip_answers else "ok",
        "answerer": "EvidenceBoundStub",
        "notes": (
            "Deterministic evidence-bound stub (not a fine-tuned research LM). "
            "RAGAS/contradiction require --with-llm-judges."
        ),
        "per_query": [],
        "summary": {},
    }
    llm_sample: list[dict[str, Any]] = []

    if not args.skip_answers:
        answerer = EvidenceBoundStub()
        answer_eval = AnswerEvaluator()
        strategy_stats: dict[str, dict[str, Any]] = {
            name: {
                "n": 0,
                "citation_validity": [],
                "coverage": [],
                "abstention_correct": 0,
                "supported_ratio": [],
                "e2e_latency_ms": [],
                "zero_claim": 0,
            }
            for name in STRATEGIES
        }

                                                                                          
        hits_by_key = {
            (row["query_id"], row["retriever"]): row
            for row in retrieval_report["per_query"]
        }

        for q in dataset:
            for name in STRATEGIES:
                row = hits_by_key.get((q["query_id"], name))
                t0 = time.perf_counter()
                try:
                    hits = strategy_fns[name](q["question"], TOP_K)
                except Exception as exc:  # noqa: BLE001
                    answer_report["per_query"].append(
                        {
                            "query_id": q["query_id"],
                            "strategy": name,
                            "answerable": q.get("answerable"),
                            "question_type": q.get("question_type"),
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                result = answer_question(q["question"], hits, answerer)
                parsed = result.parsed or parse_rag_response(result.raw) or {}
                det = answer_eval.evaluate(
                    parsed,
                    retrieved_chunks=hits,
                    answerable=bool(q.get("answerable", True)),
                    corpus_paper_ids=paper_ids,
                )
                e2e_ms = (time.perf_counter() - t0) * 1000.0
                answer_report["per_query"].append(
                    {
                        "query_id": q["query_id"],
                        "strategy": name,
                        "answerable": q.get("answerable"),
                        "question_type": q.get("question_type"),
                        "e2e_latency_ms": round(e2e_ms, 2),
                        "retrieval_latency_ms": (row or {}).get("latency_ms"),
                        "answer_preview": str(parsed.get("answer", ""))[:200],
                        "deterministic": det,
                    }
                )
                stats = strategy_stats[name]
                stats["n"] += 1
                stats["e2e_latency_ms"].append(e2e_ms)
                cv = det["citation_correctness"].get("citation_validity")
                if cv is not None:
                    stats["citation_validity"].append(cv)
                cov = det["citation_coverage"].get("coverage")
                if cov is not None:
                    stats["coverage"].append(cov)
                if det["abstention"]["correct"]:
                    stats["abstention_correct"] += 1
                if det["claim_groundedness"]["zero_claim_answer"]:
                    stats["zero_claim"] += 1
                sr = det["claim_groundedness"].get("supported_ratio")
                if sr is not None:
                    stats["supported_ratio"].append(sr)

                if (
                    q.get("question_type") == "contradictory_evidence"
                    and name == "hybrid_rrf_rerank"
                ):
                    llm_sample.append(
                        {
                            "query_id": q["query_id"],
                            "strategy": name,
                            "question": q["question"],
                            "answer": str(parsed.get("answer") or ""),
                            "hits": hits,
                            "run_contradiction": True,
                        }
                    )
                elif (
                    args.with_llm_judges
                    and name == "hybrid_rrf"
                    and q.get("answerable")
                    and len(llm_sample) < 3
                ):
                    llm_sample.append(
                        {
                            "query_id": q["query_id"],
                            "strategy": name,
                            "question": q["question"],
                            "answer": str(parsed.get("answer") or ""),
                            "hits": hits,
                            "run_contradiction": False,
                        }
                    )

        summary = {}
        for name, stats in strategy_stats.items():
            n = stats["n"] or 1
            summary[name] = {
                "n_evaluated": stats["n"],
                "mean_citation_validity": (
                    sum(stats["citation_validity"]) / len(stats["citation_validity"])
                    if stats["citation_validity"]
                    else None
                ),
                "mean_citation_coverage": (
                    sum(stats["coverage"]) / len(stats["coverage"])
                    if stats["coverage"]
                    else None
                ),
                "abstention_accuracy": stats["abstention_correct"] / n if stats["n"] else None,
                "mean_supported_ratio": (
                    sum(stats["supported_ratio"]) / len(stats["supported_ratio"])
                    if stats["supported_ratio"]
                    else None
                ),
                "zero_claim_answers": stats["zero_claim"],
                "mean_e2e_latency_ms": (
                    round(sum(stats["e2e_latency_ms"]) / len(stats["e2e_latency_ms"]), 2)
                    if stats["e2e_latency_ms"]
                    else None
                ),
            }
        answer_report["summary"] = summary

    llm_report = asyncio.run(maybe_run_llm_judges(args.with_llm_judges, llm_sample))

    limitations = [
        "Empty relevant_chunk_ids queries are excluded from Recall/Precision/MRR (unscored), not scored as 0.",
        "Answer generation uses EvidenceBoundStub unless a research LM is wired in; stub answers are lexical/evidence-bound, not SFT quality.",
        "RAGAS and contradiction judge run only with --with-llm-judges and valid credentials; missing scores are null/not_run, not zero.",
        "Claim contradiction labels use a weak deterministic heuristic unless the LLM contradiction judge is enabled.",
        f"Init (PDF ingest + embed index + reranker load) took {round(init_latency_ms, 1)} ms and is excluded from per-query retrieval latency.",
    ]
    if not validation["valid"]:
        limitations.append("Dataset validation reported errors; see dataset.validation.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "top_k": TOP_K,
        "strategies": list(STRATEGIES),
        "dataset": {
            "path": str(EVAL_PATH.relative_to(ROOT)),
            "n_questions": len(dataset),
            "validation": validation,
        },
        "corpus": corpus_meta,
        "init_latency_ms": round(init_latency_ms, 2),
        "timing_boundary": {
            "retrieval": "per-query search after warm index",
            "e2e": "retrieval + answer generation (+ judges if enabled)",
            "excludes_from_per_query_retrieval": [
                "pdf extraction",
                "chunking",
                "embedding index build",
                "reranker weight load",
            ],
        },
        "versions": {
            "python": sys.version.split()[0],
            "arc_eval_model_env_set": bool(os.getenv("ARC_EVAL_MODEL")),
            "openai_api_key_env_set": bool(os.getenv("OPENAI_API_KEY")),
        },
        "retrieval": retrieval_report,
        "answer": answer_report,
        "llm_judges": llm_report,
        "limitations": limitations,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"compare_rag_report_{stamp}.json"
    md_path = OUT_DIR / f"compare_rag_report_{stamp}.md"
    latest_json = OUT_DIR / "compare_rag_report_latest.json"
    latest_md = OUT_DIR / "compare_rag_report_latest.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    latest_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_markdown(report, md_path)
    write_markdown(report, latest_md)

    print("\n=== Retrieval summary ===")
    for name in STRATEGIES:
        s = retrieval_report["summary"].get(name, {})
        print(
            f"{name}: R@5={s.get('mean_recall@5')} P@5={s.get('mean_precision@5')} "
            f"MRR={s.get('mrr')} latency_ms={s.get('mean_latency_ms')}"
        )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
