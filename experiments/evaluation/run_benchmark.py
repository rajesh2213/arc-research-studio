"""Full ARC evaluation benchmark (retrieval @5/@10, real/stub answers, judges).

Does not overwrite historical compare_rag_report_*.json files; writes new
timestamped artifacts under experiments/evaluation/.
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
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.answer_evaluator import AnswerEvaluator
from evaluation.contradiction_subset import contradiction_cases
from evaluation.rag_evaluator import RagEvaluator
from ingestion.chunker import chunk_pages
from ingestion.pdf_extractor import extract_pdf
from rag.answerer import answer_question, parse_rag_response
from rag.stub_answerer import EvidenceBoundStub
from retrieval.hybrid_search import TUNED_HYBRID, HybridSearch
from retrieval.reranker import ResearchReranker


PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CONTRA_PATH = ROOT / "datasets" / "research" / "contradiction_eval_subset.json"
OUT_DIR = ROOT / "experiments" / "evaluation"
STRATEGIES = ("vector", "bm25", "hybrid_rrf", "hybrid_rrf_rerank")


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
        "chunk_size": 512,
        "overlap": 64,
    }


def make_strategy_fns(
    hybrid: HybridSearch,
    reranker: ResearchReranker,
    candidate_k: int | None,
    *,
    k0: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    expand: bool = False,
) -> dict[str, Callable[[str, int], list[dict[str, Any]]]]:
    return {
        "vector": hybrid.search_vector,
        "bm25": hybrid.search_bm25,
        "hybrid_rrf": lambda q, k: hybrid.search_hybrid(
            q,
            top_k=k,
            candidate_k=candidate_k,
            k0=k0,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            expand=expand,
        ),
        "hybrid_rrf_rerank": lambda q, k: hybrid.search_hybrid_reranked(
            q,
            top_k=k,
            candidate_k=candidate_k,
            reranker=reranker,
            k0=k0,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            expand=expand,
        ),
    }


def run_retrieval(
    dataset: list[dict[str, Any]],
    strategy_fns: dict[str, Callable[[str, int], list[dict[str, Any]]]],
    ks: tuple[int, ...],
    top_k: int,
) -> dict[str, Any]:
    evaluator = RagEvaluator(strategy_fns, ks=ks)
    return evaluator.evaluate(dataset, top_k=top_k)


async def run_judges(
    sample: list[dict[str, Any]],
    *,
    prefer_ragas: bool,
) -> dict[str, Any]:
    if not sample:
        return {"status": "not_run", "reason": "empty sample", "results": []}
    if not os.getenv("OPENAI_API_KEY") or not os.getenv("ARC_EVAL_MODEL"):
        return {
            "status": "blocked",
            "reason": "OPENAI_API_KEY or ARC_EVAL_MODEL missing",
            "results": [],
        }

    results: list[dict[str, Any]] = []
    blocked: list[str] = []
    ragas = None
    if prefer_ragas:
        try:
            from evaluation.ragas_evaluator import RagasAnswerEvaluator

            ragas = RagasAnswerEvaluator()
        except Exception as exc:  # noqa: BLE001
            blocked.append(f"ragas:{type(exc).__name__}: {exc}")

    llm_judge = None
    try:
        from evaluation.llm_judge import OpenAILLMJudge

        llm_judge = OpenAILLMJudge()
    except Exception as exc:  # noqa: BLE001
        blocked.append(f"llm_judge:{type(exc).__name__}: {exc}")

    contra = None
    try:
        from evaluation.contradiction_judge import ContradictionJudge

        contra = ContradictionJudge()
    except Exception as exc:  # noqa: BLE001
        blocked.append(f"contradiction:{type(exc).__name__}: {exc}")

    for row in sample:
        entry: dict[str, Any] = {
            "query_id": row["query_id"],
            "strategy": row["strategy"],
        }
        if ragas is not None:
            entry["ragas"] = await ragas.evaluate_one(
                row["question"], row["answer"], row["hits"]
            )
        elif llm_judge is not None:
            entry["semantic_judge"] = llm_judge.evaluate_one(
                row["question"],
                row["answer"],
                row["hits"],
                claims=row.get("claims"),
            )
        else:
            entry["semantic_judge"] = {
                "status": "blocked",
                "faithfulness": None,
                "answer_relevancy": None,
            }

        if row.get("run_contradiction") and contra is not None:
            try:
                judged = await contra.evaluate(
                    row["question"], row["answer"], row["hits"]
                )
                judged["status"] = "ok"
                entry["contradiction"] = judged
            except Exception as exc:  # noqa: BLE001
                entry["contradiction"] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
        results.append(entry)

    status = "ok"
    if blocked and not results:
        status = "blocked"
    elif blocked:
        status = "partial"
    return {"status": status, "blocked": blocked, "results": results}


def write_markdown(report: dict[str, Any], path: Path) -> None:
    lines = [
        "# ARC evaluation benchmark",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Dataset questions: `{report['dataset']['n_questions']}`",
        f"- Corpus chunks: `{report['corpus']['n_chunks']}`",
        f"- Answerer: `{report['answer']['answerer']}`",
        "",
        "## Retrieval @5",
        "",
        "| Strategy | R@5 | P@5 | Hit@5 | NDCG@5 | MRR | Latency ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in STRATEGIES:
        s = report["retrieval_at_5"]["summary"].get(name, {})
        lines.append(
            f"| {name} | {s.get('mean_recall@5')} | {s.get('mean_precision@5')} | "
            f"{s.get('mean_hit@5')} | {s.get('mean_ndcg@5')} | {s.get('mrr')} | "
            f"{s.get('mean_latency_ms')} |"
        )
    lines.extend(["", "## Retrieval @10", ""])
    lines.append("| Strategy | R@10 | P@10 | Hit@10 | NDCG@10 | MRR | Latency ms |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for name in STRATEGIES:
        s = report["retrieval_at_10"]["summary"].get(name, {})
        lines.append(
            f"| {name} | {s.get('mean_recall@10')} | {s.get('mean_precision@10')} | "
            f"{s.get('mean_hit@10')} | {s.get('mean_ndcg@10')} | {s.get('mrr')} | "
            f"{s.get('mean_latency_ms')} |"
        )
    ans = report.get("answer") or {}
    if ans.get("summary"):
        lines.extend(["", "## Answer quality (deterministic)", ""])
        lines.append(
            f"- Answerer model: `{ans.get('model_name')}` | smoke=`{ans.get('smoke')}`"
        )
        lines.append("")
        lines.append(
            "| Strategy | n | Citation validity | Coverage | Abstention acc | "
            "Supported ratio (heuristic) | E2E ms |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for name in STRATEGIES:
            s = (ans.get("summary") or {}).get(name, {})
            lines.append(
                f"| {name} | {s.get('n_evaluated')} | {s.get('mean_citation_validity')} | "
                f"{s.get('mean_citation_coverage')} | {s.get('abstention_accuracy')} | "
                f"{s.get('mean_supported_ratio')} | {s.get('mean_e2e_latency_ms')} |"
            )

    te = report.get("target_evaluation") or {}
    if te:
        lines.extend(["", "## Provisional targets", ""])
        lines.append("| Metric | Target | Observed | Met |")
        lines.append("|---|---:|---:|---|")
        for key, row in te.items():
            lines.append(
                f"| {key} | {row.get('target')} | {row.get('observed')} | {row.get('met')} |"
            )

    judges = report.get("llm_judges") or {}
    if judges.get("status") not in (None, "not_run"):
        lines.extend(["", "## Semantic judges", ""])
        lines.append(f"- Status: `{judges.get('status')}`")
        if judges.get("blocked"):
            lines.append(f"- Blocked: `{judges.get('blocked')}`")
        faith = []
        rel = []
        for item in judges.get("results") or []:
            sj = item.get("semantic_judge") or {}
            if sj.get("faithfulness") is not None:
                faith.append(float(sj["faithfulness"]))
            if sj.get("answer_relevancy") is not None:
                rel.append(float(sj["answer_relevancy"]))
        if faith:
            lines.append(
                f"- Mean faithfulness (n={len(faith)}): `{sum(faith)/len(faith):.3f}`"
            )
        if rel:
            lines.append(
                f"- Mean answer relevancy (n={len(rel)}): `{sum(rel)/len(rel):.3f}`"
            )
        contra_rows = [
            item for item in (judges.get("results") or []) if item.get("contradiction")
        ]
        if contra_rows:
            lines.append(f"- Contradiction judgments: `{len(contra_rows)}`")
            for item in contra_rows:
                cj = item.get("contradiction") or {}
                lines.append(
                    f"  - {item.get('query_id')}/{item.get('strategy')}: "
                    f"`{cj.get('conflict_status') or cj.get('status')}`"
                )

    pools = report.get("rerank_candidate_pools") or {}
    if pools:
        lines.extend(["", "## Rerank candidate pools", ""])
        lines.append("| candidate_k | R@5 | Latency ms |")
        lines.append("|---:|---:|---:|")
        for key in sorted(pools, key=lambda x: int(x)):
            raw = pools[key].get("summary") or {}
                                                                   
            s = raw.get("hybrid_rrf_rerank") if "hybrid_rrf_rerank" in raw else raw
            lines.append(
                f"| {key} | {s.get('mean_recall@5')} | {s.get('mean_latency_ms')} |"
            )

    lines.extend(["", "## Limitations", ""])
    for item in report.get("limitations", []):
        lines.append(f"- {item}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answerer", choices=["stub", "openai"], default="stub")
    parser.add_argument("--with-llm-judges", action="store_true")
    parser.add_argument("--prefer-ragas", action="store_true")
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--rrf-k0", type=int, default=60)
    parser.add_argument("--bm25-weight", type=float, default=1.0)
    parser.add_argument("--vector-weight", type=float, default=1.0)
    parser.add_argument("--expand-query", action="store_true")
    parser.add_argument(
        "--hybrid-tuned",
        action="store_true",
        help="Use TUNED_HYBRID preset from error-analysis sweep (overrides RRF flags).",
    )
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--skip-answers", action="store_true")
    parser.add_argument(
        "--answer-strategies",
        default=",".join(STRATEGIES),
        help="Comma-separated strategies for answer generation (retrieval still runs all).",
    )
    args = parser.parse_args()
    if args.hybrid_tuned:
        args.candidate_k = int(TUNED_HYBRID["candidate_k"])
        args.rrf_k0 = int(TUNED_HYBRID["k0"])
        args.bm25_weight = float(TUNED_HYBRID["bm25_weight"])
        args.vector_weight = float(TUNED_HYBRID["vector_weight"])
        args.expand_query = bool(TUNED_HYBRID["expand"])
    answer_strategies = tuple(
        s.strip() for s in args.answer_strategies.split(",") if s.strip()
    )
    for s in answer_strategies:
        if s not in STRATEGIES:
            raise SystemExit(f"Unknown answer strategy: {s}")

    from config import load_env

    load_env(ROOT / ".env")
    dataset = load_json(EVAL_PATH)
    papers = load_json(PAPERS_PATH)
    paper_ids = {p["id"] for p in papers}
    contra_subset = contradiction_cases(CONTRA_PATH) if CONTRA_PATH.exists() else []

    if args.smoke_only:
        smoke_ids = {"q001", "q006", "q009", "q017", "q020"}
        dataset = [q for q in dataset if q["query_id"] in smoke_ids]

    print("Building corpus ...")
    init_t0 = time.perf_counter()
    chunks, corpus_meta = build_chunks()
    hybrid = HybridSearch()
    hybrid.add_chunks(chunks)
    print("Loading reranker ...")
    reranker = ResearchReranker(device="cpu")
    hybrid.reranker = reranker
    init_ms = (time.perf_counter() - init_t0) * 1000.0

    hybrid_kwargs = {
        "k0": args.rrf_k0,
        "bm25_weight": args.bm25_weight,
        "vector_weight": args.vector_weight,
        "expand": args.expand_query,
    }
    print(
        "Hybrid config: "
        f"candidate_k={args.candidate_k} k0={args.rrf_k0} "
        f"bm25_w={args.bm25_weight} expand={args.expand_query}"
    )
    strategy_fns = make_strategy_fns(
        hybrid, reranker, candidate_k=args.candidate_k, **hybrid_kwargs
    )

    print("Retrieval @5 ...")
    ret5 = run_retrieval(dataset, strategy_fns, ks=(5,), top_k=5)
    print("Retrieval @10 ...")
    ret10 = run_retrieval(dataset, strategy_fns, ks=(5, 10), top_k=10)

                                                                    
    rerank_pools: dict[str, Any] = {}
    for pool in (10, 20, 50):
        t0 = time.perf_counter()
        fns = make_strategy_fns(hybrid, reranker, candidate_k=pool, **hybrid_kwargs)
        report = run_retrieval(
            dataset,
            {"hybrid_rrf_rerank": fns["hybrid_rrf_rerank"]},
            ks=(5,),
            top_k=5,
        )
        rerank_pools[str(pool)] = {
            "candidate_k": pool,
            "summary": report["summary"].get("hybrid_rrf_rerank"),
            "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        print(
            f"  rerank candidate_k={pool}: "
            f"R@5={report['summary'].get('hybrid_rrf_rerank', {}).get('mean_recall@5')} "
            f"lat={report['summary'].get('hybrid_rrf_rerank', {}).get('mean_latency_ms')}"
        )

    answer_report: dict[str, Any] = {
        "status": "skipped" if args.skip_answers else "ok",
        "answerer": args.answerer,
        "per_query": [],
        "summary": {},
        "smoke": args.smoke_only,
    }
    judge_sample: list[dict[str, Any]] = []

    if not args.skip_answers:
        if args.answerer == "openai":
            from rag.openai_answerer import load_openai_answerer

            model = load_openai_answerer()
            answer_report["model_name"] = model.model_name
        else:
            model = EvidenceBoundStub()
            answer_report["model_name"] = "EvidenceBoundStub"

        det_eval = AnswerEvaluator()
        stats = {
            name: {
                "n": 0,
                "citation_validity": [],
                "coverage": [],
                "abstention_correct": 0,
                "supported_ratio": [],
                "e2e_latency_ms": [],
                "zero_claim": 0,
                "token_usage": [],
            }
            for name in STRATEGIES
        }
        contra_ids = {c["query_id"] for c in contra_subset if c.get("query_id")}

        for q in dataset:
            for name in answer_strategies:
                t0 = time.perf_counter()
                try:
                    hits = strategy_fns[name](q["question"], 5)
                    max_tok = 1536 if args.answerer == "openai" else 768
                    result = answer_question(
                        q["question"], hits, model, max_new_tokens=max_tok
                    )
                    parsed = result.parsed or parse_rag_response(result.raw) or {}
                    parse_ok = result.parsed is not None
                except Exception as exc:  # noqa: BLE001
                    answer_report["per_query"].append(
                        {
                            "query_id": q["query_id"],
                            "strategy": name,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                det = det_eval.evaluate(
                    parsed,
                    retrieved_chunks=hits,
                    answerable=bool(q.get("answerable", True)),
                    corpus_paper_ids=paper_ids,
                )
                e2e = (time.perf_counter() - t0) * 1000.0
                usage = getattr(model, "last_usage", {}) or {}
                row = {
                    "query_id": q["query_id"],
                    "strategy": name,
                    "answerable": q.get("answerable"),
                    "question_type": q.get("question_type"),
                    "e2e_latency_ms": round(e2e, 2),
                    "answer_preview": str(parsed.get("answer", ""))[:220],
                    "parse_ok": parse_ok,
                    "raw_len": len(result.raw or ""),
                    "deterministic": det,
                    "usage": usage,
                }
                answer_report["per_query"].append(row)
                s = stats[name]
                s["n"] += 1
                s["e2e_latency_ms"].append(e2e)
                cv = det["citation_correctness"].get("citation_validity")
                if cv is not None:
                    s["citation_validity"].append(cv)
                cov = det["citation_coverage"].get("coverage")
                if cov is not None:
                    s["coverage"].append(cov)
                if det["abstention"]["correct"]:
                    s["abstention_correct"] += 1
                if det["claim_groundedness"]["zero_claim_answer"]:
                    s["zero_claim"] += 1
                sr = det["claim_groundedness"].get("supported_ratio")
                if sr is not None:
                    s["supported_ratio"].append(sr)
                if usage:
                    s["token_usage"].append(usage)

                if args.with_llm_judges and (
                    q["query_id"] in contra_ids or (q.get("answerable") and name == "hybrid_rrf")
                ):
                    if len([x for x in judge_sample if not x.get("run_contradiction")]) < 3 or q[
                        "query_id"
                    ] in contra_ids:
                        judge_sample.append(
                            {
                                "query_id": q["query_id"],
                                "strategy": name,
                                "question": q["question"],
                                "answer": str(parsed.get("answer") or ""),
                                "claims": parsed.get("claims")
                                or [
                                    {"text": t, "citations": parsed.get("citations") or []}
                                    for t in (parsed.get("reported_findings") or [])
                                ],
                                "hits": hits,
                                "run_contradiction": q["query_id"] in contra_ids
                                and name == "hybrid_rrf_rerank",
                            }
                        )

        summary = {}
        for name, s in stats.items():
            n = s["n"] or 1
            summary[name] = {
                "n_evaluated": s["n"],
                "mean_citation_validity": (
                    sum(s["citation_validity"]) / len(s["citation_validity"])
                    if s["citation_validity"]
                    else None
                ),
                "mean_citation_coverage": (
                    sum(s["coverage"]) / len(s["coverage"]) if s["coverage"] else None
                ),
                "abstention_accuracy": s["abstention_correct"] / n if s["n"] else None,
                "mean_supported_ratio": (
                    sum(s["supported_ratio"]) / len(s["supported_ratio"])
                    if s["supported_ratio"]
                    else None
                ),
                "zero_claim_answers": s["zero_claim"],
                "mean_e2e_latency_ms": (
                    round(sum(s["e2e_latency_ms"]) / len(s["e2e_latency_ms"]), 2)
                    if s["e2e_latency_ms"]
                    else None
                ),
            }
        answer_report["summary"] = summary

    judges = (
        asyncio.run(run_judges(judge_sample, prefer_ragas=args.prefer_ragas))
        if args.with_llm_judges
        else {"status": "not_run", "reason": "pass --with-llm-judges", "results": []}
    )

                                              
    targets = {
        "schema_validity": 1.0,
        "citation_validity": 1.0,
        "citation_coverage": 0.95,
        "abstention_accuracy": 0.90,
        "faithfulness": 0.85,
        "answer_relevancy": 0.80,
        "recall@5": 0.50,
        "mrr": 0.65,
        "precision@5": 0.30,
    }
    best = ret5["summary"].get("hybrid_rrf_rerank") or {}
    ans_best = (answer_report.get("summary") or {}).get("hybrid_rrf_rerank") or {}
    schema_vals: list[float] = []
    for row in answer_report.get("per_query") or []:
        det = row.get("deterministic") or {}
        sv = (det.get("schema") or det.get("schema_validity") or {}).get("valid")
        if sv is not None:
            schema_vals.append(1.0 if sv else 0.0)
    schema_obs = (sum(schema_vals) / len(schema_vals)) if schema_vals else None
    target_eval = {
        "recall@5": {
            "target": targets["recall@5"],
            "observed": best.get("mean_recall@5"),
            "met": (best.get("mean_recall@5") or 0) >= targets["recall@5"],
        },
        "mrr": {
            "target": targets["mrr"],
            "observed": best.get("mrr"),
            "met": (best.get("mrr") or 0) >= targets["mrr"],
        },
        "precision@5": {
            "target": targets["precision@5"],
            "observed": best.get("mean_precision@5"),
            "met": (best.get("mean_precision@5") or 0) >= targets["precision@5"],
        },
        "schema_validity": {
            "target": targets["schema_validity"],
            "observed": schema_obs,
            "met": schema_obs is not None and schema_obs >= targets["schema_validity"],
        },
        "citation_validity": {
            "target": targets["citation_validity"],
            "observed": ans_best.get("mean_citation_validity"),
            "met": (ans_best.get("mean_citation_validity") or 0)
            >= targets["citation_validity"]
            if ans_best.get("mean_citation_validity") is not None
            else False,
        },
        "citation_coverage": {
            "target": targets["citation_coverage"],
            "observed": ans_best.get("mean_citation_coverage"),
            "met": (ans_best.get("mean_citation_coverage") or 0)
            >= targets["citation_coverage"]
            if ans_best.get("mean_citation_coverage") is not None
            else False,
        },
        "abstention_accuracy": {
            "target": targets["abstention_accuracy"],
            "observed": ans_best.get("abstention_accuracy"),
            "met": (ans_best.get("abstention_accuracy") or 0)
            >= targets["abstention_accuracy"]
            if ans_best.get("abstention_accuracy") is not None
            else False,
        },
    }

    limitations = [
        "Historical baseline reports are preserved; this run writes new timestamped files only.",
        "Empty-label unanswerable queries are excluded from retrieval metrics but included in answer/abstention evaluation.",
        "Binary NDCG@K is used because graded relevance labels are not available.",
        "Deterministic claim grounding remains a diagnostic heuristic; semantic judges are labeled separately.",
        f"Reranker candidate_k default={args.candidate_k}; pool sweep reported under rerank_candidate_pools.",
        "RAGAS may be blocked by dependency conflicts; OpenAI LLM judge is the documented fallback.",
    ]
    if args.answerer == "stub":
        limitations.append(
            "Answerer=stub: do not interpret answer-quality numbers as research-LLM quality."
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "dataset": {
            "path": str(EVAL_PATH.relative_to(ROOT)),
            "n_questions": len(dataset),
            "contradiction_subset": str(CONTRA_PATH.relative_to(ROOT)),
            "contradiction_subset_size": len(contra_subset),
        },
        "corpus": corpus_meta,
        "init_latency_ms": round(init_ms, 2),
        "candidate_k": args.candidate_k,
        "hybrid_config": {
            "k0": args.rrf_k0,
            "bm25_weight": args.bm25_weight,
            "vector_weight": args.vector_weight,
            "expand": args.expand_query,
            "tuned_preset": bool(args.hybrid_tuned),
        },
        "retrieval_at_5": ret5,
        "retrieval_at_10": ret10,
        "rerank_candidate_pools": rerank_pools,
        "answer": answer_report,
        "llm_judges": judges,
        "targets": targets,
        "target_evaluation": target_eval,
        "versions": {
            "python": sys.version.split()[0],
            "openai_api_key_env_set": bool(os.getenv("OPENAI_API_KEY")),
            "arc_eval_model_env_set": bool(os.getenv("ARC_EVAL_MODEL")),
        },
        "limitations": limitations,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"benchmark_report_{stamp}.json"
    md_path = OUT_DIR / f"benchmark_report_{stamp}.md"
    latest_json = OUT_DIR / "benchmark_report_latest.json"
    latest_md = OUT_DIR / "benchmark_report_latest.md"
    payload = json.dumps(report, indent=2) + "\n"
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    write_markdown(report, md_path)
    write_markdown(report, latest_md)

    print("\n=== Retrieval @5 ===")
    for name in STRATEGIES:
        s = ret5["summary"].get(name, {})
        print(
            f"{name}: R@5={s.get('mean_recall@5')} P@5={s.get('mean_precision@5')} "
            f"Hit@5={s.get('mean_hit@5')} MRR={s.get('mrr')} lat={s.get('mean_latency_ms')}"
        )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
