"""Run OpenAI LLM judge on a fixed semantic sample (reproducible).

Documented evaluator_impl=openai_llm_judge. Writes judge outputs plus an empty
manual-review template for human verification. Does not claim RAGAS equivalence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.llm_judge import OpenAILLMJudge  # noqa: E402
from ingestion.chunker import chunk_pages  # noqa: E402
from ingestion.pdf_extractor import extract_pdf  # noqa: E402
from rag.answerer import answer_question  # noqa: E402
from rag.openai_answerer import load_openai_answerer  # noqa: E402
from retrieval.hybrid_search import TUNED_HYBRID, HybridSearch  # noqa: E402
from retrieval.reranker import ResearchReranker  # noqa: E402

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
SAMPLE_PATH = ROOT / "datasets" / "research" / "semantic_eval_sample.json"
OUT_DIR = ROOT / "experiments" / "evaluation"
PROMPT_VERSION = "rag_answer.txt+CLAIMS_ADDENDUM+allowed_chunk_ids"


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


def build_chunks() -> list[dict[str, Any]]:
    papers = load_json(PAPERS_PATH)
    all_chunks: list[dict[str, Any]] = []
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
    return all_chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-answerer", action="store_true",
                        help="Reuse answers from a prior semantic_judge JSON path")
    parser.add_argument("--from-report", type=str, default="")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    sample = load_json(SAMPLE_PATH)
    eval_qs = {q["query_id"]: q for q in load_json(EVAL_PATH)}
    query_ids = list(sample["sample_query_ids"])
    if args.limit:
        query_ids = query_ids[: args.limit]

    prior_answers: dict[str, dict[str, Any]] = {}
    if args.from_report:
        prior = load_json(Path(args.from_report))
        for row in prior.get("per_query") or []:
            prior_answers[row["query_id"]] = row

    print(f"Fixed sample n={len(query_ids)} version={sample.get('version')}")
    print("Building corpus ...")
    chunks = build_chunks()
    hybrid = HybridSearch()
    hybrid.add_chunks(chunks)
    print("Loading reranker ...")
    reranker = ResearchReranker(device="cpu")

    answerer = None if args.skip_answerer else load_openai_answerer()
    judge = OpenAILLMJudge()

    rows: list[dict[str, Any]] = []
    for qid in query_ids:
        q = eval_qs[qid]
        print(f"  {qid} ...")
        t_ret = time.perf_counter()
        hits = hybrid.search_hybrid_reranked(
            q["question"],
            top_k=int(sample.get("top_k", 5)),
            candidate_k=int(TUNED_HYBRID["candidate_k"]),
            reranker=reranker,
            k0=int(TUNED_HYBRID["k0"]),
            bm25_weight=float(TUNED_HYBRID["bm25_weight"]),
            vector_weight=float(TUNED_HYBRID["vector_weight"]),
            expand=bool(TUNED_HYBRID["expand"]),
        )
        ret_ms = (time.perf_counter() - t_ret) * 1000.0

        if qid in prior_answers and args.skip_answerer:
            parsed = prior_answers[qid].get("parsed") or {}
            answer = str(parsed.get("answer") or prior_answers[qid].get("answer") or "")
            claims = parsed.get("claims") or prior_answers[qid].get("claims") or []
            ans_ms = prior_answers[qid].get("answer_latency_ms")
            usage = prior_answers[qid].get("usage") or {}
        else:
            assert answerer is not None
            t_ans = time.perf_counter()
            result = answer_question(
                q["question"], hits, answerer, max_new_tokens=1536
            )
            ans_ms = (time.perf_counter() - t_ans) * 1000.0
            parsed = result.parsed or {}
            answer = str(parsed.get("answer") or "")
            claims = parsed.get("claims") or [
                {"text": t, "citations": parsed.get("citations") or []}
                for t in (parsed.get("reported_findings") or [])
            ]
            usage = getattr(answerer, "last_usage", {}) or {}

        judged = judge.evaluate_one(
            q["question"],
            answer,
            hits,
            claims=claims if isinstance(claims, list) else [],
        )

        rows.append(
            {
                "query_id": qid,
                "question_type": q.get("question_type"),
                "answerable": q.get("answerable"),
                "question": q["question"],
                "answer": answer,
                "parsed": parsed if not args.skip_answerer else prior_answers.get(qid, {}).get("parsed"),
                "claims": claims,
                "retrieved_chunk_ids": [h.get("chunk_id") for h in hits],
                "retrieval_latency_ms": round(ret_ms, 2),
                "answer_latency_ms": round(ans_ms, 2) if ans_ms is not None else None,
                "usage": usage,
                "judge": judged,
                "manual_review": {
                    "reviewed": False,
                    "agree_faithfulness": None,
                    "agree_relevancy": None,
                    "agree_claim_labels": None,
                    "notes": "",
                    "reviewer": "",
                },
            }
        )

    faith = [
        float(r["judge"]["faithfulness"])
        for r in rows
        if r["judge"].get("status") == "ok" and r["judge"].get("faithfulness") is not None
    ]
    rel = [
        float(r["judge"]["answer_relevancy"])
        for r in rows
        if r["judge"].get("status") == "ok" and r["judge"].get("answer_relevancy") is not None
    ]

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "sample_path": str(SAMPLE_PATH.relative_to(ROOT)),
        "sample_version": sample.get("version"),
        "sample_query_ids": query_ids,
        "evaluator_impl": "openai_llm_judge",
        "evaluator_model": judge.model,
        "answerer_model": getattr(answerer, "model_name", None) if answerer else "from_prior_report",
        "prompt_version": PROMPT_VERSION,
        "retrieval": {
            "strategy": sample.get("retrieval_strategy"),
            "hybrid_preset": sample.get("hybrid_preset"),
            "top_k": sample.get("top_k"),
            "tuned": dict(TUNED_HYBRID),
        },
        "temperature": sample.get("temperature", 0),
        "n_queries": len(rows),
        "summary": {
            "n_judge_ok": sum(1 for r in rows if r["judge"].get("status") == "ok"),
            "n_judge_error": sum(1 for r in rows if r["judge"].get("status") != "ok"),
            "mean_faithfulness": (sum(faith) / len(faith)) if faith else None,
            "mean_answer_relevancy": (sum(rel) / len(rel)) if rel else None,
            "n_manual_reviewed": 0,
        },
        "manual_review_policy": sample.get("manual_review_policy"),
        "limitations": [
            "Scores are openai_llm_judge, not RAGAS; do not compare as interchangeable.",
            "Manual review fields start empty; fill after human inspection of passages.",
            "Temperature=0 improves reproducibility but does not guarantee bit-identical API outputs.",
        ],
        "per_query": rows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"semantic_judge_sample_{stamp}.json"
    md_path = OUT_DIR / f"semantic_judge_sample_{stamp}.md"
    latest_json = OUT_DIR / "semantic_judge_sample_latest.json"
    latest_md = OUT_DIR / "semantic_judge_sample_latest.md"
    review_path = OUT_DIR / f"semantic_judge_manual_review_{stamp}.json"

    payload = json.dumps(report, indent=2) + "\n"
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")

                                                          
    worksheet = {
        "generated_at": stamp,
        "source_report": str(json_path.relative_to(ROOT)),
        "sample_version": sample.get("version"),
        "policy": sample.get("manual_review_policy"),
        "items": [
            {
                "query_id": r["query_id"],
                "question": r["question"],
                "answer_preview": (r["answer"] or "")[:400],
                "retrieved_chunk_ids": r["retrieved_chunk_ids"],
                "judge_faithfulness": r["judge"].get("faithfulness"),
                "judge_answer_relevancy": r["judge"].get("answer_relevancy"),
                "claim_judgments": r["judge"].get("claim_judgments"),
                "judge_explanation": r["judge"].get("explanation"),
                "manual_review": r["manual_review"],
            }
            for r in rows
        ],
    }
    review_path.write_text(json.dumps(worksheet, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Semantic judge sample (OpenAI LLM judge)",
        "",
        f"- Generated: `{stamp}`",
        f"- Sample version: `{sample.get('version')}`",
        f"- n_queries: `{len(rows)}`",
        f"- evaluator_impl: `openai_llm_judge`",
        f"- evaluator_model: `{judge.model}`",
        f"- answerer_model: `{report['answerer_model']}`",
        f"- mean faithfulness: `{report['summary']['mean_faithfulness']}`",
        f"- mean answer relevancy: `{report['summary']['mean_answer_relevancy']}`",
        "",
        "## Per query",
        "",
    ]
    for r in rows:
        j = r["judge"]
        lines.append(
            f"- `{r['query_id']}`: faith={j.get('faithfulness')} "
            f"rel={j.get('answer_relevancy')} status={j.get('status')}"
        )
    lines.extend(
        [
            "",
            "## Manual review",
            "",
            f"- Worksheet: `{review_path.relative_to(ROOT)}`",
            "- Fill agree_* fields after reading passages; do not treat judge text as evidence.",
            "",
            "## Limitations",
            "",
        ]
    )
    for item in report["limitations"]:
        lines.append(f"- {item}")

    md = "\n".join(lines) + "\n"
    md_path.write_text(md, encoding="utf-8")
    latest_md.write_text(md, encoding="utf-8")
    print(f"Wrote {json_path}")
    print(f"Wrote {review_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
