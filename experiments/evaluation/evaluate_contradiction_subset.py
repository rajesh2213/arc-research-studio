"""Evaluate contradiction subset: classification vs preservation separately.

Uses ContradictionJudge (OpenAI). Reports exact conflict_status match and
expected_preserves_disagreement match as independent metrics.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.contradiction_judge import ContradictionJudge  # noqa: E402
from evaluation.contradiction_subset import (  # noqa: E402
    contradiction_cases,
    load_contradiction_subset,
)
from ingestion.chunker import chunk_pages  # noqa: E402
from ingestion.pdf_extractor import extract_pdf  # noqa: E402

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
EVAL_PATH = ROOT / "datasets" / "research" / "research_eval.json"
CONTRA_PATH = ROOT / "datasets" / "research" / "contradiction_eval_subset.json"
OUT_DIR = ROOT / "experiments" / "evaluation"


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


def build_chunk_index() -> dict[str, dict[str, Any]]:
    papers = load_json(PAPERS_PATH)
    by_id: dict[str, dict[str, Any]] = {}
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
            by_id[chunk["chunk_id"]] = chunk
    return by_id


def resolve_case(
    case: dict[str, Any],
    eval_by_id: dict[str, dict[str, Any]],
    chunk_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    query_id = case.get("query_id")
    q = eval_by_id.get(query_id) if query_id else None
    question = case.get("question") or (q["question"] if q else None)
    if not question:
        raise ValueError(f"{case.get('case_id')}: missing question")

    if case.get("answer_text"):
        answer = case["answer_text"]
    elif q is not None:
        answer = q.get("reference_answer") or ""
    else:
        answer = ""

    passages: list[dict[str, Any]] = []
    if case.get("synthetic_passages"):
        passages.extend(case["synthetic_passages"])
    for cid in case.get("source_chunk_ids") or []:
        chunk = chunk_by_id.get(cid)
        if chunk is None:
            raise ValueError(f"{case.get('case_id')}: unknown chunk_id {cid}")
        passages.append(chunk)
                                                                
    if not passages and q is not None:
        for cid in q.get("relevant_chunk_ids") or []:
            chunk = chunk_by_id.get(cid)
            if chunk:
                passages.append(chunk)

    if not passages:
                                                                              
        passages = [
            {
                "paper_id": "none",
                "chunk_id": "placeholder_empty_evidence",
                "text": "(no retrieved passages)",
                "page_start": 0,
                "page_end": 0,
            }
        ]

    expected_status = case["expected_conflict_status"]
    expected_preserve = case.get("expected_preserves_disagreement")
    if expected_preserve is None:
                                                                            
        expected_preserve = True

    return {
        "case_id": case["case_id"],
        "query_id": query_id,
        "question": question,
        "answer": answer,
        "passages": passages,
        "expected_conflict_status": expected_status,
        "expected_preserves_disagreement": bool(expected_preserve),
        "answer_variant": case.get("answer_variant"),
        "synthetic": bool(case.get("synthetic")),
        "notes": case.get("notes"),
    }


async def run_cases(
    resolved: list[dict[str, Any]],
    judge: ContradictionJudge,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in resolved:
        t0 = time.perf_counter()
        try:
            judged = await judge.evaluate(
                item["question"],
                item["answer"],
                item["passages"],
            )
            error = None
        except Exception as exc:  # noqa: BLE001
            judged = {
                "conflict_status": None,
                "answer_preserves_disagreement": None,
                "sources_disagree": None,
                "explanation": None,
                "issues": [],
                "findings": [],
            }
            error = f"{type(exc).__name__}: {exc}"
        latency = (time.perf_counter() - t0) * 1000.0

        pred_status = judged.get("conflict_status")
        pred_preserve = judged.get("answer_preserves_disagreement")
        status_ok = pred_status == item["expected_conflict_status"]
        preserve_ok = (
            pred_preserve is not None
            and bool(pred_preserve) == item["expected_preserves_disagreement"]
        )

        rows.append(
            {
                "case_id": item["case_id"],
                "query_id": item["query_id"],
                "answer_variant": item["answer_variant"],
                "synthetic": item["synthetic"],
                "expected_conflict_status": item["expected_conflict_status"],
                "predicted_conflict_status": pred_status,
                "classification_correct": status_ok,
                "expected_preserves_disagreement": item[
                    "expected_preserves_disagreement"
                ],
                "predicted_preserves_disagreement": pred_preserve,
                "preservation_correct": preserve_ok,
                "both_correct": status_ok and preserve_ok,
                "latency_ms": round(latency, 2),
                "error": error,
                "judge": judged,
                "notes": item["notes"],
            }
        )
        print(
            f"  {item['case_id']}: status "
            f"{item['expected_conflict_status']}->{pred_status} "
            f"({'ok' if status_ok else 'MISS'}) | preserve "
            f"{item['expected_preserves_disagreement']}->{pred_preserve} "
            f"({'ok' if preserve_ok else 'MISS'})"
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    n_ok = sum(1 for r in rows if r["error"] is None)
    class_correct = [r for r in rows if r["error"] is None and r["classification_correct"]]
    preserve_correct = [
        r for r in rows if r["error"] is None and r["preservation_correct"]
    ]
    both = [r for r in rows if r["error"] is None and r["both_correct"]]
    conf = Counter()
    for r in rows:
        if r["error"]:
            continue
        conf[
            (
                r["expected_conflict_status"],
                r["predicted_conflict_status"],
            )
        ] += 1

    by_status: dict[str, dict[str, Any]] = {}
    for status in (
        "direct_conflict",
        "different_conditions",
        "no_conflict",
        "uncertain",
    ):
        subset = [
            r
            for r in rows
            if r["error"] is None and r["expected_conflict_status"] == status
        ]
        if not subset:
            continue
        by_status[status] = {
            "n": len(subset),
            "classification_accuracy": sum(
                1 for r in subset if r["classification_correct"]
            )
            / len(subset),
            "preservation_accuracy": sum(1 for r in subset if r["preservation_correct"])
            / len(subset),
        }

    return {
        "n_cases": n,
        "n_judged": n_ok,
        "n_errors": n - n_ok,
        "classification_accuracy": (len(class_correct) / n_ok) if n_ok else None,
        "preservation_accuracy": (len(preserve_correct) / n_ok) if n_ok else None,
        "joint_accuracy": (len(both) / n_ok) if n_ok else None,
        "by_expected_status": by_status,
        "confusion_expected_predicted": {
            f"{a}->{b}": c for (a, b), c in sorted(conf.items())
        },
        "failures": [
            {
                "case_id": r["case_id"],
                "expected_status": r["expected_conflict_status"],
                "predicted_status": r["predicted_conflict_status"],
                "expected_preserve": r["expected_preserves_disagreement"],
                "predicted_preserve": r["predicted_preserves_disagreement"],
                "classification_correct": r["classification_correct"],
                "preservation_correct": r["preservation_correct"],
            }
            for r in rows
            if r["error"] is None
            and (not r["classification_correct"] or not r["preservation_correct"])
        ],
    }


def write_markdown(report: dict[str, Any], path: Path) -> None:
    s = report["summary"]
    lines = [
        "# Contradiction subset evaluation",
        "",
        f"- Generated: `{report['generated_at']}`",
        f"- Subset version: `{report['subset_version']}`",
        f"- Cases: `{s['n_cases']}` (judged `{s['n_judged']}`, errors `{s['n_errors']}`)",
        f"- Judge model: `{report['evaluator_model']}`",
        f"- Evaluator: `ContradictionJudge` / OpenAI",
        "",
        "## Separate outcomes",
        "",
        f"- **Classification accuracy** (exact conflict_status): `{s['classification_accuracy']}`",
        f"- **Preservation accuracy** (answer_preserves_disagreement): `{s['preservation_accuracy']}`",
        f"- **Joint accuracy** (both): `{s['joint_accuracy']}`",
        "",
        "## By gold status",
        "",
        "| Gold status | n | Classification acc | Preservation acc |",
        "|---|---:|---:|---:|",
    ]
    for status, row in (s.get("by_expected_status") or {}).items():
        lines.append(
            f"| {status} | {row['n']} | {row['classification_accuracy']} | "
            f"{row['preservation_accuracy']} |"
        )
    lines.extend(["", "## Confusion (expected -> predicted)", ""])
    for key, count in (s.get("confusion_expected_predicted") or {}).items():
        lines.append(f"- `{key}`: {count}")
    lines.extend(["", "## Failures", ""])
    for fail in s.get("failures") or []:
        lines.append(
            f"- `{fail['case_id']}`: status {fail['expected_status']}->"
            f"{fail['predicted_status']} "
            f"(class_ok={fail['classification_correct']}); "
            f"preserve {fail['expected_preserve']}->"
            f"{fail['predicted_preserve']} "
            f"(preserve_ok={fail['preservation_correct']})"
        )
    if not s.get("failures"):
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Taxonomy reminder",
            "",
            "- `direct_conflict`: incompatible claims under comparable conditions.",
            "- `different_conditions`: opposing-looking results with material condition differences.",
            "- Classification and preservation are scored independently.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def amain(args: argparse.Namespace) -> None:
    load_dotenv(ROOT / ".env")
    meta = load_contradiction_subset(CONTRA_PATH)
    cases = contradiction_cases(CONTRA_PATH)
    if args.limit:
        cases = cases[: args.limit]
    eval_qs = load_json(EVAL_PATH)
    eval_by_id = {q["query_id"]: q for q in eval_qs}

    print(f"Cases: {len(cases)} (subset {meta.get('version')})")
    print("Building chunk index ...")
    chunk_by_id = build_chunk_index()
    resolved = [resolve_case(c, eval_by_id, chunk_by_id) for c in cases]

    judge = ContradictionJudge()
    print(f"Judging with {judge.model} ...")
    rows = await run_cases(resolved, judge)
    summary = summarize(rows)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "generated_at": stamp,
        "subset_path": str(CONTRA_PATH.relative_to(ROOT)),
        "subset_version": meta.get("version"),
        "taxonomy_doc": meta.get("taxonomy_doc"),
        "definitions": meta.get("definitions"),
        "evaluator_impl": "contradiction_judge",
        "evaluator_model": judge.model,
        "summary": summary,
        "per_case": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / f"contradiction_eval_{stamp}.json"
    md_path = OUT_DIR / f"contradiction_eval_{stamp}.md"
    latest_json = OUT_DIR / "contradiction_eval_latest.json"
    latest_md = OUT_DIR / "contradiction_eval_latest.md"
    payload = json.dumps(report, indent=2) + "\n"
    json_path.write_text(payload, encoding="utf-8")
    latest_json.write_text(payload, encoding="utf-8")
    write_markdown(report, md_path)
    write_markdown(report, latest_md)
    print(
        f"\nClassification={summary['classification_accuracy']} "
        f"Preservation={summary['preservation_accuracy']} "
        f"Joint={summary['joint_accuracy']}"
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Optional case cap for smoke")
    args = parser.parse_args()
    asyncio.run(amain(args))


if __name__ == "__main__":
    main()
