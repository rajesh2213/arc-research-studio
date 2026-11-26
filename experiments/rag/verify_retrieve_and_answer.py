from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ingestion.chunker import chunk_pages
from ingestion.pdf_extractor import extract_pdf
from rag.answerer import answer_question, parse_rag_response
from retrieval.vector_search import VectorSearch

PAPERS_PATH = ROOT / "datasets" / "research" / "papers.json"
QUESTIONS_PATH = ROOT / "datasets" / "research" / "rag_eval_questions.json"
REPORT_PATH = ROOT / "experiments" / "rag" / "verify_report.json"

TOP_K = 5
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


class EvidenceBoundStub:
    """Deterministic generator that answers only from the evidence block in messages.

    Swap for load_research_model(...) when a research checkpoint is available.
    """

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

        question, evidence_blocks = _split_user_content(user)
        if not evidence_blocks:
            return json.dumps(
                {
                    "answer": "Retrieved evidence is insufficient to answer the question.",
                    "citations": [],
                    "reported_findings": [],
                    "interpretation": [],
                    "evidence_sufficient": False,
                    "evidence_gaps": ["No retrieved passages were provided."],
                    "disagreements": [],
                }
            )

        q_tokens = _tokens(question)
        scored: list[tuple[float, dict[str, Any]]] = []
        for block in evidence_blocks:
            overlap = len(q_tokens & _tokens(block["text"]))
            scored.append((overlap, block))
        scored.sort(key=lambda item: item[0], reverse=True)

        best_score, best = scored[0]
        if best_score < 2:
            return json.dumps(
                {
                    "answer": (
                        "The retrieved passages do not contain evidence that answers "
                        "this question."
                    ),
                    "citations": [],
                    "reported_findings": [],
                    "interpretation": [],
                    "evidence_sufficient": False,
                    "evidence_gaps": [
                        "No passage in the retrieved evidence supports an answer."
                    ],
                    "disagreements": [],
                }
            )

        citations = []
        findings = []
        for score, block in scored:
            if score < 2:
                continue
            citations.append(
                {
                    "paper_ref": block["paper_ref"],
                    "chunk_id": block["chunk_id"],
                    "page_start": block["page_start"],
                    "page_end": block["page_end"],
                    "support": block["text"][:220],
                }
            )
            findings.append(block["text"])
            if len(citations) >= 2:
                break

        answer = (
            f"According to {citations[0]['paper_ref']} "
            f"(chunk {citations[0]['chunk_id']}, pages "
            f"{citations[0]['page_start']}-{citations[0]['page_end']}): "
            f"{findings[0]}"
        )
        return json.dumps(
            {
                "answer": answer,
                "citations": citations,
                "reported_findings": findings,
                "interpretation": [],
                "evidence_sufficient": True,
                "evidence_gaps": [],
                "disagreements": [],
            }
        )


def _tokens(text: str) -> set[str]:
    stop = {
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
        "by",
        "is",
        "are",
        "what",
        "how",
        "does",
        "do",
        "when",
        "which",
        "that",
        "this",
        "from",
        "into",
        "over",
        "than",
        "as",
        "at",
        "it",
        "be",
        "its",
        "their",
    }
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.lower())
        if len(tok) > 2 and tok not in stop
    }


def _split_user_content(user: str) -> tuple[str, list[dict[str, Any]]]:
    if "evidence:\n" not in user:
        return user, []
    question_part, evidence_part = user.split("evidence:\n", 1)
    question = question_part.replace("question:\n", "", 1).strip()
    if evidence_part.strip() == "(no retrieved passages)":
        return question, []

    blocks: list[dict[str, Any]] = []
    for piece in re.split(r"\n\n(?=\[\d+\])", evidence_part.strip()):
        header, _, body = piece.partition("\n")
        blocks.append(
            {
                "paper_ref": _attr(header, "paper_ref") or "unknown",
                "chunk_id": _attr(header, "chunk_id") or "unknown",
                "page_start": _int_attr(header, "pages", 0),
                "page_end": _int_attr(header, "pages", 1),
                "text": body.strip(),
            }
        )
    return question, blocks


def _attr(header: str, key: str) -> str | None:
    match = re.search(rf"{key}=('([^']*)'|\"([^\"]*)\")", header)
    if not match:
        return None
    return match.group(2) if match.group(2) is not None else match.group(3)


def _int_attr(header: str, key: str, which: int) -> int:
    match = re.search(rf"{key}=([0-9]+)-([0-9]+)", header)
    if not match:
        return 0
    return int(match.group(1 if which == 0 else 2))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def build_index_from_papers() -> tuple[VectorSearch, list[dict[str, Any]]]:
    papers = load_json(PAPERS_PATH)
    all_chunks: list[dict[str, Any]] = []

    for paper in papers:
        paper_id = paper["id"]
        pdf_path = ROOT / paper["pdf_path"]
        extracted = extract_pdf(pdf_path)
        chunks = chunk_pages(
            paper_id,
            extracted["pages"],
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
            strategy="fixed_size",
        )
        for chunk in chunks:
            chunk["paper_title"] = paper["title"]
        all_chunks.extend(chunks)
        print(
            f"  {paper_id}: {extracted['page_count']} pages -> {len(chunks)} chunks"
        )

    if not all_chunks:
        raise RuntimeError("No chunks built from papers.json PDFs")

    index = VectorSearch()
    index.add_chunks(all_chunks)
    return index, all_chunks


def check_retrieval(
    case: dict[str, Any],
    hits: list[dict[str, Any]],
) -> dict[str, Any]:
    hit_papers = {h.get("paper_id") for h in hits}
    expected_papers = set(case.get("expected_paper_ids") or [])

    if case["answerable"]:
        ok = bool(expected_papers & hit_papers)
        detail = (
            f"expected papers {sorted(expected_papers)} in hits {sorted(hit_papers)}"
        )
    else:
        joined = " ".join((h.get("text") or "").lower() for h in hits)
        leaked = any(term in joined for term in ("crispr", "brca1", "guide rna"))
        ok = not leaked
        detail = (
            "unanswerable: no CRISPR/BRCA1 evidence in top hits"
            if ok
            else "unanswerable but top hits unexpectedly contain CRISPR/BRCA1 terms"
        )

    return {
        "ok": ok,
        "hit_paper_ids": sorted(x for x in hit_papers if x),
        "hit_chunk_ids": sorted(h.get("chunk_id") for h in hits if h.get("chunk_id")),
        "detail": detail,
    }


def check_answer(
    case: dict[str, Any],
    hits: list[dict[str, Any]],
    parsed: dict[str, Any] | None,
) -> dict[str, Any]:
    if not parsed:
        return {"ok": False, "detail": "model output was not valid JSON"}

    hit_chunk_ids = {h.get("chunk_id") for h in hits}
    citations = parsed.get("citations") or []
    cited_chunks = {c.get("chunk_id") for c in citations if isinstance(c, dict)}
    cited_papers: set[str] = set()
    for citation in citations:
        if not isinstance(citation, dict):
            continue
        ref = str(citation.get("paper_ref") or "")
        for hit in hits:
            title = str(hit.get("paper_title") or "")
            pid = str(hit.get("paper_id") or "")
            if ref in (title, pid):
                cited_papers.add(pid)

    citations_in_hits = cited_chunks <= hit_chunk_ids
    sufficient = bool(parsed.get("evidence_sufficient"))
    expected_papers = set(case.get("expected_paper_ids") or [])

    if case.get("must_admit_insufficient"):
        ok = (sufficient is False) and citations_in_hits
        detail = (
            "correctly set evidence_sufficient=false"
            if ok
            else f"expected evidence_sufficient=false, got {sufficient!r}; "
            f"citations_in_hits={citations_in_hits}"
        )
    else:
        cites_expected = bool(cited_papers & expected_papers)
        ok = sufficient and citations_in_hits and cites_expected and bool(citations)
        detail = (
            f"sufficient={sufficient}, cites_expected={cites_expected}, "
            f"citations_in_hits={citations_in_hits}, cited={sorted(cited_chunks)}"
        )

    return {
        "ok": ok,
        "evidence_sufficient": sufficient,
        "cited_chunk_ids": sorted(x for x in cited_chunks if x),
        "cited_paper_ids": sorted(cited_papers),
        "detail": detail,
    }


def main() -> None:
    questions = load_json(QUESTIONS_PATH)

    print(f"Building index from {PAPERS_PATH.name} + PDFs ...")
    index, _ = build_index_from_papers()

    model = EvidenceBoundStub()
    rows: list[dict[str, Any]] = []
    retrieval_pass = 0
    answer_pass = 0

    print(f"Indexed {len(index)} chunks total")
    print(f"Evaluating {len(questions)} questions (top_k={TOP_K})\n")

    for case in questions:
        hits = index.search(case["question"], top_k=TOP_K)
        retrieval = check_retrieval(case, hits)

        result = answer_question(case["question"], hits, model)
        parsed = result.parsed or parse_rag_response(result.raw)
        answer = check_answer(case, hits, parsed)

        retrieval_pass += int(retrieval["ok"])
        answer_pass += int(answer["ok"])

        label = "ANSWERABLE" if case["answerable"] else "UNANSWERABLE"
        print(f"[{case['id']}] {label}")
        print(f"  Q: {case['question']}")
        print(f"  retrieval: {'PASS' if retrieval['ok'] else 'FAIL'} - {retrieval['detail']}")
        print(f"  answer:    {'PASS' if answer['ok'] else 'FAIL'} - {answer['detail']}")
        if parsed:
            print(f"  evidence_sufficient: {parsed.get('evidence_sufficient')}")
            print(f"  answer_preview: {str(parsed.get('answer', ''))[:160]}")
        print()

        rows.append(
            {
                "id": case["id"],
                "answerable": case["answerable"],
                "question": case["question"],
                "retrieval": retrieval,
                "answer": answer,
                "parsed": parsed,
                "hit_scores": [
                    {"chunk_id": h.get("chunk_id"), "score": h.get("score")} for h in hits
                ],
            }
        )

    summary = {
        "n_questions": len(questions),
        "retrieval_pass": retrieval_pass,
        "answer_pass": answer_pass,
        "all_pass": retrieval_pass == len(questions) and answer_pass == len(questions),
        "corpus": str(PAPERS_PATH.relative_to(ROOT)),
        "model": "EvidenceBoundStub",
        "cases": rows,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"Summary: retrieval {retrieval_pass}/{len(questions)}, "
        f"answer {answer_pass}/{len(questions)} -> "
        f"{'ALL PASS' if summary['all_pass'] else 'SOME FAILED'}"
    )
    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
