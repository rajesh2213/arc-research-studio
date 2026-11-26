"""Deterministic evidence-bound stub for offline smoke/unit tests."""

from __future__ import annotations

import json
import re
from typing import Any


class EvidenceBoundStub:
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

        empty = {
            "answer": "Retrieved evidence is insufficient.",
            "citations": [],
            "reported_findings": [],
            "interpretation": [],
            "evidence_sufficient": False,
            "evidence_gaps": ["No evidence"],
            "disagreements": [],
            "claims": [],
        }
        if "evidence:\n" not in user:
            return json.dumps(empty)
        question_part, evidence_part = user.split("evidence:\n", 1)
        question = question_part.replace("question:\n", "", 1).strip().lower()
        if evidence_part.strip() == "(no retrieved passages)":
            empty["evidence_gaps"] = ["No retrieved passages"]
            return json.dumps(empty)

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

        stop = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "how", "what", "does"}
        q_toks = {
            t
            for t in re.findall(r"[a-z0-9]+", question)
            if len(t) > 2 and t not in stop
        }
        scored = []
        for b in blocks:
            overlap = len(q_toks & set(re.findall(r"[a-z0-9]+", b["text"].lower())))
            scored.append((overlap, b))
        scored.sort(key=lambda x: x[0], reverse=True)
        if not scored or scored[0][0] < 2:
            empty["evidence_gaps"] = ["No lexical support in retrieved passages"]
            return json.dumps(empty)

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
                "claims": [{"text": finding[:500], "citations": [citation]}],
            }
        )
