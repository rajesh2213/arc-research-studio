from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence


class TextGenerator(Protocol):
    def generate(
        self,
        prompt: str | None = None,
        *,
        messages: Sequence[dict[str, str]] | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> str: ...

_DEFAULT_PROMPT_PATH = (
    Path(__file__).resolve().parents[1] / "prompts" / "rag_answer.txt"
)


def default_rag_prompt_path() -> Path:
    return _DEFAULT_PROMPT_PATH


def load_rag_prompt(path: str | Path | None = None) -> str:
    prompt_path = Path(path) if path is not None else _DEFAULT_PROMPT_PATH
    text = prompt_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"RAG prompt is empty: {prompt_path}")
    return text


def format_evidence(chunks: Sequence[dict[str, Any]]) -> str:
    if not chunks:
        return "(no retrieved passages)"

    blocks: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        paper_ref = chunk.get("paper_title") or chunk.get("paper_id") or "unknown"
        chunk_id = chunk.get("chunk_id", "unknown")
        section = chunk.get("section") or ""
        page_start = chunk.get("page_start")
        page_end = chunk.get("page_end")
        score = chunk.get("score")
        text = (chunk.get("text") or "").strip()

        header = (
            f"[{index}] paper_ref={paper_ref!r} chunk_id={chunk_id!r} "
            f"section={section!r} pages={page_start}-{page_end}"
        )
        if score is not None:
            header += f" score={float(score):.4f}"
        blocks.append(f"{header}\n{text}")

    return "\n\n".join(blocks)


def build_rag_messages(
    question: str,
    chunks: Sequence[dict[str, Any]],
    *,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    if not question or not question.strip():
        raise ValueError("question is required")

    prompt_body = system_prompt or load_rag_prompt()
    evidence = format_evidence(chunks)
    user_content = (
        f"question:\n{question.strip()}\n\n"
        f"evidence:\n{evidence}"
    )
    return [
        {"role": "system", "content": prompt_body},
        {"role": "user", "content": user_content},
    ]


@dataclass
class RAGAnswer:
    raw: str
    parsed: dict[str, Any] | None = None

    @property
    def answer(self) -> str:
        if self.parsed and isinstance(self.parsed.get("answer"), str):
            return self.parsed["answer"]
        return self.raw


def _try_repair_truncated_json(text: str) -> dict[str, Any] | None:
    """Best-effort close of truncated JSON objects (common when max_tokens hits)."""
    start = text.find("{")
    if start == -1:
        return None
    snippet = text[start:].rstrip()
    in_string = False
    escape = False
    stack: list[str] = []
    for ch in snippet:
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch in "{[":
            stack.append(ch)
        elif ch == "}" and stack and stack[-1] == "{":
            stack.pop()
        elif ch == "]" and stack and stack[-1] == "[":
            stack.pop()
    if in_string:
        snippet += '"'
    while snippet and snippet[-1] in ",: \t\n":
        snippet = snippet[:-1]
    # Close containers in reverse nesting order.
    for opener in reversed(stack):
        snippet += "}" if opener == "{" else "]"
    try:
        data = json.loads(snippet)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_rag_response(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(stripped[start : end + 1])
            except json.JSONDecodeError:
                data = _try_repair_truncated_json(stripped)
        else:
            data = _try_repair_truncated_json(stripped)
        if data is None:
            return None
    return data if isinstance(data, dict) else None


def _chunk_lookup(chunks: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        str(chunk["chunk_id"]): chunk
        for chunk in chunks
        if chunk.get("chunk_id") is not None and str(chunk["chunk_id"]).strip()
    }


def _sanitize_citation_dict(
    citation: dict[str, Any],
    by_id: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    """Keep only citations whose chunk_id is in retrieved evidence; copy provenance."""
    chunk_id = citation.get("chunk_id")
    if chunk_id is None or not str(chunk_id).strip():
        return None
    chunk_id_s = str(chunk_id).strip()
    chunk = by_id.get(chunk_id_s)
    if chunk is None:
        return None

    paper_ref = chunk.get("paper_title") or chunk.get("paper_id") or citation.get("paper_ref")
    cleaned = dict(citation)
    cleaned["chunk_id"] = chunk_id_s
    cleaned["paper_ref"] = paper_ref
    if chunk.get("paper_id") is not None:
        cleaned["paper_id"] = chunk["paper_id"]
    if chunk.get("page_start") is not None:
        cleaned["page_start"] = chunk["page_start"]
    if chunk.get("page_end") is not None:
        cleaned["page_end"] = chunk["page_end"]
    return cleaned


def sanitize_rag_citations(
    parsed: dict[str, Any] | None,
    chunks: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Drop unknown/missing citations and overwrite page/paper fields from evidence.

    Returns (sanitized_parsed, stats). Does not invent citations.
    """
    stats: dict[str, Any] = {
        "dropped": 0,
        "rewritten": 0,
        "kept": 0,
        "dropped_chunk_ids": [],
    }
    if not isinstance(parsed, dict):
        return parsed, stats

    by_id = _chunk_lookup(chunks)
    out = dict(parsed)

    def clean_list(items: Any) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        if not isinstance(items, list):
            return cleaned
        for item in items:
            if not isinstance(item, dict):
                continue
            before_id = item.get("chunk_id")
            fixed = _sanitize_citation_dict(item, by_id)
            if fixed is None:
                stats["dropped"] += 1
                stats["dropped_chunk_ids"].append(before_id)
                continue
            stats["kept"] += 1
            if (
                fixed.get("page_start") != item.get("page_start")
                or fixed.get("page_end") != item.get("page_end")
                or fixed.get("paper_ref") != item.get("paper_ref")
            ):
                stats["rewritten"] += 1
            cleaned.append(fixed)
        return cleaned

    if "citations" in out:
        out["citations"] = clean_list(out.get("citations"))

    if isinstance(out.get("claims"), list):
        claims_out = []
        for claim in out["claims"]:
            if not isinstance(claim, dict):
                continue
            claim_copy = dict(claim)
            if "citations" in claim_copy:
                claim_copy["citations"] = clean_list(claim_copy.get("citations"))
            claims_out.append(claim_copy)
        out["claims"] = claims_out

    if isinstance(out.get("disagreements"), list):
        disagreements_out = []
        for disagreement in out["disagreements"]:
            if not isinstance(disagreement, dict):
                continue
            d_copy = dict(disagreement)
            positions = d_copy.get("positions")
            if isinstance(positions, list):
                cleaned_positions = []
                for pos in positions:
                    if not isinstance(pos, dict):
                        continue
                    pos_copy = dict(pos)
                    chunk_id = pos_copy.get("chunk_id")
                    if chunk_id is None or str(chunk_id).strip() not in by_id:
                        stats["dropped"] += 1
                        stats["dropped_chunk_ids"].append(chunk_id)
                        continue
                    chunk = by_id[str(chunk_id).strip()]
                    pos_copy["chunk_id"] = str(chunk_id).strip()
                    pos_copy["paper_ref"] = (
                        chunk.get("paper_title")
                        or chunk.get("paper_id")
                        or pos_copy.get("paper_ref")
                    )
                    stats["kept"] += 1
                    cleaned_positions.append(pos_copy)
                d_copy["positions"] = cleaned_positions
            disagreements_out.append(d_copy)
        out["disagreements"] = disagreements_out

    return out, stats


def answer_question(
    question: str,
    chunks: Sequence[dict[str, Any]],
    model: TextGenerator,
    *,
    system_prompt: str | None = None,
    max_new_tokens: int = 1536,
    temperature: float = 0.0,
    sanitize_citations: bool = True,
) -> RAGAnswer:
    messages = build_rag_messages(
        question,
        chunks,
        system_prompt=system_prompt,
    )
    # Make allowed IDs explicit so the model copies rather than invents.
    allowed = [str(c["chunk_id"]) for c in chunks if c.get("chunk_id")]
    if allowed and messages and messages[-1].get("role") == "user":
        messages[-1] = {
            "role": "user",
            "content": (
                messages[-1]["content"]
                + "\n\nallowed_chunk_ids:\n"
                + ", ".join(allowed)
                + "\nCite only these chunk_ids. Copy page_start/page_end from the evidence headers."
            ),
        }
    raw = model.generate(
        messages=messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    parsed = parse_rag_response(raw)
    if sanitize_citations and parsed is not None:
        parsed, _stats = sanitize_rag_citations(parsed, chunks)
    return RAGAnswer(raw=raw, parsed=parsed)
