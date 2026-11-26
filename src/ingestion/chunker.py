from __future__ import annotations

import re
from typing import Any, Literal

from transformers import AutoTokenizer, PreTrainedTokenizerBase

COMMON_HEADINGS = {
    "abstract",
    "introduction",
    "background",
    "related work",
    "related works",
    "method",
    "methods",
    "methodology",
    "experiments",
    "experimental setup",
    "results",
    "discussion",
    "limitations",
    "conclusion",
    "conclusions",
    "references",
}

DEFAULT_TOKENIZER = "sentence-transformers/all-MiniLM-L6-v2"


def detect_heading(line: str) -> str | None:
    candidate = line.strip()
    if not candidate:
        return None

    candidate = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", candidate).strip()
    candidate = candidate.rstrip(":").strip()

    if candidate.lower() in COMMON_HEADINGS:
        return candidate
    return None


def _validate_chunk_params(chunk_size: int, overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")


def _make_chunk(
    paper_id: str,
    chunk_index: int,
    section: str,
    window_tokens: list[int],
    window_pages: list[int],
    tokenizer: PreTrainedTokenizerBase,
    strategy: str,
) -> dict[str, Any] | None:
    chunk_text = tokenizer.decode(window_tokens, skip_special_tokens=True).strip()
    if not chunk_text or not window_pages:
        return None
    return {
        "paper_id": paper_id,
        "chunk_id": f"{paper_id}_chunk_{chunk_index:03d}",
        "section": section,
        "page_start": min(window_pages),
        "page_end": max(window_pages),
        "text": chunk_text,
        "token_count": len(window_tokens),
        "strategy": strategy,
    }


def section_aware_chunks(
    paper_id: str,
    pages: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[dict[str, Any]]:
    _validate_chunk_params(chunk_size, overlap)

    sections: list[dict[str, Any]] = []
    current_section = "Unknown"
    current_segments: list[dict[str, Any]] = []

    def save_section() -> None:
        nonlocal current_segments
        if current_segments:
            sections.append(
                {"section": current_section, "segments": current_segments}
            )
        current_segments = []

    for page in pages:
        page_number = page["page_number"]
        for line in (page.get("text") or "").splitlines():
            heading = detect_heading(line)
            if heading is not None:
                save_section()
                current_section = heading
                continue
            if line.strip():
                current_segments.append(
                    {"text": line.strip(), "page_number": page_number}
                )
    save_section()

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap

    for section_data in sections:
        section_name = section_data["section"]
        token_ids: list[int] = []
        token_pages: list[int] = []

        for segment in section_data["segments"]:
            ids = tokenizer.encode(segment["text"], add_special_tokens=False)
            token_ids.extend(ids)
            token_pages.extend([segment["page_number"]] * len(ids))

        start = 0
        while start < len(token_ids):
            end = min(start + chunk_size, len(token_ids))
            chunk = _make_chunk(
                paper_id=paper_id,
                chunk_index=len(chunks) + 1,
                section=section_name,
                window_tokens=token_ids[start:end],
                window_pages=token_pages[start:end],
                tokenizer=tokenizer,
                strategy="section_aware",
            )
            if chunk is not None:
                chunks.append(chunk)
            if end >= len(token_ids):
                break
            start += step

    return chunks


def fixed_size_chunks(
    paper_id: str,
    pages: list[dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[dict[str, Any]]:
    _validate_chunk_params(chunk_size, overlap)

    all_token_ids: list[int] = []
    token_pages: list[int] = []

    for page in pages:
        page_number = page["page_number"]
        text = page.get("text") or ""
        if not text.strip():
            continue
        page_tokens = tokenizer.encode(text, add_special_tokens=False)
        all_token_ids.extend(page_tokens)
        token_pages.extend([page_number] * len(page_tokens))

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    start = 0

    while start < len(all_token_ids):
        end = min(start + chunk_size, len(all_token_ids))
        chunk = _make_chunk(
            paper_id=paper_id,
            chunk_index=len(chunks) + 1,
            section="Unknown",
            window_tokens=all_token_ids[start:end],
            window_pages=token_pages[start:end],
            tokenizer=tokenizer,
            strategy="fixed_size",
        )
        if chunk is not None:
            chunks.append(chunk)
        if end >= len(all_token_ids):
            break
        start += step

    return chunks


def chunk_pages(
    paper_id: str,
    pages: list[dict[str, Any]],
    chunk_size: int = 512,
    overlap: int = 64,
    strategy: Literal["fixed_size", "section_aware"] = "fixed_size",
    tokenizer_name: str = DEFAULT_TOKENIZER,
) -> list[dict[str, Any]]:
    if not paper_id:
        raise ValueError("paper_id is required")
    if not pages:
        raise ValueError("pages are required")
    if strategy not in ("fixed_size", "section_aware"):
        raise ValueError("invalid strategy")

    _validate_chunk_params(chunk_size, overlap)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    if strategy == "fixed_size":
        return fixed_size_chunks(paper_id, pages, tokenizer, chunk_size, overlap)
    return section_aware_chunks(paper_id, pages, tokenizer, chunk_size, overlap)
