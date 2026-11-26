from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader


def _assess_page(text: str) -> tuple[str, list[str]]:
    warnings: list[str] = []

    if not text.strip():
        return "empty", ["No extractable text found"]

    if len(text.strip()) < 30:
        warnings.append("Very little text extracted")

    replacement_count = text.count("\uFFFD")
    if replacement_count:
        warnings.append(f"Found {replacement_count} replacement character(s)")

    if warnings:
        return "suspicious", warnings

    return "ok", []


def extract_pdf(pdf_path: str | Path) -> dict[str, Any]:
    path = Path(pdf_path)

    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Invalid PDF file: {path}")

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDF file: {path}")

    pages: list[dict[str, Any]] = []
    document_warnings: list[str] = []

    for page_number, page in enumerate(reader.pages, start=1):
        try:
            extracted = page.extract_text()
            text = (extracted or "").strip()
            status, warnings = _assess_page(text)
            pages.append(
                {
                    "page_number": page_number,
                    "text": text,
                    "char_count": len(text),
                    "status": status,
                    "warnings": warnings,
                }
            )
        except Exception as e:
            pages.append(
                {
                    "page_number": page_number,
                    "text": "",
                    "char_count": 0,
                    "status": "error",
                    "warnings": [f"Error extracting page {page_number}: {e}"],
                }
            )

    if not pages:
        document_warnings.append("No pages extracted from the document")

    empty_or_error = [
        p["page_number"] for p in pages if p["status"] in {"empty", "error"}
    ]
    suspicious = [p["page_number"] for p in pages if p["status"] == "suspicious"]

    if empty_or_error:
        document_warnings.append(
            f"Empty or failed extraction on pages: {empty_or_error}"
        )
    if suspicious:
        document_warnings.append(
            f"Suspicious extraction quality on pages: {suspicious}"
        )

    return {
        "source": str(path.resolve()),
        "page_count": len(pages),
        "pages": pages,
        "warnings": document_warnings,
    }
