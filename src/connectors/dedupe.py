"""Deduplicate scholarly hits by DOI / arXiv id / title ()."""

from __future__ import annotations

import re
from typing import Any

from connectors.arxiv import normalize_arxiv_id

_DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)


def normalize_doi(value: str | None) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    text = re.sub(r"^https?://(dx\.)?doi\.org/", "", text, flags=re.IGNORECASE)
    match = _DOI_RE.search(text)
    if not match:
        return None
    return match.group(0).lower().rstrip(".")


def hit_identity_keys(hit: dict[str, Any]) -> list[str]:
    """Stable identity keys for a hit (ordered: doi, arxiv, title)."""
    keys: list[str] = []
    doi = normalize_doi(
        str(hit.get("doi") or hit.get("DOI") or "")
        or str((hit.get("external_ids") or {}).get("doi") or "")
    )
    if doi:
        keys.append(f"doi:{doi}")
    arxiv = normalize_arxiv_id(str(hit.get("arxiv_id") or hit.get("id") or ""))
    if not arxiv:
        for value in (
            hit.get("arxiv_id"),
            (hit.get("external_ids") or {}).get("arxiv"),
            hit.get("id"),
        ):
            if isinstance(value, str):
                arxiv = normalize_arxiv_id(value)
                if arxiv:
                    break
    if arxiv:
                                                                       
        base = re.sub(r"v\d+$", "", arxiv, flags=re.IGNORECASE)
        keys.append(f"arxiv:{base.lower()}")
    title = str(hit.get("title") or "").strip().lower()
    title = re.sub(r"\s+", " ", title)
    if title:
        keys.append(f"title:{title[:160]}")
    return keys


def dedupe_hits(hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep first occurrence per DOI/arXiv/title identity. Later connectors lose duplicates."""
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    dropped = 0
    by_connector: dict[str, int] = {}
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        keys = hit_identity_keys(hit)
        if keys and any(key in seen for key in keys):
            dropped += 1
            continue
        for key in keys:
            seen.add(key)
        connector = str(hit.get("connector_id") or hit.get("source") or "unknown")
        by_connector[connector] = by_connector.get(connector, 0) + 1
        unique.append(hit)
    return unique, {
        "input_count": len(hits),
        "unique_count": len(unique),
        "duplicates_dropped": dropped,
        "kept_by_connector": by_connector,
    }
