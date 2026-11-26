"""Identity of one indexed chunk set.

The digest covers chunk ids and their text, sorted by chunk id. Catalog field
order and extra record fields are not part of the digest. The digest does not
prove that a retriever ranked those chunks correctly.
"""

from __future__ import annotations

import hashlib
import json

CORPUS_POLICIES = frozenset({"full_catalog", "labelled_then_catalog_prefix"})
DEFAULT_CORPUS_POLICY = "full_catalog"


def canonical_records(records: list[dict[str, str]]) -> list[dict[str, str]]:
    if not isinstance(records, list) or not records:
        raise ValueError("Corpus metadata is invalid")
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Corpus metadata is invalid")
        chunk_id = item.get("chunk_id")
        text = item.get("text")
        if (
            not isinstance(chunk_id, str)
            or not chunk_id.strip()
            or not isinstance(text, str)
            or not text.strip()
        ):
            raise ValueError("Corpus metadata is invalid")
        if chunk_id in seen:
            raise ValueError("Corpus metadata is invalid")
        seen.add(chunk_id)
        pairs.append((chunk_id, text))
    pairs.sort(key=lambda item: item[0])
    return [{"chunk_id": chunk_id, "text": text} for chunk_id, text in pairs]


def corpus_sha256(records: list[dict[str, str]]) -> str:
    encoded = json.dumps(
        canonical_records(records),
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
