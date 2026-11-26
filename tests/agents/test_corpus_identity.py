"""Corpus digest checks. The expected bytes are written in the test."""

from __future__ import annotations

import hashlib
import json

import pytest

from agents.corpus_identity import corpus_sha256


def _digest(records: list[dict[str, str]]) -> str:
    encoded = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def test_fingerprint_uses_sorted_id_and_text() -> None:
    records = [
        {"chunk_id": "b", "text": "beta", "paper_id": "ignored"},
        {"chunk_id": "a", "text": "alpha"},
    ]
    expected = _digest(
        [
            {"chunk_id": "a", "text": "alpha"},
            {"chunk_id": "b", "text": "beta"},
        ]
    )

    assert corpus_sha256(records) == expected
    assert corpus_sha256(list(reversed(records))) == expected
    assert corpus_sha256([{"chunk_id": "a", "text": "alpha!"}, {"chunk_id": "b", "text": "beta"}]) != expected
    assert corpus_sha256([{"chunk_id": "c", "text": "alpha"}, {"chunk_id": "b", "text": "beta"}]) != expected


def test_fingerprint_rejects_duplicate_or_blank_records() -> None:
    with pytest.raises(ValueError, match="Corpus metadata is invalid"):
        corpus_sha256(
            [
                {"chunk_id": "a", "text": "alpha"},
                {"chunk_id": "a", "text": "other"},
            ]
        )
    with pytest.raises(ValueError, match="Corpus metadata is invalid"):
        corpus_sha256([{"chunk_id": "a", "text": "  "}])
    with pytest.raises(ValueError, match="Corpus metadata is invalid"):
        corpus_sha256([])
