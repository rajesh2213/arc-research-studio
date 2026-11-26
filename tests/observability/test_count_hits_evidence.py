"""retrieve_evidence hit counts must include the evidence list."""

from __future__ import annotations

from observability.recorder import _count_hits


def test_count_hits_reads_evidence_key() -> None:
    assert _count_hits({"evidence": [{"chunk_id": "a"}, {"chunk_id": "b"}]}) == 2
    assert _count_hits({"found": True, "evidence": []}) == 0
    assert _count_hits({"passages": [{"chunk_id": "a"}]}) == 1
