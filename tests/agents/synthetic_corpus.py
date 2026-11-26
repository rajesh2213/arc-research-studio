"""Synthetic retrieval corpus for experiment-worker tests.

Every passage was written for these tests and describes invented systems. None is taken from a paper, and the
identifiers do not name real documents. There are more chunks than the worker's 16-chunk prefix limit, so both
corpus policies are exercised. Tests that need the real paper corpus are in ``test_local_corpus_integration.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

CATALOG_RELATIVE = Path("datasets") / "research" / "chunk_catalog.jsonl"

_PASSAGES: dict[str, list[str]] = {
    "synthetic_alpha": [
        "Heron is an invented tide gauge network used only as test material for retrieval code.",
        "Heron calibration corrects slow sensor drift by comparing each tide gauge against a buoy reference every night.",
        "The Heron buoy reference is kept in a sealed housing so that its pressure readings stay stable.",
        "After calibration, Heron gauges report drift-corrected water levels and flag any gauge whose correction exceeds a limit.",
        "Heron stores raw and corrected readings side by side so the correction can be audited later.",
        "Storm surges make Heron calibration unreliable, so corrections are paused while wave height is high.",
        "The Heron network logs battery voltage, housing temperature and signal strength for each gauge.",
        "A Heron gauge that misses three nightly calibrations is marked stale until a technician inspects it.",
        "Heron expresses each drift correction as an offset plus a small linear term in elapsed days.",
        "Heron technicians replace the pressure membrane when the linear drift term grows for a month.",
        "Heron publishes hourly summaries; the minute-level readings stay on the gauge for a week.",
        "Coastal planners use Heron summaries to compare seasonal water levels between harbours.",
    ],
    "synthetic_beta": [
        "Quill is an invented index compression scheme used only as test material for retrieval code.",
        "Quill groups posting lists into blocks of 128 document numbers and stores the gaps between them.",
        "Quill encodes each block's gaps with a variable bit width chosen from the largest gap in the block.",
        "Decoding a Quill block needs only the bit width and the first document number of the block.",
        "Quill keeps a skip table so a query can jump over blocks that cannot contain a match.",
        "Larger Quill blocks compress better but make skipping coarser, so block size is a trade-off.",
        "Quill stores term frequencies in a separate stream from document numbers.",
        "Quill rebuilds its skip table after every merge of index segments.",
        "Quill measures compression as bits per posting, averaged over every term in the index.",
        "When gaps are uniform, Quill's variable bit width falls to a few bits per posting.",
        "Quill does not compress stored text; it applies only to the inverted index.",
        "Quill benchmarks report decoding speed in postings per second on one processor core.",
    ],
}

CHUNKS: list[dict[str, str]] = [
    {"chunk_id": f"{paper}_chunk_{index:03d}", "paper_id": paper, "text": text}
    for paper, texts in _PASSAGES.items()
    for index, text in enumerate(texts)
]


def catalog_rows() -> list[dict[str, str]]:
    """The rows the worker indexes: identifier and text, in catalog order."""
    return [{"chunk_id": row["chunk_id"], "text": row["text"]} for row in CHUNKS]


def write_dataset_root(root: Path) -> Path:
    """Write the corpus where the worker looks for the registered catalog under ``root``."""
    path = root / CATALOG_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in CHUNKS), encoding="utf-8")
    return root
