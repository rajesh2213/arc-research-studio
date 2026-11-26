"""Load and normalize contradiction_eval_subset.json (v1 list or v2 object)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_contradiction_subset(path: str | Path) -> dict[str, Any]:
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        return {
            "version": "legacy-list",
            "taxonomy_doc": "datasets/research/contradiction_eval_subset.json",
            "definitions": {},
            "cases": raw,
        }
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError(f"Invalid contradiction subset format: {path}")
    return raw


def contradiction_cases(path: str | Path) -> list[dict[str, Any]]:
    return list(load_contradiction_subset(path)["cases"])
