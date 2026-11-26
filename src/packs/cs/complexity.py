"""Complexity notes for CS pack baselines ().

Notes are declarative literature-style summaries tied to registered ops.
They are not proofs derived from timed runs.
"""

from __future__ import annotations

from typing import Any

from packs.cs.baselines import get_baseline, list_baselines


def complexity_notes(*, baseline_ids: list[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = baseline_ids or [item["baseline_id"] for item in list_baselines()]
    for baseline_id in selected:
        baseline = get_baseline(baseline_id)
        if baseline is None:
            rows.append(
                {
                    "baseline_id": baseline_id,
                    "available": False,
                    "note": "No registered baseline with this id in the CS pack library.",
                }
            )
            continue
        rows.append(
            {
                "baseline_id": baseline_id,
                "available": True,
                "name": baseline["name"],
                "complexity": dict(baseline["complexity"]),
                "metric": baseline["metric"],
                "registered_via": baseline["registered_via"],
                "honesty": [
                    "Asymptotic labels are standard textbook characterizations of these algorithms.",
                    "Registered comparison counts are exact for the fixed implementations on structured inputs.",
                    "Wall-clock timings from the harness are observational only and do not prove complexity.",
                ],
            }
        )
    return rows


def match_complexity_for_idea(idea_text: str) -> list[dict[str, Any]]:
    text = (idea_text or "").lower()
    matched_ids: list[str] = []
    for item in list_baselines():
        tokens = {item["baseline_id"].replace("_", " "), item["name"].lower()}
        if any(token in text for token in tokens if token):
            matched_ids.append(item["baseline_id"])
    if not matched_ids:
                                                                     
        matched_ids = [item["baseline_id"] for item in list_baselines()]
    return complexity_notes(baseline_ids=matched_ids)
