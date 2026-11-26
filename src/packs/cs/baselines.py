"""Baseline algorithm library for the CS pack ().

Baselines are named registered implementations with complexity notes — not
executable user code and not a general algorithm search.
"""

from __future__ import annotations

from typing import Any

BASELINE_LIBRARY: tuple[dict[str, Any], ...] = (
    {
        "baseline_id": "insertion_sort",
        "name": "Insertion sort",
        "family": "comparison_sort",
        "registered_via": "count_sorting_comparisons",
        "metric": "element_comparisons",
        "complexity": {
            "best": "Θ(n)",
            "average": "Θ(n²)",
            "worst": "Θ(n²)",
            "space": "Θ(1) auxiliary",
            "notes": "Counts from the fixed insertion-sort implementation on structured inputs.",
        },
        "stable": True,
        "in_place": True,
    },
    {
        "baseline_id": "merge_sort",
        "name": "Merge sort (top-down)",
        "family": "comparison_sort",
        "registered_via": "count_sorting_comparisons",
        "metric": "element_comparisons",
        "complexity": {
            "best": "Θ(n log n)",
            "average": "Θ(n log n)",
            "worst": "Θ(n log n)",
            "space": "Θ(n) auxiliary",
            "notes": "Counts from the fixed merge-sort implementation; not wall-clock time.",
        },
        "stable": True,
        "in_place": False,
    },
    {
        "baseline_id": "heap_sort",
        "name": "Heap sort (bottom-up build)",
        "family": "comparison_sort",
        "registered_via": "count_heap_sort_comparisons",
        "metric": "key_comparisons",
        "complexity": {
            "best": "Θ(n log n)",
            "average": "Θ(n log n)",
            "worst": "Θ(n log n)",
            "space": "Θ(1) auxiliary",
            "notes": "Counts from the fixed heap-sort sift_down implementation.",
        },
        "stable": False,
        "in_place": True,
    },
)


def list_baselines() -> list[dict[str, Any]]:
    return [dict(item) for item in BASELINE_LIBRARY]


def get_baseline(baseline_id: str) -> dict[str, Any] | None:
    for item in BASELINE_LIBRARY:
        if item["baseline_id"] == baseline_id:
            return dict(item)
    return None


def prior_art_catalog() -> list[dict[str, Any]]:
    """Local prior-art notes for idea-mode matching (not live scholarly retrieval)."""
    return [
        {
            "artifact_id": "prior:insertion_sort",
            "title": "Insertion sort",
            "aliases": ["insertion", "insertionsort", "insertion sort"],
            "baseline_id": "insertion_sort",
            "summary": "Simple quadratic comparison sort; strong on nearly-sorted inputs.",
            "source_class": "pack_local_catalog",
            "live_retrieved": False,
        },
        {
            "artifact_id": "prior:merge_sort",
            "title": "Merge sort",
            "aliases": ["merge", "mergesort", "merge sort"],
            "baseline_id": "merge_sort",
            "summary": "Stable Θ(n log n) comparison sort with linear auxiliary space.",
            "source_class": "pack_local_catalog",
            "live_retrieved": False,
        },
        {
            "artifact_id": "prior:heap_sort",
            "title": "Heap sort",
            "aliases": ["heap", "heapsort", "heap sort"],
            "baseline_id": "heap_sort",
            "summary": "In-place Θ(n log n) comparison sort via binary heap; not stable.",
            "source_class": "pack_local_catalog",
            "live_retrieved": False,
        },
        {
            "artifact_id": "prior:quicksort",
            "title": "Quicksort (reference note only)",
            "aliases": ["quick", "quicksort", "qsort"],
            "baseline_id": None,
            "summary": "Common average Θ(n log n) sort; not a registered ARC baseline in .",
            "source_class": "pack_local_catalog",
            "live_retrieved": False,
            "registered": False,
        },
    ]
