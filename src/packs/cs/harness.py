"""Algorithm benchmark harness for the CS pack ().

Runs registered sorting baselines with comparison counts and optional process
timings. Emits ``experiment_progress`` events when a recorder is supplied.
Does not execute user-supplied code.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from packs.cs.animation import MAX_ANIMATION_N, insertion_sort_steps, maybe_animation_for_size
from packs.cs.baselines import list_baselines
from science.heap_sort_comparisons import heap_sort_counts
from science.sorting_comparisons import extremal_input, insertion_sort_counts, merge_sort_counts

DEFAULT_SIZES = (8, 16, 32)
DEFAULT_FAMILY = "reversed"                                


def _values_for(n: int, family: str) -> list[int]:
    if family in {"sorted", "ascending"}:
        return extremal_input("sorted", n)
    if family in {"reversed", "descending"}:
        return extremal_input("reversed", n)
    if family == "merge_interleaved":
        return extremal_input("merge_interleaved", n)
    raise ValueError(f"unsupported input family: {family}")


def _time_call(fn: Callable[[], Any]) -> tuple[Any, float]:
    started = time.perf_counter()
    result = fn()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return result, elapsed_ms


def run_algorithm_benchmarks(payload: dict[str, Any] | None = None, *, events: Any = None) -> dict[str, Any]:
    """Benchmark registered CS baselines on structured inputs.

    Payload keys:
    - sizes: list[int] (default 8,16,32; each capped at 256)
    - family: sorted | reversed | merge_interleaved
    - baselines: optional subset of baseline ids
    - include_animation: bool (default True for n <= animation cap)
    - request_id: optional label
    """
    body = payload if isinstance(payload, dict) else {}
    sizes_raw = body.get("sizes") or list(DEFAULT_SIZES)
    sizes = [max(1, min(int(n), 256)) for n in sizes_raw if isinstance(n, (int, float)) and not isinstance(n, bool)]
    if not sizes:
        sizes = list(DEFAULT_SIZES)
    family = str(body.get("family") or DEFAULT_FAMILY)
    wanted = body.get("baselines")
    wanted_ids = None if not isinstance(wanted, list) else {str(item) for item in wanted}
    include_animation = bool(body.get("include_animation", True))
    request_id = str(body.get("request_id") or "bench-cs-default")

    baselines = [item for item in list_baselines() if wanted_ids is None or item["baseline_id"] in wanted_ids]
    if events is not None and hasattr(events, "experiment_progress"):
        events.experiment_progress("started", detail=f"cs_benchmark:{request_id}:sizes={len(sizes)}")

    rows: list[dict[str, Any]] = []
    animations: list[dict[str, Any]] = []
    for index, n in enumerate(sizes):
        if events is not None and hasattr(events, "experiment_progress"):
            events.experiment_progress("progressed", detail=f"size={n} ({index + 1}/{len(sizes)})")
        try:
            values = _values_for(n, family)
        except ValueError as exc:
            rows.append({"n": n, "family": family, "error": str(exc), "executed": False})
            continue
        for baseline in baselines:
            baseline_id = baseline["baseline_id"]
            if baseline_id == "insertion_sort":

                def _run() -> tuple[list[int], int, int]:
                    return insertion_sort_counts(list(values))

                (output, comparisons, shifts), elapsed_ms = _time_call(_run)
                row = {
                    "baseline_id": baseline_id,
                    "n": n,
                    "family": family,
                    "metric": "element_comparisons",
                    "comparison_count": comparisons,
                    "shifts": shifts,
                    "elapsed_ms": elapsed_ms,
                    "sorted_ok": output == sorted(values),
                    "executed": True,
                    "registered_via": baseline["registered_via"],
                }
            elif baseline_id == "merge_sort":

                def _run_merge() -> tuple[list[int], int]:
                    return merge_sort_counts(list(values))

                (output, comparisons), elapsed_ms = _time_call(_run_merge)
                row = {
                    "baseline_id": baseline_id,
                    "n": n,
                    "family": family,
                    "metric": "element_comparisons",
                    "comparison_count": comparisons,
                    "elapsed_ms": elapsed_ms,
                    "sorted_ok": output == sorted(values),
                    "executed": True,
                    "registered_via": baseline["registered_via"],
                }
            elif baseline_id == "heap_sort":

                def _run_heap() -> tuple[list[int], int, int]:
                    return heap_sort_counts(list(values))

                (output, build_cmp, extract_cmp), elapsed_ms = _time_call(_run_heap)
                row = {
                    "baseline_id": baseline_id,
                    "n": n,
                    "family": family,
                    "metric": "key_comparisons",
                    "comparison_count": build_cmp + extract_cmp,
                    "build_comparisons": build_cmp,
                    "extraction_comparisons": extract_cmp,
                    "elapsed_ms": elapsed_ms,
                    "sorted_ok": output == sorted(values),
                    "executed": True,
                    "registered_via": baseline["registered_via"],
                }
            else:
                row = {"baseline_id": baseline_id, "n": n, "executed": False, "error": "unknown_baseline"}
            rows.append(row)

        if include_animation and n <= MAX_ANIMATION_N and family == "reversed":
            animations.append(insertion_sort_steps(values))
        elif include_animation and n <= MAX_ANIMATION_N:
            animations.append(maybe_animation_for_size(n, reversed_prefix=0 if family == "sorted" else n))

    if events is not None and hasattr(events, "experiment_progress"):
        events.experiment_progress("completed", detail=f"cs_benchmark:{request_id}:rows={len(rows)}")

    return {
        "kind": "cs_algorithm_benchmark_report",
        "schema_version": 1,
        "request_id": request_id,
        "family": family,
        "sizes": sizes,
        "baselines": [item["baseline_id"] for item in baselines],
        "rows": rows,
        "animations": animations,
        "executed": any(item.get("executed") for item in rows),
        "prose_only": False,
        "discovery_claim": False,
        "honesty": [
            "Comparison counts come from fixed registered implementations on structured inputs.",
            "elapsed_ms is process wall time for this harness call — observational only, not a complexity proof.",
            "No user-supplied code was executed.",
        ],
        "visualization_renderer_ids": ["cs.comparison_bars", "cs.sort_step_replay"],
    }
