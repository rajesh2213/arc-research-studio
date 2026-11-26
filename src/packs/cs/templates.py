"""L1 experiment templates for CS algorithm comparison ()."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def algorithm_comparison_l1_specification(
    *,
    experiment_id: str = "cs-algo-compare-001",
    sizes: list[int] | None = None,
    family: str = "reversed",
) -> dict[str, Any]:
    """EXP-shaped L1 template that points at the CS benchmark harness."""
    sizes = sizes or [8, 16, 32]
    computation_request = {
        "request_id": "bench-cs-l1tpl01",
        "sizes": sizes,
        "family": family,
        "include_animation": True,
    }
    body: dict[str, Any] = {
        "kind": "exp_experiment_specification",
        "experiment_id": experiment_id,
        "version": 1,
        "complete": True,
        "missing_information": [],
        "execution_class": "in_process_registered",
        "execution_level": "L1",
        "operation": "cs:algorithm_benchmark",
        "registered_operation": "cs:algorithm_benchmark",
        "computation_request": computation_request,
        "dataset_requirements": {
            "available": True,
            "dataset_id": "fixture:sorting_input_family",
            "version": "1",
            "provenance": {"source": "cs_pack_structured_inputs"},
            "fingerprint": "fixture-cs-sort-family-1",
        },
        "baselines": [
            {"name": "insertion_sort", "available": True, "provenance": "packs.cs.baselines"},
            {"name": "merge_sort", "available": True, "provenance": "packs.cs.baselines"},
            {"name": "heap_sort", "available": True, "provenance": "packs.cs.baselines"},
        ],
        "metrics": ["comparison_count", "elapsed_ms", "sorted_ok"],
        "required_capabilities": ["deterministic_evaluator", "cs:algorithm_benchmark"],
        "data_split": {"seed": 0, "kind": "none"},
        "ablation_requirements": [],
        "limitations": [
            "Structured inputs only; not a general algorithm search.",
            "Timings are observational; comparison counts are the primary metric.",
        ],
        "question": "How do registered sorting baselines compare on reversed inputs?",
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def pack_experiment_templates() -> list[dict[str, Any]]:
    return [
        {
            "template_id": "cs.sorting_comparisons.l1",
            "operation": "count_sorting_comparisons",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
        },
        {
            "template_id": "cs.algorithm_comparison.l1",
            "operation": "cs:algorithm_benchmark",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "specification": algorithm_comparison_l1_specification(),
        },
        {
            "template_id": "cs.idea_investigation.l1",
            "operation": "cs:investigate_algorithm_idea",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "idea": "Is merge sort better than insertion sort on reversed inputs?",
                "sizes": [8, 16, 32],
                "family": "reversed",
            },
        },
    ]
