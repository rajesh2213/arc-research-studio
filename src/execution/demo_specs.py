"""Deterministic L1 experiment specifications for  demos/tests."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def constant_acceleration_l1_specification(
    *,
    experiment_id: str = "l1-const-accel-001",
    request_id: str = "sim-l1accel01",
    x0: float = 0.0,
    v0: float = 0.0,
    acceleration: float = 2.0,
    duration: float = 1.0,
    sample_count: int = 5,
) -> dict[str, Any]:
    """Complete EXP-01-shaped spec that names ``simulate_constant_acceleration``."""
    computation_request = {
        "request_id": request_id,
        "x0": x0,
        "v0": v0,
        "acceleration": acceleration,
        "duration": duration,
        "sample_count": sample_count,
    }
    body: dict[str, Any] = {
        "kind": "exp_experiment_specification",
        "experiment_id": experiment_id,
        "version": 1,
        "complete": True,
        "missing_information": [],
        "execution_class": "in_process_registered",
        "execution_level": "L1",
        "operation": "simulate_constant_acceleration",
        "registered_operation": "simulate_constant_acceleration",
        "computation_request": computation_request,
        "dataset_requirements": {
            "available": True,
            "dataset_id": "fixture:constant_acceleration_kinematics",
            "version": "1",
            "provenance": {"source": "registered_physics_fixture"},
            "fingerprint": "fixture-const-accel-1",
        },
        "baselines": [
            {
                "name": "closed_form_kinematics",
                "available": True,
                "provenance": "science.constant_acceleration",
            }
        ],
        "metrics": ["position_error", "velocity_error", "status"],
        "metric_definitions": {
            "position_error": "absolute position residual vs closed form",
            "velocity_error": "absolute velocity residual vs closed form",
            "status": "simulator status",
        },
        "required_capabilities": ["deterministic_evaluator"],
        "data_split": {"seed": 0, "kind": "none"},
        "ablation_requirements": [],
        "limitations": ["Bounded registered kinematics only; not a general lab."],
        "question": "Does constant acceleration match closed-form kinematics?",
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def sorting_comparisons_l1_specification(
    *,
    experiment_id: str = "l1-sort-cmp-001",
    request_id: str = "sim-l1sort001",
) -> dict[str, Any]:
    """Complete EXP-01-shaped CS spec for ``count_sorting_comparisons``."""
    computation_request = {
        "request_id": request_id,
        "input_size": 8,
        "reversed_prefix": 8,
    }
    body: dict[str, Any] = {
        "kind": "exp_experiment_specification",
        "experiment_id": experiment_id,
        "version": 1,
        "complete": True,
        "missing_information": [],
        "execution_class": "in_process_registered",
        "execution_level": "L1",
        "operation": "count_sorting_comparisons",
        "registered_operation": "count_sorting_comparisons",
        "computation_request": computation_request,
        "dataset_requirements": {
            "available": True,
            "dataset_id": "fixture:sorting_input_family",
            "version": "1",
            "provenance": {"source": "registered_cs_fixture"},
            "fingerprint": "fixture-sort-1",
        },
        "baselines": [{"name": "insertion_sort_counts", "available": True, "provenance": "science.sorting_comparisons"}],
        "metrics": ["comparison_count", "status"],
        "required_capabilities": ["deterministic_evaluator"],
        "data_split": {"seed": 0, "kind": "none"},
        "ablation_requirements": [],
        "limitations": ["Fixed sorting comparison counter only."],
        "question": "How many comparisons does insertion sort make on reversed input?",
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def constant_acceleration_l2_specification(
    *,
    experiment_id: str = "l2-const-accel-001",
    request_id: str = "sim-l2accel01",
    sample_count: int = 500,
) -> dict[str, Any]:
    """L2-shaped registered kinematics with higher sample count under L2 caps."""
    body = constant_acceleration_l1_specification(
        experiment_id=experiment_id,
        request_id=request_id,
        sample_count=sample_count,
    )
    body["execution_class"] = "l2_local"
    body["execution_level"] = "L2"
    body["limitations"] = [
        "L2 local scientific registered kinematics; not physical experiment; not generated code.",
    ]
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body
