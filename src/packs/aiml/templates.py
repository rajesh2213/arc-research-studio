"""L1 experiment templates for the AI/ML lab ()."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def train_eval_l1_specification(
    *,
    experiment_id: str = "aiml-train-eval-001",
    dataset_id: str = "synthetic_blobs_2d",
    cost_mode: str = "balanced",
) -> dict[str, Any]:
    computation_request = {
        "dataset_id": dataset_id,
        "cost_mode": cost_mode,
        "execution_class": "in_process_registered",
        "execution_authorized": True,
        "experiment_budget": 1,
        "baseline_metric": "accuracy",
    }
    body: dict[str, Any] = {
        "kind": "exp_experiment_specification",
        "experiment_id": experiment_id,
        "version": 1,
        "complete": True,
        "missing_information": [],
        "execution_class": "in_process_registered",
        "execution_level": "L1",
        "operation": "aiml:train_eval",
        "registered_operation": "aiml:train_eval",
        "computation_request": computation_request,
        "dataset_requirements": {
            "available": True,
            "dataset_id": dataset_id,
            "version": "1",
            "provenance": {"source": "aiml_pack_synthetic"},
            "fingerprint": "fixture-aiml-synthetic-1",
        },
        "baselines": [
            {"name": "majority_class", "available": True, "provenance": "packs.aiml.baselines"},
            {"name": "logistic_l2", "available": True, "provenance": "packs.aiml.baselines"},
        ],
        "metrics": ["accuracy", "train_accuracy", "test_accuracy"],
        "required_capabilities": ["aiml:train_eval"],
        "data_split": {"seed": 0, "kind": "train_test"},
        "ablation_requirements": [],
        "limitations": [
            "Synthetic in-repo data only; no weight download; no generated training code.",
            "L1 NumPy logistic regression under cost-mode caps — not GPU AutoML.",
        ],
        "question": "How does L2 logistic regression compare to majority class on synthetic blobs?",
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def pack_experiment_templates() -> list[dict[str, Any]]:
    return [
        {
            "template_id": "aiml.train_eval.l1",
            "operation": "aiml:train_eval",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "specification": train_eval_l1_specification(),
        },
        {
            "template_id": "aiml.lab_session.l1",
            "operation": "aiml:lab_session",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "dataset_id": "synthetic_blobs_2d",
                "execution_authorized": True,
                "experiment_budget": 1,
                "cost_mode": "balanced",
            },
        },
        {
            "template_id": "aiml.architecture_idea.l1",
            "operation": "aiml:investigate_architecture_idea",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "idea": "Use L2 logistic regression on synthetic blobs",
                "execution_authorized": True,
                "experiment_budget": 1,
                "cost_mode": "balanced",
            },
        },
    ]
