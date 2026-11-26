"""Baselines for the AI/ML lab ()."""

from __future__ import annotations

from typing import Any

import numpy as np

BASELINES = (
    {
        "baseline_id": "majority_class",
        "name": "Majority class",
        "kind": "trivial",
    },
    {
        "baseline_id": "logistic_l2",
        "name": "L2 logistic regression (in-process)",
        "kind": "linear",
    },
)


def list_baselines() -> list[dict[str, Any]]:
    return [dict(item) for item in BASELINES]


def majority_accuracy(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    values, counts = np.unique(y, return_counts=True)
    return float(counts.max() / len(y))


def evaluate_baseline(baseline_id: str, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if baseline_id == "majority_class":
        acc = majority_accuracy(y)
        return {"baseline_id": baseline_id, "metric": "accuracy", "value": acc, "trained": False}
    if baseline_id == "logistic_l2":
        from packs.aiml.train import fit_logistic, predict_logistic

        model = fit_logistic(X, y, epochs=40, lr=0.2, l2=0.01)
        pred = predict_logistic(model, X)
        acc = float(np.mean(pred == y)) if len(y) else 0.0
        return {
            "baseline_id": baseline_id,
            "metric": "accuracy",
            "value": acc,
            "trained": True,
            "model_artifact_id": model["artifact_id"],
        }
    raise KeyError(f"unknown baseline_id={baseline_id!r}")
