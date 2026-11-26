"""Bounded L1 in-process train/eval ().

Uses NumPy logistic regression on synthetic data only. No weight downloads,
no generated training code, no third-party checkpoint scrape.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from packs.aiml.datasets import load_split
from science.independent_validation import canonical_fingerprint

ETHICAL_LIMITS = (
    "Only ARC-run synthetic/local training artifacts may be exported or compared.",
    "Do not scrape, download, or exfiltrate third-party proprietary model weights.",
    "This lab never fetches Hugging Face / vendor checkpoints.",
    "Novelty claims about architectures are forbidden without separate evidence.",
)


def fit_logistic(
    X: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 50,
    lr: float = 0.2,
    l2: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Train a tiny binary logistic regression; return weights + curve."""
    epochs = max(1, min(int(epochs), 200))
    rng = np.random.default_rng(int(seed))
    n, d = X.shape
    w = rng.normal(0.0, 0.1, size=d)
    b = 0.0
    losses: list[float] = []
    accs: list[float] = []
    for _ in range(epochs):
        logits = X @ w + b
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        loss = float(-np.mean(y * np.log(probs + 1e-9) + (1 - y) * np.log(1 - probs + 1e-9)) + 0.5 * l2 * float(np.dot(w, w)))
        losses.append(loss)
        preds = (probs >= 0.5).astype(int)
        accs.append(float(np.mean(preds == y)))
        grad_w = (X.T @ (probs - y)) / n + l2 * w
        grad_b = float(np.mean(probs - y))
        w = w - lr * grad_w
        b = b - lr * grad_b
    weights = {"w": [float(v) for v in w], "b": float(b), "l2": float(l2), "n_features": int(d)}
    artifact_id = "mlw-" + canonical_fingerprint(weights)[:16]
    return {
        "kind": "aiml_logistic_model",
        "artifact_id": artifact_id,
        "weights": weights,
        "weights_digest": canonical_fingerprint(weights),
        "curve": {"loss": losses, "accuracy": accs, "epochs": epochs},
        "source": "arc_run_synthetic",
        "third_party_weights": False,
        "ethical_limits": list(ETHICAL_LIMITS),
    }


def predict_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    weights = model["weights"]
    w = np.asarray(weights["w"], dtype=float)
    b = float(weights["b"])
    logits = X @ w + b
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
    return (probs >= 0.5).astype(int)


def predict_proba_logistic(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    weights = model["weights"]
    w = np.asarray(weights["w"], dtype=float)
    b = float(weights["b"])
    logits = X @ w + b
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))


def run_bounded_train_eval(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Authorized L1 train/eval under caps. Refuses when unauthorized."""
    body = payload if isinstance(payload, dict) else {}
    execution_authorized = bool(body.get("execution_authorized", False))
    experiment_budget = int(body.get("experiment_budget") or 0)
    execution_class = str(body.get("execution_class") or "in_process_registered")
    cost_mode = str(body.get("cost_mode") or "balanced")

    if execution_class not in {"in_process_registered", "l1"}:
        return _refuse(
            "execution_class_denied",
            f" lab only authorizes L1 in_process_registered (got {execution_class!r}).",
            execution_authorized=execution_authorized,
            experiment_budget=experiment_budget,
        )
    if not execution_authorized:
        return _refuse(
            "not_authorized",
            "Train/eval requires execution_authorized=true for this lab session.",
            execution_authorized=False,
            experiment_budget=experiment_budget,
        )
    if experiment_budget <= 0:
        return _refuse(
            "budget_required",
            "L1 train/eval requires experiment_budget > 0 for this authorized session.",
            execution_authorized=True,
            experiment_budget=experiment_budget,
        )

    from packs.aiml.efficiency import resolve_train_caps

    caps = resolve_train_caps(cost_mode)
    dataset_id = str(body.get("dataset_id") or "synthetic_blobs_2d")
    seed = int(body.get("seed") or 0)
    n = min(int(body.get("n") or caps["max_samples"]), caps["max_samples"])
    epochs = min(int(body.get("epochs") or caps["max_epochs"]), caps["max_epochs"])

    train = load_split(dataset_id, split="train", n=n, seed=seed)
    test = load_split(dataset_id, split="test", n=n, seed=seed)
    model = fit_logistic(train["X"], train["y"], epochs=epochs, seed=seed)
    train_pred = predict_logistic(model, train["X"])
    test_pred = predict_logistic(model, test["X"])
    train_acc = float(np.mean(train_pred == train["y"]))
    test_acc = float(np.mean(test_pred == test["y"]))

    from packs.aiml.artifacts import register_model
    from packs.aiml.baselines import evaluate_baseline, majority_accuracy
    from packs.aiml.curves import RENDERER_ID, seal_curve_chart, validate_curve_document

    majority = majority_accuracy(test["y"])
    baseline_rows = [
        evaluate_baseline("majority_class", test["X"], test["y"]),
    ]
    registered = register_model(model)
    curve_doc = seal_curve_chart(
        model["curve"],
        title="Training accuracy curve",
        metric="accuracy",
        artifact_id=model["artifact_id"],
    )
    curve_render = validate_curve_document(curve_doc)
    body_out: dict[str, Any] = {
        "kind": "aiml_bounded_train_eval",
        "status": "completed",
        "ok": True,
        "started": True,
        "execution_class": "in_process_registered",
        "execution_authorized": True,
        "experiment_budget": experiment_budget,
        "budget_consumed": 1,
        "cost_mode": cost_mode,
        "caps": caps,
        "dataset": {
            "dataset_id": dataset_id,
            "n": n,
            "seed": seed,
            "train_n": train["n_split"],
            "test_n": test["n_split"],
            "downloaded": False,
        },
        "metrics": {
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
            "majority_test_accuracy": majority,
            "baseline_metric": str(body.get("baseline_metric") or "accuracy"),
        },
        "baselines": baseline_rows,
        "curves": model["curve"],
        "curve_document": curve_doc,
        "curve_renderer": curve_render,
        "renderer_id": RENDERER_ID,
        "model": {
            "artifact_id": model["artifact_id"],
            "weights_digest": model["weights_digest"],
            "n_features": model["weights"]["n_features"],
            "source": model["source"],
            "third_party_weights": False,
            "content_fingerprint": registered["content_fingerprint"],
        },
        "weight_download": False,
        "generated_training_code": False,
        "novelty_claim": False,
        "discovery_claim": False,
        "ethical_limits": list(ETHICAL_LIMITS),
    }
    body_out["fingerprint"] = canonical_fingerprint(
        {k: v for k, v in body_out.items() if k not in {"fingerprint", "curve_document", "curves"}}
    )
    return body_out


def _refuse(code: str, message: str, **extra: Any) -> dict[str, Any]:
    body = {
        "kind": "aiml_bounded_train_eval",
        "status": "refused",
        "ok": False,
        "code": code,
        "message": message,
        "started": False,
        "execution_dispatcher_invoked": False,
        "grants_execution": False,
        "weight_download": False,
        "generated_training_code": False,
        "novelty_claim": False,
        "discovery_claim": False,
        "ethical_limits": list(ETHICAL_LIMITS),
    }
    body.update(extra)
    body["fingerprint"] = canonical_fingerprint({k: v for k, v in body.items() if k != "fingerprint"})
    return body
