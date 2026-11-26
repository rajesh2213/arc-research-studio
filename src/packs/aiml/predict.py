"""Prediction playground bound to ARC-run registered models ()."""

from __future__ import annotations

from typing import Any

import numpy as np

from packs.aiml.artifacts import get_model, list_registered_models, refuse_third_party_weights
from packs.aiml.train import predict_logistic, predict_proba_logistic


def playground_predict(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run predictions from a registered ARC-run model artifact."""
    body = payload if isinstance(payload, dict) else {}
    if body.get("third_party_weights") or body.get("download_weights") or body.get("hf_repo"):
        return refuse_third_party_weights("predict")

    artifact_id = body.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id.strip():
        return {
            "ok": False,
            "kind": "aiml_predict",
            "error": "artifact_id_required",
            "message": "Prediction playground requires a registered ARC-run artifact_id.",
            "registered_models": list_registered_models(),
            "novelty_claim": False,
        }

    record = get_model(artifact_id.strip())
    if record is None:
        return {
            "ok": False,
            "kind": "aiml_predict",
            "error": "artifact_not_found",
            "message": f"No registered ARC-run model for artifact_id={artifact_id!r}.",
            "registered_models": list_registered_models(),
            "novelty_claim": False,
        }

    features = body.get("features")
    if not isinstance(features, list) or not features:
        return {
            "ok": False,
            "kind": "aiml_predict",
            "error": "features_required",
            "message": "Provide features as a list of feature vectors (list[list[float]]).",
            "artifact_id": artifact_id,
            "novelty_claim": False,
        }

    try:
        X = np.asarray(features, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        expected = int((record.get("weights") or {}).get("n_features") or X.shape[1])
        if X.shape[1] != expected:
            return {
                "ok": False,
                "kind": "aiml_predict",
                "error": "feature_dim_mismatch",
                "message": f"Expected {expected} features, got {X.shape[1]}.",
                "artifact_id": artifact_id,
                "novelty_claim": False,
            }
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "kind": "aiml_predict",
            "error": "invalid_features",
            "message": str(exc),
            "artifact_id": artifact_id,
            "novelty_claim": False,
        }

    model = {"weights": record["weights"]}
    preds = predict_logistic(model, X)
    probs = predict_proba_logistic(model, X)
    return {
        "ok": True,
        "kind": "aiml_predict",
        "artifact_id": artifact_id,
        "weights_digest": record["weights_digest"],
        "source": record.get("source"),
        "third_party_weights": False,
        "n": int(X.shape[0]),
        "predictions": [int(v) for v in preds],
        "probabilities": [float(v) for v in probs],
        "novelty_claim": False,
        "discovery_claim": False,
    }
