"""Weight / checkpoint artifacts from ARC-run training only ().

Export and compare digests. Never scrape or exfiltrate third-party proprietary
weights. Third-party download paths are refused.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

ETHICAL_LIMITS = (
    "Only ARC-run synthetic/local training artifacts may be exported or compared.",
    "Do not scrape, download, or exfiltrate third-party proprietary model weights.",
    "This pack never fetches Hugging Face / vendor checkpoints.",
)

                                                                    
_REGISTRY: dict[str, dict[str, Any]] = {}


def register_model(model: dict[str, Any]) -> dict[str, Any]:
    """Register an ARC-run model artifact for playground use."""
    if not isinstance(model, dict) or model.get("kind") != "aiml_logistic_model":
        raise ValueError("only aiml_logistic_model artifacts may be registered")
    if model.get("third_party_weights"):
        raise ValueError("third-party weights are not accepted")
    artifact_id = str(model["artifact_id"])
    record = {
        "artifact_id": artifact_id,
        "kind": "aiml_weight_artifact",
        "weights_digest": model["weights_digest"],
        "weights": model["weights"],
        "curve": model.get("curve"),
        "source": model.get("source") or "arc_run_synthetic",
        "third_party_weights": False,
        "ethical_limits": list(ETHICAL_LIMITS),
        "content_fingerprint": canonical_fingerprint(
            {
                "artifact_id": artifact_id,
                "weights_digest": model["weights_digest"],
                "weights": model["weights"],
            }
        ),
    }
    _REGISTRY[artifact_id] = record
    return dict(record)


def get_model(artifact_id: str) -> dict[str, Any] | None:
    record = _REGISTRY.get(artifact_id)
    return dict(record) if record is not None else None


def list_registered_models() -> list[dict[str, Any]]:
    return [
        {
            "artifact_id": item["artifact_id"],
            "weights_digest": item["weights_digest"],
            "source": item["source"],
            "third_party_weights": False,
            "content_fingerprint": item["content_fingerprint"],
        }
        for item in _REGISTRY.values()
    ]


def clear_registry() -> None:
    """Test helper — clears process-local model registry."""
    _REGISTRY.clear()


def export_weight_artifact(model: dict[str, Any] | None = None, *, artifact_id: str | None = None) -> dict[str, Any]:
    """Export digest metadata for an ARC-run model (no binary weight dump of third parties)."""
    if model is None and artifact_id:
        stored = get_model(artifact_id)
        if stored is None:
            return {
                "ok": False,
                "error": "artifact_not_found",
                "message": f"No ARC-run model registered for artifact_id={artifact_id!r}.",
                "third_party_weights": False,
                "ethical_limits": list(ETHICAL_LIMITS),
            }
        model = {
            "kind": "aiml_logistic_model",
            "artifact_id": stored["artifact_id"],
            "weights_digest": stored["weights_digest"],
            "weights": stored["weights"],
            "source": stored["source"],
            "third_party_weights": False,
        }
    if not isinstance(model, dict):
        return {
            "ok": False,
            "error": "model_required",
            "message": "Provide an ARC-run model or registered artifact_id.",
            "ethical_limits": list(ETHICAL_LIMITS),
        }
    if model.get("third_party_weights"):
        return refuse_third_party_weights("export")
    record = register_model(model) if model.get("kind") == "aiml_logistic_model" else None
    if record is None and artifact_id:
        record = get_model(artifact_id)
    if record is None:
                                       
        if model.get("kind") == "aiml_weight_artifact":
            record = model
        else:
            return {
                "ok": False,
                "error": "unsupported_model",
                "message": "Only aiml_logistic_model / registered artifacts can be exported.",
                "ethical_limits": list(ETHICAL_LIMITS),
            }
    return {
        "ok": True,
        "kind": "aiml_weight_export",
        "artifact_id": record["artifact_id"],
        "weights_digest": record["weights_digest"],
        "content_fingerprint": record.get("content_fingerprint"),
        "source": record.get("source"),
        "third_party_weights": False,
        "weight_download": False,
        "ethical_limits": list(ETHICAL_LIMITS),
        "export": {
            "artifact_id": record["artifact_id"],
            "weights_digest": record["weights_digest"],
            "n_features": (record.get("weights") or {}).get("n_features"),
            "l2": (record.get("weights") or {}).get("l2"),
        },
    }


def compare_weight_digests(left_id: str, right_id: str) -> dict[str, Any]:
    left = get_model(left_id)
    right = get_model(right_id)
    if left is None or right is None:
        return {
            "ok": False,
            "error": "artifact_not_found",
            "message": "Both artifact ids must refer to ARC-run registered models.",
            "ethical_limits": list(ETHICAL_LIMITS),
        }
    same = left["weights_digest"] == right["weights_digest"]
    return {
        "ok": True,
        "kind": "aiml_weight_compare",
        "left": {"artifact_id": left_id, "weights_digest": left["weights_digest"]},
        "right": {"artifact_id": right_id, "weights_digest": right["weights_digest"]},
        "digests_equal": same,
        "third_party_weights": False,
        "ethical_limits": list(ETHICAL_LIMITS),
    }


def refuse_third_party_weights(action: str = "download") -> dict[str, Any]:
    return {
        "ok": False,
        "kind": "aiml_weight_refusal",
        "status": "refused",
        "code": "third_party_weights_forbidden",
        "message": (
            f"Refusing third-party weight {action}: ARC only exports/compares digests "
            "from ARC-run synthetic training artifacts."
        ),
        "weight_download": False,
        "third_party_weights": True,
        "ethical_limits": list(ETHICAL_LIMITS),
    }
