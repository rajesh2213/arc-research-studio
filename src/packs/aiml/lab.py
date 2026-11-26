"""Interactive lab surface: datasets, train/eval, curves, baselines ()."""

from __future__ import annotations

from typing import Any

from packs.aiml.artifacts import export_weight_artifact, list_registered_models
from packs.aiml.baselines import list_baselines
from packs.aiml.datasets import list_datasets
from packs.aiml.efficiency import efficiency_report, resolve_train_caps
from packs.aiml.literature import list_architectures
from packs.aiml.predict import playground_predict
from packs.aiml.train import run_bounded_train_eval


def lab_catalog() -> dict[str, Any]:
    return {
        "kind": "aiml_lab_catalog",
        "datasets": list_datasets(),
        "baselines": list_baselines(),
        "architectures": list_architectures(),
        "registered_models": list_registered_models(),
        "cost_modes": ["economical", "balanced", "high_rigor"],
        "caps_by_mode": {mode: resolve_train_caps(mode) for mode in ("economical", "balanced", "high_rigor")},
        "ethical_limits": [
            "No third-party weight scrape/download.",
            "Novelty claims forbidden without separate evidence.",
            "L1 in_process_registered only for authorized train/eval.",
        ],
        "supervised_worker_enabled": False,
    }


def run_lab_session(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Choose dataset/split, run eval, view curves, compare baselines."""
    body = payload if isinstance(payload, dict) else {}
    catalog = lab_catalog()
    train = run_bounded_train_eval(body)
    if not train.get("ok"):
        return {
            "kind": "aiml_lab_session",
            "ok": False,
            "catalog": catalog,
            "train_eval": train,
            "efficiency": None,
            "weight_export": None,
            "novelty_claim": False,
            "discovery_claim": False,
        }
    export = export_weight_artifact(artifact_id=train["model"]["artifact_id"])
    return {
        "kind": "aiml_lab_session",
        "ok": True,
        "catalog": catalog,
        "train_eval": train,
        "efficiency": efficiency_report(body.get("cost_mode"), train),
        "weight_export": export,
        "curves_inspectable": bool((train.get("curve_renderer") or {}).get("renderable")),
        "renderer_id": train.get("renderer_id"),
        "novelty_claim": False,
        "discovery_claim": False,
    }


def lab_predict(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    return playground_predict(payload)
