"""Train/eval resource caps under cost modes ()."""

from __future__ import annotations

from typing import Any

from efficiency.cost_policy import normalize_cost_mode

                                                                 
_CAPS: dict[str, dict[str, int]] = {
    "economical": {"max_samples": 32, "max_epochs": 20, "max_features": 2},
    "balanced": {"max_samples": 64, "max_epochs": 50, "max_features": 2},
    "high_rigor": {"max_samples": 128, "max_epochs": 100, "max_features": 2},
}


def resolve_train_caps(cost_mode: str | None = None) -> dict[str, Any]:
    mode = normalize_cost_mode(cost_mode)
    caps = dict(_CAPS[mode])
    return {
        "cost_mode": mode,
        "max_samples": caps["max_samples"],
        "max_epochs": caps["max_epochs"],
        "max_features": caps["max_features"],
        "gpu": False,
        "weight_download": False,
        "coverage_note": (
            "Economical uses fewer samples/epochs than high_rigor; "
            "do not treat results as rigor-equivalent across cost modes."
            if mode != "balanced"
            else "Balanced is the default lab depth; not rigor-equivalent to high_rigor."
        ),
    }


def efficiency_report(cost_mode: str | None, train_result: dict[str, Any]) -> dict[str, Any]:
    caps = resolve_train_caps(cost_mode)
    return {
        "kind": "aiml_efficiency_report",
        "cost_mode": caps["cost_mode"],
        "caps": caps,
        "samples_used": (train_result.get("dataset") or {}).get("n"),
        "epochs_used": (train_result.get("curves") or {}).get("epochs"),
        "budget_consumed": train_result.get("budget_consumed"),
        "rigor_equivalence_claimed": False,
        "gpu": False,
    }
