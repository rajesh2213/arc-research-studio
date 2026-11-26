"""Interactive physics lab session: simulate, watch progress, resim with new params."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from packs.physics.models import HONESTY_LABELS, get_model, list_models
from packs.physics.numeric import (
    analytic_constant_acceleration,
    analytic_projectile,
    analytic_simple_harmonic,
    integrate_harmonic_ode,
)
from packs.physics.trajectory import build_trajectory_artifact, emit_live_progress


def _merge_params(model_id: str, overrides: dict[str, Any] | None) -> dict[str, Any]:
    model = get_model(model_id)
    if model is None:
        raise KeyError(f"unknown physics model: {model_id}")
    params = dict(model["defaults"])
    if overrides:
        for key, value in overrides.items():
            if key in model["parameters"]:
                params[key] = value
                                           
    if "sample_count" in params:
        params["sample_count"] = max(1, min(int(params["sample_count"]), 501))
    return params


def _run_model(model_id: str, params: dict[str, Any]) -> dict[str, Any]:
    prefer_scipy = bool(params.get("prefer_scipy", False))
    clean = {key: value for key, value in params.items() if key != "prefer_scipy"}
    if model_id == "constant_acceleration":
        return analytic_constant_acceleration(**clean)
    if model_id == "projectile_motion":
        return analytic_projectile(**clean)
    if model_id == "simple_harmonic":
        return analytic_simple_harmonic(**clean)
    if model_id == "harmonic_ode_numeric":
        return integrate_harmonic_ode(**clean, prefer_scipy=prefer_scipy)
    raise KeyError(f"unsupported model_id: {model_id}")


@dataclass
class LabSession:
    """One interactive lab session. Resim does not invent owner authorization."""

    model_id: str
    parameters: dict[str, Any]
    trajectory: dict[str, Any]
    history: list[dict[str, Any]] = field(default_factory=list)
    visualization_mode: str = "live"

    def record(self) -> dict[str, Any]:
        return {
            "kind": "physics_lab_session",
            "model_id": self.model_id,
            "parameters": dict(self.parameters),
            "visualization_mode": self.visualization_mode,
            "trajectory_fingerprint": self.trajectory.get("artifact_fingerprint"),
            "history_len": len(self.history),
            "honesty_labels": list(HONESTY_LABELS),
            "physical_experiment": False,
            "controls": {
                "editable_parameters": list((get_model(self.model_id) or {}).get("parameters") or []),
                "resim_action": "physics:lab_resim",
                "note": "Changing a parameter and calling resim relaunches the simulation (still not a physical experiment).",
            },
        }


def run_lab_simulation(
    payload: dict[str, Any] | None = None,
    *,
    events: Any = None,
) -> dict[str, Any]:
    """Run one lab simulation and return session + trajectory (live progress optional)."""
    body = payload if isinstance(payload, dict) else {}
    model_id = str(body.get("model_id") or "constant_acceleration")
    mode = str(body.get("visualization_mode") or "live")
    if mode not in {"static", "inspect", "replay", "live", "resim"}:
        mode = "live"
    overrides = body.get("parameters") if isinstance(body.get("parameters"), dict) else body
    params = _merge_params(model_id, overrides if isinstance(overrides, dict) else None)
    if body.get("prefer_scipy") or (isinstance(overrides, dict) and overrides.get("prefer_scipy")):
        params["prefer_scipy"] = True
    raw = _run_model(model_id, params)
    series = list(raw["series"])
    live_emitted = False
    if mode == "live":
        emit_live_progress(events, series)
        live_emitted = events is not None
    elif events is not None and hasattr(events, "experiment_progress"):
        events.experiment_progress("started", detail=f"physics_lab:{model_id}")
        events.experiment_progress("completed", detail=f"physics_lab:{model_id}:n={len(series)}")

    trajectory = build_trajectory_artifact(
        model_id=model_id,
        series=series,
        parameters=raw["parameters"],
        solver=str(raw.get("solver")),
        visualization_mode=mode,
        live_progress_emitted=live_emitted,
        extras={key: value for key, value in raw.items() if key not in {"series", "parameters", "model_id", "solver"}},
    )
    session = LabSession(
        model_id=model_id,
        parameters=dict(raw["parameters"]),
        trajectory=trajectory,
        history=[{"parameters": dict(raw["parameters"]), "fingerprint": trajectory["artifact_fingerprint"]}],
        visualization_mode=mode,
    )
    return {
        "kind": "physics_lab_run",
        "ok": True,
        "session": session.record(),
        "trajectory": trajectory,
        "models_available": [item["model_id"] for item in list_models()],
        "discovery_claim": False,
        "physical_experiment": False,
        "honesty_labels": list(HONESTY_LABELS),
        "_session": session,                                           
    }


def resim_with_parameters(
    session: LabSession | dict[str, Any],
    parameter_updates: dict[str, Any],
    *,
    events: Any = None,
    visualization_mode: str = "resim",
) -> dict[str, Any]:
    """Relaunch the same model with edited parameters (authorized lab control surface)."""
    if isinstance(session, LabSession):
        model_id = session.model_id
        base = dict(session.parameters)
        history = list(session.history)
    elif isinstance(session, dict):
        model_id = str(session.get("model_id") or "constant_acceleration")
        base = dict(session.get("parameters") or {})
        history = list(session.get("history") or [])
    else:
        raise TypeError("session must be LabSession or dict")
    if not parameter_updates:
        raise ValueError("parameter_updates required to relaunch")
    merged = {**base, **dict(parameter_updates)}
    result = run_lab_simulation(
        {"model_id": model_id, "parameters": merged, "visualization_mode": visualization_mode},
        events=events,
    )
    new_session: LabSession = result["_session"]
    new_session.history = history + new_session.history
    result["session"] = new_session.record()
    result["relaunched"] = True
    result["parameter_updates"] = dict(parameter_updates)
    result["previous_parameters"] = base
    result["_session"] = new_session
    return result
