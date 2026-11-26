"""Trajectory / time-series artifacts for live progress and replay ()."""

from __future__ import annotations

from typing import Any

from packs.physics.models import HONESTY_LABELS, get_model, visualization_mode_labels
from science.independent_validation import canonical_fingerprint


def build_trajectory_artifact(
    *,
    model_id: str,
    series: list[dict[str, Any]],
    parameters: dict[str, Any],
    solver: str,
    visualization_mode: str = "replay",
    live_progress_emitted: bool = False,
    extras: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = get_model(model_id) or {}
    mode = visualization_mode if visualization_mode in visualization_mode_labels() else "replay"
    body: dict[str, Any] = {
        "kind": "physics_trajectory_artifact",
        "schema_version": 1,
        "model_id": model_id,
        "model_name": model.get("name"),
        "solver": solver,
        "parameters": dict(parameters),
        "series": series,
        "sample_count": len(series),
        "visualization_mode": mode,
        "visualization_mode_label": visualization_mode_labels()[mode],
        "renderer_id": model.get("viz_renderer_id") or "physics.trajectory_1d",
        "live_progress_emitted": bool(live_progress_emitted),
        "honesty_labels": list(HONESTY_LABELS),
        "physical_experiment": False,
        "discovery_claim": False,
    }
    if extras:
        body["extras"] = extras
    body["artifact_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "artifact_fingerprint"}
    )
    return body


def emit_live_progress(events: Any, series: list[dict[str, Any]], *, chunk: int = 8) -> int:
    """Emit experiment_progress while 'playing' samples for live-mode demos."""
    if events is None or not hasattr(events, "experiment_progress"):
        return 0
    events.experiment_progress("started", detail="physics_lab:live")
    emitted = 0
    for index in range(0, len(series), max(1, chunk)):
        frame = series[min(index, len(series) - 1)]
        t = frame.get("t")
        events.experiment_progress(
            "progressed",
            detail=f"physics_lab:t={t}:frame={index}/{len(series)}",
        )
        emitted += 1
    events.experiment_progress("completed", detail=f"physics_lab:frames={len(series)}")
    return emitted
