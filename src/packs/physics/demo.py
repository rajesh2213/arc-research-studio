"""Interactive demo script for  / Scenario 2.

Programmatic stand-in for UI parameter controls: run → watch live progress →
edit a parameter → resim. Still labelled as simulation, not physical experiment.
"""

from __future__ import annotations

from typing import Any

from packs.physics.lab import LabSession, resim_with_parameters, run_lab_simulation
from packs.physics.models import HONESTY_LABELS, visualization_mode_labels
from packs.physics.theory import investigate_physics_theory


def run_interactive_lab_demo(
    *,
    events: Any = None,
    initial_acceleration: float = 2.0,
    relaunch_acceleration: float = 3.0,
) -> dict[str, Any]:
    """Scenario 2 interactive demo: progress events + parameter relaunch."""
    first = run_lab_simulation(
        {
            "model_id": "constant_acceleration",
            "parameters": {
                "x0": 0.0,
                "v0": 0.0,
                "acceleration": initial_acceleration,
                "duration": 1.0,
                "sample_count": 21,
            },
            "visualization_mode": "live",
        },
        events=events,
    )
    session: LabSession = first["_session"]
    second = resim_with_parameters(
        session,
        {"acceleration": relaunch_acceleration},
        events=events,
        visualization_mode="resim",
    )
    theory = investigate_physics_theory(
        {
            "model_id": "constant_acceleration",
            "predictions": [f"x never exceeds {0.5 * initial_acceleration * 1.0 * 1.0 + 0.1}"],
            "parameters": {
                "x0": 0.0,
                "v0": 0.0,
                "acceleration": initial_acceleration,
                "duration": 1.0,
                "sample_count": 21,
            },
        }
    )
    return {
        "kind": "physics_lab_interactive_demo",
        "ok": True,
        "steps": [
            {"action": "simulate_live", "fingerprint": first["trajectory"]["artifact_fingerprint"]},
            {
                "action": "resim_parameter",
                "updates": {"acceleration": relaunch_acceleration},
                "fingerprint": second["trajectory"]["artifact_fingerprint"],
            },
            {"action": "theory_check", "status": theory["status"]},
        ],
        "watched_progress": bool(first["trajectory"].get("live_progress_emitted")),
        "relaunched": True,
        "visualization_modes": visualization_mode_labels(),
        "honesty_labels": list(HONESTY_LABELS),
        "physical_experiment": False,
        "discovery_claim": False,
        "first_run": first["session"],
        "resim_run": second["session"],
        "theory": {
            "status": theory["status"],
            "counterexamples": theory["counterexamples"],
            "conclusion": theory["conclusion"],
        },
    }
