"""Physics lab model library and honesty labels ()."""

from __future__ import annotations

from typing import Any

from contracts.enums import VISUALIZATION_MODES

HONESTY_LABELS = (
    "simulation_not_physical_experiment",
    "model_assumptions_apply",
    "visualization_is_computed_trajectory",
    "not_empirical_lab_measurement",
)

MODEL_LIBRARY: tuple[dict[str, Any], ...] = (
    {
        "model_id": "constant_acceleration",
        "name": "Constant acceleration (1D)",
        "family": "kinematics_analytic",
        "registered_operation": "simulate_constant_acceleration",
        "parameters": ["x0", "v0", "acceleration", "duration", "sample_count"],
        "defaults": {"x0": 0.0, "v0": 0.0, "acceleration": 2.0, "duration": 1.0, "sample_count": 21},
        "assumptions": [
            "Acceleration is constant.",
            "Non-relativistic; peak speed stays within the registered envelope.",
            "No drag or external forces beyond the constant acceleration.",
        ],
        "viz_renderer_id": "physics.trajectory_1d",
    },
    {
        "model_id": "projectile_motion",
        "name": "Projectile motion (2D, no drag)",
        "family": "kinematics_analytic",
        "registered_operation": "simulate_projectile_motion",
        "parameters": ["x0", "y0", "v0", "angle_deg", "duration", "sample_count", "g"],
        "defaults": {
            "x0": 0.0,
            "y0": 0.0,
            "v0": 10.0,
            "angle_deg": 45.0,
            "duration": 1.4,
            "sample_count": 29,
            "g": 9.81,
        },
        "assumptions": [
            "Uniform gravity; no drag.",
            "Flat ground model; landing is not auto-clipped unless requested.",
        ],
        "viz_renderer_id": "physics.trajectory_2d",
    },
    {
        "model_id": "simple_harmonic",
        "name": "Simple harmonic oscillator (ideal)",
        "family": "kinematics_analytic",
        "registered_operation": "simulate_simple_harmonic_motion",
        "parameters": ["x0", "v0", "omega", "duration", "sample_count"],
        "defaults": {"x0": 1.0, "v0": 0.0, "omega": 2.0, "duration": 3.1415926535, "sample_count": 33},
        "assumptions": [
            "Ideal linear restoring force; no damping or driving.",
            "omega > 0 constant.",
        ],
        "viz_renderer_id": "physics.oscillator_phase",
    },
    {
        "model_id": "harmonic_ode_numeric",
        "name": "Harmonic oscillator via numeric ODE",
        "family": "numeric_ode",
        "registered_operation": None,
        "parameters": ["x0", "v0", "omega", "duration", "sample_count"],
        "defaults": {"x0": 1.0, "v0": 0.0, "omega": 2.0, "duration": 3.1415926535, "sample_count": 33},
        "assumptions": [
            "Same ideal SHO physics as the analytic model.",
            "Integrated numerically (NumPy RK4; SciPy solve_ivp when installed).",
            "Numeric error is not zero; compare to closed form for honesty checks.",
        ],
        "viz_renderer_id": "physics.oscillator_phase",
        "dependencies": [{"kind": "python_package", "name": "numpy", "version": ">=1.26"}],
    },
)


def list_models() -> list[dict[str, Any]]:
    return [dict(item) for item in MODEL_LIBRARY]


def get_model(model_id: str) -> dict[str, Any] | None:
    for item in MODEL_LIBRARY:
        if item["model_id"] == model_id:
            return dict(item)
    return None


def visualization_mode_labels() -> dict[str, str]:
    """Product honesty copy for each VisualizationMode."""
    return {
        "static": "Static plot of a completed computed trajectory (not a photo of nature).",
        "inspect": "Inspect sealed simulation artifact fields.",
        "replay": "Replay recorded time-series frames from a finished simulation.",
        "live": "Live progress while samples are computed in-process.",
        "resim": "Relaunch with edited parameters; still a simulation, not a physical experiment.",
    }


def assert_viz_modes_covered() -> list[str]:
    labels = visualization_mode_labels()
    return [mode for mode in VISUALIZATION_MODES if mode not in labels]
