"""Physics interactive laboratory pack factory ()."""

from __future__ import annotations

from typing import Any

from capabilities.builtins import physics_manifest
from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.physics.demo import run_interactive_lab_demo
from packs.physics.lab import resim_with_parameters, run_lab_simulation
from packs.physics.templates import pack_experiment_templates
from packs.physics.theory import investigate_physics_theory
from packs.registry import PackBundle

LAB_SIMULATE_ID = "physics:lab_simulate"
LAB_RESIM_ID = "physics:lab_resim"
THEORY_ID = "physics:theory_investigation"
DEMO_ID = "physics:lab_demo"


def _capability(
    *,
    capability_id: str,
    title: str,
    summary: str,
    task_types: list[str],
) -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": capability_id,
            "version": "1.1.0",
            "title": title,
            "summary": summary,
            "capability_class": "computation",
            "task_types": task_types,
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "physics_lab_request",
                    "description": "Lab simulation, resim, theory, or demo payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "physics_lab_result",
                    "description": "Trajectory / session / theory investigation result.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [{"id": "bounded_model", "description": "Only pack model library entries run."}],
            "postconditions": [
                {"id": "honesty_labelled", "description": "Results declare simulation ≠ physical experiment."}
            ],
            "evidence_kinds": ["simulated_performance", "mathematical"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 30,
                "estimated_seconds_per_call": 0.2,
                "max_input_bytes": 65536,
                "max_output_bytes": 2097152,
            },
            "cost": {
                "max_model_calls": 0,
                "max_input_tokens": None,
                "max_output_tokens": None,
                "external_spend_usd": "0",
            },
            "dependencies": [{"kind": "python_package", "name": "numpy", "version": ">=1.26"}],
            "licence": {"expression": "MIT"},
            "known_limitations": [
                "Computed trajectories only — never physical laboratory measurements.",
                "Numeric ODE path uses NumPy RK4; SciPy is optional when installed.",
            ],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def _simulate_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    result = run_lab_simulation(body)
                                                                   
    return {key: value for key, value in result.items() if key != "_session"}


def _resim_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    session = body.get("session")
    updates = body.get("parameter_updates") or body.get("parameters")
    if not isinstance(session, dict) or not isinstance(updates, dict):
        return {"ok": False, "error": "session dict and parameter_updates required", "discovery_claim": False}
    result = resim_with_parameters(session, updates, visualization_mode=str(body.get("visualization_mode") or "resim"))
    return {key: value for key, value in result.items() if key != "_session"}


def _theory_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    result = investigate_physics_theory(body)
    return {key: value for key, value in result.items() if key != "_session"}


def _demo_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    return run_interactive_lab_demo(
        initial_acceleration=float(body.get("initial_acceleration") or 2.0),
        relaunch_acceleration=float(body.get("relaunch_acceleration") or 3.0),
    )


def physics_lab_pack() -> PackBundle:
    kinematics = physics_manifest()
    simulate = _capability(
        capability_id=LAB_SIMULATE_ID,
        title="Physics lab simulate",
        summary="Run a pack model and emit a time-series trajectory for live/replay visualization.",
        task_types=["simulate", "verify_claim", "demo"],
    )
    resim = _capability(
        capability_id=LAB_RESIM_ID,
        title="Physics lab resim",
        summary="Relaunch a lab session after parameter edits (simulation ≠ physical experiment).",
        task_types=["simulate", "demo"],
    )
    theory = _capability(
        capability_id=THEORY_ID,
        title="Physics theory investigation",
        summary="Assumptions → predictions → simulation → sensitivity/counterexample hooks.",
        task_types=["investigate_idea", "simulate", "verify_claim"],
    )
    demo = _capability(
        capability_id=DEMO_ID,
        title="Physics lab interactive demo",
        summary="Watch live progress then change a parameter to relaunch (Scenario 2 demo).",
        task_types=["demo", "simulate"],
    )
    templates = pack_experiment_templates()
    manifest = validate_domain_pack_manifest(
        {
            "id": "physics.kinematics",
            "version": "1.1.0",
            "title": "Physics interactive laboratory pack",
            "summary": (
                "Interactive physics lab: registered kinematics, NumPy numeric SHO, "
                "trajectory artifacts, live/replay/resim modes, theory workflow, honesty labels."
            ),
            "domains": ["physics"],
            "task_types": ["verify_claim", "simulate", "investigate_idea", "demo"],
            "capability_ids": [kinematics.id, simulate.id, resim.id, theory.id, demo.id],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [str(item["template_id"]) for item in templates],
            "visualization_renderer_ids": [
                "physics.trajectory_1d",
                "physics.trajectory_2d",
                "physics.oscillator_phase",
            ],
            "execution_levels_supported": ["L1", "L2"],
            "known_limitations": [
                "All outputs are simulations — not physical experiments.",
                "SciPy is optional; NumPy RK4 is the default numeric path.",
                "Live L1 experiment budget still requires owner decision + flags when using EXP runner.",
            ],
            "extension_points": {
                "capability_class": "computation",
                "r1_capability_id": kinematics.id,
                "registered_operations": [
                    "simulate_constant_acceleration",
                    "simulate_constant_jerk",
                    "simulate_projectile_motion",
                    "simulate_simple_harmonic_motion",
                ],
                "pack_operations": [LAB_SIMULATE_ID, LAB_RESIM_ID, THEORY_ID, DEMO_ID],
                "scenario": "Scenario 2 — New physics theory",
                "visualization_modes": ["static", "inspect", "replay", "live", "resim"],
            },
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[kinematics, simulate, resim, theory, demo],
        handlers={
            LAB_SIMULATE_ID: _simulate_handler,
            LAB_RESIM_ID: _resim_handler,
            THEORY_ID: _theory_handler,
            DEMO_ID: _demo_handler,
        },
        experiment_templates=templates,
        source="builtin",
    )
