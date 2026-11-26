"""Unified lab demo: physics + molecule 3D + ML curves (+ CS) in one viewport."""

from __future__ import annotations

from typing import Any

from lab.renderers import shell_catalog
from lab.viewport import build_viewport, make_panel


def build_unified_lab_demo(
    *,
    project: str = "lab-demo",
    include_cs: bool = True,
) -> dict[str, Any]:
    """Produce one viewport with physics sim, molecule 3D, and ML curves.

    Panel bodies are compact fixture payloads for offline demo; production paths
    should prefer ``artifact_ref`` + fetch. No LLM calls.
    """
    from packs.aiml.curves import seal_curve_chart
    from packs.aiml.train import fit_logistic
    from packs.aiml.datasets import load_split
    from packs.molecular.structure import structure_from_smiles
    from packs.physics.lab import run_lab_simulation

    physics = run_lab_simulation(
        {
            "model_id": "constant_acceleration",
            "parameters": {"acceleration": 2.0, "v0": 0.0, "x0": 0.0, "duration": 2.0, "sample_count": 16},
            "visualization_mode": "live",
        }
    )
    trajectory = physics["trajectory"]
    # Strip to compact series for the panel (artifact_ref pattern still preferred).
    compact_traj = {
        "kind": trajectory.get("kind"),
        "model_id": trajectory.get("model_id"),
        "renderer_id": trajectory.get("renderer_id"),
        "visualization_mode": "replay",
        "series": trajectory.get("series") or [],
        "sample_count": trajectory.get("sample_count"),
        "honesty_labels": trajectory.get("honesty_labels"),
        "physical_experiment": False,
        "artifact_fingerprint": trajectory.get("artifact_fingerprint"),
    }

    molecule = structure_from_smiles("CCO")
    mol_doc = molecule.get("document") if molecule.get("ok") else None

    train = load_split("synthetic_blobs_2d", split="train", n=32, seed=0)
    model = fit_logistic(train["X"], train["y"], epochs=20, seed=0)
    curve_doc = seal_curve_chart(model["curve"], title="Demo ML accuracy curve", artifact_id=model["artifact_id"])

    panels = [
        make_panel(
            panel_id="panel-physics",
            title="Physics simulation",
            renderer_id=str(compact_traj.get("renderer_id") or "physics.trajectory_1d"),
            visualization_mode="replay",
            artifact_ref={"kind": "demo_fixture", "artifact_id": "demo-physics-trajectory"},
            payload=compact_traj,
            progress={"status": "completed", "frames": compact_traj.get("sample_count"), "live_sse_bodies": False},
            resim={
                "available": True,
                "intent": "change_parameter",
                "parameter": "acceleration",
                "api": "POST /projects/{name}/lab/resim",
                "intervention_api": "POST /projects/{name}/interventions",
            },
            honesty=["Simulation ≠ physical experiment."],
        ),
        make_panel(
            panel_id="panel-molecule",
            title="Molecule 3D",
            renderer_id="molecular.structure_3d",
            visualization_mode="inspect",
            artifact_ref={"kind": "demo_fixture", "artifact_id": "demo-molecule-ethanol"},
            document=mol_doc,
            honesty=["Sealed structure model — not a crystal measurement."],
        ),
        make_panel(
            panel_id="panel-ml",
            title="ML training curves",
            renderer_id="aiml.training_curves",
            visualization_mode="inspect",
            artifact_ref={"kind": "demo_fixture", "artifact_id": "demo-ml-curves"},
            document=curve_doc,
            honesty=["Tiny synthetic train loop — not a published benchmark."],
        ),
    ]

    if include_cs:
        from packs.cs.animation import insertion_sort_steps
        from science.scientific_document import seal_document
        from science.independent_validation import canonical_fingerprint

        anim = insertion_sort_steps([3, 1, 2, 0])
        # Also provide a sealed chart for comparison bars plugin path.
        chart = seal_document(
            {
                "format": "arc.scientific_document",
                "format_version": 1,
                "representation": "chart",
                "title": "CS comparison counts (demo)",
                "evidence_class": "computed_representation",
                "coordinate_system": None,
                "units": {"value": "comparisons"},
                "limitations": ["Demo bars from a tiny sort — not asymptotic proof."],
                "provenance": {
                    "capability_id": "cs:algorithm_benchmark",
                    "capability_version": "1.0.0",
                    "input_fingerprint": canonical_fingerprint({"demo": "cs-bars"}),
                    "producer": "lab.demo",
                },
                "payload": {
                    "series": [
                        {"label": "n8", "value": 28.0},
                        {"label": "n16", "value": 120.0},
                    ]
                },
            }
        )
        panels.append(
            make_panel(
                panel_id="panel-cs-replay",
                title="CS algorithm replay",
                renderer_id="cs.sort_step_replay",
                visualization_mode="replay",
                artifact_ref={"kind": "demo_fixture", "artifact_id": "demo-cs-steps"},
                payload=anim,
                honesty=["Step animation is a visualization aid, not timing evidence."],
            )
        )
        panels.append(
            make_panel(
                panel_id="panel-cs-bars",
                title="CS comparison bars",
                renderer_id="cs.comparison_bars",
                visualization_mode="inspect",
                artifact_ref={"kind": "demo_fixture", "artifact_id": "demo-cs-bars"},
                document=chart,
            )
        )

    viewport = build_viewport(project=project, panels=panels, active_panel_id="panel-physics")
    return {
        "kind": "unified_lab_demo",
        "ok": True,
        "catalog": shell_catalog(),
        "viewport": viewport,
        "opens_without_domain_apps": True,
        "panels_include": {
            "physics": True,
            "molecule_3d": mol_doc is not None,
            "ml_curves": True,
            "cs": include_cs,
        },
        "triggers_llm": False,
        "discovery_claim": False,
        "efficiency": shell_catalog()["efficiency"],
    }


def resim_physics_panel(
    *,
    project: str,
    acceleration: float = 3.0,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Resim control: new physics run from parameter edit (no LLM)."""
    from packs.physics.lab import run_lab_simulation

    result = run_lab_simulation(
        {
            "model_id": "constant_acceleration",
            "parameters": {
                "acceleration": float(acceleration),
                "v0": 0.0,
                "x0": 0.0,
                "duration": 2.0,
                "sample_count": 16,
            },
            "visualization_mode": "resim",
        }
    )
    trajectory = result["trajectory"]
    panel = make_panel(
        panel_id="panel-physics-resim",
        title=f"Physics resim (a={acceleration})",
        renderer_id=str(trajectory.get("renderer_id") or "physics.trajectory_1d"),
        visualization_mode="resim",
        artifact_ref={
            "kind": "demo_fixture",
            "artifact_id": f"demo-physics-resim-{acceleration}",
            "run_id": run_id or "",
        },
        payload={
            "kind": trajectory.get("kind"),
            "model_id": trajectory.get("model_id"),
            "series": trajectory.get("series"),
            "sample_count": trajectory.get("sample_count"),
            "visualization_mode": "resim",
            "physical_experiment": False,
            "artifact_fingerprint": trajectory.get("artifact_fingerprint"),
        },
        resim={"available": True, "intent": "change_parameter", "parameter": "acceleration"},
        honesty=["Resim is a new computational run — not a physical experiment."],
    )
    return {
        "kind": "lab_resim_result",
        "ok": True,
        "project": project,
        "panel": panel,
        "intervention_hint": {
            "intent": "change_parameter",
            "payload": {"parameter": "acceleration", "value": acceleration},
            "note": "Lab shell may also POST /interventions when a run is active.",
        },
        "triggers_llm": False,
        "discovery_claim": False,
    }
