""": Physics interactive lab pack — live/replay, resim, Scenario 2."""

from __future__ import annotations

import os

                                                                              
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from pathlib import Path

from capabilities.invocation import CapabilityInvoker
from observability.recorder import MemoryEventSink, RunEventRecorder
from packs.physics.demo import run_interactive_lab_demo
from packs.physics.lab import resim_with_parameters, run_lab_simulation
from packs.physics.models import HONESTY_LABELS, assert_viz_modes_covered, list_models, visualization_mode_labels
from packs.physics.numeric import integrate_harmonic_ode
from packs.physics.pack import DEMO_ID, LAB_RESIM_ID, LAB_SIMULATE_ID, THEORY_ID, physics_lab_pack
from packs.physics.theory import investigate_physics_theory
from packs.registry import DomainPackRegistry

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def test_model_library_and_viz_honesty() -> None:
    models = {item["model_id"] for item in list_models()}
    assert models >= {"constant_acceleration", "projectile_motion", "simple_harmonic", "harmonic_ode_numeric"}
    assert "simulation_not_physical_experiment" in HONESTY_LABELS
    assert assert_viz_modes_covered() == []
    labels = visualization_mode_labels()
    assert "live" in labels and "resim" in labels
    assert "physical" in labels["resim"].lower() or "simulation" in labels["resim"].lower()


def test_numeric_harmonic_ode_matches_closed_form_loosely() -> None:
    result = integrate_harmonic_ode(x0=1.0, v0=0.0, omega=2.0, duration=3.1415926535, sample_count=33)
    assert result["series"]
    assert result["reference_error"]["max_abs_x"] < 1e-3
    assert "numpy" in result["dependencies"]


def test_live_simulation_emits_progress_and_trajectory() -> None:
    sink = MemoryEventSink()
    recorder = RunEventRecorder(sink, "run-physlab00001")
    result = run_lab_simulation(
        {
            "model_id": "constant_acceleration",
            "parameters": {"acceleration": 2.0, "duration": 1.0, "sample_count": 21},
            "visualization_mode": "live",
        },
        events=recorder,
    )
    assert result["ok"] is True
    assert result["physical_experiment"] is False
    traj = result["trajectory"]
    assert traj["kind"] == "physics_trajectory_artifact"
    assert traj["sample_count"] == 21
    assert traj["visualization_mode"] == "live"
    assert traj["live_progress_emitted"] is True
    assert traj["honesty_labels"]
    assert traj["series"][-1]["x"] == 1.0                 
    kinds = {payload["kind"] for _, payload in sink.events}
    assert "experiment_progress" in kinds
    outcomes = {payload["outcome"] for _, payload in sink.events if payload["kind"] == "experiment_progress"}
    assert "started" in outcomes and "completed" in outcomes


def test_resim_relaunches_with_new_parameter() -> None:
    first = run_lab_simulation(
        {
            "model_id": "constant_acceleration",
            "parameters": {"acceleration": 2.0, "duration": 1.0, "sample_count": 11},
            "visualization_mode": "live",
        }
    )
    session = first["_session"]
    second = resim_with_parameters(session, {"acceleration": 4.0}, visualization_mode="resim")
    assert second["relaunched"] is True
    assert second["trajectory"]["parameters"]["acceleration"] == 4.0
    assert second["trajectory"]["series"][-1]["x"] == 2.0                 
    assert second["trajectory"]["artifact_fingerprint"] != first["trajectory"]["artifact_fingerprint"]
    assert second["trajectory"]["visualization_mode"] == "resim"
    assert second["session"]["history_len"] >= 2


def test_theory_mode_finds_counterexample() -> None:
    result = investigate_physics_theory(
        {
            "model_id": "constant_acceleration",
            "predictions": ["x never exceeds 0.5"],
            "parameters": {"acceleration": 2.0, "duration": 1.0, "sample_count": 21},
        }
    )
    assert result["ok"] is True
    assert result["status"] == "counterexamples_found"
    assert result["counterexamples"]
    assert result["sensitivity"] is not None
    assert result["discovery_claim"] is False
    assert result["conclusion"]["physical_experiment"] is False


def test_interactive_demo_script() -> None:
    sink = MemoryEventSink()
    recorder = RunEventRecorder(sink, "run-physdemo0001")
    demo = run_interactive_lab_demo(events=recorder, initial_acceleration=2.0, relaunch_acceleration=3.0)
    assert demo["ok"] is True
    assert demo["watched_progress"] is True
    assert demo["relaunched"] is True
    assert demo["physical_experiment"] is False
    assert len(demo["steps"]) == 3


def test_pack_registers_without_graph_edits() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "physics:lab_simulate" not in source
    assert "physics_lab_pack" not in source

    registry = DomainPackRegistry()
    bundle = registry.register(physics_lab_pack())
    assert bundle.pack_id == "physics.kinematics"
    assert bundle.manifest.version == "1.1.0"
    invoker = CapabilityInvoker()
    sim = registry.invoke(
        LAB_SIMULATE_ID,
        {"model_id": "projectile_motion", "parameters": {"v0": 10.0, "angle_deg": 45.0, "sample_count": 15}},
        invoker=invoker,
    )
    assert sim.ok is True
    assert sim.result["trajectory"]["sample_count"] == 15

    resim = registry.invoke(
        LAB_RESIM_ID,
        {
            "session": sim.result["session"],
            "parameter_updates": {"angle_deg": 30.0},
        },
        invoker=invoker,
    )
    assert resim.ok is True
    assert resim.result["relaunched"] is True

    theory = registry.invoke(
        THEORY_ID,
        {"model_id": "simple_harmonic", "predictions": [], "parameters": {"omega": 2.0, "sample_count": 17}},
        invoker=invoker,
    )
    assert theory.ok is True

    demo = registry.invoke(DEMO_ID, {"initial_acceleration": 1.0, "relaunch_acceleration": 2.0}, invoker=invoker)
    assert demo.ok is True
    assert demo.result["relaunched"] is True
    assert GRAPH.read_text(encoding="utf-8") == source


def test_builtin_physics_pack_is_lab_pack() -> None:
    from packs.builtin.physics import physics_pack

    pack = physics_pack()
    assert pack.pack_id == "physics.kinematics"
    assert "physics.lab_constant_acceleration.l1" in pack.manifest.experiment_template_ids
    assert LAB_SIMULATE_ID in pack.handlers
