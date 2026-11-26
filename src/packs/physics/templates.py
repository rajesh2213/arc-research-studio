"""L1 experiment templates for the physics lab pack."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def constant_acceleration_lab_l1_specification() -> dict[str, Any]:
    computation_request = {
        "model_id": "constant_acceleration",
        "parameters": {"x0": 0.0, "v0": 0.0, "acceleration": 2.0, "duration": 1.0, "sample_count": 21},
        "visualization_mode": "live",
    }
    body: dict[str, Any] = {
        "kind": "exp_experiment_specification",
        "experiment_id": "physics-lab-accel-001",
        "version": 1,
        "complete": True,
        "missing_information": [],
        "execution_class": "in_process_registered",
        "execution_level": "L1",
        "operation": "physics:lab_simulate",
        "registered_operation": "physics:lab_simulate",
        "computation_request": computation_request,
        "dataset_requirements": {
            "available": True,
            "dataset_id": "fixture:kinematics_lab",
            "version": "1",
            "provenance": {"source": "physics_lab_pack"},
            "fingerprint": "fixture-physics-lab-1",
        },
        "baselines": [{"name": "closed_form_kinematics", "available": True, "provenance": "packs.physics.numeric"}],
        "metrics": ["sample_count", "artifact_fingerprint"],
        "required_capabilities": ["deterministic_evaluator", "physics:lab_simulate"],
        "data_split": {"seed": 0, "kind": "none"},
        "ablation_requirements": [],
        "limitations": [
            "Simulation artifact only — not a physical experiment.",
            "Parameter resim relaunches computation; it does not measure nature.",
        ],
        "question": "How does position evolve under constant acceleration in the lab pack?",
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def pack_experiment_templates() -> list[dict[str, Any]]:
    return [
        {
            "template_id": "physics.constant_acceleration.l1",
            "operation": "simulate_constant_acceleration",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
        },
        {
            "template_id": "physics.lab_constant_acceleration.l1",
            "operation": "physics:lab_simulate",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "specification": constant_acceleration_lab_l1_specification(),
        },
        {
            "template_id": "physics.lab_harmonic_numeric.l1",
            "operation": "physics:lab_simulate",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "model_id": "harmonic_ode_numeric",
                "parameters": {"x0": 1.0, "v0": 0.0, "omega": 2.0, "duration": 3.14, "sample_count": 33},
                "visualization_mode": "live",
            },
        },
        {
            "template_id": "physics.theory_investigation.l1",
            "operation": "physics:theory_investigation",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "model_id": "constant_acceleration",
                "assumptions": ["Acceleration is constant."],
                "predictions": ["x never exceeds 2"],
                "parameters": {"acceleration": 2.0, "duration": 1.0, "sample_count": 21},
            },
        },
    ]
