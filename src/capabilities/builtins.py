"""Declarative manifests for built-in capabilities (CP-04).

Handlers are bound by composition. Registering a manifest here does not enable
or authorize the capability.
"""

from __future__ import annotations

from typing import Any

from capabilities.manifest import validate_capability_manifest


def literature_manifest() -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": "literature_review",
            "version": "1.0.0",
            "title": "Local literature review",
            "summary": "Searches and retrieves evidence from the configured local corpus only.",
            "capability_class": "literature",
            "task_types": ["retrieve_evidence", "investigate_gap"],
            "inputs": [
                {
                    "name": "question",
                    "artifact_type": "research_question",
                    "description": "The research question to investigate in the local corpus.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "evidence",
                    "artifact_type": "evidence_bundle",
                    "description": "Retrieved evidence envelopes from the local corpus.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [{"id": "corpus_configured", "description": "A local corpus catalog is configured."}],
            "postconditions": [{"id": "local_only", "description": "Only the local corpus was searched."}],
            "evidence_kinds": ["literature_support"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 30,
                "estimated_seconds_per_call": 2,
                "max_input_bytes": 65536,
                "max_output_bytes": None,
            },
            "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
            "dependencies": [{"kind": "corpus", "name": "workspace_catalog", "version": None}],
            "licence": {"expression": "MIT"},
            "known_limitations": ["Only the configured local corpus is searched; absence there is not absence from the literature."],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def physics_manifest() -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": "registered_operations:physics",
            "version": "1.0.0",
            "title": "Registered kinematics operations",
            "summary": "Runs registered analytical kinematics simulations with independent audits.",
            "capability_class": "computation",
            "task_types": ["verify_claim"],
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "operation_request",
                    "description": "A registered operation and its parameters.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "simulation_result",
                    "description": "The simulation result with its audit outcome.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": "data",
                }
            ],
            "preconditions": [{"id": "within_envelope", "description": "Speeds stay below one hundredth of the speed of light."}],
            "postconditions": [{"id": "audited", "description": "An independent audit recomputes every reported metric."}],
            "evidence_kinds": ["mathematical", "simulated_performance"],
            "execution": {"execution_class": "in_process_registered", "side_effects": ["writes_artifacts"]},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 5,
                "estimated_seconds_per_call": 0.1,
                "max_input_bytes": 4096,
                "max_output_bytes": 10485760,
            },
            "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": ["Analytical models only; no drag or relativistic effects."],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def algorithm_manifest() -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": "registered_operations:computer_science",
            "version": "1.0.0",
            "title": "Registered sorting comparison operations",
            "summary": "Counts comparisons of fixed sorting implementations on structured inputs.",
            "capability_class": "computation",
            "task_types": ["verify_claim"],
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "operation_request",
                    "description": "A registered sorting operation and its parameters.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "sorting_result",
                    "description": "Comparison counts with the fixed implementation identity.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": "data",
                }
            ],
            "preconditions": [{"id": "fixed_implementation", "description": "Only the registered sorting implementations run."}],
            "postconditions": [{"id": "counts_recorded", "description": "Comparison counts are recorded with the input fingerprint."}],
            "evidence_kinds": ["mathematical", "software"],
            "execution": {"execution_class": "in_process_registered", "side_effects": ["writes_artifacts"]},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 5,
                "estimated_seconds_per_call": 0.1,
                "max_input_bytes": 4096,
                "max_output_bytes": 1048576,
            },
            "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": ["Fixed implementations only; not a general algorithm search."],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def register_builtins(registry: Any) -> None:
    registry.register_builtin(literature_manifest())
    registry.register_builtin(physics_manifest())
    registry.register_builtin(algorithm_manifest())
    from science.bounded_capabilities import statistics_manifest, symbolic_manifest, tabular_manifest
    from science.molecular_fixture import molecular_manifest

    registry.register_builtin(molecular_manifest())
    registry.register_builtin(symbolic_manifest())
    registry.register_builtin(statistics_manifest())
    registry.register_builtin(tabular_manifest())
