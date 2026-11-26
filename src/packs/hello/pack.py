"""In-memory hello pack factory (also mirrored under ``packs/hello.demo/`` for install demos)."""

from __future__ import annotations

from typing import Any

from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.registry import PackBundle

HELLO_CAPABILITY_ID = "hello:demo_greet"


def greet_handler(payload: Any) -> dict[str, Any]:
    name = "world"
    if isinstance(payload, dict) and isinstance(payload.get("name"), str) and payload["name"].strip():
        name = payload["name"].strip()[:80]
    return {
        "greeting": f"Hello, {name}",
        "pack_id": "hello.demo",
        "capability_id": HELLO_CAPABILITY_ID,
        "executed": True,
        "discovery_claim": False,
    }


def hello_capability_manifest() -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": HELLO_CAPABILITY_ID,
            "version": "1.0.0",
            "title": "Hello greet",
            "summary": "Deterministic greeting used to prove pack install without graph edits.",
            "capability_class": "computation",
            "task_types": ["demo", "verify_claim"],
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "hello_request",
                    "description": "Optional name to greet.",
                    "required": False,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "hello_result",
                    "description": "Greeting payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [{"id": "pack_registered", "description": "The hello pack is registered."}],
            "postconditions": [{"id": "greeting_returned", "description": "A greeting string is returned."}],
            "evidence_kinds": ["software"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 1,
                "estimated_seconds_per_call": 0.01,
                "max_input_bytes": 4096,
                "max_output_bytes": 4096,
            },
            "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": ["Demo only; not scientific evidence."],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def hello_pack() -> PackBundle:
    capability = hello_capability_manifest()
    manifest = validate_domain_pack_manifest(
        {
            "id": "hello.demo",
            "version": "1.0.0",
            "title": "Hello domain pack",
            "summary": "Sample third pack proving install via registry without research_graph edits.",
            "domains": ["demo"],
            "task_types": ["demo"],
            "capability_ids": [capability.id],
            "connector_ids": [],
            "experiment_template_ids": ["hello.greet.template"],
            "visualization_renderer_ids": ["hello.static_card"],
            "execution_levels_supported": ["L1"],
            "known_limitations": [
                "Demonstrates pack SDK wiring only.",
                "Does not authorize experiments or network access.",
            ],
            "extension_points": {"sample": True},
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[capability],
        handlers={HELLO_CAPABILITY_ID: greet_handler},
        experiment_templates=[
            {
                "template_id": "hello.greet.template",
                "operation": HELLO_CAPABILITY_ID,
                "execution_level": "L1",
                "execution_class": "in_process_registered",
                "payload_example": {"name": "ARC"},
            }
        ],
        source="builtin",
    )
