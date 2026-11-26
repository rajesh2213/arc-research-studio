"""On-disk hello pack ops — discovered via DomainPackRegistry.register_directory."""

from __future__ import annotations

from typing import Any


def greet(payload: Any) -> dict[str, Any]:
    name = "world"
    if isinstance(payload, dict) and isinstance(payload.get("name"), str) and payload["name"].strip():
        name = payload["name"].strip()[:80]
    return {
        "greeting": f"Hello, {name}",
        "pack_id": "hello.demo",
        "capability_id": "hello:demo_greet",
        "executed": True,
        "discovery_claim": False,
        "source": "directory",
    }


def capability_manifest() -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "id": "hello:demo_greet",
        "version": "1.0.0",
        "title": "Hello greet",
        "summary": "Deterministic greeting from on-disk pack install path.",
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


HANDLERS = {"hello:demo_greet": greet}
CAPABILITY_MANIFESTS = [capability_manifest]
