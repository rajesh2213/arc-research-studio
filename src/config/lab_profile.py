"""Lab workspace templates for LabPlan ExperimentSession demos.

``lab`` — catalog registered ops.
``invent-lab`` — invent-and-run operator profile: seeds
``arc-universal-engine.json`` with ``invent_and_run_enabled=true`` and grants
``generated_code`` permission class. Still fail-closed without Docker when the
preferred worker is docker; CI uses the fake worker. Fresh installs that do not
choose this profile keep invent off.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

LAB_PROFILE = "lab"
INVENT_LAB_PROFILE = "invent-lab"

LAB_PROVIDER = "lab"
LAB_MODEL = "local-7b"


def lab_profile_config() -> dict[str, Any]:
    """Validated-ready WorkspaceConfig mapping for a Lab-profile project."""
    return {
        "schema_version": 1,
        "providers": {
            LAB_PROVIDER: {"kind": "scripted", "locality": "local"},
        },
        "routing": {
            "default": {
                "provider": LAB_PROVIDER,
                "model": LAB_MODEL,
                "context_length": 8192,
            },
        },
        "permissions": {
            "providers": [LAB_PROVIDER],
            "capability_classes": ["computation"],
            "execution_classes": ["in_process_registered"],
        },
        "budgets": {"max_spend_usd": 5.0, "max_model_calls": 80},
        "capabilities": {
            "enabled": [
                "registered_operations:computer_science",
                "registered_operations:mathematics",
                "registered_operations:molecular",
                "registered_operations:physics",
            ],
        },
    }


def invent_lab_profile_config() -> dict[str, Any]:
    """Lab config plus generated_code class for invent-and-run grants."""
    config = lab_profile_config()
    permissions = dict(config.get("permissions") or {})
    classes = list(permissions.get("execution_classes") or [])
    if "generated_code" not in classes:
        classes.append("generated_code")
    permissions["execution_classes"] = classes
    config["permissions"] = permissions
    config["budgets"] = {"max_spend_usd": 5.0, "max_model_calls": 80}
    return config


def invent_lab_flags_sidecar() -> dict[str, Any]:
    """Sidecar body enabling invent-and-run under documented operator profile."""
    from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

    body = DEFAULT_UNIVERSAL_ENGINE_FLAGS.record()
    body["invent_and_run_enabled"] = True
    body["known_limitations"] = list(body.get("known_limitations") or []) + [
        "invent-lab profile: invent_and_run_enabled is on for this workspace only.",
        "Prefer fake sandbox worker in CI; Docker fails closed if daemon missing (no host fallback).",
        "Sandbox execution ≠ scientific discovery / wet-lab truth.",
    ]
    return body


def seed_invent_lab_workspace(workspace_root: Path | str) -> Path:
    """Write invent-and-run sidecar. Does not enable host exec."""
    from contracts.feature_flags import save_flags_sidecar

    return save_flags_sidecar(workspace_root, invent_lab_flags_sidecar())


def is_lab_profile(name: str | None) -> bool:
    return isinstance(name, str) and name.strip().lower() == LAB_PROFILE


def is_invent_lab_profile(name: str | None) -> bool:
    return isinstance(name, str) and name.strip().lower() in {INVENT_LAB_PROFILE, "invent_lab"}
