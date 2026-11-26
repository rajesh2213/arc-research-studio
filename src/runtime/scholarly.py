"""Wire scholarly connector fabric into a composed runtime.

Live HTTP opens only when product flags allow it and the workspace has granted
literature sources. Missing grants stay fail-closed (no connector calls).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from connectors.fabric import ConnectorFabric
from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS, load_flags_sidecar
from tools.executor import ToolDependencies


def load_workspace_flags(workspace_root: str | Path | None) -> Any:
    if workspace_root is None:
        return DEFAULT_UNIVERSAL_ENGINE_FLAGS
    try:
        return load_flags_sidecar(workspace_root)
    except Exception:
        return DEFAULT_UNIVERSAL_ENGINE_FLAGS


def build_connector_fabric(
    *,
    authorizer: Any,
    events: Any | None = None,
    workspace_root: str | Path | None = None,
    flags: Any | None = None,
) -> ConnectorFabric:
    """Build fabric for a run. Grants still gate each connector call."""
    active = flags if flags is not None else load_workspace_flags(workspace_root)
    live = bool(getattr(active, "live_scholarly_connectors_enabled", False))
    return ConnectorFabric(
        authorizer=authorizer,
        allow_network=live,
        live_scholarly_connectors_enabled=live,
        events=events,
    )


def with_scholarly_dependencies(
    dependencies: ToolDependencies | None,
    *,
    authorizer: Any,
    events: Any | None = None,
    workspace_root: str | Path | None = None,
) -> ToolDependencies:
    """Ensure literature_authorizer + connector_fabric are present for gather."""
    base = dependencies or ToolDependencies()
    literature_authorizer = base.literature_authorizer or authorizer
    fabric = base.connector_fabric
    if fabric is None:
        fabric = build_connector_fabric(
            authorizer=literature_authorizer,
            events=events,
            workspace_root=workspace_root,
        )
    elif getattr(fabric, "authorizer", None) is None:
        fabric.authorizer = literature_authorizer
    if events is not None and getattr(fabric, "events", None) is None:
        fabric.events = events
    return replace(
        base,
        literature_authorizer=literature_authorizer,
        connector_fabric=fabric,
    )
