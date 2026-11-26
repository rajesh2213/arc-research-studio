"""Unified interactive laboratory shell."""

from lab.demo import build_unified_lab_demo, resim_physics_panel
from lab.renderers import get_renderer, list_renderer_plugins, shell_catalog
from lab.viewport import build_viewport, make_panel, mode_badge
from lab.viewport_resolve import (
    resolve_panel_from_live_frame,
    resolve_panel_from_output,
    resolve_panel_from_stored_artifact,
    resolve_panel_request,
    resolve_renderer_id,
)

__all__ = [
    "build_unified_lab_demo",
    "build_viewport",
    "get_renderer",
    "list_renderer_plugins",
    "make_panel",
    "mode_badge",
    "resim_physics_panel",
    "resolve_panel_from_live_frame",
    "resolve_panel_from_output",
    "resolve_panel_from_stored_artifact",
    "resolve_panel_request",
    "resolve_renderer_id",
    "shell_catalog",
]
