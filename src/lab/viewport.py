"""Lab viewport contracts: panels address data by artifact ref or compact payload."""

from __future__ import annotations

from typing import Any

from contracts.enums import VISUALIZATION_MODES
from lab.renderers import get_renderer
from science.independent_validation import canonical_fingerprint

MODE_BADGES: dict[str, dict[str, str]] = {
    "static": {"label": "Static", "honesty": "Frozen figure — not a live experiment."},
    "inspect": {"label": "Inspect", "honesty": "Interactive inspection of stored data — not new evidence."},
    "replay": {"label": "Replay", "honesty": "Replaying stored frames — not a physical re-run."},
    "live": {"label": "Live", "honesty": "Progress for an authorized in-process job — simulation ≠ physical experiment."},
    "resim": {"label": "Resim", "honesty": "Parameter change spawns a new authorized computation when gated."},
}


def mode_badge(mode: str) -> dict[str, str]:
    if mode not in VISUALIZATION_MODES:
        mode = "inspect"
    badge = dict(MODE_BADGES[mode])
    badge["mode"] = mode
    badge["mandatory"] = "true"
    return badge


def make_panel(
    *,
    panel_id: str,
    title: str,
    renderer_id: str,
    visualization_mode: str,
    artifact_ref: dict[str, str] | None = None,
    document: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    progress: dict[str, Any] | None = None,
    resim: dict[str, Any] | None = None,
    honesty: list[str] | None = None,
) -> dict[str, Any]:
    mode = visualization_mode if visualization_mode in VISUALIZATION_MODES else "inspect"
    plugin = get_renderer(renderer_id) or {}
    # Prefer refs; embed only compact demo payloads (caller must keep them small).
    body: dict[str, Any] = {
        "panel_id": panel_id,
        "title": title,
        "renderer_id": renderer_id,
        "view_kind": plugin.get("view_kind") or "unknown",
        "ui_component": plugin.get("ui_component"),
        "visualization_mode": mode,
        "mode_badge": mode_badge(mode),
        "artifact_ref": artifact_ref,
        "document": document,
        "payload": payload,
        "progress": progress,
        "resim": resim,
        "honesty": list(honesty or []) + [MODE_BADGES[mode]["honesty"]],
        "discovery_claim": False,
        "triggers_llm": False,
    }
    body["panel_fingerprint"] = canonical_fingerprint(
        {k: v for k, v in body.items() if k not in {"panel_fingerprint", "document", "payload"}}
    )
    return body


def build_viewport(
    *,
    project: str,
    panels: list[dict[str, Any]],
    active_panel_id: str | None = None,
    job: dict[str, Any] | None = None,
) -> dict[str, Any]:
    active = active_panel_id or (panels[0]["panel_id"] if panels else None)
    return {
        "kind": "lab_viewport",
        "schema_version": 1,
        "project": project,
        "active_panel_id": active,
        "panels": panels,
        "job": job,
        "mode_badges_mandatory": True,
        "sse_streams_panel_bodies": False,
        "triggers_llm": False,
        "discovery_claim": False,
        "domains": sorted(
            {
                str((get_renderer(str(p["renderer_id"])) or {}).get("domain") or "")
                for p in panels
                if p.get("renderer_id")
            }
            - {""}
        ),
    }
