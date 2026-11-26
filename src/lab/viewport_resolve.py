"""Resolve artifact refs, live frames, and compact outputs into lab panels.

Integration lead: wire ``GET /projects/{name}/lab/viewport/resolve`` (optional) to
``resolve_panel_request``; the UI may call the same logic client-side via
``ui/src/lab/viewportResolve.ts``. SSE must still prefer artifact refs + fetch.
"""

from __future__ import annotations

from typing import Any

from lab.renderers import get_renderer
from lab.viewport import make_panel

REPRESENTATION_RENDERERS: dict[str, str] = {
    "molecular_structure": "molecular.structure_3d",
    "table": "science.table",
    "chart": "aiml.training_curves",
    "equation": "math.equation",
    "program": "cs.sort_step_replay",
}

PAYLOAD_KIND_RENDERERS: dict[str, str] = {
    "physics_trajectory_artifact": "physics.trajectory_1d",
    "cs_step_animation": "cs.sort_step_replay",
}

LIVE_VIEW_RENDERER: dict[str, str] = {
    "plot_2d": "physics.trajectory_1d",
    "scene_3d": "molecular.structure_3d",
    "metrics": "science.measurement_grid",
    "table": "science.table",
}

LIVE_VIEW_DEFAULT_MODE: dict[str, str] = {
    "plot_2d": "live",
    "scene_3d": "live",
    "metrics": "inspect",
    "table": "inspect",
}


def resolve_renderer_id(
    *,
    renderer_id: str | None = None,
    representation: str | None = None,
    payload_kind: str | None = None,
    view_kind: str | None = None,
    artifact_kind: str | None = None,
    media_type: str | None = None,
) -> tuple[str | None, str]:
    """Return (renderer_id, resolution_source)."""
    if renderer_id and get_renderer(renderer_id):
        return renderer_id, "renderer_id"

    if payload_kind:
        rid = PAYLOAD_KIND_RENDERERS.get(payload_kind)
        if rid:
            if payload_kind == "physics_trajectory_artifact" and representation is None:
                return rid, "payload_kind"
            if payload_kind != "physics_trajectory_artifact":
                return rid, "payload_kind"

    if representation:
        rid = REPRESENTATION_RENDERERS.get(representation)
        if rid:
            return rid, "representation"

    if view_kind:
        rid = LIVE_VIEW_RENDERER.get(view_kind)
        if rid:
            return rid, "live_view_kind"

    if artifact_kind:
        kind = artifact_kind.lower()
        if kind in {"table", "measurement_grid", "observation_grid"}:
            return "science.measurement_grid", "artifact_kind"
        if kind in {"chart", "curve", "training_curve"}:
            return "aiml.training_curves", "artifact_kind"
        if kind in {"trajectory", "physics_trajectory"}:
            return "physics.trajectory_1d", "artifact_kind"
        if kind in {"structure", "molecule", "molecular_structure"}:
            return "molecular.structure_3d", "artifact_kind"
        if kind in {"report", "structured_report"}:
            return "research.structured_report", "artifact_kind"

    if media_type and media_type.startswith("application/vnd.arc.scientific"):
        return "science.table", "media_type_heuristic"

    return None, "unsupported"


def resolve_visualization_mode(
    *,
    explicit: str | None = None,
    view_kind: str | None = None,
    from_trajectory: bool = False,
) -> str:
    if explicit and explicit in {"static", "inspect", "replay", "live", "resim"}:
        return explicit
    if view_kind and view_kind in LIVE_VIEW_DEFAULT_MODE:
        return LIVE_VIEW_DEFAULT_MODE[view_kind]
    if from_trajectory:
        return "replay"
    return "inspect"


def resolve_panel_from_stored_artifact(
    *,
    panel_id: str,
    title: str,
    artifact_ref: dict[str, str],
    stored_body: dict[str, Any],
    visualization_mode: str | None = None,
) -> dict[str, Any]:
    """Build a panel from ``stored_artifact`` API body (document + metadata)."""
    artifact = stored_body.get("artifact") if isinstance(stored_body.get("artifact"), dict) else {}
    document = stored_body.get("document") if isinstance(stored_body.get("document"), dict) else None
    unsupported = bool(stored_body.get("unsupported"))
    representation = str(document.get("representation") or "") if document else ""

    renderer_id, source = resolve_renderer_id(
        representation=representation or None,
        artifact_kind=str(artifact.get("kind") or artifact_ref.get("kind") or ""),
        media_type=str(artifact.get("media_type") or ""),
    )

    if unsupported or not document or not renderer_id:
        plugin = get_renderer(renderer_id or "") or {}
        return make_panel(
            panel_id=panel_id,
            title=title,
            renderer_id=renderer_id or "unknown",
            visualization_mode="inspect",
            artifact_ref=artifact_ref,
            honesty=[
                "No registered renderer could load this artifact body.",
                f"Resolution source: {source}.",
            ],
        ) | {
            "view_kind": plugin.get("view_kind") or "unsupported",
            "unsupported": True,
            "stored_text_available": bool(stored_body.get("text")),
        }

    if representation == "chart" and isinstance(document.get("payload"), dict):
        cap = str((document.get("provenance") or {}).get("capability_id") or "")
        if cap.startswith("cs:"):
            renderer_id = "cs.comparison_bars"

    mode = resolve_visualization_mode(explicit=visualization_mode)
    return make_panel(
        panel_id=panel_id,
        title=title or str(document.get("title") or artifact_ref.get("artifact_id") or panel_id),
        renderer_id=renderer_id,
        visualization_mode=mode,
        artifact_ref=artifact_ref,
        document=document,
        honesty=list(document.get("limitations") or [])[:4],
    )


def resolve_panel_from_live_frame(
    *,
    panel_id: str,
    frame: dict[str, Any],
    title: str | None = None,
) -> dict[str, Any]:
    """Map a LiveFrame dict to a lab panel (compact payload only)."""
    view_kind = str(frame.get("view_kind") or "")
    payload = frame.get("payload") if isinstance(frame.get("payload"), dict) else {}
    payload_kind = str(payload.get("kind") or "")
    renderer_hint = str(payload.get("renderer_id") or "")

    renderer_id, source = resolve_renderer_id(
        renderer_id=renderer_hint or None,
        payload_kind=payload_kind or None,
        view_kind=view_kind or None,
    )
    if not renderer_id:
        return make_panel(
            panel_id=panel_id,
            title=title or f"Live frame ({view_kind or 'unknown'})",
            renderer_id="unknown",
            visualization_mode="live",
            payload=payload,
            honesty=[f"No renderer for live view_kind={view_kind!r} (source={source})."],
        ) | {"view_kind": "unsupported", "unsupported": True}

    if payload_kind == "physics_trajectory_artifact":
        rid_from_payload = str(payload.get("renderer_id") or "")
        if get_renderer(rid_from_payload):
            renderer_id = rid_from_payload

    mode = resolve_visualization_mode(
        explicit=str(payload.get("visualization_mode") or "") or None,
        view_kind=view_kind or None,
        from_trajectory=payload_kind == "physics_trajectory_artifact",
    )
    panel = make_panel(
        panel_id=panel_id,
        title=title or f"{frame.get('domain') or 'session'} · {view_kind}",
        renderer_id=renderer_id,
        visualization_mode=mode,
        payload=payload,
        progress={
            "progress_pct": frame.get("progress_pct"),
            "event": frame.get("event"),
            "job_id": frame.get("job_id"),
            "partial": frame.get("partial"),
        },
        honesty=[str(frame.get("honesty_badge") or "simulation")],
    )
    if view_kind == "scene_3d" and payload:
        panel["document"] = None
    return panel


def resolve_panel_from_output(
    *,
    panel_id: str,
    title: str,
    output: dict[str, Any],
    artifact_ref: dict[str, str] | None = None,
    visualization_mode: str | None = None,
) -> dict[str, Any]:
    """Resolve attempt/run output blobs that already embed renderer hints."""
    document = output.get("document") if isinstance(output.get("document"), dict) else None
    payload = output.get("payload") if isinstance(output.get("payload"), dict) else None
    representation = str(document.get("representation") or "") if document else ""
    payload_kind = str(payload.get("kind") or "") if payload else ""

    renderer_id, _source = resolve_renderer_id(
        renderer_id=str(output.get("renderer_id") or "") or None,
        representation=representation or None,
        payload_kind=payload_kind or None,
    )
    if not renderer_id:
        return make_panel(
            panel_id=panel_id,
            title=title,
            renderer_id="unknown",
            visualization_mode="inspect",
            artifact_ref=artifact_ref,
            document=document,
            payload=payload,
            honesty=["Output did not declare a registered renderer."],
        ) | {"view_kind": "unsupported", "unsupported": True}

    mode = resolve_visualization_mode(
        explicit=visualization_mode or str(output.get("visualization_mode") or "") or None,
        from_trajectory=payload_kind == "physics_trajectory_artifact",
    )
    return make_panel(
        panel_id=panel_id,
        title=title,
        renderer_id=renderer_id,
        visualization_mode=mode,
        artifact_ref=artifact_ref,
        document=document,
        payload=payload,
        honesty=list(output.get("honesty") or [])[:6],
    )


def resolve_panel_request(body: dict[str, Any]) -> dict[str, Any]:
    """Single entry for HTTP resolve: ``kind`` ∈ stored_artifact | live_frame | output."""
    kind = str(body.get("kind") or "")
    panel_id = str(body.get("panel_id") or "panel-resolved")
    title = str(body.get("title") or "Resolved panel")

    if kind == "stored_artifact":
        panel = resolve_panel_from_stored_artifact(
            panel_id=panel_id,
            title=title,
            artifact_ref=dict(body.get("artifact_ref") or {}),
            stored_body=dict(body.get("stored_body") or {}),
            visualization_mode=str(body.get("visualization_mode") or "") or None,
        )
    elif kind == "live_frame":
        panel = resolve_panel_from_live_frame(
            panel_id=panel_id,
            frame=dict(body.get("frame") or {}),
            title=title or None,
        )
    elif kind == "output":
        panel = resolve_panel_from_output(
            panel_id=panel_id,
            title=title,
            output=dict(body.get("output") or {}),
            artifact_ref=dict(body.get("artifact_ref") or {}) if body.get("artifact_ref") else None,
            visualization_mode=str(body.get("visualization_mode") or "") or None,
        )
    else:
        panel = make_panel(
            panel_id=panel_id,
            title=title,
            renderer_id="unknown",
            visualization_mode="inspect",
            honesty=[f"Unknown resolve kind: {kind!r}."],
        ) | {"view_kind": "unsupported", "unsupported": True}

    plugin = get_renderer(str(panel.get("renderer_id") or "")) or {}
    return {
        "kind": "lab_viewport_resolve_result",
        "schema_version": 1,
        "ok": panel.get("renderer_id") not in {None, "", "unknown"} and not panel.get("unsupported"),
        "panel": panel,
        "renderer_plugin": plugin or None,
        "integration_note": (
            "Optional route: POST /projects/{name}/lab/viewport/resolve with this body. "
            "Not registered in http.py by W5 — integration lead only."
        ),
    }