"""Lab viewport resolve: artifact ref → registry → panel."""

from __future__ import annotations

from lab.renderers import get_renderer
from lab.viewport_resolve import (
    resolve_panel_from_live_frame,
    resolve_panel_from_stored_artifact,
    resolve_panel_request,
    resolve_renderer_id,
)


def test_resolve_renderer_from_representation_and_payload() -> None:
    rid, source = resolve_renderer_id(representation="table")
    assert rid == "science.table"
    assert source == "representation"

    rid, source = resolve_renderer_id(payload_kind="physics_trajectory_artifact")
    assert rid == "physics.trajectory_1d"
    assert source == "payload_kind"

    rid, _ = resolve_renderer_id(renderer_id="physics.oscillator_phase")
    assert rid == "physics.oscillator_phase"
    assert get_renderer(rid)["view_kind"] == "trajectory_2d"


def test_stored_artifact_table_panel() -> None:
    stored = {
        "artifact": {"artifact_id": "art-1", "kind": "table", "media_type": "application/json"},
        "document": {
            "representation": "table",
            "title": "Observations",
            "limitations": ["not empirical"],
            "provenance": {
                "capability_id": "bounded:tabular",
                "capability_version": "1",
                "input_fingerprint": "a" * 64,
                "producer": "test",
            },
            "payload": {"columns": ["id", "value"], "rows": [["a", 1]]},
        },
        "unsupported": False,
    }
    panel = resolve_panel_from_stored_artifact(
        panel_id="p1",
        title="Observations",
        artifact_ref={"artifact_id": "art-1"},
        stored_body=stored,
    )
    assert panel["renderer_id"] == "science.table"
    assert panel.get("unsupported") is not True


def test_live_frame_plot_resolves_trajectory() -> None:
    panel = resolve_panel_from_live_frame(
        panel_id="lf1",
        frame={
            "view_kind": "plot_2d",
            "domain": "physics",
            "payload": {
                "kind": "physics_trajectory_artifact",
                "renderer_id": "physics.oscillator_phase",
                "model_id": "simple_harmonic",
                "series": [{"t": 0, "x": 1, "v": 0}],
            },
            "honesty_badge": "simulation",
        },
    )
    assert panel["renderer_id"] == "physics.oscillator_phase"
    assert panel["visualization_mode"] in {"live", "replay", "inspect", "resim", "static"}


def test_resolve_request_unknown_kind_is_honest() -> None:
    result = resolve_panel_request({"kind": "unknown"})
    assert result["ok"] is False
    assert result["panel"]["view_kind"] == "unsupported"