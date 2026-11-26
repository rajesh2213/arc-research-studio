""": Unified interactive laboratory shell and viz plugins."""

from __future__ import annotations

from pathlib import Path

from lab.demo import build_unified_lab_demo, resim_physics_panel
from lab.renderers import get_renderer, list_renderer_plugins, shell_catalog
from lab.viewport import mode_badge

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def test_renderer_registry_covers_physics_molecule_ml_cs() -> None:
    ids = {item["renderer_id"] for item in list_renderer_plugins()}
    assert "molecular.structure_3d" in ids
    assert "physics.trajectory_1d" in ids
    assert "aiml.training_curves" in ids
    assert "cs.sort_step_replay" in ids
    catalog = shell_catalog()
    assert catalog["mode_badges_mandatory"] is True
    assert catalog["sse_policy"]["stream_giant_payloads"] is False
    assert catalog["efficiency"]["viz_triggers_llm"] is False
    assert get_renderer("aiml.training_curves")["ui_component"] == "ChartView"


def test_mode_badges_mandatory_copy() -> None:
    for mode in ("static", "inspect", "replay", "live", "resim"):
        badge = mode_badge(mode)
        assert badge["mode"] == mode
        assert badge["mandatory"] == "true"
        assert badge["honesty"]


def test_unified_demo_opens_physics_molecule_and_ml_without_domain_apps() -> None:
    demo = build_unified_lab_demo(project="lab-shell", include_cs=True)
    assert demo["ok"] is True
    assert demo["opens_without_domain_apps"] is True
    assert demo["triggers_llm"] is False
    assert demo["panels_include"]["physics"] is True
    assert demo["panels_include"]["molecule_3d"] is True
    assert demo["panels_include"]["ml_curves"] is True
    panels = demo["viewport"]["panels"]
    renderer_ids = {panel["renderer_id"] for panel in panels}
    assert "molecular.structure_3d" in renderer_ids
    assert any(item.startswith("physics.") for item in renderer_ids)
    assert "aiml.training_curves" in renderer_ids
    for panel in panels:
        assert panel["mode_badge"]["mandatory"] == "true"
        assert panel["triggers_llm"] is False
        assert panel.get("artifact_ref") is not None
                                                                                        
        assert demo["viewport"]["sse_streams_panel_bodies"] is False


def test_resim_control_updates_physics_without_llm() -> None:
    result = resim_physics_panel(project="lab-shell", acceleration=3.5)
    assert result["ok"] is True
    assert result["triggers_llm"] is False
    assert result["panel"]["visualization_mode"] == "resim"
    assert result["panel"]["mode_badge"]["mode"] == "resim"
    assert result["intervention_hint"]["intent"] == "change_parameter"
    assert (result["panel"].get("payload") or {}).get("sample_count", 0) > 0


def test_lab_shell_does_not_edit_research_graph() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "lab.demo" not in source
    assert "build_unified_lab_demo" not in source


def test_lab_api_routes_catalogued() -> None:
    from api.http import ROUTE_CATALOG

    assert "GET /projects/{name}/lab" in ROUTE_CATALOG
    assert "GET /projects/{name}/lab/demo" in ROUTE_CATALOG
    assert "POST /projects/{name}/lab/resim" in ROUTE_CATALOG
