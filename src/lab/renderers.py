"""Renderer plugin registry for the interactive laboratory shell.

Packs declare ``visualization_renderer_ids``; the shell maps those ids to UI
plugins. Registration here is discovery only — it does not enable execution or
stream giant payloads over SSE.
"""

from __future__ import annotations

from typing import Any

from contracts.enums import VISUALIZATION_MODES

RENDERER_PLUGINS: tuple[dict[str, Any], ...] = (
    {
        "renderer_id": "molecular.structure_3d",
        "title": "Molecule 3D",
        "domain": "molecular",
        "view_kind": "molecule_3d",
        "ui_component": "MoleculeView",
        "ui_hint": "ui/src/visualize.tsx#MoleculeView",
        "representation": "molecular_structure",
        "supports_modes": ["inspect", "replay", "static"],
        "dimensional": True,
    },
    {
        "renderer_id": "physics.trajectory_1d",
        "title": "Physics trajectory 1D",
        "domain": "physics",
        "view_kind": "trajectory_2d",
        "ui_component": "TrajectoryView",
        "payload_kind": "physics_trajectory_artifact",
        "supports_modes": ["live", "replay", "inspect", "resim", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "physics.trajectory_2d",
        "title": "Physics trajectory 2D",
        "domain": "physics",
        "view_kind": "trajectory_2d",
        "ui_component": "TrajectoryView",
        "payload_kind": "physics_trajectory_artifact",
        "supports_modes": ["live", "replay", "inspect", "resim", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "physics.oscillator_phase",
        "title": "Oscillator phase",
        "domain": "physics",
        "view_kind": "trajectory_2d",
        "ui_component": "TrajectoryView",
        "payload_kind": "physics_trajectory_artifact",
        "supports_modes": ["live", "replay", "inspect", "resim"],
        "dimensional": False,
    },
    {
        "renderer_id": "aiml.training_curves",
        "title": "ML training curves",
        "domain": "machine_learning",
        "view_kind": "chart_2d",
        "ui_component": "ChartView",
        "representation": "chart",
        "supports_modes": ["inspect", "static", "live"],
        "dimensional": False,
    },
    {
        "renderer_id": "cs.comparison_bars",
        "title": "CS comparison bars",
        "domain": "computer_science",
        "view_kind": "chart_2d",
        "ui_component": "ChartView",
        "representation": "chart",
        "supports_modes": ["inspect", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "cs.sort_step_replay",
        "title": "CS sort step replay",
        "domain": "computer_science",
        "view_kind": "algorithm_steps",
        "ui_component": "AlgorithmReplayView",
        "payload_kind": "cs_step_animation",
        "supports_modes": ["replay", "inspect", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "math.equation",
        "title": "Equation",
        "domain": "mathematics",
        "view_kind": "equation",
        "ui_component": "EquationView",
        "representation": "equation",
        "supports_modes": ["inspect", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "science.table",
        "title": "Data table",
        "domain": "science",
        "view_kind": "table",
        "ui_component": "TableView",
        "representation": "table",
        "supports_modes": ["inspect", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "science.measurement_grid",
        "title": "Measurement grid",
        "domain": "science",
        "view_kind": "table",
        "ui_component": "TableView",
        "representation": "table",
        "supports_modes": ["inspect", "static"],
        "dimensional": False,
    },
    {
        "renderer_id": "research.structured_report",
        "title": "Structured report",
        "domain": "research",
        "view_kind": "structured_report",
        "ui_component": "StructuredReportView",
        "payload_kind": "structured_report",
        "supports_modes": ["inspect", "static"],
        "dimensional": False,
    },
)


def list_renderer_plugins() -> list[dict[str, Any]]:
    return [dict(item) for item in RENDERER_PLUGINS]


def get_renderer(renderer_id: str) -> dict[str, Any] | None:
    for item in RENDERER_PLUGINS:
        if item["renderer_id"] == renderer_id:
            return dict(item)
    return None


def shell_catalog() -> dict[str, Any]:
    return {
        "kind": "lab_shell_catalog",
        "schema_version": 1,
        "visualization_modes": list(VISUALIZATION_MODES),
        "mode_badges_mandatory": True,
        "renderers": list_renderer_plugins(),
        "sse_policy": {
            "stream_giant_payloads": False,
            "prefer": "artifact_refs_plus_fetch",
            "note": "SSE carries progress events and artifact ids; panel bodies are fetched on demand.",
        },
        "efficiency": {
            "viz_triggers_llm": False,
            "redundant_model_calls_forbidden": True,
            "note": "Viewport updates must not invoke chat/LLM providers.",
        },
        "domains_in_one_shell": [
            "physics",
            "molecular",
            "machine_learning",
            "computer_science",
            "mathematics",
            "science",
            "research",
        ],
    }
