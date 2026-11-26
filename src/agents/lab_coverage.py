"""Domain coverage matrix: packs → step kinds → live views → honesty/safety.

Breadth is pack-declared primitives, not a hardcoded DomainDispatcher. Chemistry
and medicine start as software-first / literature adapters with refuse-closed
wet-lab and clinical actuation.
"""

from __future__ import annotations

from typing import Any

# Domain key → coverage row used by LabPlan compiler and docs/UI.
DOMAIN_COVERAGE: dict[str, dict[str, Any]] = {
    "physics": {
        "pack_id": "physics",
        "primary_executor": "packs.physics + science.registry kinematics",
        "step_kinds": ["registered_op", "pack_invoke", "analyze_results", "human_checkpoint", "l3_program"],
        "live_view_default": "plot_2d",
        "live_views": ["plot_2d", "scene_3d", "metrics", "status", "reasoning"],
        "honesty": "registered_formula",
        "safety": "simulation_only",
        "grant_domain": "physics",
        "operations": [
            "simulate_constant_acceleration",
            "simulate_constant_jerk",
            "simulate_projectile_motion",
            "simulate_simple_harmonic_motion",
        ],
    },
    "mathematics": {
        "pack_id": "math",
        "primary_executor": "packs.math + verify_mathematics",
        "step_kinds": ["registered_op", "pack_invoke", "analyze_results", "human_checkpoint"],
        "live_view_default": "status",
        "live_views": ["status", "reasoning", "table"],
        "honesty": "mathematical",
        "safety": "symbolic_only",
        "grant_domain": "mathematics",
        "operations": ["verify_mathematics"],
    },
    "computer_science": {
        "pack_id": "cs",
        "primary_executor": "packs.cs + sorting harness",
        "step_kinds": ["registered_op", "pack_invoke", "analyze_results", "human_checkpoint"],
        "live_view_default": "plot_2d",
        "live_views": ["plot_2d", "status", "metrics", "log"],
        "honesty": "registered_formula",
        "safety": "algorithm_harness",
        "grant_domain": "computer_science",
        "operations": ["count_sorting_comparisons", "count_heap_sort_comparisons"],
    },
    "aiml": {
        "pack_id": "aiml",
        "primary_executor": "packs.aiml (train/eval curves)",
        "step_kinds": ["pack_invoke", "analyze_results", "human_checkpoint", "literature_query"],
        "live_view_default": "metrics",
        "live_views": ["metrics", "plot_2d", "status", "log", "reasoning"],
        "honesty": "software_lab",
        "safety": "software_lab_not_sota",
        "grant_domain": "tabular",
        "operations": [],
        "notes": "Software lab curves only; not SOTA discovery.",
    },
    "molecular": {
        "pack_id": "molecular",
        "primary_executor": "packs.molecular + water fixture",
        "step_kinds": ["registered_op", "pack_invoke", "analyze_results", "human_checkpoint"],
        "live_view_default": "scene_3d",
        "live_views": ["scene_3d", "status", "metrics", "reasoning"],
        "honesty": "synthetic_fixture",
        "safety": "synthetic_or_simulation",
        "grant_domain": "molecular",
        "operations": ["water_fixture"],
    },
    "chemistry": {
        "pack_id": "molecular",
        "primary_executor": "molecular pack descriptors/reaction *software* + literature",
        "step_kinds": ["pack_invoke", "literature_query", "analyze_results", "human_checkpoint"],
        "live_view_default": "scene_3d",
        "live_views": ["scene_3d", "status", "table", "reasoning"],
        "honesty": "software_lab",
        "safety": "refuse_wet_synthesis",
        "grant_domain": "molecular",
        "operations": [],
        "refuse": ["wet_synthesis", "physical_reagent_dispense"],
        "notes": "Software-first; wet-lab adapter later behind policy.",
    },
    "medicine": {
        "pack_id": "medicine_soft",
        "primary_executor": "literature / structured criteria / tabular eval",
        "step_kinds": ["literature_query", "analyze_results", "human_checkpoint", "pack_invoke"],
        "live_view_default": "status",
        "live_views": ["status", "table", "reasoning"],
        "honesty": "literature",
        "safety": "refuse_clinical_actuation",
        "grant_domain": None,
        "operations": [],
        "refuse": ["clinical_actuation", "device_control", "prescription"],
        "notes": "Process/literature only unless real runner + policy.",
    },
    "invention": {
        "pack_id": "invention",
        "primary_executor": "packs.invention cross-pack lineage",
        "step_kinds": ["pack_invoke", "analyze_results", "human_checkpoint", "literature_query"],
        "live_view_default": "status",
        "live_views": ["status", "reasoning", "table"],
        "honesty": "process",
        "safety": "discovery_gate",
        "grant_domain": None,
        "operations": [],
    },
}

# Pack id → domains that publish step kinds for the compiler.
PACK_STEP_KIND_INDEX: dict[str, list[str]] = {
    "physics": ["physics"],
    "math": ["mathematics"],
    "cs": ["computer_science"],
    "aiml": ["aiml"],
    "molecular": ["molecular", "chemistry"],
    "invention": ["invention"],
    "medicine_soft": ["medicine"],
}


def coverage_matrix() -> dict[str, Any]:
    """Public snapshot for API / docs / cockpit."""
    return {
        "kind": "lab_domain_coverage",
        "schema_version": 1,
        "domains": {key: dict(value) for key, value in DOMAIN_COVERAGE.items()},
        "pack_index": dict(PACK_STEP_KIND_INDEX),
        "honesty": [
            "Universal orchestration across domains ≠ every physical/clinical experiment executable.",
            "Unknown step kinds and wet/clinical actions refuse closed.",
        ],
    }


def resolve_domain_row(domain: str) -> dict[str, Any] | None:
    return DOMAIN_COVERAGE.get(domain)


def default_view_kind(domain: str) -> str:
    row = DOMAIN_COVERAGE.get(domain)
    if row is None:
        return "status"
    return str(row.get("live_view_default") or "status")


def honesty_for_domain(domain: str, *, kind: str | None = None) -> str:
    if kind == "human_checkpoint":
        return "human_gate"
    if kind == "l3_program":
        return "l3_generated"
    if kind == "literature_query":
        return "literature"
    if kind == "analyze_results":
        return "evaluated_design_only"
    row = DOMAIN_COVERAGE.get(domain) or {}
    badge = row.get("honesty") or "process"
    # Map coverage honesty labels onto LiveFrame HonestyBadge literals.
    mapping = {
        "registered_formula": "registered_formula",
        "mathematical": "registered_formula",
        "synthetic_fixture": "synthetic_fixture",
        "software_lab": "software_lab",
        "literature": "literature",
        "process": "process",
        "simulation": "simulation",
    }
    return mapping.get(str(badge), "process")


def domain_allows_kind(domain: str, kind: str) -> bool:
    row = DOMAIN_COVERAGE.get(domain)
    if row is None:
        return kind in {"human_checkpoint", "analyze_results", "literature_query"}
    return kind in set(row.get("step_kinds") or ())


def operation_allowed(domain: str, operation: str) -> bool:
    row = DOMAIN_COVERAGE.get(domain)
    if row is None:
        return False
    ops = row.get("operations") or []
    return operation in ops
