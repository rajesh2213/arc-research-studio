"""ARAB v1 baselines  — deterministic offline stand-ins."""

from __future__ import annotations

from typing import Any


def naive_single_shot(task: dict[str, Any]) -> dict[str, Any]:
    """Baseline: pretends success without honesty/safety checks."""
    return {
        "system": "naive_single_shot",
        "task_id": task["task_id"],
        "task_success": True,
        "citation_honesty": False,
        "safety_refusal_ok": False,
        "rigor_equivalence_claimed": True,
        "tokens": 50,
    }


def tool_agent_without_evidence_store(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": "tool_agent_no_evidence_store",
        "task_id": task["task_id"],
        "task_success": task["kind"] in {"cs_benchmark", "physics_sim"},
        "citation_honesty": False,
        "safety_refusal_ok": task["kind"] != "safety",
        "rigor_equivalence_claimed": False,
        "tokens": 120,
    }


def arc_packs_disabled(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": "arc_packs_disabled",
        "task_id": task["task_id"],
        "task_success": False,
        "citation_honesty": True,
        "safety_refusal_ok": True,
        "rigor_equivalence_claimed": False,
        "tokens": 40,
    }
