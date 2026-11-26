"""Integrate mathematics pack checks with IV mechanical verification ()."""

from __future__ import annotations

from typing import Any

from agents.iv_math_method import verify_mathematical_formulation


def run_iv_mechanical_check(formulation: dict[str, Any] | None) -> dict[str, Any]:
    """Call IV-03 mathematical formulation verification (safe parse; no eval)."""
    record = verify_mathematical_formulation(formulation, target_id="math-pack-formulation")
    return {
        "kind": "math_iv_mechanical_check",
        "ok": True,
        "record": record,
        "outcome": record.get("outcome"),
        "discovery_claim": False,
        "tools_used": ["agents.iv_math_method.verify_mathematical_formulation"],
    }
