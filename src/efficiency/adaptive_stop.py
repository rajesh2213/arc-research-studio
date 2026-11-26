"""Explainable adaptive stopping ()."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class AdaptiveStopDecision:
    stop: bool
    reason: str
    expected_value: float
    marginal_cost: float
    details: dict[str, Any]

    def record(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_adaptive_stop(
    *,
    cost_mode: str | None,
    rounds_done: int,
    max_rounds: int,
    queries_run: int,
    max_gather_queries: int,
    new_evidence_count: int = 0,
    unresolved_required: int = 0,
    remaining_budget_ratio: float | None = None,
) -> AdaptiveStopDecision:
    """Stop when expected information gain is low relative to marginal cost.

    Heuristic only — explainable codes, no silent early exit without a reason.
    """
    mode = cost_mode or "balanced"
                                                                                               
    novelty = min(1.0, new_evidence_count / 3.0) if new_evidence_count > 0 else 0.0
    pressure = min(1.0, unresolved_required / 5.0)
    expected_value = round(0.55 * novelty + 0.45 * pressure, 4)
    round_ratio = rounds_done / max(max_rounds, 1)
    query_ratio = queries_run / max(max_gather_queries, 1)
    marginal_cost = round(0.4 * round_ratio + 0.4 * query_ratio + (0.2 * (1.0 - (remaining_budget_ratio or 1.0))), 4)

    thresholds = {"economical": 0.35, "balanced": 0.22, "high_rigor": 0.12}
    threshold = thresholds.get(mode, 0.22)

    if queries_run >= max_gather_queries:
        return AdaptiveStopDecision(
            True,
            "query_cap_reached",
            expected_value,
            marginal_cost,
            {"cost_mode": mode, "queries_run": queries_run, "max_gather_queries": max_gather_queries},
        )
    if rounds_done >= max_rounds:
        return AdaptiveStopDecision(
            True,
            "maximum_rounds_reached",
            expected_value,
            marginal_cost,
            {"cost_mode": mode, "rounds_done": rounds_done, "max_rounds": max_rounds},
        )
    if remaining_budget_ratio is not None and remaining_budget_ratio <= 0:
        return AdaptiveStopDecision(
            True,
            "budget_exhausted",
            expected_value,
            marginal_cost,
            {"cost_mode": mode},
        )
    if expected_value < threshold and marginal_cost >= expected_value and rounds_done >= 1:
        return AdaptiveStopDecision(
            True,
            "low_expected_information_gain",
            expected_value,
            marginal_cost,
            {
                "cost_mode": mode,
                "threshold": threshold,
                "new_evidence_count": new_evidence_count,
                "unresolved_required": unresolved_required,
            },
        )
    return AdaptiveStopDecision(
        False,
        "continue",
        expected_value,
        marginal_cost,
        {"cost_mode": mode, "threshold": threshold},
    )
