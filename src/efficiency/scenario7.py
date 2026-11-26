"""Scenario 7 — token-constrained investigation harness . Scripted-first comparison of economical vs high_rigor on the same fixture.
Live spend paths remain gated by D57-01."""

from __future__ import annotations

from typing import Any

from efficiency.cost_policy import coverage_rank, resolve_cost_mode_policy
from efficiency.token_accounting import build_token_stage_table


def compare_cost_modes(
    economical_events: list[dict[str, Any]] | None = None,
    high_rigor_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return a Scenario 7 verdict for scripted (or live) event trails."""
    eco = resolve_cost_mode_policy("economical")
    high = resolve_cost_mode_policy("high_rigor")
    eco_table = build_token_stage_table(economical_events or _fixture_events("economical"))
    high_table = build_token_stage_table(high_rigor_events or _fixture_events("high_rigor"))
    fewer_tokens = eco_table.total_tokens < high_table.total_tokens
    lower_coverage = coverage_rank(eco.coverage_label) < coverage_rank(high.coverage_label)
    thinner_caps = (
        eco.max_gather_queries < high.max_gather_queries
        and eco.max_candidates <= high.max_candidates
        and eco.max_refinement_rounds <= high.max_refinement_rounds
    )
    return {
        "scenario": "scenario_7_token_constrained",
        "economical": {
            "policy": eco.record(),
            "tokens": eco_table.record(),
        },
        "high_rigor": {
            "policy": high.record(),
            "tokens": high_table.record(),
        },
        "fewer_tokens": fewer_tokens,
        "lower_labelled_coverage": lower_coverage,
        "thinner_caps": thinner_caps,
        "passed": fewer_tokens and lower_coverage and thinner_caps,
        "rigor_equivalence_claimed": False,
        "disclaimer": (
            "Scripted Usage fixtures only unless D57-01 enables live providers. "
            "Do not cite historical 440 scripted tokens as a product efficiency claim."
        ),
    }


def _fixture_events(mode: str) -> list[dict[str, Any]]:
    """Deterministic Usage trail: economical fewer model_call token burns than high_rigor."""
    # Intentionally synthetic — labels the depth difference cost modes are meant to create.
    calls = 2 if mode == "economical" else 6
    per_call = (8, 4, 12) if mode == "economical" else (20, 12, 32)
    events: list[dict[str, Any]] = []
    for index in range(calls):
        stage = "gather" if index < calls // 2 else "synthesize"
        events.append(
            {
                "event_type": "token_burn",
                "status": "recorded",
                "payload": {
                    "stage": stage,
                    "metadata": {
                        "input_tokens": per_call[0],
                        "output_tokens": per_call[1],
                        "total_tokens": per_call[2],
                    },
                },
            }
        )
        events.append(
            {
                "event_type": "model_call",
                "status": "succeeded",
                "payload": {
                    "stage": stage,
                    "metadata": {
                        "input_tokens": per_call[0],
                        "output_tokens": per_call[1],
                        "total_tokens": per_call[2],
                    },
                },
            }
        )
    return events
