"""Quality@cost dashboards for economical vs balanced vs high_rigor ().

Compares measured token tables and labelled coverage. Never claims rigor
equivalence across modes. Numeric targets are not invented — only measured
deltas from supplied events / fixtures.
"""

from __future__ import annotations

from typing import Any

from efficiency.cost_policy import coverage_rank, resolve_cost_mode_policy
from efficiency.redundant_calls import detect_redundant_calls
from efficiency.scenario7 import compare_cost_modes
from efficiency.token_accounting import build_token_stage_table


def build_quality_at_cost_report(
    *,
    economical_events: list[dict[str, Any]] | None = None,
    balanced_events: list[dict[str, Any]] | None = None,
    high_rigor_events: list[dict[str, Any]] | None = None,
    cache_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a quality@cost dashboard from measured event trails."""
    modes: dict[str, dict[str, Any]] = {}
    for mode, events in (
        ("economical", economical_events),
        ("balanced", balanced_events),
        ("high_rigor", high_rigor_events),
    ):
        policy = resolve_cost_mode_policy(mode)
        # When events omitted, use empty table (zeros) — do not invent burns.
                                                                                     
        table = build_token_stage_table(events if events is not None else [])
        red = detect_redundant_calls(events if events is not None else [])
        modes[mode] = {
            "policy": policy.record(),
            "tokens": table.record(),
            "coverage_label": policy.coverage_label,
            "coverage_rank": coverage_rank(policy.coverage_label),
            "redundant_call_rate": red.get("redundant_call_rate"),
            "events_supplied": events is not None,
        }

                                                                                            
    s7 = compare_cost_modes(economical_events, high_rigor_events)
    eco_tokens = s7["economical"]["tokens"]["total_tokens"]
    high_tokens = s7["high_rigor"]["tokens"]["total_tokens"]
    token_ratio = (eco_tokens / high_tokens) if high_tokens else None

    balanced_policy = resolve_cost_mode_policy("balanced")
    return {
        "kind": "quality_at_cost_report_v1",
        "modes": modes,
        "comparisons": {
            "economical_vs_high_rigor": {
                "fewer_tokens": s7["fewer_tokens"],
                "lower_labelled_coverage": s7["lower_labelled_coverage"],
                "thinner_caps": s7["thinner_caps"],
                "economical_tokens": eco_tokens,
                "high_rigor_tokens": high_tokens,
                "token_ratio_eco_over_high": token_ratio,
                "passed": s7["passed"],
            },
            "coverage_order_ok": (
                coverage_rank("reduced")
                < coverage_rank(balanced_policy.coverage_label)
                < coverage_rank("extended")
            ),
        },
        "cache": cache_stats,
        "rigor_equivalence_claimed": False,
        "targets_invented": False,
        "disclaimer": (
            "Measured from supplied scripted/live event trails only. "
            "Do not treat historical  scripted token counts as product efficiency. "
            "Economical coverage is intentionally lower — not rigor-equivalent."
        ),
        "scenario7": s7,
    }
