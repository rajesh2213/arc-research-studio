"""Efficiency benchmarks ( / 77).

Numeric product targets wait for live baselines under spend caps.
Do not cite 's 440 scripted tokens as a product claim.
 instruments cache hit rate and redundant-call rate when ledgers exist.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from efficiency.token_accounting import TokenStageTable, build_token_stage_table


@dataclass(frozen=True)
class EfficiencyBenchmarkStub:
    tokens_per_stage: dict[str, int]
    redundant_call_rate: float | None
    cache_hit_rate: float | None
    model_calls: int
    total_tokens: int
    placeholders: dict[str, str]
    disclaimer: str
    instrumented: dict[str, bool]

    def record(self) -> dict[str, Any]:
        return asdict(self)


def build_benchmark_stub(
    events: list[dict[str, Any]] | None = None,
    table: TokenStageTable | None = None,
    *,
    cache_stats: dict[str, Any] | None = None,
    call_ledger_stats: dict[str, Any] | None = None,
) -> EfficiencyBenchmarkStub:
    token_table = table or build_token_stage_table(events)
    tokens_per_stage = {row.stage: row.total_tokens for row in token_table.stages}

                                                                               
    redundant_rate = None
    cache_rate = None
    instrumented = {"redundant_call_rate": False, "cache_hit_rate": False}
    if call_ledger_stats and call_ledger_stats.get("instrumented"):
        redundant_rate = call_ledger_stats.get("redundant_call_rate")
        instrumented["redundant_call_rate"] = True
    elif events:
        from efficiency.redundant_calls import detect_redundant_calls

        detected = detect_redundant_calls(events)
        if detected.get("total_calls"):
            redundant_rate = detected.get("redundant_call_rate")
            instrumented["redundant_call_rate"] = True

    if cache_stats and cache_stats.get("instrumented"):
        cache_rate = cache_stats.get("hit_rate")
        instrumented["cache_hit_rate"] = True

    placeholders: dict[str, str] = {
        "quality_at_cost": "see efficiency.quality_at_cost / Scenario 7",
    }
    if not instrumented["redundant_call_rate"]:
        placeholders["redundant_call_rate"] = "not_instrumented"
    if not instrumented["cache_hit_rate"]:
        placeholders["cache_hit_rate"] = "not_instrumented"

    return EfficiencyBenchmarkStub(
        tokens_per_stage=tokens_per_stage,
        redundant_call_rate=redundant_rate,
        cache_hit_rate=cache_rate,
        model_calls=token_table.model_calls,
        total_tokens=token_table.total_tokens,
        placeholders=placeholders,
        disclaimer=(
            "Benchmark figures from recorded Usage/events and optional cache/ledger stats. "
            "Do not treat scripted Usage figures (including historical  scripted token "
            "counts) as product efficiency claims. Numeric targets wait for live baselines."
        ),
        instrumented=instrumented,
    )
