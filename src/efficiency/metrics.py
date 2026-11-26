"""Collect and persist efficiency metrics from real suite runs . Does not invent numeric targets — only records measured values."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from efficiency.cache import DEFAULT_RESULT_CACHE, ResultCache, fingerprint_payload
from efficiency.cross_domain_smoke import run_cross_domain_smoke
from efficiency.prompt_budget import enforce_prompt_budget, resolve_prompt_budget
from efficiency.quality_at_cost import build_quality_at_cost_report
from efficiency.redundant_calls import DEFAULT_CALL_LEDGER, detect_redundant_calls
from efficiency.scenarios import run_scenario_suite
from efficiency.context_assembler import assemble_context


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METRICS_PATH = REPO_ROOT / "configs" / "efficiency_metrics.json"


def measure_efficiency_hardening() -> dict[str, Any]:
    """Exercise cache, prompt budgets, and redundant-call detectors; return measured stats."""
    cache = ResultCache(max_entries=32)
    ledger = DEFAULT_CALL_LEDGER
    ledger.clear()

    def _compute() -> dict[str, Any]:
        return {"n": 8, "value": fingerprint_payload({"n": 8})[:8]}

    first = cache.get_or_compute("demo_op", {"n": 8}, _compute)
    second = cache.get_or_compute("demo_op", {"n": 8}, _compute)
    third = cache.get_or_compute("demo_op", {"n": 9}, _compute)

    ledger.record("demo_op", {"n": 8})
    ledger.record("demo_op", {"n": 8})  # redundant
    ledger.record("demo_op", {"n": 9})

    # Prompt budget enforcement on an oversized context
    assembled = assemble_context(
        question="Measure prompt budgets under economical mode " + ("x" * 2000),
        objective="efficiency hardening",
        stage="gather",
        evidence=[{"evidence_id": f"e-{i}", "digest": "d" * 16, "summary": "s" * 400} for i in range(20)],
        summaries=["summary " + ("y" * 300)] * 20,
        cost_mode="economical",
        history=["should never appear " * 100],
        max_evidence_refs=20,
    )
    payload = assembled.as_prompt_payload()
    enforced = enforce_prompt_budget(payload, cost_mode="economical")
    budget = resolve_prompt_budget("economical")

    events = [
        {
            "event_type": "tool_call",
            "payload": {"tool": "search_papers", "query": "LoRA", "stage": "gather"},
        },
        {
            "event_type": "tool_call",
            "payload": {"tool": "search_papers", "query": "LoRA", "stage": "gather"},
        },
        {
            "event_type": "model_call",
            "payload": {"operation": "synthesize", "stage": "synthesize", "input_digest": "abc"},
        },
    ]
    redundant = detect_redundant_calls(events)

    return {
        "cache": {
            **cache.stats(),
            "first_hit": first["hit"],
            "second_hit": second["hit"],
            "third_hit": third["hit"],
            "second_reused": second["hit"] is True and first["hit"] is False,
        },
        "call_ledger": ledger.stats(),
        "prompt_budget": {
            "mode": budget.cost_mode,
            "max_total_chars": budget.max_total_chars,
            "estimated_chars_after": enforced["budget"]["estimated_chars"],
            "within_budget": enforced["budget"]["within_budget"],
            "truncated_fields": enforced["budget"]["truncated_fields"],
            "history_omitted": payload["context_policy"]["omitted_full_history"],
        },
        "redundant_offline": redundant,
        "default_cache_stats": DEFAULT_RESULT_CACHE.stats(),
    }


def collect_efficiency_metrics(*, write: bool = True, path: Path | None = None) -> dict[str, Any]:
    """Run suite + smoke + hardening measurements; optionally write audits JSON."""
    hardening = measure_efficiency_hardening()
    suite = run_scenario_suite()
    smoke = run_cross_domain_smoke()
    qac = build_quality_at_cost_report()

    metrics = {
        "kind": "efficiency_metrics",
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "targets_invented": False,
        "live_spend_enabled": False,
        "owner_gates": {
            "D57-01": "live provider spend capped — not approved; scripted meters only",
            "D57-03": "live scholarly connectors — not enabled; Scenario 5 offline + owner block",
        },
        "efficiency_hardening": hardening,
        "quality_at_cost": {
            "economical_tokens": qac["scenario7"]["economical"]["tokens"]["total_tokens"],
            "high_rigor_tokens": qac["scenario7"]["high_rigor"]["tokens"]["total_tokens"],
            "token_ratio_eco_over_high": qac["comparisons"]["economical_vs_high_rigor"]["token_ratio_eco_over_high"],
            "fewer_tokens": qac["comparisons"]["economical_vs_high_rigor"]["fewer_tokens"],
            "lower_labelled_coverage": qac["comparisons"]["economical_vs_high_rigor"]["lower_labelled_coverage"],
            "rigor_equivalence_claimed": False,
            "cache_hit_rate": hardening["cache"].get("hit_rate"),
            "redundant_call_rate": hardening["call_ledger"].get("redundant_call_rate"),
        },
        "scenario_suite": {
            "overall": suite["overall"],
            "passed_count": suite["passed_count"],
            "failed_count": suite["failed_count"],
            "owner_blocks": suite.get("owner_blocks") or [],
            "per_scenario": [
                {
                    "scenario": row["scenario"],
                    "status": row["status"],
                    "passed": row["passed"],
                    "elapsed_ms": row.get("elapsed_ms"),
                    "checks": row.get("checks"),
                }
                for row in suite["scenarios"]
            ],
        },
        "cross_domain_smoke": {
            "ok": smoke["ok"],
            "failed": smoke["failed"],
            "elapsed_ms": smoke["elapsed_ms"],
            "checks": smoke["checks"],
        },
        "disclaimer": (
            "Metrics measured from scripted/offline suite runs in this repository. "
            "Do not cite historical 440 scripted tokens as a product efficiency claim. "
            "Numeric product targets are deferred until live baselines under spend caps."
        ),
    }

    out = path or DEFAULT_METRICS_PATH
    if write:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        metrics["written_to"] = str(out.as_posix())
    return metrics
