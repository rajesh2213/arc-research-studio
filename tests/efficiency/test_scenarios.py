""" — efficiency hardening + Scenarios 1–7 acceptance suite."""

from __future__ import annotations

from pathlib import Path

from efficiency.cache import ResultCache
from efficiency.context_assembler import assemble_context
from efficiency.cross_domain_smoke import run_cross_domain_smoke
from efficiency.metrics import collect_efficiency_metrics, measure_efficiency_hardening
from efficiency.prompt_budget import enforce_prompt_budget, resolve_prompt_budget
from efficiency.quality_at_cost import build_quality_at_cost_report
from efficiency.redundant_calls import CallLedger, detect_redundant_calls
from efficiency.scenarios import run_scenario_suite

REPO = Path(__file__).resolve().parents[2]
METRICS_PATH = REPO / "configs" / "efficiency_metrics.json"


def test_result_cache_hits_and_stats() -> None:
    cache = ResultCache(max_entries=8)
    calls = {"n": 0}

    def compute() -> dict[str, int]:
        calls["n"] += 1
        return {"value": calls["n"]}

    first = cache.get_or_compute("op", {"x": 1}, compute)
    second = cache.get_or_compute("op", {"x": 1}, compute)
    assert first["hit"] is False
    assert second["hit"] is True
    assert second["value"] == first["value"]
    assert calls["n"] == 1
    stats = cache.stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == 0.5
    assert stats["instrumented"] is True


def test_prompt_budget_truncates_economical() -> None:
    budget = resolve_prompt_budget("economical")
    high = resolve_prompt_budget("high_rigor")
    assert budget.max_total_chars < high.max_total_chars
    assembled = assemble_context(
        question="q " + ("z" * 5000),
        evidence=[{"evidence_id": f"e{i}", "summary": "s" * 500} for i in range(30)],
        summaries=["sum " + ("t" * 400)] * 20,
        cost_mode="economical",
        history=["dump me " * 200],
        max_evidence_refs=30,
    )
    payload = assembled.as_prompt_payload()
    assert payload["budget"]["within_budget"] is True
    assert payload["budget"]["estimated_chars"] <= budget.max_total_chars
    assert "dump me" not in str(payload)
    enforced = enforce_prompt_budget(
        {
            "task_brief": "a" * 5000,
            "evidence_references": [{"evidence_id": "e", "summary": "b" * 1000}] * 50,
            "summaries": ["c" * 1000] * 50,
            "cost_mode": "economical",
        },
        cost_mode="economical",
    )
    assert enforced["budget"]["within_budget"] is True
    assert len(enforced["evidence_references"]) <= budget.max_evidence_refs


def test_redundant_call_detector() -> None:
    ledger = CallLedger()
    a = ledger.record("search", {"q": "lora"})
    b = ledger.record("search", {"q": "lora"})
    c = ledger.record("search", {"q": "qlora"})
    assert a["redundant"] is False
    assert b["redundant"] is True
    assert c["redundant"] is False
    assert ledger.stats()["redundant_call_rate"] == 1 / 3

    offline = detect_redundant_calls(
        [
            {"event_type": "tool_call", "payload": {"tool": "search_papers", "query": "x", "stage": "gather"}},
            {"event_type": "tool_call", "payload": {"tool": "search_papers", "query": "x", "stage": "gather"}},
        ]
    )
    assert offline["redundant_calls"] >= 1
    assert offline["instrumented"] is True


def test_quality_at_cost_report() -> None:
    report = build_quality_at_cost_report()
    assert report["kind"] == "quality_at_cost_report_v1"
    assert report["rigor_equivalence_claimed"] is False
    assert report["targets_invented"] is False
    assert report["comparisons"]["economical_vs_high_rigor"]["passed"] is True
    assert report["comparisons"]["economical_vs_high_rigor"]["fewer_tokens"] is True


def test_scenario_suite_green_or_owner_blocked() -> None:
    suite = run_scenario_suite()
    assert suite["kind"] == "efficiency_scenario_suite"
    assert suite["exit_criteria"]["suite_green_or_blocked_with_owner_reason"] is True
    assert suite["failed_count"] == 0
    assert suite["passed_count"] == 7
    assert suite["overall"] in {"green", "green_with_owner_blocks"}
    by_name = {row["scenario"]: row for row in suite["scenarios"]}
    assert by_name["scenario_1_aiml"]["passed"] is True
    assert by_name["scenario_7_token_constrained"]["passed"] is True
                                                                    
    if by_name["scenario_5_gap"].get("owner_blocks"):
        assert "owner decision" in str(by_name["scenario_5_gap"]["owner_blocks"])


def test_cross_domain_smoke() -> None:
    smoke = run_cross_domain_smoke()
    assert smoke["ok"] is True, smoke.get("failed")
    for key in (
        "physics_lab",
        "molecular_3d",
        "cs_benchmark",
        "ai_lab",
        "math_check",
        "invention_workflow",
        "chat_intervention",
        "unified_lab_shell",
    ):
        assert smoke["checks"][key]["ok"] is True, key


def test_metrics_written_from_real_runs(tmp_path: Path) -> None:
    hardening = measure_efficiency_hardening()
    assert hardening["cache"]["second_reused"] is True
    assert hardening["prompt_budget"]["within_budget"] is True
    assert hardening["call_ledger"]["redundant_calls"] >= 1

    out = tmp_path / "efficiency_metrics.json"
    metrics = collect_efficiency_metrics(write=True, path=out)
    assert out.is_file()
    assert metrics["targets_invented"] is False
    assert metrics["scenario_suite"]["failed_count"] == 0
    assert metrics["cross_domain_smoke"]["ok"] is True
    assert metrics["quality_at_cost"]["fewer_tokens"] is True
                                                        
    repo_metrics = collect_efficiency_metrics(write=True, path=METRICS_PATH)
    assert METRICS_PATH.is_file()
    assert repo_metrics["scenario_suite"]["passed_count"] == 7
