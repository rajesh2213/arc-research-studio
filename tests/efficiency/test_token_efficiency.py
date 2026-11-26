""" — context assembler, cost modes, Scenario 7."""

from __future__ import annotations

from efficiency.adaptive_stop import evaluate_adaptive_stop
from efficiency.benchmarks import build_benchmark_stub
from efficiency.context_assembler import assemble_context
from efficiency.cost_policy import coverage_rank, resolve_cost_mode_policy
from efficiency.scenario7 import compare_cost_modes
from efficiency.task_classes import classify_operation
from efficiency.token_accounting import build_token_stage_table


def test_context_assembler_never_dumps_history() -> None:
    assembled = assemble_context(
        question="Compare LoRA and QLoRA",
        objective="Adapter efficiency",
        stage="gather",
        evidence=[
            {"evidence_id": "span-1", "digest": "abc", "summary": "LoRA paper abstract"},
            {"evidence_id": "span-2", "digest": "def", "summary": "QLoRA notes"},
        ],
        summaries=["Adapters reduce trainable params"],
        cost_mode="economical",
        history=["huge prior turn " * 500, {"dump": "everything"}],
        max_evidence_refs=1,
    )
    payload = assembled.as_prompt_payload()
    assert payload["context_policy"]["omitted_full_history"] is True
    assert assembled.truncated is True
    assert len(assembled.evidence_refs) == 1
    blob = str(payload)
    assert "huge prior turn" not in blob


def test_task_class_prefers_tools_for_search() -> None:
    assert classify_operation("search_papers") == "tool_only"
    assert classify_operation("run_registered_computation") == "no_llm"
    assert classify_operation(None, schema_name="Hypothesis") == "strong"


def test_cost_mode_policies_differ() -> None:
    eco = resolve_cost_mode_policy("economical")
    high = resolve_cost_mode_policy("high_rigor")
    assert eco.max_gather_queries < high.max_gather_queries
    assert eco.max_candidates < high.max_candidates
    assert eco.max_refinement_rounds < high.max_refinement_rounds
    assert coverage_rank(eco.coverage_label) < coverage_rank(high.coverage_label)
    assert eco.require_coverage_disclosure is True
    assert "lower" in eco.coverage_disclosure.lower() or "fewer" in eco.coverage_disclosure.lower()


def test_adaptive_stop_explains_query_cap() -> None:
    decision = evaluate_adaptive_stop(
        cost_mode="economical",
        rounds_done=1,
        max_rounds=3,
        queries_run=2,
        max_gather_queries=2,
        new_evidence_count=0,
        unresolved_required=0,
    )
    assert decision.stop is True
    assert decision.reason == "query_cap_reached"


def test_scenario7_harness_passes_on_fixtures() -> None:
    result = compare_cost_modes()
    assert result["passed"] is True
    assert result["fewer_tokens"] is True
    assert result["lower_labelled_coverage"] is True
    assert result["rigor_equivalence_claimed"] is False
    assert "not cite" in result["disclaimer"].lower() or "do not cite" in result["disclaimer"].lower()


def test_token_stage_table_and_benchmark_stubs() -> None:
    events = [
        {
            "event_type": "token_burn",
            "payload": {"stage": "gather", "metadata": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4}},
        },
        {
            "event_type": "model_call",
            "payload": {"stage": "synthesize", "metadata": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}},
        },
    ]
    table = build_token_stage_table(events)
    assert table.total_tokens == 11
    stub = build_benchmark_stub(events, table)
    assert stub.placeholders["cache_hit_rate"] == "not_instrumented"
    assert "" in stub.disclaimer or "440" in stub.disclaimer


def test_economical_router_policy_blocks_strong_escalation() -> None:
    policy = resolve_cost_mode_policy("economical").record()
    assert policy["prefer_cheap_models"] is True
    assert policy["allow_strong_reasoner"] is False
    assert classify_operation("search_papers") == "tool_only"
