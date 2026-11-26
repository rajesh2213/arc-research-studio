"""BG-01: run-budget contract, reservation before every call, reconciliation and exhaustion."""

from __future__ import annotations

import random
import threading
import time
from decimal import Decimal
from typing import Any

import pytest

from agents.research_refinement import RefinementPolicy
from agents.research_schemas import ResearchPlan
from budget.errors import BudgetRefused
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable
from config.workspace import validate_config
from observability import MemoryEventSink, RunEventRecorder
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.errors import DatabaseWriteError
from providers import Completion, ModelIdentity, ModelProvider, ProviderError, ScriptedFailure, ScriptedModelProvider, ScriptedResponse, Usage
from tools.executor import ToolExecutor

_PLAN = ResearchPlan(subquestions=["q"], search_queries=["q"], required_evidence=["e"])
_LOCAL = ModelIdentity(provider="lab", kind="scripted", model="small", locality="local", context_length=50_000)
_REMOTE = ModelIdentity(provider="cloud", kind="scripted", model="model-a", locality="remote", context_length=50_000)
_INPUT = {"question": "q"}


def _contract(**overrides: Any) -> RunBudget:
    values: dict[str, Any] = {
        "max_spend_usd": Decimal("1"),
        "max_model_calls": 100,
        "max_input_tokens": 10_000_000,
        "max_output_tokens": 10_000_000,
        "max_capability_calls": 100,
        "max_retries": 5,
        "wall_clock_seconds": 3600,
        "max_concurrent_operations": 1,
    }
    values.update(overrides)
    return RunBudget(**values)


def _config(**pricing: Any) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": {
                "cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.test/v1"},
                "lab": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"},
            },
            "permissions": {
                "providers": ["cloud", "lab"],
                "provider_data": {"cloud": ["research_question"], "lab": ["research_question"]},
                "capability_classes": ["literature"],
            },
            "pricing": pricing or {"prices": {"cloud": {"model-a": {"input_price": "1", "output_price": "4"}}}},
        }
    )


def _authorizer(config: Any = None) -> PermissionAuthorizer:
    return PermissionAuthorizer(PermissionPolicy(config if config is not None else _config()))


def _recorded() -> tuple[MemoryEventSink, RunEventRecorder]:
    sink = MemoryEventSink()
    return sink, RunEventRecorder(sink, "run-bg01budget01")


def _budget_events(sink: MemoryEventSink) -> list[dict[str, Any]]:
    return [payload for _, payload in sink.events if payload["kind"] == "budget"]


def _local(entries: list[Any], manager: BudgetManager, *, max_output_tokens: int = 50, authorizer: Any = None) -> ScriptedModelProvider:
    return ScriptedModelProvider(entries, identity=_LOCAL, budget=manager, max_output_tokens=max_output_tokens, authorizer=authorizer or _authorizer())


def _ok(usage: Usage | None = None) -> ScriptedResponse:
    return ScriptedResponse(_PLAN, usage=usage or Usage("reported", 10, 5, 15))


def _call(provider: ModelProvider) -> Any:
    return provider.with_structured_output(ResearchPlan).invoke_with_metadata(dict(_INPUT))


class _CountingTools:
    """A registry whose tool counts its own executions."""

    def __init__(self) -> None:
        self.runs = 0

    def registry(self) -> dict[str, dict[str, Any]]:
        def search_papers(query: str) -> dict[str, Any]:
            self.runs += 1
            return {"ok": True, "found": False, "papers": []}

        schema = {"input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"], "additionalProperties": False}}
        return {"search_papers": {"function": search_papers, "schema": schema}}


                                                                                 


def test_the_contract_reads_workspace_budgets_with_decimal_money_and_iteration_limits() -> None:
    config = validate_config(
        {
            "schema_version": 1,
            "budgets": {
                "max_spend_usd": 0.1,
                "max_model_calls": 7,
                "max_concurrent_operations": 3,
                "refinement": {"max_rounds": 2, "max_tasks": 3},
                "method": {"max_candidates": 4, "max_revisions": 1, "max_depth": 1},
            },
        }
    )
    contract = RunBudget.from_config(config.budgets)
    assert contract.max_spend_usd == Decimal("0.1") and isinstance(contract.max_spend_usd, Decimal)
    assert contract.limits()["spend_usd"] + Decimal("0.2") == Decimal("0.3")
    assert contract.max_model_calls == 7 and contract.max_concurrent_operations == 3
    assert contract.graph_options() == {
        "max_refinement_rounds": 2,
        "max_refinement_tasks": 3,
        "max_task_attempts": 1,
        "max_refinement_planning_attempts": 1,
        "max_stalls": 1,
    }
    assert contract.method is not None and contract.method.max_candidates == 4
    record = contract.record()
    assert record["limits"]["spend_usd"] == "0.1" and record["refinement"]["max_rounds"] == 2
    for bad in ({"max_spend_usd": 0.5}, {"max_model_calls": -1}, {"wall_clock_seconds": 0}, {"max_concurrent_operations": 0}, {"refinement": {}}):
        with pytest.raises((ValueError, TypeError)):
            _contract(**bad)


                                                                                                   


@pytest.mark.parametrize(
    "limit, resource, allowed",
    [
        ({"max_model_calls": 2}, "model_calls", 2),
        ({"max_output_tokens": 120}, "output_tokens", 2),
        ({"max_spend_usd": Decimal("0.0025")}, "spend_usd", 2),
    ],
)
def test_each_model_limit_refuses_the_next_call_at_the_boundary(limit: dict[str, Any], resource: str, allowed: int) -> None:
    prices = PriceTable.from_config(_config())
                                                                                                       
    usage = Usage.unavailable() if resource == "spend_usd" else Usage("reported", 100, 50, 150)

    def build(manager: BudgetManager) -> ScriptedModelProvider:
        entries = [_ok(usage) for _ in range(allowed + 1)]
        return ScriptedModelProvider(entries, identity=_REMOTE, budget=manager, max_output_tokens=50, authorizer=_authorizer())

    if resource == "spend_usd":
        probe = BudgetManager(_contract(), prices=prices)
        per_call = probe.admit_model_call(build(probe), ResearchPlan, dict(_INPUT)).amounts["spend_usd"]
        limit = {"max_spend_usd": per_call * 2 + per_call / 2}
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(**limit), prices=prices, events=recorder)
    provider = build(manager)
    for _ in range(allowed):
        _call(provider)
    with pytest.raises(ProviderError) as caught:
        _call(provider)
    assert caught.value.code == "budget_exhausted"
    assert caught.value.budget["resource"] == resource
    assert len(provider.consumed) == allowed and provider.remaining == 1
    assert manager.exhausted is not None and manager.exhausted["resource"] == resource
    outcomes = [payload["outcome"] for payload in _budget_events(sink)]
    assert outcomes[-2:] == ["denied", "exhausted"]
    assert _budget_events(sink)[-1]["stop_reason"]["code"] == "budget_exhausted"


def test_input_tokens_are_reserved_from_the_request_size_before_the_call() -> None:
    probe = BudgetManager(_contract())
    provider = _local([_ok()], probe)
    bound = probe.admit_model_call(provider, ResearchPlan, dict(_INPUT)).estimate.input_tokens
    manager = BudgetManager(_contract(max_input_tokens=bound * 2))
    provider = _local([_ok(Usage("reported", bound, 1, None)) for _ in range(3)], manager)
    _call(provider)
    _call(provider)
    with pytest.raises(ProviderError) as caught:
        _call(provider)
    assert caught.value.budget["resource"] == "input_tokens"
    assert caught.value.budget["requested"] == bound and caught.value.budget["consumed"] == bound * 2
    assert len(provider.consumed) == 2


def test_capability_calls_are_limited_and_a_refused_tool_never_runs() -> None:
    tools = _CountingTools()
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(max_capability_calls=2), events=recorder)
    executor = ToolExecutor(registry=tools.registry(), authorizer=_authorizer(), budget=manager, events=recorder)
    assert executor.execute("search_papers", {"query": "a"})["ok"] is True
    assert executor.execute("search_papers", {"query": "b"})["ok"] is True
    refused = executor.execute("search_papers", {"query": "c"})
    assert refused["ok"] is False and refused["budget"]["resource"] == "capability_calls"
    assert tools.runs == 2
    assert executor.execute("search_papers", {"query": "d"})["ok"] is False and tools.runs == 2
    tool_events = [payload for _, payload in sink.events if payload["kind"] == "tool_call"]
    assert [payload["outcome"] for payload in tool_events] == ["succeeded", "succeeded", "failed", "failed"]
    assert tool_events[2]["stop_reason"] == {"code": "budget_exhausted", "category": "budget", "details": {}}


def test_a_failing_tool_is_still_charged_once() -> None:
    def broken(query: str) -> Any:
        raise RuntimeError("tool defect")

    schema = {"input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}
    manager = BudgetManager(_contract())
    executor = ToolExecutor(registry={"search_papers": {"function": broken, "schema": schema}}, budget=manager)
    assert executor.execute("search_papers", {"query": "x"})["ok"] is False
    assert executor.execute("search_papers", {"wrong": 1})["ok"] is False
    assert manager.confirmed["capability_calls"] == 1 and manager.in_flight == 0


def test_retries_are_budgeted_and_exhausting_them_stops_the_run() -> None:
    from providers.base import CallContext

    manager = BudgetManager(_contract(max_retries=1))
    provider = _local([_ok(), _ok(), _ok()], manager)
    provider.generate(ResearchPlan, dict(_INPUT), context=CallContext(role="planner", attempt=1))
    provider.generate(ResearchPlan, dict(_INPUT), context=CallContext(role="planner", attempt=2, reason="fallback:timeout"))
    with pytest.raises(ProviderError) as caught:
        provider.generate(ResearchPlan, dict(_INPUT), context=CallContext(role="planner", attempt=2, reason="fallback:timeout"))
    assert caught.value.budget["resource"] == "retries"
    assert manager.confirmed["retries"] == 1 and len(provider.consumed) == 2
    with pytest.raises(ProviderError) as after:
        provider.generate(ResearchPlan, dict(_INPUT), context=CallContext(role="planner", attempt=1))
    assert after.value.code == "budget_exhausted" and len(provider.consumed) == 2


def test_the_deadline_is_a_typed_terminal_outcome() -> None:
    now = [100.0]
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(wall_clock_seconds=10), events=recorder, clock=lambda: now[0])
    provider = _local([_ok(), _ok()], manager)
    _call(provider)
    now[0] += 10.0
    with pytest.raises(ProviderError) as caught:
        _call(provider)
    assert caught.value.code == "deadline_exceeded" and caught.value.budget["resource"] == "wall_clock_seconds"
    assert len(provider.consumed) == 1
    with pytest.raises(BudgetRefused) as boundary:
        manager.check_deadline(stage="synthesize")
    assert boundary.value.code == "deadline_exceeded" and boundary.value.terminal
    assert manager.exhausted["code"] == "deadline_exceeded"
    assert [payload["stop_reason"]["code"] for payload in _budget_events(sink) if payload["outcome"] == "exhausted"] == ["deadline_exceeded"]


def test_concurrency_is_a_real_bound_with_a_typed_non_terminal_refusal() -> None:
    manager = BudgetManager(_contract(max_concurrent_operations=1))
    held = manager.admit_capability_call("search_papers")
    with pytest.raises(BudgetRefused) as caught:
        manager.admit_capability_call("search_papers")
    assert caught.value.code == "concurrency_limit" and not caught.value.terminal
    assert manager.exhausted is None
    held.settle()
    manager.admit_capability_call("search_papers").settle()
    assert manager.confirmed["capability_calls"] == 2

    waiting = BudgetManager(_contract(max_concurrent_operations=1), concurrency_wait_seconds=5.0)
    first = waiting.admit_capability_call("search_papers")
    released = threading.Timer(0.05, first.settle)
    released.start()
    waiting.admit_capability_call("search_papers").settle()
    released.join()
    assert waiting.confirmed["capability_calls"] == 2


                                                                                                    


def test_a_permission_denial_reaches_neither_the_budget_nor_the_provider() -> None:
    config = validate_config(
        {
            "schema_version": 1,
            "providers": {"lab": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"}},
            "permissions": {"providers": ["lab"]},
        }
    )
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(), events=recorder)
    provider = _local([_ok()], manager, authorizer=_authorizer(config))
    with pytest.raises(ProviderError) as caught:
        _call(provider)
    assert caught.value.code == "permission_denied"
    assert provider.remaining == 1 and provider.consumed == []
    assert _budget_events(sink) == [] and manager.confirmed == manager.reserved


def test_a_budget_allowance_never_authorises_a_call() -> None:
    manager = BudgetManager(_contract())
    provider = ScriptedModelProvider([_ok()], identity=_LOCAL, budget=manager, max_output_tokens=50)
    provider.requires_authorization = True
    with pytest.raises(ProviderError) as caught:
        _call(provider)
    assert caught.value.code == "permission_denied" and provider.consumed == []


def test_an_exhausted_budget_refuses_every_later_model_and_tool_call() -> None:
    tools = _CountingTools()
    manager = BudgetManager(_contract(max_model_calls=1))
    provider = _local([_ok(), _ok()], manager)
    executor = ToolExecutor(registry=tools.registry(), budget=manager)
    _call(provider)
    with pytest.raises(ProviderError):
        _call(provider)
    assert executor.execute("search_papers", {"query": "x"})["budget"]["code"] == "budget_exhausted"
    assert tools.runs == 0 and len(provider.consumed) == 1


def test_an_unrecordable_reservation_is_withdrawn_and_nothing_runs() -> None:
    class FailingSink:
        def write(self, run_id: str, event: Any) -> None:
            raise DatabaseWriteError("Database write failed")

    manager = BudgetManager(_contract(), events=RunEventRecorder(FailingSink(), "run-bg01budget02"))
    provider = _local([_ok()], manager)
    with pytest.raises(ProviderError) as caught:
        _call(provider)
    assert caught.value.code == "ledger_unavailable"
    assert provider.consumed == [] and manager.in_flight == 0 and manager.reserved["model_calls"] == 0


                                                                                       


def test_failed_calls_charge_reported_usage_or_the_whole_reservation() -> None:
    manager = BudgetManager(_contract())
    provider = _local(
        [
            ScriptedFailure("server_error"),
            ScriptedFailure("timeout", usage=Usage("reported", 11, 3, 14)),
            ScriptedResponse("not json"),
            RuntimeError("defect"),
        ],
        manager,
    )
    bounds = []
    for _ in range(4):
        with pytest.raises(Exception):
            _call(provider)
        bounds.append(provider.calls[-1].budget)
    assert [item["usage_charged"] for item in bounds] == ["reservation", "reported", "reservation", "reservation"]
    reserved_input = bounds[0]["input_tokens_bound"]
    assert manager.confirmed["model_calls"] == 4
    assert manager.confirmed["input_tokens"] == reserved_input * 3 + 11
    assert manager.confirmed["output_tokens"] == 50 * 3 + 3
    assert manager.in_flight == 0 and all(value == 0 for value in manager.reserved.values())


def test_failures_before_dispatch_release_the_reservation() -> None:
    manager = BudgetManager(_contract())
    provider = _local([ScriptedFailure("credential_unavailable"), ScriptedFailure("invalid_input")], manager)
    for _ in range(2):
        with pytest.raises(ProviderError):
            _call(provider)
    assert all(value == 0 for value in manager.confirmed.values())
    assert [call.budget["usage_charged"] for call in provider.calls] == ["not_dispatched", "not_dispatched"]


def test_settling_twice_and_propagated_errors_never_double_charge() -> None:
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(), events=recorder)
    reservation = manager.admit_capability_call("search_papers")
    first = reservation.settle(error_code="execution_failed")
    assert reservation.settle() == first
    assert manager.confirmed["capability_calls"] == 1

    provider = _local([ScriptedFailure("server_error")], manager)

    class Layer:
        def run(self) -> None:
            try:
                _call(provider)
            except ProviderError as exc:
                raise RuntimeError("wrapped") from exc

    with pytest.raises(RuntimeError):
        Layer().run()
    assert manager.confirmed["model_calls"] == 1
    outcomes = [payload["outcome"] for payload in _budget_events(sink)]
    assert outcomes == ["reserved", "reconciled", "reserved", "reconciled"]
    ids = [payload["metadata"]["reservation_id"] for payload in _budget_events(sink)]
    assert ids[0] == ids[1] != ids[2] == ids[3]


def test_an_overrun_is_charged_as_reported_recorded_and_stops_further_calls(caplog: pytest.LogCaptureFixture) -> None:
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(max_output_tokens=60), events=recorder)
    provider = _local([_ok(Usage("reported", 5, 70, None)), _ok()], manager)
    with caplog.at_level("WARNING"):
        _call(provider)
    assert "more usage than its reservation" in caplog.text
    assert manager.confirmed["output_tokens"] == 70 and manager.overruns == 1
    assert manager.exhausted is not None and manager.exhausted["reason"] == "usage_overrun"
    assert manager.summary()["spend_cap_guaranteed"] is False
    with pytest.raises(ProviderError):
        _call(provider)
    reconciled = [payload for payload in _budget_events(sink) if payload["outcome"] == "reconciled"][0]
    assert reconciled["metadata"]["overrun"] == ["output_tokens"]


                                                                                                


class _SlowProvider(ModelProvider):
    """A local provider that holds each call open briefly and tracks how many run at once."""

    def __init__(self, manager: BudgetManager, usage: Usage) -> None:
        super().__init__(_REMOTE, budget=manager, authorizer=_authorizer())
        self.usage = usage
        self.active = 0
        self.peak = 0
        self.completed = 0
        self._lock = threading.Lock()

    @property
    def output_token_limit(self) -> int | None:
        return 40

    def _complete(self, schema: Any, value: Any) -> Completion:
        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.01)
        with self._lock:
            self.active -= 1
            self.completed += 1
        return Completion(content=_PLAN, usage=self.usage)


@pytest.mark.parametrize("usage", [Usage("reported", 30, 20, 50), Usage.unavailable()])
def test_concurrent_callers_never_exceed_the_cap_or_the_concurrency_bound(usage: Usage) -> None:
    probe = BudgetManager(_contract(), prices=PriceTable.from_config(_config()))
    per_call = probe.admit_model_call(_SlowProvider(probe, usage), ResearchPlan, dict(_INPUT)).amounts["spend_usd"]
    cap = per_call * 7 + per_call / 3
    manager = BudgetManager(
        _contract(max_spend_usd=cap, max_concurrent_operations=3),
        prices=PriceTable.from_config(_config()),
        concurrency_wait_seconds=10.0,
    )
    provider = _SlowProvider(manager, usage)
    observed: list[Decimal] = []
    outcomes: list[str] = []
    lock = threading.Lock()

    def worker() -> None:
        try:
            _call(provider)
            outcome = "ok"
        except ProviderError as exc:
            outcome = exc.code
        with lock:
            outcomes.append(outcome)
            observed.append(manager.confirmed["spend_usd"] + manager.reserved["spend_usd"])

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes.count("ok") == provider.completed == int(manager.confirmed["model_calls"])
    assert set(outcomes) <= {"ok", "budget_exhausted"}
    assert provider.peak <= 3
    assert max(observed) <= cap and manager.confirmed["spend_usd"] <= cap
    assert manager.in_flight == 0 and all(value == 0 for value in manager.reserved.values())
    if usage.status == "unavailable":
                                                                                                
        assert provider.completed == 7 and "budget_exhausted" in outcomes


def test_spend_never_exceeds_the_cap_across_seeded_scripted_scenarios() -> None:
    rng = random.Random(20261028)
    table = PriceTable.from_config(_config())
    for scenario in range(40):
        cap = Decimal(rng.randint(1, 4000)) / Decimal(1_000_000)
        manager = BudgetManager(_contract(max_spend_usd=cap, max_model_calls=1000), prices=table)
        entries: list[Any] = []
        for _ in range(60):
            pick = rng.random()
            if pick < 0.4:
                entries.append(_ok(Usage("reported", rng.randint(0, 200), rng.randint(0, 40), None)))
            elif pick < 0.6:
                entries.append(_ok(Usage.unavailable()))
            elif pick < 0.75:
                entries.append(ScriptedFailure(rng.choice(["timeout", "server_error", "rate_limited"])))
            elif pick < 0.85:
                entries.append(ScriptedResponse("{}"))
            else:
                entries.append(ScriptedFailure("malformed_response", usage=Usage("reported", rng.randint(0, 50), rng.randint(0, 40), None)))
        provider = ScriptedModelProvider(entries, identity=_REMOTE, budget=manager, max_output_tokens=40, authorizer=_authorizer())
        while True:
            try:
                _call(provider)
            except ProviderError as exc:
                if exc.code == "budget_exhausted":
                    break
            assert manager.confirmed["spend_usd"] + manager.reserved["spend_usd"] <= cap, scenario
            if provider.remaining == 0:
                break
        assert manager.confirmed["spend_usd"] <= cap, scenario
        assert manager.overruns == 0


                                                                                 


def _as_listed(sink: MemoryEventSink) -> list[dict[str, Any]]:
    return [{"event_type": payload["kind"], "status": payload["outcome"], "payload": payload} for _, payload in sink.events]


def test_restore_keeps_confirmed_usage_and_an_exhausted_budget() -> None:
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(max_model_calls=2), events=recorder)
    provider = _local([_ok(), _ok(), _ok()], manager)
    _call(provider)
    _call(provider)
    with pytest.raises(ProviderError):
        _call(provider)
    restored = BudgetManager.restore(_contract(max_model_calls=2), _as_listed(sink))
    assert restored.confirmed == manager.confirmed
    assert restored.exhausted is not None and restored.exhausted["resource"] == "model_calls"
    again = _local([_ok()], restored)
    with pytest.raises(ProviderError) as caught:
        _call(again)
    assert caught.value.code == "budget_exhausted" and again.consumed == []


def test_restore_charges_reservations_that_were_never_reconciled() -> None:
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(max_model_calls=3), events=recorder)
    provider = _local([_ok()], manager)
    _call(provider)
    crashed = manager.admit_model_call(provider, ResearchPlan, dict(_INPUT))
    assert not crashed.settled
    restored = BudgetManager.restore(_contract(max_model_calls=3), _as_listed(sink))
    assert restored.confirmed["model_calls"] == 2
    assert restored.confirmed["output_tokens"] == 5 + 50
    assert restored.recovered_open == 1 and restored.summary()["recovered_open_reservations"] == 1
    tight = BudgetManager.restore(_contract(max_model_calls=1), _as_listed(sink))
    assert tight.exhausted is not None and tight.exhausted["reason"] == "recovered_usage"


def test_restore_resumes_elapsed_time_toward_the_deadline() -> None:
    now = [0.0]
    sink, recorder = _recorded()
    manager = BudgetManager(_contract(wall_clock_seconds=10), events=recorder, clock=lambda: now[0])
    provider = _local([_ok()], manager)
    now[0] = 9.5
    _call(provider)
    restored = BudgetManager.restore(_contract(wall_clock_seconds=10), _as_listed(sink), clock=lambda: 1000.0)
    assert restored.elapsed() >= 9.5
    later = [1000.0]
    restored._clock = lambda: later[0]
    later[0] = 1000.6
    with pytest.raises(BudgetRefused) as caught:
        restored.check_deadline()
    assert caught.value.code == "deadline_exceeded"


def test_refinement_policy_and_method_budget_come_from_the_same_contract() -> None:
    contract = _contract(refinement=RefinementPolicy(max_rounds=3, max_tasks=1))
    assert contract.graph_options()["max_refinement_rounds"] == 3
    assert contract.graph_options()["max_refinement_tasks"] == 1
