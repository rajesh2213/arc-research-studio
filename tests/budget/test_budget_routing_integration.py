"""BG-01 + BG-02 + MP-03 together: a scripted research graph routed by role under a priced, constrained budget.

One workspace with two remote planner models (a primary and an explicit
fallback) and local models for the other roles, a user price table and a
model-call limit the run reaches. The graph runs against the workspace store;
the run stops with ``budget_exhausted``, nothing is called after the limit,
and the persisted events, reopened, show which model served each role, that
each call's reservation preceded it, the fallback and its cost, and no secret.
"""

from __future__ import annotations

import socket
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agents.research_graph import build_research_graph
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable
from config.workspace import init_workspace, validate_config
from credentials import Credential
from observability import MemoryEventSink, RunEventRecorder
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.workspace_store import STORE_DIRECTORY, open_workspace_store
from providers import ModelIdentity, ScriptedFailure, ScriptedModelProvider, ScriptedResponse, Usage
from providers.routing import ModelRouter, RoutedModel
from tests.agents.test_research_graph import _PLAN, _QUESTION, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tools.executor import ToolDependencies, ToolExecutor

_REFERENCE = "lora_2021_chunk_001"
_PLANTED = "fake-PLANTED-budget-routing-secret-5c2d"
_PRIMARY = ModelIdentity(provider="cloud", kind="scripted", model="planner-a", locality="remote", context_length=60_000)
_FALLBACK = ModelIdentity(provider="cloud", kind="scripted", model="planner-b", locality="remote", context_length=60_000)
_LOCAL = ModelIdentity(provider="lab", kind="scripted", model="local-7b", locality="local", context_length=60_000)
_LOCAL_BIG = ModelIdentity(provider="lab", kind="scripted", model="local-70b", locality="local", context_length=60_000)
_USAGE = Usage("reported", 400, 120, 520)


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def _config(*, provider_data: dict[str, Any] | None = None, **budgets: Any) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": {
                "cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.test/v1"},
                "lab": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"},
            },
            "routing": {
                "default": {"provider": "lab", "model": "local-7b"},
                "planner": {
                    "provider": "cloud",
                    "model": "planner-a",
                    "max_output_tokens": 512,
                    "fallbacks": [{"provider": "cloud", "model": "planner-b", "max_output_tokens": 512}],
                    "fallback_on": ["timeout"],
                },
                "synthesizer": {"provider": "lab", "model": "local-70b"},
            },
            "permissions": {
                "providers": ["cloud", "lab"],
                "provider_data": provider_data
                if provider_data is not None
                else {"cloud": ["research_question"], "lab": ["research_question", "retrieved_literature", "generated_artifacts"]},
                "capability_classes": ["literature"],
            },
            "budgets": {"max_spend_usd": 0.5, "max_model_calls": 5, "max_retries": 1, "max_capability_calls": 10, **budgets},
            "pricing": {
                "prices": {
                    "cloud": {
                        "planner-a": {"input_price": "3", "output_price": "15"},
                        "planner-b": {"input_price": "0.25", "output_price": "1.25"},
                    }
                }
            },
        }
    )


class _Literature:
    """A scripted literature registry; it counts executions of each tool."""

    def __init__(self, advance: Any = None) -> None:
        self.runs: list[str] = []
        self.advance = advance

    def _tool(self, name: str, argument: str) -> dict[str, Any]:
        def run(**arguments: Any) -> dict[str, Any]:
            self.runs.append(name)
            if self.advance is not None:
                self.advance()
            evidence = [{"paper_id": "lora_2021", "chunk_id": _REFERENCE, "text": "We propose low-rank adaptation."}]
            return {"ok": True, "found": True, "evidence": evidence, "error": None}

        schema = {"input_schema": {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]}}
        return {"function": run, "schema": schema}

    def executor(self, authorizer: Any, *, budget: Any = None, events: Any = None) -> ToolExecutor:
        dependencies = ToolDependencies(retrieval_facade=object(), graph_repository=object())
        return ToolExecutor(dependencies, registry=self.registry(), authorizer=authorizer, events=events, budget=budget)

    def registry(self) -> dict[str, dict[str, Any]]:
        return {
            "search_papers": self._tool("search_papers", "query"),
            "retrieve_evidence": self._tool("retrieve_evidence", "question"),
            "query_research_graph": self._tool("query_research_graph", "entity"),
        }


def _ok(value: Any) -> ScriptedResponse:
    return ScriptedResponse(value, usage=_USAGE)


def test_a_routed_priced_run_stops_at_its_budget_and_its_ledger_survives_reopen(tmp_path: Path) -> None:
    credential = Credential(_PLANTED)
    config = _config()
    workspace = init_workspace(tmp_path / "ws", config)
    run_id = "run-bg01mp03int1"
    store = open_workspace_store(workspace.root)
    recorder = store.events(run_id)
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    contract = RunBudget.from_config(config.budgets)
    prices = PriceTable.from_config(config)
    budget = BudgetManager(contract, prices=prices, events=recorder)
    tail = _research_tail(_REFERENCE)
    scripts = {
        _PRIMARY: [ScriptedFailure("timeout", f"upstream echoed {_PLANTED}")],
        _FALLBACK: [_ok(_PLAN)],
        _LOCAL_BIG: [_ok(_SYNTHESIS_WITH_AGREEMENT())],
        _LOCAL: [_ok(item) for item in tail],
    }
    providers = {
        identity: ScriptedModelProvider(entries, identity=identity, authorizer=authorizer, max_output_tokens=512 if identity.provider == "cloud" else None)
        for identity, entries in scripts.items()
    }
    router = ModelRouter(config, providers.values(), budget=budget, authorizer=authorizer, events=recorder)
    literature = _Literature()
    executor = literature.executor(authorizer, events=recorder, budget=budget)
    graph = build_research_graph(
        RoutedModel(router),
        executor,
        evidence_judgement=False,
        checkpoint_store=store.checkpoint_store(),
        run_id=run_id,
        persistence=store.persistence(),
        events=recorder,
        budget=budget,
        **contract.graph_options(),
    )
    result = graph.invoke({"question": _QUESTION})

    assert result["stop_reason"] == "budget_exhausted" and result["lifecycle"] == "limited"
    assert result["budget_exhaustion"]["resource"] == "model_calls"
    assert result["budget"]["confirmed"]["model_calls"] == 5 and result["budget"]["in_flight"] == 0
    assert result["budget"]["exhausted"]["code"] == "budget_exhausted"
    assert result["synthesis"] is not None and result["hypotheses"]
    assert result["research_stop_reason"] == "Critique failed" and result["error"] is None
                                                                                               
    assert providers[_PRIMARY].remaining == 0 and providers[_FALLBACK].remaining == 0
    assert providers[_LOCAL_BIG].remaining == 0
    assert providers[_LOCAL].remaining == len(tail) - 2, "nothing is called after the model-call limit"
    assert [call.status for call in providers[_LOCAL].calls][-1] == "failed"
    assert providers[_LOCAL].calls[-1].error_code == "budget_exhausted"
    assert budget.confirmed["retries"] == 1
                                                                                                       
    fallback_cost = (Decimal(400) * Decimal("0.25") + Decimal(120) * Decimal("1.25")) / Decimal(1_000_000)
    assert budget.confirmed["spend_usd"] > fallback_cost
    assert set(literature.runs) == {"search_papers", "retrieve_evidence", "query_research_graph"}
    recorder.require_persisted()
    root = store.root
    store.close()

    with open_workspace_store(root, create=False) as reopened:
        assert reopened.repository.get_run(run_id)["lifecycle"] == "limited"
        events = reopened.repository.list_events(run_id)
        model_calls = [event for event in events if event["event_type"] == "model_call"]
        served = [(event["payload"]["metadata"].get("role"), event["payload"]["metadata"]["model"], event["status"]) for event in model_calls]
        assert served == [
            ("planner", "planner-a", "failed"),
            ("planner", "planner-b", "succeeded"),
            ("synthesizer", "local-70b", "succeeded"),
            ("gap_detector", "local-7b", "succeeded"),
            ("hypothesis_generator", "local-7b", "succeeded"),
            ("critic", "local-7b", "failed"),
        ]
        assert model_calls[1]["payload"]["metadata"]["route_reason"] == "fallback:timeout"
        assert model_calls[1]["payload"]["metadata"]["failed_model"] == "cloud/planner-a"
        assert model_calls[-1]["payload"]["stop_reason"]["code"] == "budget_exhausted"
        assert model_calls[-1]["payload"]["stop_reason"]["category"] == "budget"
        assert model_calls[1]["payload"]["metadata"]["pricing_fingerprint"] == prices.fingerprint

        sequence_of = {event["payload"]["metadata"].get("reservation_id"): event["sequence"] for event in events if event["event_type"] == "budget" and event["status"] == "reserved"}
        for call in model_calls[:-1]:
            reservation = call["payload"]["metadata"]["reservation_id"]
            assert sequence_of[reservation] < call["sequence"], "each call's reservation is recorded before the call"
        routing = [(event["status"], event["payload"]["metadata"]["role"]) for event in events if event["event_type"] == "routing"]
        assert ("fallback", "planner") in routing
        exhausted = [event for event in events if event["event_type"] == "budget" and event["status"] == "exhausted"]
        assert len(exhausted) == 1 and exhausted[0]["payload"]["metadata"]["resource"] == "model_calls"
        terminal = [event for event in events if event["event_type"] == "terminal"]
        assert terminal[-1]["status"] == "limited"
        assert terminal[-1]["payload"]["stop_reason"]["code"] == "budget_exhausted"

        restored = BudgetManager.restore(contract, events, prices=prices)
        assert restored.exhausted is not None and restored.confirmed == budget.confirmed

    raw = b"".join(path.read_bytes() for path in (root / STORE_DIRECTORY).rglob("*") if path.is_file())
    assert _PLANTED.encode() not in raw
    del credential


@pytest.mark.parametrize(
    "budgets, primary_fails, code, resource, stopped_at",
    [
        ({"max_model_calls": 3}, False, "budget_exhausted", "model_calls", "hypothesize"),
        ({"max_spend_usd": 0.000001}, False, "budget_exhausted", "spend_usd", "plan"),
        ({"max_input_tokens": 50}, False, "budget_exhausted", "input_tokens", "plan"),
        ({"max_output_tokens": 600}, False, "budget_exhausted", "output_tokens", "synthesize"),
        ({"max_capability_calls": 1}, False, "budget_exhausted", "capability_calls", "gather"),
        ({"max_retries": 0}, True, "budget_exhausted", "retries", "plan"),
        ({"wall_clock_seconds": 3}, False, "deadline_exceeded", "wall_clock_seconds", "gather"),
    ],
)
def test_each_limit_stops_a_scripted_run_at_its_boundary_with_a_report(
    budgets: dict[str, Any], primary_fails: bool, code: str, resource: str, stopped_at: str
) -> None:
    config = _config(**{"max_model_calls": 20, "max_capability_calls": 20, **budgets})
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    sink = MemoryEventSink()
    recorder = RunEventRecorder(sink, "run-bg01limits01")
    now = [0.0]
    contract = RunBudget.from_config(config.budgets)
    budget = BudgetManager(contract, prices=PriceTable.from_config(config), events=recorder, clock=lambda: now[0])
    scripts = {
        _PRIMARY: [ScriptedFailure("timeout", "slow") if primary_fails else _ok(_PLAN)],
        _FALLBACK: [_ok(_PLAN)],
        _LOCAL_BIG: [_ok(_SYNTHESIS_WITH_AGREEMENT())],
        _LOCAL: [_ok(item) for item in _research_tail(_REFERENCE)],
    }
    providers = [
        ScriptedModelProvider(entries, identity=identity, authorizer=authorizer, max_output_tokens=512 if identity.provider == "cloud" else None)
        for identity, entries in scripts.items()
    ]
    router = ModelRouter(config, providers, budget=budget, authorizer=authorizer, events=recorder)
    literature = _Literature(advance=lambda: now.__setitem__(0, now[0] + 5.0))
    graph = build_research_graph(
        RoutedModel(router),
        literature.executor(authorizer, budget=budget, events=recorder),
        evidence_judgement=False,
        events=recorder,
        budget=budget,
        **contract.graph_options(),
    )
    result = graph.invoke({"question": _QUESTION})

    assert result["stop_reason"] == "budget_exhausted" and result["lifecycle"] == "limited"
    assert result["budget_exhaustion"]["code"] == code and result["budget_exhaustion"]["resource"] == resource
    assert result["decision_report"] and result["budget"]["exhausted"]["code"] == code
    assert budget.in_flight == 0 and all(value == 0 for value in budget.reserved.values())
    limits = contract.limits()
    assert all(budget.confirmed[name] <= limits[name] for name in limits), "no confirmed usage above a limit"
    stages = [(payload["stage"], payload["outcome"]) for _, payload in sink.events if payload["kind"] == "stage"]
    assert (stopped_at, "failed") in stages
    after = stages[stages.index((stopped_at, "failed")) + 1 :]
    assert {stage for stage, _ in after} == {"finish"}, "no stage runs after the budget stop"
    terminal = [payload for _, payload in sink.events if payload["kind"] == "terminal"]
    assert terminal[-1]["outcome"] == "limited" and terminal[-1]["stop_reason"]["category"] == "budget"


def test_the_permission_policy_stays_authoritative_inside_a_budgeted_routed_run(tmp_path: Path) -> None:
    config = _config(provider_data={"lab": ["research_question", "retrieved_literature", "generated_artifacts"]}, max_model_calls=20)
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config))
    primary = ScriptedModelProvider([_ok(_PLAN)], identity=_PRIMARY, authorizer=authorizer, max_output_tokens=512)
    fallback = ScriptedModelProvider([_ok(_PLAN)], identity=_FALLBACK, authorizer=authorizer, max_output_tokens=512)
    local = ScriptedModelProvider([_ok(_PLAN)], identity=_LOCAL, authorizer=authorizer)
    router = ModelRouter(config, [primary, fallback, local], budget=budget, authorizer=authorizer)
    literature = _Literature()
    executor = literature.executor(authorizer, budget=budget)
    graph = build_research_graph(RoutedModel(router), executor, evidence_judgement=False, budget=budget)
    result = graph.invoke({"question": _QUESTION})

    assert result.get("stop_reason") is None and result["lifecycle"] == "failed"
    assert primary.remaining == 1 and fallback.remaining == 1 and local.remaining == 1
    assert [call.error_code for call in primary.calls] == ["permission_denied"]
    assert literature.runs == []
    assert budget.confirmed["model_calls"] == 0 and budget.confirmed["spend_usd"] == 0
    assert budget.exhausted is None


def test_a_graph_refuses_a_model_or_executor_that_bypasses_its_budget() -> None:
    config = _config()
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config))
    router = ModelRouter(config, [ScriptedModelProvider([], identity=_LOCAL, authorizer=authorizer)], budget=budget, authorizer=authorizer)
    ungated_model = ScriptedModelProvider([], identity=_LOCAL, authorizer=authorizer)
    gated_executor = ToolExecutor(registry=_Literature().registry(), authorizer=authorizer, budget=budget)
    with pytest.raises(ValueError, match="model is not gated"):
        build_research_graph(ungated_model, gated_executor, budget=budget)
    with pytest.raises(ValueError, match="executor is not gated"):
        build_research_graph(RoutedModel(router), ToolExecutor(registry=_Literature().registry(), authorizer=authorizer), budget=budget)
