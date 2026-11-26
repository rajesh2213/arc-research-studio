"""RT-02: one workspace composes the existing runtime, and a resumed run keeps its budget.

Scripted providers, temporary workspaces and local fakes only. Nothing here opens
a network connection or executes an experiment.
"""

from __future__ import annotations

import io
import logging
import socket
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agents.research_checkpoint import resume_research
from agents.research_intake import ResearchProblem
from agents.research_schemas import ResearchPlan
from budget.errors import BudgetRefused
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable
from config.workspace import PricingConfig, init_workspace, validate_config
from credentials import Credential, InMemoryCredentialStore
from credentials.errors import CredentialNotFound
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.errors import LifecycleError, RecordNotFound
from persistence.workspace_store import STORE_DIRECTORY
from providers import ModelIdentity, ScriptedFailure, ScriptedModelProvider, ScriptedResponse, Usage
from providers.base import CallContext
from runtime import RuntimeCompositionError, compose_runtime
from tests.agents.test_research_checkpoint import _Spy, _checkpoint, _plan, _state
from tests.agents.test_research_graph import _PLAN, _QUESTION, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT
from tests.capabilities.test_capability_manifest import _literature
from tools.executor import ToolDependencies, ToolExecutor

_REFERENCE = "lora_2021_chunk_001"
_SECRET = "fake-PLANTED-runtime-secret-5c2d"
_DATA = ["research_question", "retrieved_literature", "generated_artifacts"]


@pytest.fixture(autouse=True)
def _no_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


class _Literature:
    def __init__(self) -> None:
        self.runs: list[str] = []

    def registry(self) -> dict[str, dict[str, Any]]:
        def tool(name: str, argument: str) -> dict[str, Any]:
            def run(**_arguments: Any) -> dict[str, Any]:
                self.runs.append(name)
                evidence = [{"paper_id": "lora_2021", "chunk_id": _REFERENCE, "text": "We propose low-rank adaptation."}]
                return {"ok": True, "found": True, "evidence": evidence, "error": None}

            schema = {"input_schema": {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]}}
            return {"function": run, "schema": schema}

        return {
            "search_papers": tool("search_papers", "query"),
            "retrieve_evidence": tool("retrieve_evidence", "question"),
            "query_research_graph": tool("query_research_graph", "entity"),
        }


class _ResolvingStore:
    """A credential store whose resolve counts, and can fail, without ever being read at construction."""

    backend = "memory"

    def __init__(self, *, fail: bool) -> None:
        self.fail = fail
        self.resolves = 0

    def contains(self, reference: str) -> bool:
        return reference == "lab-key"

    def get(self, reference: str) -> Credential:
        self.resolves += 1
        if self.fail:
            raise CredentialNotFound("the reference is not stored", reference=reference)
        return Credential(_SECRET)


def _config(*, provider_data: list[str] | None = None, providers: dict[str, Any] | None = None, routing: dict[str, Any] | None = None, pricing: dict[str, Any] | None = None, **budgets: Any) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": providers
            if providers is not None
            else {"lab": {"kind": "scripted", "locality": "local"}},
            "routing": routing
            if routing is not None
            else {"default": {"provider": "lab", "model": "local-7b", "context_length": 131072, "max_output_tokens": 512}},
            "permissions": {
                "providers": list((providers or {"lab": {}}).keys()),
                "provider_data": {
                    name: list(provider_data if provider_data is not None else _DATA) for name in (providers or {"lab": {}})
                },
                "capability_classes": ["literature"],
            },
            "budgets": {
                "max_spend_usd": 1,
                "max_model_calls": 20,
                "max_input_tokens": 500_000,
                "max_output_tokens": 20_000,
                "max_capability_calls": 40,
                "max_retries": 2,
                "wall_clock_seconds": 3600,
                **budgets,
            },
            "capabilities": {"enabled": ["literature_review"]},
            "corpus": {"catalog": "corpus/catalog.json"},
            **({"pricing": pricing} if pricing is not None else {}),
        }
    )


def _answers() -> list[Any]:
    return [ScriptedResponse(item, usage=Usage("reported", 40, 20, 60)) for item in (_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail(_REFERENCE))]


def _compose(tmp_path: Path, config: Any, scripts: dict[tuple[str, str], list[Any]] | None, **kwargs: Any) -> tuple[Any, _Literature]:
    literature = _Literature()
    root = tmp_path / "ws"
    root.parent.mkdir(parents=True, exist_ok=True)
    workspace = init_workspace(root, config)
    runtime = compose_runtime(
        workspace,
        scripts=scripts,
        tool_registry=literature.registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        evidence_judgement=False,
        **kwargs,
    )
    return runtime, literature


def _approval(runtime: Any, run_id: str, checkpoint_id: str) -> dict[str, Any]:
    approval = runtime.store.repository.load_checkpoint(run_id, checkpoint_id)["approval"]
    return {
        "action_id": approval["action_id"],
        "action_type": approval["action_type"],
        "decision": "approved",
        "decision_id": "decision-rt02resume",
    }


def _contract(**overrides: Any) -> RunBudget:
    values = dict(
        max_spend_usd=Decimal("1"),
        max_model_calls=10,
        max_input_tokens=1000,
        max_output_tokens=1000,
        max_capability_calls=10,
        max_retries=2,
        wall_clock_seconds=60,
    )
    values.update(overrides)
    return RunBudget(**values)


def _retrieve_checkpoint() -> Any:
    plan = _plan(**{"step-retrieve": {"status": "ready", "attempts": 0, "dependencies": []}})
    return _checkpoint(state=_state(plan, stop_reason="interrupted"))


                                                                                    


def test_a_scripted_workspace_reaches_a_report_on_one_shared_budget(tmp_path: Path) -> None:
    runtime, literature = _compose(tmp_path, _config(), {("lab", "local-7b"): _answers()}, require_approval=False)
    prepared = runtime.prepare_run(run_id="run-rt02compose01")
    provider = prepared.providers[("lab", "local-7b")]
    seen: dict[str, bool] = {}
    original = provider._complete

    def probe(schema: Any, value: Any) -> Any:
        if not seen:
            stored = runtime.store.repository.get_run(prepared.run_id)
            assert stored["lifecycle"] == "running"
            reserved = [
                event
                for event in runtime.store.repository.list_events(prepared.run_id)
                if event["event_type"] == "budget" and event["status"] == "reserved"
            ]
            assert reserved, "the reservation is durable before the provider runs"
            seen["before_dispatch"] = True
        return original(schema, value)

    provider._complete = probe
    result = prepared.submit({"question": _QUESTION})

    assert seen.get("before_dispatch") is True
    assert result["status"] == "investigated"
    assert result["run"]["lifecycle"] == "completed"
    assert result["artifacts"]["decision_report"]
    assert result["experiment_executed"] is False
    assert prepared.budget is prepared.model.budget is prepared.entry.budget
    assert prepared.executor is not None and prepared.executor.budget is prepared.budget
    assert provider.budget is prepared.budget
    assert prepared.events.run_id == prepared.run_id
    assert prepared.entry.permissions is runtime.authorizer
    assert provider.authorizer is runtime.authorizer
    assert prepared.executor.authorizer is runtime.authorizer
    assert set(literature.runs) == {"search_papers", "retrieve_evidence", "query_research_graph"}
    runtime.close()


def test_a_missing_script_or_context_window_fails_without_a_substitute(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "missing", _config())
    with pytest.raises(RuntimeCompositionError, match="local-7b") as missing:
        compose_runtime(workspace, scripts={}, tool_registry=_Literature().registry())
    assert "gpt" not in str(missing.value).lower()

    bare = _config().model_dump(mode="json")
    bare["routing"]["default"].pop("context_length")
    with pytest.raises(RuntimeCompositionError, match="context_length") as window:
        compose_runtime(init_workspace(tmp_path / "window", validate_config(bare)), scripts={("lab", "local-7b"): []}, tool_registry=_Literature().registry())
    assert window.value.field == "routing.default.context_length"

    with pytest.raises(RuntimeCompositionError, match="does not match a configured route"):
        compose_runtime(
            workspace,
            scripts={("lab", "other-model"): []},
            tool_registry=_Literature().registry(),
        )


def test_manifest_checks_do_not_import_or_grant_the_capability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    imported: list[str] = []
    import importlib

    real = importlib.import_module

    def guard(name: str, package: str | None = None) -> Any:
        imported.append(name)
        if name == "arc-probe-not-installed":
            raise AssertionError("manifest validation imported a capability")
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", guard)
    document = _literature()
    document["execution"] = {"execution_class": "in_process_registered", "side_effects": ["reads_workspace_datasets"]}
    document["dependencies"] = [
        *document["dependencies"],
        {"kind": "dataset", "name": "./data//inputs.csv", "version": None},
        {"kind": "python_package", "name": "arc-probe-not-installed", "version": None},
    ]
    runtime, _literature_tools = _compose(
        tmp_path,
        _config(),
        {("lab", "local-7b"): []},
        manifests=[document],
        require_approval=False,
    )
    try:
        assert "arc-probe-not-installed" not in sys.modules
        assert "arc-probe-not-installed" not in imported
        manifest = runtime.manifests[0]
        decisions = runtime.manifest_decisions[0]
        dataset = next(item for item in decisions if item.action == "dataset_read")
        assert dataset.allowed is False and dataset.reason == "no_grant"
        assert dataset.target == "data/inputs.csv"
        assert "data/inputs.csv" not in runtime.policy.record()["scopes"]["workspace"]["datasets"]
        assert not (runtime.workspace.root / "data" / "inputs.csv").exists()
        assert manifest.id == "literature_review"
    finally:
        runtime.close()


def test_an_entry_point_rejects_a_different_budget() -> None:
    authorizer = PermissionAuthorizer(PermissionPolicy(_config()))
    budget = BudgetManager(_contract())
    other = BudgetManager(_contract())
    provider = ScriptedModelProvider([], authorizer=authorizer, budget=budget)
    executor = ToolExecutor(registry=_Literature().registry(), authorizer=authorizer, budget=other)
    with pytest.raises(ValueError, match="tool executor is not gated"):
        from agents.research_intake import ResearchEntryPoint

        ResearchEntryPoint(adapter=provider, executor=executor, permissions=authorizer, budget=budget)


                                                                                                 


def test_permission_denial_reserves_nothing_and_budget_denial_does_not_resolve_a_credential(tmp_path: Path) -> None:
    denied, literature = _compose(
        tmp_path / "denied",
        _config(provider_data=["research_question"]),
        {("lab", "local-7b"): _answers()},
        require_approval=False,
    )
    prepared = denied.prepare_run(run_id="run-rt02denied01")
    refused = prepared.submit({"question": _QUESTION})
    assert refused["status"] == "refused"
    assert prepared.providers[("lab", "local-7b")].calls == []
    assert literature.runs == []
    with pytest.raises(RecordNotFound):
        denied.store.repository.get_run(prepared.run_id)
    with pytest.raises(RecordNotFound):
        denied.store.repository.list_events(prepared.run_id)
    denied.close()

    cloud = {
        "cloud": {
            "kind": "openai_compatible",
            "locality": "remote",
            "base_url": "https://api.example.test/v1",
            "credential": "lab-key",
        }
    }
    route = {"default": {"provider": "cloud", "model": "gpt-test", "context_length": 8000, "max_output_tokens": 32}}
    prices = {"prices": {"cloud": {"gpt-test": {"input_price": "1", "output_price": "2"}}}}
    store = _ResolvingStore(fail=False)
    runtime, _tools = _compose(
        tmp_path / "budget",
        _config(providers=cloud, routing=route, pricing=prices, max_model_calls=0),
        None,
        require_approval=False,
        credential_store=store,
    )
    prepared = runtime.prepare_run(run_id="run-rt02budget01")
    result = prepared.submit({"question": _QUESTION})
    assert store.resolves == 0
    assert prepared.budget.confirmed["model_calls"] == 0
    assert prepared.budget.exhausted is not None
    reserved = [event for event in runtime.store.repository.list_events(prepared.run_id) if event["status"] == "reserved"]
    assert reserved == []
    assert result["run"]["stop_reason"] == "budget_exhausted"
    assert result["run"]["lifecycle"] == "limited"
    runtime.close()


def test_a_credential_failure_releases_its_reservation_and_unknown_usage_keeps_it(tmp_path: Path) -> None:
    cloud = {
        "cloud": {
            "kind": "openai_compatible",
            "locality": "remote",
            "base_url": "https://api.example.test/v1",
            "credential": "lab-key",
        }
    }
    route = {"default": {"provider": "cloud", "model": "gpt-test", "context_length": 8000, "max_output_tokens": 32}}
    prices = {"prices": {"cloud": {"gpt-test": {"input_price": "1", "output_price": "2"}}}}
    store = _ResolvingStore(fail=True)
    runtime, _tools = _compose(
        tmp_path / "release",
        _config(providers=cloud, routing=route, pricing=prices, max_model_calls=3),
        None,
        require_approval=False,
        credential_store=store,
    )
    prepared = runtime.prepare_run(run_id="run-rt02release1")
    prepared.submit({"question": _QUESTION})
    assert store.resolves == 1
    assert prepared.budget.confirmed["model_calls"] == 0
    assert prepared.budget.in_flight == 0
    assert all(value == 0 for value in prepared.budget.reserved.values())
    reconciled = [
        event
        for event in runtime.store.repository.list_events(prepared.run_id)
        if event["event_type"] == "budget" and event["status"] == "reconciled"
    ]
    assert reconciled and reconciled[0]["payload"]["metadata"]["usage_charged"] == "not_dispatched"
    runtime.close()

    runtime, _tools = _compose(tmp_path / "unknown", _config(), {("lab", "local-7b"): []}, require_approval=False)
    prepared = runtime.prepare_run(run_id="run-rt02unknown1")
    policy = prepared.entry._graph_refinement_policy(ResearchProblem(question=_QUESTION))
    prepared.persistence.begin_run(
        run_id=prepared.run_id,
        question=_QUESTION,
        configuration=prepared.persistence.run_configuration(policy.model_dump()),
        stage="plan",
    )
    provider = prepared.providers[("lab", "local-7b")]
    provider.add(ScriptedResponse(_PLAN, usage=Usage.unavailable()))
    provider.generate(ResearchPlan, {"instructions": "Answer.", "question": _QUESTION}, context=CallContext(role="planner"))
    assert provider.calls[-1].usage.status == "unavailable"
    assert prepared.budget.confirmed["input_tokens"] > 0
    assert prepared.budget.unknown_usage_calls == 1
    reservation = prepared.budget.admit_capability_call("probe", "literature")
    first = reservation.settle()
    second = reservation.settle()
    assert second == first
    matches = [
        event
        for event in runtime.store.repository.list_events(prepared.run_id)
        if event["event_type"] == "budget"
        and event["status"] == "reconciled"
        and event["payload"]["metadata"].get("reservation_id") == reservation.reservation_id
    ]
    assert len(matches) == 1
    assert prepared.budget.confirmed["capability_calls"] == 1
    runtime.close()


def test_a_planted_credential_stays_out_of_the_store_events_artifacts_and_logs(tmp_path: Path) -> None:
    credential = Credential(_SECRET)
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logging.getLogger().addHandler(handler)
    try:
        failure = _answers()
        failure[0] = ScriptedFailure("timeout", f"upstream echoed {_SECRET}")
        runtime, _tools = _compose(
            tmp_path,
            _config(max_retries=0),
            {("lab", "local-7b"): failure},
            require_approval=False,
        )
        logging.getLogger("arc.runtime.test").warning("provider echoed %s", _SECRET)
        prepared = runtime.prepare_run(run_id="run-rt02secret01")
        prepared.submit({"question": _QUESTION})
        prepared.events.require_persisted()
        root = runtime.workspace.root
        runtime.close()
        raw = b"".join(path.read_bytes() for path in (root / STORE_DIRECTORY).rglob("*") if path.is_file())
        assert _SECRET.encode() not in raw
        assert _SECRET not in stream.getvalue()
        text = raw.decode("utf-8", errors="ignore")
        assert "upstream echoed" not in text or _SECRET not in text
    finally:
        logging.getLogger().removeHandler(handler)
        del credential


                                                                               


def test_resume_of_a_depleted_budget_does_not_run_tools_or_the_critic() -> None:
    checkpoint = _retrieve_checkpoint()
    synthesis = dict(checkpoint.synthesis)
    critic = ScriptedModelProvider([_PLAN], identity=ModelIdentity(provider="lab", kind="scripted", model="critic", locality="local"))

    healthy_spy = _Spy()
    healthy = BudgetManager(_contract(max_capability_calls=10))
    continued = resume_research(checkpoint, executor=healthy_spy, budget=healthy)
    assert healthy_spy.calls, "a retrieve task calls the executor when the budget allows it"
    assert critic.calls == [] and critic.consumed == []
    assert continued["synthesis"] == synthesis

    cases = {
        "model_calls": _contract(max_model_calls=0),
        "input_tokens": _contract(max_input_tokens=0),
        "output_tokens": _contract(max_output_tokens=0),
        "capability_calls": _contract(max_capability_calls=0),
    }
    for resource, contract in cases.items():
        spy = _Spy()
        budget = BudgetManager(contract)
        stopped = resume_research(checkpoint, executor=spy, budget=budget)
        assert spy.calls == []
        assert critic.calls == []
        assert stopped["lifecycle"] == "limited" and stopped["stop_reason"] == "budget_exhausted"
        assert stopped["budget_exhaustion"]["resource"] == resource
        assert stopped["decision_report"]
        assert stopped["synthesis"] == synthesis
        assert stopped["experiment_executed"] is False
        assert budget.confirmed["capability_calls"] == 0

    retry_budget = BudgetManager(_contract(max_retries=0))
    probe = ScriptedModelProvider([], identity=ModelIdentity(provider="lab", kind="scripted", model="local-7b", locality="local", context_length=1000), max_output_tokens=16)
    with pytest.raises(BudgetRefused) as caught:
        retry_budget.admit_model_call(probe, ResearchPlan, {"instructions": "x", "question": "q"}, context=CallContext(attempt=2))
    assert caught.value.resource == "retries"
    assert probe.calls == []
    spy = _Spy()
    stopped = resume_research(checkpoint, executor=spy, budget=retry_budget)
    assert spy.calls == [] and stopped["budget_exhaustion"]["resource"] == "retries"

    spend = BudgetManager(
        _contract(max_spend_usd=Decimal("0.000001")),
        prices=PriceTable(
            PricingConfig.model_validate({"prices": {"cloud": {"priced-mini": {"input_price": "1000", "output_price": "1000"}}}}),
            {},
        ),
    )
    remote = ScriptedModelProvider(
        [],
        identity=ModelIdentity(provider="cloud", kind="openai_compatible", model="priced-mini", locality="remote", context_length=8000),
        max_output_tokens=100,
    )
    with pytest.raises(BudgetRefused) as spent:
        spend.admit_model_call(remote, ResearchPlan, {"instructions": "x" * 4000, "question": "q"})
    assert spent.value.resource == "spend_usd" and remote.calls == []
    spy = _Spy()
    stopped = resume_research(checkpoint, executor=spy, budget=spend)
    assert spy.calls == [] and stopped["stop_reason"] == "budget_exhausted"
    assert stopped["budget_exhaustion"]["resource"] == "spend_usd"

    ticks = {"n": 0}

    def clock() -> float:
        ticks["n"] += 1
        return 0.0 if ticks["n"] == 1 else 10_000.0

    deadline = BudgetManager(_contract(wall_clock_seconds=5), clock=clock)
    spy = _Spy()
    stopped = resume_research(checkpoint, executor=spy, budget=deadline)
    assert spy.calls == []
    assert stopped["stop_reason"] == "budget_exhausted"
    assert stopped["budget_exhaustion"]["code"] == "deadline_exceeded"
    assert stopped["budget_exhaustion"]["resource"] == "wall_clock_seconds"
    assert stopped["decision_report"]


def test_a_paused_run_resumes_with_its_remaining_budget_and_stops_when_that_budget_is_exhausted(tmp_path: Path) -> None:
    runtime, literature = _compose(tmp_path / "pause", _config(), {("lab", "local-7b"): _answers()}, require_approval=True)
    prepared = runtime.prepare_run(run_id="run-rt02resume01")
    paused = prepared.submit({"question": _QUESTION})
    assert paused["run"]["lifecycle"] == "paused"
    assert paused["artifacts"]["synthesis"]
    confirmed = dict(prepared.budget.confirmed)
    assert confirmed["model_calls"] > 0
    runs_before = list(literature.runs)
    run_id = paused["run"]["run_id"]
    checkpoint_id = paused["run"]["checkpoint_id"]
    root = runtime.workspace.root
    runtime.close()

    restored_runtime = compose_runtime(
        root,
        scripts={("lab", "local-7b"): _answers()},
        tool_registry=literature.registry(),
        tool_dependencies=ToolDependencies(),
        evidence_judgement=False,
        require_approval=True,
    )
    fingerprint = restored_runtime.store.repository.get_manifest(run_id)["fingerprint"]
    decision = _approval(restored_runtime, run_id, checkpoint_id)
    resumed = restored_runtime.resume_run(run_id, checkpoint_id, fingerprint, decision)
    assert resumed.budget.confirmed == confirmed
    assert confirmed["model_calls"] > 0
    assert all(provider.calls == [] and provider.consumed == [] for provider in resumed.providers.values())
    assert literature.runs == runs_before
    assert resumed.result["synthesis"] == paused["artifacts"]["synthesis"]
    assert resumed.result["decision_report"]
    assert resumed.result["experiment_executed"] is False
    restored_runtime.close()

    runtime, literature = _compose(tmp_path / "spent", _config(max_model_calls=20), {("lab", "local-7b"): _answers()}, require_approval=True)
    prepared = runtime.prepare_run(run_id="run-rt02spent001")
    paused = prepared.submit({"question": _QUESTION})
    provider = prepared.providers[("lab", "local-7b")]
    while prepared.budget.exhausted is None:
        try:
            reservation = prepared.budget.admit_model_call(provider, ResearchPlan, {"instructions": "x", "question": "q"})
        except BudgetRefused:
            break
        reservation.settle(Usage.unavailable())
    assert prepared.budget.exhausted is not None and prepared.budget.exhausted["resource"] == "model_calls"
    assert provider.calls                                                                                  
    calls_before = len(provider.calls)
    runs_before = list(literature.runs)
    run_id = paused["run"]["run_id"]
    checkpoint_id = paused["run"]["checkpoint_id"]
    confirmed = dict(prepared.budget.confirmed)
    root = runtime.workspace.root
    runtime.close()

    again = compose_runtime(
        root,
        scripts={("lab", "local-7b"): _answers()},
        tool_registry=literature.registry(),
        tool_dependencies=ToolDependencies(),
        evidence_judgement=False,
        require_approval=True,
    )
    fingerprint = again.store.repository.get_manifest(run_id)["fingerprint"]
    resumed = again.resume_run(run_id, checkpoint_id, fingerprint, _approval(again, run_id, checkpoint_id))
    assert resumed.result["lifecycle"] == "limited" and resumed.result["stop_reason"] == "budget_exhausted"
    assert resumed.result["budget_exhaustion"]["resource"] == "model_calls"
    assert resumed.result["decision_report"]
    assert resumed.result["synthesis"]["methods"] == paused["artifacts"]["synthesis"]["methods"]
    assert all(provider.calls == [] and provider.consumed == [] for provider in resumed.providers.values())
    assert literature.runs == runs_before
    assert resumed.budget.confirmed["model_calls"] == confirmed["model_calls"]
    assert calls_before > 0

    with pytest.raises((LifecycleError, ValueError)):
        again.resume_run(run_id, checkpoint_id, fingerprint, _approval(again, run_id, checkpoint_id))
    reopened = BudgetManager.restore(again.contract, again.store.repository.list_events(run_id), prices=again.prices)
    assert reopened.confirmed == resumed.budget.confirmed
    assert reopened.exhausted is not None and reopened.exhausted["resource"] == "model_calls"
    again.close()


def test_an_expired_deadline_stops_a_resumed_run_before_any_stage(tmp_path: Path) -> None:
    runtime, literature = _compose(
        tmp_path,
        _config(wall_clock_seconds=30),
        {("lab", "local-7b"): _answers()},
        require_approval=True,
    )
    prepared = runtime.prepare_run(run_id="run-rt02deadline")
    paused = prepared.submit({"question": _QUESTION})
    assert paused["run"]["lifecycle"] == "paused"
    runs_before = list(literature.runs)
    run_id = paused["run"]["run_id"]
    checkpoint_id = paused["run"]["checkpoint_id"]
    root = runtime.workspace.root
    runtime.close()

    ticks = {"n": 0}

    def clock() -> float:
        ticks["n"] += 1
        return 0.0 if ticks["n"] == 1 else 10_000.0

    again = compose_runtime(
        root,
        scripts={("lab", "local-7b"): _answers()},
        tool_registry=literature.registry(),
        tool_dependencies=ToolDependencies(),
        evidence_judgement=False,
        require_approval=True,
    )
    fingerprint = again.store.repository.get_manifest(run_id)["fingerprint"]
    resumed = again.resume_run(run_id, checkpoint_id, fingerprint, clock=clock)
    assert resumed.result["stop_reason"] == "budget_exhausted"
    assert resumed.result["lifecycle"] == "limited"
    assert resumed.result["budget_exhaustion"]["code"] == "deadline_exceeded"
    assert resumed.result["decision_report"]
    assert all(provider.calls == [] for provider in resumed.providers.values())
    assert literature.runs == runs_before
    again.close()
