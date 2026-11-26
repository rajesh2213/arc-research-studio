"""MP-03: role routing, bounded fallback and escalation, context checks and routing provenance."""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any, get_args

import pytest

from agents.research_schemas import Hypothesis, ResearchCritique, ResearchPlan, SynthesisResult
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable
from config.workspace import Role, WorkspaceConfigError, validate_config
from observability import MemoryEventSink, RunEventRecorder
from permissions import PermissionAuthorizer, PermissionPolicy
from providers import ModelIdentity, ProviderError, ScriptedFailure, ScriptedModelProvider, ScriptedResponse, Usage
from providers.routing import SCHEMA_ROLES, ModelRouter, RoutedModel, RoutingFailed

_PLAN = ResearchPlan(subquestions=["q"], search_queries=["q"], required_evidence=["e"])
_USAGE = Usage("reported", 20, 10, 30)
_PRIMARY = ModelIdentity(provider="cloud", kind="scripted", model="model-a", locality="remote", context_length=50_000)
_FALLBACK = ModelIdentity(provider="cloud", kind="scripted", model="model-b", locality="remote", context_length=50_000)
_SMALL = ModelIdentity(provider="lab", kind="scripted", model="small", locality="local", context_length=50_000)
_BIG = ModelIdentity(provider="lab", kind="scripted", model="big", locality="local", context_length=50_000)
_ALL_RETRYABLE = ["timeout", "connection", "rate_limited", "server_error", "not_found", "malformed_response", "empty_output", "truncated", "refused", "malformed_output", "schema_mismatch"]


def _workspace(routing: dict[str, Any] | None = None, *, provider_data: dict[str, Any] | None = None, **budgets: Any) -> Any:
    return validate_config(
        {
            "schema_version": 1,
            "providers": {
                "cloud": {"kind": "openai_compatible", "locality": "remote", "base_url": "https://api.example.test/v1"},
                "lab": {"kind": "openai_compatible", "locality": "local", "base_url": "http://127.0.0.1:8000/v1"},
            },
            "routing": routing
            if routing is not None
            else {
                "default": {"provider": "lab", "model": "small"},
                "planner": {
                    "provider": "cloud",
                    "model": "model-a",
                    "max_output_tokens": 64,
                    "fallbacks": [{"provider": "cloud", "model": "model-b", "max_output_tokens": 64}],
                    "fallback_on": ["timeout", "rate_limited"],
                    "escalation": [{"provider": "lab", "model": "big"}],
                    "escalate_on": ["schema_mismatch"],
                },
                "synthesizer": {"provider": "lab", "model": "big"},
            },
            "permissions": {
                "providers": ["cloud", "lab"],
                "provider_data": provider_data
                if provider_data is not None
                else {"cloud": ["research_question"], "lab": ["research_question", "retrieved_literature"]},
            },
            "budgets": {"max_spend_usd": 1.0, "max_retries": 4, **budgets},
            "pricing": {
                "prices": {
                    "cloud": {
                        "model-a": {"input_price": "1", "output_price": "2"},
                        "model-b": {"input_price": "0.5", "output_price": "1"},
                    }
                }
            },
        }
    )


class _Setup:
    def __init__(self, config: Any, scripts: dict[ModelIdentity, list[Any]], *, run_scope: dict[str, Any] | None = None) -> None:
        self.config = config
        self.sink = MemoryEventSink()
        self.recorder = RunEventRecorder(self.sink, "run-mp03routing1")
        self.authorizer = PermissionAuthorizer(PermissionPolicy(config, run=run_scope))
        self.budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config), events=self.recorder)
        self.providers = {
            identity: ScriptedModelProvider(
                entries,
                identity=identity,
                authorizer=self.authorizer,
                max_output_tokens=64 if identity.provider == "cloud" else None,
            )
            for identity, entries in scripts.items()
        }
        self.router = ModelRouter(config, self.providers.values(), budget=self.budget, authorizer=self.authorizer, events=self.recorder)

    def events(self, kind: str) -> list[dict[str, Any]]:
        return [payload for _, payload in self.sink.events if payload["kind"] == kind]

    def untouched(self, identity: ModelIdentity, count: int) -> bool:
        provider = self.providers[identity]
        return provider.remaining == count and all(call.status == "failed" for call in provider.calls)


def _ok(value: Any = _PLAN) -> ScriptedResponse:
    return ScriptedResponse(value, usage=_USAGE)


def test_each_role_uses_its_configured_model_and_unrouted_roles_use_the_default() -> None:
    setup = _Setup(
        _workspace(),
        {_PRIMARY: [_ok()], _FALLBACK: [], _SMALL: [_ok()], _BIG: []},
    )
    plan = setup.router.generate("planner", ResearchPlan, {"question": "q"})
    critique = setup.router.generate("critic", ResearchPlan, {"question": "q"})
    assert plan.call.identity == _PRIMARY and critique.call.identity == _SMALL
    assert plan.call.route == {"role": "planner", "attempt": 1, "route_reason": "primary", "route_source": "role", "failed_model": None}
    assert critique.call.route is not None and critique.call.route["route_source"] == "default"
    selected = setup.events("routing")
    assert [(event["outcome"], event["metadata"]["role"], event["metadata"]["model"]) for event in selected] == [
        ("selected", "planner", "model-a"),
        ("selected", "critic", "small"),
    ]
    calls = setup.events("model_call")
    assert [(event["metadata"]["role"], event["metadata"]["model"], event["metadata"]["route_source"]) for event in calls] == [
        ("planner", "model-a", "role"),
        ("critic", "small", "default"),
    ]
    assert setup.router.route_for("synthesizer")[0].model == "big"


def test_a_listed_failure_falls_back_once_and_the_extra_attempt_consumes_budget() -> None:
    setup = _Setup(_workspace(), {_PRIMARY: [ScriptedFailure("timeout", "slow")], _FALLBACK: [_ok()], _SMALL: [], _BIG: []})
    result = setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert result.call.identity == _FALLBACK
    assert result.call.route == {"role": "planner", "attempt": 2, "route_reason": "fallback:timeout", "route_source": "role", "failed_model": "cloud/model-a"}
    assert setup.budget.confirmed["model_calls"] == 2 and setup.budget.confirmed["retries"] == 1
    assert setup.budget.confirmed["spend_usd"] > 0
    routing = setup.events("routing")
    assert [event["outcome"] for event in routing] == ["selected", "fallback"]
    assert routing[1]["metadata"]["failed_model"] == "cloud/model-a" and routing[1]["metadata"]["route_reason"] == "fallback:timeout"
    calls = setup.events("model_call")
    assert [(event["outcome"], event["metadata"]["model"]) for event in calls] == [("failed", "model-a"), ("succeeded", "model-b")]
    assert calls[0]["stop_reason"]["code"] == "timeout"
    reserved = [event for event in setup.events("budget") if event["outcome"] == "reserved"]
    assert [event["metadata"]["attempt"] for event in reserved] == [1, 2]
    assert calls[1]["metadata"]["context_length"] == 50_000


def test_an_unlisted_failure_is_raised_without_trying_any_alternative() -> None:
    setup = _Setup(_workspace(), {_PRIMARY: [ScriptedFailure("server_error", "boom")], _FALLBACK: [_ok()], _SMALL: [], _BIG: [_ok()]})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == "server_error" and not isinstance(raised.value, RoutingFailed)
    assert setup.untouched(_FALLBACK, 1) and setup.untouched(_BIG, 1)
    assert setup.budget.confirmed["retries"] == 0


def _every_code_route() -> dict[str, Any]:
    return {
        "planner": {
            "provider": "cloud",
            "model": "model-a",
            "max_output_tokens": 64,
            "fallbacks": [{"provider": "cloud", "model": "model-b"}],
            "fallback_on": _ALL_RETRYABLE,
        }
    }


@pytest.mark.parametrize("code", ["credential_unavailable", "authentication", "permission_denied", "invalid_input", "bad_request"])
def test_credential_permission_and_request_failures_never_fall_back(code: str) -> None:
    setup = _Setup(_workspace(_every_code_route()), {_PRIMARY: [ScriptedFailure(code, "no")], _FALLBACK: [_ok()]})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == code
    assert setup.untouched(_FALLBACK, 1)


def test_fallback_codes_cannot_name_credential_or_permission_failures() -> None:
    route = _every_code_route()
    route["planner"]["fallback_on"] = ["timeout", "credential_unavailable"]
    with pytest.raises(WorkspaceConfigError):
        _workspace(route)
    route["planner"]["fallback_on"] = ["permission_denied"]
    with pytest.raises(WorkspaceConfigError):
        _workspace(route)


def test_a_policy_denial_of_the_primary_is_authoritative_and_never_falls_back() -> None:
    config = _workspace(_every_code_route(), provider_data={"lab": ["research_question"]})
    setup = _Setup(config, {_PRIMARY: [_ok()], _FALLBACK: [_ok()]})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == "permission_denied"
    assert setup.untouched(_PRIMARY, 1) and setup.untouched(_FALLBACK, 1)
    assert setup.budget.confirmed["model_calls"] == 0 and setup.budget.reserved["model_calls"] == 0
    assert not [event for event in setup.events("budget") if event["outcome"] == "reserved"]


@pytest.mark.parametrize(
    "budgets, resource",
    [({"max_model_calls": 1}, "model_calls"), ({"max_retries": 0}, "retries")],
)
def test_an_exhausted_budget_stops_the_fallback(budgets: dict[str, Any], resource: str) -> None:
    setup = _Setup(_workspace(**budgets), {_PRIMARY: [ScriptedFailure("timeout", "slow")], _FALLBACK: [_ok()], _SMALL: [], _BIG: []})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == "budget_exhausted"
    assert raised.value.budget is not None and raised.value.budget["resource"] == resource
    assert setup.untouched(_FALLBACK, 1)
    assert setup.budget.exhausted is not None
    with pytest.raises(ProviderError) as again:
        setup.router.generate("critic", ResearchCritique, {"question": "q"})
    assert again.value.code == "budget_exhausted"


def test_a_budget_refusal_of_the_primary_is_not_a_fallback_trigger() -> None:
    setup = _Setup(_workspace(_every_code_route(), max_spend_usd=0.000001), {_PRIMARY: [_ok()], _FALLBACK: [_ok()]})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == "budget_exhausted"
    assert setup.untouched(_PRIMARY, 1) and setup.untouched(_FALLBACK, 1)


def test_local_only_skips_remote_alternatives_even_after_the_local_primary_fails() -> None:
    routing = {
        "planner": {
            "provider": "lab",
            "model": "small",
            "fallbacks": [{"provider": "cloud", "model": "model-a"}, {"provider": "cloud", "model": "model-b"}],
            "fallback_on": ["timeout"],
        }
    }
    setup = _Setup(_workspace(routing), {_SMALL: [ScriptedFailure("timeout", "slow")], _PRIMARY: [_ok()], _FALLBACK: [_ok()]}, run_scope={"local_only": True})
    assert setup.router.local_only
    with pytest.raises(RoutingFailed) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.reason == "no_eligible_alternative"
    assert raised.value.original is not None and raised.value.original.code == "timeout"
    assert setup.untouched(_PRIMARY, 1) and setup.untouched(_FALLBACK, 1)
    routing_events = setup.events("routing")
    assert [(event["outcome"], event["metadata"].get("error_code")) for event in routing_events] == [
        ("selected", None),
        ("skipped", "local_only"),
        ("skipped", "local_only"),
        ("failed", "no_eligible_alternative"),
    ]
    assert routing_events[-1]["stop_reason"]["code"] == "no_eligible_alternative"


def test_local_only_refuses_a_remote_primary_through_the_permission_gate() -> None:
    setup = _Setup(_workspace(_every_code_route()), {_PRIMARY: [_ok()], _FALLBACK: [_ok()]}, run_scope={"local_only": True})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == "permission_denied"
    assert setup.untouched(_PRIMARY, 1) and setup.untouched(_FALLBACK, 1)


def test_escalation_is_bounded_recorded_and_budgeted() -> None:
    setup = _Setup(_workspace(), {_PRIMARY: [ScriptedResponse("{}", usage=_USAGE)], _FALLBACK: [], _SMALL: [], _BIG: [_ok()]})
    result = setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert result.call.identity == _BIG
    assert result.call.route is not None and result.call.route["route_reason"] == "escalation:schema_mismatch"
    assert setup.budget.confirmed["retries"] == 1 and setup.budget.confirmed["model_calls"] == 2
    assert [event["outcome"] for event in setup.events("routing")] == ["selected", "escalated"]

    exhausted = _Setup(_workspace(), {_PRIMARY: [ScriptedResponse("{}", usage=_USAGE)], _FALLBACK: [], _SMALL: [], _BIG: [ScriptedResponse("{}", usage=_USAGE)]})
    with pytest.raises(ProviderError) as raised:
        exhausted.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.code == "schema_mismatch"
    assert exhausted.budget.confirmed["model_calls"] == 2


def test_an_alternative_without_a_known_context_window_is_skipped_and_a_primary_is_refused() -> None:
    unknown = ModelIdentity(provider="cloud", kind="scripted", model="model-b", locality="remote")
    config = _workspace(_every_code_route())
    setup = _Setup(config, {_PRIMARY: [ScriptedFailure("timeout", "slow")], unknown: [_ok()]})
    with pytest.raises(RoutingFailed) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.reason == "no_eligible_alternative"
    assert setup.untouched(unknown, 1)
    assert [event["metadata"].get("error_code") for event in setup.events("routing")][1] == "context_unknown"

    primary_unknown = ModelIdentity(provider="cloud", kind="scripted", model="model-a", locality="remote")
    setup = _Setup(config, {primary_unknown: [_ok()], _FALLBACK: [_ok()]})
    with pytest.raises(ProviderError) as refused:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert refused.value.code == "context_unknown"
    assert setup.untouched(primary_unknown, 1) and setup.untouched(_FALLBACK, 1)


def test_a_configured_context_length_is_used_when_the_provider_reports_none() -> None:
    routing = _every_code_route()
    routing["planner"]["context_length"] = 40_000
    primary_unknown = ModelIdentity(provider="cloud", kind="scripted", model="model-a", locality="remote")
    setup = _Setup(_workspace(routing), {primary_unknown: [_ok()], _FALLBACK: []})
    result = setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert result.call.budget is not None and result.call.budget["context_length"] == 40_000


def test_an_oversized_request_is_rejected_before_dispatch() -> None:
    tiny = ModelIdentity(provider="cloud", kind="scripted", model="model-a", locality="remote", context_length=300)
    setup = _Setup(_workspace(_every_code_route()), {tiny: [_ok()], _FALLBACK: [_ok()]})
    with pytest.raises(ProviderError) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "x" * 2_000})
    assert raised.value.code == "context_exceeded"
    assert raised.value.budget is not None and raised.value.budget["resource"] == "context_tokens"
    assert setup.untouched(tiny, 1) and setup.untouched(_FALLBACK, 1)
    assert setup.budget.confirmed["model_calls"] == 0


def test_no_route_and_an_unbuilt_provider_are_typed_routing_failures() -> None:
    config = _workspace({"planner": {"provider": "cloud", "model": "model-a", "max_output_tokens": 64}})
    setup = _Setup(config, {_PRIMARY: [_ok()]})
    with pytest.raises(RoutingFailed) as raised:
        setup.router.generate("critic", ResearchCritique, {"question": "q"})
    assert raised.value.reason == "no_route" and raised.value.code == "routing_failed"

    unbuilt = _Setup(config, {_SMALL: []})
    with pytest.raises(RoutingFailed) as missing:
        unbuilt.router.generate("planner", ResearchPlan, {"question": "q"})
    assert missing.value.reason == "provider_unavailable"
    assert [event["outcome"] for event in unbuilt.events("routing")] == ["failed"]


def test_an_unbuilt_fallback_is_skipped_never_substituted() -> None:
    setup = _Setup(_workspace(_every_code_route()), {_PRIMARY: [ScriptedFailure("timeout", "slow")], _SMALL: [_ok()]})
    with pytest.raises(RoutingFailed) as raised:
        setup.router.generate("planner", ResearchPlan, {"question": "q"})
    assert raised.value.reason == "no_eligible_alternative"
    assert setup.untouched(_SMALL, 1)


def test_routing_records_carry_no_prompt_response_or_secret() -> None:
    secret = "sk-planted-routing-credential-0123456789"
    prompt = "PROMPT-TEXT-THAT-MUST-NOT-BE-RECORDED"
    answer = ResearchPlan(subquestions=["RESPONSE-TEXT-NOT-RECORDED"], search_queries=["q"], required_evidence=["e"])
    setup = _Setup(_workspace(), {_PRIMARY: [ScriptedFailure("timeout", f"failed with {secret}")], _FALLBACK: [_ok(answer)], _SMALL: [], _BIG: []})
    setup.router.generate("planner", ResearchPlan, {"question": prompt})
    dumped = json.dumps([payload for _, payload in setup.sink.events], default=str)
    for text in (secret, prompt, "RESPONSE-TEXT-NOT-RECORDED"):
        assert text not in dumped


def test_wiring_mismatches_are_rejected_when_the_router_is_built() -> None:
    config = _workspace()
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config))
    wrong_limit = ScriptedModelProvider([], identity=_PRIMARY, authorizer=authorizer, max_output_tokens=10)
    with pytest.raises(ValueError, match="max_output_tokens"):
        ModelRouter(config, [wrong_limit], budget=budget, authorizer=authorizer)
    other_authorizer = ScriptedModelProvider([], identity=_SMALL, authorizer=PermissionAuthorizer(PermissionPolicy(config)))
    with pytest.raises(ValueError, match="authorizer"):
        ModelRouter(config, [other_authorizer], budget=budget, authorizer=authorizer)
    other_budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config))
    gated = ScriptedModelProvider([], identity=_SMALL, authorizer=authorizer, budget=other_budget)
    with pytest.raises(ValueError, match="another budget"):
        ModelRouter(config, [gated], budget=budget, authorizer=authorizer)
    undeclared = ScriptedModelProvider([], identity=ModelIdentity(provider="elsewhere", kind="scripted", model="m", locality="local"), authorizer=authorizer)
    with pytest.raises(ValueError, match="not declared"):
        ModelRouter(config, [undeclared], budget=budget, authorizer=authorizer)
    wrong_locality = ScriptedModelProvider([], identity=ModelIdentity(provider="lab", kind="scripted", model="small", locality="remote"), authorizer=authorizer)
    with pytest.raises(ValueError, match="declared local"):
        ModelRouter(config, [wrong_locality], budget=budget, authorizer=authorizer)
    twice = [ScriptedModelProvider([], identity=_SMALL, authorizer=authorizer) for _ in range(2)]
    with pytest.raises(ValueError, match="twice"):
        ModelRouter(config, twice, budget=budget, authorizer=authorizer)


def test_route_configuration_is_validated() -> None:
    bad = [
        {"planner": {"provider": "cloud", "model": "model-a", "fallbacks": [{"provider": "cloud", "model": "model-b"}]}},
        {"planner": {"provider": "cloud", "model": "model-a", "fallback_on": ["timeout"]}},
        {"planner": {"provider": "nowhere", "model": "m"}},
        {"planner": {"provider": "cloud", "model": "model-a", "fallbacks": [{"provider": "cloud", "model": "model-a"}], "fallback_on": ["timeout"]}},
        {
            "planner": {
                "provider": "cloud",
                "model": "model-a",
                "fallbacks": [{"provider": "cloud", "model": "model-b"}],
                "fallback_on": ["timeout"],
                "escalation": [{"provider": "lab", "model": "big"}],
                "escalate_on": ["timeout"],
            }
        },
    ]
    for routing in bad:
        with pytest.raises(WorkspaceConfigError):
            _workspace(routing)


def test_routed_model_routes_by_output_schema() -> None:
    synthesis = SynthesisResult(methods=["m"], agreements=[], contradictions=[], limitations=[], evidence_references=["p1"])
    setup = _Setup(_workspace(), {_PRIMARY: [_ok()], _FALLBACK: [], _SMALL: [], _BIG: [_ok(synthesis)]})
    model = RoutedModel(setup.router)
    assert model.budget is setup.budget
    assert model.role_for(ResearchPlan) == "planner" and model.role_for(Hypothesis) == "hypothesis_generator"
    assert model.with_structured_output(ResearchPlan).invoke({"question": "q"}) == _PLAN
    assert model.with_structured_output(SynthesisResult).invoke_with_metadata({"question": "q"}).call.identity == _BIG
    assert set(SCHEMA_ROLES.values()) <= set(get_args(Role))
    with pytest.raises(TypeError):
        model.with_structured_output(dict)  # type: ignore[arg-type]
    assert setup.budget.confirmed["spend_usd"] > Decimal(0)
