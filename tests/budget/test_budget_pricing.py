"""BG-02: user-edited price table, unknown-price policy and cost accounting."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from agents.research_schemas import ResearchPlan
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable, money, money_text
from config.workspace import WorkspaceConfigError, validate_config
from observability import MemoryEventSink, RunEventRecorder
from permissions import PermissionAuthorizer, PermissionPolicy
from providers import ModelIdentity, ProviderError, ScriptedModelProvider, ScriptedResponse, Usage

_PLAN = ResearchPlan(subquestions=["q"], search_queries=["q"], required_evidence=["e"])
_REMOTE = ModelIdentity(provider="cloud", kind="scripted", model="model-a", locality="remote", context_length=100_000)
_LOCAL = ModelIdentity(provider="lab", kind="scripted", model="small", locality="local", context_length=100_000)


def _config(pricing: dict[str, Any] | None = None, **budgets: Any) -> Any:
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
            },
            "budgets": {"max_spend_usd": 1.0, **budgets},
            "pricing": pricing or {},
        }
    )


def _manager(config: Any, recorder: Any = None) -> BudgetManager:
    return BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config), events=recorder)


def _provider(config: Any, identity: ModelIdentity, entries: list[Any], manager: BudgetManager, *, max_output_tokens: int = 100) -> ScriptedModelProvider:
    return ScriptedModelProvider(
        entries,
        identity=identity,
        authorizer=PermissionAuthorizer(PermissionPolicy(config)),
        budget=manager,
        max_output_tokens=max_output_tokens,
    )


_PRICED = {"prices": {"cloud": {"model-a": {"input_price": "2.50", "output_price": "10", "tokens_per_unit": 1_000_000}}}}


def test_a_user_price_gives_exact_decimal_costs_for_reported_usage() -> None:
    config = _config(_PRICED)
    table = PriceTable.from_config(config)
    quote = table.quote("cloud", "model-a", "remote")
    assert quote.status == "priced" and quote.cap_guaranteed
    assert quote.price is not None
    assert quote.price.cost(1_000, 500) == Decimal("0.0075")
    assert quote.price.cost(3, 0) == Decimal("0.0000075")
    per_thousand = _config({"prices": {"cloud": {"model-a": {"input_price": "0.001", "output_price": "0.002", "tokens_per_unit": 1000, "request_price": "0.01"}}}})
    price = PriceTable.from_config(per_thousand).quote("cloud", "model-a", "remote").price
    assert price is not None and price.cost(1500, 250) == Decimal("0.0120")
    thirds = _config({"prices": {"cloud": {"model-a": {"input_price": "1", "output_price": "1", "tokens_per_unit": 3}}}})
    rounded = PriceTable.from_config(thirds).quote("cloud", "model-a", "remote").price
    assert rounded is not None and rounded.cost(1, 0) == Decimal("0.333333333334")

    manager = _manager(config)
    provider = _provider(config, _REMOTE, [ScriptedResponse(_PLAN, usage=Usage("reported", 1000, 500, 1500))], manager)
    result = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"question": "q"})
    assert result.call.budget is not None
    assert result.call.budget["estimated_cost_usd"] == "0.0075"
    assert result.call.budget["cost_basis"] == "user_price_table"
    assert result.call.budget["usage_charged"] == "reported"
    assert result.call.budget["pricing_fingerprint"] == PriceTable.from_config(config).fingerprint
    assert manager.confirmed["spend_usd"] == Decimal("0.0075")
    assert manager.summary()["confirmed"]["spend_usd"] == "0.0075"
    assert manager.summary()["spend_basis"] == "estimate_from_user_prices"


@pytest.mark.parametrize(
    "pricing, status",
    [
        ({}, "missing"),
        ({"prices": {"cloud": {"model-a": {"input_price": "1"}}}}, "incomplete"),
        ({"prices": {"cloud": {"other-model": {"input_price": "1", "output_price": "1"}}}}, "missing"),
    ],
)
def test_unknown_or_incomplete_remote_prices_block_the_call(pricing: dict[str, Any], status: str) -> None:
    config = _config(pricing)
    sink = MemoryEventSink()
    manager = _manager(config, RunEventRecorder(sink, "run-bg02price001"))
    provider = _provider(config, _REMOTE, [ScriptedResponse(_PLAN)], manager)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert caught.value.code == "pricing_unavailable"
    assert caught.value.budget is not None and caught.value.budget["price_status"] == status
    assert provider.remaining == 1 and provider.consumed == []
    assert manager.in_flight == 0 and manager.reserved == manager.confirmed
    assert manager.exhausted is None
    denied = [payload for _, payload in sink.events if payload["kind"] == "budget"]
    assert [payload["outcome"] for payload in denied] == ["denied"]
    assert denied[0]["stop_reason"]["code"] == "pricing_unavailable"


def test_unpriced_calls_run_only_when_explicitly_allowed_and_never_claim_a_cap(caplog: pytest.LogCaptureFixture) -> None:
    config = _config({"allow_unpriced": ["cloud"]}, max_spend_usd=0.0, max_model_calls=2, max_input_tokens=1_000_000)
    manager = _manager(config)
    provider = _provider(config, _REMOTE, [ScriptedResponse(_PLAN, usage=Usage("reported", 40, 9, 49)), ScriptedResponse(_PLAN)], manager)
    with caplog.at_level("WARNING"):
        first = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"question": "q"})
    assert "no spend cap is guaranteed" in caplog.text
    assert first.call.budget is not None
    assert first.call.budget["cost_status"] == "unpriced_allowed"
    assert first.call.budget["cost_basis"] == "unpriced_unknown"
    assert "estimated_cost_usd" not in first.call.budget
    provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    summary = manager.summary()
    assert summary["spend_cap_guaranteed"] is False
    assert summary["unpriced_calls"] == 2
    assert summary["confirmed"]["spend_usd"] == "0"
    assert summary["confirmed"]["model_calls"] == 2
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert caught.value.code == "budget_exhausted" and caught.value.budget["resource"] == "model_calls"


def test_the_spend_cap_is_separate_from_token_and_call_limits() -> None:
    config = _config(_PRICED, max_spend_usd=0.000001, max_model_calls=100)
    manager = _manager(config)
    provider = _provider(config, _REMOTE, [ScriptedResponse(_PLAN)], manager)
    with pytest.raises(ProviderError) as caught:
        provider.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert caught.value.budget["resource"] == "spend_usd"
    assert caught.value.budget["limit"] == "0.000001"
    assert provider.consumed == []

    generous = _config(_PRICED, max_spend_usd=100.0, max_output_tokens=50)
    other = _manager(generous)
    capped = _provider(generous, _REMOTE, [ScriptedResponse(_PLAN)], other, max_output_tokens=100)
    with pytest.raises(ProviderError) as tokens:
        capped.with_structured_output(ResearchPlan).invoke({"question": "q"})
    assert tokens.value.budget["resource"] == "output_tokens"
    assert other.confirmed["spend_usd"] == 0


def test_local_inference_has_no_external_spend_but_counts_calls_and_tokens() -> None:
    config = _config({}, max_spend_usd=0.0)
    manager = _manager(config)
    provider = _provider(config, _LOCAL, [ScriptedResponse(_PLAN, usage=Usage("reported", 30, 7, 37))], manager)
    result = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"question": "q"})
    assert result.call.budget["cost_status"] == "local"
    assert result.call.budget["cost_basis"] == "local_no_external_spend"
    assert result.call.budget["estimated_cost_usd"] == "0"
    summary = manager.summary()
    assert summary["confirmed"] == {"spend_usd": "0", "model_calls": 1, "input_tokens": 30, "output_tokens": 7, "capability_calls": 0, "retries": 0}
    assert summary["spend_cap_guaranteed"] is True
    assert summary["elapsed_seconds"] >= 0


def test_a_provider_declared_remote_is_never_treated_as_local() -> None:
    table = PriceTable.from_config(_config())
    assert table.quote("cloud", "model-a", "local").status == "missing"
    assert table.quote("lab", "small", "local").status == "local"
    assert table.quote("undeclared", "m", "remote").status == "missing"


def test_unknown_usage_charges_the_conservative_reservation() -> None:
    config = _config(_PRICED, max_spend_usd=10.0)
    manager = _manager(config)
    provider = _provider(config, _REMOTE, [ScriptedResponse(_PLAN), ScriptedResponse(_PLAN, usage=Usage("reported", 12, None, None))], manager)
    first = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"question": "q"})
    reserved_cost = Decimal(first.call.budget["reserved_cost_usd"])
    assert first.call.budget["usage_charged"] == "reservation"
    assert Decimal(first.call.budget["estimated_cost_usd"]) == reserved_cost > 0
    assert manager.confirmed["input_tokens"] == first.call.budget["input_tokens_bound"]
    assert manager.confirmed["output_tokens"] == 100
    second = provider.with_structured_output(ResearchPlan).invoke_with_metadata({"question": "q"})
    assert second.call.budget["usage_charged"] == "partial"
    assert manager.confirmed["input_tokens"] == first.call.budget["input_tokens_bound"] + 12
    assert manager.confirmed["output_tokens"] == 200
    assert manager.summary()["unknown_usage_calls"] == 2


def test_pricing_changes_are_fingerprinted_and_recorded_with_each_charge() -> None:
    base = PriceTable.from_config(_config(_PRICED))
    same = PriceTable.from_config(_config({"prices": {"cloud": {"model-a": {"output_price": "10", "input_price": "2.50"}}}}))
    changed = PriceTable.from_config(_config({"prices": {"cloud": {"model-a": {"input_price": "2.51", "output_price": "10"}}}}))
    unpriced = PriceTable.from_config(_config({**_PRICED, "allow_unpriced": ["cloud"]}))
    assert base.fingerprint == same.fingerprint
    assert len({base.fingerprint, changed.fingerprint, unpriced.fingerprint}) == 3
    assert base.record() == {
        "pricing_fingerprint": base.fingerprint,
        "pricing_fingerprint_version": 1,
        "currency": "USD",
        "priced_models": 1,
        "allow_unpriced": [],
    }
    config = _config(_PRICED, max_spend_usd=10.0)
    sink = MemoryEventSink()
    manager = _manager(config, RunEventRecorder(sink, "run-bg02price002"))
    _provider(config, _REMOTE, [ScriptedResponse(_PLAN, usage=Usage("reported", 10, 10, 20))], manager).with_structured_output(ResearchPlan).invoke({"question": "q"})
    budget = [payload for _, payload in sink.events if payload["kind"] == "budget"]
    assert [payload["outcome"] for payload in budget] == ["reserved", "reconciled"]
    assert {payload["metadata"]["pricing_fingerprint"] for payload in budget} == {base.fingerprint}


def test_records_contain_no_invented_price_or_bill_confirmation() -> None:
    config = _config({"allow_unpriced": ["cloud"]})
    sink = MemoryEventSink()
    manager = _manager(config, RunEventRecorder(sink, "run-bg02price003"))
    _provider(config, _REMOTE, [ScriptedResponse(_PLAN)], manager).with_structured_output(ResearchPlan).invoke({"question": "q"})
    text = repr(sink.events) + repr(manager.summary())
    for forbidden in ("billed", "invoice", "provider_cost", "confirmed_by_provider"):
        assert forbidden not in text
    reconciled = [payload for _, payload in sink.events if payload["outcome"] == "reconciled"][0]
    assert reconciled["metadata"]["amounts"]["spend_usd"] == "0"
    assert reconciled["metadata"]["cost_basis"] == "unpriced_unknown"
    assert reconciled["metadata"]["usage_charged"] == "reservation"


@pytest.mark.parametrize(
    "pricing, field",
    [
        ({"prices": {"cloud": {"model-a": {"input_price": "1e-3", "output_price": "1"}}}}, "pricing.prices"),
        ({"prices": {"cloud": {"model-a": {"input_price": "-1", "output_price": "1"}}}}, "pricing.prices"),
        ({"prices": {"cloud": {"model-a": {"input_price": 0.5, "output_price": "1"}}}}, "pricing.prices"),
        ({"prices": {"cloud": {"model-a": {"input_price": "1", "output_price": "1", "currency": "EUR"}}}}, "pricing.prices"),
        ({"prices": {"lab": {"small": {"input_price": "1", "output_price": "1"}}}}, "pricing.prices"),
        ({"prices": {"ghost": {"m": {"input_price": "1", "output_price": "1"}}}}, "pricing.prices"),
        ({"allow_unpriced": ["lab"]}, "pricing.allow_unpriced"),
        ({"prices": {"cloud": {}}}, "pricing.prices"),
    ],
)
def test_invalid_price_tables_are_refused_with_the_field(pricing: dict[str, Any], field: str) -> None:
    with pytest.raises(WorkspaceConfigError) as caught:
        _config(pricing)
    assert any(error["field"].startswith(field) for error in caught.value.errors)


def test_money_helpers_avoid_binary_floats() -> None:
    assert money(0.1) == Decimal("0.1")
    assert money(2.5) + money(0.1) == Decimal("2.6")
    assert money_text(Decimal("0.000000000001")) == "0.000000000001"
    assert money_text(Decimal("3")) == "3"
    with pytest.raises(TypeError):
        money(True)
