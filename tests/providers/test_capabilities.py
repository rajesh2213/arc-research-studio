"""M2: model capability registry, provenance, and adapter honesty."""

from __future__ import annotations

from typing import Any

import pytest

from agents.research_schemas import ResearchPlan
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable
from config.workspace import validate_config
from permissions import PermissionAuthorizer, PermissionPolicy
from providers import (
    ADAPTER_IMPLEMENTS,
    MODEL_CAPABILITIES,
    ModelIdentity,
    ScriptedModelProvider,
    ScriptedResponse,
    Usage,
    adapter_implements,
    capability_path_problem,
)
from providers.capabilities import (
    capability_refusal_message,
    describe_provider_capabilities,
    effective_model_capabilities,
)
from providers.connectivity import describe_provider
from providers.routing import ModelRouter, RoutingFailed

_PLAN = ResearchPlan(subquestions=["q"], search_queries=["q"], required_evidence=["e"])
_USAGE = Usage("reported", 20, 10, 30)
_IDENTITY = ModelIdentity(provider="lab", kind="scripted", model="local-7b", locality="local", context_length=50_000)


def _config(models: dict[str, Any] | None = None) -> Any:
    provider: dict[str, Any] = {
        "kind": "openai_compatible",
        "locality": "local",
        "base_url": "http://127.0.0.1:8000/v1",
        "structured_output": "json_object",
    }
    if models is not None:
        provider["models"] = models
    return validate_config(
        {
            "schema_version": 1,
            "providers": {"lab": provider},
            "routing": {"default": {"provider": "lab", "model": "local-7b"}},
            "permissions": {"providers": ["lab"], "provider_data": {"lab": ["research_question"]}},
            "budgets": {"max_spend_usd": 1.0, "max_retries": 2},
        }
    )


def test_adapter_declarations_are_honest() -> None:
    assert adapter_implements("openai_compatible") == frozenset({"text", "structured_json"})
    assert adapter_implements("scripted") == frozenset({"text", "structured_json"})
    assert adapter_implements("anthropic") == frozenset({"text", "structured_json"})
    assert adapter_implements("gemini") == frozenset({"text", "structured_json"})
    assert set(ADAPTER_IMPLEMENTS) == {"openai_compatible", "scripted", "anthropic", "gemini"}
    for kind, caps in ADAPTER_IMPLEMENTS.items():
        assert caps <= frozenset(MODEL_CAPABILITIES)
        assert "tools" not in caps
        assert "streaming" not in caps
        assert "vision" not in caps
        assert "embeddings" not in caps
        assert "rerank" not in caps
        assert kind in ("openai_compatible", "scripted", "anthropic", "gemini")


def test_provider_instances_expose_adapter_implements() -> None:
    provider = ScriptedModelProvider([], identity=_IDENTITY)
    assert provider.adapter_implements == frozenset({"text", "structured_json"})


def test_adapter_default_allows_structured_path_without_operator_record() -> None:
    config = _config()
    caps, source = effective_model_capabilities(
        kind="openai_compatible",
        provider_config=config.providers["lab"],
        model="local-7b",
    )
    assert source == "adapter_default"
    assert caps == {"text": "provider_declared", "structured_json": "provider_declared"}
    assert capability_path_problem(
        kind="openai_compatible",
        provider_config=config.providers["lab"],
        model="local-7b",
    ) is None


def test_operator_declaration_is_distinct_and_gates_extra_caps() -> None:
    config = _config(
        {
            "local-7b": {
                "capabilities": ["text", "structured_json"],
                "capability_provenance": {
                    "text": "model_documented",
                    "structured_json": "provider_declared",
                },
            }
        }
    )
    caps, source = effective_model_capabilities(
        kind="openai_compatible",
        provider_config=config.providers["lab"],
        model="local-7b",
    )
    assert source == "operator_declared"
    assert caps["text"] == "model_documented"
    assert capability_path_problem(
        kind="openai_compatible",
        provider_config=config.providers["lab"],
        model="local-7b",
        required=frozenset({"tools"}),
    ) == "adapter_lacks_capability"
    assert capability_path_problem(
        kind="openai_compatible",
        provider_config=config.providers["lab"],
        model="local-7b",
        required=frozenset({"vision"}),
    ) == "adapter_lacks_capability"


def test_empty_operator_record_does_not_invent_capabilities() -> None:
    config = _config({"local-7b": {"capabilities": [], "capability_provenance": {}}})
    caps, source = effective_model_capabilities(
        kind="openai_compatible",
        provider_config=config.providers["lab"],
        model="local-7b",
    )
    assert source == "operator_declared"
    assert caps == {}
    assert (
        capability_path_problem(
            kind="openai_compatible",
            provider_config=config.providers["lab"],
            model="local-7b",
        )
        == "capability_not_on_model"
    )


def test_connectivity_success_does_not_claim_structured_or_tools() -> None:
    class Probe:
        def check(self, name: str, *, kind: str, locality: str, models: list[str]) -> dict:
            return {"ok": True, "models": ["local-7b"], "detail": "Live check listed models from the endpoint."}

    config = _config()
    view = describe_provider(
        "lab",
        config.providers["lab"],
        granted=True,
        credential_configured=True,
        models=["local-7b"],
        probe=Probe(),
    )
    assert view["status"] == "available"
    assert "structured_json" in view["detail"]
    assert "tools" in view["detail"]
    registry = view["capability_registry"]
    assert "structured_json" in registry["connectivity_vs_capabilities"].lower() or "Connectivity" in registry["connectivity_vs_capabilities"]
    model_view = registry["models"][0]
    assert "tools" in model_view["unknown_capabilities"]
    assert "streaming" in model_view["unknown_capabilities"]
                                                                         
    assert "tools" not in model_view["model_capabilities"]
    assert "streaming" not in model_view["model_capabilities"]


def test_router_refuses_incomplete_capability_path_without_fallback() -> None:
    config = validate_config(
        {
            "schema_version": 1,
            "providers": {
                "lab": {
                    "kind": "openai_compatible",
                    "locality": "local",
                    "base_url": "http://127.0.0.1:8000/v1",
                    "models": {
                        "local-7b": {
                            "capabilities": ["text"],
                            "capability_provenance": {"text": "provider_declared"},
                        }
                    },
                }
            },
            "routing": {
                "planner": {
                    "provider": "lab",
                    "model": "local-7b",
                    "fallbacks": [{"provider": "lab", "model": "other"}],
                    "fallback_on": ["timeout"],
                }
            },
            "permissions": {"providers": ["lab"], "provider_data": {"lab": ["research_question"]}},
            "budgets": {"max_spend_usd": 1.0, "max_retries": 2},
        }
    )
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config))
    provider = ScriptedModelProvider(
        [ScriptedResponse(_PLAN, usage=_USAGE)],
        identity=_IDENTITY,
        authorizer=authorizer,
    )
    router = ModelRouter(config, [provider], budget=budget, authorizer=authorizer)
    with pytest.raises(RoutingFailed) as caught:
        router.generate("planner", ResearchPlan, {"question": "q"})
    assert caught.value.reason == "capability_not_on_model"
    assert provider.remaining == 1
    assert "structured_json" in caught.value.message


def test_router_keeps_structured_generation_on_adapter_default() -> None:
    config = _config()
    authorizer = PermissionAuthorizer(PermissionPolicy(config))
    budget = BudgetManager(RunBudget.from_config(config.budgets), prices=PriceTable.from_config(config))
    provider = ScriptedModelProvider(
        [ScriptedResponse(_PLAN, usage=_USAGE)],
        identity=_IDENTITY,
        authorizer=authorizer,
    )
    router = ModelRouter(config, [provider], budget=budget, authorizer=authorizer)
    result = router.generate("default", ResearchPlan, {"question": "q"})
    assert result.output == _PLAN


def test_describe_provider_capabilities_marks_operator_vs_default() -> None:
    config = _config(
        {
            "local-7b": {
                "capabilities": ["text", "structured_json"],
                "capability_provenance": {
                    "text": "arc_integration_tested",
                    "structured_json": "arc_integration_tested",
                },
            }
        }
    )
    section = describe_provider_capabilities("lab", config.providers["lab"], models=["local-7b"])
    assert section["models"][0]["record_source"] == "operator_declared"
    assert section["models"][0]["capability_provenance"]["text"] == "arc_integration_tested"
    assert "sk-" not in str(section)


def test_refusal_message_never_embeds_secrets() -> None:
    message = capability_refusal_message(
        "adapter_lacks_capability",
        provider="lab",
        model="local-7b",
        required=frozenset({"tools"}),
    )
    assert "lab/local-7b" in message
    assert "tools" in message
    assert "sk-" not in message


def test_native_kinds_have_valid_structured_path_defaults() -> None:
    from providers.capabilities import structured_path_config_valid

    for kind in ("anthropic", "gemini"):
        config = validate_config(
            {
                "schema_version": 1,
                "providers": {
                    "native": {
                        "kind": kind,
                        "locality": "remote",
                        "credential": "api-key",
                    }
                },
                "routing": {"default": {"provider": "native", "model": "model-1"}},
                "permissions": {
                    "providers": ["native"],
                    "provider_data": {"native": ["research_question"]},
                },
                "budgets": {"max_spend_usd": 1.0, "max_retries": 2},
            }
        )
        assert structured_path_config_valid(kind, config.providers["native"]) is True
        caps, source = effective_model_capabilities(
            kind=kind,
            provider_config=config.providers["native"],
            model="model-1",
        )
        assert source == "adapter_default"
        assert caps == {"text": "provider_declared", "structured_json": "provider_declared"}
        assert capability_path_problem(
            kind=kind,
            provider_config=config.providers["native"],
            model="model-1",
        ) is None


def test_unknown_kind_has_empty_adapter_implements() -> None:
    assert adapter_implements("litellm") == frozenset()
