"""M3: ProviderConfig kinds, validation, and fail-closed compose factory."""

from __future__ import annotations

import pytest

from config.workspace import WorkspaceConfigError, validate_config
from runtime.compose import RuntimeCompositionError


def _base(**provider: object) -> dict:
    return {
        "schema_version": 1,
        "providers": {"p": provider},
        "routing": {"default": {"provider": "p", "model": "m1"}},
        "permissions": {"providers": ["p"], "provider_data": {"p": ["research_question"]}},
        "budgets": {"max_spend_usd": 1.0, "max_retries": 1},
    }


def test_provider_config_accepts_anthropic_and_gemini() -> None:
    for kind in ("anthropic", "gemini"):
        config = validate_config(_base(kind=kind, locality="remote", credential="api-key"))
        assert config.providers["p"].kind == kind


def test_native_kinds_reject_openai_structured_output_modes() -> None:
    with pytest.raises(WorkspaceConfigError) as exc:
        validate_config(
            _base(
                kind="anthropic",
                locality="remote",
                credential="api-key",
                structured_output="json_schema",
            )
        )
    assert any(item["field"] == "providers.p.structured_output" for item in exc.value.errors)


def test_local_native_requires_base_url() -> None:
    with pytest.raises(WorkspaceConfigError) as exc:
        validate_config(_base(kind="gemini", locality="local", credential=None))
    assert any(item["field"] == "providers.p.base_url" for item in exc.value.errors)


def test_compose_factory_refuses_unknown_kind_without_openai_fallback() -> None:
    from runtime.compose import ResearchRuntime

    class FakeDeclared:
        kind = "litellm_proxy"
        locality = "remote"
        credential = None
        base_url = "https://example.test"

    class FakeWorkspace:
        config = type("C", (), {"providers": {"bad": FakeDeclared()}})()

    runtime = object.__new__(ResearchRuntime)
    runtime.workspace = FakeWorkspace()
    runtime.authorizer = None
    runtime.credential_resolver = None
    runtime._scripts = {}
    runtime._targets = {("bad", "m"): (None, None)}

    with pytest.raises(RuntimeCompositionError, match="unsupported kind"):
        ResearchRuntime._build_providers(runtime, None)
