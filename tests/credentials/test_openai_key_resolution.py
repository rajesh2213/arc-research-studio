"""MP-02: OpenAI key resolution without unintended OPENAI_API_KEY fallback."""

from __future__ import annotations

import pytest

from credentials import (
    ALLOW_ENV_FLAG,
    DEFAULT_OPENAI_REFERENCE,
    CredentialManager,
    CredentialResolver,
    InMemoryCredentialStore,
    OpenAIKeyUnavailable,
    resolve_openai_api_key,
)
from credentials.openai_key import env_fallback_allowed


def test_settings_no_longer_binds_openai_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-appear-in-settings")
    from config.settings import Settings, clear_settings_cache, get_settings

    clear_settings_cache()
    settings = Settings(_env_file=None)
    assert "openai_api_key" not in Settings.model_fields
    assert get_settings().model_dump().get("openai_api_key") is None
    clear_settings_cache()


def test_env_key_is_ignored_without_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-planted-legacy-key")
    monkeypatch.delenv(ALLOW_ENV_FLAG, raising=False)
    with pytest.raises(OpenAIKeyUnavailable):
        resolve_openai_api_key()
    assert env_fallback_allowed() is False


def test_opt_in_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-opt-in-only")
    monkeypatch.setenv(ALLOW_ENV_FLAG, "1")
    assert resolve_openai_api_key() == "sk-opt-in-only"


def test_credential_manager_store_resolves_without_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv(ALLOW_ENV_FLAG, raising=False)
    store = InMemoryCredentialStore()
    manager = CredentialManager(store)
    stored = manager.store(DEFAULT_OPENAI_REFERENCE, "sk-from-store")
    assert stored.ok is True
    assert "sk-from-store" not in repr(stored)
    resolver = CredentialResolver(store)
    assert resolve_openai_api_key(credentials=resolver) == "sk-from-store"


def test_explicit_api_key_wins_and_errors_omit_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-should-lose")
    monkeypatch.delenv(ALLOW_ENV_FLAG, raising=False)
    assert resolve_openai_api_key(api_key="sk-explicit") == "sk-explicit"
    with pytest.raises(OpenAIKeyUnavailable) as raised:
        resolve_openai_api_key()
    assert "sk-env-should-lose" not in str(raised.value)
    assert "sk-explicit" not in str(raised.value)


def test_openai_adapter_uses_resolver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv(ALLOW_ENV_FLAG, raising=False)
    store = InMemoryCredentialStore()
    CredentialManager(store).store(DEFAULT_OPENAI_REFERENCE, "sk-adapter")
    from agents.openai_adapter import OpenAIAdapter

    class _Client:
        def __init__(self, *, api_key: str) -> None:
            self.api_key = api_key

    monkeypatch.setattr("openai.OpenAI", _Client)
    adapter = OpenAIAdapter(credentials=CredentialResolver(store), model_name="gpt-test")
    assert adapter.client.api_key == "sk-adapter"


def test_openai_adapter_refuses_bare_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-bare-env")
    monkeypatch.delenv(ALLOW_ENV_FLAG, raising=False)
    from agents.openai_adapter import OpenAIAdapter

    with pytest.raises(ValueError, match="OpenAI API key is not configured"):
        OpenAIAdapter(model_name="gpt-test")
