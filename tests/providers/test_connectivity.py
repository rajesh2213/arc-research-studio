"""MP-04 status rules. No socket and no credential value."""

from __future__ import annotations

from providers.connectivity import describe_provider


class _Provider:
    def __init__(self, **values: object) -> None:
        self.kind = values.get("kind", "openai_compatible")
        self.locality = values.get("locality", "local")
        self.credential = values.get("credential")
        self.base_url = values.get("base_url", "http://127.0.0.1:8000/v1")


def test_a_configured_name_is_not_available() -> None:
    view = describe_provider("local", _Provider(credential="lab-key"), granted=True, credential_configured=True, models=["qwen"], probe=None)
    assert view["configured"] is True
    assert view["status"] == "connectivity_not_checked"
    assert view["status"] != "available"
    assert "lab-key" == view["credential"]
    assert "secret" not in view["detail"]


def test_missing_and_unreadable_credentials_are_distinct() -> None:
    missing = describe_provider("local", _Provider(credential="lab-key"), granted=True, credential_configured=False, models=[], probe=None)
    unread = describe_provider("local", _Provider(credential="lab-key"), granted=True, credential_configured=None, models=[], probe=None)
    assert missing["status"] == "credential_missing" and missing["failure"] == "auth"
    assert unread["status"] == "credential_unavailable" and unread["failure"] == "auth"


def test_a_probe_reports_typed_failures_without_becoming_a_network_call() -> None:
    class Probe:
        def check(self, name: str, *, kind: str, locality: str, models: list[str]) -> dict:
            assert name == "local"
            return {"ok": False, "code": "model_missing"}

    view = describe_provider("local", _Provider(), granted=True, credential_configured=True, models=["qwen"], probe=Probe())
    assert view["status"] == "unavailable"
    assert view["failure"] == "model_missing"


def test_an_ungranted_provider_stays_disabled() -> None:
    view = describe_provider("local", _Provider(), granted=False, credential_configured=True, models=[], probe=None)
    assert view["status"] == "disabled"


def test_probe_success_uses_live_detail() -> None:
    class Probe:
        def check(self, name: str, *, kind: str, locality: str, models: list[str]) -> dict:
            return {"ok": True, "models": ["a"], "detail": "Live check listed models from the endpoint."}

    view = describe_provider("local", _Provider(), granted=True, credential_configured=True, models=[], probe=Probe())
    assert view["status"] == "available"
    assert view["detail"].startswith("Live check")
    assert "secret" not in view["detail"].lower()


def test_openai_compatible_probe_with_mocked_fetch() -> None:
    import json

    from config.workspace import ProviderConfig
    from providers.probe import OpenAICompatibleConnectivityProbe

    providers = {
        "local": ProviderConfig(
            kind="openai_compatible",
            locality="local",
            base_url="http://127.0.0.1:8000/v1",
        )
    }

    def fetch(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
        assert url.endswith("/models")
        assert "Authorization" not in headers or headers["Authorization"].startswith("Bearer ")
        assert "sk-" not in json.dumps(headers)
        return 200, b'{"data":[{"id":"llama"}]}'

    probe = OpenAICompatibleConnectivityProbe(providers, credentials=None, fetch=fetch)
    ok = probe.check("local", kind="openai_compatible", locality="local", models=["llama"])
    assert ok["ok"] is True
    missing = probe.check("local", kind="openai_compatible", locality="local", models=["missing-model"])
    assert missing["ok"] is False and missing["code"] == "model_missing"

    def auth_fail(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
        return 401, b'{"error":"bad key"}'

    auth_probe = OpenAICompatibleConnectivityProbe(providers, credentials=None, fetch=auth_fail)
    denied = auth_probe.check("local", kind="openai_compatible", locality="local", models=[])
    assert denied["code"] == "auth"
    assert "sk-" not in denied["detail"]


def test_anthropic_and_gemini_probes_use_native_endpoints() -> None:
    import json

    from config.workspace import ProviderConfig
    from credentials import InMemoryCredentialStore, CredentialResolver
    from providers.probe import OpenAICompatibleConnectivityProbe

    store = InMemoryCredentialStore()
    store.put("anth-key", "fake-ANTH-probe-1")
    store.put("gem-key", "fake-GEM-probe-1")
    resolver = CredentialResolver(store)
    providers = {
        "anth": ProviderConfig(kind="anthropic", locality="remote", credential="anth-key"),
        "gem": ProviderConfig(kind="gemini", locality="remote", credential="gem-key"),
    }
    seen: list[str] = []

    def fetch(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
        seen.append(url)
        assert "sk-" not in json.dumps(headers)
        if "anthropic" in url or url.endswith("/v1/models"):
            assert headers.get("x-api-key") == "fake-ANTH-probe-1"
            assert headers.get("anthropic-version")
            return 200, b'{"data":[{"id":"claude-test"}]}'
        assert headers.get("x-goog-api-key") == "fake-GEM-probe-1"
        return 200, b'{"models":[{"name":"models/gemini-test"}]}'

    probe = OpenAICompatibleConnectivityProbe(providers, credentials=resolver, fetch=fetch)
    anth = probe.check("anth", kind="anthropic", locality="remote", models=["claude-test"])
    gem = probe.check("gem", kind="gemini", locality="remote", models=["gemini-test"])
    assert anth["ok"] is True
    assert gem["ok"] is True
    assert any("/v1/models" in item for item in seen)
    assert any("/v1beta/models" in item for item in seen)
    assert "structured_json" not in anth["detail"].lower() or "does not record" in anth["detail"]
