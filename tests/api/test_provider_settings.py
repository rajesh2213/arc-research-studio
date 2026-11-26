"""Provider settings, write-only credentials, and corpus metadata."""

from __future__ import annotations

import json
from pathlib import Path

from credentials.file_store import UserFileCredentialStore
from credentials.management import CredentialManager
from tests.api.test_local_api import _literature_config, _project, _server

_SECRET = "sk-test-secret-value-not-a-real-key"


class _AuthProbe:
    def check(self, name: str, *, kind: str, locality: str, models: list[str]) -> dict:
        return {"ok": False, "code": "auth"}


class OpenProtection:
    def prepare_directory(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    def create_private_file(self, path: Path) -> int:
        import os

        return os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)

    def verify_file(self, path: Path) -> None:
        return None


def test_provider_edits_routing_and_a_probe_failure(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    server.application._probe = _AuthProbe()
    try:
        _project(client, config=_literature_config())
        listed = client.get("/projects/lab-project/providers")
        assert listed.status_code == 200
        lab = listed.json()["providers"][0]
        assert lab["name"] == "lab"
        assert lab["status"] == "connectivity_not_checked"
        assert lab["credential"] is None
        invalid = client.put(
            "/projects/lab-project/providers/remote-lab",
            json={"kind": "openai_compatible", "locality": "remote", "base_url": "http://example.com/v1", "credential": _SECRET, "enabled": True},
        )
        assert invalid.status_code == 400
        assert _SECRET not in invalid.text
        saved = client.put(
            "/projects/lab-project/providers/remote-lab",
            json={"kind": "openai_compatible", "locality": "remote", "base_url": "https://models.example/v1", "credential": "lab-key", "enabled": False},
        )
        assert saved.status_code == 200, saved.text
        remote = next(item for item in saved.json()["providers"] if item["name"] == "remote-lab")
        assert remote["status"] == "disabled"
        checked = client.post("/projects/lab-project/providers/lab/test")
        assert checked.status_code == 200
        assert checked.json()["provider"]["failure"] == "auth"
        assert checked.json()["provider"]["status"] == "unavailable"
        route = client.put(
            "/projects/lab-project/routing",
            json={"role": "critic", "provider": "lab", "model": "local-7b"},
        )
        assert route.status_code == 200, route.text
        assert any(item["role"] == "critic" for item in route.json()["routing"])
        settings = client.get("/projects/lab-project/settings")
        assert settings.json()["execution"]["experiment_budget"] == 0
        assert "supervised_worker" in settings.json()["execution"]["unavailable_classes"]
        assert "A capability grant does not authorize experiment execution" in settings.text
    finally:
        server.stop()
        client.close()


def test_structured_output_persists_and_settings_include_presets(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        saved = client.put(
            "/projects/lab-project/providers/ollama",
            json={
                "kind": "openai_compatible",
                "locality": "local",
                "base_url": "http://127.0.0.1:11434/v1",
                "structured_output": "json_object",
                "enabled": True,
            },
        )
        assert saved.status_code == 200, saved.text
        ollama = next(item for item in saved.json()["providers"] if item["name"] == "ollama")
        assert ollama["structured_output"] == "json_object"
        settings = client.get("/projects/lab-project/settings")
        presets = settings.json().get("provider_presets") or []
        assert any(item.get("id") == "ollama" for item in presets)
        assert any(item.get("id") == "anthropic_native" and item.get("kind") == "anthropic" for item in presets)
        assert any(item.get("id") == "gemini_native" and item.get("kind") == "gemini" for item in presets)
        assert _SECRET not in settings.text
    finally:
        server.stop()
        client.close()


def test_native_anthropic_and_gemini_providers_save_without_structured_output(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        anth = client.put(
            "/projects/lab-project/providers/claude",
            json={
                "kind": "anthropic",
                "locality": "remote",
                "credential": "anth-key",
                "enabled": True,
                "models": {
                    "claude-test": {
                        "capabilities": ["text", "structured_json"],
                        "capability_provenance": {
                            "text": "provider_declared",
                            "structured_json": "provider_declared",
                        },
                    }
                },
            },
        )
        assert anth.status_code == 200, anth.text
        claude = next(item for item in anth.json()["providers"] if item["name"] == "claude")
        assert claude["kind"] == "anthropic"
        assert claude["structured_output"] is None
        assert "text" in claude["capability_registry"]["adapter_implements"]
        assert "tools" not in claude["capability_registry"]["adapter_implements"]
        gem = client.put(
            "/projects/lab-project/providers/gemini",
            json={"kind": "gemini", "locality": "remote", "credential": "gem-key", "enabled": True},
        )
        assert gem.status_code == 200, gem.text
        google = next(item for item in gem.json()["providers"] if item["name"] == "gemini")
        assert google["kind"] == "gemini"
        rejected = client.put(
            "/projects/lab-project/providers/bad-native",
            json={
                "kind": "anthropic",
                "locality": "remote",
                "credential": "anth-key",
                "structured_output": "json_schema",
                "enabled": True,
            },
        )
        assert rejected.status_code == 400
        assert _SECRET not in rejected.text
    finally:
        server.stop()
        client.close()


def test_model_capability_declarations_persist_and_appear_in_registry(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        client.put(
            "/projects/lab-project/routing",
            json={"role": "default", "provider": "lab", "model": "local-7b"},
        )
        saved = client.put(
            "/projects/lab-project/providers/lab",
            json={
                "kind": "openai_compatible",
                "locality": "local",
                "base_url": "http://127.0.0.1:8000/v1",
                "structured_output": "json_object",
                "enabled": True,
                "models": {
                    "local-7b": {
                        "capabilities": ["text", "structured_json"],
                        "capability_provenance": {
                            "text": "provider_declared",
                            "structured_json": "model_documented",
                        },
                    }
                },
            },
        )
        assert saved.status_code == 200, saved.text
        lab = next(item for item in saved.json()["providers"] if item["name"] == "lab")
        assert lab["models_config"]["local-7b"]["capability_provenance"]["structured_json"] == "model_documented"
        registry = lab["capability_registry"]
        assert "text" in registry["adapter_implements"]
        assert "tools" not in registry["adapter_implements"]
        model = next(item for item in registry["models"] if item["model"] == "local-7b")
        assert model["record_source"] == "operator_declared"
        assert model["capability_provenance"]["structured_json"] == "model_documented"
        assert "tools" in model["unknown_capabilities"]
        assert "streaming" not in model["model_capabilities"]
        assert _SECRET not in saved.text
                                                                                               
                                              
        again = client.put(
            "/projects/lab-project/providers/lab",
            json={
                "kind": "openai_compatible",
                "locality": "local",
                "base_url": "http://127.0.0.1:8000/v1",
                "structured_output": "json_object",
                "enabled": True,
                "models": {
                    "local-7b": {
                        "capabilities": ["text", "structured_json", "tools"],
                        "capability_provenance": {
                            "text": "provider_declared",
                            "structured_json": "provider_declared",
                            "tools": "provider_declared",
                        },
                    }
                },
            },
        )
        assert again.status_code == 200, again.text
        lab2 = next(item for item in again.json()["providers"] if item["name"] == "lab")
        assert "tools" in lab2["models_config"]["local-7b"]["capabilities"]
        assert "tools" not in lab2["capability_registry"]["adapter_implements"]
        tools_entry = next(
            item
            for item in next(m for m in lab2["capability_registry"]["models"] if m["model"] == "local-7b")["capabilities"]
            if item["capability"] == "tools"
        )
        assert tools_entry["status"] == "model_only"
    finally:
        server.stop()
        client.close()


def test_live_probe_without_injected_probe_uses_mockable_fetch(tmp_path: Path) -> None:
    import json as json_mod

    from providers.probe import OpenAICompatibleConnectivityProbe

    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        put = client.put(
            "/projects/lab-project/providers/local-http",
            json={
                "kind": "openai_compatible",
                "locality": "local",
                "base_url": "http://127.0.0.1:8000/v1",
                "enabled": True,
            },
        )
        assert put.status_code == 200, put.text

        def fetch(url: str, headers: dict[str, str], timeout: float) -> tuple[int, bytes]:
            assert _SECRET not in json_mod.dumps(headers)
            return 200, b'{"data":[{"id":"local-7b"}]}'

        config = server.application._workspace("lab-project").config
        server.application._probe = OpenAICompatibleConnectivityProbe(config.providers, None, fetch=fetch)
        checked = client.post("/projects/lab-project/providers/local-http/test")
        assert checked.status_code == 200
        body = checked.json()["provider"]
        assert body["status"] == "available"
        assert "Live check" in body["detail"]
        assert _SECRET not in checked.text
    finally:
        server.stop()
        client.close()


def test_credentials_are_write_only_and_a_file_store_survives_a_new_manager(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        stored = client.post("/credentials", json={"reference": "lab-key", "secret": _SECRET})
        assert stored.status_code == 200, stored.text
        assert stored.json()["configured"] is True
        assert _SECRET not in stored.text
        again = client.post("/credentials", json={"reference": "lab-key", "secret": _SECRET + "-next", "replace": True})
        assert again.status_code == 200 and again.json()["replaced"] is True
        assert _SECRET not in again.text
        status = client.get("/credentials/lab-key")
        assert status.json()["configured"] is True
        assert "secret" not in status.json()
        removed = client.delete("/credentials/lab-key")
        assert removed.status_code == 200 and removed.json()["deleted"] is True
    finally:
        server.stop()
        client.close()

    directory = tmp_path / "creds"
    first = CredentialManager(UserFileCredentialStore(directory, protection=OpenProtection()))
    assert first.store("lab-key", _SECRET).ok is True
    second = CredentialManager(UserFileCredentialStore(directory, protection=OpenProtection()))
    restored = second.status("lab-key")
    assert restored.ok is True and restored.configured is True
    assert _SECRET not in json.dumps(restored.model_dump())
    held = second._store.get("lab-key")
    assert held.reveal() == _SECRET


def test_corpus_registration_keeps_source_text_out_of_the_response(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        config = _literature_config()
        config["permissions"]["datasets"] = ["notes/a.txt"]
        _project(client, config=config)
        path = tmp_path / "projects" / "lab-project" / "notes"
        path.mkdir(parents=True)
        (path / "a.txt").write_text("Private corpus sentence.", encoding="utf-8")
        registered = client.post("/projects/lab-project/corpus", json={"path": "notes/a.txt"})
        assert registered.status_code == 200, registered.text
        assert "Private corpus sentence." not in registered.text
        listed = client.get("/projects/lab-project/corpus")
        assert listed.status_code == 200
        document_id = listed.json()["documents"][0]["document_id"]
        found = client.get("/projects/lab-project/corpus", params={"q": "Private"})
        assert found.status_code == 200
        assert "Private corpus sentence." not in found.text
        assert found.json()["results"][0]["text_included"] is False
        removed = client.delete(f"/projects/lab-project/corpus/{document_id}")
        assert removed.status_code == 200
        assert (path / "a.txt").is_file()
    finally:
        server.stop()
        client.close()
