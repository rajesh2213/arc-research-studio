"""Preset catalog shape and parity with the Settings API."""

from __future__ import annotations

from providers.presets import PRESETS, preset_by_id, preset_catalog


def test_preset_catalog_has_required_fields() -> None:
    rows = preset_catalog()
    assert len(rows) == len(PRESETS)
    assert len(rows) == 12
    ids = set()
    for row in rows:
        assert row["id"] not in ids
        ids.add(row["id"])
        assert row["kind"] in ("openai_compatible", "anthropic", "gemini")
        assert row["locality"] in ("local", "remote")
        if row["kind"] in ("anthropic", "gemini"):
            assert row["suggested_structured_output"] is None
        else:
            assert row["suggested_structured_output"] in ("json_schema", "json_object")
        assert isinstance(row["credential_required"], bool)
        assert row["group"] in ("hosted", "local", "custom", "native")
        assert isinstance(row["note"], str) and row["note"]


def test_local_presets_prefer_json_object() -> None:
    for preset_id in ("ollama", "lm_studio", "vllm"):
        preset = preset_by_id(preset_id)
        assert preset is not None
        assert preset["locality"] == "local"
        assert preset["suggested_structured_output"] == "json_object"
        assert preset["default_base_url"].startswith("http://127.0.0.1")


def test_hosted_openai_allows_null_base_url() -> None:
    openai = preset_by_id("openai")
    assert openai is not None
    assert openai["default_base_url"] is None
    assert openai["credential_required"] is True


def test_native_presets_are_not_openai_compatible_gateways() -> None:
    anthropic = preset_by_id("anthropic_native")
    gemini = preset_by_id("gemini_native")
    openrouter = preset_by_id("openrouter")
    assert anthropic is not None and anthropic["kind"] == "anthropic" and anthropic["group"] == "native"
    assert gemini is not None and gemini["kind"] == "gemini" and gemini["group"] == "native"
    assert anthropic["suggested_structured_output"] is None
    assert gemini["suggested_structured_output"] is None
    assert openrouter is not None and openrouter["kind"] == "openai_compatible"
    assert openrouter["suggested_structured_output"] in ("json_schema", "json_object")
    assert "gateway" in openrouter["note"].lower() or "OpenAI-compatible" in openrouter["note"]
    assert "native" in anthropic["note"].lower()
    assert "native" in gemini["note"].lower()
    assert "structured_output" in anthropic["note"]
    assert "structured_output" in gemini["note"]