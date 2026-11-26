"""Catalog of provider presets for workspace configuration.

Presets are defaults only: the saved workspace file is authoritative. Local
inference servers (Ollama, LM Studio, vLLM) often reject ``json_schema``
response_format; use ``json_object`` there and validate in ARC (see
``OpenAICompatibleProvider``). Hosted APIs with native schema support should
prefer ``json_schema``.

Native Anthropic / Gemini presets use dedicated kinds — they are **not**
OpenAI-compatible gateways. OpenRouter remains ``openai_compatible``.
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict

StructuredOutput = Literal["json_schema", "json_object"]
Locality = Literal["local", "remote"]
ProviderKind = Literal["openai_compatible", "anthropic", "gemini"]


class ProviderPreset(TypedDict):
    id: str
    label: str
    locality: Locality
    kind: ProviderKind
    default_base_url: str | None
    # OpenAI-compatible modes only. Native anthropic/gemini use protocol extraction — None.
    suggested_structured_output: StructuredOutput | None
    credential_required: bool
    note: str
    group: Literal["hosted", "local", "custom", "native"]


PRESETS: tuple[ProviderPreset, ...] = (
    {
        "id": "openai",
        "label": "OpenAI",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": None,
        "suggested_structured_output": "json_schema",
        "credential_required": True,
        "group": "hosted",
        "note": "Hosted direct API. Default base URL is the official OpenAI v1 endpoint when unset.",
    },
    {
        "id": "anthropic_native",
        "label": "Anthropic (native)",
        "locality": "remote",
        "kind": "anthropic",
        "default_base_url": None,
        "suggested_structured_output": None,
        "credential_required": True,
        "group": "native",
        "note": (
            "Direct Anthropic Messages API (native protocol). "
            "Not an OpenAI-compatible gateway — use OpenRouter for gateway routes. "
            "OpenAI structured_output modes do not apply."
        ),
    },
    {
        "id": "gemini_native",
        "label": "Gemini (native)",
        "locality": "remote",
        "kind": "gemini",
        "default_base_url": None,
        "suggested_structured_output": None,
        "credential_required": True,
        "group": "native",
        "note": (
            "Direct Google Gemini generateContent API (native protocol). "
            "Not an OpenAI-compatible gateway — use OpenRouter for gateway routes. "
            "OpenAI structured_output modes do not apply."
        ),
    },
    {
        "id": "openrouter",
        "label": "OpenRouter",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": "https://openrouter.ai/api/v1",
        "suggested_structured_output": "json_schema",
        "credential_required": True,
        "group": "hosted",
        "note": "Hosted multi-model gateway (OpenAI-compatible); one key routes to many upstream models including Anthropic/Gemini proxies.",
    },
    {
        "id": "deepseek",
        "label": "DeepSeek",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": "https://api.deepseek.com/v1",
        "suggested_structured_output": "json_schema",
        "credential_required": True,
        "group": "hosted",
        "note": "Hosted DeepSeek API (OpenAI-compatible chat completions).",
    },
    {
        "id": "groq",
        "label": "Groq",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": "https://api.groq.com/openai/v1",
        "suggested_structured_output": "json_schema",
        "credential_required": True,
        "group": "hosted",
        "note": "Hosted Groq inference (OpenAI-compatible).",
    },
    {
        "id": "together",
        "label": "Together",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": "https://api.together.xyz/v1",
        "suggested_structured_output": "json_schema",
        "credential_required": True,
        "group": "hosted",
        "note": "Hosted Together AI API.",
    },
    {
        "id": "fireworks",
        "label": "Fireworks",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": "https://api.fireworks.ai/inference/v1",
        "suggested_structured_output": "json_schema",
        "credential_required": True,
        "group": "hosted",
        "note": "Hosted Fireworks AI inference API.",
    },
    {
        "id": "custom_openai_compatible",
        "label": "Custom OpenAI-compatible",
        "locality": "remote",
        "kind": "openai_compatible",
        "default_base_url": None,
        "suggested_structured_output": "json_schema",
        "credential_required": False,
        "group": "custom",
        "note": "Any remote OpenAI-compatible HTTPS endpoint; you supply base URL and optional credential.",
    },
    {
        "id": "ollama",
        "label": "Ollama",
        "locality": "local",
        "kind": "openai_compatible",
        "default_base_url": "http://127.0.0.1:11434/v1",
        "suggested_structured_output": "json_object",
        "credential_required": False,
        "group": "local",
        "note": "Local Ollama on loopback. Prefer json_object; Ollama often lacks json_schema response_format.",
    },
    {
        "id": "lm_studio",
        "label": "LM Studio",
        "locality": "local",
        "kind": "openai_compatible",
        "default_base_url": "http://127.0.0.1:1234/v1",
        "suggested_structured_output": "json_object",
        "credential_required": False,
        "group": "local",
        "note": "Local LM Studio server. Prefer json_object when the loaded model rejects JSON schema mode.",
    },
    {
        "id": "vllm",
        "label": "vLLM",
        "locality": "local",
        "kind": "openai_compatible",
        "default_base_url": "http://127.0.0.1:8000/v1",
        "suggested_structured_output": "json_object",
        "credential_required": False,
        "group": "local",
        "note": "Local vLLM OpenAI server. json_object is safer unless you enabled guided JSON schema.",
    },
)


def preset_catalog() -> list[dict[str, Any]]:
    """Public preset rows for the settings API (same fields as ``PRESETS``)."""
    return [dict(item) for item in PRESETS]


def preset_by_id(preset_id: str) -> ProviderPreset | None:
    for item in PRESETS:
        if item["id"] == preset_id:
            return item
    return None