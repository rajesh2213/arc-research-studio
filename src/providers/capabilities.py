"""Model capability registry and provenance (M2).

Distinguishes **model** capabilities (recorded with provenance) from
**adapter-implemented** capabilities (what ARC's provider kind actually
supports). Routing may use a model for a required capability only when all of:

1. the model record includes the capability
2. the adapter implements it
3. provenance meets policy
4. provider config is valid for that path

Connectivity success (``GET /models``) never implies ``structured_json``,
``tools``, or ``streaming``. Capabilities are never inferred from model names.
"""

from __future__ import annotations

from typing import Any, Literal

ModelCapabilityName = Literal[
    "text",
    "structured_json",
    "tools",
    "streaming",
    "vision",
    "embeddings",
    "rerank",
]
MODEL_CAPABILITIES: tuple[ModelCapabilityName, ...] = (
    "text",
    "structured_json",
    "tools",
    "streaming",
    "vision",
    "embeddings",
    "rerank",
)
MODEL_CAPABILITY_SET = frozenset(MODEL_CAPABILITIES)

ProvenanceClass = Literal[
    "provider_declared",
    "model_documented",
    "endpoint_probed",
    "arc_integration_tested",
]
PROVENANCE_CLASSES: tuple[ProvenanceClass, ...] = (
    "provider_declared",
    "model_documented",
    "endpoint_probed",
    "arc_integration_tested",
)
PROVENANCE_SET = frozenset(PROVENANCE_CLASSES)

# Graph structured-generation roles require these. Never tools/streaming/etc.
STRUCTURED_GENERATION_CAPABILITIES: frozenset[ModelCapabilityName] = frozenset({"text", "structured_json"})

# Provenance accepted for routing today (any recorded class).
DEFAULT_ACCEPTED_PROVENANCE: frozenset[ProvenanceClass] = frozenset(PROVENANCE_CLASSES)

# Honest adapter declarations: only what the ModelProvider path implements.
ADAPTER_IMPLEMENTS: dict[str, frozenset[ModelCapabilityName]] = {
    "openai_compatible": frozenset({"text", "structured_json"}),
    "scripted": frozenset({"text", "structured_json"}),
    "anthropic": frozenset({"text", "structured_json"}),
    "gemini": frozenset({"text", "structured_json"}),
}


def adapter_implements(kind: str) -> frozenset[ModelCapabilityName]:
    """Capabilities ARC's adapter for ``kind`` actually implements. Empty when unknown."""
    return ADAPTER_IMPLEMENTS.get(kind, frozenset())


def role_required_capabilities(role: str | None = None) -> frozenset[ModelCapabilityName]:
    """Capabilities required to serve a research-graph role via structured generation."""
    del role  # All current graph roles use the same structured path.
    return STRUCTURED_GENERATION_CAPABILITIES


def _record_map(provider_config: Any, model: str) -> dict[ModelCapabilityName, ProvenanceClass] | None:
    """Explicit operator/workspace model capability map, or None when unrecorded."""
    models = getattr(provider_config, "models", None) or {}
    entry = models.get(model) if isinstance(models, dict) else None
    if entry is None:
        return None
    capabilities = list(getattr(entry, "capabilities", None) or [])
    provenance = dict(getattr(entry, "capability_provenance", None) or {})
    if not capabilities and not provenance:
        return {}
    out: dict[ModelCapabilityName, ProvenanceClass] = {}
    for name in capabilities:
        if name not in MODEL_CAPABILITY_SET:
            continue
        prov = provenance.get(name)
        if prov in PROVENANCE_SET:
            out[name] = prov  # type: ignore[assignment]
    return out


def effective_model_capabilities(
    *,
    kind: str,
    provider_config: Any,
    model: str,
) -> tuple[dict[ModelCapabilityName, ProvenanceClass], str]:
    """Resolved model capabilities and how they were obtained.

    Returns ``(capability→provenance, source)`` where ``source`` is
    ``operator_declared``, ``adapter_default``, or ``unrecorded``.

    ``adapter_default`` applies only for ``text`` / ``structured_json`` when the
    adapter implements them and provider config is valid for structured
    generation. It never invents tools, streaming, vision, embeddings, or rerank.
    """
    explicit = _record_map(provider_config, model)
    if explicit is not None:
        return explicit, "operator_declared"
    implemented = adapter_implements(kind)
    if not structured_path_config_valid(kind, provider_config):
        return {}, "unrecorded"
    defaults = {
        name: "provider_declared"  # type: ignore[misc]
        for name in STRUCTURED_GENERATION_CAPABILITIES
        if name in implemented
    }
    if defaults:
        return defaults, "adapter_default"
    return {}, "unrecorded"


def structured_path_config_valid(kind: str, provider_config: Any) -> bool:
    """Whether provider config can support ARC's structured-generation path."""
    if kind == "scripted":
        return True
    locality = getattr(provider_config, "locality", None)
    base_url = getattr(provider_config, "base_url", None)
    if locality == "local" and not base_url:
        return False
    if kind == "openai_compatible":
        mode = getattr(provider_config, "structured_output", None)
        if mode is None:
            mode = "json_schema"
        if mode not in ("json_schema", "json_object"):
            return False
        return True
    if kind in ("anthropic", "gemini"):
        # Native adapters ignore OpenAI structured_output modes; locality/base_url rules above.
        return True
    return False


def capability_path_problem(
    *,
    kind: str,
    provider_config: Any,
    model: str,
    required: frozenset[ModelCapabilityName] | set[ModelCapabilityName] | None = None,
    accepted_provenance: frozenset[ProvenanceClass] | None = None,
) -> str | None:
    """Why a capability path is incomplete, or None when routing may proceed.

    Refusal codes (stable strings for routing events):
    ``capability_not_recorded``, ``capability_not_on_model``,
    ``adapter_lacks_capability``, ``provenance_insufficient``,
    ``config_invalid_for_capability``.
    """
    needed = frozenset(required if required is not None else STRUCTURED_GENERATION_CAPABILITIES)
    if not needed:
        return None
    accepted = accepted_provenance if accepted_provenance is not None else DEFAULT_ACCEPTED_PROVENANCE
    implemented = adapter_implements(kind)
    caps, source = effective_model_capabilities(kind=kind, provider_config=provider_config, model=model)
    if source == "unrecorded":
        return "capability_not_recorded"
    if not structured_path_config_valid(kind, provider_config) and needed & STRUCTURED_GENERATION_CAPABILITIES:
        return "config_invalid_for_capability"
    for name in sorted(needed):
        if name not in implemented:
            return "adapter_lacks_capability"
        if name not in caps:
            return "capability_not_on_model"
        if caps[name] not in accepted:
            return "provenance_insufficient"
    return None


def capability_refusal_message(
    code: str,
    *,
    provider: str,
    model: str,
    required: frozenset[ModelCapabilityName] | set[ModelCapabilityName] | None = None,
) -> str:
    needed = ", ".join(sorted(required if required is not None else STRUCTURED_GENERATION_CAPABILITIES))
    label = f"{provider}/{model}"
    messages = {
        "capability_not_recorded": (
            f"{label} has no recorded model capabilities for required path [{needed}]; "
            "declare them in Settings (connectivity success is not a capability claim)"
        ),
        "capability_not_on_model": f"{label} is missing a required model capability in [{needed}]",
        "adapter_lacks_capability": (
            f"the ARC adapter for {label} does not implement a required capability in [{needed}]"
        ),
        "provenance_insufficient": f"{label} provenance does not meet policy for required capabilities [{needed}]",
        "config_invalid_for_capability": f"{label} provider configuration is not valid for the required capability path",
    }
    return messages.get(code, f"{label} cannot serve required capabilities [{needed}] ({code})")


def describe_model_capability_view(
    *,
    provider_name: str,
    kind: str,
    provider_config: Any,
    model: str,
) -> dict[str, Any]:
    """Compact public view for Settings. Never includes secrets."""
    implemented = sorted(adapter_implements(kind))
    caps, source = effective_model_capabilities(kind=kind, provider_config=provider_config, model=model)
    recorded = sorted(caps)
    unknowns = [name for name in MODEL_CAPABILITIES if name not in caps]
    entries = [
        {
            "capability": name,
            "on_model": name in caps,
            "adapter_implements": name in adapter_implements(kind),
            "provenance": caps.get(name),
            "status": _status(name, caps, kind),
            "source": source if name in caps else "unknown",
        }
        for name in MODEL_CAPABILITIES
    ]
    return {
        "provider": provider_name,
        "model": model,
        "kind": kind,
        "adapter_implements": implemented,
        "model_capabilities": recorded,
        "capability_provenance": {name: caps[name] for name in recorded},
        "record_source": source,
        "unknown_capabilities": unknowns,
        "capabilities": entries,
        "structured_path_valid": structured_path_config_valid(kind, provider_config),
        "note": (
            "Operator declarations are distinct from probed or integration-tested results. "
            "A successful /models connectivity check does not imply structured_json, tools, or streaming."
        ),
    }


def _status(
    name: ModelCapabilityName,
    caps: dict[ModelCapabilityName, ProvenanceClass],
    kind: str,
) -> str:
    on_model = name in caps
    on_adapter = name in adapter_implements(kind)
    if on_model and on_adapter:
        return "routable"
    if on_model and not on_adapter:
        return "model_only"
    if not on_model and on_adapter:
        return "adapter_only"
    return "unsupported"


def describe_provider_capabilities(
    name: str,
    provider_config: Any,
    *,
    models: list[str],
) -> dict[str, Any]:
    """Capability section attached to a provider status row."""
    kind = getattr(provider_config, "kind", "")
    implemented = sorted(adapter_implements(kind))
    model_views = [
        describe_model_capability_view(
            provider_name=name,
            kind=kind,
            provider_config=provider_config,
            model=model,
        )
        for model in models
    ]
    return {
        "adapter_implements": implemented,
        "adapter_note": (
            "Known adapters (openai_compatible, scripted, anthropic, gemini) implement "
            "text and structured_json only; tools, streaming, vision, embeddings, and rerank are not claimed."
            if kind in ADAPTER_IMPLEMENTS
            else "unknown adapter kind; no capabilities are assumed."
        ),
        "models": model_views,
        "connectivity_vs_capabilities": (
            "Connectivity (models list / authenticated reachability) confirms reachability and listed model ids only. "
            "It does not record structured_json, tools, or streaming provenance."
        ),
    }
