"""Edits to a workspace configuration. Values stay in the existing schema.

Nothing here stores a credential value or raises the experiment budget.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from config.workspace import (
    WorkspaceConfig,
    WorkspaceConfigError,
    config_record,
    validate_config,
)


class ModelCapabilityEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capabilities: list[str] = []
    capability_provenance: dict[str, str] = {}


class ProviderEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    locality: str
    base_url: str | None = None
    credential: str | None = None
    structured_output: str | None = None
    models: dict[str, ModelCapabilityEdit] | None = None
    enabled: bool = False


class RouteEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    provider: str
    model: str
    fallback_provider: str | None = None
    fallback_model: str | None = None
    fallback_on: list[str] = []


class CapabilityEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: list[str]


class LiteratureGrantEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    literature_sources: list[str]
    actions: list[str] = ["search", "fetch_metadata"]


KNOWN_LITERATURE_SOURCES = ("arxiv", "openalex", "crossref")
DEFAULT_SOURCE_ACTIONS = ("search", "fetch_metadata")


def public_settings(name: str, config: WorkspaceConfig, providers: list[dict[str, Any]]) -> dict[str, Any]:
    budgets = config.budgets
    granted_execution = list(config.permissions.execution_classes)
    from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

    flags = DEFAULT_UNIVERSAL_ENGINE_FLAGS
    return {
        "project": name,
        "providers": providers,
        "routing": [
            {
                "role": role,
                "provider": route.provider,
                "model": route.model,
                "fallbacks": [{"provider": item.provider, "model": item.model} for item in route.fallbacks],
                "fallback_on": list(route.fallback_on),
            }
            for role, route in sorted(config.routing.items())
        ],
        "budgets": {
            "max_spend_usd": budgets.max_spend_usd,
            "max_model_calls": budgets.max_model_calls,
            "max_input_tokens": budgets.max_input_tokens,
            "max_output_tokens": budgets.max_output_tokens,
            "max_capability_calls": budgets.max_capability_calls,
            "max_retries": budgets.max_retries,
            "wall_clock_seconds": budgets.wall_clock_seconds,
            "max_concurrent_runs": budgets.max_concurrent_runs,
        },
        "capabilities": {"enabled": list(config.capabilities.enabled)},
        "permissions": {
            "providers": list(config.permissions.providers),
            "capability_classes": list(config.permissions.capability_classes),
            "execution_classes": granted_execution,
            "datasets": list(config.permissions.datasets),
            "literature_sources": list(config.permissions.literature_sources),
            "source_actions": {
                key: list(values) for key, values in sorted(config.permissions.source_actions.items())
            },
        },
        "scholarly": {
            "available_sources": list(KNOWN_LITERATURE_SOURCES),
            "live_connectors_enabled": bool(flags.live_scholarly_connectors_enabled),
            "note": (
                "Online paper search is fail-closed: grant arxiv/openalex/crossref explicitly. "
                "Empty grants never open scholarly HTTP. Live connectors follow product flags."
            ),
        },
        "execution": {
            "experiment_budget": 0,
            "unavailable_classes": ["supervised_worker", "container", "generated_code"],
            "note": "A capability grant does not authorize experiment execution. The experiment budget stays at zero.",
        },
        "provider_presets": _provider_presets(),
    }


def _provider_presets() -> list[dict[str, Any]]:
    from providers.presets import preset_catalog

    return preset_catalog()


def replace_provider(config: WorkspaceConfig, provider_name: str, raw: object) -> WorkspaceConfig:
    try:
        edit = ProviderEdit.model_validate(raw)
    except ValidationError as exc:
        raise WorkspaceConfigError(_from_validation(exc)) from exc
    record = config_record(config)
    entry: dict[str, Any] = {
        "kind": edit.kind,
        "locality": edit.locality,
        "base_url": edit.base_url,
        "credential": edit.credential,
    }
    if edit.structured_output is not None:
        entry["structured_output"] = edit.structured_output
    if edit.models is not None:
        models: dict[str, Any] = {}
        for model_id, item in edit.models.items():
            models[model_id] = {
                "capabilities": list(item.capabilities),
                "capability_provenance": dict(item.capability_provenance),
            }
        entry["models"] = models
    else:
        existing = record.get("providers", {}).get(provider_name) or {}
        if isinstance(existing, dict) and existing.get("models"):
            entry["models"] = existing["models"]
    record["providers"][provider_name] = entry
    granted = [item for item in record["permissions"]["providers"] if item != provider_name]
    if edit.enabled:
        granted.append(provider_name)
    record["permissions"]["providers"] = granted
    return validate_config(record)


def replace_route(config: WorkspaceConfig, raw: object) -> WorkspaceConfig:
    try:
        edit = RouteEdit.model_validate(raw)
    except ValidationError as exc:
        raise WorkspaceConfigError(_from_validation(exc)) from exc
    record = config_record(config)
    route: dict[str, Any] = {"provider": edit.provider, "model": edit.model}
    if edit.fallback_provider and edit.fallback_model:
        route["fallbacks"] = [{"provider": edit.fallback_provider, "model": edit.fallback_model}]
        route["fallback_on"] = list(edit.fallback_on)
    record["routing"][edit.role] = route
    return validate_config(record)


def replace_capabilities(config: WorkspaceConfig, raw: object) -> WorkspaceConfig:
    try:
        edit = CapabilityEdit.model_validate(raw)
    except ValidationError as exc:
        raise WorkspaceConfigError(_from_validation(exc)) from exc
    record = config_record(config)
    record["capabilities"] = {"enabled": list(edit.enabled)}
    classes = list(record["permissions"].get("capability_classes") or [])
    if "literature_review" in edit.enabled and "literature" not in classes:
        classes.append("literature")
        record["permissions"]["capability_classes"] = sorted(set(classes))
    return validate_config(record)


def replace_literature_grants(config: WorkspaceConfig, raw: object) -> WorkspaceConfig:
    """Replace literature_sources grants. Empty list clears scholarly HTTP access."""
    try:
        edit = LiteratureGrantEdit.model_validate(raw)
    except ValidationError as exc:
        raise WorkspaceConfigError(_from_validation(exc)) from exc
    sources = []
    for name in edit.literature_sources:
        key = str(name).strip().lower()
        if key not in KNOWN_LITERATURE_SOURCES:
            raise WorkspaceConfigError(
                [{"field": "literature_sources", "code": "invalid", "message": f"unknown source '{name}'"}]
            )
        if key not in sources:
            sources.append(key)
    allowed_actions = {"search", "fetch_metadata", "fetch_full_text"}
    actions = []
    for action in edit.actions or list(DEFAULT_SOURCE_ACTIONS):
        value = str(action).strip()
        if value not in allowed_actions:
            raise WorkspaceConfigError(
                [{"field": "actions", "code": "invalid", "message": f"unknown action '{action}'"}]
            )
        if value not in actions:
            actions.append(value)
    if not actions:
        actions = list(DEFAULT_SOURCE_ACTIONS)
    record = config_record(config)
    record["permissions"]["literature_sources"] = sources
    record["permissions"]["source_actions"] = {source: list(actions) for source in sources}
    classes = list(record["permissions"].get("capability_classes") or [])
    enabled = list(record.get("capabilities", {}).get("enabled") or [])
    if sources:
        if "literature" not in classes:
            classes.append("literature")
            record["permissions"]["capability_classes"] = sorted(set(classes))
        if "literature_review" not in enabled:
            enabled.append("literature_review")
            record["capabilities"] = {"enabled": enabled}
    else:
        catalog = (record.get("corpus") or {}).get("catalog")
        if catalog is None and "literature_review" in enabled:
            record["capabilities"] = {
                "enabled": [item for item in enabled if item != "literature_review"]
            }
    return validate_config(record)


def _from_validation(exc: ValidationError) -> list[dict[str, str]]:
    errors = []
    for item in exc.errors():
        field = ".".join(str(part) for part in item.get("loc") or ()) or "body"
        errors.append({"field": field, "code": "invalid", "message": "the value is not accepted"})
    return errors or [{"field": "body", "code": "invalid", "message": "the value is not accepted"}]
