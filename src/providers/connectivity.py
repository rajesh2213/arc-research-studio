"""Provider status for settings and the CLI.

A configured name is not availability. This module does not open a socket
and does not read a credential value. A probe, when one is supplied by a
test, is the only way a provider becomes available or unavailable.
"""

from __future__ import annotations

from typing import Any, Protocol

STATUSES = (
    "configured",
    "credential_missing",
    "credential_unavailable",
    "connectivity_not_checked",
    "available",
    "unavailable",
    "disabled",
)
PROBE_CODES = ("auth", "network", "model_missing")


class ConnectivityProbe(Protocol):
    def check(self, name: str, *, kind: str, locality: str, models: list[str]) -> dict[str, Any] | None:
        """None leaves connectivity unchecked. A result is ``{ok, code, models}``."""


def models_for(config: Any, provider_name: str) -> list[str]:
    found: list[str] = []
    for route in config.routing.values():
        for target in (route, *route.fallbacks, *route.escalation):
            if target.provider == provider_name and target.model not in found:
                found.append(target.model)
    return found


def describe_provider(
    name: str,
    provider: Any,
    *,
    granted: bool,
    credential_configured: bool | None,
    models: list[str],
    probe: ConnectivityProbe | None,
) -> dict[str, Any]:
    """One provider row. ``credential_configured`` is True, False, or None when the store could not be read."""
    from providers.capabilities import describe_provider_capabilities

    capability_section = describe_provider_capabilities(name, provider, models=list(models))
    models_payload = getattr(provider, "models", None)
    models_config: dict[str, Any] = {}
    if models_payload:
        for model_id, record in models_payload.items():
            models_config[model_id] = {
                "capabilities": list(getattr(record, "capabilities", []) or []),
                "capability_provenance": dict(getattr(record, "capability_provenance", {}) or {}),
            }
    view: dict[str, Any] = {
        "name": name,
        "kind": provider.kind,
        "locality": provider.locality,
        "credential": provider.credential,
        "base_url": provider.base_url,
        "structured_output": getattr(provider, "structured_output", None),
        "models_config": models_config,
        "configured": True,
        "granted": granted,
        "models": list(models),
        "checked_models": [],
        "status": "connectivity_not_checked",
        "failure": None,
        "detail": "Connectivity has not been checked. A configured name is not availability.",
        "capability_registry": capability_section,
    }
    if not granted:
        view["status"] = "disabled"
        view["detail"] = "The provider is configured and is not granted for use."
        return view
    if provider.credential and credential_configured is False:
        view["status"] = "credential_missing"
        view["failure"] = "auth"
        view["detail"] = "The credential reference is not stored."
        return view
    if provider.credential and credential_configured is None:
        view["status"] = "credential_unavailable"
        view["failure"] = "auth"
        view["detail"] = "The credential store could not be read."
        return view
    result = None if probe is None else probe.check(name, kind=provider.kind, locality=provider.locality, models=list(models))
    if result is None:
        view["status"] = "connectivity_not_checked"
        return view
    if result.get("ok") is True:
        checked = [item for item in result.get("models") or [] if isinstance(item, str)]
        view["status"] = "available"
        view["checked_models"] = checked
        base = result.get("detail") or "Live check reached the provider."
        view["detail"] = (
            f"{base} Connectivity does not imply structured_json, tools, or streaming support."
        )
        return view
    code = result.get("code") if result.get("code") in PROBE_CODES else "network"
    view["status"] = "unavailable"
    view["failure"] = code
    defaults = {
        "auth": "Live check failed: authentication was not accepted.",
        "network": "Live check could not reach the provider.",
        "model_missing": "Live check reached the provider but a routed model was not listed.",
    }
    view["detail"] = result.get("detail") or defaults[code]
    return view


def describe_providers(config: Any, credential_state: Any, probe: ConnectivityProbe | None) -> list[dict[str, Any]]:
    granted = set(config.permissions.providers)
    rows = []
    for name in sorted(config.providers):
        provider = config.providers[name]
        reference = provider.credential
        state = True if reference is None else credential_state(reference)
        rows.append(
            describe_provider(
                name,
                provider,
                granted=name in granted,
                credential_configured=state,
                models=models_for(config, name),
                probe=probe,
            )
        )
    return rows
