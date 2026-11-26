"""Honest missing-capability explanations with registry-backed suggestions (WF-08).

Manifest suggestions are listed only when a real registry entry matches the gap.
Nothing here installs, imports or enables an extension.
"""

from __future__ import annotations

from typing import Any

_ACTIVITY_CLASS = {
    "literature": "literature",
    "computation": "computation",
    "method_development": "method_development",
}


def enrich_routing_gaps(
    routing: dict[str, Any],
    *,
    registry: Any | None = None,
) -> dict[str, Any]:
    """Attach matching manifests and a next action to each gap. Never fabricates domains."""
    if not isinstance(routing, dict):
        return routing
    gaps = routing.get("gaps")
    if not isinstance(gaps, list):
        return routing
    available_ids = {
        str(item.get("name") or item.get("id"))
        for item in routing.get("available") or []
        if isinstance(item, dict)
    }
    enriched: list[dict[str, Any]] = []
    for gap in gaps:
        if not isinstance(gap, dict):
            continue
        item = dict(gap)
        matches = matching_manifests_for_gap(item, registry=registry, available_ids=available_ids)
        item["matching_manifests"] = matches
        item["next_action"] = next_action_for_gap(item, matches)
        item["outcome_hint"] = _outcome_hint(item)
        enriched.append(item)
    updated = dict(routing)
    updated["gaps"] = enriched
    if enriched and updated.get("status") == "unsupported":
        updated["capability_unavailable"] = True
    return updated


def matching_manifests_for_gap(
    gap: dict[str, Any],
    *,
    registry: Any | None,
    available_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return public manifest summaries that actually match the gap's activity and domain."""
    if registry is None:
        return []
    activity = gap.get("activity")
    domain = gap.get("domain")
    capability_class = _ACTIVITY_CLASS.get(str(activity) if activity is not None else "")
    if capability_class is None:
        return []
    available_ids = available_ids or set()
    rows: list[dict[str, Any]] = []
    try:
        listed = registry.list_manifests()
    except Exception:
        return []
    for entry in listed:
        manifest = getattr(entry, "manifest", None)
        if manifest is None:
            continue
        if getattr(manifest, "capability_class", None) != capability_class:
            continue
        identifier = str(getattr(manifest, "id", "") or "")
        if not identifier or identifier in available_ids:
            continue
        if not _domain_matches(identifier, getattr(manifest, "title", ""), getattr(manifest, "summary", ""), domain, activity):
            continue
        rows.append(
            {
                "id": identifier,
                "version": str(getattr(manifest, "version", "") or ""),
                "title": str(getattr(manifest, "title", "") or ""),
                "summary": str(getattr(manifest, "summary", "") or ""),
                "capability_class": capability_class,
                "source": str(getattr(entry, "source", "unknown")),
                "enabled": bool(getattr(entry, "enabled", False)),
                "loaded": bool(getattr(entry, "loaded", False)),
            }
        )
    return rows


def next_action_for_gap(gap: dict[str, Any], matches: list[dict[str, Any]]) -> dict[str, Any]:
    """A concrete next step based only on the recorded gap and registry matches."""
    missing = [str(item) for item in gap.get("missing") or [] if isinstance(item, str)]
    activity = gap.get("activity")
    domain = gap.get("domain")
    reason = gap.get("reason")
    if matches:
        installable = [item for item in matches if item.get("source") == "extension" and not item.get("enabled")]
        known = [item for item in matches if item.get("source") == "builtin"]
        if installable:
            return {
                "action": "enable_or_install_extension",
                "detail": (
                    f"Registry lists {len(installable)} matching extension manifest(s) for "
                    f"{activity}" + (f" in {domain}" if domain else "") + ". Enable one explicitly; ARC does not auto-install."
                ),
                "manifest_ids": [item["id"] for item in installable],
                "inputs_to_supply": missing,
            }
        if known:
            return {
                "action": "configure_or_enable_builtin",
                "detail": (
                    f"A known builtin capability ({', '.join(item['id'] for item in known)}) matches this gap "
                    "but is not available in this deployment. Configure its dependencies or enable it; nothing was imported."
                ),
                "manifest_ids": [item["id"] for item in known],
                "inputs_to_supply": missing,
            }
    if reason == "outside_capability":
        return {
            "action": "narrow_or_restate_task",
            "detail": "The request is outside the matched capability's contract. Supply a supported task or choose another capability.",
            "manifest_ids": [],
            "inputs_to_supply": missing,
        }
    if activity == "literature":
        return {
            "action": "configure_evidence_source",
            "detail": "Configure a local corpus / evidence source for literature review. No matching installable package was invented.",
            "manifest_ids": [],
            "inputs_to_supply": missing,
        }
    return {
        "action": "supply_missing_capability_or_inputs",
        "detail": (
            f"No registry manifest matched {activity}"
            + (f" for domain {domain}" if domain else "")
            + ". Name the missing capability contract or supply the listed inputs; do not invent a domain extension."
        ),
        "manifest_ids": [],
        "inputs_to_supply": missing,
    }


def _domain_matches(identifier: str, title: str, summary: str, domain: Any, activity: Any) -> bool:
    if activity == "literature":
        return True
    if domain is None:
        return False
    token = str(domain).strip().lower()
    if not token:
        return False
    haystack = f"{identifier} {title} {summary}".lower()
    # Accept id forms like registered_operations:physics and plain domain tokens.
    return token in haystack or f":{token}" in haystack or token.replace("_", " ") in haystack


def _outcome_hint(gap: dict[str, Any]) -> str:
    if gap.get("reason") == "outside_capability":
        return "unsupported"
    return "capability_unavailable"
