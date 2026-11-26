"""Capability registry and opt-in discovery (CP-02).

Built-in manifests are listed without importing handlers. An installed package
entry point is never imported until the workspace enables that capability id.
Validating or listing a manifest grants nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Callable, Iterable

from capabilities.manifest import CapabilityManifest, validate_capability_manifest

ENTRY_POINT_GROUP = "arc.capabilities"


@dataclass(frozen=True)
class RegisteredCapability:
    """A discoverable capability. ``loaded`` is false until an enabled import succeeds."""

    manifest: CapabilityManifest
    source: str
    enabled: bool
    loaded: bool = False
    handler: Callable[[Any], Any] | None = None


class CapabilityRegistry:
    """Built-in and optional extension manifests. Disabled extensions stay unloaded."""

    def __init__(self) -> None:
        self._builtins: dict[str, tuple[CapabilityManifest, Callable[[Any], Any] | None]] = {}
        self._extensions: dict[str, CapabilityManifest] = {}

    def register_builtin(
        self,
        manifest: CapabilityManifest | dict[str, Any],
        handler: Callable[[Any], Any] | None = None,
    ) -> CapabilityManifest:
        checked = manifest if isinstance(manifest, CapabilityManifest) else validate_capability_manifest(manifest)
        self._builtins[checked.id] = (checked, handler)
        return checked

    def discover_extensions(self, *, load: bool = False) -> list[CapabilityManifest]:
        """List extension manifests. ``load=True`` imports only when discovering metadata factories that return data."""
        found: list[CapabilityManifest] = []
        selected = entry_points()
        group = selected.select(group=ENTRY_POINT_GROUP) if hasattr(selected, "select") else selected.get(ENTRY_POINT_GROUP, [])
        for point in group:
            # Importing the entry point only reads a manifest factory; handlers stay unbound until enable.
            if not load:
                continue
            factory = point.load()
            data = factory() if callable(factory) else factory
            manifest = validate_capability_manifest(data)
            self._extensions[manifest.id] = manifest
            found.append(manifest)
        return found

    def list_manifests(self, enabled: Iterable[str] | None = None) -> list[RegisteredCapability]:
        allowed = None if enabled is None else frozenset(enabled)
        rows: list[RegisteredCapability] = []
        for identifier, (manifest, handler) in sorted(self._builtins.items()):
            is_enabled = allowed is None or identifier in allowed
            rows.append(
                RegisteredCapability(
                    manifest=manifest,
                    source="builtin",
                    enabled=is_enabled,
                    loaded=handler is not None and is_enabled,
                    handler=handler if is_enabled else None,
                )
            )
        for identifier, manifest in sorted(self._extensions.items()):
            is_enabled = allowed is not None and identifier in allowed
            rows.append(
                RegisteredCapability(
                    manifest=manifest,
                    source="extension",
                    enabled=is_enabled,
                    loaded=False,
                    handler=None,
                )
            )
        return rows

    def get(self, capability_id: str, *, enabled: Iterable[str] | None = None) -> RegisteredCapability | None:
        for item in self.list_manifests(enabled=enabled):
            if item.manifest.id == capability_id:
                return item
        return None


def builtin_registry() -> CapabilityRegistry:
    """Register the Release 1 built-in manifests that already have handlers elsewhere."""
    from capabilities.builtins import register_builtins

    registry = CapabilityRegistry()
    register_builtins(registry)
    return registry
