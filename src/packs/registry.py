"""Domain pack registry and discovery ().

Registration wires pack manifests into a ``CapabilityRegistry`` and optional
handlers for ``CapabilityInvoker``. Discovering or listing a pack does not
enable live science or invent owner authorization.
"""

from __future__ import annotations

import importlib.util
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from capabilities.invocation import BoundCapability, CapabilityInvoker, bound_from_manifest
from capabilities.manifest import CapabilityManifest, validate_capability_manifest
from capabilities.registry import CapabilityRegistry, builtin_registry
from contracts.domain_pack import DomainPackManifest, validate_domain_pack_manifest
from packs.layout import load_manifest_file, load_templates_dir, load_viz_renderer_ids, validate_pack_directory

Handler = Callable[[Any], Any]


@dataclass
class PackBundle:
    """In-memory pack: manifest + optional capability docs, handlers, templates."""

    manifest: DomainPackManifest
    capability_manifests: list[CapabilityManifest] = field(default_factory=list)
    handlers: dict[str, Handler] = field(default_factory=dict)
    experiment_templates: list[dict[str, Any]] = field(default_factory=list)
    source: str = "memory"
    path: str | None = None

    @property
    def pack_id(self) -> str:
        return self.manifest.id

    def record(self) -> dict[str, Any]:
        return {
            "pack_id": self.pack_id,
            "source": self.source,
            "path": self.path,
            "manifest": self.manifest.record(),
            "capability_ids": [item.id for item in self.capability_manifests] or list(self.manifest.capability_ids),
            "handler_ids": sorted(self.handlers),
            "experiment_template_ids": [
                str(item.get("template_id") or item.get("id"))
                for item in self.experiment_templates
                if isinstance(item, dict)
            ]
            or list(self.manifest.experiment_template_ids),
            "visualization_renderer_ids": list(self.manifest.visualization_renderer_ids),
        }


class DomainPackRegistry:
    """Discover, register, and bind domain packs without touching research_graph."""

    def __init__(self, *, capability_registry: CapabilityRegistry | None = None) -> None:
        self.capabilities = capability_registry if capability_registry is not None else CapabilityRegistry()
        self._packs: dict[str, PackBundle] = {}

    def register(self, bundle: PackBundle, *, replace: bool = False) -> PackBundle:
        if bundle.pack_id in self._packs and not replace:
            raise ValueError(f"pack already registered: {bundle.pack_id}")
        for manifest in bundle.capability_manifests:
            handler = bundle.handlers.get(manifest.id)
            self.capabilities.register_builtin(manifest, handler)
                                                                                          
        for capability_id, handler in bundle.handlers.items():
            if any(item.id == capability_id for item in bundle.capability_manifests):
                continue
            existing = self.capabilities.get(capability_id)
            if existing is not None and handler is not None:
                self.capabilities.register_builtin(existing.manifest, handler)
        self._packs[bundle.pack_id] = bundle
        return bundle

    def register_directory(self, path: str | Path, *, replace: bool = False) -> PackBundle:
        report = validate_pack_directory(path)
        if not report["ok"]:
            raise ValueError(f"invalid pack directory {path}: {report['errors']}")
        root = Path(path)
        manifest = load_manifest_file(root / "manifest.json")
        templates = load_templates_dir(root / "templates")
        viz_ids = load_viz_renderer_ids(root / "viz_renderers.json")
        if viz_ids and not manifest.visualization_renderer_ids:
                                                                        
            data = manifest.record()
            data["visualization_renderer_ids"] = viz_ids
            manifest = validate_domain_pack_manifest(data)
        handlers, cap_manifests = _load_ops_module(root)
        bundle = PackBundle(
            manifest=manifest,
            capability_manifests=cap_manifests,
            handlers=handlers,
            experiment_templates=templates,
            source="directory",
            path=str(root.resolve()),
        )
        return self.register(bundle, replace=replace)

    def get(self, pack_id: str) -> PackBundle | None:
        return self._packs.get(pack_id)

    def list_packs(self) -> list[PackBundle]:
        return [self._packs[key] for key in sorted(self._packs)]

    def pack_ids(self) -> list[str]:
        return sorted(self._packs)

    def bind(self, capability_id: str, *, enabled: bool = True) -> BoundCapability | None:
        for bundle in self._packs.values():
            handler = bundle.handlers.get(capability_id)
            if handler is None:
                continue
            for manifest in bundle.capability_manifests:
                if manifest.id == capability_id:
                    return bound_from_manifest(manifest, handler, enabled=enabled)
        item = self.capabilities.get(capability_id)
        if item is None or item.handler is None:
            return None
        return bound_from_manifest(item.manifest, item.handler, enabled=enabled)

    def invoke(
        self,
        capability_id: str,
        payload: Any,
        *,
        invoker: CapabilityInvoker | None = None,
        enabled: bool = True,
    ) -> Any:
        bound = self.bind(capability_id, enabled=enabled)
        if bound is None:
            raise KeyError(f"capability not bound in pack registry: {capability_id}")
        return (invoker or CapabilityInvoker()).invoke(bound, payload)

    def record(self) -> dict[str, Any]:
        return {
            "kind": "domain_pack_registry",
            "pack_ids": self.pack_ids(),
            "packs": [bundle.record() for bundle in self.list_packs()],
        }


def discover_pack_directories(roots: Iterable[str | Path]) -> list[Path]:
    """Find pack directories that contain ``manifest.json`` under each root."""
    found: list[Path] = []
    for root in roots:
        base = Path(root)
        if not base.is_dir():
            continue
                                                                
        if (base / "manifest.json").is_file():
            found.append(base.resolve())
            continue
        for child in sorted(base.iterdir()):
            if child.is_dir() and (child / "manifest.json").is_file():
                found.append(child.resolve())
    return found


def builtin_pack_registry(
    *,
    include_hello: bool = True,
    include_molecular: bool = True,
    include_aiml: bool = True,
    include_math: bool = True,
    include_invention: bool = True,
) -> DomainPackRegistry:
    """Release-1 builtin packs + optional domain / invention workflow packs."""
    from packs.builtin import algorithm_pack, literature_pack, physics_pack
    from packs.hello import hello_pack

    registry = DomainPackRegistry(capability_registry=builtin_registry())
    for factory in (literature_pack, physics_pack, algorithm_pack):
        registry.register(factory(), replace=True)
    if include_molecular:
        from packs.molecular import molecular_chemistry_pack

        registry.register(molecular_chemistry_pack(), replace=True)
    if include_aiml:
        from packs.aiml import aiml_lab_pack

        registry.register(aiml_lab_pack(), replace=True)
    if include_math:
        from packs.math import mathematics_pack

        registry.register(mathematics_pack(), replace=True)
    if include_invention:
        from packs.invention import invention_workflow_pack

        registry.register(invention_workflow_pack(), replace=True)
    if include_hello:
        registry.register(hello_pack(), replace=True)
    return registry


def _load_ops_module(root: Path) -> tuple[dict[str, Handler], list[CapabilityManifest]]:
    handlers: dict[str, Handler] = {}
    manifests: list[CapabilityManifest] = []
    ops_file = root / "ops.py"
    if not ops_file.is_file():
        return handlers, manifests
    # Load as a unique module name so directory packs do not collide.
    module_name = f"arc_pack_ops_{abs(hash(str(root.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, ops_file)
    if spec is None or spec.loader is None:
        return handlers, manifests
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    raw_handlers = getattr(module, "HANDLERS", None)
    if isinstance(raw_handlers, dict):
        for key, value in raw_handlers.items():
            if isinstance(key, str) and callable(value):
                handlers[key] = value
    raw_manifests = getattr(module, "CAPABILITY_MANIFESTS", None)
    if isinstance(raw_manifests, list):
        for item in raw_manifests:
            if isinstance(item, CapabilityManifest):
                manifests.append(item)
            elif isinstance(item, dict):
                manifests.append(validate_capability_manifest(item))
            elif callable(item):
                produced = item()
                if isinstance(produced, CapabilityManifest):
                    manifests.append(produced)
                elif isinstance(produced, dict):
                    manifests.append(validate_capability_manifest(produced))
                                            
    caps_dir = root / "capabilities"
    if caps_dir.is_dir():
        for file in sorted(caps_dir.glob("*.json")):
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
                manifests.append(validate_capability_manifest(data))
            except Exception:
                continue
    return handlers, manifests
