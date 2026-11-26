"""Multi-pack selection and composition helpers ()."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

from packs.registry import DomainPackRegistry, PackBundle, builtin_pack_registry


@dataclass(frozen=True)
class ComposedPackSet:
    """Union of selected packs for one investigation — not an authorization grant."""

    pack_ids: list[str]
    domains: list[str]
    task_types: list[str]
    capability_ids: list[str]
    connector_ids: list[str]
    experiment_template_ids: list[str]
    visualization_renderer_ids: list[str]
    execution_levels_supported: list[str]
    conflicts: list[dict[str, str]] = field(default_factory=list)
    priority: list[str] = field(default_factory=list)

    def record(self) -> dict[str, Any]:
        return {
            "kind": "composed_pack_set",
            "pack_ids": list(self.pack_ids),
            "domains": list(self.domains),
            "task_types": list(self.task_types),
            "capability_ids": list(self.capability_ids),
            "connector_ids": list(self.connector_ids),
            "experiment_template_ids": list(self.experiment_template_ids),
            "visualization_renderer_ids": list(self.visualization_renderer_ids),
            "execution_levels_supported": list(self.execution_levels_supported),
            "conflicts": list(self.conflicts),
            "priority": list(self.priority),
            "grants_execution": False,
        }


def select_packs(
    pack_ids: Iterable[str] | None = None,
    *,
    registry: DomainPackRegistry | None = None,
    domains: Iterable[str] | None = None,
    task_types: Iterable[str] | None = None,
) -> list[PackBundle]:
    """Filter registered packs by id and/or domain/task overlap."""
    store = registry or builtin_pack_registry()
    wanted_ids = None if pack_ids is None else frozenset(pack_ids)
    wanted_domains = None if domains is None else frozenset(domains)
    wanted_tasks = None if task_types is None else frozenset(task_types)
    selected: list[PackBundle] = []
    for bundle in store.list_packs():
        if wanted_ids is not None and bundle.pack_id not in wanted_ids:
            continue
        if wanted_domains is not None and wanted_domains.isdisjoint(bundle.manifest.domains):
            continue
        if wanted_tasks is not None and wanted_tasks.isdisjoint(bundle.manifest.task_types):
            continue
        selected.append(bundle)
    return selected


def compose_packs(
    packs: Iterable[PackBundle] | Iterable[str],
    *,
    registry: DomainPackRegistry | None = None,
    priority: Iterable[str] | None = None,
) -> ComposedPackSet:
    """Compose a pack set. Duplicate capability ids across packs are conflicts, not merges."""
    store = registry or builtin_pack_registry()
    bundles: list[PackBundle] = []
    for item in packs:
        if isinstance(item, PackBundle):
            bundles.append(item)
            continue
        found = store.get(str(item))
        if found is not None:
            bundles.append(found)
    order = list(priority) if priority is not None else [bundle.pack_id for bundle in bundles]
                                                                            
    seen: set[str] = set()
    ordered: list[PackBundle] = []
    by_id = {bundle.pack_id: bundle for bundle in bundles}
    for pack_id in order:
        bundle = by_id.get(pack_id)
        if bundle is None or pack_id in seen:
            continue
        seen.add(pack_id)
        ordered.append(bundle)
    for bundle in bundles:
        if bundle.pack_id in seen:
            continue
        seen.add(bundle.pack_id)
        ordered.append(bundle)

    domains: list[str] = []
    task_types: list[str] = []
    capability_ids: list[str] = []
    connector_ids: list[str] = []
    template_ids: list[str] = []
    renderer_ids: list[str] = []
    levels: list[str] = []
    owners: dict[str, str] = {}
    conflicts: list[dict[str, str]] = []

    def _extend_unique(target: list[str], values: Iterable[str]) -> None:
        for value in values:
            if value not in target:
                target.append(value)

    for bundle in ordered:
        manifest = bundle.manifest
        _extend_unique(domains, manifest.domains)
        _extend_unique(task_types, manifest.task_types)
        _extend_unique(connector_ids, manifest.connector_ids)
        _extend_unique(template_ids, manifest.experiment_template_ids)
        for template in bundle.experiment_templates:
            tid = template.get("template_id") or template.get("id")
            if isinstance(tid, str) and tid and tid not in template_ids:
                template_ids.append(tid)
        _extend_unique(renderer_ids, manifest.visualization_renderer_ids)
        _extend_unique(levels, manifest.execution_levels_supported)
        caps = [item.id for item in bundle.capability_manifests] or list(manifest.capability_ids)
        for capability_id in caps:
            prior = owners.get(capability_id)
            if prior is not None and prior != bundle.pack_id:
                conflicts.append(
                    {
                        "code": "capability_id_conflict",
                        "capability_id": capability_id,
                        "packs": f"{prior},{bundle.pack_id}",
                        "message": "same capability_id claimed by multiple packs; priority order decides binding",
                    }
                )
                continue
            owners[capability_id] = bundle.pack_id
            if capability_id not in capability_ids:
                capability_ids.append(capability_id)

    return ComposedPackSet(
        pack_ids=[bundle.pack_id for bundle in ordered],
        domains=domains,
        task_types=task_types,
        capability_ids=capability_ids,
        connector_ids=connector_ids,
        experiment_template_ids=template_ids,
        visualization_renderer_ids=renderer_ids,
        execution_levels_supported=levels or ["L1"],
        conflicts=conflicts,
        priority=[bundle.pack_id for bundle in ordered],
    )
