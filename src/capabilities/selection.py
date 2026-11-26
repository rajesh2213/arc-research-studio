"""Capability selection from manifests (CP-05).

The shared engine chooses enabled manifests by task type, evidence kinds,
permissions and execution-class authorization. It does not name a domain
representation, checker or library. Build-time flags such as
``physics_computation`` are replaced by the set of enabled capability ids.
"""

from __future__ import annotations

from typing import Any, Iterable

from capabilities.registry import CapabilityRegistry, RegisteredCapability, builtin_registry


# Patterns the shared research graph must not keep after CP-05.
FORBIDDEN_GRAPH_PATTERNS = (
    "physics_computation=",
    "algorithm_computation=",
    "PHYSICS_DOMAINS",
    "ALGORITHM_DOMAINS",
    "MOLECULAR_DOMAINS",
    "molecular_fixture",
    "physics_catalog(",
    "algorithm_catalog(",
)


def select_capabilities(
    enabled: Iterable[str],
    *,
    registry: CapabilityRegistry | None = None,
    authorizer: Any = None,
    task_type: str | None = None,
    evidence_kinds: Iterable[str] | None = None,
) -> list[RegisteredCapability]:
    """Return enabled, permission-passing capabilities matching optional filters."""
    store = registry or builtin_registry()
    wanted = frozenset(enabled)
    kinds = None if evidence_kinds is None else frozenset(evidence_kinds)
    selected: list[RegisteredCapability] = []
    for item in store.list_manifests(enabled=wanted):
        if not item.enabled:
            continue
        manifest = item.manifest
        if task_type is not None and task_type not in manifest.task_types:
            continue
        if kinds is not None and kinds.isdisjoint(manifest.evidence_kinds):
            continue
        if authorizer is not None:
            decision = authorizer.check_capability(manifest.capability_class)
            if not decision.allowed:
                continue
            execution = authorizer.check_execution(manifest.execution.execution_class)
            if not execution.allowed:
                continue
        selected.append(item)
    return selected


def computation_capability_ids(enabled: Iterable[str], *, registry: CapabilityRegistry | None = None) -> frozenset[str]:
    """Enabled computation-class capability ids. Replaces domain flag unions for composition."""
    return frozenset(
        item.manifest.id
        for item in select_capabilities(enabled, registry=registry)
        if item.manifest.capability_class == "computation"
    )


def shared_engine_source_violations(source: str) -> list[str]:
    """Patterns that must not appear in the shared research graph once CP-05 is active."""
    return [pattern for pattern in FORBIDDEN_GRAPH_PATTERNS if pattern in source]
