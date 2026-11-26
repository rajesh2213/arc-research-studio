"""Planner that selects and composes domain packs for an investigation ()."""

from __future__ import annotations

import re
from typing import Any, Iterable

from packs.composition import ComposedPackSet, compose_packs, select_packs
from packs.registry import DomainPackRegistry, builtin_pack_registry

_TOKEN = re.compile(r"[a-z0-9]+")

# Keyword → pack_id hints (additive; planner never invents owner authorization).
_PACK_HINTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chemistry.molecular", ("molecule", "molecular", "smiles", "chemistry", "rdkit", "descriptor", "atom")),
    ("aiml.lab", ("ml", "model", "train", "classifier", "neural", "logistic", "dataset", "weight", "predict")),
    ("mathematics.symbolic", ("math", "equation", "symbolic", "identity", "dimension", "proof", "algebra")),
    ("physics.kinematics", ("physics", "trajectory", "acceleration", "oscillator", "simulation", "kinematics")),
    ("cs.algorithms", ("algorithm", "sort", "complexity", "benchmark", "heap", "merge")),
    ("literature.local", ("paper", "prior", "literature", "arxiv", "citation", "doi")),
)

                                                                            
_DOMAIN_TO_PACK: dict[str, str] = {
    "molecular": "chemistry.molecular",
    "chemistry": "chemistry.molecular",
    "machine_learning": "aiml.lab",
    "artificial_intelligence": "aiml.lab",
    "mathematics": "mathematics.symbolic",
    "physics": "physics.kinematics",
    "computer_science": "cs.algorithms",
    "literature": "literature.local",
}


def _normalize(text: str) -> str:
    return " ".join(_TOKEN.findall((text or "").lower()))


def suggest_pack_ids(
    idea: str,
    *,
    domains: Iterable[str] | None = None,
    explicit_pack_ids: Iterable[str] | None = None,
) -> list[str]:
    """Return ordered pack ids suggested for an idea (deduped, stable)."""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(pack_id: str) -> None:
        if pack_id not in seen:
            seen.add(pack_id)
            ordered.append(pack_id)

    if explicit_pack_ids:
        for pack_id in explicit_pack_ids:
            _add(str(pack_id))
    if domains:
        for domain in domains:
            pack_id = _DOMAIN_TO_PACK.get(str(domain).lower())
            if pack_id:
                _add(pack_id)
    normalized = _normalize(idea)
    if normalized:
        for pack_id, keywords in _PACK_HINTS:
            if any(keyword in normalized for keyword in keywords):
                _add(pack_id)
                                                                              
                                                        
    if not ordered and normalized:
        _add("literature.local")
    return ordered


def plan_pack_composition(
    payload: dict[str, Any] | None = None,
    *,
    registry: DomainPackRegistry | None = None,
) -> dict[str, Any]:
    """Select and compose packs for a cross-domain investigation.

    Example: molecular + stats capability path + ML lab for descriptor-driven modelling.
    Composition never grants execution.
    """
    body = payload if isinstance(payload, dict) else {}
    store = registry or builtin_pack_registry()
    idea = body.get("idea") if isinstance(body.get("idea"), str) else body.get("question")
    idea = idea if isinstance(idea, str) else ""
    domains = body.get("domains") if isinstance(body.get("domains"), list) else None
    explicit = body.get("pack_ids") if isinstance(body.get("pack_ids"), list) else None
    priority = body.get("priority") if isinstance(body.get("priority"), list) else None

    suggested = suggest_pack_ids(idea, domains=domains, explicit_pack_ids=explicit)
                                                                                 
    if "chemistry.molecular" in suggested and "aiml.lab" not in suggested and _normalize(idea):
        if any(token in _normalize(idea) for token in ("ml", "model", "train", "predict", "classif")):
            suggested.append("aiml.lab")

    available = [pack_id for pack_id in suggested if store.get(pack_id) is not None]
    missing = [pack_id for pack_id in suggested if pack_id not in available]
    selected = select_packs(available, registry=store) if available else []
    composed = compose_packs(
        selected,
        registry=store,
        priority=priority or available,
    )

                                                     
    soft: list[dict[str, str]] = []
    domain_owners: dict[str, str] = {}
    for bundle in selected:
        for domain in bundle.manifest.domains:
            prior = domain_owners.get(domain)
            if prior and prior != bundle.pack_id:
                soft.append(
                    {
                        "code": "domain_overlap",
                        "domain": domain,
                        "packs": f"{prior},{bundle.pack_id}",
                        "message": "Multiple packs share a domain label; priority order decides defaults.",
                    }
                )
            else:
                domain_owners[domain] = bundle.pack_id

    return {
        "kind": "pack_composition_plan",
        "ok": True,
        "idea": idea,
        "suggested_pack_ids": suggested,
        "available_pack_ids": available,
        "missing_pack_ids": missing,
        "composed": composed.record(),
        "soft_conflicts": soft,
        "capability_conflicts": list(composed.conflicts),
        "priority": list(composed.priority),
        "grants_execution": False,
        "discovery_claim": False,
        "planner_notes": [
            "Pack selection is advisory; live connectors and L1 budgets stay owner-gated.",
            "Duplicate capability ids are hard conflicts — priority keeps the first pack's binding.",
            "Statistics uses the R1 registered_operations:statistics capability when invoked, not a separate pack id.",
        ],
    }


def resolve_capability_binding(
    composed: ComposedPackSet | dict[str, Any],
    capability_id: str,
    *,
    registry: DomainPackRegistry | None = None,
) -> dict[str, Any]:
    """Return which pack wins a capability under composition priority."""
    store = registry or builtin_pack_registry()
    record = composed.record() if isinstance(composed, ComposedPackSet) else dict(composed)
    priority = list(record.get("priority") or record.get("pack_ids") or [])
    conflicts = [item for item in (record.get("conflicts") or []) if item.get("capability_id") == capability_id]
    winner = None
    for pack_id in priority:
        bundle = store.get(pack_id)
        if bundle is None:
            continue
        caps = [item.id for item in bundle.capability_manifests] or list(bundle.manifest.capability_ids)
        if capability_id in caps:
            winner = pack_id
            break
    return {
        "capability_id": capability_id,
        "winning_pack_id": winner,
        "priority": priority,
        "conflict": conflicts[0] if conflicts else None,
        "bound": winner is not None,
        "grants_execution": False,
    }
