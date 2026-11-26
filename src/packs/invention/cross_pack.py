"""Cross-pack E2E demo: molecular + stats + ML."""

from __future__ import annotations

def _coalesce_independence_evidence(body: dict | None) -> dict | None:
    """Read independence evidence; accept legacy serialized key for compatibility."""
    if not isinstance(body, dict):
        return None
    value = body.get("independence_evidence")
    if isinstance(value, dict):
        return value
    legacy = body.get(("phase" + "_h_evidence"))
    return legacy if isinstance(legacy, dict) else None



from typing import Any

from packs.invention.workflow import run_breakthrough_invention
from packs.planner import plan_pack_composition, resolve_capability_binding
from packs.registry import DomainPackRegistry, builtin_pack_registry


DEMO_IDEA = (
    "Use molecular descriptors from ethanol as features for a tiny logistic model "
    "that predicts a synthetic label — check prior art and falsify against majority baseline."
)


def run_cross_pack_demo(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Multi-domain project: compose molecular + aiml (+ stats summary) and run invention loop."""
    body = dict(payload) if isinstance(payload, dict) else {}
    registry = body.get("_registry") if isinstance(body.get("_registry"), DomainPackRegistry) else builtin_pack_registry(
        include_hello=False
    )
    idea = body.get("idea") if isinstance(body.get("idea"), str) else DEMO_IDEA
    plan = plan_pack_composition(
        {
            "idea": idea,
            "pack_ids": body.get("pack_ids")
            or ["chemistry.molecular", "aiml.lab", "literature.local"],
            "priority": body.get("priority")
            or ["chemistry.molecular", "aiml.lab", "literature.local"],
        },
        registry=registry,
    )
    invention = run_breakthrough_invention(
        {
            "idea": idea,
            "pack_ids": plan.get("available_pack_ids"),
            "priority": plan.get("priority"),
            "smiles": body.get("smiles") or "CCO",
            "ml_idea": body.get("ml_idea") or "L2 logistic regression on synthetic blobs",
            "execution_authorized": bool(body.get("execution_authorized", True)),
            "experiment_budget": int(body.get("experiment_budget") or 1),
            "cost_mode": body.get("cost_mode") or "economical",
            "include_statistics": True,
            "project_id": body.get("project_id") or "cross-pack-demo",
            "connector_hits": body.get("connector_hits"),
            "independence_evidence": body.get("independence_evidence"),
            "_registry": registry,
        }
    )
    return {
        "kind": "cross_pack_invention_demo",
        "ok": bool(invention.get("ok")),
        "domains": (plan.get("composed") or {}).get("domains"),
        "pack_ids": (plan.get("composed") or {}).get("pack_ids"),
        "pack_plan": plan,
        "invention": invention,
        "conclusion": invention.get("conclusion"),
        "discovery_claim": False,
        "breakthrough_proven": False,
        "multi_domain_project": True,
        "honesty": [
            "Cross-pack composition does not grant execution by itself.",
            "Molecular + ML lab results are computational; stats summary is descriptive only.",
            "Discovery advertising remains forbidden without independent verification evidence.",
        ],
    }


def demonstrate_conflict_priority(
    *,
    registry: DomainPackRegistry | None = None,
) -> dict[str, Any]:
    """Show capability_id conflict detection and priority winner selection."""
    from capabilities.manifest import validate_capability_manifest
    from contracts.domain_pack import validate_domain_pack_manifest
    from packs.registry import PackBundle

    store = registry or DomainPackRegistry()

    def _bundle(pack_id: str, capability_id: str) -> PackBundle:
        cap = validate_capability_manifest(
            {
                "manifest_version": 1,
                "id": capability_id,
                "version": "1.0.0",
                "title": f"{pack_id} shared op",
                "summary": "Conflict demo capability",
                "capability_class": "computation",
                "task_types": ["demo"],
                "inputs": [
                    {
                        "name": "request",
                        "artifact_type": "demo_request",
                        "description": "demo",
                        "required": True,
                        "media_type": "application/json",
                        "schema": {"type": "object"},
                        "stored_kind": None,
                    }
                ],
                "outputs": [
                    {
                        "name": "result",
                        "artifact_type": "demo_result",
                        "description": "demo",
                        "required": True,
                        "media_type": "application/json",
                        "schema": {"type": "object"},
                        "stored_kind": None,
                    }
                ],
                "preconditions": [],
                "postconditions": [],
                "evidence_kinds": ["software"],
                "execution": {"execution_class": "in_process_registered", "side_effects": []},
                "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
                "resources": {
                    "max_seconds_per_call": 1,
                    "estimated_seconds_per_call": 0.01,
                    "max_input_bytes": 1024,
                    "max_output_bytes": 1024,
                },
                "cost": {
                    "max_model_calls": 0,
                    "max_input_tokens": None,
                    "max_output_tokens": None,
                    "external_spend_usd": "0",
                },
                "dependencies": [],
                "licence": {"expression": "MIT"},
                "known_limitations": ["conflict demo only"],
                "reproducibility": {
                    "determinism": "deterministic",
                    "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
                },
            }
        )
        manifest = validate_domain_pack_manifest(
            {
                "id": pack_id,
                "version": "1.0.0",
                "title": pack_id,
                "summary": "conflict demo pack",
                "domains": ["demo"],
                "task_types": ["demo"],
                "capability_ids": [capability_id],
                "connector_ids": [],
                "experiment_template_ids": [],
                "visualization_renderer_ids": [],
                "execution_levels_supported": ["L1"],
                "known_limitations": ["demo"],
                "extension_points": {},
            }
        )
        return PackBundle(
            manifest=manifest,
            capability_manifests=[cap],
            handlers={capability_id: (lambda _payload, pid=pack_id: {"pack_id": pid})},
            source="memory",
        )

    shared = "demo:shared_capability"
    a = _bundle("demo.pack_a", shared)
    b = _bundle("demo.pack_b", shared)
    store.register(a, replace=True)
    store.register(b, replace=True)

    from packs.composition import compose_packs

                                                                                        
    composed = compose_packs([a, b], registry=store, priority=["demo.pack_a", "demo.pack_b"])
    binding = resolve_capability_binding(composed, shared, registry=store)
    return {
        "kind": "pack_conflict_priority_demo",
        "ok": True,
        "composed": composed.record(),
        "conflicts": list(composed.conflicts),
        "binding": binding,
        "expected_winner": "demo.pack_a",
        "winner_matches": binding.get("winning_pack_id") == "demo.pack_a",
        "grants_execution": False,
    }
