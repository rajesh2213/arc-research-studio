"""Breakthrough invention / cross-domain composition pack."""

from __future__ import annotations

from typing import Any

from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.invention.cross_pack import run_cross_pack_demo
from packs.invention.honesty import inventor_ui_bundle
from packs.invention.workflow import run_breakthrough_invention
from packs.planner import plan_pack_composition
from packs.registry import PackBundle

PLAN_ID = "invention:plan_packs"
INVENTION_ID = "invention:breakthrough_loop"
CROSS_PACK_ID = "invention:cross_pack_demo"
UI_ID = "invention:ui_language"


def _capability(
    *,
    capability_id: str,
    title: str,
    summary: str,
    task_types: list[str],
) -> Any:
    return validate_capability_manifest(
        {
            "manifest_version": 1,
            "id": capability_id,
            "version": "1.0.0",
            "title": title,
            "summary": summary,
            "capability_class": "computation",
            "task_types": task_types,
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "invention_request",
                    "description": "Idea / pack plan / cross-pack demo payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "invention_result",
                    "description": "Composition plan, invention loop record, or UI language bundle.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [
                {"id": "packs_registered", "description": "Target domain packs should be registered for composition."}
            ],
            "postconditions": [
                {
                    "id": "no_discovery_ads",
                    "description": "discovery_claim stays false without independent verification verification evidence.",
                }
            ],
            "evidence_kinds": ["software", "mathematical"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 60,
                "estimated_seconds_per_call": 1.0,
                "max_input_bytes": 65536,
                "max_output_bytes": 2097152,
            },
            "cost": {
                "max_model_calls": 0,
                "max_input_tokens": None,
                "max_output_tokens": None,
                "external_spend_usd": "0",
            },
            "dependencies": [],
            "licence": {"expression": "MIT"},
            "known_limitations": [
                "Composition does not grant experiment execution or live connectors.",
                "Invention loop is not independent verification independent verification.",
                "Discovery/breakthrough advertising is forbidden without recorded independent verification evidence.",
            ],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def invention_workflow_pack() -> PackBundle:
    plan = _capability(
        capability_id=PLAN_ID,
        title="Cross-domain pack planner",
        summary="Select and compose multiple domain packs for one investigation.",
        task_types=["investigate_idea", "demo"],
    )
    invention = _capability(
        capability_id=INVENTION_ID,
        title="Breakthrough invention workflow",
        summary="Bold idea → formalize → prior art → hypotheses → falsifiers → tests → decide with lineage.",
        task_types=["investigate_idea", "demo"],
    )
    cross = _capability(
        capability_id=CROSS_PACK_ID,
        title="Cross-pack invention demo",
        summary="Molecular + stats + ML multi-domain project with honest conclusions.",
        task_types=["demo", "investigate_idea"],
    )
    ui = _capability(
        capability_id=UI_ID,
        title="Inventor UI language",
        summary="Plain-language inventor copy paired with scientific honesty labels.",
        task_types=["demo"],
    )
    templates = [
        {
            "template_id": "invention.breakthrough.l1",
            "operation": INVENTION_ID,
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "idea": "A new molecular-descriptor ML baseline for synthetic labels",
                "execution_authorized": True,
                "experiment_budget": 1,
            },
        },
        {
            "template_id": "invention.cross_pack.l1",
            "operation": CROSS_PACK_ID,
            "execution_level": "L1",
            "execution_class": "in_process_registered",
        },
    ]
    manifest = validate_domain_pack_manifest(
        {
            "id": "invention.breakthrough",
            "version": "1.0.0",
            "title": "Cross-domain composition and breakthrough invention",
            "summary": (
                "Planner composes multiple packs; breakthrough loop formalizes ambitious ideas with "
                "prior art, falsifiers, authorized tests, and lineage — without discovery hype."
            ),
            "domains": ["cross_domain", "invention"],
            "task_types": ["investigate_idea", "demo"],
            "capability_ids": [plan.id, invention.id, cross.id, ui.id],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [str(item["template_id"]) for item in templates],
            "visualization_renderer_ids": [],
            "execution_levels_supported": ["L1"],
            "known_limitations": [
                "Does not advertise discovery without independent verification evidence.",
                "Pack composition never grants execution budgets or live connectors.",
            ],
            "extension_points": {
                "capability_class": "computation",
                "pack_operations": [PLAN_ID, INVENTION_ID, CROSS_PACK_ID, UI_ID],
                "scenario": "Cross-domain + breakthrough invention workflow",
                "independence_gate": "packs.invention.discovery_gate",
            },
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[plan, invention, cross, ui],
        handlers={
            PLAN_ID: lambda payload: plan_pack_composition(payload if isinstance(payload, dict) else {}),
            INVENTION_ID: lambda payload: run_breakthrough_invention(payload if isinstance(payload, dict) else {}),
            CROSS_PACK_ID: lambda payload: run_cross_pack_demo(payload if isinstance(payload, dict) else {}),
            UI_ID: lambda _payload: inventor_ui_bundle(),
        },
        experiment_templates=templates,
        source="builtin",
    )
