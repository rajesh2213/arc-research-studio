"""Molecular / chemistry domain pack factory ()."""

from __future__ import annotations

from typing import Any

from capabilities.manifest import validate_capability_manifest
from contracts.domain_pack import validate_domain_pack_manifest
from packs.molecular.descriptors import compute_descriptors
from packs.molecular.renderer import RENDERER_ID
from packs.molecular.structure import structure_from_smiles
from packs.molecular.workflow import investigate_molecule
from packs.registry import PackBundle
from science.molecular_fixture import molecular_manifest

STRUCTURE_ID = "molecular:structure_from_smiles"
DESCRIPTORS_ID = "molecular:descriptors"
INVESTIGATE_ID = "molecular:investigate"
WATER_FIXTURE_ID = "registered_operations:molecular"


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
            "version": "1.1.0",
            "title": title,
            "summary": summary,
            "capability_class": "computation",
            "task_types": task_types,
            "inputs": [
                {
                    "name": "request",
                    "artifact_type": "molecular_pack_request",
                    "description": "SMILES / name / investigation payload.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "outputs": [
                {
                    "name": "result",
                    "artifact_type": "molecular_pack_result",
                    "description": "Structure document, descriptors, or investigation bundle.",
                    "required": True,
                    "media_type": "application/json",
                    "schema": {"type": "object"},
                    "stored_kind": None,
                }
            ],
            "preconditions": [{"id": "bounded_molecule", "description": "Catalog or optional RDKit path only."}],
            "postconditions": [
                {"id": "honesty_labelled", "description": "Results refuse biological claims and seal structures when produced."}
            ],
            "evidence_kinds": ["mathematical", "software"],
            "execution": {"execution_class": "in_process_registered", "side_effects": []},
            "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
            "resources": {
                "max_seconds_per_call": 30,
                "estimated_seconds_per_call": 0.2,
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
                "Offline catalog geometries are conventional models; RDKit is optional (owner decision for product advertising).",
                "No biological, medical, or toxicity claims.",
                "Water fixture remains the CI offline composition path.",
            ],
            "reproducibility": {
                "determinism": "deterministic",
                "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
            },
        }
    )


def _structure_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    smiles = str(body.get("smiles") or "")
    return structure_from_smiles(
        smiles,
        prefer_rdkit_embed=bool(body.get("prefer_rdkit_embed", False)),
        name_hint=body.get("name") if isinstance(body.get("name"), str) else None,
    )


def _descriptors_handler(payload: Any) -> dict[str, Any]:
    body = payload if isinstance(payload, dict) else {}
    return compute_descriptors(str(body.get("smiles") or "O"), prefer_rdkit=bool(body.get("prefer_rdkit", True)))


def _investigate_handler(payload: Any) -> dict[str, Any]:
    return investigate_molecule(payload if isinstance(payload, dict) else {})


def molecular_chemistry_pack() -> PackBundle:
    fixture = molecular_manifest()
    structure = _capability(
        capability_id=STRUCTURE_ID,
        title="Molecular structure from SMILES",
        summary="Ingest SMILES/catalog molecule and seal a 3D-inspectable molecular_structure document.",
        task_types=["simulate", "verify_claim", "demo"],
    )
    descriptors = _capability(
        capability_id=DESCRIPTORS_ID,
        title="Molecular descriptors",
        summary="RDKit descriptors when available; honest catalog fallbacks otherwise.",
        task_types=["verify_claim", "demo"],
    )
    investigate = _capability(
        capability_id=INVESTIGATE_ID,
        title="Molecular investigation",
        summary="Scenario 3: prior-art hooks, descriptors, sealed 3D structure, labelled replay frames.",
        task_types=["investigate_idea", "simulate", "demo"],
    )
    templates = [
        {
            "template_id": "molecular.water_fixture.l1",
            "operation": WATER_FIXTURE_ID,
            "execution_level": "L1",
            "execution_class": "in_process_registered",
        },
        {
            "template_id": "molecular.structure_from_smiles.l1",
            "operation": STRUCTURE_ID,
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {"smiles": "CCO", "name": "ethanol"},
        },
        {
            "template_id": "molecular.investigate.l1",
            "operation": INVESTIGATE_ID,
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {"smiles": "c1ccccc1", "include_replay": True},
        },
    ]
    manifest = validate_domain_pack_manifest(
        {
            "id": "chemistry.molecular",
            "version": "1.1.0",
            "title": "Molecular / chemistry pack",
            "summary": (
                "SMILES ingest, descriptors with RDKit-or-catalog fallbacks, sealed 3D structure "
                "artifacts for MoleculeView, labelled replay frames; water fixture retained for CI."
            ),
            "domains": ["molecular", "chemistry"],
            "task_types": ["verify_claim", "simulate", "investigate_idea", "demo"],
            "capability_ids": [fixture.id, structure.id, descriptors.id, investigate.id],
            "connector_ids": ["local_corpus"],
            "experiment_template_ids": [str(item["template_id"]) for item in templates],
            "visualization_renderer_ids": [RENDERER_ID, "molecular.fixture_canvas"],
            "execution_levels_supported": ["L1", "L2"],
            "known_limitations": [
                "RDKit/OpenMM/Psi4 remain optional; product enablement waits on owner decision.",
                "No biological or medical claims.",
                "Catalog geometries are conventional models for inspection demos.",
            ],
            "extension_points": {
                "capability_class": "computation",
                "r1_capability_id": fixture.id,
                "pack_operations": [STRUCTURE_ID, DESCRIPTORS_ID, INVESTIGATE_ID],
                "scenario": "Scenario 3 — Molecular research",
                "owner_gate": "owner decision",
                "ui_renderer": "ui/src/visualize.tsx#MoleculeView",
            },
        }
    )
    return PackBundle(
        manifest=manifest,
        capability_manifests=[fixture, structure, descriptors, investigate],
        handlers={
            STRUCTURE_ID: _structure_handler,
            DESCRIPTORS_ID: _descriptors_handler,
            INVESTIGATE_ID: _investigate_handler,
        },
        experiment_templates=templates,
        source="builtin",
    )
