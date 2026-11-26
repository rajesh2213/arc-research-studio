""": Molecular / chemistry pack — SMILES, 3D sealed artifacts, Scenario 3."""

from __future__ import annotations

from pathlib import Path

from capabilities.invocation import CapabilityInvoker
from packs.molecular.catalog import list_catalog, lookup_smiles
from packs.molecular.descriptors import compute_descriptors
from packs.molecular.dynamics import structure_replay_frames
from packs.molecular.pack import INVESTIGATE_ID, STRUCTURE_ID, molecular_chemistry_pack
from packs.molecular.renderer import RENDERER_ID, validate_renderable_document
from packs.molecular.structure import structure_from_smiles
from packs.molecular.workflow import investigate_molecule
from packs.registry import DomainPackRegistry, builtin_pack_registry

REPO = Path(__file__).resolve().parents[2]
GRAPH = REPO / "src" / "agents" / "research_graph.py"


def test_catalog_has_offline_molecules() -> None:
    ids = {item["catalog_id"] for item in list_catalog()}
    assert ids >= {"water", "methane", "ethanol", "benzene"}
    assert lookup_smiles("CCO")["name"] == "Ethanol"


def test_structure_from_smiles_seals_inspectable_3d() -> None:
    result = structure_from_smiles("CCO")
    assert result["ok"] is True
    assert result["inspectable_3d"] is True
    assert result["discovery_claim"] is False
    assert result["biological_claim"] is False
    document = result["document"]
    assert document["representation"] == "molecular_structure"
    assert document["units"]["length"] == "angstrom"
    assert document["content_fingerprint"]
    assert document["payload"]["atoms"]
    render = validate_renderable_document(document)
    assert render["renderable"] is True
    assert render["renderer_id"] == RENDERER_ID
    assert render["decorative_fake_molecules"] is False


def test_water_fixture_path_retained_via_catalog() -> None:
    result = structure_from_smiles("O")
    assert result["ok"] is True
    assert result["catalog_id"] == "water"
    assert result["document"]["evidence_class"] == "synthetic_fixture"


def test_unknown_smiles_honest_fallback_without_rdkit_embed() -> None:
    result = structure_from_smiles("C1CCCCC1")                              
    assert result["ok"] is False
    assert result["error"] == "smiles_not_in_catalog"
    assert "document" in result and result["document"] is None


def test_descriptors_catalog_fallback() -> None:
    desc = compute_descriptors("c1ccccc1", prefer_rdkit=True)
    assert desc["ok"] is True
    assert desc["engine"] in {"catalog", "rdkit"}
    if desc["engine"] == "catalog":
        assert desc["descriptors"]["atom_count"] == 12
    honesty = " ".join(desc.get("honesty") or []).lower()
    assert "biological" in honesty or "activity" in honesty


def test_dynamics_replay_is_not_md() -> None:
    structure = structure_from_smiles("C")
    replay = structure_replay_frames(structure["document"], frame_count=4)
    assert replay["ok"] is True
    assert replay["is_md"] is False
    assert replay["label"] == "rigid_rotation_replay_not_md"
    assert replay["frame_count"] == 4


def test_scenario3_investigation_produces_3d_artifact_chain() -> None:
    result = investigate_molecule({"smiles": "c1ccccc1", "include_replay": True})
    assert result["ok"] is True
    assert result["inspectable_3d"] is True
    assert result["renderer"]["renderable"] is True
    assert result["structure"]["content_fingerprint"]
    assert result["discovery_claim"] is False
    assert result["biological_claim"] is False
    assert result["report_limits"]
    assert result["dynamics_replay"]["is_md"] is False
                                                                                 
    assert result["structure"]["document"]["provenance"]["producer"] == "packs.molecular.structure"


def test_pack_registers_and_invokes_without_graph_edits() -> None:
    source = GRAPH.read_text(encoding="utf-8")
    assert "molecular:investigate" not in source
    assert "chemistry.molecular" not in source

    registry = DomainPackRegistry()
    bundle = registry.register(molecular_chemistry_pack())
    assert bundle.pack_id == "chemistry.molecular"
    assert bundle.manifest.version == "1.1.0"
    invoker = CapabilityInvoker()
    structure = registry.invoke(STRUCTURE_ID, {"smiles": "CCO"}, invoker=invoker)
    assert structure.ok is True
    assert structure.result["ok"] is True
    assert structure.result["document"]["content_fingerprint"]

    investigation = registry.invoke(INVESTIGATE_ID, {"name": "methane"}, invoker=invoker)
    assert investigation.ok is True
    assert investigation.result["inspectable_3d"] is True
    assert GRAPH.read_text(encoding="utf-8") == source


def test_builtin_registry_includes_molecular_pack() -> None:
    registry = builtin_pack_registry(include_hello=False)
    assert "chemistry.molecular" in registry.pack_ids()
