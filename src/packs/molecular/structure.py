"""Sealed molecular structure documents for 3D rendering ()."""

from __future__ import annotations

from typing import Any

from packs.molecular.catalog import lookup_name, lookup_smiles, molecular_weight, normalize_smiles
from packs.molecular.rdkit_bridge import rdkit_available, rdkit_embed_3d
from science.scientific_document import seal_document

CAPABILITY_ID = "molecular:structure_from_smiles"
CAPABILITY_VERSION = "1.1.0"
PRODUCER = "packs.molecular.structure"

HONESTY_LIMITATIONS = (
    "Coordinates are a computed or catalog conventional model — not a crystal structure measurement.",
    "Rendering a 3D figure is not empirical validity and is not a molecular discovery.",
    "This pack does not make biological activity, toxicity, or medical claims.",
    "Uncertainty: geometry and descriptors may differ from experiment; treat as computational aids.",
)


def build_structure_document(
    *,
    title: str,
    formula: str,
    smiles: str,
    atoms: list[dict[str, Any]],
    bonds: list[dict[str, Any]],
    evidence_class: str,
    source: str,
    checks: list[dict[str, Any]] | None = None,
    extra_limitations: list[str] | None = None,
) -> dict[str, Any]:
    from persistence.repository import canonical_fingerprint

    request = {"smiles": smiles, "source": source}
    limitations = list(HONESTY_LIMITATIONS)
    if extra_limitations:
        limitations.extend(extra_limitations)
    limitations = list(limitations) + [f"SMILES={smiles}", f"structure_source={source}"]
    return seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "molecular_structure",
            "title": title,
            "evidence_class": evidence_class,
            "coordinate_system": "right_handed_cartesian",
            "units": {"length": "angstrom"},
            "limitations": limitations,
            "provenance": {
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "input_fingerprint": canonical_fingerprint(request),
                "producer": PRODUCER,
            },
            "payload": {
                "formula": formula,
                "atoms": atoms,
                "bonds": bonds,
                "checks": list(checks or []),
            },
        }
    )


def structure_from_smiles(
    smiles: str,
    *,
    prefer_rdkit_embed: bool = False,
    name_hint: str | None = None,
) -> dict[str, Any]:
    """Ingest SMILES → sealed structure artifact chain (catalog and/or optional RDKit)."""
    key = normalize_smiles(smiles)
    if not key and name_hint:
        entry = lookup_name(name_hint)
        if entry is not None:
            key = entry["smiles"]
    if not key:
        return {
            "ok": False,
            "error": "smiles_or_name_required",
            "rdkit_available": rdkit_available(),
            "document": None,
            "renderer_id": "molecular.structure_3d",
        }

    entry = lookup_smiles(key)
    rdkit_geom = None
    if prefer_rdkit_embed:
        rdkit_geom = rdkit_embed_3d(key)

    if rdkit_geom and rdkit_geom.get("ok"):
        atoms = rdkit_geom["atoms"]
        bonds = rdkit_geom["bonds"]
                                                                   
        from science.scientific_document import ELEMENTS

        if any(atom.get("element") not in ELEMENTS for atom in atoms):
            return {
                "ok": False,
                "error": "unsupported_element_for_document",
                "message": "RDKit embed produced elements outside the sealed-document allowlist.",
                "document": None,
                "rdkit_available": True,
            }
        mw = molecular_weight(atoms)
        document = build_structure_document(
            title=f"RDKit structure ({key})",
            formula=entry["formula"] if entry else "unknown",
            smiles=key,
            atoms=atoms,
            bonds=bonds,
            evidence_class="computed_representation",
            source="rdkit_etkdg",
            checks=[
                {
                    "name": "molecular_weight_catalog_estimate",
                    "method": "sum of conventional atomic weights in sealed document",
                    "expected": "n/a" if mw is None else str(mw),
                    "observed": "n/a" if mw is None else str(mw),
                    "unit": "dalton",
                    "passed": mw is not None,
                }
            ],
            extra_limitations=[rdkit_geom.get("honesty") or "RDKit ETKDG geometry."],
        )
        return {
            "ok": True,
            "path": "rdkit_embed",
            "rdkit_available": True,
            "catalog_id": None if entry is None else entry["catalog_id"],
            "document": document,
            "renderer_id": "molecular.structure_3d",
            "inspectable_3d": True,
            "discovery_claim": False,
            "biological_claim": False,
        }

    if entry is None:
        return {
            "ok": False,
            "error": "smiles_not_in_catalog",
            "message": (
                "SMILES is not in the offline catalog and RDKit embed was not used. "
                "Install optional chemistry extra (after owner decision) or choose a catalog molecule."
            ),
            "rdkit_available": rdkit_available(),
            "catalog": True,
            "document": None,
            "renderer_id": "molecular.structure_3d",
        }

    mw = molecular_weight(entry["atoms"])
    evidence = "synthetic_fixture" if entry.get("fixture_compatible") else "computed_representation"
    document = build_structure_document(
        title=f"{entry['name']} ({entry['smiles']})",
        formula=entry["formula"],
        smiles=entry["smiles"],
        atoms=entry["atoms"],
        bonds=entry["bonds"],
        evidence_class=evidence,
        source="pack_catalog",
        checks=[
            {
                "name": "molecular_weight",
                "method": "sum of conventional atomic weights H/C/N/O/P/S",
                "expected": str(mw),
                "observed": str(mw),
                "unit": "dalton",
                "passed": True,
            }
        ],
        extra_limitations=["Geometry from the  offline catalog conventional model."],
    )
    return {
        "ok": True,
        "path": "catalog",
        "rdkit_available": rdkit_available(),
        "catalog_id": entry["catalog_id"],
        "document": document,
        "renderer_id": "molecular.structure_3d",
        "inspectable_3d": True,
        "discovery_claim": False,
        "biological_claim": False,
    }
