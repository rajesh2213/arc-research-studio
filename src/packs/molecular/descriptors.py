"""Descriptor computation with RDKit-or-catalog honest fallbacks ()."""

from __future__ import annotations

from typing import Any

from packs.molecular.catalog import lookup_smiles, molecular_weight, normalize_smiles
from packs.molecular.rdkit_bridge import compute_rdkit_descriptors, rdkit_available


def catalog_descriptors(smiles: str) -> dict[str, Any]:
    entry = lookup_smiles(normalize_smiles(smiles))
    if entry is None:
        return {"ok": False, "engine": "catalog", "descriptors": {}, "reason": "not_in_catalog"}
    atoms = entry["atoms"]
    elements = [atom["element"] for atom in atoms]
    return {
        "ok": True,
        "engine": "catalog",
        "rdkit_available": rdkit_available(),
        "descriptors": {
            "mol_wt": molecular_weight(atoms),
            "atom_count": len(atoms),
            "heavy_atom_count": sum(1 for el in elements if el != "H"),
            "num_oxygen": elements.count("O"),
            "num_nitrogen": elements.count("N"),
            "formula": entry["formula"],
        },
        "honesty": [
            "Catalog descriptors are compositional counts from the conventional model.",
            "They are not QSAR predictions and not biological activity scores.",
        ],
    }


def compute_descriptors(smiles: str, *, prefer_rdkit: bool = True) -> dict[str, Any]:
    key = normalize_smiles(smiles)
    if prefer_rdkit:
        rdkit = compute_rdkit_descriptors(key)
        if rdkit.get("ok"):
            return {
                "ok": True,
                "engine": "rdkit",
                "rdkit_available": True,
                "descriptors": rdkit["descriptors"],
                "honesty": [
                    "RDKit descriptors are computational estimates.",
                    "No biological, medical, or toxicity claim is implied.",
                ],
                "fallback_used": False,
            }
        fallback = catalog_descriptors(key)
        return {
            **fallback,
            "rdkit_attempt": {key: rdkit.get(key) for key in ("ok", "reason", "message", "rdkit_available")},
            "fallback_used": True,
            "honesty": list(fallback.get("honesty") or [])
            + ["RDKit unavailable or failed; catalog fallback used."],
        }
    return catalog_descriptors(key)
