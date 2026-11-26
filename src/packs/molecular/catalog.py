"""Offline molecular catalog for CI without RDKit ().

Geometries are conventional models for visualization and descriptor demos — not
crystallographic measurements. Heavy chemistry libs remain optional (owner decision).
"""

from __future__ import annotations

import math
from typing import Any

                                                                          
ATOMIC_WEIGHTS = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "P": 30.974,
    "S": 32.06,
}


def _water_atoms() -> list[dict[str, Any]]:
    length = 0.9572
    angle = math.radians(104.52)
    return [
        {"index": 0, "element": "O", "x": 0.0, "y": 0.0, "z": 0.0},
        {"index": 1, "element": "H", "x": round(length, 6), "y": 0.0, "z": 0.0},
        {
            "index": 2,
            "element": "H",
            "x": round(length * math.cos(angle), 6),
            "y": round(length * math.sin(angle), 6),
            "z": 0.0,
        },
    ]


def _methane_atoms() -> list[dict[str, Any]]:
                                                   
    r = 1.09
    a = 1.0 / math.sqrt(3.0)
    return [
        {"index": 0, "element": "C", "x": 0.0, "y": 0.0, "z": 0.0},
        {"index": 1, "element": "H", "x": round(r * a, 6), "y": round(r * a, 6), "z": round(r * a, 6)},
        {"index": 2, "element": "H", "x": round(-r * a, 6), "y": round(-r * a, 6), "z": round(r * a, 6)},
        {"index": 3, "element": "H", "x": round(-r * a, 6), "y": round(r * a, 6), "z": round(-r * a, 6)},
        {"index": 4, "element": "H", "x": round(r * a, 6), "y": round(-r * a, 6), "z": round(-r * a, 6)},
    ]


def _ethanol_atoms() -> list[dict[str, Any]]:
                                                                                 
    return [
        {"index": 0, "element": "C", "x": 0.0, "y": 0.0, "z": 0.0},
        {"index": 1, "element": "C", "x": 1.52, "y": 0.0, "z": 0.0},
        {"index": 2, "element": "O", "x": 2.05, "y": 1.3, "z": 0.0},
        {"index": 3, "element": "H", "x": -0.5, "y": 0.9, "z": 0.0},
        {"index": 4, "element": "H", "x": -0.5, "y": -0.5, "z": 0.9},
        {"index": 5, "element": "H", "x": -0.5, "y": -0.5, "z": -0.9},
        {"index": 6, "element": "H", "x": 1.9, "y": -0.5, "z": 0.9},
        {"index": 7, "element": "H", "x": 1.9, "y": -0.5, "z": -0.9},
        {"index": 8, "element": "H", "x": 3.0, "y": 1.3, "z": 0.0},
    ]


def _benzene_atoms() -> list[dict[str, Any]]:
                                         
    r = 1.39
    atoms: list[dict[str, Any]] = []
    for i in range(6):
        theta = math.radians(60 * i)
        atoms.append(
            {
                "index": i,
                "element": "C",
                "x": round(r * math.cos(theta), 6),
                "y": round(r * math.sin(theta), 6),
                "z": 0.0,
            }
        )
    for i in range(6):
        theta = math.radians(60 * i)
        atoms.append(
            {
                "index": 6 + i,
                "element": "H",
                "x": round((r + 1.08) * math.cos(theta), 6),
                "y": round((r + 1.08) * math.sin(theta), 6),
                "z": 0.0,
            }
        )
    return atoms


MOLECULE_CATALOG: dict[str, dict[str, Any]] = {
    "O": {
        "catalog_id": "water",
        "name": "Water",
        "smiles": "O",
        "formula": "H2O",
        "atoms": _water_atoms(),
        "bonds": [{"a": 0, "b": 1, "order": 1}, {"a": 0, "b": 2, "order": 1}],
        "aliases": ["water", "h2o", "oxidane"],
        "fixture_compatible": True,
        "prior_art_note": "Ubiquitous solvent; structure is a conventional gas-phase model.",
    },
    "C": {
        "catalog_id": "methane",
        "name": "Methane",
        "smiles": "C",
        "formula": "CH4",
        "atoms": _methane_atoms(),
        "bonds": [{"a": 0, "b": i, "order": 1} for i in range(1, 5)],
        "aliases": ["methane", "ch4"],
        "fixture_compatible": False,
        "prior_art_note": "Simplest alkane; tetrahedral conventional model.",
    },
    "CCO": {
        "catalog_id": "ethanol",
        "name": "Ethanol",
        "smiles": "CCO",
        "formula": "C2H6O",
        "atoms": _ethanol_atoms(),
        "bonds": [
            {"a": 0, "b": 1, "order": 1},
            {"a": 1, "b": 2, "order": 1},
            {"a": 0, "b": 3, "order": 1},
            {"a": 0, "b": 4, "order": 1},
            {"a": 0, "b": 5, "order": 1},
            {"a": 1, "b": 6, "order": 1},
            {"a": 1, "b": 7, "order": 1},
            {"a": 2, "b": 8, "order": 1},
        ],
        "aliases": ["ethanol", "ethyl alcohol", "etoh"],
        "fixture_compatible": False,
        "prior_art_note": "Common alcohol; stylized coordinates for 3D inspection demos.",
    },
    "c1ccccc1": {
        "catalog_id": "benzene",
        "name": "Benzene",
        "smiles": "c1ccccc1",
        "formula": "C6H6",
        "atoms": _benzene_atoms(),
                                                                                     
        "bonds": [{"a": i, "b": (i + 1) % 6, "order": 1} for i in range(6)]
        + [{"a": i, "b": 6 + i, "order": 1} for i in range(6)],
        "aliases": ["benzene", "c6h6"],
        "fixture_compatible": False,
        "prior_art_note": "Aromatic hydrocarbon; planar hexagon teaching model.",
    },
}


def normalize_smiles(smiles: str) -> str:
    return (smiles or "").strip()


def lookup_smiles(smiles: str) -> dict[str, Any] | None:
    """Exact SMILES lookup. Case matters (aromatic ``c`` ≠ aliphatic ``C``)."""
    key = normalize_smiles(smiles)
    if key in MOLECULE_CATALOG:
        return dict(MOLECULE_CATALOG[key])
    return None


def lookup_name(name: str) -> dict[str, Any] | None:
    needle = (name or "").strip().lower()
    if not needle:
        return None
    for entry in MOLECULE_CATALOG.values():
        if entry["name"].lower() == needle or needle in entry["aliases"] or entry["catalog_id"] == needle:
            return dict(entry)
    return None


def list_catalog() -> list[dict[str, Any]]:
    return [
        {
            "catalog_id": entry["catalog_id"],
            "name": entry["name"],
            "smiles": entry["smiles"],
            "formula": entry["formula"],
            "atom_count": len(entry["atoms"]),
        }
        for entry in MOLECULE_CATALOG.values()
    ]


def molecular_weight(atoms: list[dict[str, Any]]) -> float | None:
    total = 0.0
    for atom in atoms:
        element = atom.get("element")
        if element not in ATOMIC_WEIGHTS:
            return None
        total += ATOMIC_WEIGHTS[element]
    return round(total, 3)
