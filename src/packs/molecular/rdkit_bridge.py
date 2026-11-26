"""Optional RDKit bridge ().

RDKit is an optional extra gated by owner decision owner decision for product advertising.
This module never invents that approval. When RDKit is not installed, callers use
catalog fallbacks and honest ``rdkit_available=false`` labels.
"""

from __future__ import annotations

from typing import Any


def rdkit_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("rdkit") is not None
    except Exception:
        return False


def compute_rdkit_descriptors(smiles: str) -> dict[str, Any]:
    """Return RDKit descriptors when the library is importable; else an honest refusal."""
    if not rdkit_available():
        return {
            "ok": False,
            "rdkit_available": False,
            "reason": "rdkit_not_installed",
            "message": "RDKit is not installed. Use pack catalog fallbacks or install the optional chemistry extra after owner decision.",
            "descriptors": {},
        }
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "rdkit_available": False,
            "reason": "rdkit_import_failed",
            "message": str(exc),
            "descriptors": {},
        }
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            "ok": False,
            "rdkit_available": True,
            "reason": "invalid_smiles",
            "message": "RDKit could not parse the SMILES string.",
            "descriptors": {},
        }
    return {
        "ok": True,
        "rdkit_available": True,
        "reason": None,
        "message": "Descriptors computed with RDKit (optional chemistry extra).",
        "descriptors": {
            "mol_wt": float(Descriptors.MolWt(mol)),
            "logp": float(Descriptors.MolLogP(mol)),
            "tpsa": float(Descriptors.TPSA(mol)),
            "num_hbd": int(rdMolDescriptors.CalcNumHBD(mol)),
            "num_hba": int(rdMolDescriptors.CalcNumHBA(mol)),
            "num_rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
            "num_aromatic_rings": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        },
        "engine": "rdkit",
    }


def rdkit_embed_3d(smiles: str) -> dict[str, Any]:
    """Optional 3D embed via RDKit ETKDG. Refuses honestly when unavailable."""
    if not rdkit_available():
        return {
            "ok": False,
            "rdkit_available": False,
            "reason": "rdkit_not_installed",
            "atoms": [],
            "bonds": [],
        }
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "rdkit_available": False, "reason": "rdkit_import_failed", "message": str(exc), "atoms": [], "bonds": []}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {"ok": False, "rdkit_available": True, "reason": "invalid_smiles", "atoms": [], "bonds": []}
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 0xAFC
    code = AllChem.EmbedMolecule(mol, params)
    if code != 0:
        return {"ok": False, "rdkit_available": True, "reason": "embed_failed", "atoms": [], "bonds": []}
    AllChem.UFFOptimizeMolecule(mol, maxIters=200)
    conf = mol.GetConformer()
    atoms = []
    for atom in mol.GetAtoms():
        pos = conf.GetAtomPosition(atom.GetIdx())
        atoms.append(
            {
                "index": int(atom.GetIdx()),
                "element": atom.GetSymbol(),
                "x": round(float(pos.x), 6),
                "y": round(float(pos.y), 6),
                "z": round(float(pos.z), 6),
            }
        )
    bonds = []
    for bond in mol.GetBonds():
        raw_order = float(bond.GetBondTypeAsDouble())
        order = 1 if raw_order < 1.5 else 2 if raw_order < 2.5 else 3
        bonds.append({"a": int(bond.GetBeginAtomIdx()), "b": int(bond.GetEndAtomIdx()), "order": order})
    return {
        "ok": True,
        "rdkit_available": True,
        "reason": None,
        "atoms": atoms,
        "bonds": bonds,
        "engine": "rdkit_etkdg",
        "honesty": "ETKDG/UFF geometry is a computed model, not an experimental structure.",
    }
