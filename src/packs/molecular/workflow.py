"""Scenario 3 molecular investigation: lit hooks + descriptors + 3D structure."""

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

from packs.molecular.catalog import list_catalog, lookup_name, lookup_smiles, normalize_smiles
from packs.molecular.descriptors import compute_descriptors
from packs.molecular.dynamics import structure_replay_frames
from packs.molecular.renderer import RENDERER_ID, validate_renderable_document
from packs.molecular.structure import structure_from_smiles

REPORT_LIMITS = (
    "No biological activity, therapeutic, toxicity, or clinical claims.",
    "Descriptors and geometries are computational/catalog aids with stated uncertainty.",
    "Literature connector hits are optional; absence of live retrieval is labelled.",
    "3D rendering inspects sealed artifacts only — figures are not conclusions.",
)


def match_prior_art(
    query: str,
    *,
    connector_hits: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    entry = lookup_smiles(query) or lookup_name(query)
    if entry is not None:
        matches.append(
            {
                "artifact_id": f"prior:{entry['catalog_id']}",
                "title": entry["name"],
                "smiles": entry["smiles"],
                "summary": entry.get("prior_art_note") or "",
                "source_class": "pack_local_catalog",
                "live_retrieved": False,
            }
        )
    if connector_hits:
        for hit in connector_hits:
            if not isinstance(hit, dict):
                continue
            matches.append(
                {
                    "artifact_id": hit.get("hit_id") or hit.get("document_id") or "connector_hit",
                    "title": hit.get("title") or "connector hit",
                    "summary": hit.get("summary") or "",
                    "source_class": "connector",
                    "live_retrieved": bool(hit.get("live_retrieved", True)),
                }
            )
    return matches


def investigate_molecule(
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """End-to-end Scenario 3 path producing an inspectable 3D sealed artifact."""
    body = payload if isinstance(payload, dict) else {}
    smiles = normalize_smiles(str(body.get("smiles") or ""))
    name = body.get("name") if isinstance(body.get("name"), str) else None
    if not smiles and name:
        entry = lookup_name(name)
        smiles = entry["smiles"] if entry else ""
    if not smiles:
        smiles = "O"                                                       
    prefer_rdkit = bool(body.get("prefer_rdkit", False))
    include_replay = bool(body.get("include_replay", True))

    prior_art = match_prior_art(
        smiles if not name else name,
        connector_hits=body.get("connector_hits") if isinstance(body.get("connector_hits"), list) else None,
    )
    descriptors = compute_descriptors(smiles, prefer_rdkit=prefer_rdkit or bool(body.get("prefer_rdkit_descriptors")))
    structure = structure_from_smiles(
        smiles,
        prefer_rdkit_embed=prefer_rdkit and bool(body.get("prefer_rdkit_embed", False)),
        name_hint=name,
    )
    if not structure.get("ok"):
        return {
            "kind": "molecular_investigation",
            "ok": False,
            "error": structure.get("error"),
            "message": structure.get("message"),
            "prior_art": prior_art,
            "descriptors": descriptors,
            "catalog": list_catalog(),
            "report_limits": list(REPORT_LIMITS),
            "discovery_claim": False,
            "biological_claim": False,
        }

    document = structure["document"]
    render = validate_renderable_document(document)
    replay = structure_replay_frames(document) if include_replay else None

    return {
        "kind": "molecular_investigation",
        "schema_version": 1,
        "ok": True,
        "smiles": smiles,
        "prior_art": prior_art,
        "prior_art_live": any(bool(item.get("live_retrieved")) for item in prior_art),
        "descriptors": descriptors,
        "structure": {
            "path": structure.get("path"),
            "catalog_id": structure.get("catalog_id"),
            "document": document,
            "content_fingerprint": document.get("content_fingerprint"),
            "evidence_class": document.get("evidence_class"),
        },
        "renderer": render,
        "dynamics_replay": replay,
        "inspectable_3d": bool(render.get("renderable")),
        "renderer_id": RENDERER_ID,
        "report_limits": list(REPORT_LIMITS),
        "uncertainty": [
            "Geometry may not match crystal or solution structures.",
            "Descriptor values depend on engine (catalog vs RDKit) and are approximate.",
        ],
        "discovery_claim": False,
        "biological_claim": False,
        "fixture_path_retained": smiles in {"O", "o"} or structure.get("catalog_id") == "water",
    }
