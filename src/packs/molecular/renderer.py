"""3D molecule renderer plugin contract ().

The UI ``ScientificView`` / ``MoleculeView`` consumes sealed
``molecular_structure`` scientific documents. This module declares the pack
renderer id and validates that an artifact is renderable — it does not invent
decorative molecules.
"""

from __future__ import annotations

from typing import Any

from science.scientific_document import ScientificDocumentError, read_document

RENDERER_ID = "molecular.structure_3d"
UI_SURFACE = "ui/src/visualize.tsx#MoleculeView"


def renderer_plugin() -> dict[str, Any]:
    return {
        "renderer_id": RENDERER_ID,
        "consumes_representation": "molecular_structure",
        "ui_surface": UI_SURFACE,
        "modes": ["inspect", "static", "replay"],
        "requires_sealed_document": True,
        "decorative_fake_molecules": False,
        "honesty": "Only sealed computation/catalog artifacts are rendered; figures are not conclusions.",
    }


def validate_renderable_document(document: dict[str, Any]) -> dict[str, Any]:
    """Confirm a sealed structure document can feed the 3D inspector."""
    from science.scientific_document import document_bytes

    if not isinstance(document, dict) or document.get("representation") != "molecular_structure":
        return {
            "ok": False,
            "renderer_id": RENDERER_ID,
            "renderable": False,
            "error": "not_molecular_structure",
            "message": "Renderer only accepts sealed molecular_structure documents.",
        }
    if "content_fingerprint" not in document:
        return {
            "ok": False,
            "renderer_id": RENDERER_ID,
            "renderable": False,
            "error": "unsealed",
            "message": "Document must be sealed (content_fingerprint required).",
        }
    try:
        checked = read_document(document_bytes(document))
    except (ScientificDocumentError, TypeError, ValueError) as exc:
        return {
            "ok": False,
            "renderer_id": RENDERER_ID,
            "renderable": False,
            "error": getattr(exc, "code", None) or "invalid_document",
            "message": str(exc),
        }
    atoms = checked["payload"]["atoms"]
    return {
        "ok": True,
        "renderer_id": RENDERER_ID,
        "renderable": True,
        "atom_count": len(atoms),
        "title": checked.get("title"),
        "evidence_class": checked.get("evidence_class"),
        "content_fingerprint": checked.get("content_fingerprint"),
        "ui_surface": UI_SURFACE,
        "decorative_fake_molecules": False,
    }
