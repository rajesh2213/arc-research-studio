"""Sealed equation artifacts for the mathematics pack ()."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint
from science.scientific_document import seal_document

RENDERER_ID = "math.equation"
PRODUCER = "packs.math.equations"
CAPABILITY_ID = "math:check_relation"
CAPABILITY_VERSION = "1.0.0"

LIMITATIONS = (
    "Uses the documented C1 expression subset (optional SymPy bridge on AST-derived forms).",
    "A sealed equation artifact is a computed representation, not a discovery claim.",
    "Dimensional consistency is not scientific correctness.",
    "Sampled numeric agreement is not a universal proof.",
)


def seal_equation_document(
    *,
    expression: str,
    title: str = "Mathematics pack equation check",
    evidence_class: str = "computed_representation",
    extra_limitations: list[str] | None = None,
    check_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    limitations = list(LIMITATIONS)
    if extra_limitations:
        limitations.extend(extra_limitations)
    request = {"expression": expression, "check_summary": check_summary or {}}
    return seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "equation",
            "title": title,
            "evidence_class": evidence_class,
            "coordinate_system": None,
            "units": {},
            "limitations": limitations,
            "provenance": {
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "input_fingerprint": canonical_fingerprint(request),
                "producer": PRODUCER,
            },
            "payload": {
                "expression": expression.strip()[:500],
            },
        }
    )


def validate_equation_document(document: dict[str, Any]) -> dict[str, Any]:
    expression = (document.get("payload") or {}).get("expression") if isinstance(document, dict) else None
    ok = (
        isinstance(document, dict)
        and document.get("representation") == "equation"
        and isinstance(expression, str)
        and bool(expression.strip())
        and document.get("content_fingerprint")
    )
    return {
        "renderable": bool(ok),
        "renderer_id": RENDERER_ID,
        "ui_hint": "ui/src/visualize.tsx#EquationView",
        "decorative_fake_equation": False,
    }
