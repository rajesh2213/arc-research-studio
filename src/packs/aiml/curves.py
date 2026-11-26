"""Training-curve sealed chart documents for the AI/ML lab ()."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint
from science.scientific_document import seal_document

RENDERER_ID = "aiml.training_curves"
PRODUCER = "packs.aiml.curves"
CAPABILITY_ID = "aiml:train_eval"
CAPABILITY_VERSION = "1.0.0"


def curve_series(curve: dict[str, Any], *, metric: str = "accuracy", max_points: int = 12) -> list[dict[str, Any]]:
    values = list(curve.get(metric) or [])
    if not values:
        return []
    n = len(values)
    if n <= max_points:
        indexes = list(range(n))
    else:
        step = max(1, n // max_points)
        indexes = list(range(0, n, step))
        if indexes[-1] != n - 1:
            indexes.append(n - 1)
    return [{"label": f"e{i + 1}", "value": float(values[i])} for i in indexes]


def seal_curve_chart(
    curve: dict[str, Any],
    *,
    title: str = "Training accuracy curve",
    metric: str = "accuracy",
    artifact_id: str | None = None,
) -> dict[str, Any]:
    series = curve_series(curve, metric=metric)
    request = {"metric": metric, "epochs": curve.get("epochs"), "artifact_id": artifact_id}
    return seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "chart",
            "title": title,
            "evidence_class": "computed_representation",
            "coordinate_system": None,
            "units": {"value": metric},
            "limitations": [
                "Curve is from a tiny ARC-run synthetic train loop — not a published benchmark.",
                "A rendered chart is not a novelty or discovery claim.",
                "Values are in-process NumPy logistic training metrics only.",
            ],
            "provenance": {
                "capability_id": CAPABILITY_ID,
                "capability_version": CAPABILITY_VERSION,
                "input_fingerprint": canonical_fingerprint(request),
                "producer": PRODUCER,
            },
            "payload": {"series": series},
        }
    )


def validate_curve_document(document: dict[str, Any]) -> dict[str, Any]:
    series = (document.get("payload") or {}).get("series") if isinstance(document, dict) else None
    ok = (
        isinstance(document, dict)
        and document.get("representation") == "chart"
        and isinstance(series, list)
        and bool(series)
        and document.get("content_fingerprint")
    )
    return {
        "renderable": bool(ok),
        "renderer_id": RENDERER_ID,
        "ui_hint": "ui/src/visualize.tsx#ChartView",
        "point_count": len(series) if isinstance(series, list) else 0,
        "decorative_fake_curves": False,
    }
