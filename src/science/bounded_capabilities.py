"""Bounded reusable scientific capabilities (CP-06).

Three in-process capabilities behind manifests and the CP-03 envelope:

- symbolic mathematics on the documented C1 expression subset
- descriptive statistics on small numeric tables
- table and chart artifact generation from validated rows

None of these is a general computer-algebra system, a statistics package, or a
plotting library. Results are computed representations, not empirical findings.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from capabilities.invocation import BoundCapability, CapabilityInvoker, bound_from_manifest
from capabilities.manifest import validate_capability_manifest
from persistence.repository import canonical_fingerprint
from science.scientific_document import seal_document, stored_kind

SYMBOLIC_ID = "registered_operations:mathematics"
STATS_ID = "registered_operations:statistics"
TABULAR_ID = "registered_operations:tabular"
VERSION = "1.0.0"
_MAX_ROWS = 200
_MAX_COLUMNS = 16


class BoundedCapabilityError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def symbolic_manifest() -> Any:
    return validate_capability_manifest(_manifest(SYMBOLIC_ID, "Bounded symbolic mathematics (C1 subset)", "Checks a C1 equation or expression and stores the sealed equation artifact.", "equation", "data"))


def statistics_manifest() -> Any:
    return validate_capability_manifest(_manifest(STATS_ID, "Bounded descriptive statistics", "Computes count, mean, median and sample standard deviation for one numeric column.", "table", "table"))


def tabular_manifest() -> Any:
    return validate_capability_manifest(_manifest(TABULAR_ID, "Bounded table and chart artifacts", "Seals a small table and a matching bar chart as scientific documents.", "chart", "figure"))


def run_symbolic_mathematics(payload: Any) -> dict[str, Any]:
    """Extend the documented C1 verifier with a sealed equation artifact."""
    from science.registry import require_registered_operation
    from science.verify import verify_mathematics

    require_registered_operation()
    if not isinstance(payload, dict) or "request" not in payload:
        raise BoundedCapabilityError("invalid_input", "symbolic mathematics expects a request object")
    result = verify_mathematics(payload["request"])
    body = result.model_dump(mode="json") if hasattr(result, "model_dump") else dict(result)
    expression = None
    request = payload["request"]
    if isinstance(request, dict):
        expression = request.get("equation") or request.get("expression")
    if not isinstance(expression, str) or not expression.strip():
        expression = "unspecified"
    passed = body.get("status") == "completed" and body.get("executed") is True
    document = seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "equation",
            "title": "C1 symbolic check",
            "evidence_class": "computed_representation",
            "coordinate_system": None,
            "units": {},
            "limitations": [
                "This uses the documented C1 expression subset, not a general computer-algebra system.",
                "A completed symbolic check is not a scientific discovery.",
            ],
            "provenance": {
                "capability_id": SYMBOLIC_ID,
                "capability_version": VERSION,
                "input_fingerprint": canonical_fingerprint(payload),
                "producer": "bounded_symbolic",
            },
            "payload": {"expression": expression.strip()[:500]},
        }
    )
    return {
        "status": "completed" if passed else "failed",
        "check": {"name": "c1_verify", "passed": passed, "result_status": body.get("status")},
        "verification": body,
        "document": document,
        "artifact_kind": stored_kind("equation"),
    }


def run_descriptive_statistics(payload: Any) -> dict[str, Any]:
    """Descriptive statistics on one numeric column of a small table."""
    from science.registry import require_registered_operation

    require_registered_operation()
    columns, rows, column = _table_payload(payload, require_column=True)
    index = columns.index(column)
    values: list[float] = []
    for row in rows:
        cell = row[index]
        if isinstance(cell, bool) or not isinstance(cell, (int, float)) or not math.isfinite(float(cell)):
            raise BoundedCapabilityError("invalid_input", "the selected column must contain finite numbers")
        values.append(float(cell))
    if not values:
        raise BoundedCapabilityError("invalid_input", "the selected column is empty")
    count = len(values)
    mean = statistics.fmean(values)
    median = statistics.median(values)
    stdev = statistics.stdev(values) if count >= 2 else 0.0
    summary_rows = [
        ["count", count],
        ["mean", mean],
        ["median", median],
        ["sample_stdev", stdev],
    ]
    document = seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "table",
            "title": f"Descriptive statistics for {column}",
            "evidence_class": "computed_representation",
            "coordinate_system": None,
            "units": {"value": "numeric"},
            "limitations": [
                "These are descriptive statistics on the supplied table only.",
                "They are not a significance test and not an empirical measurement.",
            ],
            "provenance": {
                "capability_id": STATS_ID,
                "capability_version": VERSION,
                "input_fingerprint": canonical_fingerprint(payload),
                "producer": "bounded_statistics",
            },
            "payload": {"columns": ["statistic", "value"], "rows": summary_rows},
        }
    )
    expected_mean = sum(values) / count
    return {
        "status": "completed",
        "check": {
            "name": "mean_identity",
            "passed": abs(mean - expected_mean) < 1e-12,
            "expected": expected_mean,
            "observed": mean,
        },
        "summary": {"count": count, "mean": mean, "median": median, "sample_stdev": stdev, "column": column},
        "document": document,
        "artifact_kind": stored_kind("table"),
    }


def run_table_and_chart(payload: Any) -> dict[str, Any]:
    """Seal a table and a bar chart from the same labeled numeric series."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if not isinstance(payload, dict) or not isinstance(payload.get("series"), list):
        raise BoundedCapabilityError("invalid_input", "table and chart generation expects a series list")
    series = payload["series"]
    if not series or len(series) > 40:
        raise BoundedCapabilityError("invalid_input", "series length is outside the supported bound")
    labels: list[str] = []
    values: list[float] = []
    for item in series:
        if not isinstance(item, dict) or set(item) != {"label", "value"}:
            raise BoundedCapabilityError("invalid_input", "each series point needs label and value")
        if not isinstance(item["label"], str) or not item["label"].strip():
            raise BoundedCapabilityError("invalid_input", "series labels must be non-blank text")
        if isinstance(item["value"], bool) or not isinstance(item["value"], (int, float)) or not math.isfinite(float(item["value"])):
            raise BoundedCapabilityError("invalid_input", "series values must be finite numbers")
        labels.append(item["label"].strip())
        values.append(float(item["value"]))
    table = seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "table",
            "title": "Bounded table artifact",
            "evidence_class": "computed_representation",
            "coordinate_system": None,
            "units": {"value": "numeric"},
            "limitations": [
                "The table restates the supplied series; it does not validate an external dataset.",
            ],
            "provenance": {
                "capability_id": TABULAR_ID,
                "capability_version": VERSION,
                "input_fingerprint": canonical_fingerprint(payload),
                "producer": "bounded_tabular",
            },
            "payload": {"columns": ["label", "value"], "rows": [[label, value] for label, value in zip(labels, values)]},
        }
    )
    chart = seal_document(
        {
            "format": "arc.scientific_document",
            "format_version": 1,
            "representation": "chart",
            "title": "Bounded chart artifact",
            "evidence_class": "computed_representation",
            "coordinate_system": None,
            "units": {"value": "numeric"},
            "limitations": [
                "The chart is a presentation of the supplied series, not an empirical plot.",
            ],
            "provenance": {
                "capability_id": TABULAR_ID,
                "capability_version": VERSION,
                "input_fingerprint": canonical_fingerprint(payload),
                "producer": "bounded_tabular",
            },
            "payload": {"series": [{"label": label, "value": value} for label, value in zip(labels, values)]},
        }
    )
    return {
        "status": "completed",
        "check": {
            "name": "row_count",
            "passed": len(table["payload"]["rows"]) == len(values),
            "expected": len(values),
            "observed": len(table["payload"]["rows"]),
        },
        "table": table,
        "chart": chart,
        "artifact_kind": stored_kind("chart"),
    }


def invoke_bounded(capability_id: str, payload: Any, *, authorizer: Any = None, invoker: CapabilityInvoker | None = None) -> Any:
    """Invoke one CP-06 capability through the CP-03 envelope."""
    bound = bound_capability(capability_id)
    return (invoker or CapabilityInvoker(authorizer=authorizer)).invoke(bound, payload)


def bound_capability(capability_id: str) -> BoundCapability:
    handlers = {
        SYMBOLIC_ID: (symbolic_manifest, run_symbolic_mathematics),
        STATS_ID: (statistics_manifest, run_descriptive_statistics),
        TABULAR_ID: (tabular_manifest, run_table_and_chart),
    }
    try:
        manifest_factory, handler = handlers[capability_id]
    except KeyError as exc:
        raise BoundedCapabilityError("unavailable", "the bounded capability is not registered") from exc
    return bound_from_manifest(manifest_factory(), handler)


def _table_payload(payload: Any, *, require_column: bool) -> tuple[list[str], list[list[Any]], str]:
    if not isinstance(payload, dict):
        raise BoundedCapabilityError("invalid_input", "tabular input must be an object")
    columns = payload.get("columns")
    rows = payload.get("rows")
    if not isinstance(columns, list) or not columns or any(not isinstance(item, str) or not item.strip() for item in columns):
        raise BoundedCapabilityError("invalid_input", "columns must be non-blank names")
    if len(columns) > _MAX_COLUMNS:
        raise BoundedCapabilityError("invalid_input", "too many columns")
    if not isinstance(rows, list) or not rows or len(rows) > _MAX_ROWS:
        raise BoundedCapabilityError("invalid_input", "rows are outside the supported bound")
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise BoundedCapabilityError("invalid_input", "each row must match the column count")
    column = payload.get("column")
    if require_column:
        if not isinstance(column, str) or column not in columns:
            raise BoundedCapabilityError("invalid_input", "column must name one of the table columns")
    else:
        column = columns[0]
    return list(columns), [list(row) for row in rows], column


def _manifest(capability_id: str, title: str, summary: str, artifact_type: str, stored: str) -> dict[str, Any]:
    return {
        "manifest_version": 1,
        "id": capability_id,
        "version": VERSION,
        "title": title,
        "summary": summary,
        "capability_class": "computation",
        "task_types": ["verify_claim"],
        "inputs": [
            {
                "name": "request",
                "artifact_type": "bounded_request",
                "description": "Validated JSON input for this bounded capability.",
                "required": True,
                "media_type": "application/json",
                "schema": {"type": "object"},
                "stored_kind": None,
            }
        ],
        "outputs": [
            {
                "name": "artifact",
                "artifact_type": artifact_type,
                "description": "A sealed scientific document produced by the capability.",
                "required": True,
                "media_type": "application/json",
                "schema": {"type": "object"},
                "stored_kind": stored,
            }
        ],
        "preconditions": [{"id": "validated_input", "description": "The input matches the bounded schema."}],
        "postconditions": [{"id": "correctness_checked", "description": "A domain-appropriate correctness check is recorded."}],
        "evidence_kinds": ["mathematical"],
        "execution": {"execution_class": "in_process_registered", "side_effects": ["writes_artifacts"]},
        "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
        "resources": {
            "max_seconds_per_call": 5,
            "estimated_seconds_per_call": 0.2,
            "max_input_bytes": 65536,
            "max_output_bytes": 65536,
        },
        "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
        "dependencies": [],
        "licence": {"expression": "MIT"},
        "known_limitations": [
            "This is a bounded Release 1 fixture, not coverage of the scientific field.",
            "Results are computed representations and are not empirical validity.",
        ],
        "reproducibility": {
            "determinism": "deterministic",
            "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"],
        },
    }
