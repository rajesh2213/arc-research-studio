"""Typed scientific documents stored as ordinary artifact bytes.

The artifact store keeps the bytes and their digest. This module checks the
JSON document before it is stored and again when a viewer asks for it. It does
not open a second store, parse pickle, or execute anything in the document.
A molecule is one representation. Tables, charts, equations and read-only
programs use the same envelope.
"""

from __future__ import annotations

import json
import math
from typing import Any

from credentials.reference import looks_like_key
from persistence.repository import canonical_fingerprint

FORMAT = "arc.scientific_document"
FORMAT_VERSION = 1
MAX_DOCUMENT_BYTES = 65_536
REPRESENTATIONS = frozenset({"table", "chart", "equation", "program", "molecular_structure"})
EVIDENCE_CLASSES = frozenset({"synthetic_fixture", "computed_representation", "independently_validated"})
ELEMENTS = frozenset({"H", "C", "N", "O", "P", "S"})
_KINDS = {
    "table": "table",
    "chart": "figure",
    "equation": "data",
    "program": "other",
    "molecular_structure": "structure",
}


class ScientificDocumentError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


def stored_kind(representation: str) -> str:
    try:
        return _KINDS[representation]
    except KeyError as exc:
        raise ScientificDocumentError("unsupported_format", "the representation is not supported") from exc


def document_bytes(document: dict[str, Any]) -> bytes:
    return json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def seal_document(document: dict[str, Any]) -> dict[str, Any]:
    """Validate ``document`` and set ``content_fingerprint`` from the other fields."""
    body = {key: value for key, value in document.items() if key != "content_fingerprint"}
    checked = _document(body)
    checked["content_fingerprint"] = canonical_fingerprint(checked)
    raw = document_bytes(checked)
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ScientificDocumentError("too_large", "the scientific document exceeds its size limit")
    return checked


def read_document(raw: bytes) -> dict[str, Any]:
    """Parse and check stored bytes, including the content fingerprint."""
    if not isinstance(raw, (bytes, bytearray)) or raw.startswith(b"\x80"):
        raise ScientificDocumentError("unsupported_format", "the artifact is not a scientific document")
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise ScientificDocumentError("too_large", "the scientific document exceeds its size limit")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScientificDocumentError("unsupported_format", "the artifact is not a scientific document") from exc
    if not isinstance(parsed, dict):
        raise ScientificDocumentError("malformed", "the scientific document is malformed")
    fingerprint = parsed.get("content_fingerprint")
    body = {key: value for key, value in parsed.items() if key != "content_fingerprint"}
    checked = _document(body)
    expected = canonical_fingerprint(checked)
    if fingerprint != expected:
        raise ScientificDocumentError("integrity", "the scientific document fingerprint does not match")
    checked["content_fingerprint"] = expected
    return checked


def _document(body: dict[str, Any]) -> dict[str, Any]:
    _reject_secrets(body)
    if set(body) != {
        "format",
        "format_version",
        "representation",
        "title",
        "evidence_class",
        "coordinate_system",
        "units",
        "limitations",
        "provenance",
        "payload",
    }:
        raise ScientificDocumentError("malformed", "the scientific document has an unexpected field")
    if body["format"] != FORMAT or body["format_version"] != FORMAT_VERSION:
        raise ScientificDocumentError("unsupported_format", "the scientific document format is not supported")
    representation = body["representation"]
    if representation not in REPRESENTATIONS:
        raise ScientificDocumentError("unsupported_format", "the representation is not supported")
    if body["evidence_class"] not in EVIDENCE_CLASSES:
        raise ScientificDocumentError("malformed", "the evidence class is not supported")
    title = body["title"]
    if not isinstance(title, str) or not title.strip() or len(title) > 200:
        raise ScientificDocumentError("malformed", "the title is invalid")
    limitations = body["limitations"]
    if not isinstance(limitations, list) or not limitations or any(not isinstance(item, str) or not item.strip() for item in limitations):
        raise ScientificDocumentError("malformed", "limitations must be stated")
    units = body["units"]
    if not isinstance(units, dict):
        raise ScientificDocumentError("malformed", "units are invalid")
    coordinate_system = body["coordinate_system"]
    if coordinate_system is not None and not isinstance(coordinate_system, str):
        raise ScientificDocumentError("malformed", "the coordinate system is invalid")
    provenance = _provenance(body["provenance"])
    payload = _payload(representation, body["payload"], units, coordinate_system)
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "representation": representation,
        "title": title.strip(),
        "evidence_class": body["evidence_class"],
        "coordinate_system": coordinate_system,
        "units": dict(units),
        "limitations": list(limitations),
        "provenance": provenance,
        "payload": payload,
    }


def _provenance(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ScientificDocumentError("malformed", "provenance is invalid")
    required = ("capability_id", "capability_version", "input_fingerprint", "producer")
    if set(value) != set(required):
        raise ScientificDocumentError("malformed", "provenance is invalid")
    if any(not isinstance(value[key], str) or not value[key].strip() for key in required):
        raise ScientificDocumentError("malformed", "provenance is invalid")
    if len(value["input_fingerprint"]) != 64:
        raise ScientificDocumentError("malformed", "provenance is invalid")
    return {key: value[key] for key in required}


def _payload(representation: str, payload: Any, units: dict[str, Any], coordinate_system: Any) -> dict[str, Any]:
    if representation == "molecular_structure":
        return _molecule(payload, units, coordinate_system)
    if representation == "table":
        return _table(payload)
    if representation == "chart":
        return _chart(payload)
    if representation == "equation":
        return _equation(payload)
    return _program(payload)


def _molecule(payload: Any, units: dict[str, Any], coordinate_system: Any) -> dict[str, Any]:
    if units.get("length") != "angstrom" or coordinate_system != "right_handed_cartesian":
        raise ScientificDocumentError("malformed", "molecular coordinates must stay in angstroms on a right-handed cartesian frame")
    if not isinstance(payload, dict) or set(payload) != {"formula", "atoms", "bonds", "checks"}:
        raise ScientificDocumentError("malformed", "the molecular structure is malformed")
    formula = payload["formula"]
    if not isinstance(formula, str) or not formula.strip() or len(formula) > 64:
        raise ScientificDocumentError("malformed", "the formula is invalid")
    atoms = payload["atoms"]
    bonds = payload["bonds"]
    if not isinstance(atoms, list) or not atoms or len(atoms) > 64 or not isinstance(bonds, list):
        raise ScientificDocumentError("malformed", "the atom or bond list is invalid")
    indexes: set[int] = set()
    stored_atoms = []
    for atom in atoms:
        if not isinstance(atom, dict) or set(atom) != {"index", "element", "x", "y", "z"}:
            raise ScientificDocumentError("malformed", "an atom is malformed")
        index = atom["index"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index in indexes:
            raise ScientificDocumentError("malformed", "atom indexes must be stable unique integers")
        if atom["element"] not in ELEMENTS:
            raise ScientificDocumentError("malformed", "an element is not supported")
        coordinates = []
        for key in ("x", "y", "z"):
            value = atom[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ScientificDocumentError("malformed", "a coordinate is invalid")
            coordinates.append(float(value))
        indexes.add(index)
        stored_atoms.append({"index": index, "element": atom["element"], "x": coordinates[0], "y": coordinates[1], "z": coordinates[2]})
    stored_bonds = []
    seen: set[tuple[int, int]] = set()
    for bond in bonds:
        if not isinstance(bond, dict) or set(bond) != {"a", "b", "order"}:
            raise ScientificDocumentError("malformed", "a bond is malformed")
        left, right, order = bond["a"], bond["b"], bond["order"]
        if isinstance(left, bool) or isinstance(right, bool) or not isinstance(left, int) or not isinstance(right, int):
            raise ScientificDocumentError("malformed", "a bond does not reference stored atoms")
        if left not in indexes or right not in indexes or left == right:
            raise ScientificDocumentError("malformed", "a bond does not reference stored atoms")
        if order not in (1, 2, 3):
            raise ScientificDocumentError("malformed", "a bond order is invalid")
        pair = (min(left, right), max(left, right))
        if pair in seen:
            raise ScientificDocumentError("malformed", "a bond is repeated")
        seen.add(pair)
        stored_bonds.append({"a": left, "b": right, "order": order})
    return {"formula": formula, "atoms": stored_atoms, "bonds": stored_bonds, "checks": _checks(payload["checks"])}


def _checks(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        raise ScientificDocumentError("malformed", "validation checks are invalid")
    checks = []
    for item in value:
        if not isinstance(item, dict) or set(item) != {"name", "method", "expected", "observed", "unit", "passed"}:
            raise ScientificDocumentError("malformed", "a validation check is invalid")
        if any(not isinstance(item[key], str) or not item[key].strip() for key in ("name", "method", "expected", "observed", "unit")):
            raise ScientificDocumentError("malformed", "a validation check is invalid")
        if not isinstance(item["passed"], bool):
            raise ScientificDocumentError("malformed", "a validation check is invalid")
        checks.append({key: item[key] for key in ("name", "method", "expected", "observed", "unit", "passed")})
    return checks


def _table(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"columns", "rows"}:
        raise ScientificDocumentError("malformed", "the table is malformed")
    columns = payload["columns"]
    rows = payload["rows"]
    if not isinstance(columns, list) or not columns or any(not isinstance(item, str) or not item.strip() for item in columns):
        raise ScientificDocumentError("malformed", "the table columns are invalid")
    if not isinstance(rows, list) or len(rows) > 200:
        raise ScientificDocumentError("malformed", "the table rows are invalid")
    stored_rows = []
    for row in rows:
        if not isinstance(row, list) or len(row) != len(columns):
            raise ScientificDocumentError("malformed", "a table row does not match the columns")
        if any(not isinstance(cell, (str, int, float)) or isinstance(cell, bool) for cell in row):
            raise ScientificDocumentError("malformed", "a table cell is invalid")
        stored_rows.append(list(row))
    return {"columns": list(columns), "rows": stored_rows}


def _chart(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"series"}:
        raise ScientificDocumentError("malformed", "the chart is malformed")
    series = payload["series"]
    if not isinstance(series, list) or not series or len(series) > 40:
        raise ScientificDocumentError("malformed", "the chart series is invalid")
    stored = []
    for item in series:
        if not isinstance(item, dict) or set(item) != {"label", "value"}:
            raise ScientificDocumentError("malformed", "a chart point is invalid")
        if not isinstance(item["label"], str) or not item["label"].strip():
            raise ScientificDocumentError("malformed", "a chart label is invalid")
        if isinstance(item["value"], bool) or not isinstance(item["value"], (int, float)) or not math.isfinite(float(item["value"])):
            raise ScientificDocumentError("malformed", "a chart value is invalid")
        stored.append({"label": item["label"], "value": float(item["value"])})
    return {"series": stored}


def _equation(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"expression"}:
        raise ScientificDocumentError("malformed", "the equation is malformed")
    expression = payload["expression"]
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 500:
        raise ScientificDocumentError("malformed", "the expression is invalid")
    return {"expression": expression}


def _program(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict) or set(payload) != {"language", "source"}:
        raise ScientificDocumentError("malformed", "the program artifact is malformed")
    language, source = payload["language"], payload["source"]
    if not isinstance(language, str) or not language.strip() or len(language) > 40:
        raise ScientificDocumentError("malformed", "the program language is invalid")
    if not isinstance(source, str) or not source.strip() or len(source) > 4000:
        raise ScientificDocumentError("malformed", "the program source is invalid")
    return {"language": language, "source": source}


def _reject_secrets(value: Any) -> None:
    if isinstance(value, str):
        if looks_like_key(value) or "OPENAI_API_KEY" in value or value.startswith("sk-"):
            raise ScientificDocumentError("secret", "a scientific document cannot carry a credential")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if key.startswith("__"):
                raise ScientificDocumentError("malformed", "the scientific document is malformed")
            _reject_secrets(key)
            _reject_secrets(item)
        return
    if isinstance(value, list):
        for item in value:
            _reject_secrets(item)
