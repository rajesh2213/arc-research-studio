"""The JSON Schema subset a capability manifest may use to describe its inputs and outputs.

ARC validates manifests without a JSON Schema library, so a port schema may
use only the keywords below, and only where they apply to the node's type.
Anything else (``$ref``, ``oneOf``, ``format``, type lists, ...) is refused
rather than ignored, so a schema never promises a check ARC does not make.

Every node declares one ``type``: ``object``, ``array``, ``string``,
``integer``, ``number``, ``boolean`` or ``null``.

  - any type: ``type``, ``title``, ``description``, ``enum`` (non-empty,
    distinct values of the node's type), ``default`` (a value of the node's
    type within its bounds)
  - ``object``: ``properties`` (names are identifiers), ``required`` (distinct
    names from ``properties``), ``additionalProperties`` (true or false)
  - ``array``: ``items`` (required), ``minItems``, ``maxItems``
  - ``string``: ``minLength``, ``maxLength``, ``pattern`` (must compile)
  - ``integer`` and ``number``: ``minimum``, ``maximum``

Lower bounds may not exceed upper bounds. Schemas are at most 12 levels deep
and 500 nodes. This is a superset of what ``ToolExecutor`` enforces on tool
arguments today.
"""

from __future__ import annotations

import re
from typing import Any

SCHEMA_TYPES = ("object", "array", "string", "integer", "number", "boolean", "null")
MAX_SCHEMA_DEPTH = 12
MAX_SCHEMA_NODES = 500
_COMMON = frozenset({"type", "title", "description", "enum", "default"})
_BY_TYPE = {
    "object": frozenset({"properties", "required", "additionalProperties"}),
    "array": frozenset({"items", "minItems", "maxItems"}),
    "string": frozenset({"minLength", "maxLength", "pattern"}),
    "integer": frozenset({"minimum", "maximum"}),
    "number": frozenset({"minimum", "maximum"}),
    "boolean": frozenset(),
    "null": frozenset(),
}
_ALL_KEYWORDS = _COMMON.union(*_BY_TYPE.values())
_PROPERTY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_BOUNDS = (("minItems", "maxItems"), ("minLength", "maxLength"), ("minimum", "maximum"))


def _error(field: str, code: str, message: str) -> dict[str, str]:
    return {"field": field, "code": code, "message": message}


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and value not in (float("inf"), float("-inf"))


def _of_type(kind: str, value: Any) -> bool:
    if kind == "object":
        return isinstance(value, dict)
    if kind == "array":
        return isinstance(value, list)
    if kind == "string":
        return isinstance(value, str)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return _is_number(value)
    if kind == "boolean":
        return isinstance(value, bool)
    return value is None


def _within(node: dict[str, Any], kind: str, value: Any) -> bool:
    if kind in ("integer", "number"):
        low, high = node.get("minimum"), node.get("maximum")
        return not ((_is_number(low) and value < low) or (_is_number(high) and value > high))
    if kind == "string":
        low, high = node.get("minLength"), node.get("maxLength")
        return not ((_is_count(low) and len(value) < low) or (_is_count(high) and len(value) > high))
    if kind == "array":
        low, high = node.get("minItems"), node.get("maxItems")
        return not ((_is_count(low) and len(value) < low) or (_is_count(high) and len(value) > high))
    return True


def schema_errors(schema: Any, field: str) -> list[dict[str, str]]:
    """Every problem with ``schema`` as a port schema; empty when it is valid. ``field`` prefixes error locations."""
    errors: list[dict[str, str]] = []
    counter = [0]
    _node(schema, field, 1, errors, counter)
    return errors


def _node(node: Any, field: str, depth: int, errors: list[dict[str, str]], counter: list[int]) -> None:
    counter[0] += 1
    if counter[0] > MAX_SCHEMA_NODES:
        if counter[0] == MAX_SCHEMA_NODES + 1:
            errors.append(_error(field, "too_large", f"a port schema may have at most {MAX_SCHEMA_NODES} nodes"))
        return
    if depth > MAX_SCHEMA_DEPTH:
        errors.append(_error(field, "too_deep", f"a port schema may be at most {MAX_SCHEMA_DEPTH} levels deep"))
        return
    if not isinstance(node, dict):
        errors.append(_error(field, "type", "a schema node must be a JSON object"))
        return
    kind = node.get("type")
    if "type" not in node:
        errors.append(_error(f"{field}.type", "missing", f"every schema node declares a type: one of {', '.join(SCHEMA_TYPES)}"))
        return
    if not isinstance(kind, str) or kind not in SCHEMA_TYPES:
        errors.append(_error(f"{field}.type", "unsupported_value", f"type must be one of {', '.join(SCHEMA_TYPES)} (type lists are not supported)"))
        return
    allowed = _COMMON | _BY_TYPE[kind]
    for keyword in node:
        if keyword not in _ALL_KEYWORDS:
            errors.append(_error(f"{field}.{_safe(keyword)}", "unsupported_keyword", "this JSON Schema keyword is not supported in capability manifests"))
        elif keyword not in allowed:
            errors.append(_error(f"{field}.{keyword}", "inapplicable_keyword", f"{keyword} does not apply to type {kind}"))
    for keyword in ("title", "description"):
        if keyword in node and (not isinstance(node[keyword], str) or not node[keyword].strip() or len(node[keyword]) > 2000):
            errors.append(_error(f"{field}.{keyword}", "type", f"{keyword} must be non-blank text of at most 2000 characters"))
    for low, high in _BOUNDS:
        for keyword in (low, high):
            if keyword in node and keyword in allowed:
                valid = _is_number(node[keyword]) if keyword in ("minimum", "maximum") else _is_count(node[keyword])
                if not valid:
                    expected = "a finite number" if keyword in ("minimum", "maximum") else "a whole number of at least 0"
                    errors.append(_error(f"{field}.{keyword}", "type", f"{keyword} must be {expected}"))
        lower, upper = node.get(low), node.get(high)
        if low in allowed and _is_number(lower) and _is_number(upper) and lower > upper:
            errors.append(_error(f"{field}.{low}", "contradiction", f"{low} is greater than {high}"))
    if "pattern" in node and kind == "string":
        pattern = node["pattern"]
        if not isinstance(pattern, str) or not pattern:
            errors.append(_error(f"{field}.pattern", "type", "pattern must be a non-empty regular expression"))
        else:
            try:
                re.compile(pattern)
            except re.error:
                errors.append(_error(f"{field}.pattern", "invalid_value", "pattern is not a valid regular expression"))
    if "enum" in node:
        values = node["enum"]
        if not isinstance(values, list) or not values:
            errors.append(_error(f"{field}.enum", "type", "enum must be a non-empty list"))
        else:
            if any(not _of_type(kind, value) for value in values):
                errors.append(_error(f"{field}.enum", "type", f"every enum value must be of type {kind}"))
            elif len({repr((type(value).__name__, value)) for value in values}) != len(values):
                errors.append(_error(f"{field}.enum", "duplicate", "enum lists the same value more than once; keep one"))
    if "default" in node:
        value = node["default"]
        if not _of_type(kind, value):
            errors.append(_error(f"{field}.default", "type", f"default must be of type {kind}"))
        elif not _within(node, kind, value) or (isinstance(node.get("enum"), list) and value not in node["enum"]):
            errors.append(_error(f"{field}.default", "invalid_value", "default must satisfy the node's own bounds and enum"))
    if kind == "object":
        _object(node, field, depth, errors, counter)
    elif kind == "array":
        if "items" not in node:
            errors.append(_error(f"{field}.items", "missing", "an array declares the schema of its items"))
        else:
            _node(node["items"], f"{field}.items", depth + 1, errors, counter)


def _object(node: dict[str, Any], field: str, depth: int, errors: list[dict[str, str]], counter: list[int]) -> None:
    properties = node.get("properties", {})
    if not isinstance(properties, dict):
        errors.append(_error(f"{field}.properties", "type", "properties must map names to schemas"))
        properties = {}
    for name, child in properties.items():
        if not isinstance(name, str) or not _PROPERTY.match(name):
            errors.append(_error(f"{field}.properties.{_safe(name)}", "invalid_name", "property names are identifiers: letters, digits and '_', at most 64 characters"))
            continue
        _node(child, f"{field}.properties.{name}", depth + 1, errors, counter)
    if "required" in node:
        required = node["required"]
        if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
            errors.append(_error(f"{field}.required", "type", "required must be a list of property names"))
        else:
            if len(set(required)) != len(required):
                errors.append(_error(f"{field}.required", "duplicate", "required lists the same property more than once; keep one"))
            missing = sorted(set(required) - set(properties))
            if missing:
                errors.append(_error(f"{field}.required", "contradiction", "required names a property that properties does not declare"))
    if "additionalProperties" in node and not isinstance(node["additionalProperties"], bool):
        errors.append(_error(f"{field}.additionalProperties", "type", "additionalProperties must be true or false (schemas are not supported)"))


def _safe(name: Any) -> str:
    text = str(name)
    return text if _PROPERTY.match(text) else "<invalid>"
