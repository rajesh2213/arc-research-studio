"""E3.1 — Typed measurement definitions, units, validation, and descriptive stats.

Deterministic only. Missing values stay missing. No invented statistics or
independence claims. Decimal-safe comparisons for thresholds.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import uuid
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from typing import Any, Mapping

from programs.store import ProgramError

SCHEMA_VERSION = 1
CONVERSION_RULE_VERSION = "e3.1.units.v1"
STATS_FORMULA_VERSION = "e3.1.descriptive.sample.v1"
_MDEF = re.compile(r"^mdef-[a-z0-9]{8,32}\Z")
_MOBS = re.compile(r"^mobs-[a-z0-9]{8,32}\Z")
_QUANTIZE = Decimal("0.0000000001")

MEASUREMENT_TYPES = frozenset({"integer", "decimal", "boolean", "category", "text"})
COMPARISON_OPS = frozenset(
    {
        "eq",
        "neq",
        "gt",
        "gte",
        "lt",
        "lte",
        "between",
        "outside",
        "in_set",
        "bool_eq",
    }
)
AGGREGATIONS = frozenset(
    {"min", "max", "mean", "median", "count", "pass_count", "fail_count", "none"}
)
CRITERION_RESULTS = frozenset(
    {
        "passed",
        "failed",
        "inconclusive",
        "insufficient_data",
        "not_evaluable",
        "invalid_measurement",
        "unit_mismatch",
    }
)

# Canonical unit -> (dimension, scale_to_base, display)
# Temperature °C/°F use dedicated conversion (affine), not pure scale.
_UNIT_REGISTRY: dict[str, dict[str, Any]] = {
    "1": {"dimension": "dimensionless", "scale": Decimal("1"), "symbol": "1"},
    "%": {"dimension": "dimensionless", "scale": Decimal("0.01"), "symbol": "%"},
    "ms": {"dimension": "time", "scale": Decimal("0.001"), "symbol": "ms"},
    "s": {"dimension": "time", "scale": Decimal("1"), "symbol": "s"},
    "min": {"dimension": "time", "scale": Decimal("60"), "symbol": "min"},
    "Hz": {"dimension": "frequency", "scale": Decimal("1"), "symbol": "Hz"},
    "kHz": {"dimension": "frequency", "scale": Decimal("1000"), "symbol": "kHz"},
    "m": {"dimension": "length", "scale": Decimal("1"), "symbol": "m"},
    "cm": {"dimension": "length", "scale": Decimal("0.01"), "symbol": "cm"},
    "mm": {"dimension": "length", "scale": Decimal("0.001"), "symbol": "mm"},
    "km": {"dimension": "length", "scale": Decimal("1000"), "symbol": "km"},
    "kg": {"dimension": "mass", "scale": Decimal("1"), "symbol": "kg"},
    "g": {"dimension": "mass", "scale": Decimal("0.001"), "symbol": "g"},
    "pp": {"dimension": "dimensionless", "scale": Decimal("1"), "symbol": "pp"},
    "°C": {"dimension": "temperature", "scale": None, "symbol": "°C"},
    "°F": {"dimension": "temperature", "scale": None, "symbol": "°F"},
    "K": {"dimension": "temperature", "scale": None, "symbol": "K"},
}

_BASE_UNIT = {
    "dimensionless": "1",
    "time": "s",
    "frequency": "Hz",
    "length": "m",
    "mass": "kg",
    "temperature": "K",
}


def new_measurement_definition_id() -> str:
    return f"mdef-{uuid.uuid4().hex[:16]}"


def new_observation_id() -> str:
    return f"mobs-{uuid.uuid4().hex[:16]}"


def known_units() -> list[str]:
    return sorted(_UNIT_REGISTRY.keys())


def unit_info(unit: str) -> dict[str, Any]:
    if unit not in _UNIT_REGISTRY:
        raise ProgramError(
            "unknown_unit",
            f"unit '{unit}' is not in the E3.1 registry",
            fields=["unit"],
        )
    info = _UNIT_REGISTRY[unit]
    return {
        "unit": unit,
        "dimension": info["dimension"],
        "symbol": info["symbol"],
        "conversion_rule_version": CONVERSION_RULE_VERSION,
    }


def parse_decimal(value: Any, *, field: str = "value") -> Decimal:
    if isinstance(value, bool) or value is None:
        raise ProgramError(
            "invalid_numeric_value",
            "boolean/null cannot be coerced to a number",
            fields=[field],
        )
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ProgramError(
                "non_finite_number",
                "NaN and infinity are not allowed",
                fields=[field],
            )
        text = format(value, ".15g")
    elif isinstance(value, int):
        text = str(value)
    elif isinstance(value, Decimal):
        if not value.is_finite():
            raise ProgramError(
                "non_finite_number",
                "NaN and infinity are not allowed",
                fields=[field],
            )
        return value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise ProgramError(
                "invalid_numeric_value",
                "empty numeric string",
                fields=[field],
            )
        lowered = text.lower()
        if lowered in {"nan", "inf", "+inf", "-inf", "infinity", "-infinity"}:
            raise ProgramError(
                "non_finite_number",
                "NaN and infinity are not allowed",
                fields=[field],
            )
    else:
        raise ProgramError(
            "invalid_numeric_value",
            "value is not a supported numeric type",
            fields=[field],
        )
    try:
        parsed = Decimal(text)
    except (InvalidOperation, ValueError) as exc:
        raise ProgramError(
            "invalid_numeric_value",
            "malformed numeric value",
            fields=[field],
        ) from exc
    if not parsed.is_finite():
        raise ProgramError(
            "non_finite_number",
            "NaN and infinity are not allowed",
            fields=[field],
        )
    return parsed


def decimal_to_str(value: Decimal) -> str:
    quantized = value.quantize(_QUANTIZE, rounding=ROUND_HALF_EVEN) if value.is_finite() else value
    text = format(quantized.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def convert_unit(
    value: Decimal, *, from_unit: str, to_unit: str
) -> dict[str, Any]:
    src = unit_info(from_unit)
    dst = unit_info(to_unit)
    if src["dimension"] != dst["dimension"]:
        raise ProgramError(
            "incompatible_dimension",
            f"cannot convert {from_unit} ({src['dimension']}) to {to_unit} ({dst['dimension']})",
            fields=["unit"],
        )
    dimension = src["dimension"]
    if dimension == "temperature":
        kelvin = _to_kelvin(value, from_unit)
        converted = _from_kelvin(kelvin, to_unit)
    else:
        src_scale = _UNIT_REGISTRY[from_unit]["scale"]
        dst_scale = _UNIT_REGISTRY[to_unit]["scale"]
        if src_scale is None or dst_scale is None:
            raise ProgramError(
                "unsupported_conversion",
                "conversion is not supported for these units",
                fields=["unit"],
            )
        base = value * src_scale
        converted = base / dst_scale
    return {
        "original_value": decimal_to_str(value),
        "original_unit": from_unit,
        "normalized_value": decimal_to_str(converted),
        "normalized_unit": to_unit,
        "dimension": dimension,
        "conversion_rule_version": CONVERSION_RULE_VERSION,
    }


def _to_kelvin(value: Decimal, unit: str) -> Decimal:
    if unit == "K":
        return value
    if unit == "°C":
        return value + Decimal("273.15")
    if unit == "°F":
        return (value - Decimal("32")) * Decimal("5") / Decimal("9") + Decimal("273.15")
    raise ProgramError("unsupported_conversion", "temperature unit unsupported", fields=["unit"])


def _from_kelvin(kelvin: Decimal, unit: str) -> Decimal:
    if unit == "K":
        return kelvin
    if unit == "°C":
        return kelvin - Decimal("273.15")
    if unit == "°F":
        return (kelvin - Decimal("273.15")) * Decimal("9") / Decimal("5") + Decimal("32")
    raise ProgramError("unsupported_conversion", "temperature unit unsupported", fields=["unit"])


def normalize_measurement_definitions(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProgramError(
            "invalid_measurement_definition",
            "measurement_definitions must be a list",
            fields=["measurement_definitions"],
        )
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw[:64]):
        if not isinstance(item, Mapping):
            raise ProgramError(
                "invalid_measurement_definition",
                "measurement definition must be an object",
                fields=["measurement_definitions"],
            )
        mid = item.get("measurement_definition_id") or new_measurement_definition_id()
        if not isinstance(mid, str) or _MDEF.fullmatch(mid) is None:
            raise ProgramError(
                "invalid_measurement_definition",
                "measurement_definition_id is invalid",
                fields=["measurement_definition_id"],
            )
        if mid in seen:
            raise ProgramError(
                "invalid_measurement_definition",
                "duplicate measurement_definition_id",
                fields=["measurement_definition_id"],
            )
        seen.add(mid)
        data_type = item.get("data_type")
        if data_type not in MEASUREMENT_TYPES:
            raise ProgramError(
                "unsupported_data_type",
                "measurement data_type is unsupported",
                fields=["data_type"],
            )
        name = str(item.get("name") or "").strip()
        if not name:
            raise ProgramError(
                "invalid_measurement_definition",
                "measurement name is required",
                fields=["name"],
            )
        unit = item.get("unit")
        if data_type in {"integer", "decimal"}:
            if not isinstance(unit, str) or not unit.strip():
                raise ProgramError(
                    "missing_required_unit",
                    "numeric measurements require a unit",
                    fields=["unit"],
                )
            unit_info(unit)
        elif unit is not None and unit != "":
            if not isinstance(unit, str):
                raise ProgramError(
                    "invalid_measurement_definition",
                    "unit must be a string",
                    fields=["unit"],
                )
            unit_info(unit)

        categories = item.get("categories")
        if data_type == "category":
            if not isinstance(categories, list) or not categories:
                raise ProgramError(
                    "invalid_measurement_definition",
                    "category measurements require a non-empty categories list",
                    fields=["categories"],
                )
            categories = [str(c)[:200] for c in categories][:64]
        else:
            categories = []

        required = bool(item.get("required", True))
        aggregation = item.get("aggregation") or "none"
        if aggregation not in AGGREGATIONS:
            raise ProgramError(
                "invalid_measurement_definition",
                "unsupported aggregation",
                fields=["aggregation"],
            )
        expected_samples = item.get("expected_sample_count")
        if expected_samples is not None:
            if isinstance(expected_samples, bool) or not isinstance(expected_samples, int) or expected_samples < 1:
                raise ProgramError(
                    "invalid_measurement_definition",
                    "expected_sample_count must be a positive integer",
                    fields=["expected_sample_count"],
                )

        range_min = item.get("range_min")
        range_max = item.get("range_max")
        parsed_min = parse_decimal(range_min, field="range_min") if range_min is not None else None
        parsed_max = parse_decimal(range_max, field="range_max") if range_max is not None else None
        if parsed_min is not None and parsed_max is not None and parsed_min > parsed_max:
            raise ProgramError(
                "invalid_threshold_range",
                "range_min must be <= range_max",
                fields=["range_min", "range_max"],
            )

        tolerance = item.get("tolerance")
        parsed_tol = None
        if tolerance is not None:
            parsed_tol = parse_decimal(tolerance, field="tolerance")
            if parsed_tol < 0:
                raise ProgramError(
                    "invalid_tolerance",
                    "tolerance must be non-negative",
                    fields=["tolerance"],
                )

        out.append(
            {
                "measurement_definition_id": mid,
                "name": name[:200],
                "description": str(item.get("description") or "")[:4000],
                "data_type": data_type,
                "unit": unit if isinstance(unit, str) else None,
                "range_min": decimal_to_str(parsed_min) if parsed_min is not None else None,
                "range_max": decimal_to_str(parsed_max) if parsed_max is not None else None,
                "tolerance": decimal_to_str(parsed_tol) if parsed_tol is not None else None,
                "categories": categories,
                "required": required,
                "aggregation": aggregation,
                "expected_sample_count": expected_samples,
                "measurement_method": str(item.get("measurement_method") or "")[:2000],
                "schema_version": SCHEMA_VERSION,
                "index": index,
            }
        )
    return out


def normalize_structured_criteria(raw: Any, definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProgramError(
            "invalid_comparison_criterion",
            "structured_criteria must be a list",
            fields=["structured_criteria"],
        )
    by_id = {d["measurement_definition_id"]: d for d in definitions}
    out: list[dict[str, Any]] = []
    for index, item in enumerate(raw[:64]):
        if not isinstance(item, Mapping):
            raise ProgramError(
                "invalid_comparison_criterion",
                "structured criterion must be an object",
                fields=["structured_criteria"],
            )
        mid = item.get("measurement_definition_id")
        if mid not in by_id:
            raise ProgramError(
                "invalid_measurement_definition",
                "criterion references unknown measurement_definition_id",
                fields=["measurement_definition_id"],
            )
        definition = by_id[mid]
        op = item.get("operator")
        if op not in COMPARISON_OPS:
            raise ProgramError(
                "invalid_comparison_criterion",
                "unsupported comparison operator",
                fields=["operator"],
            )
        kind = item.get("kind")
        if kind not in {"success", "failure"}:
            raise ProgramError(
                "invalid_comparison_criterion",
                "criterion kind must be success or failure",
                fields=["kind"],
            )
        threshold = item.get("threshold")
        threshold_high = item.get("threshold_high")
        unit = item.get("unit") or definition.get("unit")
        if definition["data_type"] in {"integer", "decimal"}:
            if op in {"between", "outside"}:
                if threshold is None or threshold_high is None:
                    raise ProgramError(
                        "invalid_comparison_criterion",
                        "range criteria require threshold and threshold_high",
                        fields=["threshold"],
                    )
                lo = parse_decimal(threshold, field="threshold")
                hi = parse_decimal(threshold_high, field="threshold_high")
                if lo > hi:
                    raise ProgramError(
                        "invalid_threshold_range",
                        "threshold must be <= threshold_high",
                        fields=["threshold"],
                    )
                threshold_s = decimal_to_str(lo)
                threshold_high_s = decimal_to_str(hi)
            elif op == "bool_eq":
                raise ProgramError(
                    "invalid_comparison_criterion",
                    "bool_eq is not valid for numeric measurements",
                    fields=["operator"],
                )
            else:
                if threshold is None:
                    raise ProgramError(
                        "invalid_comparison_criterion",
                        "threshold is required",
                        fields=["threshold"],
                    )
                threshold_s = decimal_to_str(parse_decimal(threshold, field="threshold"))
                threshold_high_s = None
            if not isinstance(unit, str) or not unit.strip():
                raise ProgramError(
                    "missing_required_unit",
                    "numeric criteria require a unit",
                    fields=["unit"],
                )
            unit_info(unit)
            if definition.get("unit"):
                # Dimension compatibility with definition unit
                if unit_info(unit)["dimension"] != unit_info(str(definition["unit"]))["dimension"]:
                    raise ProgramError(
                        "incompatible_dimension",
                        "criterion unit dimension differs from measurement definition",
                        fields=["unit"],
                    )
        elif definition["data_type"] == "boolean":
            if op != "bool_eq":
                raise ProgramError(
                    "invalid_comparison_criterion",
                    "boolean measurements require bool_eq",
                    fields=["operator"],
                )
            if not isinstance(threshold, bool):
                raise ProgramError(
                    "invalid_comparison_criterion",
                    "boolean threshold must be a boolean",
                    fields=["threshold"],
                )
            threshold_s = threshold
            threshold_high_s = None
            unit = None
        elif definition["data_type"] == "category":
            if op != "in_set" and op != "eq":
                raise ProgramError(
                    "invalid_comparison_criterion",
                    "category criteria require eq or in_set",
                    fields=["operator"],
                )
            if op == "eq":
                threshold_s = str(threshold)
                threshold_high_s = None
            else:
                if not isinstance(threshold, list) or not threshold:
                    raise ProgramError(
                        "invalid_comparison_criterion",
                        "in_set requires a non-empty list threshold",
                        fields=["threshold"],
                    )
                threshold_s = [str(x)[:200] for x in threshold][:64]
                threshold_high_s = None
            unit = None
        else:
            threshold_s = str(threshold) if threshold is not None else None
            threshold_high_s = None
            unit = None

        tolerance = item.get("tolerance")
        tol_s = None
        if tolerance is not None:
            tol = parse_decimal(tolerance, field="tolerance")
            if tol < 0:
                raise ProgramError(
                    "invalid_tolerance",
                    "tolerance must be non-negative",
                    fields=["tolerance"],
                )
            tol_s = decimal_to_str(tol)

        out.append(
            {
                "criterion_id": str(item.get("criterion_id") or f"scrit-{kind}-{index}"),
                "kind": kind,
                "measurement_definition_id": mid,
                "operator": op,
                "threshold": threshold_s,
                "threshold_high": threshold_high_s,
                "unit": unit,
                "tolerance": tol_s,
                "aggregation": item.get("aggregation") or definition.get("aggregation") or "none",
                "schema_version": SCHEMA_VERSION,
            }
        )
    return out


def validate_observation_value(
    definition: Mapping[str, Any],
    *,
    raw_value: Any,
    unit: str | None,
) -> dict[str, Any]:
    data_type = definition.get("data_type")
    findings: list[dict[str, Any]] = []
    status = "valid"
    normalized_value: Any = None
    normalized_unit = None
    original_unit = unit

    if data_type == "integer":
        number = parse_decimal(raw_value, field="value")
        if number != number.to_integral_value():
            raise ProgramError(
                "invalid_numeric_value",
                "integer measurement requires an integral value",
                fields=["value"],
            )
        if not unit:
            raise ProgramError("missing_required_unit", "unit is required", fields=["unit"])
        conv = convert_unit(number, from_unit=unit, to_unit=str(definition.get("unit") or unit))
        normalized_value = conv["normalized_value"]
        normalized_unit = conv["normalized_unit"]
        status, findings = _range_check(definition, Decimal(normalized_value), findings, status)
    elif data_type == "decimal":
        number = parse_decimal(raw_value, field="value")
        if not unit:
            raise ProgramError("missing_required_unit", "unit is required", fields=["unit"])
        conv = convert_unit(number, from_unit=unit, to_unit=str(definition.get("unit") or unit))
        normalized_value = conv["normalized_value"]
        normalized_unit = conv["normalized_unit"]
        status, findings = _range_check(definition, Decimal(normalized_value), findings, status)
    elif data_type == "boolean":
        if not isinstance(raw_value, bool):
            raise ProgramError(
                "invalid_numeric_value",
                "boolean measurement requires a boolean",
                fields=["value"],
            )
        normalized_value = raw_value
    elif data_type == "category":
        text = str(raw_value)
        cats = list(definition.get("categories") or [])
        if text not in cats:
            status = "invalid"
            findings.append(
                {
                    "code": "category_not_allowed",
                    "detail": f"value '{text}' is not in declared categories",
                }
            )
        normalized_value = text
    else:
        text = str(raw_value)
        if len(text) > 4000:
            raise ProgramError(
                "invalid_measurement_definition",
                "text measurement exceeds 4000 characters",
                fields=["value"],
            )
        normalized_value = text

    return {
        "validation_status": status,
        "findings": findings,
        "original_value": _serialize_raw(raw_value),
        "original_unit": original_unit,
        "normalized_value": normalized_value,
        "normalized_unit": normalized_unit,
        "conversion_rule_version": CONVERSION_RULE_VERSION if normalized_unit else None,
    }


def _range_check(
    definition: Mapping[str, Any],
    value: Decimal,
    findings: list[dict[str, Any]],
    status: str,
) -> tuple[str, list[dict[str, Any]]]:
    lo = definition.get("range_min")
    hi = definition.get("range_max")
    if lo is not None and value < Decimal(str(lo)):
        status = "out_of_range"
        findings.append({"code": "below_range_min", "detail": f"value < {lo}"})
    if hi is not None and value > Decimal(str(hi)):
        status = "out_of_range"
        findings.append({"code": "above_range_max", "detail": f"value > {hi}"})
    return status, findings


def _serialize_raw(value: Any) -> Any:
    if isinstance(value, Decimal):
        return decimal_to_str(value)
    if isinstance(value, float):
        return decimal_to_str(parse_decimal(value))
    return value


def evaluate_structured_criterion(
    criterion: Mapping[str, Any],
    definition: Mapping[str, Any],
    observations: list[Mapping[str, Any]],
) -> dict[str, Any]:
    usable = [
        o
        for o in observations
        if o.get("measurement_definition_id") == criterion.get("measurement_definition_id")
        and o.get("validation_status") in {"valid", "out_of_range"}
    ]
    invalid = [
        o
        for o in observations
        if o.get("measurement_definition_id") == criterion.get("measurement_definition_id")
        and o.get("validation_status") == "invalid"
    ]
    if not usable and not invalid:
        return {
            "criterion_id": criterion.get("criterion_id"),
            "kind": criterion.get("kind"),
            "result": "insufficient_data",
            "method": "deterministic_structured_comparison",
            "observation_ids": [],
            "aggregate_value": None,
            "unit": criterion.get("unit") or definition.get("unit"),
            "operator": criterion.get("operator"),
            "threshold": criterion.get("threshold"),
            "threshold_high": criterion.get("threshold_high"),
            "tolerance": criterion.get("tolerance"),
            "uncertainty": "No observations recorded for this measurement definition.",
        }
    if not usable and invalid:
        return {
            "criterion_id": criterion.get("criterion_id"),
            "kind": criterion.get("kind"),
            "result": "invalid_measurement",
            "method": "deterministic_structured_comparison",
            "observation_ids": [o.get("observation_id") for o in invalid],
            "aggregate_value": None,
            "unit": criterion.get("unit") or definition.get("unit"),
            "operator": criterion.get("operator"),
            "threshold": criterion.get("threshold"),
            "threshold_high": criterion.get("threshold_high"),
            "tolerance": criterion.get("tolerance"),
            "uncertainty": "Only invalid observations are available.",
        }

    aggregation = criterion.get("aggregation") or definition.get("aggregation") or "none"
    try:
        aggregate = aggregate_observations(usable, aggregation=str(aggregation), definition=definition)
    except ProgramError as exc:
        if exc.code in {"unit_mismatch", "incompatible_dimension", "unsupported_conversion"}:
            return {
                "criterion_id": criterion.get("criterion_id"),
                "kind": criterion.get("kind"),
                "result": "unit_mismatch",
                "method": "deterministic_structured_comparison",
                "observation_ids": [o.get("observation_id") for o in usable],
                "aggregate_value": None,
                "unit": criterion.get("unit"),
                "operator": criterion.get("operator"),
                "threshold": criterion.get("threshold"),
                "threshold_high": criterion.get("threshold_high"),
                "tolerance": criterion.get("tolerance"),
                "uncertainty": str(exc),
            }
        raise

    if aggregate.get("result") == "insufficient_data":
        return {
            "criterion_id": criterion.get("criterion_id"),
            "kind": criterion.get("kind"),
            "result": "insufficient_data",
            "method": "deterministic_structured_comparison",
            "observation_ids": [o.get("observation_id") for o in usable],
            "aggregate_value": None,
            "unit": aggregate.get("unit"),
            "operator": criterion.get("operator"),
            "threshold": criterion.get("threshold"),
            "threshold_high": criterion.get("threshold_high"),
            "tolerance": criterion.get("tolerance"),
            "uncertainty": aggregate.get("detail"),
            "statistics": aggregate,
        }

    compared = compare_values(
        observed=aggregate.get("value"),
        operator=str(criterion.get("operator")),
        threshold=criterion.get("threshold"),
        threshold_high=criterion.get("threshold_high"),
        tolerance=criterion.get("tolerance"),
        data_type=str(definition.get("data_type")),
        unit=aggregate.get("unit"),
        criterion_unit=criterion.get("unit") or definition.get("unit"),
    )
    return {
        "criterion_id": criterion.get("criterion_id"),
        "kind": criterion.get("kind"),
        "result": compared["result"],
        "method": "deterministic_structured_comparison",
        "observation_ids": [o.get("observation_id") for o in usable],
        "excluded_observation_ids": [o.get("observation_id") for o in invalid],
        "aggregate_value": aggregate.get("value"),
        "unit": compared.get("unit"),
        "operator": criterion.get("operator"),
        "threshold": criterion.get("threshold"),
        "threshold_high": criterion.get("threshold_high"),
        "tolerance": criterion.get("tolerance"),
        "uncertainty": compared.get("detail"),
        "statistics": aggregate,
        "comparison": compared,
    }


def aggregate_observations(
    observations: list[Mapping[str, Any]],
    *,
    aggregation: str,
    definition: Mapping[str, Any],
) -> dict[str, Any]:
    if aggregation not in AGGREGATIONS:
        raise ProgramError(
            "invalid_measurement_definition",
            "unsupported aggregation",
            fields=["aggregation"],
        )
    if aggregation == "none":
        if len(observations) != 1:
            return {
                "result": "insufficient_data",
                "detail": "aggregation=none requires exactly one observation",
                "sample_count": len(observations),
                "value": None,
                "unit": definition.get("unit"),
            }
        obs = observations[0]
        return {
            "result": "ok",
            "value": obs.get("normalized_value"),
            "unit": obs.get("normalized_unit") or definition.get("unit"),
            "sample_count": 1,
            "observation_ids": [obs.get("observation_id")],
            "formula_version": STATS_FORMULA_VERSION,
        }

    data_type = definition.get("data_type")
    if data_type not in {"integer", "decimal"} and aggregation not in {"count"}:
        return {
            "result": "insufficient_data",
            "detail": "non-numeric aggregation not supported for this type",
            "sample_count": len(observations),
            "value": None,
            "unit": definition.get("unit"),
        }

    values: list[Decimal] = []
    obs_ids: list[str] = []
    unit = None
    for obs in observations:
        if obs.get("validation_status") not in {"valid"}:
            continue
        nu = obs.get("normalized_unit") or definition.get("unit")
        if unit is None:
            unit = nu
        elif nu != unit:
            raise ProgramError(
                "unit_mismatch",
                "observations do not share a normalized unit",
                fields=["unit"],
            )
        values.append(parse_decimal(obs.get("normalized_value"), field="normalized_value"))
        obs_ids.append(str(obs.get("observation_id")))

    if aggregation == "count":
        return {
            "result": "ok",
            "value": len(values),
            "unit": "1",
            "sample_count": len(values),
            "observation_ids": obs_ids,
            "formula_version": STATS_FORMULA_VERSION,
        }
    if not values:
        return {
            "result": "insufficient_data",
            "detail": "no valid numeric observations",
            "sample_count": 0,
            "value": None,
            "unit": unit or definition.get("unit"),
        }

    if aggregation == "min":
        value: Any = decimal_to_str(min(values))
    elif aggregation == "max":
        value = decimal_to_str(max(values))
    elif aggregation == "mean":
        value = decimal_to_str(sum(values) / Decimal(len(values)))
    elif aggregation == "median":
        floats = [float(v) for v in values]
        value = decimal_to_str(parse_decimal(statistics.median(floats)))
    else:
        value = None
    return {
        "result": "ok",
        "value": value,
        "unit": unit,
        "sample_count": len(values),
        "observation_ids": obs_ids,
        "min": decimal_to_str(min(values)),
        "max": decimal_to_str(max(values)),
        "mean": decimal_to_str(sum(values) / Decimal(len(values))),
        "median": decimal_to_str(parse_decimal(statistics.median([float(v) for v in values]))),
        "range": decimal_to_str(max(values) - min(values)),
        "variance": (
            decimal_to_str(parse_decimal(statistics.variance([float(v) for v in values])))
            if len(values) >= 2
            else None
        ),
        "stdev": (
            decimal_to_str(parse_decimal(statistics.stdev([float(v) for v in values])))
            if len(values) >= 2
            else None
        ),
        "formula_version": STATS_FORMULA_VERSION,
        "variance_convention": "sample_n_minus_1",
        "excluded": [
            {"observation_id": o.get("observation_id"), "reason": o.get("validation_status")}
            for o in observations
            if o.get("validation_status") != "valid"
        ],
    }


def compare_values(
    *,
    observed: Any,
    operator: str,
    threshold: Any,
    threshold_high: Any,
    tolerance: Any,
    data_type: str,
    unit: str | None,
    criterion_unit: str | None,
) -> dict[str, Any]:
    if operator not in COMPARISON_OPS:
        return {"result": "not_evaluable", "detail": "unknown operator", "unit": unit}
    if observed is None:
        return {"result": "insufficient_data", "detail": "no aggregate value", "unit": unit}

    if data_type in {"integer", "decimal"}:
        if unit and criterion_unit and unit != criterion_unit:
            try:
                conv = convert_unit(
                    parse_decimal(observed), from_unit=unit, to_unit=criterion_unit
                )
                left = parse_decimal(conv["normalized_value"])
                unit = criterion_unit
            except ProgramError as exc:
                return {
                    "result": "unit_mismatch",
                    "detail": str(exc),
                    "unit": unit,
                }
        else:
            left = parse_decimal(observed)
        tol = parse_decimal(tolerance) if tolerance is not None else Decimal("0")
        if operator == "bool_eq":
            return {"result": "not_evaluable", "detail": "bool_eq invalid for numeric", "unit": unit}
        if operator in {"between", "outside"}:
            lo = parse_decimal(threshold)
            hi = parse_decimal(threshold_high)
            inside = (lo - tol) <= left <= (hi + tol)
            ok = inside if operator == "between" else not inside
        else:
            right = parse_decimal(threshold)
            if operator == "eq":
                ok = abs(left - right) <= tol
            elif operator == "neq":
                ok = abs(left - right) > tol
            elif operator == "gt":
                ok = left > right - tol
            elif operator == "gte":
                ok = left >= right - tol
            elif operator == "lt":
                ok = left < right + tol
            elif operator == "lte":
                ok = left <= right + tol
            else:
                return {"result": "not_evaluable", "detail": "operator not supported", "unit": unit}
        return {
            "result": "passed" if ok else "failed",
            "detail": f"{decimal_to_str(left)} {operator} {threshold}",
            "unit": unit,
            "observed_normalized": decimal_to_str(left),
        }

    if data_type == "boolean":
        ok = bool(observed) is bool(threshold)
        return {
            "result": "passed" if ok else "failed",
            "detail": f"observed={observed} expected={threshold}",
            "unit": None,
        }
    if data_type == "category":
        if operator == "eq":
            ok = str(observed) == str(threshold)
        else:
            ok = str(observed) in [str(x) for x in (threshold or [])]
        return {
            "result": "passed" if ok else "failed",
            "detail": f"observed={observed}",
            "unit": None,
        }
    return {
        "result": "inconclusive",
        "detail": "text structured comparison is limited",
        "unit": None,
    }


def observation_idempotency_key(
    *,
    execution_link_id: str,
    measurement_definition_id: str,
    source_artifact_ref: str,
    sample_index: int,
) -> str:
    payload = {
        "execution_link_id": execution_link_id,
        "measurement_definition_id": measurement_definition_id,
        "source_artifact_ref": source_artifact_ref,
        "sample_index": sample_index,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    return f"mobs-src-{digest}"


def map_structured_result_to_e3(result: str, *, kind: str) -> str:
    """Map structured pass/fail onto E3 experiment outcome vocabulary pieces."""
    if result == "passed":
        return (
            "supports_success_criteria"
            if kind == "success"
            else "supports_failure_criteria"
        )
    if result == "failed":
        return "inconclusive"
    if result == "insufficient_data":
        return "insufficient_data"
    if result in {"invalid_measurement", "unit_mismatch", "not_evaluable"}:
        return "not_evaluable"
    return "inconclusive"


__all__ = [
    "AGGREGATIONS",
    "COMPARISON_OPS",
    "CONVERSION_RULE_VERSION",
    "CRITERION_RESULTS",
    "MEASUREMENT_TYPES",
    "SCHEMA_VERSION",
    "STATS_FORMULA_VERSION",
    "aggregate_observations",
    "compare_values",
    "convert_unit",
    "decimal_to_str",
    "evaluate_structured_criterion",
    "known_units",
    "map_structured_result_to_e3",
    "new_measurement_definition_id",
    "new_observation_id",
    "normalize_measurement_definitions",
    "normalize_structured_criteria",
    "observation_idempotency_key",
    "parse_decimal",
    "unit_info",
    "validate_observation_value",
]
