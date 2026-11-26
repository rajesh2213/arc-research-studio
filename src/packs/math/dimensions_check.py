"""Dimensional consistency checks for pack relations ()."""

from __future__ import annotations

from typing import Any

from science.dimensions import equation_dimensions, infer_dimension
from science.expressions import Equation, ExpressionError, free_names, parse_expression
from science.schemas import VariableDeclaration


def _declared_map(variables: list[dict[str, Any]]) -> dict[str, Any]:
    declared: dict[str, Any] = {}
    for item in variables:
        decl = VariableDeclaration.model_validate(item)
        declared[decl.name] = decl.as_dimension()
    return declared


def check_dimensions(
    expression: str,
    *,
    variables: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return dimensional validity for a C1 expression/equation."""
    variables = list(variables or [])
    try:
        parsed = parse_expression(expression)
    except ExpressionError as exc:
        return {
            "ok": False,
            "valid": False,
            "error": exc.code,
            "message": str(exc),
            "scientific_correctness_claimed": False,
        }
    names = free_names(parsed)
    declared = _declared_map(variables)
    unknown = sorted(names - set(declared))
    if unknown:
        return {
            "ok": False,
            "valid": False,
            "error": "unknown_symbol",
            "message": f"Undeclared symbols: {unknown}",
            "unknown_symbols": unknown,
            "scientific_correctness_claimed": False,
        }
    checks: list[str] = []
    try:
        if isinstance(parsed, Equation):
            left_dim, right_dim = equation_dimensions(parsed, declared, checks)
            return {
                "ok": True,
                "valid": True,
                "kind": "equation",
                "checks": checks,
                "left_dimension": _public_dim(left_dim),
                "right_dimension": _public_dim(right_dim),
                "dimension": _public_dim(left_dim),
                "warning": "Dimensional consistency is not scientific correctness.",
                "scientific_correctness_claimed": False,
            }
        dimension = infer_dimension(parsed, declared, checks)
        return {
            "ok": True,
            "valid": True,
            "kind": "expression",
            "checks": checks,
            "dimension": _public_dim(dimension),
            "warning": "Dimensional consistency is not scientific correctness.",
            "scientific_correctness_claimed": False,
        }
    except ExpressionError as exc:
        return {
            "ok": True,
            "valid": False,
            "error": exc.code,
            "message": str(exc),
            "checks": checks,
            "warning": "Dimensional consistency is not scientific correctness.",
            "scientific_correctness_claimed": False,
        }


def _public_dim(dimension: Any) -> dict[str, str]:
    from science.dimensions import BASES

    return {base: str(exp) for base, exp in zip(BASES, dimension.exponents)}
