"""Counterexample search hooks for pack equations ()."""

from __future__ import annotations

import itertools
from typing import Any

from science.expressions import Equation, ExpressionError, evaluate, free_names, parse_expression

_MAX_SAMPLES = 25


def search_counterexamples(
    equation: str,
    *,
    variables: list[dict[str, Any]] | None = None,
    sample_count: int = 3,
    absolute_tolerance: float = 1e-9,
    relative_tolerance: float = 1e-9,
) -> dict[str, Any]:
    """Sample a grid looking for numeric counterexamples to an equation.

    Finding none within scope is not a proof of identity.
    """
    variables = list(variables or [])
    try:
        parsed = parse_expression(equation)
    except ExpressionError as exc:
        return {
            "ok": False,
            "error": exc.code,
            "message": str(exc),
            "proves_identity": False,
        }
    if not isinstance(parsed, Equation):
        return {
            "ok": False,
            "error": "not_an_equation",
            "message": "Counterexample search requires an equation.",
            "proves_identity": False,
        }
    needed = free_names(parsed)
    try:
        grid = _grid(variables, needed, sample_count=max(1, min(int(sample_count), 5)))
    except ExpressionError as exc:
        return {
            "ok": False,
            "error": exc.code,
            "message": str(exc),
            "proves_identity": False,
        }

    challenges: list[dict[str, Any]] = []
    accepted = 0
    for assignment in grid:
        try:
            left = evaluate(parsed.left, assignment)
            right = evaluate(parsed.right, assignment)
        except ExpressionError as exc:
            challenges.append(
                {
                    "kind": "evaluation_failed",
                    "inputs": assignment,
                    "reason": exc.code,
                }
            )
            continue
        residual = abs(left - right)
        reference = abs(right)
        within = residual <= absolute_tolerance or (
            reference > 0 and residual / reference <= relative_tolerance
        )
        accepted += 1
        if not within:
            challenges.append(
                {
                    "kind": "equation_residual",
                    "inputs": assignment,
                    "left": left,
                    "right": right,
                    "residual": residual,
                }
            )
            break

    found = [item for item in challenges if item.get("kind") == "equation_residual"]
    status = (
        "counterexample_found"
        if found
        else ("no_counterexample_found_within_scope" if accepted else "no_accepted_samples")
    )
    return {
        "ok": True,
        "status": status,
        "sample_count": len(grid),
        "accepted_samples": accepted,
        "challenges": challenges[:5],
        "counterexample": found[0] if found else None,
        "proves_identity": False,
        "limitations": [
            "Absence of a counterexample within the sample grid is not a proof.",
            "This hook uses the C1 evaluator only — no generated code.",
        ],
    }


def _grid(
    variables: list[dict[str, Any]],
    needed: set[str],
    *,
    sample_count: int,
) -> list[dict[str, float]]:
    by_name = {str(item["name"]): item for item in variables if isinstance(item, dict) and "name" in item}
    axes: list[tuple[str, list[float]]] = []
    for name in sorted(needed):
        item = by_name.get(name)
        if item is None:
            raise ExpressionError("unknown_symbol", f"Symbol is not declared: {name}")
        if item.get("value") is not None:
            axes.append((name, [float(item["value"])]))
        elif item.get("lower") is not None and item.get("upper") is not None:
            axes.append((name, _linspace(float(item["lower"]), float(item["upper"]), sample_count)))
        else:
            raise ExpressionError("missing_values", "Numeric values are required")
    if not axes:
        return [{}]
    count = 1
    for _name, samples in axes:
        count *= len(samples)
    if count > _MAX_SAMPLES:
        raise ExpressionError("oversized", "Sample count exceeds the limit")
    return [
        {name: value for (name, _samples), value in zip(axes, combo)}
        for combo in itertools.product(*[samples for _name, samples in axes])
    ]


def _linspace(lower: float, upper: float, count: int) -> list[float]:
    if count == 1:
        return [lower]
    span = upper - lower
    return [lower + span * index / (count - 1) for index in range(count)]
