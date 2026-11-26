"""Widen C1 / bounded symbolic checks for the mathematics pack ()."""

from __future__ import annotations

import itertools
import re
from typing import Any

from packs.math.counterexamples import search_counterexamples
from packs.math.dimensions_check import check_dimensions
from packs.math.equations import seal_equation_document, validate_equation_document
from packs.math.sympy_bridge import bridge_status, expand_node, require_parseable, simplify_node
from science.expressions import Equation, ExpressionError, evaluate, free_names
from science.independent_validation import canonical_fingerprint

_REQUEST_ID = re.compile(r"^calc-[a-z0-9]{8,32}$")


def auto_declare_dimensionless(expression: str, variables: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Widen convenience: declare free names as dimensionless when omitted (pure math)."""
    variables = [dict(item) for item in (variables or []) if isinstance(item, dict)]
    try:
        parsed = require_parseable(expression)
    except ExpressionError:
        return variables
    declared = {str(item.get("name")) for item in variables if item.get("name")}
    for name in sorted(free_names(parsed)):
        if name not in declared:
            variables.append({"name": name, "dimension": "dimensionless", "lower": -2.0, "upper": 2.0})
    return variables


def build_computation_request(
    *,
    expression: str | None = None,
    equation: str | None = None,
    variables: list[dict[str, Any]] | None = None,
    operations: list[str] | None = None,
    request_id: str = "calc-mathpack001",
    assumptions: list[str] | None = None,
    sample_count: int = 3,
) -> dict[str, Any]:
    source = equation if equation is not None else expression
    if not isinstance(source, str) or not source.strip():
        raise ValueError("expression or equation is required")
    if not _REQUEST_ID.fullmatch(request_id):
        request_id = "calc-mathpack001"
    vars_out = auto_declare_dimensionless(source, variables)
                                                                          
    for item in vars_out:
        if item.get("value") is None and item.get("lower") is None and item.get("upper") is None:
            if item.get("dimension") == "dimensionless":
                item["lower"] = -2.0
                item["upper"] = 2.0
    body: dict[str, Any] = {
        "request_id": request_id,
        "operations": operations or ["simplify", "equivalence", "numeric"],
        "variables": vars_out,
        "assumptions": list(assumptions or []),
        "sample_count": max(1, min(int(sample_count), 5)),
        "absolute_tolerance": 1e-9,
        "relative_tolerance": 1e-9,
        "schema_version": 1,
    }
    if equation is not None or "=" in source:
        body["equation"] = source if equation is None else equation
    else:
        body["expression"] = source
    return body


def check_relation(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """User-supplied or catalog relation → dimensional + symbolic + numeric tool checks."""
    body = payload if isinstance(payload, dict) else {}
    prefer_sympy = bool(body.get("prefer_sympy", True))
    equation = body.get("equation") if isinstance(body.get("equation"), str) else None
    expression = body.get("expression") if isinstance(body.get("expression"), str) else None
    source = equation or expression
    if not source or not str(source).strip():
        return {
            "kind": "math_relation_check",
            "ok": False,
            "error": "relation_required",
            "message": "Provide equation or expression text.",
            "discovery_claim": False,
        }
    source = str(source).strip()
    variables = body.get("variables") if isinstance(body.get("variables"), list) else None
    variables = auto_declare_dimensionless(source, variables)
    operations = body.get("operations") if isinstance(body.get("operations"), list) else None

    try:
        parsed = require_parseable(source)
    except ExpressionError as exc:
        return {
            "kind": "math_relation_check",
            "ok": False,
            "error": exc.code,
            "message": str(exc),
            "discovery_claim": False,
            "tools_used": ["science.expressions.parse_expression"],
        }

    dimensional = check_dimensions(source, variables=variables)
    symbolic = simplify_node(parsed, prefer_sympy=prefer_sympy)
    expanded = None
    if isinstance(parsed, Equation):
        expanded = {
            "left": expand_node(parsed.left, prefer_sympy=prefer_sympy),
            "right": expand_node(parsed.right, prefer_sympy=prefer_sympy),
        }
    else:
        expanded = expand_node(parsed, prefer_sympy=prefer_sympy)

    counterexamples = None
    numeric = None
    if isinstance(parsed, Equation) and (operations is None or "equivalence" in operations or "numeric" in operations):
        counterexamples = search_counterexamples(
            source,
            variables=variables,
            sample_count=int(body.get("sample_count") or 3),
        )
        numeric = _numeric_samples(parsed, variables, sample_count=int(body.get("sample_count") or 3))

    # Optional: also run registered C1 verifier when authorization is already bound.
    registered = _try_registered_verify(
        source=source,
        is_equation=isinstance(parsed, Equation),
        variables=variables,
        operations=operations,
        sample_count=int(body.get("sample_count") or 3),
        request_id=str(body.get("request_id") or "calc-mathpack001"),
    )

    document = seal_equation_document(
        expression=source,
        title=str(body.get("title") or "Mathematics pack relation check"),
        check_summary={
            "dimensional_valid": dimensional.get("valid"),
            "symbolic_engine": symbolic.get("engine"),
            "difference_is_zero": symbolic.get("difference_is_zero"),
        },
    )
    render = validate_equation_document(document)

    passed = bool(dimensional.get("valid")) and (
        not isinstance(parsed, Equation)
        or symbolic.get("difference_is_zero") is True
        or (counterexamples or {}).get("status") == "no_counterexample_found_within_scope"
    )
                                                                      
    if dimensional.get("valid") is False:
        passed = False
    if (counterexamples or {}).get("status") == "counterexample_found":
        passed = False

    result = {
        "kind": "math_relation_check",
        "ok": True,
        "passed": passed,
        "relation": source,
        "is_equation": isinstance(parsed, Equation),
        "variables": variables,
        "dimensional": dimensional,
        "symbolic": symbolic,
        "expanded": expanded,
        "counterexamples": counterexamples,
        "numeric": numeric,
        "registered_c1": registered,
        "bridge": bridge_status(prefer_sympy=prefer_sympy),
        "document": document,
        "renderer": render,
        "tools_used": [
            "science.expressions.parse_expression",
            "packs.math.dimensions_check",
            "packs.math.sympy_bridge",
            "packs.math.counterexamples",
        ],
        "discovery_claim": False,
        "novelty_claim": False,
        "proof_claimed": False,
        "computation_request": build_computation_request(
            equation=source if isinstance(parsed, Equation) else None,
            expression=None if isinstance(parsed, Equation) else source,
            variables=variables,
            operations=operations,
            request_id=str(body.get("request_id") or "calc-mathpack001"),
            sample_count=int(body.get("sample_count") or 3),
        ),
    }
    result["fingerprint"] = canonical_fingerprint(
        {k: v for k, v in result.items() if k not in {"fingerprint", "document", "expanded"}}
    )
    return result


def _numeric_samples(parsed: Equation, variables: list[dict[str, Any]], *, sample_count: int) -> dict[str, Any]:
    needed = free_names(parsed)
    by_name = {str(item["name"]): item for item in variables}
    axes: list[tuple[str, list[float]]] = []
    for name in sorted(needed):
        item = by_name.get(name) or {}
        if item.get("value") is not None:
            axes.append((name, [float(item["value"])]))
        elif item.get("lower") is not None and item.get("upper") is not None:
            lo, hi = float(item["lower"]), float(item["upper"])
            if sample_count == 1:
                axes.append((name, [lo]))
            else:
                axes.append((name, [lo + (hi - lo) * i / (sample_count - 1) for i in range(sample_count)]))
        else:
            return {"outcome": "not_performed", "reason": "missing_values", "proves_identity": False}
    if not axes:
        samples_in = [{}]
    else:
        samples_in = [
            {name: value for (name, _s), value in zip(axes, combo)}
            for combo in itertools.product(*[samples for _n, samples in axes])
        ][:25]
    records = []
    accepted = 0
    max_residual = None
    for assignment in samples_in:
        try:
            left = evaluate(parsed.left, assignment)
            right = evaluate(parsed.right, assignment)
            residual = abs(left - right)
            records.append({"inputs": assignment, "left": left, "right": right, "residual": residual, "accepted": True})
            accepted += 1
            max_residual = residual if max_residual is None else max(max_residual, residual)
        except ExpressionError as exc:
            records.append({"inputs": assignment, "accepted": False, "reason": exc.code})
    return {
        "outcome": "sampled_consistent" if accepted and (max_residual or 0) <= 1e-6 else (
            "sampled_inconsistent" if accepted else "no_accepted_samples"
        ),
        "accepted_samples": accepted,
        "sample_count_requested": sample_count,
        "max_residual": max_residual,
        "samples": records[:10],
        "proves_identity": False,
        "warning": "A sampled numerical check is not a universal proof.",
    }


def _try_registered_verify(
    *,
    source: str,
    is_equation: bool,
    variables: list[dict[str, Any]],
    operations: list[str] | None,
    sample_count: int,
    request_id: str,
) -> dict[str, Any] | None:
    try:
        from science.registry import ComputationUnauthorized
        from science.verify import verify_mathematics
    except ImportError:  # pragma: no cover
        return None
    request = build_computation_request(
        equation=source if is_equation else None,
        expression=None if is_equation else source,
        variables=variables,
        operations=operations or ["simplify", "equivalence", "numeric"],
        request_id=request_id,
        sample_count=sample_count,
    )
                                                                                 
    cleaned_vars = []
    for item in request["variables"]:
        row = dict(item)
        if row.get("value") is not None:
            row.pop("lower", None)
            row.pop("upper", None)
        cleaned_vars.append(row)
    request["variables"] = cleaned_vars
    try:
        result = verify_mathematics(request)
    except ComputationUnauthorized:
        return {
            "attempted": True,
            "authorized": False,
            "message": "Registered C1 verifier skipped — no live computation authorization bound.",
        }
    body = result.model_dump(mode="json") if hasattr(result, "model_dump") else dict(result)
    return {
        "attempted": True,
        "authorized": True,
        "status": body.get("status"),
        "executed": body.get("executed"),
        "dimensional": body.get("dimensional"),
        "symbolic": body.get("symbolic"),
        "numeric": body.get("numeric"),
        "errors": body.get("errors"),
    }
