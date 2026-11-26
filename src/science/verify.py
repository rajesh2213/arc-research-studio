"""Symbolic and numeric checks for one validated computation request.

Simplifying a difference to zero is a proof under the documented rewrite
sequence. A sampled residual is not. A nonzero simplified difference is not,
by itself, a proof that the two sides differ for every allowed input.
"""

from __future__ import annotations

import itertools

import sympy as sp
from pydantic import ValidationError

from science.dimensions import Dimension, equation_dimensions, infer_dimension
from science.expressions import (
    Equation,
    ExpressionError,
    Node,
    canonical,
    evaluate,
    free_names,
    parse_expression,
    to_sympy,
)
from science.schemas import SCHEMA_VERSION, ComputationRequest, ComputationResult

_ENGINE = f"c1/sympy-{sp.__version__}"
_MAX_SAMPLES = 25
_SCIENTIFIC_WARNING = "Dimensional consistency is not scientific correctness."
_NUMERIC_WARNING = "A sampled numerical check is not a universal proof."
_REAL_ASSUMPTION = "All declared variables are real-valued."
_SECRET_MARKERS = ("sk-", "openai_api_key", "database_url")


def verify_mathematics(raw: ComputationRequest | dict[str, object]) -> ComputationResult:
    """Run the requested checks. Invalid input does not execute them."""
    from science.registry import require_registered_operation

    require_registered_operation()
    request_id = _request_id(raw)
    try:
        request = raw if isinstance(raw, ComputationRequest) else ComputationRequest.model_validate(raw)
    except (ValidationError, ExpressionError):
        return _refused(request_id, "failed", "malformed", "Computation request is invalid")
    if _has_secret(request.model_dump(mode="json")):
        return _refused(request_id, "failed", "malformed", "Computation request is invalid")
    try:
        return _run(request)
    except ExpressionError as exc:
        return _failed_request(request, exc.code, str(exc))
    except Exception:
        return _failed_request(request, "unsupported", "Computation did not finish")


def _run(request: ComputationRequest) -> ComputationResult:
    source = request.equation if request.equation is not None else request.expression
    assert source is not None
    parsed = parse_expression(source)
    if request.equation is not None and not isinstance(parsed, Equation):
        raise ExpressionError("malformed", "Equation is malformed")
    if request.expression is not None and isinstance(parsed, Equation):
        raise ExpressionError("malformed", "Expression is malformed")
    names = free_names(parsed)
    if len(names) > 12:
        raise ExpressionError("oversized", "Expression exceeds the size limit")
    declared = {item.name: item.as_dimension() for item in request.variables}
    unknown = sorted(names - set(declared))
    if unknown:
        raise ExpressionError("unknown_symbol", "Symbol is not declared")
    if "equivalence" in request.operations and not isinstance(parsed, Equation):
        raise ExpressionError("unsupported", "Equivalence requires an equation")
    checks: list[str] = []
    try:
        if isinstance(parsed, Equation):
            left_dim, right_dim = equation_dimensions(parsed, declared, checks)
            dimension = _compatible_public(left_dim, right_dim)
            dimensional = _dimensional_payload(True, dimension, left_dim, right_dim, [])
        else:
            left_dim = right_dim = None
            dimension = infer_dimension(parsed, declared, checks)
            dimensional = _dimensional_payload(True, dimension, None, None, [])
    except ExpressionError as exc:
        return _result(
            request,
            executed=True,
            status="failed",
            checks=checks,
            warnings=[_SCIENTIFIC_WARNING],
            assumptions=list(request.assumptions) + [_REAL_ASSUMPTION],
            dimensional=_dimensional_payload(
                False,
                None,
                None,
                None,
                [{"code": exc.code, "message": str(exc)}],
            ),
            symbolic=None,
            numeric=None,
            errors=[{"code": exc.code, "message": str(exc)}],
        )
    warnings = [_SCIENTIFIC_WARNING]
    assumptions = list(request.assumptions) + [_REAL_ASSUMPTION]
    symbolic = _symbolic(request, parsed) if {"simplify", "equivalence"} & set(request.operations) else None
    numeric = None
    errors: list[dict[str, str]] = []
    status = "completed"
    if "numeric" in request.operations:
        try:
            numeric = _numeric(request, parsed)
            warnings.append(_NUMERIC_WARNING)
        except ExpressionError as exc:
            status = "failed"
            errors.append({"code": exc.code, "message": str(exc)})
            numeric = {
                "outcome": "not_performed",
                "absolute_tolerance": request.absolute_tolerance,
                "relative_tolerance": request.relative_tolerance,
                "sample_count_requested": request.sample_count,
                "accepted_samples": 0,
                "rejected_samples": 0,
                "samples": [],
                "max_residual": None,
                "proves_identity": False,
            }
    return _result(
        request,
        executed=True,
        status=status,
        checks=checks,
        warnings=warnings,
        assumptions=assumptions,
        dimensional=dimensional,
        symbolic=symbolic,
        numeric=numeric,
        errors=errors,
    )


def _symbolic(request: ComputationRequest, parsed: Node | Equation) -> dict[str, object]:
    if isinstance(parsed, Equation):
        difference = canonical(to_sympy(parsed.left) - to_sympy(parsed.right))
        simplified = f"{_text(canonical(to_sympy(parsed.left)))} = {_text(canonical(to_sympy(parsed.right)))}"
    else:
        difference = canonical(to_sympy(parsed))
        simplified = _text(difference)
    payload: dict[str, object] = {
        "simplified": simplified,
        "equivalence": "not_requested",
        "difference": _text(difference) if isinstance(parsed, Equation) else None,
        "counterexample": None,
        "residual": None,
    }
    if "equivalence" not in request.operations or not isinstance(parsed, Equation):
        return payload
    if difference == 0:
        payload["equivalence"] = "proven"
        payload["difference"] = "0"
        return payload
    counterexample = _counterexample(request, parsed)
    if counterexample is None:
        payload["equivalence"] = "unknown"
        return payload
    payload["equivalence"] = "disproven"
    payload["counterexample"] = counterexample["inputs"]
    payload["residual"] = counterexample["residual"]
    return payload


def _numeric(request: ComputationRequest, parsed: Node | Equation) -> dict[str, object]:
    grid = _grid(request)
    records = []
    accepted = 0
    rejected = 0
    max_residual: float | None = None
    inconsistent = False
    for assignment in grid:
        record = _sample(parsed, assignment, request)
        records.append(record)
        if record["accepted"]:
            accepted += 1
            residual = record["residual"]
            if isinstance(residual, float):
                max_residual = residual if max_residual is None else max(max_residual, residual)
                if record["within_tolerance"] is False:
                    inconsistent = True
        else:
            rejected += 1
    if accepted == 0:
        outcome = "no_accepted_samples"
    elif inconsistent:
        outcome = "sampled_inconsistent"
    else:
        outcome = "sampled_consistent"
    return {
        "outcome": outcome,
        "absolute_tolerance": request.absolute_tolerance,
        "relative_tolerance": request.relative_tolerance,
        "sample_count_requested": request.sample_count,
        "accepted_samples": accepted,
        "rejected_samples": rejected,
        "samples": records,
        "max_residual": max_residual,
        "proves_identity": False,
    }


def _sample(parsed: Node | Equation, assignment: dict[str, float], request: ComputationRequest) -> dict[str, object]:
    try:
        if isinstance(parsed, Equation):
            left = evaluate(parsed.left, assignment)
            right = evaluate(parsed.right, assignment)
            residual = abs(left - right)
            reference = abs(right)
            within = _within(residual, reference, request)
        else:
            value = evaluate(parsed, assignment)
            residual = None
            left = value
            right = value
            within = True
        return {
            "inputs": assignment,
            "accepted": True,
            "reason": None,
            "left": left,
            "right": right,
            "residual": residual,
            "within_tolerance": within,
        }
    except ExpressionError as exc:
        return {
            "inputs": assignment,
            "accepted": False,
            "reason": exc.code,
            "left": None,
            "right": None,
            "residual": None,
            "within_tolerance": False,
        }


def _counterexample(request: ComputationRequest, equation: Equation) -> dict[str, object] | None:
    try:
        grid = _grid(request)
    except ExpressionError:
        return None
    for assignment in grid:
        try:
            left = evaluate(equation.left, assignment)
            right = evaluate(equation.right, assignment)
        except ExpressionError:
            continue
        residual = abs(left - right)
        if not _within(residual, abs(right), request):
            return {"inputs": assignment, "residual": residual}
    return None


def _grid(request: ComputationRequest) -> list[dict[str, float]]:
    axes: list[tuple[str, list[float]]] = []
    for variable in sorted(request.variables, key=lambda item: item.name):
        if variable.name not in _needed(request):
            continue
        if variable.value is not None:
            axes.append((variable.name, [float(variable.value)]))
        elif variable.lower is not None and variable.upper is not None:
            axes.append((variable.name, _linspace(variable.lower, variable.upper, request.sample_count)))
        else:
            raise ExpressionError("missing_values", "Numeric values are required")
    needed = _needed(request)
    if needed - {name for name, _samples in axes}:
        raise ExpressionError("missing_values", "Numeric values are required")
    if not axes:
        return [{}]
    count = 1
    for _name, samples in axes:
        count *= len(samples)
    if count > _MAX_SAMPLES:
        raise ExpressionError("oversized", "Sample count exceeds the limit")
    grid = []
    for combo in itertools.product(*[samples for _name, samples in axes]):
        grid.append({name: value for (name, _samples), value in zip(axes, combo)})
    return grid


def _needed(request: ComputationRequest) -> set[str]:
    source = request.equation if request.equation is not None else request.expression
    assert source is not None
    return free_names(parse_expression(source))


def _linspace(lower: float, upper: float, count: int) -> list[float]:
    if count == 1:
        return [lower]
    span = upper - lower
    return [lower + span * index / (count - 1) for index in range(count)]


def _within(residual: float, reference: float, request: ComputationRequest) -> bool:
    return residual <= request.absolute_tolerance + request.relative_tolerance * reference


def _compatible_public(left: Dimension, right: Dimension) -> Dimension:
    if left.zero:
        return right
    if right.zero:
        return left
    return left


def _dimensional_payload(
    valid: bool,
    dimension: Dimension | None,
    left: Dimension | None,
    right: Dimension | None,
    errors: list[dict[str, str]],
) -> dict[str, object]:
    return {
        "valid": valid,
        "dimension": None if dimension is None else dimension.as_dict(),
        "left_dimension": None if left is None else left.as_dict(),
        "right_dimension": None if right is None else right.as_dict(),
        "errors": errors,
    }


def _text(expr: sp.Expr) -> str:
    rendered = sp.sstr(expr)
    if len(rendered) > 500:
        raise ExpressionError("oversized", "Expression exceeds the size limit")
    return rendered


def _result(
    request: ComputationRequest,
    *,
    executed: bool,
    status: str,
    checks: list[str],
    warnings: list[str],
    assumptions: list[str],
    dimensional: dict[str, object] | None,
    symbolic: dict[str, object] | None,
    numeric: dict[str, object] | None,
    errors: list[dict[str, str]],
) -> ComputationResult:
    return ComputationResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question,
        schema_version=SCHEMA_VERSION,
        engine=_ENGINE,
        executed=executed,
        status=status,  # type: ignore[arg-type]
        operations=list(request.operations),
        errors=errors,
        warnings=warnings,
        assumptions=assumptions,
        checks=checks,
        dimensional=dimensional,
        symbolic=symbolic,
        numeric=numeric,
        request=request.effective_inputs(),
    )


def _failed_request(request: ComputationRequest, code: str, message: str) -> ComputationResult:
    return _result(
        request,
        executed=False,
        status="failed",
        checks=[],
        warnings=[],
        assumptions=list(request.assumptions) + [_REAL_ASSUMPTION],
        dimensional=None,
        symbolic=None,
        numeric=None,
        errors=[{"code": code, "message": message}],
    )


def _refused(request_id: str, status: str, code: str, message: str) -> ComputationResult:
    return ComputationResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        schema_version=SCHEMA_VERSION,
        engine=_ENGINE,
        executed=False,
        status=status,  # type: ignore[arg-type]
        operations=[],
        errors=[{"code": code, "message": message}],
        warnings=[],
        assumptions=[],
        checks=[],
    )


def _request_id(raw: ComputationRequest | dict[str, object]) -> str:
    if isinstance(raw, ComputationRequest):
        return raw.request_id
    if isinstance(raw, dict) and isinstance(raw.get("request_id"), str):
        value = raw["request_id"]
        if value.startswith("calc-") and value[5:].isalnum() and 8 <= len(value[5:]) <= 32:
            return value
    return "calc-rejected"


def _result_id(request_id: str) -> str:
    suffix = request_id.split("-", 1)[1]
    return f"calcres-{suffix}"


def _has_secret(payload: object) -> bool:
    if isinstance(payload, dict):
        return any(_has_secret(key) or _has_secret(value) for key, value in payload.items())
    if isinstance(payload, list):
        return any(_has_secret(item) for item in payload)
    if isinstance(payload, str):
        lowered = payload.lower()
        return any(marker in lowered for marker in _SECRET_MARKERS)
    return False
