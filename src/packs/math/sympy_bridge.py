"""Optional SymPy bridge for the mathematics pack ().

SymPy is a core ARC dependency today; the bridge stays behind the pack
manifest so environments that strip CAS extras can refuse honestly and fall
back to the documented C1 rewrite path. This module never calls SymPy's
string parser — only AST-derived expressions from ``science.expressions``.
"""

from __future__ import annotations

from typing import Any

from science.expressions import Equation, ExpressionError, Node, canonical, to_sympy

BRIDGE_ID = "math.sympy_bridge"
CAPABILITY_HINT = "optional_cas_simplify"


def sympy_available() -> bool:
    try:
        import sympy  # noqa: F401

        return True
    except ImportError:
        return False


def bridge_status(*, prefer_sympy: bool = True) -> dict[str, Any]:
    available = sympy_available()
    enabled = bool(prefer_sympy) and available
    return {
        "bridge_id": BRIDGE_ID,
        "available": available,
        "enabled": enabled,
        "prefer_sympy": bool(prefer_sympy),
        "uses_string_parser": False,
        "general_cas": False,
        "message": (
            "SymPy bridge enabled for AST-derived simplify/expand."
            if enabled
            else (
                "SymPy unavailable; pack uses C1 rewrite path only."
                if not available
                else "SymPy bridge disabled by request; C1 rewrite path only."
            )
        ),
    }


def simplify_node(node: Node | Equation, *, prefer_sympy: bool = True) -> dict[str, Any]:
    """Simplify a parsed C1 node via SymPy when the bridge is enabled."""
    status = bridge_status(prefer_sympy=prefer_sympy)
    if isinstance(node, Equation):
        left = to_sympy(node.left)
        right = to_sympy(node.right)
        if status["enabled"]:
            import sympy as sp

            left_s = sp.simplify(canonical(left))
            right_s = sp.simplify(canonical(right))
            difference = sp.simplify(canonical(left - right))
            return {
                "ok": True,
                "bridge": status,
                "simplified": f"{left_s} = {right_s}",
                "difference": str(difference),
                "difference_is_zero": difference == 0,
                "engine": f"sympy-{sp.__version__}",
            }
        difference = canonical(left - right)
        return {
            "ok": True,
            "bridge": status,
            "simplified": f"{canonical(left)} = {canonical(right)}",
            "difference": str(difference),
            "difference_is_zero": difference == 0,
            "engine": "c1_rewrite",
        }
    expr = to_sympy(node)
    if status["enabled"]:
        import sympy as sp

        simplified = sp.simplify(canonical(expr))
        return {
            "ok": True,
            "bridge": status,
            "simplified": str(simplified),
            "difference": None,
            "difference_is_zero": None,
            "engine": f"sympy-{sp.__version__}",
        }
    return {
        "ok": True,
        "bridge": status,
        "simplified": str(canonical(expr)),
        "difference": None,
        "difference_is_zero": None,
        "engine": "c1_rewrite",
    }


def expand_node(node: Node, *, prefer_sympy: bool = True) -> dict[str, Any]:
    """Widen C1 with optional SymPy expand on AST-derived expressions."""
    status = bridge_status(prefer_sympy=prefer_sympy)
    if not status["enabled"]:
        return {
            "ok": True,
            "bridge": status,
            "expanded": str(canonical(to_sympy(node))),
            "engine": "c1_rewrite",
            "widened": False,
        }
    import sympy as sp

    expanded = sp.expand(canonical(to_sympy(node)))
    return {
        "ok": True,
        "bridge": status,
        "expanded": str(expanded),
        "engine": f"sympy-{sp.__version__}",
        "widened": True,
    }


def require_parseable(expression: str) -> Node | Equation:
    from science.expressions import parse_expression

    try:
        return parse_expression(expression)
    except ExpressionError:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise ExpressionError("malformed", str(exc)) from exc
