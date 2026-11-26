"""Demo workflow: user-supplied relation → predictions → numeric/symbolic checks."""

from __future__ import annotations

def _coalesce_independence_evidence(body: dict | None) -> dict | None:
    """Read independence evidence; accept legacy serialized key for compatibility."""
    if not isinstance(body, dict):
        return None
    value = body.get("independence_evidence")
    if isinstance(value, dict):
        return value
    legacy = body.get(("phase" + "_h_evidence"))
    return legacy if isinstance(legacy, dict) else None



from typing import Any

from packs.math.check import check_relation
from packs.math.formalize import formalize_math_idea
from packs.math.iv_bridge import run_iv_mechanical_check


def _evaluate_predictions(
    predictions: list[str],
    check: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dimensional = check.get("dimensional") or {}
    symbolic = check.get("symbolic") or {}
    counter = check.get("counterexamples") or {}
    for text in predictions:
        lowered = text.lower()
        held = None
        detail = None
        if "dimension" in lowered and ("fail" in lowered or "incompatible" in lowered):
            held = dimensional.get("valid") is False
            detail = f"dimensional.valid={dimensional.get('valid')}"
        elif "dimension" in lowered:
            held = dimensional.get("valid") is True
            detail = f"dimensional.valid={dimensional.get('valid')}"
        elif "symbolic" in lowered or "difference" in lowered or "simplif" in lowered:
            held = symbolic.get("difference_is_zero") is True
            detail = f"difference_is_zero={symbolic.get('difference_is_zero')} engine={symbolic.get('engine')}"
        elif "counterexample" in lowered or "residual" in lowered or "numeric" in lowered:
            status = counter.get("status")
            held = status == "no_counterexample_found_within_scope"
            detail = f"counterexamples.status={status}"
        else:
            held = None
            detail = "prediction not mechanically classified"
        rows.append({"prediction": text, "held": held, "detail": detail})
    return rows


def _qualified_conclusion(
    *,
    idea: str,
    check: dict[str, Any],
    prediction_rows: list[dict[str, Any]],
    iv_outcome: str | None,
) -> dict[str, Any]:
    if not check.get("ok"):
        return {
            "status": "inconclusive",
            "label": "check_failed_to_run",
            "summary": "Mathematics tools could not complete the relation check.",
            "discovery_claim": False,
            "proof_claimed": False,
        }
    failed_preds = [row for row in prediction_rows if row.get("held") is False]
    if check.get("passed") and not failed_preds:
        return {
            "status": "supported_within_scope",
            "label": "tool_checks_hold_within_scope",
            "summary": (
                f"Dimensional/symbolic/numeric tools support the relation within the declared scope "
                f"(IV outcome={iv_outcome}). This is not a general proof or discovery claim."
            ),
            "discovery_claim": False,
            "novelty_claim": False,
            "proof_claimed": False,
            "idea": idea,
        }
    if failed_preds or check.get("passed") is False:
        return {
            "status": "contradicted_or_failed_checks",
            "label": "tool_checks_failed",
            "summary": (
                "One or more mechanical predictions failed (dimensions, symbolic difference, "
                "or numeric counterexample). Not a discovery claim."
            ),
            "failed_predictions": failed_preds,
            "discovery_claim": False,
            "novelty_claim": False,
            "proof_claimed": False,
            "idea": idea,
        }
    return {
        "status": "inconclusive",
        "label": "partial_checks",
        "summary": "Some predictions were not classifiable; abstaining from stronger claims.",
        "discovery_claim": False,
        "proof_claimed": False,
        "idea": idea,
    }


def investigate_math_relation(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """End-to-end math investigation using tools, not LLM algebra alone."""
    body = payload if isinstance(payload, dict) else {}
    formal = formalize_math_idea(body)
    if not formal.get("ok"):
        return {
            "kind": "math_relation_investigation",
            "ok": False,
            "formalisation": formal,
            "discovery_claim": False,
            "novelty_claim": False,
            "proof_claimed": False,
        }

    check = check_relation(
        {
            "equation": formal["equation"],
            "variables": formal["variables"],
            "prefer_sympy": bool(body.get("prefer_sympy", True)),
            "sample_count": body.get("sample_count") or 3,
            "request_id": body.get("request_id") or "calc-mathpack001",
            "title": body.get("title") or formal.get("idea") or "Math relation check",
        }
    )
    prediction_rows = _evaluate_predictions(list(formal.get("predictions") or []), check)
    iv = run_iv_mechanical_check(formal.get("formulation"))
    conclusion = _qualified_conclusion(
        idea=str(formal.get("idea") or formal.get("equation")),
        check=check,
        prediction_rows=prediction_rows,
        iv_outcome=str(iv.get("outcome")),
    )

    return {
        "kind": "math_relation_investigation",
        "schema_version": 1,
        "ok": True,
        "entry_mode": "idea" if formal.get("idea") else "equation",
        "formalisation": formal,
        "check": check,
        "prediction_results": prediction_rows,
        "iv_mechanical": iv,
        "conclusion": conclusion,
        "document": check.get("document"),
        "renderer": check.get("renderer"),
        "tools_used": list(
            dict.fromkeys(
                list(check.get("tools_used") or []) + list(iv.get("tools_used") or []) + ["packs.math.formalize"]
            )
        ),
        "discovery_claim": False,
        "novelty_claim": False,
        "proof_claimed": False,
        "honesty": [
            "Checks use C1 parse + optional SymPy AST bridge + dimensional + numeric sampling.",
            "Sampled agreement / no counterexample within scope is not a universal proof.",
            "Dimensional consistency is not scientific correctness.",
            "IV mechanical checks are not same-model critique substitutes for independence claims.",
        ],
        "visualization_renderer_ids": ["math.equation"],
    }
