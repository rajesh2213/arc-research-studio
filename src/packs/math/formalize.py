"""Idea / theory formalisation helpers for the mathematics pack ()."""

from __future__ import annotations

import re
from typing import Any

from packs.math.catalog import get_relation, match_relation
from science.expressions import ExpressionError, free_names, parse_expression
from science.independent_validation import canonical_fingerprint

_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
_EQ = re.compile(r"([^=]{1,200})=([^=]{1,200})")


def extract_equation_candidate(text: str) -> str | None:
    """Pull a C1-looking equation from free text when present."""
    raw = (text or "").strip()
    if not raw:
        return None
                                    
    matches = match_relation(raw)
    if matches:
        return str(matches[0]["equation"])
                              
    if "=" in raw:
                                               
        candidates = [line.strip() for line in raw.replace(";", "\n").splitlines() if "=" in line]
        if not candidates:
            candidates = [raw]
        for candidate in sorted(candidates, key=len, reverse=True):
            try:
                parse_expression(candidate)
                return candidate
            except ExpressionError:
                                                                 
                match = _EQ.search(candidate.replace(" ", ""))
                if match:
                    rebuilt = f"{match.group(1)} = {match.group(2)}"
                                                                                          
                    spaced = candidate[candidate.find("=") - min(40, candidate.find("=")) :]
                    spaced = spaced[: spaced.find("=") + 1 + 40] if "=" in spaced else candidate
                    for attempt in (candidate, rebuilt, spaced):
                        try:
                            parse_expression(attempt.strip())
                            return attempt.strip()
                        except ExpressionError:
                            continue
    return None


def formalize_math_idea(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Turn a user idea / relation into a checkable mathematical formulation."""
    body = payload if isinstance(payload, dict) else {}
    idea = body.get("idea") if isinstance(body.get("idea"), str) else body.get("question")
    idea = idea if isinstance(idea, str) else ""
    relation_id = body.get("relation_id") if isinstance(body.get("relation_id"), str) else None
    equation = body.get("equation") if isinstance(body.get("equation"), str) else None
    variables = body.get("variables") if isinstance(body.get("variables"), list) else None

    catalog_hits = match_relation(idea) if idea else []
    catalog_entry = get_relation(relation_id) if relation_id else None
    if catalog_entry is None and catalog_hits:
        catalog_entry = catalog_hits[0]

    if equation is None and catalog_entry is not None:
        equation = str(catalog_entry["equation"])
        if variables is None:
            variables = list(catalog_entry.get("variables") or [])
    if equation is None and idea:
        equation = extract_equation_candidate(idea)

    if not equation:
        return {
            "kind": "math_formalisation",
            "ok": False,
            "error": "no_equation",
            "message": "Could not formalize a C1 equation from the idea; supply equation= explicitly.",
            "idea": idea,
            "catalog_hits": catalog_hits,
            "discovery_claim": False,
        }

    try:
        parsed = parse_expression(equation)
        names = sorted(free_names(parsed))
    except ExpressionError as exc:
        return {
            "kind": "math_formalisation",
            "ok": False,
            "error": exc.code,
            "message": str(exc),
            "idea": idea,
            "equation": equation,
            "discovery_claim": False,
        }

    if variables is None:
        variables = [{"name": name, "dimension": "dimensionless", "lower": -2.0, "upper": 2.0} for name in names]

    predictions = list(body.get("predictions") or [])
    if not predictions and catalog_entry is not None:
        predictions = list(catalog_entry.get("predictions") or [])
    if not predictions:
        predictions = [
            "dimensional check passes when dimensions are declared",
            "symbolic difference simplifies toward 0 for an identity",
            "no numeric counterexample on the sample grid",
        ]

    formulation = {
        "equation": equation,
        "expression": equation,
        "symbols": [{"name": item.get("name"), "dimension": item.get("dimension")} for item in variables],
        "variables": variables,
        "dimensions": {
            str(item.get("name")): item.get("dimension") for item in variables if item.get("name")
        },
        "assumptions": list(body.get("assumptions") or ["Symbols are real-valued within declared ranges."]),
        "predictions": predictions,
        "relation_id": (catalog_entry or {}).get("relation_id"),
        "fingerprint": None,
    }
    formulation["fingerprint"] = canonical_fingerprint(formulation)

    return {
        "kind": "math_formalisation",
        "ok": True,
        "idea": idea,
        "equation": equation,
        "variables": variables,
        "predictions": predictions,
        "catalog_hits": catalog_hits,
        "catalog_entry": catalog_entry,
        "formulation": formulation,
        "free_names": names,
        "discovery_claim": False,
        "novelty_claim": False,
    }
