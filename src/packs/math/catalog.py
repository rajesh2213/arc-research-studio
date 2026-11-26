"""Catalog of relations for the mathematics pack ()."""

from __future__ import annotations

from typing import Any

RELATION_CATALOG = (
    {
        "relation_id": "binomial_square",
        "title": "Binomial square identity",
        "equation": "(x + y)^2 = x^2 + 2*x*y + y^2",
        "domain": "algebra",
        "variables": [
            {"name": "x", "dimension": "dimensionless", "lower": -2.0, "upper": 2.0},
            {"name": "y", "dimension": "dimensionless", "lower": -2.0, "upper": 2.0},
        ],
        "predictions": [
            "symbolic difference simplifies to 0",
            "numeric residual stays within tolerance on the sample grid",
        ],
        "aliases": ["binomial", "(x+y)^2", "square of sum"],
    },
    {
        "relation_id": "difference_of_squares",
        "title": "Difference of squares",
        "equation": "x^2 - y^2 = (x - y)*(x + y)",
        "domain": "algebra",
        "variables": [
            {"name": "x", "dimension": "dimensionless", "lower": -3.0, "upper": 3.0},
            {"name": "y", "dimension": "dimensionless", "lower": -3.0, "upper": 3.0},
        ],
        "predictions": [
            "symbolic difference simplifies to 0",
            "numeric residual stays within tolerance on the sample grid",
        ],
        "aliases": ["difference of squares", "x^2 - y^2"],
    },
    {
        "relation_id": "distance_velocity_time",
        "title": "Constant-speed distance",
        "equation": "v * t = d",
        "domain": "kinematics",
        "variables": [
            {"name": "v", "dimension": "velocity", "unit": "m/s", "value": 2.0},
            {"name": "t", "dimension": "time", "unit": "s", "value": 3.0},
            {"name": "d", "dimension": "length", "unit": "m", "value": 6.0},
        ],
        "predictions": [
            "dimensions of both sides match (length)",
            "numeric sample accepts the declared assignment",
        ],
        "aliases": ["v*t=d", "distance", "velocity time"],
    },
    {
        "relation_id": "newton_second_law",
        "title": "Newton's second law (force)",
        "equation": "F = m * a",
        "domain": "mechanics",
        "variables": [
            {"name": "F", "dimension": "force", "unit": "N", "value": 10.0},
            {"name": "m", "dimension": "mass", "unit": "kg", "value": 2.0},
            {"name": "a", "dimension": "acceleration", "unit": "m/s^2", "value": 5.0},
        ],
        "predictions": [
            "dimensions of both sides match (force)",
            "numeric sample accepts the declared assignment",
        ],
        "aliases": ["F=ma", "newton", "second law"],
    },
    {
        "relation_id": "false_mass_time_sum",
        "title": "Incompatible mass+time sum (negative control)",
        "equation": "m + t = m",
        "domain": "dimensions",
        "variables": [
            {"name": "m", "dimension": "mass"},
            {"name": "t", "dimension": "time"},
        ],
        "predictions": ["dimensional check fails"],
        "aliases": ["incompatible dimensions", "m+t"],
        "expects_failure": True,
    },
)


def list_relations() -> list[dict[str, Any]]:
    return [dict(item) for item in RELATION_CATALOG]


def get_relation(relation_id: str) -> dict[str, Any] | None:
    for item in RELATION_CATALOG:
        if item["relation_id"] == relation_id:
            return dict(item)
    return None


def match_relation(text: str) -> list[dict[str, Any]]:
    import re

    token = re.compile(r"[a-z0-9^=()+*\-]+")
    normalized = " ".join(token.findall((text or "").lower()))
    matches: list[dict[str, Any]] = []
    for item in RELATION_CATALOG:
        aliases = [" ".join(token.findall(alias.lower())) for alias in item.get("aliases") or []]
        title = " ".join(token.findall(str(item.get("title") or "").lower()))
        equation = " ".join(token.findall(str(item.get("equation") or "").lower()))
        if (
            (title and title in normalized)
            or (equation and equation in normalized)
            or any(alias and alias in normalized for alias in aliases)
        ):
            matches.append({**item, "match": "alias_title_or_equation"})
    return matches
