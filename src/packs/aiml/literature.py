"""Architecture prior-art catalog for the AI/ML lab ().

Live scholarly connectors are opt-in. Default matches are pack-local and labelled
``live_retrieved=false``. Novelty claims are forbidden without separate evidence.
"""

from __future__ import annotations

import re
from typing import Any

_TOKEN = re.compile(r"[a-z0-9]+")

ARCHITECTURE_CATALOG = (
    {
        "artifact_id": "prior:logistic_regression",
        "title": "Logistic regression",
        "aliases": ["logistic", "logit", "linear classifier", "l2 logistic"],
        "summary": "Classic linear probabilistic binary classifier with optional L2 regularization.",
        "baseline_id": "logistic_l2",
        "registered": True,
        "source_class": "pack_local_catalog",
        "live_retrieved": False,
    },
    {
        "artifact_id": "prior:majority_class",
        "title": "Majority class baseline",
        "aliases": ["majority", "constant classifier", "trivial baseline"],
        "summary": "Predict the most frequent training label; standard sanity baseline.",
        "baseline_id": "majority_class",
        "registered": True,
        "source_class": "pack_local_catalog",
        "live_retrieved": False,
    },
    {
        "artifact_id": "prior:mlp",
        "title": "Multilayer perceptron",
        "aliases": ["mlp", "neural net", "feedforward", "deep network", "hidden layer"],
        "summary": "Feedforward neural network. Not registered as an L1 trainer in this pack.",
        "baseline_id": None,
        "registered": False,
        "source_class": "pack_local_catalog",
        "live_retrieved": False,
    },
    {
        "artifact_id": "prior:svm",
        "title": "Support vector machine",
        "aliases": ["svm", "support vector", "kernel classifier"],
        "summary": "Margin-based classifier. Not registered as an L1 trainer in this pack.",
        "baseline_id": None,
        "registered": False,
        "source_class": "pack_local_catalog",
        "live_retrieved": False,
    },
)


def _normalize(text: str) -> str:
    return " ".join(_TOKEN.findall((text or "").lower()))


def list_architectures() -> list[dict[str, Any]]:
    return [dict(item) for item in ARCHITECTURE_CATALOG]


def match_architecture_prior_art(
    idea: str,
    *,
    connector_hits: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    normalized = _normalize(idea)
    matches: list[dict[str, Any]] = []
    for item in ARCHITECTURE_CATALOG:
        aliases = [_normalize(alias) for alias in item.get("aliases") or []]
        title = _normalize(str(item.get("title") or ""))
        if (title and title in normalized) or any(alias and alias in normalized for alias in aliases):
            matches.append({**item, "match": "alias_or_title"})
    if connector_hits:
        for hit in connector_hits:
            if not isinstance(hit, dict):
                continue
            matches.append(
                {
                    "artifact_id": hit.get("hit_id") or hit.get("document_id") or "connector_hit",
                    "title": hit.get("title") or "connector hit",
                    "summary": hit.get("summary") or "",
                    "source_class": "connector",
                    "live_retrieved": bool(hit.get("live_retrieved", True)),
                    "match": "connector",
                    "baseline_id": hit.get("baseline_id"),
                    "registered": bool(hit.get("registered", False)),
                }
            )
    return matches
