"""Idea-mode CS investigation: proposal → prior art → benchmarks → qualified conclusion.

Live scholarly connectors remain opt-in (owner decision). When unavailable, the pack uses
its local prior-art catalog and labels ``live_retrieved=false``.
"""

from __future__ import annotations

import re
from typing import Any

from packs.cs.baselines import get_baseline, prior_art_catalog
from packs.cs.complexity import complexity_notes, match_complexity_for_idea
from packs.cs.harness import run_algorithm_benchmarks

_TOKEN = re.compile(r"[a-z0-9]+")


def _normalize(text: str) -> str:
    return " ".join(_TOKEN.findall((text or "").lower()))


def match_prior_art(idea: str, *, connector_hits: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Match local catalog (+ optional connector hits) to an algorithm idea string."""
    normalized = _normalize(idea)
    matches: list[dict[str, Any]] = []
    for item in prior_art_catalog():
        aliases = [_normalize(alias) for alias in item.get("aliases") or []]
        title = _normalize(str(item.get("title") or ""))
        if title and title in normalized or any(alias and alias in normalized for alias in aliases):
            matches.append({**item, "match": "alias_or_title"})
    if connector_hits:
        for hit in connector_hits:
            if not isinstance(hit, dict):
                continue
            matches.append(
                {
                    "artifact_id": hit.get("hit_id") or hit.get("document_id") or "connector_hit",
                    "title": hit.get("title") or hit.get("text") or "connector hit",
                    "summary": hit.get("summary") or "",
                    "source_class": "connector",
                    "live_retrieved": bool(hit.get("live_retrieved", True)),
                    "match": "connector",
                    "baseline_id": hit.get("baseline_id"),
                }
            )
    return matches


def _qualified_conclusion(
    *,
    idea: str,
    prior_art: list[dict[str, Any]],
    benchmarks: dict[str, Any],
) -> dict[str, Any]:
    registered_hits = [item for item in prior_art if item.get("baseline_id") and get_baseline(str(item["baseline_id"]))]
    rows = [row for row in benchmarks.get("rows") or [] if row.get("executed")]
    if not rows:
        return {
            "status": "inconclusive",
            "label": "inconclusive",
            "summary": "No benchmark rows executed; cannot qualify the algorithm idea.",
            "discovery_claim": False,
        }
    if registered_hits:
        names = sorted({str(item.get("title") or item.get("baseline_id")) for item in registered_hits})
        return {
            "status": "rediscovery_or_baseline_match",
            "label": "qualified_against_registered_baselines",
            "summary": (
                f"Idea text matches registered prior art ({', '.join(names)}). "
                "Benchmarks report comparison counts and observational timings against those baselines; "
                "this is not a novelty or discovery claim."
            ),
            "matched_baselines": [item.get("baseline_id") for item in registered_hits],
            "discovery_claim": False,
            "idea": idea,
        }
    unregistered = [item for item in prior_art if item.get("registered") is False]
    if unregistered:
        return {
            "status": "known_unregistered",
            "label": "prior_art_noted_without_registered_baseline",
            "summary": (
                "Idea resembles known algorithms that are not registered ARC baselines in this pack. "
                "Benchmarks still ran registered baselines for comparison; no discovery claim."
            ),
            "discovery_claim": False,
            "idea": idea,
        }
    return {
        "status": "insufficient_prior_art",
        "label": "benchmarks_only",
        "summary": (
            "No local prior-art alias matched. Registered baseline benchmarks still ran. "
            "Abstaining from novelty claims without broader literature retrieval."
        ),
        "discovery_claim": False,
        "idea": idea,
    }


def investigate_algorithm_idea(
    idea: str,
    *,
    sizes: list[int] | None = None,
    family: str = "reversed",
    connector_hits: list[dict[str, Any]] | None = None,
    events: Any = None,
    include_animation: bool = True,
) -> dict[str, Any]:
    """End-to-end Scenario 4 path for a user-proposed algorithm idea."""
    text = (idea or "").strip()
    if not text:
        return {
            "kind": "cs_algorithm_idea_investigation",
            "ok": False,
            "error": "idea text is required",
            "discovery_claim": False,
        }
    if events is not None and hasattr(events, "experiment_progress"):
        events.experiment_progress("started", detail="cs_idea_investigation")

    prior_art = match_prior_art(text, connector_hits=connector_hits)
    notes = match_complexity_for_idea(text)
    baseline_ids = [
        str(item.get("baseline_id"))
        for item in prior_art
        if item.get("baseline_id") and get_baseline(str(item["baseline_id"]))
    ]
    if not baseline_ids:
        baseline_ids = None                                                

    benchmarks = run_algorithm_benchmarks(
        {
            "sizes": sizes or [8, 16, 32],
            "family": family,
            "baselines": baseline_ids,
            "include_animation": include_animation,
            "request_id": "bench-idea-" + (_normalize(text)[:24].replace(" ", "") or "anon"),
        },
        events=events,
    )
    conclusion = _qualified_conclusion(idea=text, prior_art=prior_art, benchmarks=benchmarks)

    if events is not None and hasattr(events, "experiment_progress"):
        events.experiment_progress("completed", detail=f"cs_idea:{conclusion.get('status')}")

    return {
        "kind": "cs_algorithm_idea_investigation",
        "schema_version": 1,
        "ok": True,
        "entry_mode": "idea",
        "idea": text,
        "prior_art": prior_art,
        "prior_art_live": any(bool(item.get("live_retrieved")) for item in prior_art),
        "complexity_notes": notes if notes else complexity_notes(),
        "benchmarks": benchmarks,
        "conclusion": conclusion,
        "discovery_claim": False,
        "visualization_renderer_ids": ["cs.comparison_bars", "cs.sort_step_replay"],
        "honesty": [
            "Prior art defaults to the pack-local catalog unless connector hits are supplied.",
            "Benchmarks are comparison counts (+ observational timings), not prose-only summaries.",
            "Conclusions abstain from discovery/novelty claims in .",
        ],
    }
