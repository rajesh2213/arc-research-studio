"""EXP-04: baselines, ablations, and multi-candidate comparisons.

A candidate must not win on a single metric. No fabricated baselines or
automatic statistical significance claims.
"""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint

EXP_COMPARISON_KIND = "exp_comparison_result"


def compare_candidates(
    *,
    candidates: list[dict[str, Any]],
    baselines: list[dict[str, Any]] | None = None,
    ablations: list[dict[str, Any]] | None = None,
    metric_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compare metric-by-metric without forcing a winner."""
    cand_rows = [item for item in candidates if isinstance(item, dict)]
    base_rows = [item for item in (baselines or []) if isinstance(item, dict)]
    abl_rows = [item for item in (ablations or []) if isinstance(item, dict)]
    names = metric_names or _union_metrics(cand_rows + base_rows)

    missing_baselines = [item for item in base_rows if item.get("available") is False or item.get("metrics") is None]
    missing_ablations = [item for item in abl_rows if item.get("available") is False or item.get("metrics") is None]

    per_metric: dict[str, Any] = {}
    disagreements: list[str] = []
    for metric in names:
        scored = []
        for row in cand_rows:
            value = _metric_value(row, metric)
            if value is not None:
                scored.append({"id": row.get("candidate_id") or row.get("name"), "value": value, "role": "candidate"})
        for row in base_rows:
            value = _metric_value(row, metric)
            if value is not None:
                scored.append({"id": row.get("name") or row.get("baseline_id"), "value": value, "role": "baseline"})
        if len(scored) < 2:
            per_metric[metric] = {
                "status": "insufficient_evidence",
                "entries": scored,
                "winner": None,
                "note": "Fewer than two comparable observations.",
            }
            continue
        ranked = sorted(scored, key=lambda item: item["value"], reverse=True)
        top = ranked[0]["value"]
        leaders = [item for item in ranked if item["value"] == top]
        if len(leaders) > 1:
            disagreements.append(metric)
            per_metric[metric] = {
                "status": "tie_or_inconclusive",
                "entries": ranked,
                "winner": None,
                "note": "Tied leaders; no single winner.",
            }
        else:
            per_metric[metric] = {
                "status": "ranked",
                "entries": ranked,
                "metric_leader": leaders[0]["id"],
                "winner": None,
                "note": "Metric leader is not an overall winner.",
            }

    overall = _overall_status(per_metric, missing_baselines, missing_ablations, disagreements)
    body = {
        "kind": EXP_COMPARISON_KIND,
        "candidates": [
            {"id": item.get("candidate_id") or item.get("name"), "metrics": item.get("metrics")}
            for item in cand_rows
        ],
        "baselines": [
            {
                "id": item.get("name") or item.get("baseline_id"),
                "available": item.get("available", item.get("metrics") is not None),
                "metrics": item.get("metrics"),
            }
            for item in base_rows
        ],
        "ablations": [
            {
                "id": item.get("ablation_id") or item.get("name"),
                "parent_method_id": item.get("parent_method_id"),
                "available": item.get("available", False),
                "metrics": item.get("metrics"),
            }
            for item in abl_rows
        ],
        "per_metric": per_metric,
        "missing_baselines": missing_baselines,
        "missing_ablations": missing_ablations,
        "disagreements": disagreements,
        "tradeoffs": _tradeoffs(per_metric),
        "overall_status": overall["status"],
        "overall_winner": None,
        "significance_claimed": False,
        "limitations": overall["limitations"],
        "evaluation_coverage": {
            "candidate_count": len(cand_rows),
            "baseline_count": len(base_rows),
            "ablation_count": len(abl_rows),
            "metrics_compared": names,
        },
        "executed": False,
        "discovery_claim": False,
    }
    body["comparison_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "comparison_fingerprint"}
    )
    return body


def _union_metrics(rows: list[dict[str, Any]]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for row in rows:
        metrics = row.get("metrics")
        if not isinstance(metrics, dict):
            continue
        for key in metrics:
            if key not in seen:
                seen.add(key)
                names.append(key)
    return names


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    metrics = row.get("metrics")
    if not isinstance(metrics, dict) or metric not in metrics:
        return None
    raw = metrics[metric]
    if isinstance(raw, dict):
        if raw.get("undefined"):
            return None
        value = raw.get("value")
    else:
        value = raw
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _tradeoffs(per_metric: dict[str, Any]) -> list[dict[str, Any]]:
    leaders: dict[str, set[str]] = {}
    for metric, payload in per_metric.items():
        leader = payload.get("metric_leader")
        if leader:
            leaders.setdefault(str(leader), set()).add(metric)
    if len(leaders) <= 1:
        return []
    return [
        {
            "note": "Different candidates lead on different metrics; no overall winner.",
            "leaders_by_candidate": {key: sorted(value) for key, value in leaders.items()},
        }
    ]


def _overall_status(
    per_metric: dict[str, Any],
    missing_baselines: list[dict[str, Any]],
    missing_ablations: list[dict[str, Any]],
    disagreements: list[str],
) -> dict[str, Any]:
    limitations = [
        "No automatic statistical significance claim.",
        "Metric leadership is not overall superiority.",
    ]
    if missing_baselines:
        limitations.append("One or more baselines are missing.")
        return {"status": "incomplete_missing_baseline", "limitations": limitations}
    if missing_ablations:
        limitations.append("One or more requested ablations are unavailable.")
        # Ablation gaps do not invent results; comparison may still be partial.
    statuses = {payload.get("status") for payload in per_metric.values()}
    if "insufficient_evidence" in statuses and len(statuses) == 1:
        return {"status": "insufficient_evidence", "limitations": limitations}
    if disagreements or "tie_or_inconclusive" in statuses or len(_tradeoffs(per_metric)) > 0:
        limitations.append("Contradictory or inconclusive metric leadership preserved.")
        return {"status": "inconclusive", "limitations": limitations}
    if missing_ablations:
        return {"status": "partial_missing_ablation", "limitations": limitations}
    return {"status": "compared_no_overall_winner", "limitations": limitations}
