"""EXP-03: deterministic evaluator for fixtures and existing evidence.

Never fabricates missing observations. Never treats fixture results as executed
experiments. Avoids new heavyweight metric dependencies.
"""

from __future__ import annotations

import math
from typing import Any

from science.independent_validation import canonical_fingerprint
from evaluation.retrieval_metrics import (
    mean_precision_at_k,
    mean_recall_at_k,
    mean_reciprocal_rank,
)

EXP_METRICS_KIND = "exp_evaluation_result"
EXP_EVALUATOR_VERSION = "exp-metrics-1"
UNDEFINED = "undefined"


def evaluate_predictions(
    *,
    task: str,
    y_true: list[Any] | None = None,
    y_pred: list[Any] | None = None,
    y_score: list[float] | None = None,
    ranking_results: list[dict[str, Any]] | None = None,
    metrics: list[str] | None = None,
    k: int = 10,
    source_fingerprint: str | None = None,
    synthetic: bool = False,
    evidence_class: str = "evaluated_fixture_only",
) -> dict[str, Any]:
    """Compute requested metrics with explicit undefined handling."""
    requested = [str(item).lower() for item in (metrics or _default_metrics(task))]
    warnings: list[str] = []
    exclusions: list[str] = []
    values: dict[str, Any] = {}
    sample_count = 0
    positive_count = None
    negative_count = None

    if task in {"classification", "binary_classification"}:
        aligned_true, aligned_pred, dropped = _align_pairs(y_true or [], y_pred or [])
        if dropped:
            warnings.append(f"Dropped {dropped} misaligned or invalid classification rows.")
            exclusions.append("misaligned_or_invalid_rows")
        sample_count = len(aligned_true)
        if sample_count == 0:
            for name in requested:
                values[name] = _metric(UNDEFINED, 0, warning="empty_input")
        else:
            positive_count = sum(1 for value in aligned_true if _as_label(value) == 1)
            negative_count = sample_count - positive_count
            cm = confusion_matrix_binary(aligned_true, aligned_pred)
            values["confusion_matrix"] = _metric(cm, sample_count)
            if "precision" in requested:
                values["precision"] = _metric(_safe_div(cm["tp"], cm["tp"] + cm["fp"]), sample_count)
            if "recall" in requested:
                values["recall"] = _metric(_safe_div(cm["tp"], cm["tp"] + cm["fn"]), sample_count)
            if "f1" in requested:
                precision = values.get("precision", {}).get("value")
                recall = values.get("recall", {}).get("value")
                if precision is None:
                    precision = _safe_div(cm["tp"], cm["tp"] + cm["fp"])
                if recall is None:
                    recall = _safe_div(cm["tp"], cm["tp"] + cm["fn"])
                if precision is UNDEFINED or recall is UNDEFINED:
                    values["f1"] = _metric(UNDEFINED, sample_count, warning="undefined_precision_or_recall")
                else:
                    values["f1"] = _metric(_f1(precision, recall), sample_count)
            if "roc_auc" in requested or "pr_auc" in requested:
                if y_score is None or len(y_score) != sample_count:
                    if "roc_auc" in requested:
                        values["roc_auc"] = _metric(UNDEFINED, sample_count, warning="scores_unavailable")
                    if "pr_auc" in requested:
                        values["pr_auc"] = _metric(UNDEFINED, sample_count, warning="scores_unavailable")
                else:
                    labels = [_as_label(value) for value in aligned_true]
                    if "roc_auc" in requested:
                        values["roc_auc"] = _metric(roc_auc_binary(labels, list(y_score)), sample_count)
                    if "pr_auc" in requested:
                        values["pr_auc"] = _metric(pr_auc_binary(labels, list(y_score)), sample_count)

    elif task in {"ranking", "retrieval"}:
        query_results, dropped = _ranking_query_results(ranking_results or [])
        if dropped:
            warnings.append(f"Dropped {dropped} invalid ranking rows.")
            exclusions.append("invalid_ranking_rows")
        sample_count = len(query_results)
        if sample_count == 0:
            for name in requested:
                values[name] = _metric(UNDEFINED, 0, warning="empty_input")
        else:
            if "recall_at_k" in requested or "recall@k" in requested:
                mean = mean_recall_at_k(query_results, k=k)
                values["recall_at_k"] = _metric(
                    UNDEFINED if mean is None else mean, sample_count, params={"k": k}
                )
            if "precision_at_k" in requested or "precision@k" in requested:
                mean = mean_precision_at_k(query_results, k=k)
                values["precision_at_k"] = _metric(
                    UNDEFINED if mean is None else mean, sample_count, params={"k": k}
                )
            if "mrr" in requested or "reciprocal_rank" in requested or "mean_reciprocal_rank" in requested:
                mean = mean_reciprocal_rank(query_results)
                values["mrr"] = _metric(UNDEFINED if mean is None else mean, sample_count)


    elif task == "regression":
        aligned_true, aligned_pred, dropped = _align_numeric(y_true or [], y_pred or [])
        if dropped:
            warnings.append(f"Dropped {dropped} non-numeric or misaligned regression rows.")
            exclusions.append("non_numeric_or_misaligned_rows")
        sample_count = len(aligned_true)
        if sample_count == 0:
            for name in requested:
                values[name] = _metric(UNDEFINED, 0, warning="empty_input")
        else:
            if "mae" in requested:
                values["mae"] = _metric(_mae(aligned_true, aligned_pred), sample_count)
            if "mse" in requested:
                values["mse"] = _metric(_mse(aligned_true, aligned_pred), sample_count)
            if "rmse" in requested:
                values["rmse"] = _metric(math.sqrt(_mse(aligned_true, aligned_pred)), sample_count)
            if "r2" in requested or "r²" in requested:
                values["r2"] = _metric(_r2(aligned_true, aligned_pred), sample_count)
    else:
        warnings.append(f"Unsupported task '{task}'.")
        for name in requested:
            values[name] = _metric(UNDEFINED, 0, warning="unsupported_task")

    if synthetic and evidence_class == "evaluated_fixture_only":
        warnings.append("Result labelled synthetic fixture; not a real experiment execution.")
    if evidence_class == "evaluated_with_existing_evidence":
        warnings.append("Evaluation used pre-existing evidence only; no new experiment was executed.")

    body = {
        "kind": EXP_METRICS_KIND,
        "evaluator_version": EXP_EVALUATOR_VERSION,
        "task": task,
        "metrics": values,
        "sample_count": sample_count,
        "positive_count": positive_count,
        "negative_count": negative_count,
        "confidence_intervals": None,
        "confidence_interval_note": "CIs omitted unless a supported method and assumptions are present.",
        "warnings": warnings,
        "exclusions": exclusions,
        "source_fingerprint": source_fingerprint,
        "synthetic": synthetic,
        "evidence_class": evidence_class,
        "executed": False,
        "discovery_claim": False,
        "configuration": {"k": k, "requested_metrics": requested},
    }
    body["configuration_fingerprint"] = canonical_fingerprint(body["configuration"])
    body["result_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "result_fingerprint"}
    )
    return body


def confusion_matrix_binary(y_true: list[Any], y_pred: list[Any]) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for truth, pred in zip(y_true, y_pred, strict=True):
        t = _as_label(truth)
        p = _as_label(pred)
        if t == 1 and p == 1:
            tp += 1
        elif t == 0 and p == 1:
            fp += 1
        elif t == 0 and p == 0:
            tn += 1
        else:
            fn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def roc_auc_binary(y_true: list[int], y_score: list[float]) -> Any:
    positives = [score for label, score in zip(y_true, y_score, strict=True) if label == 1]
    negatives = [score for label, score in zip(y_true, y_score, strict=True) if label == 0]
    if not positives or not negatives:
        return UNDEFINED
    correct = 0.0
    ties = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                correct += 1.0
            elif pos == neg:
                ties += 1.0
    return (correct + 0.5 * ties) / (len(positives) * len(negatives))


def pr_auc_binary(y_true: list[int], y_score: list[float]) -> Any:
    pairs = sorted(zip(y_score, y_true, strict=True), key=lambda item: item[0], reverse=True)
    positives = sum(y_true)
    if positives == 0:
        return UNDEFINED
    tp = 0
    fp = 0
    prev_recall = 0.0
    area = 0.0
    for _score, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / positives
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return area


def _metric(value: Any, sample_count: int, *, warning: str | None = None, params: dict[str, Any] | None = None) -> dict[str, Any]:
    undefined = value == UNDEFINED
    return {
        "value": None if undefined else value,
        "undefined": undefined,
        "sample_count": sample_count,
        "warning": warning,
        "params": params or {},
    }


def _default_metrics(task: str) -> list[str]:
    if task in {"classification", "binary_classification"}:
        return ["precision", "recall", "f1", "confusion_matrix"]
    if task in {"ranking", "retrieval"}:
        return ["recall_at_k", "precision_at_k", "mrr"]
    if task == "regression":
        return ["mae", "mse", "rmse", "r2"]
    return []


def _ranking_query_results(
    ranking_results: list[Any],
) -> tuple[list[tuple[list[str], set[str]]], int]:
    query_results: list[tuple[list[str], set[str]]] = []
    dropped = 0
    for item in ranking_results:
        if not isinstance(item, dict):
            dropped += 1
            continue
        retrieved = item.get("retrieved_ids") or item.get("retrieved") or []
        relevant = item.get("relevant_ids") or item.get("relevant") or []
        if not isinstance(retrieved, list) or not isinstance(relevant, (list, set)):
            dropped += 1
            continue
        query_results.append(([str(value) for value in retrieved], {str(value) for value in relevant}))
    return query_results, dropped


def _align_pairs(y_true: list[Any], y_pred: list[Any]) -> tuple[list[Any], list[Any], int]:
    n = min(len(y_true), len(y_pred))
    dropped = abs(len(y_true) - len(y_pred))
    aligned_true: list[Any] = []
    aligned_pred: list[Any] = []
    for truth, pred in zip(y_true[:n], y_pred[:n], strict=True):
        try:
            _as_label(truth)
            _as_label(pred)
        except ValueError:
            dropped += 1
            continue
        aligned_true.append(truth)
        aligned_pred.append(pred)
    return aligned_true, aligned_pred, dropped


def _align_numeric(y_true: list[Any], y_pred: list[Any]) -> tuple[list[float], list[float], int]:
    n = min(len(y_true), len(y_pred))
    dropped = abs(len(y_true) - len(y_pred))
    aligned_true: list[float] = []
    aligned_pred: list[float] = []
    for truth, pred in zip(y_true[:n], y_pred[:n], strict=True):
        try:
            aligned_true.append(float(truth))
            aligned_pred.append(float(pred))
        except (TypeError, ValueError):
            dropped += 1
    return aligned_true, aligned_pred, dropped


def _as_label(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str) and value.strip().lower() in {"0", "1", "true", "false", "pos", "neg"}:
        token = value.strip().lower()
        return 1 if token in {"1", "true", "pos"} else 0
    raise ValueError(f"Unsupported label: {value!r}")


def _safe_div(num: float, den: float) -> Any:
    if den == 0:
        return UNDEFINED
    return num / den


def _f1(precision: float, recall: float) -> Any:
    if precision + recall == 0:
        return UNDEFINED
    return 2 * precision * recall / (precision + recall)


def _mae(y_true: list[float], y_pred: list[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred, strict=True)) / len(y_true)


def _mse(y_true: list[float], y_pred: list[float]) -> float:
    return sum((a - b) ** 2 for a, b in zip(y_true, y_pred, strict=True)) / len(y_true)


def _r2(y_true: list[float], y_pred: list[float]) -> Any:
    mean = sum(y_true) / len(y_true)
    ss_tot = sum((value - mean) ** 2 for value in y_true)
    if ss_tot == 0:
        return UNDEFINED
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred, strict=True))
    return 1.0 - (ss_res / ss_tot)
