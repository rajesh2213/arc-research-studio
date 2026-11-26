"""Compare completed retrieval runs. A manifest is not a result.

Metrics are recomputed from retrieved chunk IDs and the supplied relevance
labels with the existing retrieval metric functions. The current labelled
dataset is a development set: every report sets ``held_out`` and
``generalization`` to false. No statistical test is performed.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import uuid
from pathlib import Path
from typing import Any

from agents.corpus_identity import CORPUS_POLICIES, canonical_records, corpus_sha256
from agents.experiment_artifacts import spec_hash
from agents.experiment_registry import METHODS
from agents.experiment_sandbox import contained_output
from agents.research_schemas import ExperimentSpec
from evaluation.retrieval_metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    summarize_retrieval_metrics,
)

_METRIC_FUNCTIONS = {
    "recall_at_k": recall_at_k,
    "precision_at_k": precision_at_k,
    "hit_at_k": hit_at_k,
    "ndcg_at_k": ndcg_at_k,
    "reciprocal_rank": reciprocal_rank,
}
_FILENAME = "evaluation.json"
_MAX_BYTES = 65_536
_REJECTED_STATUSES = frozenset(
    {"validation_failed", "execution_failed", "timed_out", "incomplete", "unavailable"}
)


def dataset_fingerprint(dataset: list[dict[str, Any]]) -> str:
    """SHA-256 of the query ids and relevance labels, independent of row order."""
    rows = [_label_row(item) for item in dataset]
    rows.sort(key=lambda item: item["query_id"])
    encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def evaluate_run(run: dict[str, Any], dataset: list[dict[str, Any]]) -> dict[str, Any]:
    """Score one completed run that contains both baseline and candidate IDs."""
    if not isinstance(run, dict) or run.get("artifact_type") == "experiment_manifest":
        raise ValueError("A manifest is not a completed run")
    if "retrieved_ids" not in run or "spec" not in run:
        raise ValueError("A manifest is not a completed run")
    status = run.get("status")
    if status in _REJECTED_STATUSES or status != "completed":
        raise ValueError("Run is not completed")
    spec = ExperimentSpec.model_validate(run.get("spec"))
    if run.get("dataset_id") != spec.dataset_id or run.get("split") != spec.split:
        raise ValueError("Dataset identity does not match")
    if int(spec.baseline.parameters["final_k"]) != int(spec.candidate.parameters["final_k"]):
        raise ValueError("Metric cutoff differs")
    labels = _labels(dataset)
    if run.get("relevance_labels") is not None and run["relevance_labels"] != labels:
        raise ValueError("Relevance labels do not match")
    retrieved = run.get("retrieved_ids")
    if not isinstance(retrieved, dict):
        raise ValueError("Retrieved ids are missing")
    baseline = _retrieved(retrieved.get("baseline"))
    candidate = _retrieved(retrieved.get("candidate"))
    if set(baseline) != set(labels) or set(candidate) != set(labels):
        raise ValueError("Query set does not match")
    _verify_corpus(run.get("retrieval_configuration"), labels, baseline, candidate)
    k = int(spec.baseline.parameters["final_k"])
    per_query = []
    baseline_pairs: list[tuple[list[str], set[str]]] = []
    candidate_pairs: list[tuple[list[str], set[str]]] = []
    for query_id in sorted(labels):
        relevant = set(labels[query_id])
        if not relevant:
            raise ValueError("Relevance labels are empty")
        baseline_ids = baseline[query_id]
        candidate_ids = candidate[query_id]
        baseline_pairs.append((baseline_ids, relevant))
        candidate_pairs.append((candidate_ids, relevant))
        metrics = {}
        for name in spec.metrics:
            base = _score(name, baseline_ids, relevant, k)
            other = _score(name, candidate_ids, relevant, k)
            metrics[name] = _change(base, other)
        per_query.append({"query_id": query_id, "metrics": metrics})
    aggregate = {
        "baseline": _aggregate(spec.metrics, baseline_pairs, k),
        "candidate": _aggregate(spec.metrics, candidate_pairs, k),
    }
    differences = {
        name: _change(aggregate["baseline"][name], aggregate["candidate"][name])
        for name in spec.metrics
    }
    fingerprint = _run_fingerprint(baseline, candidate)
    return {
        "evaluation_version": "1",
        "status": "completed",
        "error": None,
        "baseline_run_id": f"{fingerprint}:baseline",
        "candidate_run_id": f"{fingerprint}:candidate",
        "spec_sha256": spec_hash(spec),
        "dataset_id": spec.dataset_id,
        "split": spec.split,
        "dataset_sha256": dataset_fingerprint(dataset),
        "held_out": False,
        "generalization": False,
        "seed": spec.seed,
        "final_k": k,
        "query_count": len(labels),
        "completed_query_count": len(labels),
        "failed_query_count": 0,
        "methods": {"baseline": spec.baseline.name, "candidate": spec.candidate.name},
        "parameters": {
            "baseline": spec.baseline.model_dump(mode="json")["parameters"],
            "candidate": spec.candidate.model_dump(mode="json")["parameters"],
        },
        "metrics": aggregate,
        "differences": differences,
        "paired_uncertainty": _uncertainty(spec.metrics, per_query),
        "statistical_significance": None,
        "corpus_policy": _corpus_field(run.get("retrieval_configuration"), "corpus_policy"),
        "corpus_sha256": _corpus_field(run.get("retrieval_configuration"), "corpus_sha256"),
        "per_query": per_query,
        "summary": (
            "Development-set comparison. held_out is false and generalization "
            "is false. Differences are descriptive and are not a significance test."
        ),
    }


def ablate_spec(
    spec: ExperimentSpec,
    *,
    parameter: str,
    value: Any,
    role: str = "candidate",
) -> dict[str, Any]:
    """Change one registered parameter and revalidate the specification.

    The returned specification is still only a plan.
    """
    validated = ExperimentSpec.model_validate(spec.model_dump())
    if role not in {"baseline", "candidate"}:
        raise ValueError("Unsupported ablation role")
    method = validated.baseline if role == "baseline" else validated.candidate
    allowed = METHODS.get(method.name)
    if allowed is None or parameter not in allowed:
        raise ValueError("Unsupported ablation parameter")
    if parameter not in method.parameters:
        raise ValueError("Unsupported ablation parameter")
    previous = method.parameters[parameter]
    updated = method.model_dump(mode="json")
    updated["parameters"] = dict(updated["parameters"])
    updated["parameters"][parameter] = value
    payload = validated.model_dump(mode="json")
    payload[role] = updated
    revised = ExperimentSpec.model_validate(payload)
    revised_method = revised.baseline if role == "baseline" else revised.candidate
    changed = [
        key
        for key, item in revised_method.parameters.items()
        if method.parameters.get(key) != item
    ]
    if changed != [parameter]:
        raise ValueError("Ablation must change one factor")
    fixed = {
        "baseline": revised.baseline.model_dump(mode="json")["parameters"],
        "candidate": revised.candidate.model_dump(mode="json")["parameters"],
    }
    fixed[role] = {
        key: item for key, item in fixed[role].items() if key != parameter
    }
    return {
        "spec": revised,
        "changed_factor": {
            "role": role,
            "parameter": parameter,
            "previous": previous,
            "value": revised_method.parameters[parameter],
        },
        "fixed_parameters": fixed,
        "executable": False,
    }


def write_evaluation(
    run: dict[str, Any],
    dataset: list[dict[str, Any]],
    artifact_root: Path,
    *,
    max_bytes: int = _MAX_BYTES,
) -> dict[str, Any]:
    """Write one evaluation report under a new directory inside ``artifact_root``."""
    report = evaluate_run(run, dataset)
    requested = Path(artifact_root)
    if requested.is_symlink():
        raise ValueError("Invalid output path")
    root = requested.resolve()
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / uuid.uuid4().hex
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise ValueError("Artifact already exists")
    destination = contained_output(run_dir, _FILENAME)
    if destination.exists():
        raise ValueError("Artifact already exists")
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if len(encoded.encode("utf-8")) > max_bytes:
        raise ValueError("Artifact exceeded the size limit")
    temporary = contained_output(run_dir, f".{_FILENAME}.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, destination)
    return {"evaluation": report, "path": str(destination)}


def _score(name: str, retrieved: list[str], relevant: set[str], k: int) -> float:
    function = _METRIC_FUNCTIONS.get(name)
    if function is None:
        raise ValueError("Unsupported metric")
    if name == "reciprocal_rank":
        value = function(retrieved, relevant)
    else:
        value = function(retrieved, relevant, k)
    if value is None:
        raise ValueError("Metric value is unavailable")
    return float(value)


def _aggregate(
    names: list[str],
    pairs: list[tuple[list[str], set[str]]],
    k: int,
) -> dict[str, float]:
    summary = summarize_retrieval_metrics(pairs, k=k)
    values = {}
    for name in names:
        if name == "reciprocal_rank":
            value = summary["mrr"]
        else:
            key = {
                "recall_at_k": f"mean_recall@{k}",
                "precision_at_k": f"mean_precision@{k}",
                "hit_at_k": f"mean_hit@{k}",
                "ndcg_at_k": f"mean_ndcg@{k}",
            }.get(name)
            if key is None:
                raise ValueError("Unsupported metric")
            value = summary[key]
        if value is None:
            raise ValueError("Metric value is unavailable")
        values[name] = float(value)
    return values


def _change(baseline: float, candidate: float) -> dict[str, float | str]:
    difference = candidate - baseline
    if difference > 0:
        direction = "higher"
    elif difference < 0:
        direction = "lower"
    else:
        direction = "unchanged"
    return {
        "baseline": baseline,
        "candidate": candidate,
        "difference": difference,
        "direction": direction,
    }


def _uncertainty(names: list[str], per_query: list[dict[str, Any]]) -> dict[str, Any]:
    report = {}
    for name in names:
        deltas = [float(item["metrics"][name]["difference"]) for item in per_query]
        report[name] = {
            "paired_difference_stddev": statistics.stdev(deltas) if len(deltas) >= 2 else None,
            "statistical_test": None,
        }
    return report


def _labels(dataset: list[dict[str, Any]]) -> dict[str, list[str]]:
    if not isinstance(dataset, list) or not dataset:
        raise ValueError("Dataset is empty")
    labels: dict[str, list[str]] = {}
    for item in dataset:
        row = _label_row(item)
        if row["query_id"] in labels:
            raise ValueError("Query set does not match")
        labels[row["query_id"]] = row["relevant_chunk_ids"]
    return labels


def _label_row(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise ValueError("Dataset row is invalid")
    query_id = item.get("query_id")
    relevant = item.get("relevant_chunk_ids")
    if not isinstance(query_id, str) or not query_id.strip():
        raise ValueError("Dataset row is invalid")
    if not isinstance(relevant, list) or any(not isinstance(value, str) or not value for value in relevant):
        raise ValueError("Dataset row is invalid")
    return {"query_id": query_id, "relevant_chunk_ids": sorted(set(relevant))}


def _retrieved(rows: Any) -> dict[str, list[str]]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("Retrieved ids are missing")
    found: dict[str, list[str]] = {}
    for item in rows:
        if not isinstance(item, dict):
            raise ValueError("Retrieved ids are missing")
        query_id = item.get("query_id")
        chunk_ids = item.get("chunk_ids")
        if not isinstance(query_id, str) or query_id in found:
            raise ValueError("Query set does not match")
        if not isinstance(chunk_ids, list) or any(not isinstance(value, str) for value in chunk_ids):
            raise ValueError("Retrieved ids are missing")
        found[query_id] = list(chunk_ids)
    return found


def _verify_corpus(
    configuration: Any,
    labels: dict[str, list[str]],
    baseline: dict[str, list[str]],
    candidate: dict[str, list[str]],
) -> None:
    if not isinstance(configuration, dict) or "indexed_chunk_ids" not in configuration:
        return
    raw_ids = configuration.get("indexed_chunk_ids")
    records = configuration.get("corpus_records")
    policy = configuration.get("corpus_policy")
    digest = configuration.get("corpus_sha256")
    count = configuration.get("indexed_chunks")
    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or any(not isinstance(item, str) or not item.strip() for item in raw_ids)
        or len(raw_ids) != len(set(raw_ids))
        or policy not in CORPUS_POLICIES
        or not isinstance(digest, str)
        or not digest.strip()
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(raw_ids)
    ):
        raise ValueError("Corpus metadata is invalid")
    try:
        canonical = canonical_records(records)
    except ValueError:
        raise ValueError("Corpus metadata is invalid") from None
    if corpus_sha256(canonical) != digest or len(canonical) != count:
        raise ValueError("Corpus fingerprint does not match")
    if {row["chunk_id"] for row in canonical} != set(raw_ids):
        raise ValueError("Corpus fingerprint does not match")
    allowed = set(raw_ids)
    for mapping in (baseline, candidate):
        for identifiers in mapping.values():
            if any(chunk_id not in allowed for chunk_id in identifiers):
                raise ValueError("Retrieved ids are outside the indexed corpus")
    for relevant in labels.values():
        if any(chunk_id not in allowed for chunk_id in relevant):
            raise ValueError("Labelled chunk is outside the indexed corpus")


def _corpus_field(configuration: Any, name: str) -> str | None:
    if not isinstance(configuration, dict):
        return None
    value = configuration.get(name)
    if not isinstance(value, str) or not value.strip():
        return None
    return value


def _run_fingerprint(
    baseline: dict[str, list[str]],
    candidate: dict[str, list[str]],
) -> str:
    payload = {
        "baseline": [{"query_id": key, "chunk_ids": baseline[key]} for key in sorted(baseline)],
        "candidate": [{"query_id": key, "chunk_ids": candidate[key]} for key in sorted(candidate)],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
