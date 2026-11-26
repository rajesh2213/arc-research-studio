"""Deterministic experiment manifests.

A manifest describes a validated ``ExperimentSpec``. It is not an experiment
result, and generating one does not retrieve documents or run code.
``generated_at`` is the only field that may differ between manifests for the
same specification. ``spec_sha256`` is a SHA-256 of the canonical specification
and does not include ``generated_at``.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.experiment_registry import DATASETS
from agents.experiment_sandbox import contained_output
from agents.research_schemas import ExperimentSpec

MANIFEST_VERSION = "1"
_FILENAME = "manifest.json"
_MAX_BYTES = 65_536
_FIELDS = frozenset(
    {
        "manifest_version",
        "artifact_type",
        "executable",
        "proven",
        "held_out",
        "generalization",
        "spec_sha256",
        "generated_at",
        "objective",
        "hypothesis",
        "dataset",
        "baseline",
        "candidate",
        "variables",
        "metrics",
        "seed",
        "expected_outputs",
        "comparison",
        "constraints",
        "evidence_references",
    }
)


def canonical_spec_bytes(spec: ExperimentSpec) -> bytes:
    """Stable UTF-8 JSON for ``spec``. Key order does not affect the bytes."""
    payload = spec.model_dump(mode="json")
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def spec_hash(spec: ExperimentSpec) -> str:
    """SHA-256 of :func:`canonical_spec_bytes`."""
    return hashlib.sha256(canonical_spec_bytes(spec)).hexdigest()


def build_manifest(
    spec: ExperimentSpec | dict[str, Any],
    *,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Revalidate ``spec`` and return a manifest. Does not write or execute."""
    validated = _revalidate(spec)
    record = DATASETS[validated.dataset_id]
    timestamp = generated_at if generated_at is not None else _now()
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise ValueError("Manifest timestamp is invalid")
    return {
        "manifest_version": MANIFEST_VERSION,
        "artifact_type": "experiment_manifest",
        "executable": False,
        "proven": False,
        "held_out": False,
        "generalization": False,
        "spec_sha256": spec_hash(validated),
        "generated_at": timestamp.strip(),
        "objective": validated.objective,
        "hypothesis": validated.hypothesis,
        "dataset": {
            "id": validated.dataset_id,
            "split": validated.split,
            "path": record["path"],
            "task": record["task"],
            "label_field": record["label_field"],
            "held_out": record["held_out"],
        },
        "baseline": validated.baseline.model_dump(mode="json"),
        "candidate": validated.candidate.model_dump(mode="json"),
        "variables": validated.variables.model_dump(mode="json"),
        "metrics": list(validated.metrics),
        "seed": validated.seed,
        "expected_outputs": list(validated.expected_outputs),
        "comparison": validated.comparison,
        "constraints": validated.constraints.model_dump(mode="json"),
        "evidence_references": list(validated.evidence_references),
    }


def validate_manifest(
    manifest: dict[str, Any],
    spec: ExperimentSpec | None = None,
) -> None:
    """Check manifest shape and, when ``spec`` is given, its integrity.

    This does not run the experiment or judge the hypothesis.
    """
    if not isinstance(manifest, dict) or set(manifest) != _FIELDS:
        raise ValueError("Manifest is invalid")
    if manifest["manifest_version"] != MANIFEST_VERSION:
        raise ValueError("Manifest is invalid")
    if manifest["artifact_type"] != "experiment_manifest":
        raise ValueError("Manifest is invalid")
    if manifest["executable"] is not False or manifest["proven"] is not False:
        raise ValueError("Manifest is invalid")
    if manifest["held_out"] is not False or manifest["generalization"] is not False:
        raise ValueError("Manifest is invalid")
    digest = manifest["spec_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError("Manifest is invalid")
    dataset = manifest["dataset"]
    if not isinstance(dataset, dict):
        raise ValueError("Manifest is invalid")
    record = DATASETS.get(dataset.get("id"))
    if record is None or dataset.get("path") != record["path"]:
        raise ValueError("Manifest is invalid")
    if dataset.get("split") not in record["splits"] or dataset.get("held_out") is not False:
        raise ValueError("Manifest is invalid")
    if dataset.get("task") != record["task"] or dataset.get("label_field") != record["label_field"]:
        raise ValueError("Manifest is invalid")
    if not isinstance(manifest["evidence_references"], list):
        raise ValueError("Manifest is invalid")
    if spec is None:
        return
    validated = _revalidate(spec)
    if manifest["spec_sha256"] != spec_hash(validated):
        raise ValueError("Specification hash does not match")
    if manifest["evidence_references"] != list(validated.evidence_references):
        raise ValueError("Evidence references do not match")
    if manifest["baseline"] != validated.baseline.model_dump(mode="json"):
        raise ValueError("Method parameters do not match")
    if manifest["candidate"] != validated.candidate.model_dump(mode="json"):
        raise ValueError("Method parameters do not match")


def write_manifest(
    spec: ExperimentSpec | dict[str, Any],
    artifact_root: Path,
    *,
    max_bytes: int = _MAX_BYTES,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Write one manifest under a new directory inside ``artifact_root``."""
    manifest = build_manifest(spec, generated_at=generated_at)
    requested = Path(artifact_root)
    if requested.is_symlink():
        raise ValueError("Invalid output path")
    root = requested.resolve()
    if root.is_symlink():
        raise ValueError("Invalid output path")
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / uuid.uuid4().hex
    try:
        run_dir.mkdir()
    except FileExistsError:
        raise ValueError("Artifact already exists")
    if run_dir.is_symlink() or not run_dir.resolve().is_relative_to(root):
        raise ValueError("Invalid output path")
    path = _place_manifest(run_dir, manifest, max_bytes)
    return {"manifest": manifest, "path": str(path)}


def _place_manifest(run_dir: Path, manifest: dict[str, Any], max_bytes: int) -> Path:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("Artifact size limit is invalid")
    destination = contained_output(run_dir, _FILENAME)
    if destination.exists():
        raise ValueError("Artifact already exists")
    encoded = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    raw = encoded.encode("utf-8")
    if len(raw) > max_bytes:
        raise ValueError("Artifact exceeded the size limit")
    temporary = contained_output(run_dir, f".{_FILENAME}.tmp")
    if temporary.exists():
        raise ValueError("Artifact already exists")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, destination)
    return destination


def _revalidate(spec: ExperimentSpec | dict[str, Any]) -> ExperimentSpec:
    if isinstance(spec, ExperimentSpec):
        return ExperimentSpec.model_validate(spec.model_dump())
    return ExperimentSpec.model_validate(spec)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
