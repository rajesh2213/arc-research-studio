"""Manifest generation. No retrieval, runner, or model calls."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from agents.experiment_artifacts import (
    build_manifest,
    spec_hash,
    validate_manifest,
    write_manifest,
)
from agents.experiment_planner import plan_experiment
from agents.experiment_sandbox import contained_output
from agents.research_schemas import Hypothesis


def _hypothesis() -> Hypothesis:
    return Hypothesis.model_validate(
        {
            "hypothesis": "Increasing pre-fusion depth from 10 to 30 raises Recall@5.",
            "motivation": "The supplied chunk compares retrieval depths.",
            "proposed_method": "Compare bm25 with hybrid retrieval.",
            "variables": {
                "independent": ["pre-fusion depth"],
                "dependent": ["Recall@5"],
                "controlled": ["question set"],
            },
            "assumptions": ["The labelled questions stay fixed."],
            "equation": None,
            "predictions": ["Recall@5 is higher at depth 30."],
            "failure_conditions": ["Recall@5 does not increase."],
            "evidence_references": ["lora_2021_chunk_001"],
        }
    )


def _spec():
    return plan_experiment(_hypothesis())


def test_valid_manifest_preserves_the_specification() -> None:
    spec = _spec()
    manifest = build_manifest(spec, generated_at="2026-10-19T00:00:00+00:00")

    validate_manifest(manifest, spec)
    assert manifest["manifest_version"] == "1"
    assert manifest["artifact_type"] == "experiment_manifest"
    assert manifest["executable"] is False
    assert manifest["proven"] is False
    assert manifest["held_out"] is False
    assert manifest["generalization"] is False
    assert manifest["objective"] == spec.objective
    assert manifest["dataset"]["id"] == "research_eval"
    assert manifest["dataset"]["split"] == "development"
    assert manifest["dataset"]["path"] == "datasets/research/research_eval.json"
    assert manifest["baseline"] == spec.baseline.model_dump(mode="json")
    assert manifest["candidate"]["parameters"]["pre_fusion_k"] == 30
    assert manifest["candidate"]["parameters"]["rerank_pool"] == 20
    assert manifest["evidence_references"] == ["lora_2021_chunk_001"]
    assert manifest["seed"] == spec.seed
    assert manifest["constraints"]["code_execution"] == "none"


def test_invalid_specification_is_rejected() -> None:
    with pytest.raises(ValidationError):
        build_manifest({"dataset_id": "research_eval"})


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("metrics", ["ragas_faithfulness"], "Unsupported metric"),
        ("dataset_id", "held_out_corpus", "Unknown dataset"),
        ("split", "held_out", "Unsupported split"),
    ],
)
def test_unsupported_capabilities_are_rejected(field: str, value: object, message: str) -> None:
    payload = _spec().model_dump()
    payload[field] = value

    with pytest.raises(ValidationError, match=message):
        build_manifest(payload)


def test_unsafe_constraint_is_rejected() -> None:
    payload = _spec().model_dump()
    payload["constraints"]["network_access"] = True

    with pytest.raises(ValidationError, match="network access"):
        build_manifest(payload)


def test_hash_is_stable_and_changes_with_the_specification() -> None:
    spec = _spec()
    first = build_manifest(spec, generated_at="2026-10-19T00:00:00+00:00")
    second = build_manifest(spec, generated_at="2026-10-19T00:00:01+00:00")

    assert first["spec_sha256"] == second["spec_sha256"] == spec_hash(spec)
    assert first["generated_at"] != second["generated_at"]
    body = {key: value for key, value in first.items() if key != "generated_at"}
    other = {key: value for key, value in second.items() if key != "generated_at"}
    assert body == other

    changed = spec.model_dump()
    changed["seed"] = spec.seed + 1
    assert build_manifest(changed)["spec_sha256"] != spec_hash(spec)


def test_changed_specification_fails_integrity_check() -> None:
    spec = _spec()
    manifest = build_manifest(spec, generated_at="2026-10-19T00:00:00+00:00")
    changed = spec.model_copy(update={"seed": spec.seed + 1})

    with pytest.raises(ValueError, match="Specification hash does not match"):
        validate_manifest(manifest, changed)


def test_manifest_schema_rejects_a_proven_claim() -> None:
    manifest = build_manifest(_spec(), generated_at="2026-10-19T00:00:00+00:00")
    manifest["proven"] = True

    with pytest.raises(ValueError, match="Manifest is invalid"):
        validate_manifest(manifest)


def test_write_stays_inside_the_artifact_root(tmp_path: Path) -> None:
    keep = tmp_path / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    written = write_manifest(
        _spec(),
        tmp_path / "artifacts",
        generated_at="2026-10-19T00:00:00+00:00",
    )

    path = Path(written["path"])
    assert path.name == "manifest.json"
    assert path.resolve().is_relative_to((tmp_path / "artifacts").resolve())
    assert json.loads(path.read_text(encoding="utf-8"))["spec_sha256"] == written["manifest"]["spec_sha256"]
    assert keep.read_text(encoding="utf-8") == "keep"
    assert list(path.parent.glob("*.py")) == []


def test_path_traversal_and_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "artifacts"
    root.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid output path"):
        contained_output(root, "../outside.json")

    link = root / "escape"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is not permitted")
    with pytest.raises(ValueError, match="Invalid output path"):
        contained_output(root, "escape/outside.json")
    assert outside.read_text(encoding="utf-8") == "keep"


def test_existing_manifest_is_not_replaced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixed = uuid.UUID("00000000-0000-0000-0000-000000000001")
    monkeypatch.setattr("agents.experiment_artifacts.uuid.uuid4", lambda: fixed)
    run_dir = tmp_path / "artifacts" / fixed.hex
    run_dir.mkdir(parents=True)
    target = run_dir / "manifest.json"
    target.write_text('{"keep":true}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Artifact already exists"):
        write_manifest(_spec(), tmp_path / "artifacts", generated_at="2026-10-19T00:00:00+00:00")

    assert target.read_text(encoding="utf-8") == '{"keep":true}\n'


def test_oversized_manifest_is_not_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Artifact exceeded the size limit"):
        write_manifest(_spec(), tmp_path / "artifacts", max_bytes=32, generated_at="2026-10-19T00:00:00+00:00")

    assert list((tmp_path / "artifacts").rglob("manifest.json")) == []


def test_generation_does_not_call_the_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("runner invoked")

    monkeypatch.setattr("agents.experiment_sandbox.run_experiment", fail)
    written = write_manifest(_spec(), tmp_path / "artifacts", generated_at="2026-10-19T00:00:00+00:00")

    assert written["manifest"]["executable"] is False
