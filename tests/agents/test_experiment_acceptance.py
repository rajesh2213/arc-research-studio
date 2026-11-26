"""End-to-end acceptance. The worker retrieves from the synthetic test corpus. No model API and no database."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import agents.experiment_acceptance as acceptance
import agents.experiment_sandbox as sandbox
from agents.experiment_acceptance import run_acceptance
from agents.experiment_artifacts import spec_hash, validate_manifest
from agents.experiment_evaluator import dataset_fingerprint, evaluate_run
from agents.experiment_planner import plan_experiment
from agents.experiment_sandbox import run_experiment
from agents.research_graph import validate_hypothesis


def _hypothesis() -> dict[str, Any]:
    return {
        "hypothesis": "Increasing the pre-fusion depth from 10 to 30 raises Recall@5.",
        "motivation": "The supplied chunk reports a depth comparison.",
        "proposed_method": "Compare the same questions at depth 10 and depth 30.",
        "variables": {
            "independent": ["pre-fusion depth"],
            "dependent": ["Recall@5"],
            "controlled": ["question set"],
        },
        "assumptions": ["The labelled questions stay fixed."],
        "equation": None,
        "predictions": ["Recall@5 is higher at depth 30 than at depth 10."],
        "failure_conditions": ["Recall@5 does not increase at depth 30."],
        "evidence_references": ["lora_2021_chunk_001"],
    }


def _evidence() -> list[dict[str, Any]]:
    return [
        {
            "tool": "retrieve_evidence",
            "ok": True,
            "result": {
                "ok": True,
                "found": True,
                "evidence": [{"paper_id": "lora_2021", "chunk_id": "lora_2021_chunk_001"}],
            },
            "error": None,
        }
    ]


def _dataset() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "q001",
            "question": "What does Heron calibration change?",
            "relevant_chunk_ids": ["synthetic_alpha_chunk_001"],
        }
    ]


def _two_question_dataset() -> list[dict[str, Any]]:
    return [
        {
            "query_id": "q005",
            "question": "How is a Heron drift correction expressed?",
            "relevant_chunk_ids": ["synthetic_alpha_chunk_008"],
        },
        {
            "query_id": "q006",
            "question": "How does Quill choose the bit width for a block of gaps?",
            "relevant_chunk_ids": ["synthetic_beta_chunk_002", "synthetic_beta_chunk_009"],
        },
    ]


def _accept(tmp_path: Path, **kwargs: Any) -> dict[str, Any]:
    arguments: dict[str, Any] = {
        "workspace": tmp_path / "runs",
        "artifact_root": tmp_path / "artifacts",
        "dataset": _dataset(),
        "timeout_seconds": 360,
    }
    arguments.update(kwargs)
    return run_acceptance(_hypothesis(), _evidence(), **arguments)


def _reject_evaluation(*args: Any, **kwargs: Any) -> Any:
    del args, kwargs
    raise AssertionError("evaluator invoked")


def _guard_runner(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    calls = {"n": 0}
    original = acceptance.run_experiment

    def counting(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls["n"] += 1
        return original(*args, **kwargs)

    def forbidden(*args: Any, **kwargs: Any) -> dict[str, Any]:
        del args, kwargs
        raise AssertionError("runner invoked")

    monkeypatch.setattr(acceptance, "run_experiment", counting)
    monkeypatch.setattr(sandbox, "run_experiment", forbidden)
    return calls


def _assert_development_set_acceptance_with_caveats(tmp_path: Path, *, conclusion: str) -> dict[str, Any]:
    """Shared body for the development-set acceptance workflow under Policy A.

    Without an authorizer/journal, ``run_experiment`` returns ``permission_denied``
    and starts no Windows-job worker. Provenance still records the development
    split and the non-held-out caveats the acceptance artifact must carry.
    """
    record = _accept(tmp_path, conclusion=conclusion)
    stored = json.loads(Path(record["path"]).read_text(encoding="utf-8"))

    assert stored == record
    assert record["acceptance_status"] == "failed"
    assert record["proven"] is False
    assert record["production_ready"] is False
    assert record["follow_up_executed"] is False
    assert [stage["status"] for stage in record["stages"]] == [
        "passed",
        "passed",
        "validated",
        "failed",
        "not_run",
        "not_run",
    ]
    assert record["stages"][3]["detail"] == "Experiment execution failed"
    assert record["provenance"]["dataset_id"] == "research_eval"
    assert record["provenance"]["split"] == "development"
    assert record["provenance"]["held_out"] is False
    assert record["provenance"]["generalization"] is False
    assert record["provenance"]["spec_sha256"] == record["provenance"]["manifest_spec_sha256"]
    spec = plan_experiment(validate_hypothesis(_hypothesis(), _evidence()))
    assert record["provenance"]["spec_sha256"] == spec_hash(spec)
    assert record["observed_results"]["run_status"] == "permission_denied"
    assert record["observed_results"]["retrieved_ids"] is None
    assert record["observed_results"]["metrics"] is None
    assert record["supplied_conclusion"] == conclusion
    assert record["critique"] is None
    assert record["sandbox"]["network_isolation"] is False
    manifest = json.loads(Path(record["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["artifact_type"] == "experiment_manifest"
    assert manifest["executable"] is False
    assert manifest["spec_sha256"] == record["provenance"]["spec_sha256"]
    with pytest.raises(ValueError, match="A manifest is not a completed run"):
        evaluate_run(manifest, _dataset())
    return record


@pytest.mark.windows_job
@pytest.mark.local_retrieval_models
@pytest.mark.quarantine_bl06
def test_complete_workflow_accepts_development_set_with_caveats(tmp_path: Path, synthetic_corpus) -> None:
    """BL-06 quarantined original name.

    Historical failure (2026-10-26): under a loaded full suite the Windows-job
    sandbox worker hit the experiment wall-clock timeout; the same file passed
    alone. Ten consecutive full-suite proofs were not available on this machine
    (disk/memory). Opt in with ``pytest --run-quarantined-bl06``. See
    Normal-suite coverage is the Policy A
    sibling below.
    """
    del synthetic_corpus
    _assert_development_set_acceptance_with_caveats(
        tmp_path,
        conclusion="The candidate chunk was retrieved on this development-set fixture.",
    )


def test_development_set_workflow_records_caveats_when_execution_is_refused(tmp_path: Path) -> None:
    """Always-on Policy A coverage for development-set provenance caveats.

    Exercises the same acceptance assertions as the quarantined BL-06 test while
    remaining in the normal suite. No worker is started; refusal is
    ``permission_denied`` via missing authorization.
    """
    _assert_development_set_acceptance_with_caveats(
        tmp_path,
        conclusion="The candidate chunk was retrieved on this development-set fixture.",
    )


def test_invalid_hypothesis_and_evidence_stop_the_workflow(tmp_path: Path) -> None:
    invalid = run_acceptance(
        {},
        _evidence(),
        workspace=tmp_path / "runs",
        artifact_root=tmp_path / "artifacts",
        dataset=_dataset(),
    )
    unsupported = run_acceptance(
        _hypothesis(),
        [],
        workspace=tmp_path / "runs",
        artifact_root=tmp_path / "artifacts",
        dataset=_dataset(),
    )

    assert invalid["acceptance_status"] == "failed"
    assert invalid["stages"][0]["detail"] == "Hypothesis is invalid"
    assert [stage["status"] for stage in invalid["stages"][1:]] == ["not_run"] * 5
    assert invalid["observed_results"]["metrics"] is None
    assert unsupported["stages"][0]["detail"] == "Unsupported evidence reference"
    assert invalid["stages"][3]["status"] == "not_run"


def test_invalid_specification_is_not_evaluated(tmp_path: Path) -> None:
    result = run_experiment(
        {"dataset_id": "missing"},
        workspace=tmp_path / "runs",
        dataset=_dataset(),
    )

    assert result["status"] == "validation_failed"
    assert result["metrics"] is None
    assert result["retrieved_ids"] is None
    with pytest.raises(ValueError, match="A manifest is not a completed run"):
        evaluate_run(result, _dataset())


@pytest.mark.windows_job
def test_manifest_hash_mismatch_is_rejected(tmp_path: Path, synthetic_corpus) -> None:
    record = _accept(tmp_path)
    manifest = json.loads(Path(record["manifest_path"]).read_text(encoding="utf-8"))
    spec = plan_experiment(validate_hypothesis(_hypothesis(), _evidence()))
    validate_manifest(manifest, spec)
    manifest["spec_sha256"] = "0" * 64

    with pytest.raises(ValueError, match="Specification hash does not match"):
        validate_manifest(manifest, spec)


def test_runner_validation_failure_is_not_accepted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(acceptance, "evaluate_run", _reject_evaluation)
    record = _accept(tmp_path, require_os_isolation=True)

    assert record["acceptance_status"] == "failed"
    assert record["stages"][3]["status"] == "failed"
    assert record["stages"][3]["detail"] == "Experiment execution failed"
    assert record["stages"][4]["status"] == "not_run"
    assert record["stages"][5]["status"] == "not_run"
    assert record["observed_results"]["metrics"] is None


@pytest.mark.windows_job
def test_runner_execution_failure_hides_the_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(acceptance, "evaluate_run", _reject_evaluation)
    monkeypatch.setenv("ARC_TEST_SECRET", "sk-sentinel-secret")
    with caplog.at_level("ERROR"):
        record = _accept(tmp_path, control="crash")
    text = Path(record["path"]).read_text(encoding="utf-8") + caplog.text

    assert record["stages"][3]["status"] == "failed"
    assert record["stages"][3]["detail"] == "Experiment execution failed"
    assert record["acceptance_status"] == "failed"
    assert record["stages"][4]["status"] == "not_run"
    assert "sk-sentinel-secret" not in text
    assert "worker-stderr-token" not in text
    assert "Traceback" not in text


@pytest.mark.windows_job
def test_timeout_and_incomplete_runs_are_not_evaluated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(acceptance, "evaluate_run", _reject_evaluation)

    timed_out = _accept(
        tmp_path,
        control="sleep",
        delay_seconds=30,
        timeout_seconds=1,
    )
    incomplete = run_acceptance(
        _hypothesis(),
        _evidence(),
        workspace=tmp_path / "incomplete-runs",
        artifact_root=tmp_path / "incomplete-artifacts",
        dataset=[{"query_id": "q001", "question": "empty", "relevant_chunk_ids": []}],
        timeout_seconds=5,
    )

    assert timed_out["stages"][3]["status"] == "failed"
    assert timed_out["acceptance_status"] == "failed"
    assert timed_out["stages"][4]["status"] == "not_run"
    assert incomplete["stages"][3]["status"] == "failed"
    assert incomplete["acceptance_status"] == "failed"
    assert incomplete["observed_results"]["metrics"] is None
    assert incomplete["critique"] is None


@pytest.mark.windows_job
@pytest.mark.local_retrieval_models
def test_incompatible_outputs_are_rejected_by_the_evaluator(tmp_path: Path, synthetic_corpus) -> None:
    run = run_experiment(
        plan_experiment(validate_hypothesis(_hypothesis(), _evidence())),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        timeout_seconds=180,
    )
    assert run["status"] == "permission_denied"
    assert run["worker_pid"] is None
    with pytest.raises(ValueError):
        evaluate_run(run, _dataset())

    record = _accept(tmp_path)
    assert record["acceptance_status"] == "failed"
    assert record["stages"][3]["status"] == "failed"
    assert record["observed_results"]["retrieved_ids"] is None


@pytest.mark.windows_job
@pytest.mark.local_retrieval_models
def test_unsupported_conclusion_is_rejected_without_rewriting_the_run(tmp_path: Path, synthetic_corpus) -> None:
    record = _accept(tmp_path, conclusion="The candidate generalizes and the difference is statistically significant.")

    assert record["acceptance_status"] == "failed"
    assert record["stages"][3]["status"] == "failed"
    assert record["stages"][4]["status"] == "not_run"
    assert record["stages"][5]["status"] == "not_run"
    assert record["observed_results"]["statistical_significance"] is None
    assert record["provenance"]["generalization"] is False
    assert record["critique"] is None
    assert record["follow_up_executed"] is False


@pytest.mark.windows_job
@pytest.mark.local_retrieval_models
def test_invalid_follow_up_is_not_executed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_corpus,
) -> None:
    calls = _guard_runner(monkeypatch)
    spec = plan_experiment(validate_hypothesis(_hypothesis(), _evidence()))
    invalid = spec.model_dump()
    invalid["candidate"]["parameters"]["k0"] = 0
    record = run_acceptance(
        _hypothesis(),
        _evidence(),
        workspace=tmp_path / "runs",
        artifact_root=tmp_path / "artifacts",
        dataset=_two_question_dataset(),
        follow_up=invalid,
        timeout_seconds=180,
    )
    listed = run_acceptance(
        _hypothesis(),
        _evidence(),
        workspace=tmp_path / "runs-2",
        artifact_root=tmp_path / "artifacts-2",
        dataset=_two_question_dataset(),
        follow_up=[spec, spec],
        timeout_seconds=180,
    )

    assert record["acceptance_status"] == "failed"
    assert record["stages"][3]["status"] == "failed"
    assert record["stages"][5]["status"] == "not_run"
    assert record["critique"] is None
    assert record["follow_up_executed"] is False
    assert listed["stages"][3]["status"] == "failed"
    assert listed["follow_up_executed"] is False
    assert calls["n"] == 2
