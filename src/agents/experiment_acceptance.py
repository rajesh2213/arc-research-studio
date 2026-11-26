"""Day 4 acceptance workflow.

Chains the existing hypothesis check, planner, manifest writer, allowlisted
runner, evaluator, and critic. A manifest is not a completed run. A proposed
follow-up is not executed. This module does not call a model or a database.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agents.experiment_artifacts import (
    build_manifest,
    spec_hash,
    validate_manifest,
    write_manifest,
)
from agents.experiment_critic import Critique, critique_report
from agents.experiment_evaluator import dataset_fingerprint, evaluate_run
from agents.experiment_planner import plan_experiment, validate_experiment_spec
from agents.experiment_sandbox import ISOLATION, contained_output, run_experiment
from agents.research_graph import validate_hypothesis
from agents.research_schemas import ExperimentSpec, Hypothesis

_NAMES = ("hypothesis", "specification", "manifest", "run", "evaluation", "critique")
_MAX_BYTES = 65_536
_RUN_STATUSES = frozenset(
    {
        "completed",
        "validation_failed",
        "execution_failed",
        "timed_out",
        "incomplete",
        "cancelled",
        "unavailable",
    }
)
_STAGE_STATUS = {
    "hypothesis": frozenset({"passed", "failed", "not_run"}),
    "specification": frozenset({"passed", "failed", "not_run"}),
    "manifest": frozenset({"validated", "failed", "not_run"}),
    "run": _RUN_STATUSES | frozenset({"failed", "not_run"}),
    "evaluation": frozenset({"passed", "failed", "not_run"}),
    "critique": frozenset({"passed", "rejected", "failed", "not_run"}),
}
_KNOWN_DETAILS = frozenset(
    {
        "Unsupported evidence reference",
        "Hypothesis is invalid",
        "Experiment specification is invalid",
        "Incompatible hypothesis reference",
        "Manifest is invalid",
        "Specification hash does not match",
        "Evidence references do not match",
        "Method parameters do not match",
        "Invalid output path",
        "Artifact already exists",
        "Artifact exceeded the size limit",
        "Requested isolation is not available",
        "The host experiment worker requires a Windows job object and is not available on this platform",
        "Experiment retriever is not configured",
        "Callable retrievers are not accepted",
        "Retrieval index is unavailable",
        "Retrieval model is unavailable",
        "Experiment limit is invalid",
        "Experiment execution failed",
        "Experiment timed out",
        "Experiment cancelled",
        "Experiment did not score every query",
        "Run is not completed",
        "A manifest is not a completed run",
        "Query set does not match",
        "Dataset identity does not match",
        "Relevance labels do not match",
        "Relevance labels are empty",
        "Metric cutoff differs",
        "Retrieved ids are missing",
        "Retrieved ids are outside the indexed corpus",
        "Corpus metadata is invalid",
        "Corpus fingerprint does not match",
        "Corpus policy is invalid",
        "Labelled chunk is outside the indexed corpus",
        "Evaluation rejected the run",
        "Follow-up specification is invalid",
        "Critique input is invalid",
        "At most one follow-up is allowed",
        "The critique rejected the conclusion.",
    }
)
_LIMITATIONS = [
    "The runner is a supervised child process in a Windows job object. A timeout terminates that process and its child processes.",
    "The job object enforces an active-process limit, a 4 GiB commit cap, a 50 percent CPU hard cap, and kill-on-close. Network isolation, a separate user, and a filesystem jail are not enforced. Workspace checks reject traversal. The runner does not start a container. A reachable container engine does not enable those guarantees.",
    "Each run searches one shared corpus. The default policy is the full catalog for every registered mode. labelled_then_catalog_prefix remains an explicit 16-chunk alternative and is not the default. Dense and reranked modes load local model weights and do not download them.",
    "The registered split is development. held_out and generalization remain false.",
    "No statistical test is computed. statistical_significance stays null.",
    "Hypothesis, run, and critique records are written as JSON files. They are not stored in PostgreSQL.",
    "spec_sha256 identifies the specification. dataset_sha256 fingerprints the query ids and relevance labels passed to evaluation. corpus_sha256 fingerprints the indexed chunk ids and their text, sorted by chunk id. It identifies that corpus and does not prove a ranking. The specification hash does not detect a change to dataset file contents.",
    "A follow-up specification is a proposal. This workflow does not execute it.",
]
_ISOLATION = ISOLATION


class StageRecord(BaseModel):
    """One workflow stage. A manifest uses ``validated``, not a run status."""

    model_config = ConfigDict(extra="forbid")

    name: Literal[
        "hypothesis",
        "specification",
        "manifest",
        "run",
        "evaluation",
        "critique",
    ]
    status: str
    detail: str | None = None


class Provenance(BaseModel):
    """Identifiers recorded for this acceptance. Hashes are null before that stage."""

    model_config = ConfigDict(extra="forbid")

    evidence_references: list[str]
    spec_sha256: str | None = None
    manifest_spec_sha256: str | None = None
    dataset_id: str | None = None
    split: str | None = None
    dataset_sha256: str | None = None
    held_out: bool | None = None
    generalization: bool | None = None
    seed: int | None = None
    methods: dict[str, str] | None = None
    metrics: list[str] | None = None


class ObservedResults(BaseModel):
    """Measurements from the run and evaluator. Critique text is stored separately."""

    model_config = ConfigDict(extra="forbid")

    run_status: str | None = None
    retrieved_ids: dict[str, list[dict[str, Any]]] | None = None
    metrics: dict[str, Any] | None = None
    differences: dict[str, Any] | None = None
    statistical_significance: None = None


class Acceptance(BaseModel):
    """The acceptance record. ``production_ready`` and ``proven`` stay false."""

    model_config = ConfigDict(extra="forbid")

    acceptance_version: Literal["1"]
    acceptance_status: Literal[
        "accepted_with_caveats",
        "follow_up_proposed",
        "rejected",
        "failed",
    ]
    proven: Literal[False]
    production_ready: Literal[False]
    follow_up_executed: Literal[False]
    stages: list[StageRecord] = Field(min_length=6, max_length=6)
    provenance: Provenance
    observed_results: ObservedResults
    supplied_conclusion: str | None = None
    critique: Critique | None = None
    sandbox: dict[str, bool] | None = None
    limitations: list[str] = Field(min_length=1)
    manifest_path: str | None = None
    path: str

    @model_validator(mode="after")
    def _statuses_agree(self) -> "Acceptance":
        names = [stage.name for stage in self.stages]
        if names != list(_NAMES):
            raise ValueError("Acceptance artifact is invalid")
        for stage in self.stages:
            if stage.status not in _STAGE_STATUS[stage.name]:
                raise ValueError("Acceptance artifact is invalid")
        by_name = {stage.name: stage.status for stage in self.stages}
        if self.acceptance_status == "accepted_with_caveats":
            self._require_successful_prefix(by_name)
            if self.critique is None or self.critique.disposition != "accept_with_caveats":
                raise ValueError("Acceptance artifact is invalid")
            if self.critique.follow_up is not None:
                raise ValueError("Acceptance artifact is invalid")
        elif self.acceptance_status == "follow_up_proposed":
            self._require_successful_prefix(by_name)
            if (
                self.critique is None
                or self.critique.disposition != "propose_follow_up"
                or self.critique.follow_up is None
                or self.critique.follow_up.executable is not False
            ):
                raise ValueError("Acceptance artifact is invalid")
        elif self.acceptance_status == "rejected":
            self._require_successful_prefix(by_name)
            if by_name["critique"] != "rejected":
                raise ValueError("Acceptance artifact is invalid")
        if self.sandbox is not None and self.sandbox != _ISOLATION:
            raise ValueError("Acceptance artifact is invalid")
        return self

    @staticmethod
    def _require_successful_prefix(by_name: dict[str, str]) -> None:
        expected = {
            "hypothesis": "passed",
            "specification": "passed",
            "manifest": "validated",
            "run": "completed",
            "evaluation": "passed",
        }
        if any(by_name[name] != status for name, status in expected.items()):
            raise ValueError("Acceptance artifact is invalid")


def run_acceptance(
    hypothesis: Any,
    evidence: list[dict[str, Any]],
    *,
    workspace: Path,
    artifact_root: Path,
    dataset: list[dict[str, Any]],
    timeout_seconds: float = 30.0,
    require_os_isolation: bool = False,
    conclusion: str | None = None,
    follow_up: ExperimentSpec | dict[str, Any] | list[Any] | None = None,
    control: str = "run",
    delay_seconds: float = 0,
) -> dict[str, Any]:
    """Run the six stages and write ``acceptance.json``.

    ``follow_up`` is validated by the critic only. It is not passed back to
    the runner.
    """
    stages: list[dict[str, Any]] = []
    validated_hypothesis: Hypothesis | None = None
    spec: ExperimentSpec | None = None
    manifest: dict[str, Any] | None = None
    manifest_path: str | None = None
    run: dict[str, Any] | None = None
    report: dict[str, Any] | None = None
    critique: dict[str, Any] | None = None
    acceptance_status = "failed"
    supplied = conclusion if isinstance(conclusion, str) else None

    def mark(name: str, status: str, detail: str | None = None) -> None:
        stages.append({"name": name, "status": status, "detail": detail})

    def stop(after: str) -> dict[str, Any]:
        start = _NAMES.index(after) + 1
        for name in _NAMES[start:]:
            mark(name, "not_run", None)
        return _emit(
            stages,
            acceptance_status="failed",
            hypothesis=validated_hypothesis,
            spec=spec,
            manifest=manifest,
            manifest_path=manifest_path,
            run=run,
            report=report,
            critique=critique,
            supplied_conclusion=supplied,
            artifact_root=artifact_root,
        )

    try:
        validated_hypothesis = validate_hypothesis(hypothesis, evidence)
    except (ValidationError, TypeError, ValueError) as exc:
        mark("hypothesis", "failed", _detail(exc, "Hypothesis is invalid"))
        return stop("hypothesis")
    mark("hypothesis", "passed", None)

    try:
        spec = validate_experiment_spec(plan_experiment(validated_hypothesis), validated_hypothesis)
    except (ValidationError, TypeError, ValueError) as exc:
        mark("specification", "failed", _detail(exc, "Experiment specification is invalid"))
        return stop("specification")
    mark("specification", "passed", None)

    try:
        manifest = build_manifest(spec)
        validate_manifest(manifest, spec)
        if manifest["spec_sha256"] != spec_hash(spec):
            raise ValueError("Specification hash does not match")
        written = write_manifest(spec, artifact_root, generated_at=manifest["generated_at"])
        manifest_path = written["path"]
        if written["manifest"]["spec_sha256"] != manifest["spec_sha256"]:
            raise ValueError("Specification hash does not match")
    except (ValidationError, TypeError, ValueError) as exc:
        mark("manifest", "failed", _detail(exc, "Manifest is invalid"))
        return stop("manifest")
    mark("manifest", "validated", None)

    run = run_experiment(
        spec,
        workspace=workspace,
        dataset=dataset,
        timeout_seconds=timeout_seconds,
        require_os_isolation=require_os_isolation,
        control=control,
        delay_seconds=delay_seconds,
    )
    run_status = run.get("status") if isinstance(run, dict) else None
    if run_status not in _RUN_STATUSES:
        mark("run", "failed", "Experiment execution failed")
        return stop("run")
    if run_status != "completed":
        error = run.get("error")
        detail = error if isinstance(error, str) and error in _KNOWN_DETAILS else "Experiment execution failed"
        mark("run", run_status, detail)
        return stop("run")
    retrieved = run.get("retrieved_ids")
    if not _has_retrieved_ids(retrieved):
        mark("run", "incomplete", "Experiment did not score every query")
        return stop("run")
    mark("run", "completed", None)

    try:
        report = evaluate_run(run, dataset)
        if report.get("spec_sha256") != spec_hash(spec):
            raise ValueError("Specification hash does not match")
        if report.get("dataset_sha256") != dataset_fingerprint(dataset):
            raise ValueError("Dataset identity does not match")
        if report.get("dataset_id") != spec.dataset_id or report.get("split") != spec.split:
            raise ValueError("Dataset identity does not match")
        if report.get("held_out") is not False or report.get("generalization") is not False:
            raise ValueError("Evaluation rejected the run")
        if report.get("status") != "completed":
            raise ValueError("Run is not completed")
    except (ValidationError, TypeError, ValueError) as exc:
        mark("evaluation", "failed", _detail(exc, "Evaluation rejected the run"))
        return stop("evaluation")
    mark("evaluation", "passed", None)

    if conclusion is not None and not isinstance(conclusion, str):
        mark("critique", "failed", "Critique input is invalid")
        return _emit(
            stages,
            acceptance_status="failed",
            hypothesis=validated_hypothesis,
            spec=spec,
            manifest=manifest,
            manifest_path=manifest_path,
            run=run,
            report=report,
            critique=None,
            supplied_conclusion=None,
            artifact_root=artifact_root,
        )
    critiqued = dict(report)
    if supplied is not None:
        critiqued["conclusion"] = supplied
    try:
        critique = critique_report(critiqued, spec=spec, follow_up=follow_up)
    except (ValidationError, TypeError, ValueError) as exc:
        mark("critique", "failed", _detail(exc, "Critique input is invalid"))
        return _emit(
            stages,
            acceptance_status="failed",
            hypothesis=validated_hypothesis,
            spec=spec,
            manifest=manifest,
            manifest_path=manifest_path,
            run=run,
            report=report,
            critique=None,
            supplied_conclusion=supplied,
            artifact_root=artifact_root,
        )

    disposition = critique.get("disposition")
    proposal = critique.get("follow_up")
    if disposition == "reject_conclusion":
        mark("critique", "rejected", "The critique rejected the conclusion.")
        acceptance_status = "rejected"
    elif disposition == "propose_follow_up" and isinstance(proposal, dict) and proposal.get("executable") is False:
        mark("critique", "passed", None)
        acceptance_status = "follow_up_proposed"
    elif disposition == "accept_with_caveats" and proposal is None:
        mark("critique", "passed", None)
        acceptance_status = "accepted_with_caveats"
    else:
        mark("critique", "failed", "Critique input is invalid")
        critique = None
    return _emit(
        stages,
        acceptance_status=acceptance_status,
        hypothesis=validated_hypothesis,
        spec=spec,
        manifest=manifest,
        manifest_path=manifest_path,
        run=run,
        report=report,
        critique=critique,
        supplied_conclusion=supplied,
        artifact_root=artifact_root,
    )


def _emit(
    stages: list[dict[str, Any]],
    *,
    acceptance_status: str,
    hypothesis: Hypothesis | None,
    spec: ExperimentSpec | None,
    manifest: dict[str, Any] | None,
    manifest_path: str | None,
    run: dict[str, Any] | None,
    report: dict[str, Any] | None,
    critique: dict[str, Any] | None,
    supplied_conclusion: str | None,
    artifact_root: Path,
) -> dict[str, Any]:
    retrieved = None
    if isinstance(run, dict) and isinstance(run.get("retrieved_ids"), dict):
        retrieved = run["retrieved_ids"]
    payload = {
        "acceptance_version": "1",
        "acceptance_status": acceptance_status,
        "proven": False,
        "production_ready": False,
        "follow_up_executed": False,
        "stages": stages,
        "provenance": {
            "evidence_references": list(hypothesis.evidence_references) if hypothesis is not None else [],
            "spec_sha256": spec_hash(spec) if spec is not None else None,
            "manifest_spec_sha256": manifest.get("spec_sha256") if manifest is not None else None,
            "dataset_id": spec.dataset_id if spec is not None else None,
            "split": spec.split if spec is not None else None,
            "dataset_sha256": report.get("dataset_sha256") if report is not None else None,
            "held_out": False if spec is not None else None,
            "generalization": False if spec is not None else None,
            "seed": spec.seed if spec is not None else None,
            "methods": (
                {"baseline": spec.baseline.name, "candidate": spec.candidate.name}
                if spec is not None
                else None
            ),
            "metrics": list(spec.metrics) if spec is not None else None,
        },
        "observed_results": {
            "run_status": run.get("status") if isinstance(run, dict) else None,
            "retrieved_ids": retrieved,
            "metrics": report.get("metrics") if report is not None else None,
            "differences": report.get("differences") if report is not None else None,
            "statistical_significance": None,
        },
        "supplied_conclusion": supplied_conclusion,
        "critique": critique,
        "sandbox": run.get("isolation") if isinstance(run, dict) else None,
        "limitations": list(_LIMITATIONS),
        "manifest_path": manifest_path,
        "path": "",
    }
    try:
        destination = _acceptance_path(artifact_root)
    except (TypeError, ValueError, OSError) as exc:
        raise ValueError(_detail(exc, "Invalid output path")) from None
    payload["path"] = str(destination)
    try:
        record = Acceptance.model_validate(payload)
    except ValidationError:
        raise ValueError("Acceptance artifact is invalid") from None
    encoded = json.dumps(record.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    raw = encoded.encode("utf-8")
    if len(raw) > _MAX_BYTES:
        raise ValueError("Artifact exceeded the size limit")
    temporary = contained_output(destination.parent, ".acceptance.json.tmp")
    temporary.write_text(encoded, encoding="utf-8")
    os.replace(temporary, destination)
    return record.model_dump(mode="json")


def _acceptance_path(artifact_root: Path) -> Path:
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
        raise ValueError("Artifact already exists") from None
    if run_dir.is_symlink() or not run_dir.resolve().is_relative_to(root):
        raise ValueError("Invalid output path")
    return contained_output(run_dir, "acceptance.json")


def _has_retrieved_ids(retrieved: Any) -> bool:
    if not isinstance(retrieved, dict):
        return False
    for role in ("baseline", "candidate"):
        rows = retrieved.get(role)
        if not isinstance(rows, list) or not rows:
            return False
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("chunk_ids"), list):
                return False
            if not isinstance(row.get("query_id"), str):
                return False
    return True


def _detail(exc: BaseException, fallback: str) -> str:
    message = exc.args[0] if exc.args and isinstance(exc.args[0], str) else ""
    if message in _KNOWN_DETAILS:
        return message
    return fallback
