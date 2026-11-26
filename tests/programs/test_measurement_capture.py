"""E3.2 — authoritative runtime measurement capture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evaluations import EvaluationStore
from programs.evidence import EvidenceStore
from programs.experiments import ExperimentStore
from programs.hypotheses import HypothesisStore
from programs.measurement_capture import (
    CONTRACT_VERSION,
    MeasurementCaptureService,
    list_measurement_capture_capabilities,
)
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError, ProgramStore
from programs.synthesis import SynthesisStore
from programs.workstreams import WorkstreamStore


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="E32",
        objective="Capture",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = prog["program_id"]
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(programs, workspace="ws", seats=seats, attempts=attempts)
    workstreams = WorkstreamStore(programs, architect=architect, attempts=attempts)
    architect.bind_workstreams(workstreams)
    hypotheses = HypothesisStore(programs)
    shared = SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
    )
    experiments = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )
    evaluations = EvaluationStore(
        programs,
        experiments=experiments,
        hypotheses=hypotheses,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )
    capture = MeasurementCaptureService(
        programs, experiments=experiments, evaluations=evaluations
    )
    synthesis = SynthesisStore(
        programs,
        workstreams=workstreams,
        hypotheses=hypotheses,
        experiments=experiments,
        evidence=evidence,
        shared_evidence=shared,
        claims=claims,
        evaluations=evaluations,
        provider=None,
    )
    return {
        "programs": programs,
        "program_id": program_id,
        "claims": claims,
        "evidence": evidence,
        "attempts": attempts,
        "seats": seats,
        "experiments": experiments,
        "evaluations": evaluations,
        "capture": capture,
        "synthesis": synthesis,
        "hypotheses": hypotheses,
    }


def _hyp(ctx: dict) -> dict[str, Any]:
    return ctx["hypotheses"].create_hypothesis(
        ctx["program_id"],
        statement="Absorbance stays below threshold",
        rationale="assay",
        assumptions=["stable"],
        success_criteria=["absorbance < 1.0"],
        failure_criteria=["absorbance >= 1.0"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )


def _design(mdef_id: str = "mdef-abs000000000001") -> dict[str, Any]:
    return {
        "independent_variables": ["concentration"],
        "dependent_variables": ["absorbance"],
        "procedure": "Read plate absorbance.",
        "measurement_methods": ["plate reader"],
        "success_criteria": ["absorbance under threshold"],
        "failure_criteria": ["absorbance over threshold"],
        "measurement_definitions": [
            {
                "measurement_definition_id": mdef_id,
                "name": "absorbance",
                "data_type": "decimal",
                "unit": "1",
                "range_min": "0",
                "range_max": "4",
                "aggregation": "none",
            }
        ],
        "structured_criteria": [
            {
                "criterion_id": "sc-abs",
                "kind": "success",
                "measurement_definition_id": mdef_id,
                "operator": "lt",
                "threshold": "1.0",
                "unit": "1",
                "aggregation": "none",
            }
        ],
    }


def _attempt(ctx: dict, *, status: str = "completed", metadata: dict | None = None) -> dict:
    seat = ctx["seats"].create_seat(
        ctx["program_id"],
        role="researcher",
        title="Investigator",
        mandate="Run a bounded research attempt for the experiment.",
    )
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Run",
        description="Execute task",
        instructions="Do the work",
        status="ready",
        seat_id=seat["seat_id"],
    )
    attempt = ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])
    ctx["attempts"].transition(attempt["attempt_id"], "starting", program_id=ctx["program_id"])
    if status == "queued":
        return ctx["attempts"].get_attempt(attempt["attempt_id"], program_id=ctx["program_id"])
    ctx["attempts"].transition(attempt["attempt_id"], "running", program_id=ctx["program_id"])
    if status == "running":
        return ctx["attempts"].get_attempt(attempt["attempt_id"], program_id=ctx["program_id"])
    if status == "completed":
        ctx["attempts"].transition(
            attempt["attempt_id"],
            "completed",
            program_id=ctx["program_id"],
            output_refs=[{"kind": "run_report", "ref": "report://local"}],
            metadata_patch=metadata,
        )
    return ctx["attempts"].get_attempt(attempt["attempt_id"], program_id=ctx["program_id"])


def _seed(ctx: dict) -> dict[str, Any]:
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Assay",
        research_question="Is absorbance under 1.0?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    body = _design()
    body["hypothesis_version_ids"] = [hyp["head_version_id"]]
    created = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=body
    )
    return {
        "hyp": hyp,
        "experiment": exp,
        "design": created["design"],
        "mdef_id": created["design"]["measurement_definitions"][0]["measurement_definition_id"],
    }


def _envelope(ctx, seeded, attempt_id: str, observations: list[dict]) -> dict:
    return {
        "schema_version": CONTRACT_VERSION,
        "program_id": ctx["program_id"],
        "experiment_id": seeded["experiment"]["experiment_id"],
        "design_version_id": seeded["design"]["design_version_id"],
        "attempt_id": attempt_id,
        "producer_id": "test.runtime_tool",
        "producer_kind": "runtime_tool",
        "collector": "test.harness",
        "observations": observations,
    }


def test_capabilities_lists_supported_and_unsupported() -> None:
    caps = list_measurement_capture_capabilities()
    assert caps["contract_version"] == CONTRACT_VERSION
    ids = {p["producer_id"] for p in caps["producers"]}
    assert "attempt_metadata.runtime_measurement_output" in ids
    assert "providers.llm / research_graph" in ids
    assert "instruments.mock_plate_reader" in ids


def _complete_with_envelope(ctx, seeded, observations) -> tuple[str, dict]:
    seat = ctx["seats"].create_seat(
        ctx["program_id"],
        role="researcher",
        title="Investigator",
        mandate="Run a bounded research attempt for the experiment.",
    )
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Run",
        description="Execute task",
        instructions="Do the work",
        status="ready",
        seat_id=seat["seat_id"],
    )
    attempt = ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])
    aid = attempt["attempt_id"]
    ctx["attempts"].transition(aid, "starting", program_id=ctx["program_id"])
    ctx["attempts"].transition(aid, "running", program_id=ctx["program_id"])
    ctx["attempts"].transition(
        aid,
        "completed",
        program_id=ctx["program_id"],
        output_refs=[{"kind": "run_report", "ref": "report://local"}],
        metadata_patch={
            "runtime_measurement_output": _envelope(ctx, seeded, aid, observations)
        },
    )
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=aid,
    )
    return aid, link


def test_valid_runtime_envelope_captured(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.42",
                "unit": "1",
                "sample_id": "well:A1",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="cap-1",
        evaluate=True,
    )
    assert result["capture_outcome"] == "complete"
    assert result["accepted_count"] == 1
    assert result["observation_ids"][0].startswith("mobs-")
    assert result["scientifically_successful"] is None
    assert result["verified"] is False
    assert result["evaluation_version_id"]
    obs = ctx["experiments"].get_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        result["observation_ids"][0],
    )
    assert obs["source_type"] == "attempt_runtime"
    assert obs["original_value"] == "0.42"
    assert obs["original_unit"] == "1"


def test_idempotent_capture_no_duplicate(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.5",
                "unit": "1",
                "sample_id": "well:A1",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    first = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="idem-cap",
    )
    second = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="idem-cap",
    )
    assert first["capture_operation_id"] == second["capture_operation_id"]
    listed = ctx["experiments"].list_observations(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert listed["count"] == 1


def test_distinct_samples_equal_values(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.5",
                "unit": "1",
                "sample_id": "well:A1",
                "sample_index": 0,
                "producer_kind": "runtime_tool",
            },
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.5",
                "unit": "1",
                "sample_id": "well:A2",
                "sample_index": 1,
                "producer_kind": "runtime_tool",
            },
        ],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["accepted_count"] == 2
    assert len(set(result["observation_ids"])) == 2


def test_model_generated_rejected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.9",
                "unit": "1",
                "sample_id": "llm-claim-1",
                "producer_kind": "model_generated",
            }
        ],
    )
                                                                       
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] in {"invalid_output", "partial"}
    assert result["accepted_count"] == 0
    assert result["rejected_count"] >= 1


def test_model_envelope_rejected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    seat = ctx["seats"].create_seat(
        ctx["program_id"],
        role="researcher",
        title="Investigator",
        mandate="Run a bounded research attempt for the experiment.",
    )
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Run",
        description="Execute task",
        instructions="Do the work",
        status="ready",
        seat_id=seat["seat_id"],
    )
    attempt = ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])
    aid = attempt["attempt_id"]
    ctx["attempts"].transition(aid, "starting", program_id=ctx["program_id"])
    ctx["attempts"].transition(aid, "running", program_id=ctx["program_id"])
    env = _envelope(
        ctx,
        seeded,
        aid,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.1",
                "unit": "1",
                "sample_id": "x",
                "producer_kind": "llm",
            }
        ],
    )
    env["producer_kind"] = "llm"
    ctx["attempts"].transition(
        aid,
        "completed",
        program_id=ctx["program_id"],
        output_refs=[{"kind": "run_report", "ref": "report://local"}],
        metadata_patch={"runtime_measurement_output": env},
    )
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=aid,
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] == "invalid_output"
    assert result["accepted_count"] == 0


def test_missing_output_unavailable(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    att = _attempt(ctx)
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] == "measurement_unavailable"
    assert result["accepted_count"] == 0
    listed = ctx["experiments"].list_observations(
        ctx["program_id"], seeded["experiment"]["experiment_id"]
    )
    assert listed["count"] == 0


def test_structured_evidence_not_captured_as_measurement(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    att = _attempt(
        ctx,
        metadata={
            "structured_evidence": [
                {"kind": "quote", "text": "absorbance was 0.42", "evidence_id": "evid-x"}
            ]
        },
    )
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] == "producer_unsupported"
    assert result["accepted_count"] == 0


def test_unmarked_legacy_measurements_not_auto_promoted(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    att = _attempt(
        ctx,
        metadata={
            "measurements": [
                {
                    "measurement_definition_id": seeded["mdef_id"],
                    "value": "0.3",
                    "unit": "1",
                    "sample_index": 0,
                }
            ]
        },
    )
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["accepted_count"] == 0
    assert result["capture_outcome"] in {"invalid_output", "unresolved_provenance"}


def test_reject_unknown_definition(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": "mdef-doesnotexist0001",
                "value": "0.2",
                "unit": "1",
                "sample_id": "well:B1",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["accepted_count"] == 0
    assert any(r.get("code") == "unknown_measurement_definition" for r in result["rejected"])


def test_reject_design_mismatch(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    seat = ctx["seats"].create_seat(
        ctx["program_id"],
        role="researcher",
        title="Investigator",
        mandate="Run a bounded research attempt for the experiment.",
    )
    task = ctx["programs"].create_task(
        ctx["program_id"],
        title="Run",
        description="Execute task",
        instructions="Do the work",
        status="ready",
        seat_id=seat["seat_id"],
    )
    attempt = ctx["attempts"].create_attempt(ctx["program_id"], task["task_id"])
    aid = attempt["attempt_id"]
    ctx["attempts"].transition(aid, "starting", program_id=ctx["program_id"])
    ctx["attempts"].transition(aid, "running", program_id=ctx["program_id"])
    env = _envelope(
        ctx,
        seeded,
        aid,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.2",
                "unit": "1",
                "sample_id": "well:C1",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    env["design_version_id"] = "exdv-mismatch0000001"
    ctx["attempts"].transition(
        aid,
        "completed",
        program_id=ctx["program_id"],
        output_refs=[{"kind": "run_report", "ref": "report://local"}],
        metadata_patch={"runtime_measurement_output": env},
    )
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=aid,
    )
    with pytest.raises(ProgramError) as exc:
        ctx["capture"].capture_execution(
            ctx["program_id"],
            seeded["experiment"]["experiment_id"],
            execution_link_id=link["execution_link_id"],
        )
    assert exc.value.code == "measurement_provenance_mismatch"


def test_running_attempt_ineligible(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    att = _attempt(ctx, status="running")
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] == "ineligible_execution"


def test_partial_mixed_valid_and_malformed(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.2",
                "unit": "1",
                "sample_id": "well:ok",
                "sample_index": 0,
                "producer_kind": "runtime_tool",
            },
            "not-an-object",
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.3",
                "unit": "1",
                                         
                "producer_kind": "runtime_tool",
            },
        ],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] == "partial"
    assert result["accepted_count"] == 1
    assert result["rejected_count"] >= 1


def test_duplicate_sample_ids_detected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.2",
                "unit": "1",
                "sample_id": "well:dup",
                "sample_index": 0,
                "producer_kind": "runtime_tool",
            },
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.3",
                "unit": "1",
                "sample_id": "well:dup",
                "sample_index": 1,
                "producer_kind": "runtime_tool",
            },
        ],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["accepted_count"] == 1
    assert any(r.get("code") == "duplicate_sample_id" for r in result["rejected"])


def test_retry_without_rerunning_attempt(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    aid, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.44",
                "unit": "1",
                "sample_id": "well:A1",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    first = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="retry-a",
    )
    again = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="retry-b",
    )
    assert first["observation_ids"] == again["observation_ids"]
    att = ctx["attempts"].get_attempt(aid, program_id=ctx["program_id"])
    assert att["status"] == "completed"


def test_evaluation_and_m8_fingerprint(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "0.25",
                "unit": "1",
                "sample_id": "well:A1",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    before = ctx["evaluations"].list_for_synthesis_manifest(
        ctx["program_id"], experiment_ids=[seeded["experiment"]["experiment_id"]]
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        evaluate=True,
        idempotency_key="eval-cap",
    )
    assert result["evaluation_fingerprint"]
    after = ctx["evaluations"].list_for_synthesis_manifest(
        ctx["program_id"], experiment_ids=[seeded["experiment"]["experiment_id"]]
    )
    assert len(after) >= len(before)
    assert any(r.get("measurement_observation_ids") for r in after)
    currency = ctx["capture"].evaluation_currency(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert currency["current"] is True
                                         
    assert len(ctx["evidence"].list_evidence(ctx["program_id"])) == 0


def test_operator_observation_remains_distinct(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    att = _attempt(ctx)
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    op = ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="0.11",
        unit="1",
        source_type="operator_observation",
        actor="operator.bob",
        source_artifact_ref="operator:manual:1",
    )
    assert op["source_type"] == "operator_observation"
    assert op["actor"] == "operator.bob"
                                                                    
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["capture_outcome"] == "measurement_unavailable"
    listed = ctx["experiments"].list_observations(
        ctx["program_id"], seeded["experiment"]["experiment_id"]
    )
    assert listed["count"] == 1
    assert listed["observations"][0]["source_type"] == "operator_observation"


def test_nan_rejected_in_capture(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    _, link = _complete_with_envelope(
        ctx,
        seeded,
        [
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "nan",
                "unit": "1",
                "sample_id": "well:bad",
                "producer_kind": "runtime_tool",
            }
        ],
    )
    result = ctx["capture"].capture_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["accepted_count"] == 0
    assert result["rejected_count"] >= 1
