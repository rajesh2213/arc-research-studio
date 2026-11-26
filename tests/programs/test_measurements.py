"""E3.1 — structured measurements, units, observations, evaluation, M8."""

from __future__ import annotations

from decimal import Decimal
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
from programs.measurements import (
    CONVERSION_RULE_VERSION,
    aggregate_observations,
    convert_unit,
    evaluate_structured_criterion,
    parse_decimal,
    validate_observation_value,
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
        title="E31",
        objective="Measurements",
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
        "architect": architect,
        "workstreams": workstreams,
        "hypotheses": hypotheses,
        "shared": shared,
        "experiments": experiments,
        "evaluations": evaluations,
        "synthesis": synthesis,
    }


def _hyp(ctx: dict) -> dict[str, Any]:
    return ctx["hypotheses"].create_hypothesis(
        ctx["program_id"],
        statement="Latency stays under budget",
        rationale="SLO",
        assumptions=["stable load"],
        success_criteria=["p95 < 100 ms"],
        failure_criteria=["p95 >= 100 ms"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )


def _base_design(**extra: Any) -> dict[str, Any]:
    body = {
        "independent_variables": ["load"],
        "dependent_variables": ["latency_ms"],
        "procedure": "Measure p95 latency under load.",
        "measurement_methods": ["runtime timer"],
        "success_criteria": ["p95 under budget"],
        "failure_criteria": ["p95 over budget"],
    }
    body.update(extra)
    return body


def _measurement_design(mdef_id: str = "mdef-latency00000001") -> dict[str, Any]:
    return _base_design(
        measurement_definitions=[
            {
                "measurement_definition_id": mdef_id,
                "name": "p95_latency",
                "description": "p95 end-to-end latency",
                "data_type": "decimal",
                "unit": "ms",
                "range_min": "0",
                "range_max": "60000",
                "aggregation": "mean",
                "required": True,
            }
        ],
        structured_criteria=[
            {
                "criterion_id": "sc-latency-gt",
                "kind": "success",
                "measurement_definition_id": mdef_id,
                "operator": "lt",
                "threshold": "100",
                "unit": "ms",
                "aggregation": "mean",
            }
        ],
    )


def _attempt(ctx: dict, *, status: str = "completed", measurements: list | None = None) -> dict:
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
    meta = {"measurements": measurements} if measurements is not None else None
    if status == "completed":
        ctx["attempts"].transition(
            attempt["attempt_id"],
            "completed",
            program_id=ctx["program_id"],
            output_refs=[{"kind": "run_report", "ref": "report://local"}],
            metadata_patch=meta,
        )
    elif status == "failed":
        ctx["attempts"].transition(
            attempt["attempt_id"],
            "failed",
            program_id=ctx["program_id"],
            metadata_patch=meta,
        )
    return ctx["attempts"].get_attempt(attempt["attempt_id"], program_id=ctx["program_id"])


def _seed(ctx: dict, design: dict | None = None) -> dict[str, Any]:
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Latency probe",
        research_question="Is p95 under 100ms?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    design_body = design or _measurement_design()
    design_body = dict(design_body)
    design_body["hypothesis_version_ids"] = [hyp["head_version_id"]]
    created = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=design_body,
    )
    return {
        "hyp": hyp,
        "experiment": exp,
        "design": created["design"],
        "mdef_id": created["design"]["measurement_definitions"][0]["measurement_definition_id"],
    }


                                                                                   


def test_unit_conversion_ms_to_s_preserves_original() -> None:
    conv = convert_unit(Decimal("1500"), from_unit="ms", to_unit="s")
    assert conv["normalized_value"] == "1.5"
    assert conv["normalized_unit"] == "s"
    assert conv["original_value"] == "1500"
    assert conv["original_unit"] == "ms"
    assert conv["conversion_rule_version"] == CONVERSION_RULE_VERSION


def test_reject_incompatible_dimension() -> None:
    with pytest.raises(ProgramError) as exc:
        convert_unit(Decimal("1"), from_unit="ms", to_unit="Hz")
    assert exc.value.code == "incompatible_dimension"


def test_reject_nan_and_infinity() -> None:
    with pytest.raises(ProgramError) as exc:
        parse_decimal(float("nan"))
    assert exc.value.code == "non_finite_number"
    with pytest.raises(ProgramError) as exc2:
        parse_decimal(float("inf"))
    assert exc2.value.code == "non_finite_number"
    with pytest.raises(ProgramError) as exc3:
        parse_decimal("-inf")
    assert exc3.value.code == "non_finite_number"


def test_reject_boolean_coercion() -> None:
    with pytest.raises(ProgramError) as exc:
        parse_decimal(True)
    assert exc.value.code == "invalid_numeric_value"


def test_temperature_conversion_deterministic() -> None:
    a = convert_unit(Decimal("100"), from_unit="°C", to_unit="°F")
    b = convert_unit(Decimal("100"), from_unit="°C", to_unit="°F")
    assert a == b
    assert a["normalized_value"] == "212"


                                                                                   


def test_design_version_immutable_with_measurement_defs(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    old = seeded["design"]
    assert old["measurement_definitions"]
    assert old["structured_criteria"]
    revised = ctx["experiments"].create_design_version(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design=_base_design(
            measurement_definitions=[
                {
                    "measurement_definition_id": "mdef-latency00000002",
                    "name": "p99",
                    "data_type": "integer",
                    "unit": "ms",
                }
            ]
        ),
    )
    hist = ctx["experiments"].get_design_version(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        old["design_version_id"],
    )
    assert hist["content_hash"] == old["content_hash"]
    assert hist["measurement_definitions"][0]["measurement_definition_id"] == seeded["mdef_id"]
    assert revised["design"]["design_version_id"] != old["design_version_id"]


def test_reject_unknown_data_type(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Bad type",
        research_question="?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].create_design_version(
            ctx["program_id"],
            exp["experiment_id"],
            design=_base_design(
                measurement_definitions=[
                    {
                        "measurement_definition_id": "mdef-badtype0000001",
                        "name": "x",
                        "data_type": "tensor",
                        "unit": "ms",
                    }
                ]
            ),
        )
    assert exc.value.code in {"unsupported_data_type", "invalid_measurement_definition"}


def test_reject_negative_tolerance(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Bad tol",
        research_question="?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    with pytest.raises(ProgramError):
        ctx["experiments"].create_design_version(
            ctx["program_id"],
            exp["experiment_id"],
            design=_base_design(
                measurement_definitions=[
                    {
                        "measurement_definition_id": "mdef-tol00000000001",
                        "name": "x",
                        "data_type": "decimal",
                        "unit": "ms",
                    }
                ],
                structured_criteria=[
                    {
                        "kind": "success",
                        "measurement_definition_id": "mdef-tol00000000001",
                        "operator": "eq",
                        "threshold": "10",
                        "unit": "ms",
                        "tolerance": "-1",
                    }
                ],
            ),
        )


def test_textual_only_design_still_works(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Textual",
        research_question="?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=_base_design(),
    )
    assert design["design"]["measurement_definitions"] == []
    assert design["design"]["structured_criteria"] == []


                                                                                   


def test_record_operator_observation_and_idempotent_retry(tmp_path: Path) -> None:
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
    first = ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="85.5",
        unit="ms",
        sample_index=0,
        actor="operator.alice",
        idempotency_key="obs-key-1",
    )
    second = ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="85.5",
        unit="ms",
        sample_index=0,
        actor="operator.alice",
        idempotency_key="obs-key-1",
    )
    assert first["observation_id"] == second["observation_id"]
    assert first["source_type"] == "operator_observation"
    assert first["actor"] == "operator.alice"
    assert first["validation_status"] == "valid"


def test_distinct_samples_same_value_remain_distinct(tmp_path: Path) -> None:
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
    a = ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="40",
        unit="ms",
        sample_index=0,
    )
    b = ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="40",
        unit="ms",
        sample_index=1,
    )
    assert a["observation_id"] != b["observation_id"]


def test_reject_running_attempt_observation(tmp_path: Path) -> None:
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
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].record_observation(
            ctx["program_id"],
            seeded["experiment"]["experiment_id"],
            measurement_definition_id=seeded["mdef_id"],
            design_version_id=seeded["design"]["design_version_id"],
            execution_link_id=link["execution_link_id"],
            raw_value="10",
            unit="ms",
        )
    assert exc.value.code == "ineligible_attempt_state"


def test_reject_client_runtime_source_claim(tmp_path: Path) -> None:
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
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].record_observation(
            ctx["program_id"],
            seeded["experiment"]["experiment_id"],
            measurement_definition_id=seeded["mdef_id"],
            design_version_id=seeded["design"]["design_version_id"],
            execution_link_id=link["execution_link_id"],
            raw_value="10",
            unit="ms",
            source_type="attempt_runtime",
        )
    assert exc.value.code == "invalid_source_provenance"


def test_extract_attempt_measurements(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    att = _attempt(
        ctx,
        measurements=[
            {
                "measurement_definition_id": seeded["mdef_id"],
                "value": "90",
                "unit": "ms",
                "sample_index": 0,
            }
        ],
    )
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    extracted = ctx["experiments"].extract_attempt_measurements(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert extracted["count"] == 1
    assert extracted["observations"][0]["source_type"] == "attempt_runtime"
    again = ctx["experiments"].extract_attempt_measurements(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert again["observations"][0]["observation_id"] == extracted["observations"][0][
        "observation_id"
    ]


def test_lab_session_not_fabricated(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    sess_id = "sess-ref-only-1"
    sess_dir = ctx["programs"].workspace_root / ".arc" / "lab_sessions"
    sess_dir.mkdir(parents=True, exist_ok=True)
    (sess_dir / f"{sess_id}.json").write_text("{}", encoding="utf-8")
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="lab_session",
        execution_id=sess_id,
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].record_observation(
            ctx["program_id"],
            seeded["experiment"]["experiment_id"],
            measurement_definition_id=seeded["mdef_id"],
            design_version_id=seeded["design"]["design_version_id"],
            execution_link_id=link["execution_link_id"],
            raw_value="10",
            unit="ms",
        )
    assert exc.value.code == "unsupported_execution_source"


                                                                                   


def test_structured_criterion_gt_lt_and_unit_normalization(tmp_path: Path) -> None:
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
                                        
    ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="0.08",
        unit="s",
    )
    result = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="eval-struct-1",
    )
    structured = [
        r
        for r in result["version"]["criterion_results"]
        if r.get("method") == "deterministic_structured_comparison"
    ]
    assert structured
    assert structured[0]["structured_result"] == "passed"
    assert structured[0]["result"] == "supports_success_criteria"
    assert structured[0]["observation_ids"]
    assert result["version"]["outcome"] == "supports_success_criteria"
    assert result["version"]["verified"] is False


def test_missing_observation_is_insufficient_data(tmp_path: Path) -> None:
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
    result = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    structured = [
        r
        for r in result["version"]["criterion_results"]
        if r.get("method") == "deterministic_structured_comparison"
    ]
    assert structured[0]["structured_result"] == "insufficient_data"
    assert result["version"]["outcome"] == "insufficient_data"


def test_unit_mismatch_not_pass(tmp_path: Path) -> None:
    definition = {
        "measurement_definition_id": "mdef-x",
        "data_type": "decimal",
        "unit": "ms",
        "aggregation": "none",
    }
    criterion = {
        "criterion_id": "c1",
        "kind": "success",
        "measurement_definition_id": "mdef-x",
        "operator": "lt",
        "threshold": "100",
        "unit": "Hz",
        "aggregation": "none",
    }
    obs = [
        {
            "observation_id": "mobs-1",
            "measurement_definition_id": "mdef-x",
            "normalized_value": "50",
            "normalized_unit": "ms",
            "validation_status": "valid",
        }
    ]
    result = evaluate_structured_criterion(criterion, definition, obs)
    assert result["result"] == "unit_mismatch"


def test_out_of_range_preserved(tmp_path: Path) -> None:
    definition = {
        "measurement_definition_id": "mdef-x",
        "data_type": "decimal",
        "unit": "ms",
        "range_min": "0",
        "range_max": "100",
    }
    validated = validate_observation_value(definition, raw_value="250", unit="ms")
    assert validated["validation_status"] == "out_of_range"
    assert validated["normalized_value"] is not None


def test_descriptive_statistics(tmp_path: Path) -> None:
    definition = {
        "measurement_definition_id": "mdef-x",
        "data_type": "decimal",
        "unit": "ms",
    }
    obs = [
        {
            "observation_id": f"mobs-{i}",
            "measurement_definition_id": "mdef-x",
            "normalized_value": str(v),
            "normalized_unit": "ms",
            "validation_status": "valid",
        }
        for i, v in enumerate([10, 20, 30, 40])
    ]
    summary = aggregate_observations(obs, aggregation="mean", definition=definition)
    assert summary["result"] == "ok"
    assert summary["mean"] == "25"
    assert summary["min"] == "10"
    assert summary["max"] == "40"
    assert summary["sample_count"] == 4
    assert summary["variance"] is not None
    assert summary["stdev"] is not None


def test_new_observation_changes_evaluation_fingerprint(tmp_path: Path) -> None:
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
    first = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="fp-1",
    )
    ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="50",
        unit="ms",
    )
    second = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="fp-2",
    )
    assert first["version"]["input_fingerprint"] != second["version"]["input_fingerprint"]
    assert first["evaluation"]["evaluation_id"] != second["evaluation"]["evaluation_id"]


def test_replication_matching_values_do_not_prove_independence(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed(ctx)
    links = []
    for i in range(2):
        att = _attempt(
            ctx,
            measurements=[
                {
                    "measurement_definition_id": seeded["mdef_id"],
                    "value": "80",
                    "unit": "ms",
                    "sample_index": 0,
                }
            ],
        )
        link = ctx["experiments"].link_execution(
            ctx["program_id"],
            seeded["experiment"]["experiment_id"],
            design_version_id=seeded["design"]["design_version_id"],
            execution_kind="attempt",
            execution_id=att["attempt_id"],
            idempotency_key=f"link-{i}",
        )
        ctx["experiments"].extract_attempt_measurements(
            ctx["program_id"],
            seeded["experiment"]["experiment_id"],
            execution_link_id=link["execution_link_id"],
        )
        links.append(link["execution_link_id"])
    result = ctx["evaluations"].compare_executions(
        ctx["program_id"],
        execution_link_ids=links,
        idempotency_key="repl-1",
    )
    replication = result["version"]["replication"]
    assert replication["classification"] == "replication_candidate"
    assert replication.get("independence") == "independence_unestablished"
    assert replication["measurement_compatibility"]["status"] == "compatible"


def test_m8_manifest_includes_measurement_evaluations(tmp_path: Path) -> None:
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
    ctx["experiments"].record_observation(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        measurement_definition_id=seeded["mdef_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
        raw_value="70",
        unit="ms",
    )
    evaluation = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="m8-eval",
    )
    rows = ctx["evaluations"].list_for_synthesis_manifest(
        ctx["program_id"],
        experiment_ids=[seeded["experiment"]["experiment_id"]],
    )
    assert rows
    assert rows[0]["evaluation_version_id"] == evaluation["version"]["evaluation_version_id"]
    assert rows[0]["measurement_observation_ids"]
    assert rows[0]["measurement_criterion_results"]
                                                             
    before = ctx["evidence"].list_evidence(ctx["program_id"])
    assert len(before) == 0


def test_boolean_and_category_criteria() -> None:
    bool_def = {
        "measurement_definition_id": "mdef-bool",
        "data_type": "boolean",
        "aggregation": "none",
    }
    bool_crit = {
        "criterion_id": "c-bool",
        "kind": "success",
        "measurement_definition_id": "mdef-bool",
        "operator": "bool_eq",
        "threshold": True,
        "aggregation": "none",
    }
    bool_obs = [
        {
            "observation_id": "mobs-b",
            "measurement_definition_id": "mdef-bool",
            "normalized_value": True,
            "validation_status": "valid",
        }
    ]
    assert evaluate_structured_criterion(bool_crit, bool_def, bool_obs)["result"] == "passed"

    cat_def = {
        "measurement_definition_id": "mdef-cat",
        "data_type": "category",
        "categories": ["pass", "fail"],
        "aggregation": "none",
    }
    cat_crit = {
        "criterion_id": "c-cat",
        "kind": "success",
        "measurement_definition_id": "mdef-cat",
        "operator": "eq",
        "threshold": "pass",
        "aggregation": "none",
    }
    cat_obs = [
        {
            "observation_id": "mobs-c",
            "measurement_definition_id": "mdef-cat",
            "normalized_value": "pass",
            "validation_status": "valid",
        }
    ]
    assert evaluate_structured_criterion(cat_crit, cat_def, cat_obs)["result"] == "passed"
