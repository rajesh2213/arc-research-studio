"""E3 — research evaluation, replication, M8 integration, verification boundary."""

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
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError, ProgramStore
from programs.synthesis import SynthesisStore, fingerprint_payload
from programs.workstreams import WorkstreamStore, deterministic_workstream_id
from programs.json_io import atomic_write_json


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="E3",
        objective="Evaluation",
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
        "root": root,
    }


def _hyp(ctx: dict, statement: str = "Noise is adversarial") -> dict[str, Any]:
    return ctx["hypotheses"].create_hypothesis(
        ctx["program_id"],
        statement=statement,
        rationale=f"Why {statement}",
        assumptions=["stable"],
        success_criteria=["recall improves >= 2pp"],
        failure_criteria=["recall flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )


def _design(**extra: Any) -> dict[str, Any]:
    body = {
        "independent_variables": ["noise_rate"],
        "dependent_variables": ["recall@10"],
        "procedure": "Vary noise; measure recall.",
        "measurement_methods": ["holdout eval"],
        "success_criteria": ["recall improves >= 2pp"],
        "failure_criteria": ["recall flat"],
    }
    body.update(extra)
    return body


def _attempt(ctx: dict, *, status: str = "completed") -> dict[str, Any]:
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
        )
    elif status == "failed":
        ctx["attempts"].transition(attempt["attempt_id"], "failed", program_id=ctx["program_id"])
    return ctx["attempts"].get_attempt(attempt["attempt_id"], program_id=ctx["program_id"])


def _seed_experiment(ctx: dict) -> dict[str, Any]:
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Noise probe",
        research_question="Does noise-aware reranking help?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=_design(hypothesis_version_ids=[hyp["head_version_id"]]),
    )
    return {
        "hyp": hyp,
        "experiment": exp,
        "design": design["design"],
    }


def test_evaluate_completed_attempt_insufficient_without_observations(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
    att = _attempt(ctx, status="completed")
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
        idempotency_key="eval-1",
    )
    version = result["version"]
    assert version["evaluation_version_id"].startswith("evalv-")
    assert version["operational_status"] == "completed"
    assert version["outcome"] == "insufficient_data"
    assert version["verified"] is False
    assert result["evaluation"]["subject"]["design_version_id"] == seeded["design"][
        "design_version_id"
    ]


def test_completion_does_not_imply_scientific_success(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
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
    assert result["version"]["outcome"] != "supports_success_criteria"
    assert result["version"]["verified"] is False


def test_reject_running_attempt(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
    att = _attempt(ctx, status="running")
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
    assert result["version"]["eligibility"] == "not_eligible"
    assert result["version"]["outcome"] == "execution_invalid"


def test_pin_exact_design_version(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
    old = seeded["design"]["design_version_id"]
    revised = ctx["experiments"].create_design_version(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design=_design(procedure="v2"),
    )
    att = _attempt(ctx)
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=old,
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    result = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        design_version_id=old,
    )
    assert result["evaluation"]["subject"]["design_version_id"] == old
    assert result["evaluation"]["subject"]["design_version_id"] != revised["design"][
        "design_version_id"
    ]
    with pytest.raises(ProgramError) as exc:
        ctx["evaluations"].evaluate_experiment_execution(
            ctx["program_id"],
            experiment_id=seeded["experiment"]["experiment_id"],
            execution_link_id=link["execution_link_id"],
            design_version_id=revised["design"]["design_version_id"],
        )
    assert exc.value.code == "design_version_mismatch"


def test_criterion_match_from_execution_evidence(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
    att = _attempt(ctx)
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    evid = ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key="obs-success",
        content_ref={
            "storage": "inline",
            "inline_text": "holdout shows recall improves >= 2pp under noise",
        },
    )
    ctx["experiments"].link_evidence(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        evidence_id=evid["evidence_id"],
        role="execution_result",
        design_version_id=seeded["design"]["design_version_id"],
        execution_link_id=link["execution_link_id"],
    )
    result = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    assert result["version"]["outcome"] == "supports_success_criteria"
    assert result["version"]["verified"] is False
    assert any(
        r["result"] == "supports_success_criteria"
        for r in result["version"]["criterion_results"]
    )


def test_hypothesis_version_assessment_and_immutability(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    evid = ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key="hyp-ev",
        content_ref={
            "storage": "inline",
            "inline_text": "metric: recall improves >= 2pp",
        },
    )
    first = ctx["evaluations"].evaluate_hypothesis_version(
        ctx["program_id"],
        hypothesis_id=hyp["hypothesis_id"],
        hypothesis_version_id=hyp["head_version_id"],
        evidence_ids=[evid["evidence_id"]],
        idempotency_key="hver-1",
    )
    assert first["version"]["hypothesis_assessment"] == "supported_by_available_evidence"
    assert first["version"]["verified"] is False
    assert first["evaluation"]["subject"]["content_hash"]
    revised = ctx["hypotheses"].add_revision(
        hyp["hypothesis_id"],
        statement="Noise is adversarial (v2)",
        rationale="updated",
        assumptions=["stable"],
        success_criteria=["recall improves >= 2pp"],
        failure_criteria=["recall flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )
    revised_version_id = revised["version"]["version_id"]
    second = ctx["evaluations"].evaluate_hypothesis_version(
        ctx["program_id"],
        hypothesis_id=hyp["hypothesis_id"],
        hypothesis_version_id=revised_version_id,
        evidence_ids=[evid["evidence_id"]],
        idempotency_key="hver-2",
    )
    assert second["evaluation"]["evaluation_id"] != first["evaluation"]["evaluation_id"]
    hist = ctx["evaluations"].get_evaluation(
        ctx["program_id"], first["evaluation"]["evaluation_id"]
    )
    assert hist["evaluation"]["subject"]["hypothesis_version_id"] == hyp["head_version_id"]


def test_replication_candidate_not_independence_supported(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
    a1 = _attempt(ctx)
    a2 = _attempt(ctx)
    link1 = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=a1["attempt_id"],
    )
    link2 = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=a2["attempt_id"],
    )
    result = ctx["evaluations"].compare_executions(
        ctx["program_id"],
        execution_link_ids=[link1["execution_link_id"], link2["execution_link_id"]],
    )
    rep = result["version"]["replication"]
    assert rep["classification"] == "replication_candidate"
    assert rep["independence"] == "independence_unestablished"
    assert "independent_input_provenance" in rep["missing"]


def test_idempotent_evaluation_replay(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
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
        idempotency_key="same-key",
    )
    again = ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
        idempotency_key="same-key",
    )
    assert again["evaluation"]["evaluation_id"] == first["evaluation"]["evaluation_id"]
    assert again["version"]["evaluation_version_id"] == first["version"][
        "evaluation_version_id"
    ]


def test_m8_manifest_includes_evaluation_and_fingerprint_changes(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
    plan_id = "aplan-" + ("b" * 16)
    ws_id = deterministic_workstream_id(plan_id=plan_id, group_ref="grp-e3")
    now = "2026-11-24T00:00:00Z"
    body = {
        "kind": "research_workstream",
        "schema_version": 1,
        "workstream_id": ws_id,
        "program_id": ctx["program_id"],
        "portfolio_id": None,
        "plan_id": plan_id,
        "status": "armed",
        "strategy_role": "primary",
        "hypothesis_ids": [seeded["hyp"]["hypothesis_id"]],
        "execution_refs": [],
        "created_at": now,
        "updated_at": now,
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / ctx["program_id"]
        / "workstreams"
        / f"{ws_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    ctx["experiments"].link_workstream(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        workstream_id=ws_id,
    )
    before = ctx["synthesis"].build_input_manifest(
        ctx["program_id"],
        {
            "workstream_ids": [ws_id],
            "hypothesis_ids": [seeded["hyp"]["hypothesis_id"]],
            "hypothesis_version_ids": [seeded["hyp"]["head_version_id"]],
            "experiment_ids": [seeded["experiment"]["experiment_id"]],
        },
    )
    fp_before = fingerprint_payload(before)
    att = _attempt(ctx)
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        seeded["experiment"]["experiment_id"],
        design_version_id=seeded["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    ctx["evaluations"].evaluate_experiment_execution(
        ctx["program_id"],
        experiment_id=seeded["experiment"]["experiment_id"],
        execution_link_id=link["execution_link_id"],
    )
    after = ctx["synthesis"].build_input_manifest(
        ctx["program_id"],
        {
            "workstream_ids": [ws_id],
            "hypothesis_ids": [seeded["hyp"]["hypothesis_id"]],
            "hypothesis_version_ids": [seeded["hyp"]["head_version_id"]],
            "experiment_ids": [seeded["experiment"]["experiment_id"]],
        },
    )
    assert after.get("research_evaluations")
    assert after["research_evaluations"][0]["verified"] is False
    assert fingerprint_payload(after) != fp_before
                                                                                
    evid_ids = {e["evidence_id"] for e in after.get("evidence") or []}
    assert all(not eid.startswith("eval") for eid in evid_ids)


def test_e3_does_not_verify_claims(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    seeded = _seed_experiment(ctx)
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
    assert result["version"]["verified"] is False
    listed = ctx["claims"].list_claims(ctx["program_id"])
    assert listed.get("count", 0) == 0 or all(
        c.get("status") != "Verified" for c in listed.get("claims") or []
    )
