"""M7 — experiment registry, design versions, M3/M6/execution linking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.events import ProgramEventStore
from programs.experiments import ExperimentStore
from programs.hypotheses import HypothesisStore
from programs.json_io import atomic_write_json
from programs.reconciliation import ReconciliationService
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError, ProgramStore
from programs.workstreams import WorkstreamStore, deterministic_workstream_id


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="M7",
        objective="Experiment registry",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = prog["program_id"]
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    workstreams = WorkstreamStore(
        programs, architect=architect, attempts=attempts
    )
    architect.bind_workstreams(workstreams)
    hypotheses = HypothesisStore(programs)
    shared = SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
    )
    reconciliation = ReconciliationService(hypotheses, provider=None)
    experiments = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
        reconciliation=reconciliation,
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
        "reconciliation": reconciliation,
        "experiments": experiments,
        "root": root,
    }


def _hyp(ctx: dict, statement: str = "Noise is adversarial") -> dict[str, Any]:
    return ctx["hypotheses"].create_hypothesis(
        ctx["program_id"],
        statement=statement,
        rationale=f"Why {statement}",
        assumptions=["stable"],
        success_criteria=["improves"],
        failure_criteria=["flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )


def _complete_design(**extra: Any) -> dict[str, Any]:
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


def _seed_workstream(ctx: dict, *, plan_suffix: str = "a") -> str:
    program_id = ctx["program_id"]
    plan_id = "aplan-" + (plan_suffix[:1] * 16)
    ws_id = deterministic_workstream_id(plan_id=plan_id, group_ref="grp-m7")
    now = "2026-11-24T00:00:00Z"
    body = {
        "kind": "research_workstream",
        "schema_version": 1,
        "workstream_id": ws_id,
        "program_id": program_id,
        "portfolio_id": None,
        "portfolio_version": None,
        "hypothesis_ids": [],
        "strategy_role": "independent",
        "plan_id": plan_id,
        "seat_ids": [],
        "task_ids": [],
        "execution_refs": [],
        "status": "armed",
        "strategy_proposal_id": None,
        "strategy_group_ref": "grp-m7",
        "plan_intent_refs": [],
        "binding_generation": 1,
        "arm_operation_id": "arm-test",
        "status_reason": "test_fixture",
        "created_at": now,
        "updated_at": now,
        "closed_at": None,
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / program_id
        / "workstreams"
        / f"{ws_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    return ws_id


def _attempt(ctx: dict, *, status: str = "completed") -> dict[str, Any]:
    programs = ctx["programs"]
    program_id = ctx["program_id"]
    seats = ctx["seats"]
    attempts = ctx["attempts"]
    seat = seats.create_seat(
        program_id,
        role="researcher",
        title="Investigator",
        mandate="Run a bounded research attempt for the experiment.",
    )
    task = programs.create_task(
        program_id,
        title="Run",
        description="Execute task",
        instructions="Do the work",
        status="ready",
        seat_id=seat["seat_id"],
    )
    attempt = attempts.create_attempt(program_id, task["task_id"])
    attempts.transition(attempt["attempt_id"], "starting", program_id=program_id)
    attempts.transition(attempt["attempt_id"], "running", program_id=program_id)
    if status == "completed":
        attempts.transition(attempt["attempt_id"], "completed", program_id=program_id)
    elif status == "failed":
        attempts.transition(attempt["attempt_id"], "failed", program_id=program_id)
    return attempts.get_attempt(attempt["attempt_id"], program_id=program_id)


def _evidence(ctx: dict, text: str = "observation A") -> dict[str, Any]:
    return ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key=f"ev-{text}",
        content_ref={"storage": "inline", "inline_text": text},
    )


def _write_m3_decision(
    ctx: dict,
    *,
    decision_id: str,
    status: str,
    hyp_ids: list[str],
    version_ids: list[str],
    summary: str = "Run shared noise experiment",
) -> None:
    program_id = ctx["program_id"]
    body = {
        "kind": "research_reconciliation_decision",
        "schema_version": 1,
        "decision_id": decision_id,
        "program_id": program_id,
        "portfolio_id": "hport-aaaaaaaaaaaaaaaa",
        "portfolio_version": 1,
        "input_hypothesis_ids": hyp_ids,
        "input_version_ids": version_ids,
        "decision_type": "propose_shared_experiment",
        "rationale": "Both hyps benefit from one experiment",
        "actor": "operator.local",
        "authority": "policy",
        "status": status,
        "created_at": "2026-11-24T00:00:00Z",
        "updated_at": "2026-11-24T00:00:00Z",
        "idempotency_key": "m3-seed",
        "request_fingerprint": "fp",
        "result_hypothesis_ids": [],
        "analysis_id": "ranal-aaaaaaaaaaaaaaaa",
        "shared_experiment_summary": summary,
        "actions": [],
    }
    path = (
        ctx["hypotheses"].root
        / program_id
        / "reconciliation"
        / "decisions"
        / f"{decision_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)


                                                                                


def test_propose_and_get_experiment(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Noise probe",
        research_question="Does noise-aware reranking help?",
        rationale="Need controlled eval",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[hyp["head_version_id"]],
        idempotency_key="propose-1",
    )
    assert exp["experiment_id"].startswith("exr-")
    assert exp["status"] == "proposed"
    assert exp["current_design_version_id"] is None
    got = ctx["experiments"].get_experiment(ctx["program_id"], exp["experiment_id"])
    assert got["program_id"] == ctx["program_id"]
    assert got["hypothesis_version_ids"] == [hyp["head_version_id"]]


def test_cross_program_access_rejected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    other = ctx["programs"].create_program(title="Other", objective="Other")
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="A",
        research_question="Q?",
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].get_experiment(other["program_id"], exp["experiment_id"])
    assert exc.value.code == "unknown_experiment"


def test_design_version_immutable_history(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Design hist",
        research_question="Q?",
    )
    first = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=_complete_design(procedure="v1 procedure"),
        idempotency_key="d1",
    )
    v1 = first["design"]["design_version_id"]
    assert first["experiment"]["status"] == "ready_for_review"
    second = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=_complete_design(procedure="v2 procedure"),
        idempotency_key="d2",
    )
    v2 = second["design"]["design_version_id"]
    assert v1 != v2
    hist = ctx["experiments"].list_design_versions(
        ctx["program_id"], exp["experiment_id"]
    )
    assert hist["count"] == 2
    old = ctx["experiments"].get_design_version(
        ctx["program_id"], exp["experiment_id"], v1
    )
    assert old["procedure"] == "v1 procedure"
    cur = ctx["experiments"].get_experiment(ctx["program_id"], exp["experiment_id"])
    assert cur["current_design_version_id"] == v2


def test_corrupt_missing_design_detected(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Corrupt", research_question="Q?"
    )
    created = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=_complete_design(),
    )
    vid = created["design"]["design_version_id"]
    path = ctx["experiments"]._design_path(ctx["program_id"], vid)
    path.unlink()
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].get_experiment(ctx["program_id"], exp["experiment_id"])
    assert exc.value.code == "corrupt_experiment"


def test_incomplete_design_findings(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Incomplete", research_question="Q?"
    )
    out = ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design={"independent_variables": ["x"]},                                  
    )
    assert out["readiness"]["state"] == "incomplete"
    assert out["experiment"]["status"] == "designed"
    assert out["readiness"]["authorization"] == "not_granted"
    assert out["readiness"]["ready_for_authorized_execution"] is False


def test_proposal_without_design(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Bare", research_question="Open question?"
    )
    ready = ctx["experiments"].assess_readiness(ctx["program_id"], exp["experiment_id"])
    assert ready["state"] == "incomplete"
    assert "design" in ready["missing_fields"]


                                                                                


def test_hypothesis_version_pinning(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    old_vid = hyp["head_version_id"]
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Pin",
        research_question="Q?",
        hypothesis_ids=[hyp["hypothesis_id"]],
        hypothesis_version_ids=[old_vid],
    )
    revised = ctx["hypotheses"].add_revision(
        hyp["hypothesis_id"],
        statement="Noise is structured",
        rationale="Updated",
        assumptions=["stable"],
        success_criteria=["improves"],
        failure_criteria=["flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )
    new_vid = revised["hypothesis"]["head_version_id"]
    assert new_vid != old_vid
    got = ctx["experiments"].get_experiment(ctx["program_id"], exp["experiment_id"])
    assert got["hypothesis_version_ids"] == [old_vid]
                                                 
    ctx["experiments"].create_design_version(
        ctx["program_id"],
        exp["experiment_id"],
        design=_complete_design(hypothesis_version_ids=[new_vid]),
    )
    got2 = ctx["experiments"].get_experiment(ctx["program_id"], exp["experiment_id"])
    assert old_vid in got2["hypothesis_version_ids"]
    assert new_vid in got2["hypothesis_version_ids"]


def test_reject_cross_program_hypothesis_version(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    other = ctx["programs"].create_program(title="O", objective="O")
    other_hyp = ctx["hypotheses"].create_hypothesis(
        other["program_id"],
        statement="Other",
        rationale="r",
        assumptions=["a"],
        success_criteria=["s"],
        failure_criteria=["f"],
        expected_information_gain_band="low",
        information_gain_rationale="x",
        uncertainty_notes="n",
    )
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="X", research_question="Q?"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].link_hypothesis_versions(
            ctx["program_id"],
            exp["experiment_id"],
            hypothesis_version_ids=[other_hyp["head_version_id"]],
        )
    assert exc.value.code in {
        "invalid_hypothesis_version",
        "program_ownership_mismatch",
    }


def test_workstream_link_idempotent_no_lifecycle_mutation(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ws_id = _seed_workstream(ctx)
    before = ctx["workstreams"].get_workstream(
        ctx["program_id"], ws_id, refresh=False
    )
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="WS", research_question="Q?"
    )
    a = ctx["experiments"].link_workstream(
        ctx["program_id"], exp["experiment_id"], workstream_id=ws_id
    )
    b = ctx["experiments"].link_workstream(
        ctx["program_id"], exp["experiment_id"], workstream_id=ws_id
    )
    assert a["workstream_ids"] == b["workstream_ids"] == [ws_id]
    after = ctx["workstreams"].get_workstream(
        ctx["program_id"], ws_id, refresh=False
    )
    assert after["status"] == before["status"] == "armed"


def test_reject_cross_program_workstream(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    other = ctx["programs"].create_program(title="O2", objective="O2")
                                                                     
    ws_id = deterministic_workstream_id(plan_id="aplan-" + ("b" * 16), group_ref="x")
    body = {
        "kind": "research_workstream",
        "schema_version": 1,
        "workstream_id": ws_id,
        "program_id": other["program_id"],
        "hypothesis_ids": [],
        "strategy_role": "independent",
        "plan_id": "aplan-" + ("b" * 16),
        "seat_ids": [],
        "task_ids": [],
        "execution_refs": [],
        "status": "armed",
        "binding_generation": 1,
        "created_at": "2026-11-24T00:00:00Z",
        "updated_at": "2026-11-24T00:00:00Z",
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / other["program_id"]
        / "workstreams"
        / f"{ws_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Bad WS", research_question="Q?"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].link_workstream(
            ctx["program_id"], exp["experiment_id"], workstream_id=ws_id
        )
    assert exc.value.code in {"unknown_workstream", "program_ownership_mismatch", "invalid_workstream"}


                                                                                


def test_m3_convert_accepted_proposal(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ha = _hyp(ctx, "A")
    hb = _hyp(ctx, "B")
    decision_id = "rdec-" + ("c" * 16)
    _write_m3_decision(
        ctx,
        decision_id=decision_id,
        status="accepted",
        hyp_ids=[ha["hypothesis_id"], hb["hypothesis_id"]],
        version_ids=[ha["head_version_id"], hb["head_version_id"]],
        summary="Shared noise experiment without inventing design fields",
    )
    out = ctx["experiments"].convert_from_reconciliation(
        ctx["program_id"],
        decision_id,
        idempotency_key="conv-1",
    )
    assert out["converted"] is True
    assert out["design_complete"] is False
    exp = out["experiment"]
    assert exp["status"] == "proposed"
    assert exp["reconciliation_decision_id"] == decision_id
    assert exp["current_design_version_id"] is None
    assert set(exp["hypothesis_ids"]) == {ha["hypothesis_id"], hb["hypothesis_id"]}
    assert "independent_variables" not in exp
    again = ctx["experiments"].convert_from_reconciliation(
        ctx["program_id"],
        decision_id,
        idempotency_key="conv-1",
    )
    assert again["experiment"]["experiment_id"] == exp["experiment_id"]
    assert again["recovered"] is True


def test_m3_reject_pending_and_no_execution(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ha = _hyp(ctx)
    decision_id = "rdec-" + ("d" * 16)
    _write_m3_decision(
        ctx,
        decision_id=decision_id,
        status="pending",
        hyp_ids=[ha["hypothesis_id"]],
        version_ids=[ha["head_version_id"]],
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].convert_from_reconciliation(
            ctx["program_id"], decision_id, idempotency_key="conv-pending"
        )
    assert exc.value.code == "unsupported_reconciliation_decision"
                                                                  
    decision_id2 = "rdec-" + ("e" * 16)
    _write_m3_decision(
        ctx,
        decision_id=decision_id2,
        status="accepted",
        hyp_ids=[ha["hypothesis_id"]],
        version_ids=[ha["head_version_id"]],
    )
    out = ctx["experiments"].convert_from_reconciliation(
        ctx["program_id"], decision_id2, idempotency_key="conv-acc"
    )
    listed = ctx["experiments"].list_executions(
        ctx["program_id"], out["experiment"]["experiment_id"]
    )
    assert listed["count"] == 0


                                                                                


def test_evidence_roles_and_reuse(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    evid = _evidence(ctx, "shared observation")
    e1 = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="E1", research_question="Q1?"
    )
    e2 = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="E2", research_question="Q2?"
    )
    d1 = ctx["experiments"].create_design_version(
        ctx["program_id"], e1["experiment_id"], design=_complete_design()
    )
    link1 = ctx["experiments"].link_evidence(
        ctx["program_id"],
        e1["experiment_id"],
        evidence_id=evid["evidence_id"],
        role="design_reference",
        design_version_id=d1["design"]["design_version_id"],
    )
    link2 = ctx["experiments"].link_evidence(
        ctx["program_id"],
        e2["experiment_id"],
        evidence_id=evid["evidence_id"],
        role="design_reference",
    )
    assert link1["evidence_id"] == link2["evidence_id"] == evid["evidence_id"]
    only_e1 = ctx["experiments"].list_evidence_links(
        ctx["program_id"], e1["experiment_id"]
    )
    only_e2 = ctx["experiments"].list_evidence_links(
        ctx["program_id"], e2["experiment_id"]
    )
    assert only_e1["count"] == 1
    assert only_e2["count"] == 1
    assert only_e1["evidence_links"][0]["role"] == "design_reference"
                                              
    results = ctx["experiments"].list_evidence_links(
        ctx["program_id"], e1["experiment_id"], role="execution_result"
    )
    assert results["count"] == 0


def test_execution_result_evidence_requires_execution(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    evid = _evidence(ctx)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="ER", research_question="Q?"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].link_evidence(
            ctx["program_id"],
            exp["experiment_id"],
            evidence_id=evid["evidence_id"],
            role="execution_result",
        )
    assert exc.value.code == "invalid_request"


def test_reject_invalid_and_cross_program_evidence(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="BadEv", research_question="Q?"
    )
    with pytest.raises(ProgramError):
        ctx["experiments"].link_evidence(
            ctx["program_id"],
            exp["experiment_id"],
            evidence_id="evid-doesnotexist0001",
            role="design_reference",
        )
    other = ctx["programs"].create_program(title="OE", objective="OE")
    other_ev = EvidenceStore(ctx["programs"], claim_lookup=ClaimStore(ctx["programs"]))
    foreign = other_ev.create_evidence(
        other["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key="foreign",
        content_ref={"storage": "inline", "inline_text": "x"},
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].link_evidence(
            ctx["program_id"],
            exp["experiment_id"],
            evidence_id=foreign["evidence_id"],
            role="design_reference",
        )
    # Cross-program lookup is scoped by program_id → not_found (fail closed).
    assert exc.value.code in {"program_ownership_mismatch", "evidence_not_found"}


                                                                                


def test_link_attempt_execution_and_outcome(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Exec", research_question="Q?"
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
    att = _attempt(ctx)
    link = ctx["experiments"].link_execution(
        ctx["program_id"],
        exp["experiment_id"],
        design_version_id=design["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
        idempotency_key="ex-1",
    )
    again = ctx["experiments"].link_execution(
        ctx["program_id"],
        exp["experiment_id"],
        design_version_id=design["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
        idempotency_key="ex-1",
    )
    assert again["execution_link_id"] == link["execution_link_id"]
    outcome = ctx["experiments"].get_execution_outcome(
        ctx["program_id"], exp["experiment_id"], link["execution_link_id"]
    )
    assert outcome["status"] == "completed"
    assert outcome["scientifically_successful"] is None
                                                   
    att2 = _attempt(ctx)
    link2 = ctx["experiments"].link_execution(
        ctx["program_id"],
        exp["experiment_id"],
        design_version_id=design["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att2["attempt_id"],
    )
    assert link2["execution_link_id"] != link["execution_link_id"]
    listed = ctx["experiments"].list_executions(ctx["program_id"], exp["experiment_id"])
    assert listed["count"] == 2


def test_execution_result_evidence_pinned_to_execution(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="ResEv", research_question="Q?"
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
    att = _attempt(ctx)
    ex = ctx["experiments"].link_execution(
        ctx["program_id"],
        exp["experiment_id"],
        design_version_id=design["design"]["design_version_id"],
        execution_kind="attempt",
        execution_id=att["attempt_id"],
    )
    evid = _evidence(ctx, "run output")
    link = ctx["experiments"].link_evidence(
        ctx["program_id"],
        exp["experiment_id"],
        evidence_id=evid["evidence_id"],
        role="execution_result",
        design_version_id=design["design"]["design_version_id"],
        execution_link_id=ex["execution_link_id"],
    )
    assert link["execution_link_id"] == ex["execution_link_id"]
    assert link["design_version_id"] == design["design"]["design_version_id"]


def test_missing_and_unsupported_execution(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Miss", research_question="Q?"
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
    with pytest.raises(ProgramError) as miss:
        ctx["experiments"].link_execution(
            ctx["program_id"],
            exp["experiment_id"],
            design_version_id=design["design"]["design_version_id"],
            execution_kind="attempt",
            execution_id="att-missing00000001",
        )
    assert miss.value.code in {"missing_execution_record", "unknown_attempt"}
    with pytest.raises(ProgramError) as l1:
        ctx["experiments"].link_execution(
            ctx["program_id"],
            exp["experiment_id"],
            design_version_id=design["design"]["design_version_id"],
            execution_kind="l1_record",
            execution_id="l1-record-abcdefgh",
        )
    assert l1.value.code == "unsupported_execution_source"


def test_design_readiness_cannot_create_execution(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="NoExec", research_question="Q?"
    )
    ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
    ready = ctx["experiments"].assess_readiness(ctx["program_id"], exp["experiment_id"])
    assert ready["state"] == "ready"
    assert ready["authorization"] == "not_granted"
    listed = ctx["experiments"].list_executions(ctx["program_id"], exp["experiment_id"])
    assert listed["count"] == 0


def test_lab_session_requires_existing_file(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Lab", research_question="Q?"
    )
    design = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].link_execution(
            ctx["program_id"],
            exp["experiment_id"],
            design_version_id=design["design"]["design_version_id"],
            execution_kind="lab_session",
            execution_id="sess-missing000001",
        )
    assert exc.value.code == "missing_execution_record"


# --- Idempotency / recovery ---------------------------------------------------


def test_idempotency_conflict_on_propose(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="A",
        research_question="Q1?",
        idempotency_key="same-key",
    )
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].propose_experiment(
            ctx["program_id"],
            title="B",
            research_question="Q2?",
            idempotency_key="same-key",
        )
    assert exc.value.code == "idempotency_conflict"


def test_recovery_after_design_pointer_failure(tmp_path: Path) -> None:
    """Design file exists but current pointer missing — detected as corrupt."""
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Ptr", research_question="Q?"
    )
    created = ctx["experiments"].create_design_version(
        ctx["program_id"], exp["experiment_id"], design=_complete_design()
    )
                                                  
    path = ctx["experiments"]._experiment_path(ctx["program_id"], exp["experiment_id"])
    body = json.loads(path.read_text(encoding="utf-8"))
    body["current_design_version_id"] = "exdv-" + ("f" * 16)
    atomic_write_json(path, body)
    with pytest.raises(ProgramError) as exc:
        ctx["experiments"].get_experiment(ctx["program_id"], exp["experiment_id"])
    assert exc.value.code == "corrupt_experiment"
                                             
    assert (
        ctx["experiments"]._design_path(
            ctx["program_id"], created["design"]["design_version_id"]
        ).is_file()
    )


def test_events_deterministic_on_retry(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Ev",
        research_question="Q?",
        idempotency_key="ev-propose",
    )
    ctx["experiments"].propose_experiment(
        ctx["program_id"],
        title="Ev",
        research_question="Q?",
        idempotency_key="ev-propose",
    )
    events = ProgramEventStore(ctx["programs"]).list_events(ctx["program_id"])
    proposed = [
        e for e in events["events"] if e.get("event_type") == "experiment_proposed"
    ]
    assert len(proposed) == 1
    assert proposed[0]["payload"]["experiment_id"] == exp["experiment_id"]


def test_close_and_abandon(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    exp = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Close", research_question="Q?"
    )
    closed = ctx["experiments"].close_experiment(
        ctx["program_id"], exp["experiment_id"]
    )
    assert closed["status"] == "closed"
    exp2 = ctx["experiments"].propose_experiment(
        ctx["program_id"], title="Abandon", research_question="Q?"
    )
    abandoned = ctx["experiments"].close_experiment(
        ctx["program_id"],
        exp2["experiment_id"],
        abandon=True,
        rationale="no longer relevant",
    )
    assert abandoned["status"] == "abandoned"
