"""M6 — shared evidence harvest, dedup, occurrences, attachments."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.events import ProgramEventStore
from programs.hypotheses import HypothesisStore
from programs.shared_evidence import SharedEvidenceService, content_sha256
from programs.store import ProgramError, ProgramStore
from programs.workstreams import WorkstreamStore, deterministic_workstream_id
from programs.architect import ArchitectStore
from programs.seats import SeatStore


def _stack(tmp_path: Path):
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="M6",
        objective="Shared evidence",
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
    }


def _task_and_attempt(
    ctx: dict,
    *,
    structured: list[dict] | None = None,
    status: str = "completed",
) -> dict[str, Any]:
    programs = ctx["programs"]
    program_id = ctx["program_id"]
    seats = ctx["seats"]
    attempts = ctx["attempts"]
    seat = seats.create_seat(
        program_id,
        role="researcher",
        title="Investigator",
        mandate="Collect evidence carefully for the program.",
    )
    task = programs.create_task(
        program_id,
        title="Collect",
        description="Collect structured evidence",
        instructions="Persist structured_evidence in metadata.",
        status="ready",
        seat_id=seat["seat_id"],
    )
    meta = {}
    if structured is not None:
        meta["structured_evidence"] = structured
    attempt = attempts.create_attempt(
        program_id, task["task_id"], metadata=meta or None
    )
    if status != "queued":
        attempts.transition(attempt["attempt_id"], "starting", program_id=program_id)
        if status == "running":
            attempts.transition(attempt["attempt_id"], "running", program_id=program_id)
        elif status == "completed":
            attempts.transition(attempt["attempt_id"], "running", program_id=program_id)
            attempts.transition(attempt["attempt_id"], "completed", program_id=program_id)
        elif status == "failed":
            attempts.transition(attempt["attempt_id"], "failed", program_id=program_id)
    return attempts.get_attempt(attempt["attempt_id"], program_id=program_id)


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


def _seed_workstream(
    ctx: dict, attempt_id: str, *, plan_suffix: str = "b", group_ref: str = "grp-1"
) -> str:
    """Write a minimal armed Workstream bound to attempt (without full M4 arm)."""
    program_id = ctx["program_id"]
    plan_id = "aplan-" + (plan_suffix[:1] * 16)
    ws_id = deterministic_workstream_id(plan_id=plan_id, group_ref=group_ref)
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
        "execution_refs": [{"kind": "attempt", "id": attempt_id}],
        "status": "armed",
        "strategy_proposal_id": None,
        "strategy_group_ref": group_ref,
        "plan_intent_refs": [],
        "binding_generation": 1,
        "arm_operation_id": "arm-test",
        "status_reason": "test_fixture",
        "last_reconciled_at": now,
        "provenance": {"origin": "m6_test"},
        "created_at": now,
        "updated_at": now,
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / program_id
        / "workstreams"
        / f"{ws_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    return ws_id


                                                                                    


def test_digest_reuse_same_canonical_key(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    evidence = ctx["evidence"]
    program_id = ctx["program_id"]
    src = evidence.create_source(
        program_id,
        origin_kind="uri",
        canonical_key="uri:https://example.com/a",
        idempotency_key="src-a1",
        uri="https://example.com/a",
        snapshot={"digest": content_sha256("exact quote text"), "capture_method": "connector_fetch"},
    )
    a = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="ev-a1",
        source_ids=[src["source_id"]],
        spans=[{"source_id": src["source_id"], "quote": "exact quote text", "locator": {}}],
    )
    b = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="ev-a2-different-key",
        source_ids=[src["source_id"]],
        spans=[{"source_id": src["source_id"], "quote": "exact quote text", "locator": {}}],
    )
    assert a["evidence_id"] == b["evidence_id"]
    assert a["content_digest"] == b["content_digest"]


def test_same_url_changed_content_new_source_and_evidence(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    evidence = ctx["evidence"]
    program_id = ctx["program_id"]
    s1 = evidence.create_source(
        program_id,
        origin_kind="uri",
        canonical_key="uri:https://example.com/page",
        idempotency_key="src-v1",
        uri="https://example.com/page",
        snapshot={"digest": content_sha256("version-one"), "capture_method": "connector_fetch"},
    )
    s2 = evidence.create_source(
        program_id,
        origin_kind="uri",
        canonical_key="uri:https://example.com/page",
        idempotency_key="src-v2",
        uri="https://example.com/page",
        snapshot={"digest": content_sha256("version-two"), "capture_method": "connector_fetch"},
    )
    assert s1["source_id"] != s2["source_id"]
    e1 = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="ev-v1",
        source_ids=[s1["source_id"]],
        spans=[{"source_id": s1["source_id"], "quote": "version-one", "locator": {}}],
    )
    e2 = evidence.create_evidence(
        program_id,
        kind="passage_quote",
        role_class="original",
        idempotency_key="ev-v2",
        source_ids=[s2["source_id"]],
        spans=[{"source_id": s2["source_id"], "quote": "version-two", "locator": {}}],
    )
    assert e1["evidence_id"] != e2["evidence_id"]
    assert e1["content_digest"] != e2["content_digest"]


def test_identical_content_two_attempts_two_occurrences(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    text = "Shared passage across independent executions."
    item = {
        "kind": "passage_quote",
        "text": text,
        "source_locator": "https://example.com/shared",
        "canonical_key": "uri:https://example.com/shared",
        "snapshot_digest": content_sha256(text),
    }
    a1 = _task_and_attempt(ctx, structured=[item])
    a2 = _task_and_attempt(ctx, structured=[item])
    h1 = ctx["shared"].harvest_attempt(
        ctx["program_id"], a1["attempt_id"], idempotency_key="harv-1"
    )
    h2 = ctx["shared"].harvest_attempt(
        ctx["program_id"], a2["attempt_id"], idempotency_key="harv-2"
    )
    assert h1["items"][0]["evidence_id"] == h2["items"][0]["evidence_id"]
    assert h1["items"][0]["occurrence_id"] != h2["items"][0]["occurrence_id"]
    assert h2["items"][0]["content_reused"] is True
    occ = ctx["shared"].list_occurrences(
        ctx["program_id"], evidence_id=h1["items"][0]["evidence_id"]
    )
    assert occ["count"] == 2


def test_harvest_retry_same_idempotency_no_duplicate_occurrence(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    item = {
        "kind": "passage_quote",
        "text": "Once only",
        "canonical_key": "uri:https://example.com/once",
        "source_locator": "https://example.com/once",
    }
    attempt = _task_and_attempt(ctx, structured=[item])
    a = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="same-key"
    )
    b = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="same-key"
    )
    assert a["harvest_operation_id"] == b["harvest_operation_id"]
    assert a["items"][0]["occurrence_id"] == b["items"][0]["occurrence_id"]
    occ = ctx["shared"].list_occurrences(
        ctx["program_id"], attempt_id=attempt["attempt_id"]
    )
    assert occ["count"] == 1


def test_idempotency_conflict_on_different_input(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    a1 = _task_and_attempt(
        ctx,
        structured=[
            {"kind": "passage_quote", "text": "A", "canonical_key": "uri:a"}
        ],
    )
    a2 = _task_and_attempt(
        ctx,
        structured=[
            {"kind": "passage_quote", "text": "B", "canonical_key": "uri:b"}
        ],
    )
    ctx["shared"].harvest_attempt(
        ctx["program_id"], a1["attempt_id"], idempotency_key="conflict-key"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["shared"].harvest_attempt(
            ctx["program_id"], a2["attempt_id"], idempotency_key="conflict-key"
        )
    assert exc.value.code == "idempotency_conflict"


def test_empty_structured_evidence_returns_empty_harvest(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _task_and_attempt(ctx, structured=[])
    result = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="empty"
    )
    assert result["item_count"] == 0
    assert result["status"] == "completed"


def test_missing_structured_evidence_empty(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _task_and_attempt(ctx, structured=None)
    result = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="none"
    )
    assert result["item_count"] == 0


                                                                                    


def test_attach_workstream_and_reject_cross_program(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    other = _stack(tmp_path / "other")
    item = {
        "kind": "passage_quote",
        "text": "Attach me",
        "canonical_key": "uri:https://example.com/att",
    }
    attempt = _task_and_attempt(ctx, structured=[item])
    ws_id = _seed_workstream(ctx, attempt["attempt_id"])
    harvested = ctx["shared"].harvest_attempt(
        ctx["program_id"],
        attempt["attempt_id"],
        idempotency_key="att-h",
        workstream_id=ws_id,
    )
    eid = harvested["items"][0]["evidence_id"]
                                                
    ws2 = _seed_workstream(ctx, attempt["attempt_id"])
                                                                    
    plan_id = "aplan-" + ("c" * 16)
    ws2 = deterministic_workstream_id(plan_id=plan_id, group_ref="grp-2")
    now = "2026-11-24T00:00:00Z"
    body = {
        "kind": "research_workstream",
        "schema_version": 1,
        "workstream_id": ws2,
        "program_id": ctx["program_id"],
        "portfolio_id": None,
        "portfolio_version": None,
        "hypothesis_ids": [],
        "strategy_role": "independent",
        "plan_id": plan_id,
        "seat_ids": [],
        "task_ids": [],
        "execution_refs": [{"kind": "attempt", "id": attempt["attempt_id"]}],
        "status": "armed",
        "provenance": {},
        "created_at": now,
        "updated_at": now,
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / ctx["program_id"]
        / "workstreams"
        / f"{ws2}.json"
    )
    path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    att2 = ctx["shared"].attach_to_workstream(
        ctx["program_id"], evidence_id=eid, workstream_id=ws2
    )
    assert att2["workstream_id"] == ws2

                                                                              
    other_attempt = _task_and_attempt(
        other,
        structured=[
            {"kind": "passage_quote", "text": "other", "canonical_key": "uri:other"}
        ],
    )
    foreign_ws = _seed_workstream(
        other, other_attempt["attempt_id"], plan_suffix="z", group_ref="grp-z"
    )
    with pytest.raises(ProgramError) as exc:
        ctx["shared"].attach_to_workstream(
            ctx["program_id"], evidence_id=eid, workstream_id=foreign_ws
        )
    assert exc.value.code in {
        "workstream_ownership_mismatch",
        "unknown_workstream",
    }
    with pytest.raises(ProgramError) as exc2:
        other["shared"].attach_to_workstream(
            other["program_id"], evidence_id=eid, workstream_id=foreign_ws
        )
    assert exc2.value.code in {
        "program_ownership_mismatch",
        "evidence_not_found",
    }


def test_attach_hypothesis_version_pins_exact_version(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    v1 = hyp["head_version_id"]
    revised = ctx["hypotheses"].add_revision(
        hyp["hypothesis_id"],
        statement="Noise is adversarial (rev2)",
        rationale="Updated",
        assumptions=["stable"],
        success_criteria=["improves"],
        failure_criteria=["flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )
    v2 = revised["hypothesis"]["head_version_id"]
    assert v1 != v2

    item = {
        "kind": "passage_quote",
        "text": "Hypothesis-linked passage",
        "canonical_key": "uri:https://example.com/hyp",
    }
    attempt = _task_and_attempt(ctx, structured=[item])
    harvested = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="hyp-h"
    )
    eid = harvested["items"][0]["evidence_id"]
    att = ctx["shared"].attach_to_hypothesis_version(
        ctx["program_id"],
        evidence_id=eid,
        hypothesis_id=hyp["hypothesis_id"],
        hypothesis_version_id=v1,
    )
    assert att["hypothesis_version_id"] == v1
    listed = ctx["shared"].list_attachments(
        ctx["program_id"], hypothesis_version_id=v2
    )
    assert listed["count"] == 0
    listed_v1 = ctx["shared"].list_attachments(
        ctx["program_id"], hypothesis_version_id=v1
    )
    assert listed_v1["count"] == 1

                                                  
    after = ctx["hypotheses"].get_hypothesis(hyp["hypothesis_id"])
    assert after["status"] == hyp["status"]


def test_attach_idempotent(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    hyp = _hyp(ctx)
    item = {
        "kind": "passage_quote",
        "text": "Idem attach",
        "canonical_key": "uri:https://example.com/id",
    }
    attempt = _task_and_attempt(ctx, structured=[item])
    harvested = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="id-h"
    )
    eid = harvested["items"][0]["evidence_id"]
    a = ctx["shared"].attach_to_hypothesis_version(
        ctx["program_id"],
        evidence_id=eid,
        hypothesis_id=hyp["hypothesis_id"],
        hypothesis_version_id=hyp["head_version_id"],
        idempotency_key="att-key",
    )
    b = ctx["shared"].attach_to_hypothesis_version(
        ctx["program_id"],
        evidence_id=eid,
        hypothesis_id=hyp["hypothesis_id"],
        hypothesis_version_id=hyp["head_version_id"],
        idempotency_key="att-key",
    )
    assert a["attachment_id"] == b["attachment_id"]


def test_program_ownership_mismatch_on_harvest(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    other = _stack(tmp_path / "o2")
    attempt = _task_and_attempt(ctx, structured=[])
    with pytest.raises(ProgramError) as exc:
        other["shared"].harvest_attempt(
            other["program_id"], attempt["attempt_id"], idempotency_key="x"
        )
    assert exc.value.code in {
        "program_ownership_mismatch",
        "unknown_attempt",
    }


def test_workstream_binding_required_when_supplied(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _task_and_attempt(
        ctx,
        structured=[{"kind": "passage_quote", "text": "x", "canonical_key": "uri:x"}],
    )
                                                       
    fake_att = "att-" + ("d" * 16)
    ws_id = _seed_workstream(ctx, fake_att)
    with pytest.raises(ProgramError) as exc:
        ctx["shared"].harvest_attempt(
            ctx["program_id"],
            attempt["attempt_id"],
            idempotency_key="ws-bad",
            workstream_id=ws_id,
        )
    assert exc.value.code == "workstream_ownership_mismatch"


def test_harvest_partial_recovery(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    item = {
        "kind": "passage_quote",
        "text": "Recover me",
        "canonical_key": "uri:https://example.com/rec",
        "source_locator": "https://example.com/rec",
    }
    attempt = _task_and_attempt(ctx, structured=[item])
                   
    result = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="rec-1"
    )
    op_id = result["harvest_operation_id"]
    occ_id = result["items"][0]["occurrence_id"]
                                                                
    journal_path = (
        ctx["programs"].root
        / "evidence"
        / ctx["program_id"]
        / "harvests"
        / f"{op_id}.json"
    )
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    journal["status"] = "binding"
    for row in journal["planned"]:
        row["occurrence_persisted"] = False
    journal_path.write_text(json.dumps(journal, indent=2) + "\n", encoding="utf-8")
    occ_path = (
        ctx["programs"].root
        / "evidence"
        / ctx["program_id"]
        / "occurrences"
        / f"{occ_id}.json"
    )
    if occ_path.is_file():
        occ_path.unlink()

    again = ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="rec-1"
    )
    assert again["status"] == "completed"
    assert again["items"][0]["occurrence_id"] == occ_id
    assert occ_path.is_file()


def test_events_emitted_once(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    attempt = _task_and_attempt(
        ctx,
        structured=[
            {
                "kind": "passage_quote",
                "text": "Evented",
                "canonical_key": "uri:https://example.com/ev",
            }
        ],
    )
    ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="evt-1"
    )
    ctx["shared"].harvest_attempt(
        ctx["program_id"], attempt["attempt_id"], idempotency_key="evt-1"
    )
    events = ProgramEventStore(ctx["programs"]).list_events(
        ctx["program_id"], limit=500
    )
    ingested = [
        e for e in events["events"] if e["event_type"] == "evidence_ingested"
    ]
    assert len(ingested) == 1
    occurrences = [
        e
        for e in events["events"]
        if e["event_type"] == "evidence_occurrence_recorded"
    ]
    assert len(occurrences) == 1


def test_url_alone_does_not_collapse_different_content(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    a = _task_and_attempt(
        ctx,
        structured=[
            {
                "kind": "passage_quote",
                "text": "content-A",
                "source_locator": "https://same.example/path",
                "canonical_key": "uri:https://same.example/path",
                "snapshot_digest": content_sha256("content-A"),
            }
        ],
    )
    b = _task_and_attempt(
        ctx,
        structured=[
            {
                "kind": "passage_quote",
                "text": "content-B",
                "source_locator": "https://same.example/path",
                "canonical_key": "uri:https://same.example/path",
                "snapshot_digest": content_sha256("content-B"),
            }
        ],
    )
    h1 = ctx["shared"].harvest_attempt(
        ctx["program_id"], a["attempt_id"], idempotency_key="u1"
    )
    h2 = ctx["shared"].harvest_attempt(
        ctx["program_id"], b["attempt_id"], idempotency_key="u2"
    )
    assert h1["items"][0]["evidence_id"] != h2["items"][0]["evidence_id"]
