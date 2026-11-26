"""verification hardening — cache repair, verification lifecycle events, concurrency, adversarial."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.events import ProgramEventStore
from programs.evidence import EvidenceStore
from programs.json_io import atomic_write_json
from programs.store import ProgramError, ProgramStore
from programs.verification_task import VerificationTaskService


def _ledger_stack(tmp_path: Path):
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="Harden", objective="verification")
    program_id = prog["program_id"]
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs)
    events = ProgramEventStore(programs)
    return programs, claims, evidence, attempts, events, program_id


def test_unlink_refreshes_evidence_ids_cache(tmp_path: Path) -> None:
    _, claims, evidence, _, _, program_id = _ledger_stack(tmp_path)
    claim = claims.propose_claim(
        program_id, statement="Cache test.", idempotency_key="u1"
    )
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="e1",
        content_ref={"storage": "inline", "inline_text": "x"},
    )
    evidence.link_evidence(
        program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        evidence_id=evid["evidence_id"],
        polarity="cited_only",
        idempotency_key="l1",
        auto_local_support=False,
    )
    refreshed = claims.get_claim(claim["claim_id"])
    assert evid["evidence_id"] in refreshed["evidence_ids"]

    links = evidence.list_links_for_claim(program_id, claim["claim_id"])
    link_id = links[0]["link_id"]
    evidence.unlink_evidence(program_id, link_id, reason="test")
    after = claims.get_claim(claim["claim_id"])
    assert evid["evidence_id"] not in (after.get("evidence_ids") or [])


def test_rebuild_evidence_ids_from_links(tmp_path: Path) -> None:
    _, claims, evidence, _, _, program_id = _ledger_stack(tmp_path)
    claim = claims.propose_claim(
        program_id, statement="Rebuild.", idempotency_key="rb"
    )
    claim_id = claim["claim_id"]
    evid = evidence.create_evidence(
        program_id,
        kind="operator_upload",
        role_class="original",
        idempotency_key="rb-e",
        content_ref={"storage": "inline", "inline_text": "y"},
    )
    evidence.link_evidence(
        program_id,
        claim_id=claim_id,
        claim_version_id=claim["head_version_id"],
        evidence_id=evid["evidence_id"],
        polarity="supports",
        idempotency_key="rb-l",
        auto_local_support=False,
    )
                                              
    with claims.programs._lock:
        body = claims._read_claim_unlocked(claim_id)
        body["evidence_ids"] = ["evid-deadbeef000001"]
        atomic_write_json(claims._claim_path(claim_id), body)

    rebuilt = claims.rebuild_evidence_ids_cache_from_links(claim_id)
    assert evid["evidence_id"] in rebuilt["evidence_ids"]
    assert "evid-deadbeef000001" not in rebuilt["evidence_ids"]


def test_soft_dedup_disabled_two_claims_same_hash(tmp_path: Path) -> None:
    _, claims, _, _, _, program_id = _ledger_stack(tmp_path)
    stmt = "Identical hash body."
    a = claims.propose_claim(program_id, statement=stmt, idempotency_key="h:a")
    b = claims.propose_claim(program_id, statement=stmt, idempotency_key="h:b")
    assert a["claim_id"] != b["claim_id"]
    ha = claims.get_claim(a["claim_id"])["head_version"]["content_hash"]
    hb = claims.get_claim(b["claim_id"])["head_version"]["content_hash"]
    assert ha == hb


def test_concurrent_add_version_stale_entity_version(tmp_path: Path) -> None:
    _, claims, _, _, _, program_id = _ledger_stack(tmp_path)
    claim = claims.propose_claim(
        program_id, statement="Concurrent.", idempotency_key="cc"
    )
    claim_id = claim["claim_id"]
    barrier = threading.Barrier(2)
    errors: list[ProgramError] = []

    def worker(version_suffix: str) -> None:
        barrier.wait()
        try:
            claims.add_claim_version(
                claim_id,
                statement=f"Version {version_suffix}",
                idempotency_key=f"v{version_suffix}",
                expect_entity_version=1,
            )
        except ProgramError as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=("1",))
    t2 = threading.Thread(target=worker, args=("2",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert any(e.code == "concurrent_modification" for e in errors)
    final = claims.get_claim(claim_id)
    assert int(final["entity_version"]) >= 2


def test_verification_started_on_attempt_running(tmp_path: Path) -> None:
    _, claims, _, attempts, events, program_id = _ledger_stack(tmp_path)
    vtasks = VerificationTaskService(claims.programs, claims=claims)
    claim = claims.propose_claim(
        program_id, statement="Verify me.", idempotency_key="vs"
    )
    req = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        idempotency_key="vs-req",
        create_attempt=True,
        producer_attempt_id="att-producer0000001",
    )
    task = req["verification_task"]
    attempt = req.get("attempt")
    assert attempt is not None
    attempt_id = attempt["attempt_id"]
    attempts.transition(attempt_id, "starting", program_id=program_id, task_id=task["task_id"])
    attempts.transition(attempt_id, "running", program_id=program_id, task_id=task["task_id"])

    types = {
        e["event_type"]
        for e in events.list_events(program_id, limit=50)["events"]
    }
    assert "verification_started" in types

    attempts.transition(attempt_id, "running", program_id=program_id, task_id=task["task_id"])
    started = [
        e
        for e in events.list_events(program_id, limit=50)["events"]
        if e["event_type"] == "verification_started"
    ]
    assert len(started) == 1


def test_verification_failed_attempt_terminal_without_result(tmp_path: Path) -> None:
    _, claims, _, attempts, events, program_id = _ledger_stack(tmp_path)
    vtasks = VerificationTaskService(claims.programs, claims=claims)
    claim = claims.propose_claim(
        program_id, statement="Fail path.", idempotency_key="vf"
    )
    req = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        idempotency_key="vf-req",
        create_attempt=True,
        producer_attempt_id="att-producer0000002",
    )
    task = req["verification_task"]
    attempt = req.get("attempt")
    assert attempt is not None
    attempt_id = attempt["attempt_id"]
    attempts.transition(attempt_id, "starting", program_id=program_id, task_id=task["task_id"])
    attempts.transition(attempt_id, "running", program_id=program_id, task_id=task["task_id"])
    attempts.transition(attempt_id, "failed", program_id=program_id, task_id=task["task_id"])

    failed = [
        e
        for e in events.list_events(program_id, limit=50)["events"]
        if e["event_type"] == "verification_failed"
        and e.get("attempt_id") == attempt_id
    ]
    assert len(failed) == 1
    assert claims.get_claim(claim["claim_id"])["status"] == "Verification pending"


def test_interrupted_verification_retry_new_attempt(tmp_path: Path) -> None:
    _, claims, _, attempts, events, program_id = _ledger_stack(tmp_path)
    vtasks = VerificationTaskService(claims.programs, claims=claims)
    claim = claims.propose_claim(
        program_id, statement="Interrupt.", idempotency_key="int"
    )
    req = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        idempotency_key="int-req",
        create_attempt=True,
        producer_attempt_id="att-producer0000003",
    )
    task = req["verification_task"]
    first = req.get("attempt")
    assert first is not None
    attempts.transition(
        first["attempt_id"], "starting", program_id=program_id, task_id=task["task_id"]
    )
    attempts.transition(
        first["attempt_id"], "running", program_id=program_id, task_id=task["task_id"]
    )
    attempts.transition(
        first["attempt_id"], "interrupted", program_id=program_id, task_id=task["task_id"]
    )
    second = vtasks.bind_attempt(
        program_id,
        task["task_id"],
        assembled_context_digest="sha256:" + "a" * 64,
        verification_context_digest="sha256:" + "b" * 64,
        input_manifest={"coordination_mode": "independent_verification"},
    )
    attempts.transition(
        second["attempt_id"], "starting", program_id=program_id, task_id=task["task_id"]
    )
    attempts.transition(
        second["attempt_id"], "running", program_id=program_id, task_id=task["task_id"]
    )
    started = [
        e
        for e in events.list_events(program_id, limit=100)["events"]
        if e["event_type"] == "verification_started"
    ]
    assert len(started) == 2
    assert claims.get_claim(claim["claim_id"])["status"] != "Verified"


def test_adversarial_fabricated_evidence_link(tmp_path: Path) -> None:
    _, claims, evidence, _, _, program_id = _ledger_stack(tmp_path)
    claim = claims.propose_claim(
        program_id, statement="Adv.", idempotency_key="adv"
    )
    with pytest.raises(ProgramError) as exc:
        evidence.link_evidence(
            program_id,
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            evidence_id="evid-" + "f" * 16,
            polarity="supports",
            idempotency_key="adv-l",
        )
    assert exc.value.code == "evidence_not_found"