"""F4-3A — VerificationTask / VerificationResult domain tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from programs.claims import ClaimStore
from programs.events import ProgramEventStore
from programs.store import ProgramError, ProgramStore
from programs.verification_result import VerificationResultStore
from programs.verification_task import (
    VerificationTaskService,
    is_verification_task,
    validate_verification_metadata,
)
from programs.verifier_context import digest_payload


def _setup(tmp_path: Path):
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="V", objective="verify")
    claims = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims)
    results = VerificationResultStore(programs)
    return programs, claims, vtasks, results, prog["program_id"]


def test_verification_task_metadata_and_request(tmp_path: Path) -> None:
    programs, claims, vtasks, results, program_id = _setup(tmp_path)
    claim = claims.propose_claim(
        program_id,
        statement="Alpha improves beta under protocol P.",
        idempotency_key="propose:a",
    )
    out = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        idempotency_key="verify:a",
        create_attempt=True,
    )
    task = out["verification_task"]
    assert is_verification_task(task)
    assert task["metadata"]["purpose"] == "verification"
    assert "kind" not in task["metadata"]
    assert out["claim"]["status"] == "Verification pending"
    assert out["claim"]["active_verification_task_id"] == task["task_id"]
    assert out["attempt"] is not None
    assert out["attempt"]["metadata"]["verification"]["claim_id"] == claim["claim_id"]

    # Idempotent request
    out2 = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        idempotency_key="verify:a",
    )
    assert out2["verification_task"]["task_id"] == task["task_id"]

    events = ProgramEventStore(programs).list_events(program_id, limit=50)
    types = [e["event_type"] for e in events["events"]]
    assert "claim_verification_requested" in types


def test_metadata_kind_forbidden(tmp_path: Path) -> None:
    with pytest.raises(ProgramError):
        validate_verification_metadata(
            {
                "purpose": "verification",
                "kind": "verification",
                "claim_id": "claim-0123456789abcdef",
                "claim_version_id": "cver-0123456789abcdef",
                "verification_mode": "support_check",
                "verification_request_id": "vreq-0123456789abcdef",
                "allowed_evidence_source_ids": [],
                "allowed_mechanism_ids": ["mechanical_only"],
                "independence_policy_id": "iv-policy-v1",
                "independence_policy_version": "1.0.0",
                "requested_by": {"kind": "operator", "id": "op"},
                "idempotency_key": "k",
            }
        )


def test_result_submit_idempotent_no_status_change(tmp_path: Path) -> None:
    programs, claims, vtasks, results, program_id = _setup(tmp_path)
    claim = claims.propose_claim(
        program_id, statement="Stmt", idempotency_key="p1"
    )
    out = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        idempotency_key="v1",
        create_attempt=True,
    )
    attempt = out["attempt"]
    dig = digest_payload({"x": 1})
    r1 = results.submit_result(
        program_id=program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_task_id=out["verification_task"]["task_id"],
        verification_attempt_id=attempt["attempt_id"],
        mechanism_id="mechanical_only",
        finding="support",
        evidence_considered=[],
        inputs_digest=dig,
        assembled_context_digest=dig,
        input_manifest_digest=dig,
        idempotency_key="res:1",
    )
    assert r1["verification_result_id"].startswith("vres-")
    r2 = results.submit_result(
        program_id=program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_task_id=out["verification_task"]["task_id"],
        verification_attempt_id=attempt["attempt_id"],
        mechanism_id="mechanical_only",
        finding="support",
        evidence_considered=[],
        inputs_digest=dig,
        assembled_context_digest=dig,
        input_manifest_digest=dig,
        idempotency_key="res:1",
    )
    assert r1["verification_result_id"] == r2["verification_result_id"]
                                         
    assert claims.get_claim(claim["claim_id"])["status"] == "Verification pending"

    events = ProgramEventStore(programs).list_events(program_id, limit=50)
    assert any(e["event_type"] == "verification_completed" for e in events["events"])


def test_result_error_emits_failed_event(tmp_path: Path) -> None:
    programs, claims, vtasks, results, program_id = _setup(tmp_path)
    claim = claims.propose_claim(program_id, statement="S", idempotency_key="p")
    out = vtasks.request_verification(
        program_id, claim["claim_id"], idempotency_key="v", create_attempt=True
    )
    dig = digest_payload({"e": True})
    results.submit_result(
        program_id=program_id,
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_task_id=out["verification_task"]["task_id"],
        verification_attempt_id=out["attempt"]["attempt_id"],
        mechanism_id="mechanical_only",
        finding="error",
        evidence_considered=[],
        inputs_digest=dig,
        assembled_context_digest=dig,
        input_manifest_digest=dig,
        idempotency_key="res:err",
    )
    events = ProgramEventStore(programs).list_events(program_id, limit=50)
    assert any(e["event_type"] == "verification_failed" for e in events["events"])
