"""F4-3D — VerificationDecisionService authority + trust terminal paths."""

from __future__ import annotations

from pathlib import Path

import pytest

from programs.claims import ClaimStore
from programs.events import ProgramEventStore
from programs.independence import IndependenceAssessmentStore
from programs.store import ProgramError, ProgramStore
from programs.verification_decision import VerificationDecisionService
from programs.verification_result import VerificationResultStore
from programs.verification_task import VerificationTaskService
from programs.verifier_context import VerifierContextBuilder


def _pipeline(tmp_path: Path, *, finding: str = "support", mechanism: str = "mechanical_only"):
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="D", objective="obj")
    claims = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims)
    results = VerificationResultStore(programs)
    assessments = IndependenceAssessmentStore(programs)
    decisions = VerificationDecisionService(
        programs, claims=claims, results=results, assessments=assessments
    )
    claim = claims.propose_claim(
        prog["program_id"],
        statement="Deterministic claim under protocol P.",
        idempotency_key="propose",
    )
    out = vtasks.request_verification(
        prog["program_id"],
        claim["claim_id"],
        idempotency_key="verify",
        create_attempt=False,
        producer_attempt_id="att-producer0000001",
        allowed_mechanism_ids=[mechanism],
    )
    task = out["verification_task"]
    pkg = VerifierContextBuilder().build(
        program_id=prog["program_id"],
        task_id=task["task_id"],
        claim=claim,
        claim_version=claim["head_version"],
        task_metadata=task["metadata"],
        instructions=task.get("instructions"),
    )
    attempt = vtasks.bind_attempt(
        prog["program_id"],
        task["task_id"],
        assembled_context_digest=pkg.assembled_context_digest,
        verification_context_digest=pkg.verification_context_digest,
        input_manifest=pkg.input_manifest,
    )
    result = results.submit_result(
        program_id=prog["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_task_id=task["task_id"],
        verification_attempt_id=attempt["attempt_id"],
        mechanism_id=mechanism,
        finding=finding,
        evidence_considered=[]
        if mechanism == "mechanical_only"
        else [
            {
                "evidence_id": "evid-0123456789abcdef",
                "source_ids": ["esrc-0123456789abcdef"],
                "digests": ["sha256:" + ("cd" * 32)],
            }
        ],
        inputs_digest=pkg.verification_context_digest,
        assembled_context_digest=pkg.assembled_context_digest,
        input_manifest_digest=pkg.input_manifest_digest,
        idempotency_key=f"res:{finding}",
    )
    assessment = assessments.assess(
        program_id=prog["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_attempt_id=attempt["attempt_id"],
        verification_result_id=result["verification_result_id"],
        attempt=attempt,
        result=result,
        input_manifest=pkg.input_manifest,
        assembled_context_digest=pkg.assembled_context_digest,
        verification_context_digest=pkg.verification_context_digest,
        delivered_payload=pkg.allowed_payload,
        context_delivered=True,
        claim_version_content_hash=claim["head_version"]["content_hash"],
        producer_attempt_id="att-producer0000001",
        lineage={
            "provider": "scripted",
            "model_id": "det-1",
            "model_family_or_lineage": "deterministic",
            "gateway_identity": "local",
        },
        honesty_mechanism=mechanism,
    )
    results.attach_independence_assessment(
        result["verification_result_id"], assessment["independence_assessment_id"]
    )
    result = results.get_result(result["verification_result_id"])
    return programs, claims, decisions, claim, result, assessment, pkg


def test_verified_happy_path(tmp_path: Path) -> None:
    programs, claims, decisions, claim, result, assessment, pkg = _pipeline(tmp_path)
    assert assessment["overall"] == "PASS"
    decision = decisions.apply(
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        result_ids=[result["verification_result_id"]],
    )
    assert decision["to_status"] == "Verified"
    assert decision["actor"]["kind"] == "decision_service"
    updated = claims.get_claim(claim["claim_id"])
    assert updated["status"] == "Verified"
    assert updated["last_decision_id"] == decision["verification_decision_id"]
    events = ProgramEventStore(programs).list_events(claim["program_id"], limit=100)
    assert any(e["event_type"] == "claim_verified" for e in events["events"])


def test_replay_decision_idempotent(tmp_path: Path) -> None:
    _, claims, decisions, claim, result, _, _ = _pipeline(tmp_path)
    d1 = decisions.apply(
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        result_ids=[result["verification_result_id"]],
    )
    d2 = decisions.apply(
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        result_ids=[result["verification_result_id"]],
    )
    assert d1["verification_decision_id"] == d2["verification_decision_id"]
    assert claims.get_claim(claim["claim_id"])["status"] == "Verified"


def test_architect_cannot_mark_verified(tmp_path: Path) -> None:
    _, claims, _, claim, _, _, _ = _pipeline(tmp_path)
    with pytest.raises(ProgramError) as exc:
        claims.reject_status_write(
            claim["claim_id"], "Verified", actor={"actor_kind": "architect"}
        )
    assert exc.value.code == "architect_verified_forbidden"


def test_attempt_generic_cannot_mark_verified(tmp_path: Path) -> None:
    _, claims, _, claim, _, _, _ = _pipeline(tmp_path)
    with pytest.raises(ProgramError) as exc:
        claims.reject_status_write(
            claim["claim_id"],
            "Verified",
            actor={"actor_kind": "seat", "attempt_id": "att-0123456789abcdef"},
        )
    assert exc.value.code == "verified_forbidden"
    assert not hasattr(claims, "set_status")


def test_apply_decision_rejects_non_service_actor(tmp_path: Path) -> None:
    _, claims, _, claim, result, _, _ = _pipeline(tmp_path)
    with pytest.raises(ProgramError) as exc:
        claims.apply_verification_decision(
            {
                "verification_decision_id": "vdec-0123456789abcdef",
                "claim_id": claim["claim_id"],
                "claim_version_id": claim["head_version_id"],
                "from_status": "Verification pending",
                "to_status": "Verified",
                "actor": {"kind": "architect", "id": "arch-1"},
                "rationale": ["nope"],
            }
        )
    assert exc.value.code == "architect_verified_forbidden"


def test_force_flags_rejected(tmp_path: Path) -> None:
    _, claims, decisions, claim, result, _, _ = _pipeline(tmp_path)
    with pytest.raises(ProgramError) as exc:
        decisions.apply(
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            result_ids=[result["verification_result_id"]],
            force_to_status="Verified",
        )
    assert exc.value.code == "verified_forbidden"


def test_missing_assessment_cannot_verified(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="D", objective="obj")
    claims = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims)
    results = VerificationResultStore(programs)
    decisions = VerificationDecisionService(programs, claims=claims, results=results)
    claim = claims.propose_claim(prog["program_id"], statement="S", idempotency_key="p")
    out = vtasks.request_verification(
        prog["program_id"], claim["claim_id"], idempotency_key="v", create_attempt=False
    )
    task = out["verification_task"]
    pkg = VerifierContextBuilder().build(
        program_id=prog["program_id"],
        task_id=task["task_id"],
        claim=claim,
        claim_version=claim["head_version"],
        task_metadata=task["metadata"],
    )
    attempt = vtasks.bind_attempt(
        prog["program_id"],
        task["task_id"],
        assembled_context_digest=pkg.assembled_context_digest,
        verification_context_digest=pkg.verification_context_digest,
        input_manifest=pkg.input_manifest,
    )
    result = results.submit_result(
        program_id=prog["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_task_id=task["task_id"],
        verification_attempt_id=attempt["attempt_id"],
        mechanism_id="mechanical_only",
        finding="support",
        evidence_considered=[],
        inputs_digest=pkg.verification_context_digest,
        assembled_context_digest=pkg.assembled_context_digest,
        input_manifest_digest=pkg.input_manifest_digest,
        idempotency_key="r",
    )
    with pytest.raises(ProgramError) as exc:
        decisions.apply(
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            result_ids=[result["verification_result_id"]],
        )
    assert exc.value.code == "independence_not_passed"


def test_fail_assessment_cannot_verified(tmp_path: Path) -> None:
    programs, claims, decisions, claim, result, assessment, pkg = _pipeline(tmp_path)
    assessments = IndependenceAssessmentStore(programs)
    results = VerificationResultStore(programs)
    attempt = {
        "attempt_id": result["verification_attempt_id"],
        "seat_id": None,
        "run_id": None,
        "metadata": {
            "input_manifest": pkg.input_manifest,
            "verification": {
                "assembled_context_digest": pkg.assembled_context_digest,
                "producer_attempt_id": "att-producer0000001",
            },
        },
    }
    dirty = dict(pkg.allowed_payload)
    dirty["producer_answer"] = "leak"
    fail = assessments.assess(
        program_id=claim["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_attempt_id=result["verification_attempt_id"],
        verification_result_id=result["verification_result_id"],
        attempt=attempt,
        result=result,
        input_manifest=pkg.input_manifest,
        assembled_context_digest=pkg.assembled_context_digest,
        delivered_payload=dirty,
        context_delivered=True,
        claim_version_content_hash=claim["head_version"]["content_hash"],
        producer_attempt_id="att-producer0000001",
        honesty_mechanism="mechanical_only",
    )
    assert fail["overall"] == "FAIL"
                                                                                    
    from programs.verifier_context import digest_payload

    alt_digest = digest_payload({"alt": True, "fail": True})
    result2 = results.submit_result(
        program_id=claim["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_task_id=result["verification_task_id"],
        verification_attempt_id=result["verification_attempt_id"],
        mechanism_id="mechanical_only",
        finding="support",
        evidence_considered=[],
        inputs_digest=alt_digest,
        assembled_context_digest=pkg.assembled_context_digest,
        input_manifest_digest=pkg.input_manifest_digest,
        independence_assessment_id=fail["independence_assessment_id"],
        idempotency_key="res:fail",
    )
    with pytest.raises(ProgramError) as exc:
        decisions.apply(
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            result_ids=[result2["verification_result_id"]],
        )
    assert exc.value.code == "independence_not_passed"


def test_stale_version_rejected(tmp_path: Path) -> None:
    programs, claims, decisions, claim, result, _, _ = _pipeline(tmp_path)
                                                 
    v2 = claims.add_claim_version(
        claim["claim_id"],
        statement="Updated statement text.",
        idempotency_key="ver2",
    )
    with pytest.raises(ProgramError) as exc:
        decisions.apply(
            claim_id=claim["claim_id"],
            claim_version_id=v2["version"]["claim_version_id"],
            result_ids=[result["verification_result_id"]],
        )
    assert exc.value.code == "claim_version_mismatch"


def test_error_finding_not_verified(tmp_path: Path) -> None:
    _, claims, decisions, claim, result, _, _ = _pipeline(tmp_path, finding="error")
    with pytest.raises(ProgramError) as exc:
        decisions.apply(
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            result_ids=[result["verification_result_id"]],
        )
    assert exc.value.code == "verification_incomplete"
    assert claims.get_claim(claim["claim_id"])["status"] == "Verification pending"


def test_refuted_and_inconclusive_paths(tmp_path: Path) -> None:
    _, claims, decisions, claim, result, _, _ = _pipeline(tmp_path, finding="refute")
    decision = decisions.apply(
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        result_ids=[result["verification_result_id"]],
    )
    assert decision["to_status"] == "Refuted"
    assert claims.get_claim(claim["claim_id"])["status"] == "Refuted"

                        
    programs = ProgramStore(tmp_path / "inc")
    prog = programs.create_program(title="I", objective="o")
    claims2 = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims2)
    results = VerificationResultStore(programs)
    assessments = IndependenceAssessmentStore(programs)
    decisions2 = VerificationDecisionService(
        programs, claims=claims2, results=results, assessments=assessments
    )
    claim2 = claims2.propose_claim(prog["program_id"], statement="S2", idempotency_key="p")
    out = vtasks.request_verification(
        prog["program_id"], claim2["claim_id"], idempotency_key="v", create_attempt=False
    )
    task = out["verification_task"]
    pkg = VerifierContextBuilder().build(
        program_id=prog["program_id"],
        task_id=task["task_id"],
        claim=claim2,
        claim_version=claim2["head_version"],
        task_metadata=task["metadata"],
    )
    attempt = vtasks.bind_attempt(
        prog["program_id"],
        task["task_id"],
        assembled_context_digest=pkg.assembled_context_digest,
        verification_context_digest=pkg.verification_context_digest,
        input_manifest=pkg.input_manifest,
    )
    result2 = results.submit_result(
        program_id=prog["program_id"],
        claim_id=claim2["claim_id"],
        claim_version_id=claim2["head_version_id"],
        verification_task_id=task["task_id"],
        verification_attempt_id=attempt["attempt_id"],
        mechanism_id="mechanical_only",
        finding="insufficient_evidence",
        evidence_considered=[],
        inputs_digest=pkg.verification_context_digest,
        assembled_context_digest=pkg.assembled_context_digest,
        input_manifest_digest=pkg.input_manifest_digest,
        idempotency_key="r",
    )
                                                             
    d = decisions2.apply(
        claim_id=claim2["claim_id"],
        claim_version_id=claim2["head_version_id"],
        result_ids=[result2["verification_result_id"]],
    )
    assert d["to_status"] == "Inconclusive"
