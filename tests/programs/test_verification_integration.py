"""verification Lead — end-to-end verification domain workflow + authority regression."""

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


def test_e2e_claim_to_verified_with_events(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="E2E", objective="Prove IV path")
    program_id = prog["program_id"]
    claims = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims)
    results = VerificationResultStore(programs)
    assessments = IndependenceAssessmentStore(programs)
    decisions = VerificationDecisionService(
        programs, claims=claims, results=results, assessments=assessments
    )

    claim = claims.propose_claim(
        program_id,
        statement="Scripted verifier confirms statement under protocol P.",
        idempotency_key="e2e:propose",
        created_by={"actor_kind": "operator"},
    )
    assert claim["status"] == "Proposed"

    req = vtasks.request_verification(
        program_id,
        claim["claim_id"],
        idempotency_key="e2e:verify",
        create_attempt=False,
        producer_attempt_id="att-producer0000001",
        requested_by={"kind": "operator", "id": "op-1"},
    )
    assert req["claim"]["status"] == "Verification pending"
    task = req["verification_task"]

    pkg = VerifierContextBuilder().build(
        program_id=program_id,
        task_id=task["task_id"],
        claim=claim,
        claim_version=claim["head_version"],
        task_metadata=task["metadata"],
        instructions=task.get("instructions"),
        program_objective=prog.get("objective"),
    )
    assert pkg.delivered is True

    attempt = vtasks.bind_attempt(
        program_id,
        task["task_id"],
        assembled_context_digest=pkg.assembled_context_digest,
        verification_context_digest=pkg.verification_context_digest,
        input_manifest=pkg.input_manifest,
    )
    assert attempt["metadata"]["input_manifest"]["coordination_mode"] == (
        "independent_verification"
    )

    result = results.submit_result(
        program_id=program_id,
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
        idempotency_key="e2e:result",
    )
                                       
    assert claims.get_claim(claim["claim_id"])["status"] == "Verification pending"

    assessment = assessments.assess(
        program_id=program_id,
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
            "model_id": "det-checker",
            "model_family_or_lineage": "deterministic",
            "gateway_identity": "local",
        },
        honesty_mechanism="mechanical_only",
        honesty_classification="deterministic_local_check",
    )
    assert assessment["overall"] == "PASS"
    results.attach_independence_assessment(
        result["verification_result_id"], assessment["independence_assessment_id"]
    )

    decision = decisions.apply(
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        result_ids=[result["verification_result_id"]],
    )
    assert decision["to_status"] == "Verified"
    final = claims.get_claim(claim["claim_id"])
    assert final["status"] == "Verified"
    assert final["last_decision_id"] == decision["verification_decision_id"]

    events = ProgramEventStore(programs).list_events(program_id, limit=200)
    types = [e["event_type"] for e in events["events"]]
    for required in (
        "claim_proposed",
        "claim_verification_requested",
        "verification_completed",
        "verification_independence_assessed",
        "claim_verified",
    ):
        assert required in types, f"missing event {required} in {types}"


def test_contested_on_conflicting_findings(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="C", objective="o")
    claims = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims)
    results = VerificationResultStore(programs)
    assessments = IndependenceAssessmentStore(programs)
    decisions = VerificationDecisionService(
        programs, claims=claims, results=results, assessments=assessments
    )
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

    def _result(finding: str, key: str) -> dict:
        from programs.verifier_context import digest_payload

        # Distinct inputs_digest per finding so idempotency does not collapse rows.
        inputs = digest_payload({"finding": finding, "key": key})
        return results.submit_result(
            program_id=prog["program_id"],
            claim_id=claim["claim_id"],
            claim_version_id=claim["head_version_id"],
            verification_task_id=task["task_id"],
            verification_attempt_id=attempt["attempt_id"],
            mechanism_id="mechanical_only",
            finding=finding,
            evidence_considered=[],
            inputs_digest=inputs,
            assembled_context_digest=pkg.assembled_context_digest,
            input_manifest_digest=pkg.input_manifest_digest,
            idempotency_key=key,
        )

    r_support = _result("support", "rs")
    r_refute = _result("refute", "rr")
    decision = decisions.apply(
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        result_ids=[r_support["verification_result_id"], r_refute["verification_result_id"]],
    )
    assert decision["to_status"] == "Contested"
    assert claims.get_claim(claim["claim_id"])["status"] == "Contested"


def test_no_verified_bypass_surfaces(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="X", objective="o")
    claims = ClaimStore(programs)
    claim = claims.propose_claim(prog["program_id"], statement="S", idempotency_key="p")
    assert not hasattr(claims, "set_status")
    assert not hasattr(claims, "force_status")
    with pytest.raises(ProgramError) as exc:
        claims.apply_verification_decision(
            {
                "verification_decision_id": "vdec-0123456789abcdef",
                "claim_id": claim["claim_id"],
                "claim_version_id": claim["head_version_id"],
                "from_status": "Proposed",
                "to_status": "Verified",
                "actor": {"kind": "system", "id": "not-decision-service"},
                "authorized": True,
                "force_status": True,
            }
        )
    assert exc.value.code == "verified_forbidden"
