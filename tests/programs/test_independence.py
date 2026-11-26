"""F4-3C — IndependenceAssessment machine checks."""

from __future__ import annotations

from pathlib import Path

from programs.claims import ClaimStore
from programs.independence import IndependenceAssessmentStore
from programs.store import ProgramStore
from programs.verification_result import VerificationResultStore
from programs.verification_task import VerificationTaskService
from programs.verifier_context import VerifierContextBuilder, digest_payload


def _fixture(tmp_path: Path):
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="I", objective="obj")
    claims = ClaimStore(programs)
    vtasks = VerificationTaskService(programs, claims=claims)
    results = VerificationResultStore(programs)
    assessments = IndependenceAssessmentStore(programs)
    claim = claims.propose_claim(
        prog["program_id"],
        statement="X causes Y under protocol Z.",
        idempotency_key="p",
    )
    out = vtasks.request_verification(
        prog["program_id"],
        claim["claim_id"],
        idempotency_key="v",
        create_attempt=False,
        producer_attempt_id="att-producer0000001",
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
    return programs, claims, results, assessments, claim, task, attempt, pkg


def test_pass_requires_delivered_context_not_id_divergence(tmp_path: Path) -> None:
    programs, claims, results, assessments, claim, task, attempt, pkg = _fixture(tmp_path)
    result = results.submit_result(
        program_id=claim["program_id"],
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
        idempotency_key="r1",
    )
    a = assessments.assess(
        program_id=claim["program_id"],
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
        honesty_classification="deterministic_local_check",
        honesty_mechanism="mechanical_only",
    )
    assert a["overall"] == "PASS"
    assert a["id_divergence"]["attempt_id_differs_from_producer"] is True
                                     
    a2 = assessments.assess(
        program_id=claim["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_attempt_id=attempt["attempt_id"],
        verification_result_id=result["verification_result_id"],
        attempt=attempt,
        result=result,
        input_manifest=pkg.input_manifest,
        assembled_context_digest=pkg.assembled_context_digest,
        delivered_payload=pkg.allowed_payload,
        context_delivered=True,
        claim_version_content_hash=claim["head_version"]["content_hash"],
        producer_attempt_id="att-producer0000001",
        lineage={"provider": "scripted", "model_id": "det-1"},
        honesty_mechanism="mechanical_only",
    )
    assert a2["independence_assessment_id"] != a["independence_assessment_id"]


def test_id_divergence_alone_not_pass(tmp_path: Path) -> None:
    programs, claims, results, assessments, claim, task, attempt, pkg = _fixture(tmp_path)
                                                                             
    a = assessments.assess(
        program_id=claim["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_attempt_id=attempt["attempt_id"],
        attempt=attempt,
        input_manifest=None,
        assembled_context_digest=None,
        delivered_payload=None,
        context_delivered=False,
        producer_attempt_id="att-producer0000001",
    )
    assert a["overall"] != "PASS"
    assert a["overall"] in {"FAIL", "INCONCLUSIVE"}


def test_contamination_fails(tmp_path: Path) -> None:
    programs, claims, results, assessments, claim, task, attempt, pkg = _fixture(tmp_path)
    dirty = dict(pkg.allowed_payload)
    dirty["producer_answer"] = "original conclusion"
    a = assessments.assess(
        program_id=claim["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_attempt_id=attempt["attempt_id"],
        attempt=attempt,
        input_manifest=pkg.input_manifest,
        assembled_context_digest=digest_payload(dirty),
        delivered_payload=dirty,
        context_delivered=True,
        claim_version_content_hash=claim["head_version"]["content_hash"],
        producer_attempt_id="att-producer0000001",
        honesty_mechanism="mechanical_only",
    )
    assert a["overall"] == "FAIL"
    assert a["dimensions"]["prior_conclusion_exposure"]["status"] == "FAIL"


def test_same_model_critique_fails(tmp_path: Path) -> None:
    programs, claims, results, assessments, claim, task, attempt, pkg = _fixture(tmp_path)
    a = assessments.assess(
        program_id=claim["program_id"],
        claim_id=claim["claim_id"],
        claim_version_id=claim["head_version_id"],
        verification_attempt_id=attempt["attempt_id"],
        attempt=attempt,
        input_manifest=pkg.input_manifest,
        assembled_context_digest=pkg.assembled_context_digest,
        delivered_payload=pkg.allowed_payload,
        context_delivered=True,
        claim_version_content_hash=claim["head_version"]["content_hash"],
        producer_attempt_id="att-producer0000001",
        honesty_classification="same_model_self_critique",
        honesty_mechanism="same_model_critique",
    )
    assert a["overall"] == "FAIL"
