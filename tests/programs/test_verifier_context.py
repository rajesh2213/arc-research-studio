"""F4-3B — Verifier context builder + digest of exact delivered payload."""

from __future__ import annotations

from pathlib import Path

from programs.claims import ClaimStore
from programs.store import ProgramStore
from programs.verifier_context import (
    FORBIDDEN_CONTEXT_KEYS,
    VerifierContextBuilder,
    digest_payload,
)


def test_allowed_context_digest_is_exact_payload(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="C", objective="obj")
    claims = ClaimStore(programs)
    claim = claims.propose_claim(
        prog["program_id"],
        statement="Hybrid retrieval improves recall.",
        idempotency_key="k",
    )
    version = claim["head_version"]
    task_id = "task-0123456789abcdef"
    meta = {
        "purpose": "verification",
        "claim_id": claim["claim_id"],
        "claim_version_id": version["claim_version_id"],
        "verification_mode": "support_check",
        "allowed_evidence_source_ids": ["esrc-0123456789abcdef"],
        "allowed_mechanism_ids": ["citation_or_source_check"],
        "independence_policy_id": "iv-policy-v1",
        "independence_policy_version": "1.0.0",
        "exclude_original_attempt_outputs": True,
        "allow_prior_results": False,
        "producer_attempt_id": "att-producer0000001",
    }
    pkg = VerifierContextBuilder().build(
        program_id=prog["program_id"],
        task_id=task_id,
        claim=claim,
        claim_version=version,
        task_metadata=meta,
        instructions="Check citations only.",
        permitted_evidence_summaries=[
            {
                "evidence_id": "evid-0123456789abcdef",
                "source_ids": ["esrc-0123456789abcdef"],
                "content_digest": "sha256:" + ("ab" * 32),
                "role_class": "original",
            }
        ],
        program_objective="obj",
    )
    assert pkg.delivered is True
    assert pkg.assembled_context_digest == digest_payload(pkg.allowed_payload)
    assert "producer_answer" not in pkg.allowed_payload
    assert "claim_ledger" not in pkg.allowed_payload
    assert pkg.input_manifest["coordination_mode"] == "independent_verification"
    assert pkg.input_manifest["verification"]["exclude_producer_answer"] is True
    assert pkg.input_manifest["isolated"]["peer_claims"] is False
                                                                                          
    assert "producer_attempt_id" not in pkg.allowed_payload
    assert pkg.input_manifest["verification"]["producer_attempt_id"] == "att-producer0000001"


def test_forbidden_extra_key_blocks_delivery(tmp_path: Path) -> None:
    programs = ProgramStore(tmp_path)
    prog = programs.create_program(title="C", objective="obj")
    claims = ClaimStore(programs)
    claim = claims.propose_claim(
        prog["program_id"], statement="S", idempotency_key="k"
    )
    pkg = VerifierContextBuilder().build(
        program_id=prog["program_id"],
        task_id="task-0123456789abcdef",
        claim=claim,
        claim_version=claim["head_version"],
        task_metadata={
            "purpose": "verification",
            "claim_id": claim["claim_id"],
            "claim_version_id": claim["head_version_id"],
            "verification_mode": "support_check",
            "allowed_evidence_source_ids": [],
            "allowed_mechanism_ids": ["mechanical_only"],
            "independence_policy_id": "iv-policy-v1",
            "independence_policy_version": "1.0.0",
        },
        extra_payload={"producer_answer": "the original conclusion"},
    )
    assert pkg.delivered is False
    assert any("forbidden" in r for r in pkg.denial_reasons)
    assert pkg.allowed_payload == {}


def test_forbidden_keys_constant_covers_peers_and_ledger() -> None:
    for key in (
        "peer_attempt_outputs",
        "claim_ledger",
        "architect_synthesis",
        "producer_reasoning",
    ):
        assert key in FORBIDDEN_CONTEXT_KEYS
