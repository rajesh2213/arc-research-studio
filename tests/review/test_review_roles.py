"""RV-01 role contracts, RV-02 checkable critiques, RV-03 disagreements."""

from __future__ import annotations

from typing import Any

from agents.decision_record import Dependency
from agents.research_report import assemble_research_report
from capabilities.invocation import BoundCapability, CapabilityInvoker
from review.contracts import ROLE_IDS, apply_evidence_view, role_contract, role_ledger_entry
from review.critiques import check_critique, proposed_counterexample
from review.disagreement import Position, record_disagreement, unresolved_disagreements


def test_each_role_receives_only_its_evidence_view() -> None:
    bundle = {
        "question": "Q",
        "evidence": [{"id": "e1"}],
        "citations": ["c1"],
        "candidates": [{"id": "m1"}],
        "baselines": ["b1"],
        "assumptions": ["a1"],
        "checks": [],
        "counterexamples": [],
        "metrics": {},
        "claims": [],
        "gaps": [],
    }
    for role_id in ROLE_IDS:
        contract = role_contract(role_id)
        view = apply_evidence_view(role_id, bundle)
        assert set(view) <= set(contract.evidence_view)
        assert "secret" not in view


def test_same_model_roles_are_marked_not_independent() -> None:
    generator = [
        Dependency(kind="model", identity="lab/local-7b"),
        Dependency(kind="evidence_view", identity="shared"),
    ]
    entry = role_ledger_entry(
        role_id="methodological_critic",
        generator=generator,
        model_identity="local-7b",
        provider="lab",
        findings=["baseline missing"],
        outcome="objection",
        artifacts_reviewed=["candidate-1"],
    )
    assert entry.independence == "not_independent"
    assert any("same model" in item.lower() or "Shares" in item for item in entry.independence_basis)


def test_a_checked_counterexample_refutes_a_flawed_candidate() -> None:
    def checker(payload: dict[str, Any]) -> dict[str, Any]:
        return {"counterexample_holds": payload.get("n", 0) < 0, "observed": payload}

    proposal = proposed_counterexample(
        critique_id="critique-1",
        candidate_id="candidate-sort",
        claim="sort always returns ascending values",
        input={"n": -1},
        expected_failure="negative length is rejected",
        capability_id="demo:counterexample",
    )
    result = check_critique(
        proposal,
        invoker=CapabilityInvoker(),
        bound=BoundCapability(
            capability_id="demo:counterexample",
            version="1.0.0",
            handler=checker,
            capability_class="computation",
        ),
    )
    assert result.status == "refuted_candidate" and result.verified is True
    assert result.capability_envelope and result.capability_envelope["ok"] is True


def test_an_uncheckable_critique_stays_unresolved() -> None:
    proposal = proposed_counterexample(
        critique_id="critique-2",
        candidate_id="candidate-sort",
        claim="sort is optimal",
        input={"n": 3},
        expected_failure="unknown",
        capability_id="demo:missing",
    )
    result = check_critique(
        proposal,
        invoker=CapabilityInvoker(),
        bound=BoundCapability(
            capability_id="demo:other",
            version="1.0.0",
            handler=lambda payload: payload,
            capability_class="computation",
        ),
    )
    assert result.status == "unresolved" and result.unresolved is True and result.verified is False


def test_disagreements_are_retained_without_a_majority_vote() -> None:
    record = record_disagreement(
        disagreement_id="dis-1",
        subject_id="claim-1",
        positions=[
            Position(
                reviewer_id="role:methodological_critic",
                role_id="methodological_critic",
                claim="baseline is inadequate",
                evidence_refs=["baseline"],
                independence="not_independent",
                independence_basis=["shared model"],
            ),
            Position(
                reviewer_id="role:evidence_auditor",
                role_id="evidence_auditor",
                claim="baseline is adequate for the fixture",
                evidence_refs=["fixture"],
                independence="not_independent",
                independence_basis=["shared model"],
            ),
        ],
        proposals=[{"proposal_id": "p1", "kind": "mechanical_check"}],
        executed_proposal_ids=set(),
    )
    assert record.status == "conflicting"
    assert record.unresolved_proposals == ["p1"]
    assert unresolved_disagreements([record]) == [record]


def test_the_report_surfaces_review_records_without_inventing_independence() -> None:
    report = assemble_research_report(
        project="lab",
        status={"run_id": "run-review0001", "lifecycle": "completed", "state": "completed", "stage": "finish", "stop_reason": "no_actionable_tasks"},
        stored={"run_id": "run-review0001", "question": "Compare LoRA and QLoRA", "lifecycle": "completed", "stage": "finish", "stop_reason": "no_actionable_tasks"},
        artifacts={
            "independent_review": {
                "roles": [{"role_id": "methodological_critic", "independence": "not_independent"}],
                "critiques": [{"critique_id": "critique-1", "status": "unresolved"}],
                "disagreements": [{"disagreement_id": "dis-1", "status": "conflicting"}],
                "independent_provider_review": False,
                "human_review": False,
            }
        },
        checkpoint=None,
        events=[],
    )
    review = report["independent_review"]
    assert review["performed"] is True
    assert review["independent_provider_review"] is False
    assert review["human_review"] is False
    assert "not independent" in review["note"].lower()
    empty = assemble_research_report(
        project="lab",
        status={"run_id": "run-review0002", "lifecycle": "completed", "state": "completed"},
        stored={"run_id": "run-review0002", "question": "Q", "lifecycle": "completed"},
        artifacts={},
        checkpoint=None,
        events=[],
    )
    assert empty["independent_review"]["performed"] is False
