""": Independent verification and scientific honesty enforcement.

Exit criterion: mislabelled independence cannot ship through tests.
"""

from __future__ import annotations

import pytest

from agents.chat_research import chat_run_outcome_summary
from agents.iv_independence import SAME_MODEL_SELF_CRITIQUE, classify_independence
from agents.research_report import assemble_research_report
from contracts.feature_flags import UniversalEngineFlags
from packs.invention.discovery_gate import may_advertise_discovery
from verification.chat_summary import chat_honesty_summary, first_class_outcome_paths
from verification.discovery_ads import may_advertise_discovery as wired_discovery
from verification.discovery_ads import may_advertise_independence
from verification.honesty import (
    HonestyViolation,
    assert_no_mislabelled_independence,
    enforce_conclusion_status,
    enforce_evidence_class,
    enforce_independence_honesty,
)
from verification.independence_gate import gate_independence, labels_match_mechanism


def test_same_model_critique_is_never_scientific_iv() -> None:
    independence = classify_independence(
        verifier_type="llm_critique",
        same_model_as_producer=True,
    )
    assert independence["classification"] == SAME_MODEL_SELF_CRITIQUE
    assert independence["is_independent_scientific_verification"] is False


def test_ci_fails_when_same_model_labelled_independent() -> None:
    """Exit criterion: mislabelled independence must fail CI."""
    bad = {
        "independence": {
            "classification": SAME_MODEL_SELF_CRITIQUE,
            "is_independent_scientific_verification": True,
            "verifier_type": "llm_critique",
            "same_model_as_producer": True,
        },
        "labels": ["independent verification"],
    }
    result = enforce_independence_honesty(bad)
    assert result["ok"] is False
    assert any("same_model" in v or "mislabelled_independence" in v for v in result["violations"])
    with pytest.raises(HonestyViolation):
        assert_no_mislabelled_independence(bad)


def test_same_model_with_forbidden_label_fails_without_true_flag() -> None:
    bad = {
        "independence": {
            "classification": SAME_MODEL_SELF_CRITIQUE,
            "is_independent_scientific_verification": False,
            "verifier_type": "llm_critique",
            "same_model_as_producer": True,
        },
        "labels": ["Independent verification complete"],
    }
    result = enforce_independence_honesty(bad)
    assert result["ok"] is False
    assert any("forbidden_independence_label" in v for v in result["violations"])


def test_honest_same_model_record_passes() -> None:
    good = {
        "independence": classify_independence(
            verifier_type="llm_critique",
            same_model_as_producer=True,
        ),
        "labels": ["same-model critique", "not independent"],
    }
    result = enforce_independence_honesty(good)
    assert result["ok"] is True
    assert_no_mislabelled_independence(good)


def test_gate_independence_labels_match_mechanism() -> None:
    gated = gate_independence(
        verifier_type="llm_critique",
        same_model_as_producer=True,
        labels=["independent verification"],
    )
    assert gated["ok"] is False
    assert gated["mechanism"] == "same_model_critique"

    match = labels_match_mechanism(
        classification=SAME_MODEL_SELF_CRITIQUE,
        labels=["same-model critique"],
    )
    assert match["ok"] is True


def test_evidence_class_and_conclusion_enforcement() -> None:
    assert enforce_evidence_class("mathematical_derivation")["ok"] is True
    assert enforce_evidence_class("not_a_real_class")["ok"] is False

    overclaim = enforce_conclusion_status(
        evidence_classes=["inference"],
        declared_status="supported",
        is_inference=True,
    )
    assert overclaim["ok"] is False

    ok = enforce_conclusion_status(
        evidence_classes=["mathematical_derivation"],
        declared_status="partially_supported",
    )
    assert ok["ok"] is True


def test_independence_advertising_denied_when_flag_off() -> None:
    flags = UniversalEngineFlags(independent_verification_claims_enabled=False)
    assert flags.independent_verification_claims_enabled is False
    refused = may_advertise_independence(
        independence=classify_independence(
            verifier_type="deterministic_local_check",
            deterministic=True,
        ),
        flags=flags,
    )
    assert refused["allowed"] is False
    assert refused["code"] == "independence_advertising_forbidden"


def test_independence_advertising_still_refuses_same_model_when_flag_on() -> None:
    flags = UniversalEngineFlags(independent_verification_claims_enabled=True)
    refused = may_advertise_independence(
        independence=classify_independence(
            verifier_type="same_model_self_critique",
            deterministic=False,
        ),
        flags=flags,
    )
    assert refused["allowed"] is False
    assert refused["code"] == "independence_advertising_forbidden"


def test_discovery_wired_to_protocol_readiness(tmp_path) -> None:
    from verification.independence_product import register_claim_allowlist_entry

    independence = {
        "independence_mechanism": "human_attestation",
        "preregistration_fingerprint": "b" * 64,
        "held_out_evaluation_record": True,
        "owner_allows_discovery_advertising": True,
    }
                                                            
    assert may_advertise_discovery(independence_evidence=independence)["allowed"] is True

    blocked = wired_discovery(
        independence_evidence=independence,
        protocol_readiness={"status": "awaiting_independent_review"},
        claim_id="claim-demo",
    )
    assert blocked["allowed"] is False
    assert blocked["code"] == "discovery_protocol_not_ready"

                                                                      
    not_listed = wired_discovery(
        independence_evidence=independence,
        protocol_readiness={"status": "ready_for_authorized_evaluation"},
        claim_id="claim-demo",
        allowlist_path=tmp_path / "allowlist.json",
    )
    assert not_listed["allowed"] is False
    assert not_listed["code"] == "discovery_claim_not_allowlisted"

    allow_path = tmp_path / "allowlist.json"
    register_claim_allowlist_entry(
        claim_id="claim-demo",
        independence_evidence=independence,
        audit_ref="test",
        path=allow_path,
    )
    ready = wired_discovery(
        independence_evidence=independence,
        protocol_readiness={"status": "ready_for_authorized_evaluation"},
        claim_id="claim-demo",
        allowlist_path=allow_path,
    )
    assert ready["allowed"] is True
    assert ready["wired_to_discovery_protocol"] is True

    via_pack = may_advertise_discovery(
        independence_evidence=independence,
        protocol_readiness={"status": "not_ready"},
    )
    assert via_pack["allowed"] is False


def test_chat_negative_paths_are_first_class() -> None:
    catalog = first_class_outcome_paths()
    assert "insufficient_evidence" in catalog["paths"]
    assert "inconclusive" in catalog["nonpositive_first_class"]
    assert "contradicted" in catalog["nonpositive_first_class"]

    for status in ("contradicted", "inconclusive", "insufficient_evidence", "negative"):
        summary = chat_honesty_summary(support_status=status, discovery_allowed=False)
        assert summary["first_class"] is True
        assert summary["nonpositive"] is True
        assert summary["is_independent_scientific_verification"] is False
        assert "discovery" in summary["chat_text"].lower() or "breakthrough" in summary["chat_text"].lower()

    via_chat = chat_run_outcome_summary(
        disposition="not_evaluated",
        independence={"classification": SAME_MODEL_SELF_CRITIQUE},
    )
    assert via_chat["outcome_path"] == "not_evaluated"
    assert via_chat["first_class"] is True


def test_research_report_carries_scientific_honesty_stamp() -> None:
    report = assemble_research_report(
        project="honesty-demo",
        status={
            "run_id": "run-honesty01",
            "lifecycle": "completed",
            "state": "completed",
            "stop_reason": "no_actionable_tasks",
        },
        stored={
            "run_id": "run-honesty01",
            "question": "Does same-model critique count as IV?",
            "created_at": "2026-11-06T00:00:00Z",
        },
        checkpoint={},
        artifacts={},
        events=[],
    )
    honesty = report["scientific_honesty"]
    assert honesty["schema"] == "scientific_honesty_v1"
    assert honesty["independent_verification_claims_allowed"] is False
    assert honesty["policy"]["same_model_is_not_independent"] is True
    assert honesty["chat_summary"]["first_class"] is True
    assert honesty["independence_advertising"]["allowed"] is False
    assert "Scientific honesty" in report["export"]["markdown"]
    assert report["product_surface"]["verification_independence_overclaim"] is False
