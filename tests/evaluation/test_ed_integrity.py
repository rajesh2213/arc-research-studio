"""ED-02..ED-05 integrity machinery. Synthetic fixtures are not real research verification."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from evaluation.discovery_protocol import EvaluationProtocol, ProtocolError, load_protocol, preregister
from evaluation.ed_integrity import (
    HeldOutCustodyRecord,
    ProtocolDecisionCapture,
    REAL_PROTOCOL_PATH,
    active_verifications,
    custody_blocks_evaluation,
    dataset_fingerprint,
    development_verification_summary,
    evaluation_evidence_for_report,
    evaluation_lifecycle,
    held_out_leakage_rules,
    published_value_targets,
    record_development_verification,
    refuse_incomplete_preregistration,
    unresolved_owner_decisions,
    validate_decision_capture,
    verification_still_binds,
)
from science.d3_problem_set import load_problem_set
from tests.evaluation.protocol_fixtures import held_out, protocol, protocol_data


def test_published_targets_bind_to_frozen_development_fingerprint() -> None:
    dataset = load_problem_set()
    targets = published_value_targets(dataset)
    assert len(targets) == 25
    assert all(item.dataset_fingerprint == dataset_fingerprint(dataset) for item in targets)
    assert dataset.authorship.author == "coding assistant (ARC development session)"


def test_author_cannot_independently_verify_own_values() -> None:
    target = published_value_targets()[0]
    author = load_problem_set().authorship.author
    with pytest.raises(ProtocolError):
        record_development_verification(
            target=target,
            declared_author=author,
            declared_verifier=author,
            status="independently_verified",
            evidence_reference="source-page-1",
            synthetic=True,
        )
    author_only = record_development_verification(
        target=target,
        declared_author=author,
        declared_verifier=author,
        status="verified_by_author",
        evidence_reference="author-note",
        method="excluded",
        synthetic=True,
    )
    assert author_only.status == "verified_by_author"


def test_changed_value_invalidates_earlier_verification() -> None:
    target = published_value_targets()[0]
    record = record_development_verification(
        target=target,
        declared_author="author-a",
        declared_verifier="verifier-b",
        status="independently_verified",
        evidence_reference="locator-1",
        synthetic=True,
    )
    changed = target.model_copy(update={"value": (target.value or 0) + 1, "value_fingerprint": "x" * 64})
    assert verification_still_binds(record, target) is True
    assert verification_still_binds(record, changed) is False
    active = active_verifications([record], [changed])
    assert target.reference_id not in active


def test_unverified_summary_does_not_claim_completion() -> None:
    summary = development_verification_summary(records=[])
    assert summary["published_value_count"] == 25
    assert summary["independently_verified_count"] == 0
    assert summary["independent_verification_complete"] is False


def test_disagreement_remains_on_record() -> None:
    target = published_value_targets()[0]
    record = record_development_verification(
        target=target,
        declared_author="author-a",
        declared_verifier="verifier-b",
        status="disputed",
        evidence_reference="locator-1",
        disagreement="source text disagrees with transcribed value",
        method="unverifiable_note",
        synthetic=True,
    )
    assert record.disagreement is not None
    assert record.status == "disputed"


def test_real_protocol_unresolved_owner_decisions() -> None:
    rows = unresolved_owner_decisions()
    ids = {item["id"] for item in rows}
                                                                                
    assert ids == {
        "decision:D-size",
        "decision:D-cases",
        "decision:D-people",
    }
    proto = load_protocol(REAL_PROTOCOL_PATH)
    assert proto.status == "draft"
    assert proto.protocol_version == "1.1.0"
    assert proto.held_out is None
    assert refuse_incomplete_preregistration(proto)
    assert "method_stage.py" in " ".join(refuse_incomplete_preregistration(proto)) or any(
        "method_stage" in name for name in evaluation_lifecycle(proto)["code_drift"]
    )


def test_decision_capture_validates_rate_range_without_applying() -> None:
    proto = load_protocol(REAL_PROTOCOL_PATH)
    descriptive = ProtocolDecisionCapture(
        decision_id="T-selection",
        protocol_id=proto.protocol_id,
        protocol_version=proto.protocol_version,
        field="threshold:T-selection",
        proposed_value=0.5,
        rationale="descriptive rates are not acceptance values",
        decision_owner="ARC project owner (a person)",
        decided_at="2026-10-31T00:00:00Z",
        synthetic=True,
    )
    assert any("descriptive" in item for item in validate_decision_capture(descriptive, proto))
    decision = ProtocolDecisionCapture(
        decision_id="D-size",
        protocol_id=proto.protocol_id,
        protocol_version=proto.protocol_version,
        field="decision:D-size",
        proposed_value="25 problems minimum 3 per family",
        rationale="synthetic capture only",
        decision_owner="ARC project owner (a person)",
        decided_at="2026-10-31T00:00:00Z",
        synthetic=True,
    )
    assert validate_decision_capture(decision, proto) == []


def test_custody_and_leakage_rules_do_not_invent_people() -> None:
    held = held_out()
    empty = HeldOutCustodyRecord(
        dataset_id=held.dataset_id,
        dataset_version=held.dataset_version,
        fingerprint=held.fingerprint,
        access_policy="synthetic fixture only",
        synthetic=True,
    )
    blocks = custody_blocks_evaluation(empty, held)
    assert any("author is missing" in item for item in blocks)
    assert any("freeze_status" in item for item in blocks)
    rules = held_out_leakage_rules()
    assert "not_enforced_here" in rules
    assert any("filesystem" in item for item in rules["not_enforced_here"])


def test_lifecycle_keeps_real_draft_as_draft() -> None:
    proto = load_protocol(REAL_PROTOCOL_PATH)
    life = evaluation_lifecycle(proto)
    assert life["lifecycle"] == "draft"
    assert life["readiness_status"] == "not_ready"
    evidence = evaluation_evidence_for_report(protocol=proto)
    assert evidence["development_data_independently_verified"] is False
    assert evidence["protocol_preregistered"] is False
    assert evidence["evaluation_performed"] is False


def test_synthetic_complete_protocol_can_be_ready_for_preregistration(tmp_path: Path) -> None:
    item = protocol()
    life = evaluation_lifecycle(item)
    assert life["lifecycle"] == "ready_for_preregistration"
    assert refuse_incomplete_preregistration(item, allow_synthetic=True) == []
    path = preregister(item, tmp_path, created_at="2026-10-31T00:00:00Z", allow_synthetic=True)
    assert path.is_file()
    recorded = protocol()
    after = evaluation_lifecycle(recorded, preregistration=__import__("json").loads(path.read_text(encoding="utf-8")))
    assert after["lifecycle"] == "preregistered"


def test_preregister_refuses_missing_thresholds_and_historical_protocol_untouched() -> None:
    data = protocol_data()
    data["thresholds"][1]["status"] = "unresolved"
    data["thresholds"][1]["value"] = None
    data["thresholds"][1]["decision_owner"] = "owner"
    data["status"] = "draft"
    with pytest.raises(ValidationError):
                                                                                             
        EvaluationProtocol.model_validate({**data, "status": "complete"})
    draft = load_protocol(REAL_PROTOCOL_PATH)
    original = Path(REAL_PROTOCOL_PATH).read_text(encoding="utf-8")
    assert refuse_incomplete_preregistration(draft)
    assert Path(REAL_PROTOCOL_PATH).read_text(encoding="utf-8") == original


def test_report_panel_does_not_upgrade_missing_evidence() -> None:
    panel = evaluation_evidence_for_report()
    assert panel["held_out_data_independently_verified"] is False
    assert panel["novelty_independently_confirmed"] is False
    assert "T-selection" in " ".join(panel["unresolved_decisions"]) or panel["unresolved_decisions"]
