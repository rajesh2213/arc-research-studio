"""WF-05: model-proposed method candidates validated as data, never as code."""

from __future__ import annotations

from agents.model_method_proposal import validate_model_method_proposal


def test_valid_proposal_is_accepted_for_capability_validation() -> None:
    result = validate_model_method_proposal(
        {"method": "verify_mathematics", "rationale": "check identity"},
        model_identity="scripted:local-7b",
        prompt_fingerprint="prompt-fp-1",
    )
    assert result["status"] == "accepted_for_capability_validation"
    assert result["executes_as_code"] is False
    assert result["proposal"]["provenance"]["model_identity"] == "scripted:local-7b"
    assert result["proposal"]["constraints"]["code_execution"] == "none"
    assert result["discovery_claim"] is False


def test_malformed_and_code_bearing_proposals_are_refused() -> None:
    assert validate_model_method_proposal(None)["reason"] == "malformed_proposal"
    assert validate_model_method_proposal({"method": ""})["reason"] == "malformed_proposal"
    code = validate_model_method_proposal({"method": "x", "code": "print(1)"})
    assert code["reason"] == "proposal_would_execute_code"
    assert code["proposal"] is None


def test_over_budget_and_permission_refusals() -> None:
    over = validate_model_method_proposal(
        {"method": "verify_mathematics"},
        max_candidates=1,
        existing_count=1,
    )
    assert over["reason"] == "over_budget"
    denied = validate_model_method_proposal({"method": "verify_mathematics"}, permission_granted=False)
    assert denied["reason"] == "permission_refused"
