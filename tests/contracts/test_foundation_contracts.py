"""foundation contracts + D57 owner approval."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from contracts import (
    DEFAULT_EXPERIMENT_RUNNER,
    DEFAULT_UNIVERSAL_ENGINE_FLAGS,
    PROPOSED_WORKSPACE_SECTION,
    BlockedExperimentRunner,
    Claim,
    ContradictionSet,
    DomainPackManifest,
    EvidenceSpan,
    ExperimentExecutionRequest,
    Inference,
    SourceHit,
    UniversalEngineFlags,
    all_decisions_approved,
    all_decisions_proposed_not_approved,
    assert_release1_safe_defaults,
    claim_is_traceable,
    default_maturity_checklist,
    get_cost_mode_profile,
    load_flags_from_mapping,
    load_flags_sidecar,
    owner_decision_register,
    release1_safe_violations,
    validate_domain_pack_manifest,
    validate_universal_engine_flags,
)
from contracts.feature_flags import FeatureFlagError
from contracts.owner_decisions import decision_by_id


def test_default_flags_keep_hard_denials_off() -> None:
    flags = assert_release1_safe_defaults()
    assert flags is DEFAULT_UNIVERSAL_ENGINE_FLAGS or flags == DEFAULT_UNIVERSAL_ENGINE_FLAGS
    assert flags.live_scholarly_connectors_enabled is True
    assert flags.live_provider_path_enabled is True
    assert flags.l1_experiment_execution_enabled is True
    assert flags.max_experiment_budget == 1
    assert flags.independent_verification_claims_enabled is True
    assert flags.secure_execution_enabled is True
    assert flags.generated_code_execution_enabled is True
    assert flags.l3_isolated_execution_enabled is True
    assert flags.l4_remote_execution_enabled is False
    assert flags.l2_local_scientific_execution_enabled is True
    assert flags.live_provider_spend_ceiling_usd == 25.0
    assert release1_safe_violations(flags) == []


def test_enabling_hard_denied_flags_fails_safe_assert() -> None:
    unsafe = UniversalEngineFlags(l4_remote_execution_enabled=True)
    violations = release1_safe_violations(unsafe)
    assert any(item["field"] == "l4_remote_execution_enabled" for item in violations)
    with pytest.raises(FeatureFlagError):
        assert_release1_safe_defaults(unsafe)


def test_blocked_experiment_runner_never_executes() -> None:
    request = ExperimentExecutionRequest(
        specification={"kind": "exp_experiment_specification", "complete": True},
        experiment_budget=5,
        execution_authorized=True,
    )
    result = BlockedExperimentRunner().execute(request)
    assert result.executed is False
    assert result.blocked is True
    assert result.status == "blocked"
    assert any(item["code"] == "runner_not_enabled" for item in result.blockers)
    assert DEFAULT_EXPERIMENT_RUNNER.execute(ExperimentExecutionRequest()).executed is False


def test_evidence_claim_traceability_rules() -> None:
    hit = SourceHit(hit_id="h1", connector_id="local", query="LoRA")
    assert hit.retrieved is False
    span = EvidenceSpan(span_id="s1", document_id="d1", text="LoRA freezes base weights.")
    linked = Claim(
        claim_id="c1",
        statement="LoRA freezes base weights.",
        evidence_span_ids=["s1"],
        support_status="supported",
    )
    assert claim_is_traceable(linked) is True
    floating = Claim(
        claim_id="c2",
        statement="Invented novelty.",
        evidence_span_ids=[],
        support_status="supported",
    )
    assert claim_is_traceable(floating) is False
    inference = Inference(
        inference_id="i1",
        statement="Therefore LoRA is always better.",
        based_on_claim_ids=["c1"],
        based_on_span_ids=[span.span_id],
    )
    assert inference.evidence_class == "inference"
    _ = ContradictionSet(set_id="x1", claim_ids=["c1", "c2"], summary="fixture")


def test_cost_mode_and_pack_contracts() -> None:
    pack = validate_domain_pack_manifest(
        {
            "id": "cs.algorithms",
            "version": "0.1.0",
            "title": "CS algorithms",
            "summary": "Contract-only pack scaffold.",
            "domains": ["computer_science"],
            "task_types": ["benchmark"],
            "known_limitations": ["prior gated work contract only."],
        }
    )
    assert isinstance(pack, DomainPackManifest)
    assert pack.execution_levels_supported == ["L1"]
    profile = get_cost_mode_profile("economical")
    assert profile.require_coverage_disclosure is True
    assert profile.prefer_cheap_models is True
    with pytest.raises(ValueError):
        get_cost_mode_profile("unlimited")  # type: ignore[arg-type]


def test_owner_decisions_approved_go_path() -> None:
    assert all_decisions_proposed_not_approved() is False
    assert all_decisions_approved() is True
    register = owner_decision_register()
    assert register["approval_invented"] is False
    assert register["prompt"] == 81
    assert register["release_gate"] == "GO"
    assert set(register["d54_still_in_force"]) >= {"D54-03"}
    assert {item["decision_id"] for item in register["decisions"]} >= {
        "D57-01",
        "D57-02",
        "D57-03",
        "D57-04",
        "D57-05",
        "D57-06",
        "D81-01",
        "D81-02",
        "D81-03",
    }
    assert decision_by_id("D57-02").status == "approved"
    assert decision_by_id("D81-02").status == "approved"
    assert decision_by_id("D57-01").approval_evidence


def test_maturity_checklist_levels() -> None:
    checklist = default_maturity_checklist()
    assert checklist.prompt == 81
    by_id = {entry.capability_id: entry for entry in checklist.entries}
    assert by_id["foundation_contracts"].level == "implemented"
    assert by_id["evidence_store"].level == "implemented"
    assert by_id["live_scholarly"].level == "implemented"
    assert by_id["l1_experiment_execution"].level == "implemented"
    assert by_id["independent_verification_claims"].level == "implemented"
    assert by_id["token_efficiency_cost_modes"].level == "implemented"
    assert by_id["interactive_lab_3d"].level == "implemented"
    assert by_id["release_gate"].level == "implemented"


def test_sidecar_and_mapping_loaders(tmp_path: Path) -> None:
    assert load_flags_from_mapping(None) == DEFAULT_UNIVERSAL_ENGINE_FLAGS
    assert load_flags_sidecar(tmp_path) == DEFAULT_UNIVERSAL_ENGINE_FLAGS
    payload = DEFAULT_UNIVERSAL_ENGINE_FLAGS.record()
    path = tmp_path / "arc-universal-engine.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_flags_sidecar(tmp_path)
    assert loaded.max_experiment_budget == 1
    wrapped = load_flags_from_mapping({PROPOSED_WORKSPACE_SECTION: payload})
    assert wrapped.live_scholarly_connectors_enabled is True


def test_unknown_flag_field_rejected() -> None:
    with pytest.raises(FeatureFlagError):
        validate_universal_engine_flags({"schema_version": 1, "kind": "universal_engine_flags", "not_a_flag": True})


def test_workspace_fingerprint_unchanged_by_contracts_import() -> None:
    """must not alter arc-workspace.json schema / default fingerprint."""
    import hashlib

    from config.workspace import WorkspaceConfig, config_record, configuration_fingerprint

    record = {"fingerprint_version": 1, "configuration": config_record(WorkspaceConfig())}
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    assert configuration_fingerprint(WorkspaceConfig()) == hashlib.sha256(encoded).hexdigest()
    assert PROPOSED_WORKSPACE_SECTION not in config_record(WorkspaceConfig())
