"""Release defaults: residual hard denials stay off after GO path."""

from __future__ import annotations

from pathlib import Path

from contracts.feature_flags import (
    DEFAULT_UNIVERSAL_ENGINE_FLAGS,
    assert_release1_safe_defaults,
    release1_safe_violations,
)
from contracts.owner_decisions import all_decisions_approved, owner_decision_register
from execution.gate import evaluate_l1_gate
from execution.l2_gate import evaluate_l2_gate

ROOT = Path(__file__).resolve().parents[2]


def test_default_flags_after_container_isolation_and_d85_d86() -> None:
    flags = assert_release1_safe_defaults()
    assert flags.l3_isolated_execution_enabled is True
    assert flags.l4_remote_execution_enabled is False
    assert flags.secure_execution_enabled is True
    assert flags.generated_code_execution_enabled is True
    assert flags.l2_local_scientific_execution_enabled is True
    assert flags.max_experiment_budget == 1
    assert flags.live_provider_spend_ceiling_usd == 25.0
    assert release1_safe_violations(flags) == []
    assert evaluate_l1_gate().allowed is True
    assert evaluate_l2_gate().allowed is True


def test_owner_register_records_go_path_approvals() -> None:
    assert all_decisions_approved() is True
    register = owner_decision_register()
    assert register["approval_invented"] is False
    assert register.get("go_path_revision") == 1 or register.get("prompt") == 81
    assert register["release_gate"] == "GO"
    statuses = {item["decision_id"]: item["status"] for item in register["decisions"]}
    for decision_id in ("D57-01", "D57-02", "D57-03", "D57-04", "D57-05", "D57-06", "D81-01", "D81-02", "D81-03"):
        assert statuses[decision_id] == "approved"
    assert owner_decision_register()["approval_invented"] is False
    assert owner_decision_register()["release_gate"] == "GO"


def test_release_gate_recorded_in_owner_register() -> None:
    register = owner_decision_register()
    assert register["release_gate"] == "GO"
    assert register["approval_invented"] is False
    assert DEFAULT_UNIVERSAL_ENGINE_FLAGS.l4_remote_execution_enabled is False
    assert DEFAULT_UNIVERSAL_ENGINE_FLAGS.live_provider_spend_ceiling_usd == 25.0
