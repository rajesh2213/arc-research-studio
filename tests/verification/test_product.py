"""/83 — claim-scoped independent verification discovery advertising."""

from __future__ import annotations

from pathlib import Path

from verification.discovery_ads import may_advertise_discovery
from verification.independence_product import (
    discovery_advertising_status,
    held_out_custody_record,
    preregistration_stub,
    register_claim_allowlist_entry,
)


def _independence_fixture() -> dict:
    prereg = preregistration_stub(
        claim_id="c1",
        statement="test",
        protocol_version="1.0.0",
        metric_ids=["m1"],
    )
    return {
        "independence_mechanism": "second_provider",
        "preregistration_fingerprint": prereg["preregistration_fingerprint"],
        "held_out_evaluation_record": True,
        "owner_allows_discovery_advertising": True,
    }


def test_default_deny_without_allowlist(tmp_path: Path) -> None:
    gate = may_advertise_discovery(
        independence_evidence=_independence_fixture(),
        protocol_readiness={"status": "ready_for_authorized_evaluation"},
        claim_id="c1",
        allowlist_path=tmp_path / "empty.json",
    )
    assert gate["allowed"] is False
    assert gate["code"] == "discovery_claim_not_allowlisted"
    status = discovery_advertising_status(
        claim_id="c1",
        independence_evidence=_independence_fixture(),
        protocol_readiness={"status": "ready_for_authorized_evaluation"},
        allowlist_path=tmp_path / "empty.json",
    )
    assert status["status"] == "blocked"


def test_allowlist_seals_one_claim(tmp_path: Path) -> None:
    path = tmp_path / "allow.json"
    register_claim_allowlist_entry(
        claim_id="c1",
        independence_evidence=_independence_fixture(),
        audit_ref="test",
        path=path,
    )
    ok = may_advertise_discovery(
        independence_evidence=_independence_fixture(),
        protocol_readiness={"status": "ready_for_authorized_evaluation"},
        claim_id="c1",
        allowlist_path=path,
    )
    assert ok["allowed"] is True
    other = may_advertise_discovery(
        independence_evidence=_independence_fixture(),
        protocol_readiness={"status": "ready_for_authorized_evaluation"},
        claim_id="c2",
        allowlist_path=path,
    )
    assert other["allowed"] is False
    custody = held_out_custody_record(
        set_id="s",
        fingerprint="a" * 64,
        withheld_until_prereg=True,
        custodian_label="owner",
    )
    assert custody["authenticated"] is False
