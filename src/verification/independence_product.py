"""independent verification productization : custody helpers + claim-scoped discovery ads. Product default remains deny-by-default for discovery advertising. may
register a sealed claim_id into the allowlist after independent verification evidence is recorded."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from packs.invention.discovery_gate import assess_independence_evidence
from science.independent_validation import canonical_fingerprint
from verification.discovery_ads import may_advertise_discovery

DEFAULT_ALLOWLIST_PATH = Path(__file__).resolve().parents[2] / "configs" / "discovery_claim_allowlist.json"


def held_out_custody_record(
    *,
    set_id: str,
    fingerprint: str,
    withheld_until_prereg: bool,
    custodian_label: str,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """Build a custody attestation blob (authenticated:false)."""
    body = {
        "kind": "held_out_custody_record",
        "schema_version": 1,
        "set_id": set_id,
        "fingerprint": fingerprint,
        "withheld_until_prereg": bool(withheld_until_prereg),
        "custodian_label": custodian_label,
        "authenticated": False,
        "notes": list(notes or []),
    }
    body["record_fingerprint"] = canonical_fingerprint(body)
    return body


def preregistration_stub(
    *,
    claim_id: str,
    statement: str,
    protocol_version: str,
    metric_ids: list[str],
) -> dict[str, Any]:
    """Minimal preregistration payload for product independent verification cases (not D3-only)."""
    body = {
        "kind": "independence_preregistration_stub",
        "schema_version": 1,
        "claim_id": claim_id,
        "statement": statement,
        "protocol_version": protocol_version,
        "metric_ids": list(metric_ids),
        "authenticated": False,
    }
    body["preregistration_fingerprint"] = canonical_fingerprint(body)
    return body


def discovery_advertising_status(
    *,
    claim_id: str | None = None,
    independence_evidence: dict[str, Any] | None = None,
    protocol_readiness: Mapping[str, Any] | None = None,
    allowlist_path: Path | None = None,
) -> dict[str, Any]:
    """UI/API surface: blocked | allowed_for_claim_id."""
    gate = may_advertise_discovery(
        independence_evidence=independence_evidence,
        protocol_readiness=protocol_readiness,
        claim_id=claim_id,
        allowlist_path=allowlist_path,
    )
    if gate.get("allowed") and claim_id:
        status = "allowed_for_claim_id"
    elif gate.get("allowed"):
        status = "allowed"
    else:
        status = "blocked"
    return {
        "kind": "discovery_advertising_status",
        "status": status,
        "claim_id": claim_id,
        "gate": gate,
        "independence": assess_independence_evidence(independence_evidence),
    }


def load_claim_allowlist(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_ALLOWLIST_PATH
    if not target.is_file():
        return {
            "kind": "discovery_claim_allowlist",
            "schema_version": 1,
            "claims": {},
            "notes": ["Empty allowlist — discovery advertising default-deny."],
        }
    raw = json.loads(target.read_text(encoding="utf-8"))
    return raw if isinstance(raw, dict) else {"kind": "discovery_claim_allowlist", "claims": {}}


def claim_allowed_for_advertising(claim_id: str | None, path: Path | None = None) -> bool:
    if not claim_id:
        return False
    allowlist = load_claim_allowlist(path)
    claims = allowlist.get("claims") if isinstance(allowlist.get("claims"), dict) else {}
    entry = claims.get(claim_id)
    if not isinstance(entry, dict):
        return False
    return bool(entry.get("allowed")) and bool(entry.get("independence_sealed"))


def register_claim_allowlist_entry(
    *,
    claim_id: str,
    independence_evidence: dict[str, Any],
    audit_ref: str,
    path: Path | None = None,
) -> dict[str, Any]:
    """Register a sealed claim after independent verification is ready ."""
    assessment = assess_independence_evidence(independence_evidence)
    if not assessment["ready"]:
        raise ValueError(f"independent verification not ready for claim {claim_id}: missing {assessment['missing']}")
    target = path or DEFAULT_ALLOWLIST_PATH
    current = load_claim_allowlist(target)
    claims = dict(current.get("claims") or {})
    claims[claim_id] = {
        "allowed": True,
        "independence_sealed": True,
        "audit_ref": audit_ref,
        "assessment": assessment,
    }
    body = {
        "kind": "discovery_claim_allowlist",
        "schema_version": 1,
        "claims": claims,
        "notes": [
            "Claim-scoped discovery advertising only. Product-wide breakthrough ads remain forbidden.",
            "D81-03 amended only for registered claim_ids.",
        ],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return body
