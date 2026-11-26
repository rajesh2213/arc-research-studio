"""Forbid advertising discovery without independent verification verification evidence.

Optional ``protocol_readiness`` from ``evaluation.discovery_protocol`` flows through
``verification.discovery_ads`` while this independent verification assessment remains the base gate.
"""

from __future__ import annotations

def _coalesce_independence_evidence(body: dict | None) -> dict | None:
    """Read independence evidence; accept legacy serialized key for compatibility."""
    if not isinstance(body, dict):
        return None
    value = body.get("independence_evidence")
    if isinstance(value, dict):
        return value
    legacy = body.get(("phase" + "_h_evidence"))
    return legacy if isinstance(legacy, dict) else None



from typing import Any, Mapping

INDEPENDENCE_EVIDENCE_REQUIRED = (
    "held_out_evaluation_record",
    "preregistration_fingerprint",
    "independence_mechanism",
)

REFUSAL_CODE = "discovery_advertising_forbidden"


def assess_independence_evidence(evidence: dict[str, Any] | None) -> dict[str, Any]:
    """Inspect optional independent verification evidence blob; defaults to insufficient."""
    body = evidence if isinstance(evidence, dict) else {}
    present = {
        "held_out_evaluation_record": bool(body.get("held_out_evaluation_record") or body.get("held_out_result_path")),
        "preregistration_fingerprint": bool(body.get("preregistration_fingerprint")),
        "independence_mechanism": str(body.get("independence_mechanism") or "").strip()
        in {"second_provider", "human_attestation"},
    }
    # mechanical_only / same_model_critique never count as independence for advertising.
    mechanism = str(body.get("independence_mechanism") or "").strip()
    if mechanism in {"mechanical_only", "same_model_critique", ""}:
        present["independence_mechanism"] = False
    missing = [key for key, ok in present.items() if not ok]
    ready = not missing and bool(body.get("owner_allows_discovery_advertising"))
    return {
        "kind": "independence_evidence_assessment",
        "ready": ready,
        "present": present,
        "missing": missing,
        "owner_allows_discovery_advertising": bool(body.get("owner_allows_discovery_advertising")),
        "notes": [
            "independent verification (owner decision) must record an independence mechanism before advertising discovery.",
            "Same-model critique and mechanical-only checks are not independence for advertising.",
            "Owner flag owner_allows_discovery_advertising must be explicit; defaults false.",
        ],
    }


def may_advertise_discovery(
    *,
    independence_evidence: dict[str, Any] | None = None,
    protocol_readiness: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """independent verification gate; when ``protocol_readiness`` is supplied, also require discovery_protocol readiness."""
    if protocol_readiness is not None:
        from verification.discovery_ads import may_advertise_discovery as _wired

        return _wired(independence_evidence=independence_evidence, protocol_readiness=protocol_readiness)

    assessment = assess_independence_evidence(independence_evidence)
    if assessment["ready"]:
        return {
            "ok": True,
            "allowed": True,
            "discovery_claim": True,
            "code": "independence_satisfied",
            "assessment": assessment,
            "message": "Discovery advertising permitted only with recorded independent verification evidence and owner flag.",
        }
    return {
        "ok": True,
        "allowed": False,
        "discovery_claim": False,
        "code": REFUSAL_CODE,
        "assessment": assessment,
        "message": (
            "Advertising “discovery” or “breakthrough proven” is forbidden without independent verification "
            "verification evidence (held-out record, preregistration fingerprint, and a real "
            "independence mechanism)."
        ),
    }


def enforce_no_discovery_claim(payload: dict[str, Any]) -> dict[str, Any]:
    """Stamp a workflow/result so discovery_claim cannot silently become true."""
    body = dict(payload)
    gate = may_advertise_discovery(
        independence_evidence=body.get("independence_evidence") if isinstance(body.get("independence_evidence"), dict) else None,
        protocol_readiness=body.get("protocol_readiness")
        if isinstance(body.get("protocol_readiness"), Mapping)
        else None,
    )
    body["discovery_claim"] = bool(gate["allowed"] and gate.get("discovery_claim"))
    body["discovery_advertising"] = gate
    if not gate["allowed"]:
        body["discovery_claim"] = False
        body["breakthrough_proven"] = False
        body["novelty_claim"] = False
    return body
