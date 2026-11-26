"""Discovery / independence advertising policy . Wires independent verification invention gates to ``evaluation.discovery_protocol`` readiness and
owner flag ``independent_verification_claims_enabled`` (D57-04). Defaults deny."""

from __future__ import annotations

from typing import Any, Mapping

from contracts.feature_flags import (
    DEFAULT_UNIVERSAL_ENGINE_FLAGS,
    UniversalEngineFlags,
)
from packs.invention.discovery_gate import REFUSAL_CODE, assess_independence_evidence
from verification.honesty import enforce_independence_honesty
from verification.independence_gate import mechanism_for_classification

INDEPENDENCE_REFUSAL = "independence_advertising_forbidden"
PROTOCOL_NOT_READY = "discovery_protocol_not_ready"


def _independence_gate(independence_evidence: dict[str, Any] | None) -> dict[str, Any]:
    """Local independent verification decision — do not call invention.may_advertise_discovery (recursion)."""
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


def _flags(flags: UniversalEngineFlags | Mapping[str, Any] | None) -> UniversalEngineFlags:
    if flags is None:
        return DEFAULT_UNIVERSAL_ENGINE_FLAGS
    if isinstance(flags, UniversalEngineFlags):
        return flags
    return UniversalEngineFlags.model_validate(dict(flags))


def may_advertise_independence(
    *,
    independence: Mapping[str, Any] | None = None,
    flags: UniversalEngineFlags | Mapping[str, Any] | None = None,
    labels: list[str] | None = None,
) -> dict[str, Any]:
    """Refuse independence advertising until D57-04 enables the claims flag.

    Even with the flag on, same-model / mechanical-only paths stay refused.
    """
    checked = _flags(flags)
    # Always evaluate honesty of the independence blob.
    honesty = enforce_independence_honesty(
        {
            "independence": independence or {},
            "labels": labels or [],
        }
    )
    classification = honesty["classification"]
    mechanism = mechanism_for_classification(classification)
    if not checked.independent_verification_claims_enabled:
        return {
            "ok": True,
            "allowed": False,
            "code": INDEPENDENCE_REFUSAL,
            "classification": classification,
            "mechanism": mechanism,
            "flag": "independent_verification_claims_enabled",
            "flag_value": False,
            "owner_gate": "D57-04",
            "honesty": honesty,
            "message": (
                "Advertising independent verification is forbidden while "
                "independent_verification_claims_enabled is false (D57-04 pending)."
            ),
        }
    if mechanism not in {"second_provider", "human_attestation"}:
        return {
            "ok": True,
            "allowed": False,
            "code": INDEPENDENCE_REFUSAL,
            "classification": classification,
            "mechanism": mechanism,
            "flag": "independent_verification_claims_enabled",
            "flag_value": True,
            "owner_gate": "D57-04",
            "honesty": honesty,
            "message": (
                f"Mechanism {mechanism} cannot advertise independent verification "
                "(requires second_provider or human_attestation)."
            ),
        }
    if not honesty["ok"]:
        return {
            "ok": True,
            "allowed": False,
            "code": INDEPENDENCE_REFUSAL,
            "classification": classification,
            "mechanism": mechanism,
            "honesty": honesty,
            "message": "Independence record failed honesty enforcement.",
        }
    # Flag on + qualifying mechanism still does not invent scientific IV True
    # without attestation payloads; keep allowed False until attestation lands.
    return {
        "ok": True,
        "allowed": False,
        "code": INDEPENDENCE_REFUSAL,
        "classification": classification,
        "mechanism": mechanism,
        "flag_value": True,
        "owner_gate": "D57-04",
        "honesty": honesty,
        "message": (
            "D57-04 flag scaffolding is present, but attestation payloads required "
            "for advertising are not yet authorized in product defaults."
        ),
    }


def may_advertise_discovery(
    *,
    independence_evidence: dict[str, Any] | None = None,
    protocol_readiness: Mapping[str, Any] | None = None,
    flags: UniversalEngineFlags | Mapping[str, Any] | None = None,
    claim_id: str | None = None,
    allowlist_path: Any = None,
) -> dict[str, Any]:
    """Discovery advertising requires independent verification + optional protocol readiness + claim allowlist . Product-wide discovery ads stay deny-by-default. may seal a claim_id into the allowlist after independent verification evidence is recorded."""
    from pathlib import Path

    from verification.independence_product import claim_allowed_for_advertising

    checked = _flags(flags)
    phase = _independence_gate(independence_evidence)
    assessment = phase["assessment"]

    protocol_ok = True
    protocol_status = None
    if protocol_readiness is not None:
        protocol_status = str(
            protocol_readiness.get("status")
            if isinstance(protocol_readiness, Mapping)
            else ""
        ).strip()
        protocol_ok = protocol_status == "ready_for_authorized_evaluation"

    path = Path(allowlist_path) if allowlist_path else None
    allowlisted = claim_allowed_for_advertising(claim_id, path)

    if not phase["allowed"]:
        return {
            **phase,
            "claim_id": claim_id,
            "claim_allowlisted": allowlisted,
            "protocol_status": protocol_status,
            "wired_to_discovery_protocol": protocol_readiness is not None,
            "flag_value": checked.independent_verification_claims_enabled,
        }

    if not protocol_ok:
        return {
            "ok": True,
            "allowed": False,
            "discovery_claim": False,
            "code": PROTOCOL_NOT_READY,
            "assessment": assessment,
            "claim_id": claim_id,
            "claim_allowlisted": allowlisted,
            "protocol_status": protocol_status,
            "wired_to_discovery_protocol": True,
            "flag_value": checked.independent_verification_claims_enabled,
            "message": (
                "Discovery advertising forbidden: discovery_protocol readiness is not "
                "ready_for_authorized_evaluation."
            ),
        }

                                                                                                      
    if not allowlisted:
        return {
            "ok": True,
            "allowed": False,
            "discovery_claim": False,
            "code": "discovery_claim_not_allowlisted",
            "assessment": assessment,
            "claim_id": claim_id,
            "claim_allowlisted": False,
            "protocol_status": protocol_status,
            "wired_to_discovery_protocol": protocol_readiness is not None,
            "flag_value": checked.independent_verification_claims_enabled,
            "message": (
                "independent verification evidence may be present, but discovery advertising is claim-scoped "
                "and default-deny until the claim_id is sealed on the independent verification allowlist (prior gated work/83)."
            ),
        }

    code = (
        "independence_protocol_and_claim_allowlisted"
        if protocol_readiness is not None
        else "independence_and_claim_allowlisted"
    )
    return {
        "ok": True,
        "allowed": True,
        "discovery_claim": True,
        "code": code,
        "assessment": assessment,
        "claim_id": claim_id,
        "claim_allowlisted": True,
        "protocol_status": protocol_status,
        "wired_to_discovery_protocol": protocol_readiness is not None,
        "flag_value": checked.independent_verification_claims_enabled,
        "independence_advertising_still_gated": not checked.independent_verification_claims_enabled,
        "message": (
            f"Discovery advertising permitted only for sealed claim_id={claim_id!r}."
            " Product-wide breakthrough advertising remains forbidden."
        ),
    }


def enforce_no_discovery_claim(payload: dict[str, Any]) -> dict[str, Any]:
    """Stamp a workflow/result so discovery_claim cannot silently become true."""
    from verification.independence_product import discovery_advertising_status

    body = dict(payload)
    claim_id = body.get("claim_id") if isinstance(body.get("claim_id"), str) else None
    independence = body.get("independence_evidence") if isinstance(body.get("independence_evidence"), dict) else None
    protocol = (
        body.get("protocol_readiness") if isinstance(body.get("protocol_readiness"), Mapping) else None
    )
    gate = may_advertise_discovery(
        independence_evidence=independence,
        protocol_readiness=protocol,
        claim_id=claim_id,
    )
    status = discovery_advertising_status(
        claim_id=claim_id,
        independence_evidence=independence,
        protocol_readiness=protocol,
    )
    body["discovery_claim"] = bool(gate["allowed"] and gate.get("discovery_claim"))
    body["discovery_advertising"] = gate
    body["discovery_advertising_status"] = status["status"]
    if not gate["allowed"]:
        body["discovery_claim"] = False
        body["breakthrough_proven"] = False
        body["novelty_claim"] = False
    return body
