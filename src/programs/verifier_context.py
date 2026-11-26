"""Verifier context builder + digests of exact delivered payload (F4-3B)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from programs.isolation import build_input_manifest, validate_input_manifest
from programs.store import ProgramError

# Keys that must never appear in the delivered verification payload by default.
FORBIDDEN_CONTEXT_KEYS = frozenset(
    {
        "producer_answer",
        "producer_final_answer",
        "producer_reasoning",
        "producer_cot",
        "chain_of_thought",
        "peer_attempt_outputs",
        "peer_events",
        "peer_artifacts",
        "peer_claims",
        "peer_outputs",
        "claim_ledger",
        "fleet_claims",
        "architect_synthesis",
        "synthesis_draft",
        "prior_verification_results",
        "prior_decisions",
        "full_ledger",
        "sibling_attempt",
        "sibling_attempts",
    }
)


def digest_payload(obj: Any) -> str:
    """SHA-256 of canonical JSON — used for the exact delivered payload."""
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class VerifierContextPackage:
    """Exact package delivered to the verification execution boundary."""

    allowed_payload: dict[str, Any]
    input_manifest: dict[str, Any]
    verification_context_digest: str
    assembled_context_digest: str
    input_manifest_digest: str
    delivered: bool
    denial_reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed_payload": self.allowed_payload,
            "input_manifest": self.input_manifest,
            "verification_context_digest": self.verification_context_digest,
            "assembled_context_digest": self.assembled_context_digest,
            "input_manifest_digest": self.input_manifest_digest,
            "delivered": self.delivered,
            "denial_reasons": list(self.denial_reasons),
        }


class VerifierContextBuilder:
    """Deterministic allow/deny context assembly for VerificationAttempts."""

    def build(
        self,
        *,
        program_id: str,
        task_id: str,
        claim: Mapping[str, Any],
        claim_version: Mapping[str, Any],
        task_metadata: Mapping[str, Any],
        instructions: str | None = None,
        seat_id: str | None = None,
        permitted_evidence_summaries: list[Mapping[str, Any]] | None = None,
        program_objective: str | None = None,
        prior_result_digests: list[str] | None = None,
        extra_payload: Mapping[str, Any] | None = None,
    ) -> VerifierContextPackage:
        denials: list[str] = []
        meta = dict(task_metadata)
        if meta.get("purpose") != "verification":
            denials.append("task_metadata.purpose_not_verification")

        claim_id = meta.get("claim_id") or claim.get("claim_id")
        claim_version_id = meta.get("claim_version_id") or claim_version.get(
            "claim_version_id"
        )
        content_hash = claim_version.get("content_hash")
        statement = claim_version.get("statement")
        if not isinstance(claim_id, str) or not isinstance(claim_version_id, str):
            denials.append("missing_claim_pin")
        if not isinstance(content_hash, str) or not content_hash.startswith("sha256:"):
            denials.append("missing_claim_version_content_hash")
        if not isinstance(statement, str) or not statement.strip():
            denials.append("missing_claim_statement")

        allow_prior = bool(meta.get("allow_prior_results", False))
        exclude_answer = bool(meta.get("exclude_original_attempt_outputs", True))
        allowed_sources = list(meta.get("allowed_evidence_source_ids") or [])

        # Build allowed payload ONLY from permitted fields.
        allowed_payload: dict[str, Any] = {
            "claim_id": claim_id,
            "claim_version_id": claim_version_id,
            "claim_statement": statement,
            "claim_version_content_hash": content_hash,
            "verification_mode": meta.get("verification_mode"),
            "verification_instructions": instructions
            or "Evaluate the pinned claim against permitted evidence only.",
            "allowed_evidence_source_ids": allowed_sources,
            "allowed_mechanism_ids": list(meta.get("allowed_mechanism_ids") or []),
            "independence_policy_id": meta.get("independence_policy_id"),
            "independence_policy_version": meta.get("independence_policy_version"),
            "permitted_evidence": [
                _evidence_summary(row) for row in (permitted_evidence_summaries or [])
            ],
        }
        if program_objective is not None:
            allowed_payload["program_objective"] = program_objective
        if allow_prior and prior_result_digests:
            # Digests/findings pointers only — never producer CoT.
            allowed_payload["prior_result_digests"] = list(prior_result_digests)

        if extra_payload:
            for key, value in extra_payload.items():
                if key in FORBIDDEN_CONTEXT_KEYS:
                    denials.append(f"forbidden_extra_key:{key}")
                    continue
                if key in allowed_payload:
                    denials.append(f"duplicate_payload_key:{key}")
                    continue
                allowed_payload[key] = value

        # Scan for forbidden keys nested in payload.
        found_forbidden = _find_forbidden_keys(allowed_payload)
        if found_forbidden:
            denials.extend(f"forbidden_key:{k}" for k in found_forbidden)

        if exclude_answer is False and not allow_prior:
            # Attested exception path must still not inject producer answer without flag.
            pass

        manifest = build_input_manifest(
            program_id=program_id,
            task_id=task_id,
            seat_id=seat_id,
            coordination_mode="independent_verification",
            problem_source="task_instructions",
        )
        manifest["verification"] = {
            "claim_id": claim_id,
            "claim_version_id": claim_version_id,
            "claim_version_content_hash": content_hash,
            "allowed_evidence_source_ids": allowed_sources,
            "exclude_producer_answer": exclude_answer,
            "exclude_producer_reasoning": True,
            "exclude_prior_results": not allow_prior,
            "exclude_architect_synthesis": True,
            "allow_prior_results": allow_prior,
            "producer_attempt_id": meta.get("producer_attempt_id"),
        }
        # validate_input_manifest currently rejects unknown problem_source /
        # coordination modes only for research defaults — extend gently.
        try:
            validated = _validate_verification_manifest(manifest)
        except ProgramError as exc:
            denials.append(f"manifest_invalid:{exc.code}")
            validated = manifest

        delivered = len(denials) == 0
        if not delivered:
            # Do not pretend a digest of a contaminated/incomplete package is valid
            # for PASS — still compute digests of what we would have delivered for audit.
            pass

        # Digests of the EXACT objects (not a separately reconstructed hash).
        verification_context_digest = digest_payload(
            {
                "claim_id": allowed_payload.get("claim_id"),
                "claim_version_id": allowed_payload.get("claim_version_id"),
                "claim_statement": allowed_payload.get("claim_statement"),
                "claim_version_content_hash": allowed_payload.get(
                    "claim_version_content_hash"
                ),
                "verification_mode": allowed_payload.get("verification_mode"),
                "verification_instructions": allowed_payload.get(
                    "verification_instructions"
                ),
                "allowed_evidence_source_ids": allowed_payload.get(
                    "allowed_evidence_source_ids"
                ),
                "allowed_mechanism_ids": allowed_payload.get("allowed_mechanism_ids"),
                "permitted_evidence": allowed_payload.get("permitted_evidence"),
            }
        )
        assembled_context_digest = digest_payload(allowed_payload)
        input_manifest_digest = digest_payload(validated)

        return VerifierContextPackage(
            allowed_payload=allowed_payload if delivered else {},
            input_manifest=validated,
            verification_context_digest=verification_context_digest,
            assembled_context_digest=assembled_context_digest
            if delivered
            else digest_payload({"delivered": False, "denials": denials}),
            input_manifest_digest=input_manifest_digest,
            delivered=delivered,
            denial_reasons=denials,
        )


def _evidence_summary(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evidence_id": row.get("evidence_id"),
        "source_ids": list(row.get("source_ids") or []),
        "content_digest": row.get("content_digest"),
        "role_class": row.get("role_class"),
        "kind": row.get("kind"),
    }


def _find_forbidden_keys(obj: Any, *, path: str = "") -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key in FORBIDDEN_CONTEXT_KEYS:
                found.append(key)
            found.extend(_find_forbidden_keys(value, path=f"{path}.{key}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            found.extend(_find_forbidden_keys(item, path=f"{path}[{i}]"))
    return found


def _validate_verification_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate isolation flags + verification block; keep peer isolation false."""
    # Reuse research validator for shared/isolated peer flags by temporarily
    # mapping coordination_mode if needed.
    mode = manifest.get("coordination_mode")
    if mode != "independent_verification":
        raise ProgramError(
            "isolation_violation",
            "verification manifest requires independent_verification mode",
            fields=["input_manifest"],
        )
    # Validate peer isolation using the same rules as research manifests.
    probe = dict(manifest)
    probe["coordination_mode"] = "independent_exploration"
    base = validate_input_manifest(probe)
    base["coordination_mode"] = "independent_verification"
    verification = manifest.get("verification")
    if not isinstance(verification, dict):
        raise ProgramError(
            "isolation_violation",
            "input_manifest.verification is required",
            fields=["input_manifest"],
        )
    for key in (
        "claim_id",
        "claim_version_id",
        "claim_version_content_hash",
        "allowed_evidence_source_ids",
    ):
        if key not in verification:
            raise ProgramError(
                "isolation_violation",
                f"input_manifest.verification.{key} is required",
                fields=["input_manifest"],
            )
    base["verification"] = {
        "claim_id": verification["claim_id"],
        "claim_version_id": verification["claim_version_id"],
        "claim_version_content_hash": verification["claim_version_content_hash"],
        "allowed_evidence_source_ids": list(
            verification.get("allowed_evidence_source_ids") or []
        ),
        "exclude_producer_answer": bool(
            verification.get("exclude_producer_answer", True)
        ),
        "exclude_producer_reasoning": bool(
            verification.get("exclude_producer_reasoning", True)
        ),
        "exclude_prior_results": bool(verification.get("exclude_prior_results", True)),
        "exclude_architect_synthesis": bool(
            verification.get("exclude_architect_synthesis", True)
        ),
        "allow_prior_results": bool(verification.get("allow_prior_results", False)),
        "producer_attempt_id": verification.get("producer_attempt_id"),
    }
    return base
