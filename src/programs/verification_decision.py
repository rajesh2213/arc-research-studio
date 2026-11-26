"""VerificationDecisionService — sole authorizer of fleet trust terminals (F4-3D)."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.claims import ClaimStore
from programs.events import ProgramEventStore
from programs.independence import IndependenceAssessmentStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore
from programs.verification_result import VerificationResultStore

_VDEC = re.compile(r"^vdec-[a-z0-9]{8,32}\Z")
_VRES = re.compile(r"^vres-[a-z0-9]{8,32}\Z")

DECISION_KIND = "verification_decision"
DECISION_SCHEMA_VERSION = 1

DECISION_SERVICE_ACTOR = {
    "kind": "decision_service",
    "id": "verification_decision_service",
}

VERIFIED_MECHANISMS = frozenset(
    {
        "mechanical_only",
        "citation_or_source_check",
        "human_attestation",
        "second_provider",
    }
)
NEVER_VERIFIED_MECHANISMS = frozenset({"same_model_critique", "same_model_self_critique"})


class VerificationDecisionService:
    """Load result + assessment artifacts, persist Decision, authorize Claim status."""

    def __init__(
        self,
        programs: ProgramStore | Any,
        claims: ClaimStore | None = None,
        results: VerificationResultStore | None = None,
        assessments: IndependenceAssessmentStore | None = None,
    ) -> None:
        self.programs = programs
        self.claims = claims or ClaimStore(programs)
        self.results = results or VerificationResultStore(programs)
        self.assessments = assessments or IndependenceAssessmentStore(programs)
        self.events = ProgramEventStore(programs)
        self.root = self.programs.root / "claims" / "verification_decisions"
        self.root.mkdir(parents=True, exist_ok=True)

    def apply(
        self,
        *,
        claim_id: str,
        claim_version_id: str,
        result_ids: list[str],
        policy_id: str = "decision-policy-v1",
        policy_version: str = "1.0.0",
        attestation: dict[str, Any] | None = None,
        prior_decision_id: str | None = None,
        force_to_status: str | None = None,
    ) -> dict[str, Any]:
        """Authorize a Claim trust transition from verification artifacts.

        ``force_to_status`` is **not** an authority bypass — it is unused.
        Present only so mistaken callers that pass authorized flags fail closed.
        """
        if force_to_status is not None:
            raise ProgramError(
                "verified_forbidden",
                "force_to_status is not an authorization mechanism",
                fields=["force_to_status"],
            )
        if not result_ids:
            raise ProgramError(
                "verification_incomplete",
                "basis_result_ids must be non-empty",
                fields=["result_ids"],
            )
        for rid in result_ids:
            if not isinstance(rid, str) or _VRES.fullmatch(rid) is None:
                raise ProgramError(
                    "verification_incomplete",
                    "result id is invalid",
                    fields=["result_ids"],
                )

        with self.programs._lock:
            claim = self.claims._recover_claim_unlocked(
                self.claims._read_claim_unlocked(claim_id)
            )
            program_id = str(claim["program_id"])
            version = self.claims._read_version_unlocked(claim_version_id)
            if version.get("claim_id") != claim_id:
                raise ProgramError(
                    "claim_version_mismatch",
                    "claim_version_id does not belong to claim",
                    fields=["claim_version_id"],
                )

            loaded_results: list[dict[str, Any]] = []
            for rid in result_ids:
                loaded_results.append(self.results._recover_unlocked(self.results._read_unlocked(rid)))

            # A2: claim_version pin
            for row in loaded_results:
                if row.get("claim_version_id") != claim_version_id:
                    raise ProgramError(
                        "claim_version_mismatch",
                        "result claim_version_id does not match decision target",
                        fields=["claim_version_id"],
                    )
                if row.get("claim_id") != claim_id:
                    raise ProgramError(
                        "claim_version_mismatch",
                        "result claim_id does not match decision target",
                        fields=["claim_id"],
                    )
                if row.get("program_id") != program_id:
                    raise ProgramError(
                        "program_mismatch",
                        "result program mismatch",
                        fields=["program_id"],
                    )

            findings = [str(r.get("finding")) for r in loaded_results]
            mechanisms = [str(r.get("mechanism_id")) for r in loaded_results]

            # Provisional to_status for idempotency key (before status gate).
            provisional_to = _provisional_to_status(findings)
            decision_key = _deterministic_decision_key(
                claim_id, claim_version_id, result_ids, provisional_to, policy_version
            )
            existing = self._find_by_key_unlocked(decision_key)
            if existing is not None:
                if claim.get("last_decision_id") == existing.get("verification_decision_id"):
                    return dict(existing)
                if claim.get("status") == existing.get("to_status"):
                    return dict(existing)
                self.claims.apply_verification_decision_unlocked(existing)
                return dict(existing)

            # Load assessments cited by results (or required for Verified)
            assessment_ids: list[str] = []
            loaded_assessments: list[dict[str, Any]] = []
            for row in loaded_results:
                aid = row.get("independence_assessment_id")
                if isinstance(aid, str):
                    assessment_ids.append(aid)
                    loaded_assessments.append(
                        self.assessments._recover_unlocked(
                            self.assessments._read_unlocked(aid)
                        )
                    )

            to_status, rationale = self._map_decision(
                claim_status=str(claim.get("status")),
                findings=findings,
                mechanisms=mechanisms,
                assessments=loaded_assessments,
                results=loaded_results,
                attestation=attestation,
            )

            from_status = str(claim.get("status"))
            decision_id = f"vdec-{uuid.uuid4().hex[:16]}"
            now = _now()
            decision = {
                "kind": DECISION_KIND,
                "schema_version": DECISION_SCHEMA_VERSION,
                "verification_decision_id": decision_id,
                "program_id": program_id,
                "claim_id": claim_id,
                "claim_version_id": claim_version_id,
                "from_status": from_status,
                "to_status": to_status,
                "basis_result_ids": list(result_ids),
                "independence_assessment_ids": list(assessment_ids),
                "policy_id": policy_id,
                "policy_version": policy_version,
                "mechanism_ids_applied": mechanisms,
                "attestation": attestation,
                "rationale": rationale,
                "prior_decision_id": prior_decision_id,
                "supersedes_decision_id": prior_decision_id,
                "actor": dict(DECISION_SERVICE_ACTOR),
                "created_at": now,
                "decision_key": decision_key,
            }

            # Persist Decision first (immutable), then authorize Claim transition.
            atomic_write_json(self._path(decision_id), decision)
            self.claims.apply_verification_decision_unlocked(decision)
            return dict(decision)

    def get_decision(self, decision_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return dict(self._read_unlocked(decision_id))

    def _map_decision(
        self,
        *,
        claim_status: str,
        findings: list[str],
        mechanisms: list[str],
        assessments: list[dict[str, Any]],
        results: list[dict[str, Any]],
        attestation: dict[str, Any] | None,
    ) -> tuple[str, list[str]]:
        """Return (to_status, rationale) or raise ProgramError reject."""
        if claim_status != "Verification pending":
            raise ProgramError(
                "invalid_status_transition",
                f"decision requires Verification pending, got {claim_status!r}",
                fields=["status"],
            )

        # Failed attempt / error / timeout → never Verified / Refuted
        if any(f in {"error", "timeout"} for f in findings):
            raise ProgramError(
                "verification_incomplete",
                "error/timeout findings cannot authorize a trust terminal",
                fields=["finding"],
            )

        # Contested: support + refute
        if "support" in findings and "refute" in findings:
            return "Contested", ["conflicting_findings"]

        # Inconclusive
        if all(f == "insufficient_evidence" for f in findings):
            return "Inconclusive", ["insufficient_evidence"]

        if all(f == "refute" for f in findings):
            self._require_assessments_present(assessments, results, for_verified=False)
            # Prefer PASS assessments for standing refute; allow non-PASS only if present
            # (contract: PASS or policy for refute — v1 requires assessments recorded).
            return "Refuted", ["refute_finding"]

        # Verified path — all checkboxes
        if not all(f == "support" for f in findings):
            raise ProgramError(
                "verification_incomplete",
                "unsupported finding combination for decision",
                fields=["finding"],
            )

        # Evidence completeness
        for row in results:
            considered = row.get("evidence_considered")
            if not isinstance(considered, list):
                raise ProgramError(
                    "verification_incomplete",
                    "evidence_considered missing",
                    fields=["evidence_considered"],
                )
            # Empty evidence only allowed for mechanical_only
            if not considered and row.get("mechanism_id") not in {
                "mechanical_only",
                "human_attestation",
            }:
                raise ProgramError(
                    "verification_incomplete",
                    "Verified requires evidence_considered for this mechanism",
                    fields=["evidence_considered"],
                )

        # Mechanisms allow-list
        for mech in mechanisms:
            if mech in NEVER_VERIFIED_MECHANISMS:
                raise ProgramError(
                    "independence_not_passed",
                    "same_model critique cannot authorize Verified",
                    fields=["mechanism_id"],
                )
            if mech not in VERIFIED_MECHANISMS:
                raise ProgramError(
                    "independence_not_passed",
                    f"mechanism {mech!r} is not allow-listed for Verified",
                    fields=["mechanism_id"],
                )
            if mech == "human_attestation" and not attestation:
                raise ProgramError(
                    "verification_incomplete",
                    "human_attestation requires attestation record",
                    fields=["attestation"],
                )
            if mech == "second_provider":
                # Lineage dimensions must PASS on assessments
                for a in assessments:
                    lin = (a.get("dimensions") or {}).get("lineage") or {}
                    if lin.get("status") != "PASS":
                        raise ProgramError(
                            "independence_not_passed",
                            "second_provider requires lineage PASS",
                            fields=["lineage"],
                        )

        self._require_assessments_present(assessments, results, for_verified=True)
        for a in assessments:
            if a.get("overall") != "PASS":
                raise ProgramError(
                    "independence_not_passed",
                    f"IndependenceAssessment overall is {a.get('overall')!r}",
                    fields=["independence_assessment_id"],
                )
            # Digests must be bound
            if not a.get("assembled_context_digest") or not a.get("input_manifest_digest"):
                raise ProgramError(
                    "independence_not_passed",
                    "assessment missing context digests",
                    fields=["assembled_context_digest"],
                )
            # C9: reject if context dimension not PASS
            dims = a.get("dimensions") or {}
            ctx = dims.get("context") or {}
            if ctx.get("status") != "PASS":
                raise ProgramError(
                    "independence_not_passed",
                    "context dimension must PASS for Verified",
                    fields=["context"],
                )

        return "Verified", ["support_finding", "independence_pass", "mechanism_allowlisted"]

    def _require_assessments_present(
        self,
        assessments: list[dict[str, Any]],
        results: list[dict[str, Any]],
        *,
        for_verified: bool,
    ) -> None:
        if for_verified and not assessments:
            raise ProgramError(
                "independence_not_passed",
                "Verified requires IndependenceAssessment",
                fields=["independence_assessment_id"],
            )
        if for_verified and len(assessments) < len(results):
            raise ProgramError(
                "independence_not_passed",
                "every Verified result must cite an IndependenceAssessment",
                fields=["independence_assessment_id"],
            )
        if not for_verified and not assessments:
            # Refute path still records assessments when available; v1 requires them.
            raise ProgramError(
                "independence_not_passed",
                "Refuted requires IndependenceAssessment records",
                fields=["independence_assessment_id"],
            )

    def _path(self, decision_id: str) -> Path:
        if _VDEC.fullmatch(decision_id) is None:
            raise ProgramError(
                "invalid_request",
                "verification_decision_id is invalid",
                fields=["verification_decision_id"],
            )
        return self.root / f"{decision_id}.json"

    def _read_unlocked(self, decision_id: str) -> dict[str, Any]:
        path = self._path(decision_id)
        if not path.is_file():
            raise ProgramError(
                "verification_incomplete",
                "verification decision was not found",
                fields=["verification_decision_id"],
            )
        data = read_json_object(path, corrupt_code="corrupt_claim")
        if data.get("verification_decision_id") != decision_id:
            raise ProgramError("corrupt_claim", "decision payload is invalid")
        return data

    def _find_by_key_unlocked(self, decision_key: str) -> dict[str, Any] | None:
        for path in self.root.glob("vdec-*.json"):
            try:
                body = read_json_object(path, corrupt_code="corrupt_claim")
            except ProgramError:
                continue
            if body.get("decision_key") == decision_key:
                return body
        return None


def _provisional_to_status(findings: list[str]) -> str:
    if any(f in {"error", "timeout"} for f in findings):
        return "incomplete"
    if "support" in findings and "refute" in findings:
        return "Contested"
    if all(f == "insufficient_evidence" for f in findings):
        return "Inconclusive"
    if all(f == "refute" for f in findings):
        return "Refuted"
    if all(f == "support" for f in findings):
        return "Verified"
    return "unknown"


def _deterministic_decision_key(
    claim_id: str,
    claim_version_id: str,
    result_ids: list[str],
    to_status: str,
    policy_version: str,
) -> str:
    joined = "|".join(sorted(result_ids))
    return f"vdeckey:{claim_id}:{claim_version_id}:{joined}:{to_status}:{policy_version}"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
