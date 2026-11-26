"""IndependenceAssessment engine — machine-checkable PASS|FAIL|INCONCLUSIVE (F4-3C)."""

from __future__ import annotations

import re
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.events import ProgramEventStore
from programs.json_io import (
    atomic_write_json,
    draft_pending_event,
    mutate_with_outbox,
    read_json_object,
    recover_pending_if_needed,
)
from programs.store import ProgramError, ProgramStore
from programs.verifier_context import (
    FORBIDDEN_CONTEXT_KEYS,
    digest_payload,
)

_IASS = re.compile(r"^iass-[a-z0-9]{8,32}\Z")
_VRES = re.compile(r"^vres-[a-z0-9]{8,32}\Z")

ASSESSMENT_KIND = "independence_assessment"
ASSESSMENT_SCHEMA_VERSION = 1
OVERALL_STATUSES = frozenset({"PASS", "FAIL", "INCONCLUSIVE"})
DIMENSION_NAMES = (
    "execution",
    "context",
    "evidence",
    "source",
    "lineage",
    "prompt",
    "prior_conclusion_exposure",
    "shared_artifacts",
)

# Mechanisms never eligible for Verified-path PASS overall.
_VERIFIED_FAIL_MECHANISMS = frozenset({"same_model_critique", "same_model_self_critique"})


def _dim(status: str, *, evidence: dict[str, Any] | None = None, notes: str | None = None) -> dict[str, Any]:
    return {"status": status, "evidence": evidence or {}, "notes": notes}


class IndependenceAssessmentStore:
    """Immutable IndependenceAssessment records under programs/claims/independence/."""

    def __init__(self, workspace_root: Path | ProgramStore) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.root = self.programs.root / "claims" / "independence"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)

    def assess(
        self,
        *,
        program_id: str,
        claim_id: str,
        claim_version_id: str,
        verification_attempt_id: str,
        verification_result_id: str | None = None,
        attempt: Mapping[str, Any],
        result: Mapping[str, Any] | None = None,
        input_manifest: Mapping[str, Any] | None = None,
        assembled_context_digest: str | None = None,
        verification_context_digest: str | None = None,
        delivered_payload: Mapping[str, Any] | None = None,
        context_delivered: bool | None = None,
        claim_version_content_hash: str | None = None,
        producer_attempt_id: str | None = None,
        lineage: Mapping[str, Any] | None = None,
        policy_id: str = "iv-policy-v1",
        policy_version: str = "1.0.0",
        honesty_classification: str | None = None,
        honesty_mechanism: str | None = None,
        require_known_lineage: bool = False,
        exceptions: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create a new immutable assessment (reassessment = new record)."""
        dimensions, overall, id_divergence, honesty = self._evaluate(
            attempt=attempt,
            result=result,
            input_manifest=input_manifest,
            assembled_context_digest=assembled_context_digest,
            verification_context_digest=verification_context_digest,
            delivered_payload=delivered_payload,
            context_delivered=context_delivered,
            claim_version_id=claim_version_id,
            claim_version_content_hash=claim_version_content_hash,
            producer_attempt_id=producer_attempt_id,
            lineage=lineage,
            honesty_classification=honesty_classification,
            honesty_mechanism=honesty_mechanism,
            require_known_lineage=require_known_lineage,
        )

        with self.programs._lock:
            assessment_id = f"iass-{uuid.uuid4().hex[:16]}"
            now = _now()
            manifest = input_manifest or (attempt.get("metadata") or {}).get(
                "input_manifest"
            )
            manifest_digest = (
                digest_payload(manifest)
                if isinstance(manifest, dict)
                else "sha256:" + ("0" * 64)
            )
            assembled = assembled_context_digest or (
                (attempt.get("metadata") or {}).get("verification") or {}
            ).get("assembled_context_digest")
            vctx = verification_context_digest or (
                (attempt.get("metadata") or {}).get("verification") or {}
            ).get("verification_context_digest")

            body = {
                "kind": ASSESSMENT_KIND,
                "schema_version": ASSESSMENT_SCHEMA_VERSION,
                "independence_assessment_id": assessment_id,
                "program_id": program_id,
                "claim_id": claim_id,
                "claim_version_id": claim_version_id,
                "verification_attempt_id": verification_attempt_id,
                "verification_result_id": verification_result_id,
                "policy_id": policy_id,
                "policy_version": policy_version,
                "input_manifest_digest": manifest_digest,
                "assembled_context_digest": assembled,
                "verification_context_digest": vctx,
                "dimensions": dimensions,
                "overall": overall,
                "honesty_classification": honesty.get("classification"),
                "honesty_mechanism": honesty.get("mechanism"),
                "lineage": dict(lineage or {}),
                "id_divergence": id_divergence,
                "exceptions": list(exceptions or []),
                "assessed_at": now,
                "assessed_by": {
                    "kind": "system",
                    "id": "independence_policy_module",
                },
                "entity_version": 1,
                "pending_events": [],
                "audit_pending": False,
            }
            pending = [
                draft_pending_event(
                    event_type="verification_independence_assessed",
                    program_id=program_id,
                    attempt_id=verification_attempt_id,
                    payload={
                        "claim_id": claim_id,
                        "claim_version_id": claim_version_id,
                        "assessment_id": assessment_id,
                        "overall": overall,
                        "assembled_context_digest": assembled,
                        "input_manifest_digest": manifest_digest,
                        "entity_version": 1,
                        "verification_result_id": verification_result_id,
                    },
                )
            ]
            body = mutate_with_outbox(
                path=self._path(assessment_id),
                body=body,
                pending=pending,
                events_store=self.events,
                program_id=program_id,
            )
            return self._public(body)

    def get_assessment(self, assessment_id: str) -> dict[str, Any]:
        with self.programs._lock:
            return self._public(self._recover_unlocked(self._read_unlocked(assessment_id)))

    def list_for_attempt(self, verification_attempt_id: str) -> list[dict[str, Any]]:
        with self.programs._lock:
            rows = []
            for path in self.root.glob("iass-*.json"):
                try:
                    body = read_json_object(path, corrupt_code="corrupt_claim")
                except ProgramError:
                    continue
                if body.get("verification_attempt_id") == verification_attempt_id:
                    rows.append(self._public(body))
            rows.sort(key=lambda r: r.get("assessed_at") or "")
            return rows

    def _evaluate(
        self,
        *,
        attempt: Mapping[str, Any],
        result: Mapping[str, Any] | None,
        input_manifest: Mapping[str, Any] | None,
        assembled_context_digest: str | None,
        verification_context_digest: str | None,
        delivered_payload: Mapping[str, Any] | None,
        context_delivered: bool | None,
        claim_version_id: str,
        claim_version_content_hash: str | None,
        producer_attempt_id: str | None,
        lineage: Mapping[str, Any] | None,
        honesty_classification: str | None,
        honesty_mechanism: str | None,
        require_known_lineage: bool,
    ) -> tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]:
        meta = attempt.get("metadata") if isinstance(attempt.get("metadata"), dict) else {}
        manifest = input_manifest or meta.get("input_manifest")
        vbind = meta.get("verification") if isinstance(meta.get("verification"), dict) else {}
        attempt_assembled = assembled_context_digest or vbind.get("assembled_context_digest")
        producer = producer_attempt_id or vbind.get("producer_attempt_id")
        attempt_id = attempt.get("attempt_id")
        seat_id = attempt.get("seat_id")

        dimensions: dict[str, Any] = {}
        if not isinstance(manifest, dict):
            dimensions["context"] = _dim(
                "INCONCLUSIVE", notes="missing_input_manifest"
            )
            context_ok = False
            context_status = "INCONCLUSIVE"
        else:
            stored_digest = digest_payload(manifest)
            # C1 always passes digest of stored manifest (self-consistent).
            # Tamper would be detected if caller supplies a mismatched recorded digest.
            recorded = meta.get("input_manifest_digest") or (
                result.get("input_manifest_digest") if result else None
            )
            if recorded and recorded != stored_digest:
                dimensions["context"] = _dim(
                    "FAIL",
                    evidence={"recorded": recorded, "computed": stored_digest},
                    notes="input_manifest_digest_mismatch",
                )
                context_ok = False
                context_status = "FAIL"
            else:
                context_ok = True
                context_status = "PASS"

        if not attempt_assembled or not str(attempt_assembled).startswith("sha256:"):
            dimensions["context"] = _dim(
                "INCONCLUSIVE",
                evidence={"assembled_context_digest": attempt_assembled},
                notes="missing_assembled_context_digest",
            )
            context_ok = False
            context_status = "INCONCLUSIVE"
        elif result is not None:
            result_assembled = result.get("assembled_context_digest")
            if result_assembled != attempt_assembled:
                dimensions["context"] = _dim(
                    "FAIL",
                    evidence={
                        "attempt": attempt_assembled,
                        "result": result_assembled,
                    },
                    notes="assembled_context_digest_mismatch",
                )
                context_ok = False
                context_status = "FAIL"

        delivered = context_delivered
        if delivered is None:
            delivered = delivered_payload is not None
        if delivered is False:
            dimensions["context"] = _dim(
                "FAIL" if context_status != "INCONCLUSIVE" else "INCONCLUSIVE",
                notes="context_not_delivered",
            )
            context_ok = False
            if context_status == "PASS":
                context_status = "FAIL"

        contamination = False
        if isinstance(delivered_payload, Mapping):
            for key in FORBIDDEN_CONTEXT_KEYS:
                if key in delivered_payload:
                    contamination = True
                    break
            # Peer leak nested
            if isinstance(manifest, dict):
                isolated = manifest.get("isolated") or {}
                for flag in (
                    "peer_attempt_outputs",
                    "peer_events",
                    "peer_artifacts",
                    "peer_claims",
                ):
                    if isolated.get(flag) is not False:
                        contamination = True
            vblock = (manifest or {}).get("verification") if isinstance(manifest, dict) else {}
            if isinstance(vblock, dict):
                if vblock.get("exclude_producer_answer", True) is False:
                    # Allowed only with attestation; still flag prior_conclusion if answer present
                    pass
                if "producer_answer" in (delivered_payload or {}):
                    contamination = True
                if "architect_synthesis" in (delivered_payload or {}):
                    contamination = True
                if (
                    not vblock.get("allow_prior_results", False)
                    and "prior_verification_results" in (delivered_payload or {})
                ):
                    contamination = True

        if contamination:
            dimensions["prior_conclusion_exposure"] = _dim(
                "FAIL", notes="contamination_detected"
            )
            dimensions["shared_artifacts"] = _dim("FAIL", notes="contamination_detected")
            context_ok = False
            context_status = "FAIL"
        else:
            dimensions.setdefault(
                "prior_conclusion_exposure",
                _dim("PASS" if delivered else "INCONCLUSIVE"),
            )
            if isinstance(manifest, dict):
                isolated = manifest.get("isolated") or {}
                peers_ok = all(
                    isolated.get(k) is False
                    for k in (
                        "peer_attempt_outputs",
                        "peer_events",
                        "peer_artifacts",
                        "peer_claims",
                    )
                )
                dimensions["shared_artifacts"] = _dim(
                    "PASS" if peers_ok and delivered else ("FAIL" if not peers_ok else "INCONCLUSIVE")
                )
            else:
                dimensions["shared_artifacts"] = _dim("INCONCLUSIVE", notes="no_manifest")

        if "context" not in dimensions:
            dimensions["context"] = _dim(context_status if context_ok or context_status != "PASS" else "PASS")

        vblock = (manifest or {}).get("verification") if isinstance(manifest, dict) else {}
        pin_ok = True
        if isinstance(vblock, dict):
            if vblock.get("claim_version_id") != claim_version_id:
                pin_ok = False
            if claim_version_content_hash and vblock.get("claim_version_content_hash"):
                if vblock.get("claim_version_content_hash") != claim_version_content_hash:
                    pin_ok = False
        else:
            pin_ok = False
        if not pin_ok:
            dimensions["context"] = _dim("FAIL", notes="claim_version_pin_mismatch")
            context_ok = False

        if result is None:
            dimensions["evidence"] = _dim("INCONCLUSIVE", notes="no_result")
            dimensions["source"] = _dim("INCONCLUSIVE", notes="no_result")
        else:
            allowed = set((vblock or {}).get("allowed_evidence_source_ids") or [])
            used_sources: set[str] = set()
            considered = result.get("evidence_considered") or []
            unrecorded = False
            if not isinstance(considered, list):
                unrecorded = True
            else:
                for row in considered:
                    if not isinstance(row, dict):
                        unrecorded = True
                        continue
                    for sid in row.get("source_ids") or []:
                        if isinstance(sid, str):
                            used_sources.add(sid)
            if unrecorded and considered:
                dimensions["evidence"] = _dim("INCONCLUSIVE", notes="usage_unrecorded")
            elif used_sources and allowed and not used_sources.issubset(allowed):
                dimensions["evidence"] = _dim(
                    "FAIL",
                    evidence={"used": sorted(used_sources), "allowed": sorted(allowed)},
                    notes="source_not_in_allowlist",
                )
            else:
                dimensions["evidence"] = _dim(
                    "PASS" if (considered or not allowed) else "PASS",
                    evidence={"used_source_count": len(used_sources)},
                )
            # Source dimension: require digests when evidence present
            missing_digest = False
            for row in considered if isinstance(considered, list) else []:
                if isinstance(row, dict) and not (row.get("digests") or row.get("content_digest")):
                    # empty digests list on empty evidence is ok
                    if row.get("evidence_id"):
                        digests = row.get("digests")
                        if digests is not None and digests == []:
                            missing_digest = True
            dimensions["source"] = _dim(
                "INCONCLUSIVE" if missing_digest else "PASS",
                notes="digest_check" if not missing_digest else "missing_source_digest",
            )

        id_divergence = {
            "attempt_id_differs_from_producer": bool(
                producer and attempt_id and producer != attempt_id
            ),
            "seat_id_differs_from_producer": True,  # recorded when known; default true if no producer seat
            "provider_differs": bool((lineage or {}).get("provider_differs")),
            "model_id_differs": bool((lineage or {}).get("model_id_differs")),
        }
        if producer and attempt_id and producer == attempt_id:
            dimensions["execution"] = _dim(
                "FAIL", notes="same_live_attempt_as_producer"
            )
        elif not attempt_id:
            dimensions["execution"] = _dim("INCONCLUSIVE", notes="missing_attempt_id")
        else:
            # PASS only meaningful together with C1–C5 — enforced at overall aggregation.
            dimensions["execution"] = _dim(
                "PASS",
                evidence={"attempt_id": attempt_id, "run_id": attempt.get("run_id")},
            )

        lin = dict(lineage or {})
        lineage_fields = {
            "provider": lin.get("provider"),
            "model_id": lin.get("model_id"),
            "model_family_or_lineage": lin.get("model_family_or_lineage", "unknown"),
            "gateway_identity": lin.get("gateway_identity"),
        }
        if require_known_lineage and (
            not lineage_fields["provider"] or not lineage_fields["model_id"]
        ):
            dimensions["lineage"] = _dim("INCONCLUSIVE", notes="lineage_required_missing")
        elif lin.get("advertised_independent") and lineage_fields[
            "model_family_or_lineage"
        ] in (None, "unknown"):
            dimensions["lineage"] = _dim(
                "FAIL", notes="unknown_lineage_advertised_independent"
            )
        else:
            dimensions["lineage"] = _dim("PASS", evidence=lineage_fields)

        mechanism = honesty_mechanism or lin.get("mechanism")
        classification = honesty_classification or lin.get("classification")
        if mechanism in _VERIFIED_FAIL_MECHANISMS or classification == "same_model_self_critique":
            dimensions["lineage"] = _dim(
                "FAIL",
                evidence={"mechanism": mechanism, "classification": classification},
                notes="same_model_critique_forbidden_for_verified",
            )
            honesty = {
                "classification": classification or "same_model_self_critique",
                "mechanism": mechanism or "same_model_critique",
            }
        else:
            honesty = {
                "classification": classification,
                "mechanism": mechanism,
            }

        problem_source = (manifest or {}).get("problem_source") if isinstance(manifest, dict) else None
        if problem_source == "task_instructions" and delivered:
            dimensions["prompt"] = _dim("PASS", evidence={"problem_source": problem_source})
        elif not delivered:
            dimensions["prompt"] = _dim("INCONCLUSIVE", notes="context_not_delivered")
        else:
            dimensions["prompt"] = _dim(
                "PASS" if problem_source else "INCONCLUSIVE",
                evidence={"problem_source": problem_source},
            )

        for name in DIMENSION_NAMES:
            dimensions.setdefault(name, _dim("INCONCLUSIVE", notes="not_evaluated"))

        statuses = [dimensions[n]["status"] for n in DIMENSION_NAMES]
        # C9: if context/evidence checks were skipped/INCONCLUSIVE and only IDs differ → not PASS
        id_only = id_divergence.get("attempt_id_differs_from_producer") and not context_ok
        if id_only and all(
            dimensions[n]["status"] in {"PASS", "INCONCLUSIVE"}
            for n in ("execution",)
        ):
            # Force non-PASS when mandatory context failed/inconclusive
            overall = "FAIL" if any(s == "FAIL" for s in statuses) else "INCONCLUSIVE"
        elif any(s == "FAIL" for s in statuses):
            overall = "FAIL"
        elif any(s == "INCONCLUSIVE" for s in statuses):
            overall = "INCONCLUSIVE"
        elif all(s == "PASS" for s in statuses):
            # Still refuse PASS if context was not delivered
            if delivered is False:
                overall = "INCONCLUSIVE"
            else:
                overall = "PASS"
        else:
            overall = "INCONCLUSIVE"

        # Hard rule: missing/unverifiable context → must not PASS
        if delivered is False or context_status in {"FAIL", "INCONCLUSIVE"}:
            if overall == "PASS":
                overall = "FAIL" if context_status == "FAIL" else "INCONCLUSIVE"

        return dimensions, overall, id_divergence, honesty

    def _path(self, assessment_id: str) -> Path:
        if _IASS.fullmatch(assessment_id) is None:
            raise ProgramError(
                "invalid_request",
                "independence_assessment_id is invalid",
                fields=["independence_assessment_id"],
            )
        return self.root / f"{assessment_id}.json"

    def _read_unlocked(self, assessment_id: str) -> dict[str, Any]:
        path = self._path(assessment_id)
        if not path.is_file():
            raise ProgramError(
                "independence_not_passed",
                "independence assessment was not found",
                fields=["independence_assessment_id"],
            )
        data = read_json_object(path, corrupt_code="corrupt_claim")
        if data.get("independence_assessment_id") != assessment_id:
            raise ProgramError("corrupt_claim", "assessment payload is invalid")
        return data

    def _recover_unlocked(self, body: dict[str, Any]) -> dict[str, Any]:
        return recover_pending_if_needed(
            path=self._path(str(body["independence_assessment_id"])),
            body=body,
            events_store=self.events,
            program_id=str(body["program_id"]),
        )

    def _public(self, body: dict[str, Any]) -> dict[str, Any]:
        out = dict(body)
        out.pop("pending_events", None)
        out.pop("audit_pending", None)
        return out


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
