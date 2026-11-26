"""Research-integrity workflows for ED-02..ED-05 (development verification, decisions, custody, readiness).

This module records structure and machine checks. It does not invent people, thresholds,
held-out cases, or scientific results. Synthetic fixtures must set ``synthetic=True`` and
are refused for real evaluation unless a caller explicitly allows them.

Independence and verification statuses are derived from recorded fields, never from
caller slogans. ARC cannot self-certify development ground truth as independent
verification: when the declared verifier matches the declared author (or an excluded
attester), the status cannot be ``independently_verified``.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from evaluation.discovery_protocol import (
    Attestation,
    EvaluationProtocol,
    HeldOutSet,
    ProtocolError,
    Readiness,
    ReferenceVerification,
    assess_readiness,
    code_drift,
    fingerprint_protocol,
    load_protocol,
)
from science.d3_problem_set import ProblemSet, load_problem_set
from science.independent_validation import canonical_fingerprint

VerificationStatus = Literal[
    "unverified",
    "verified_by_author",
    "independently_verified",
    "disputed",
    "unverifiable",
]

EvaluationLifecycle = Literal[
    "draft",
    "incomplete",
    "ready_for_preregistration",
    "preregistered",
    "evaluation_authorized",
    "evaluation_executed",
    "results_verified",
]

FreezeStatus = Literal["unfrozen", "frozen", "revoked"]

REAL_PROTOCOL_PATH = "experiments/evaluation/protocols/d3_e5_heldout_v1.json"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")




class PublishedValueTarget(_Strict):
    """One published development value that requires independent source verification."""

    problem_id: str
    reference_id: str
    value: int | None
    dataset_id: str
    dataset_version: str
    dataset_fingerprint: str
    value_fingerprint: str
    source_ids: list[str] = Field(default_factory=list)
    location: str | None = None
    status_in_set: str


class DevelopmentVerificationRecord(_Strict):
    """A verification attempt bound to one dataset version and one published value."""

    record_id: str
    dataset_id: str
    dataset_version: str
    dataset_fingerprint: str
    problem_id: str
    reference_id: str
    value: int | None
    value_fingerprint: str
    declared_author: str
    declared_verifier: str
    verifier_identity_verified: Literal[False] = False
    status: VerificationStatus
    evidence_reference: str
    method: Literal["checked_against_source_text", "excluded", "unverifiable_note"]
    verified_at: str
    disagreement: str | None = None
    supersedes: str | None = None
    synthetic: bool = False
    limitations: list[str] = Field(default_factory=list)
    record_fingerprint: str

    @model_validator(mode="after")
    def _consistent(self) -> "DevelopmentVerificationRecord":
        if self.status == "independently_verified":
            if _same_person(self.declared_author, self.declared_verifier):
                raise ValueError("the author cannot independently verify their own published values")
            if self.verifier_identity_verified:
                raise ValueError("this tooling does not record independently verified identity")
            if not self.evidence_reference.strip():
                raise ValueError("independent verification needs an evidence reference")
        if self.status == "verified_by_author" and not _same_person(self.declared_author, self.declared_verifier):
            raise ValueError("verified_by_author requires the verifier to be the declared author")
        return self


def value_fingerprint(reference_id: str, value: int | None, dataset_fingerprint: str) -> str:
    return canonical_fingerprint(
        {"reference_id": reference_id, "value": value, "dataset_fingerprint": dataset_fingerprint}
    )


def published_value_targets(dataset: ProblemSet | None = None) -> list[PublishedValueTarget]:
    """List every published development value that ED-02 must verify."""
    dataset = dataset or load_problem_set()
    raw_fp = dataset_fingerprint(dataset)
    author = dataset.authorship.author
    targets: list[PublishedValueTarget] = []
    for problem in dataset.problems:
        for ref in problem.references:
            if ref.origin != "published":
                continue
            targets.append(
                PublishedValueTarget(
                    problem_id=problem.problem_id,
                    reference_id=ref.reference_id,
                    value=ref.value,
                    dataset_id=dataset.dataset_id,
                    dataset_version=dataset.dataset_version,
                    dataset_fingerprint=raw_fp,
                    value_fingerprint=value_fingerprint(ref.reference_id, ref.value, raw_fp),
                    source_ids=list(ref.source_ids),
                    location=ref.location,
                    status_in_set=ref.status,
                )
            )
    _ = author  # authorship is retained on the ProblemSet; targets bind to dataset identity
    return targets


def dataset_fingerprint(dataset: ProblemSet) -> str:
    """Fingerprint of the frozen development identity used by the protocol."""
    from science.d3_problem_set import FROZEN

    entry = FROZEN.get(dataset.dataset_version)
    if entry is None:
        raise ProtocolError(f"development version {dataset.dataset_version} is not frozen")
    return entry["fingerprint"]


def record_development_verification(
    *,
    target: PublishedValueTarget,
    declared_author: str,
    declared_verifier: str,
    status: VerificationStatus,
    evidence_reference: str,
    method: Literal["checked_against_source_text", "excluded", "unverifiable_note"] = "checked_against_source_text",
    verified_at: str | None = None,
    disagreement: str | None = None,
    supersedes: str | None = None,
    synthetic: bool = False,
    record_id: str | None = None,
) -> DevelopmentVerificationRecord:
    """Create one verification record. Does not invent people or mark identity as verified."""
    if status == "independently_verified" and _same_person(declared_author, declared_verifier):
        raise ProtocolError("independent verification requires a verifier other than the author")
    stamp = verified_at or datetime.now(timezone.utc).isoformat()
    rid = record_id or ("vdev-" + hashlib.sha256(f"{target.reference_id}:{stamp}".encode()).hexdigest()[:16])
    limitations = [
        "declared_verifier is a label, not an authenticated or independently verified identity",
        "ARC agents and coding assistants cannot supply independent human verification",
    ]
    body = {
        "record_id": rid,
        "dataset_id": target.dataset_id,
        "dataset_version": target.dataset_version,
        "dataset_fingerprint": target.dataset_fingerprint,
        "problem_id": target.problem_id,
        "reference_id": target.reference_id,
        "value": target.value,
        "value_fingerprint": target.value_fingerprint,
        "declared_author": declared_author,
        "declared_verifier": declared_verifier,
        "verifier_identity_verified": False,
        "status": status,
        "evidence_reference": evidence_reference,
        "method": method,
        "verified_at": stamp,
        "disagreement": disagreement,
        "supersedes": supersedes,
        "synthetic": synthetic,
        "limitations": limitations,
    }
    return DevelopmentVerificationRecord(**body, record_fingerprint=canonical_fingerprint(body))


def verification_still_binds(record: DevelopmentVerificationRecord, target: PublishedValueTarget) -> bool:
    """False when the inspected value or dataset identity changed after the record was made."""
    return (
        record.dataset_fingerprint == target.dataset_fingerprint
        and record.value_fingerprint == target.value_fingerprint
        and record.reference_id == target.reference_id
        and record.value == target.value
    )


def active_verifications(
    records: list[DevelopmentVerificationRecord],
    targets: list[PublishedValueTarget],
) -> dict[str, DevelopmentVerificationRecord]:
    """Latest non-superseded record per reference that still matches the current value."""
    by_ref = {item.reference_id: item for item in targets}
    superseded = {item.supersedes for item in records if item.supersedes}
    active: dict[str, DevelopmentVerificationRecord] = {}
    for record in sorted(records, key=lambda item: item.verified_at):
        if record.record_id in superseded:
            continue
        target = by_ref.get(record.reference_id)
        if target is None or not verification_still_binds(record, target):
            continue
        active[record.reference_id] = record
    return active


def development_verification_summary(
    *,
    dataset: ProblemSet | None = None,
    records: list[DevelopmentVerificationRecord] | None = None,
) -> dict[str, Any]:
    dataset = dataset or load_problem_set()
    targets = published_value_targets(dataset)
    active = active_verifications(list(records or []), targets)
    independent = [
        ref
        for ref, record in active.items()
        if record.status == "independently_verified" and not record.synthetic
    ]
    return {
        "dataset_id": dataset.dataset_id,
        "dataset_version": dataset.dataset_version,
        "dataset_fingerprint": dataset_fingerprint(dataset),
        "declared_author": dataset.authorship.author,
        "published_value_count": len(targets),
        "independently_verified_count": len(independent),
        "unverified_count": len(targets) - len(independent),
        "independent_verification_complete": len(independent) == len(targets) and len(targets) > 0,
        "note": "No independent human verifier is recorded unless supplied externally.",
    }


def to_reference_verifications(
    records: list[DevelopmentVerificationRecord],
) -> list[ReferenceVerification]:
    """Map independent development verification records into readiness inputs."""
    out: list[ReferenceVerification] = []
    for record in records:
        if record.status != "independently_verified" or record.value is None:
            continue
        out.append(
            ReferenceVerification(
                reference_id=record.reference_id,
                value=record.value,
                source_id=record.evidence_reference,
                locator=record.problem_id,
                verified_by=record.declared_verifier,
                method="checked_against_source_text",
                evidence_reference=record.evidence_reference,
                synthetic=record.synthetic,
            )
        )
    return out




class ProtocolDecisionCapture(_Strict):
    """An owner-supplied decision proposal. Not an approval until applied to a complete protocol."""

    decision_id: str
    protocol_id: str
    protocol_version: str
    field: str
    proposed_value: str | float | int | dict[str, Any] | list[Any]
    rationale: str
    decision_owner: str
    decided_at: str
    supporting_evidence: list[str] = Field(default_factory=list)
    approval_status: Literal["proposed", "owner_approved", "rejected"] = "proposed"
    final: bool = False
    supersedes: str | None = None
    identity_verified: Literal[False] = False
    synthetic: bool = False


def validate_decision_capture(capture: ProtocolDecisionCapture, protocol: EvaluationProtocol) -> list[str]:
    """Schema-level checks only. Does not invent or apply values."""
    issues: list[str] = []
    if capture.protocol_id != protocol.protocol_id or capture.protocol_version != protocol.protocol_version:
        issues.append("capture targets a different protocol identity")
    unresolved = set(protocol.unresolved())
    threshold_ids = {item.threshold_id for item in protocol.thresholds}
    decision_ids = {item.decision_id for item in protocol.decisions}
    if capture.decision_id.startswith("T-") or capture.field.startswith("threshold:"):
        tid = capture.decision_id if capture.decision_id in threshold_ids else capture.field.removeprefix("threshold:")
        if tid not in threshold_ids:
            issues.append(f"unknown threshold {tid}")
        else:
            metric = next(t for t in protocol.thresholds if t.threshold_id == tid)
            parent = next(m for m in protocol.metrics if m.metric_id == metric.metric_id)
            if not isinstance(capture.proposed_value, (int, float)):
                issues.append(f"threshold {tid} requires a numeric proposed_value")
            else:
                value = float(capture.proposed_value)
                if parent.kind == "rate" and not 0 <= value <= 1:
                    issues.append(f"rate threshold {tid} must be in [0, 1]")
                if parent.kind == "count" and (value < 0 or value != int(value)):
                    issues.append(f"count threshold {tid} must be a non-negative whole number")
        if tid in threshold_ids:
            status = next(t.status for t in protocol.thresholds if t.threshold_id == tid)
            if status == "descriptive":
                issues.append(
                    f"threshold {tid} is descriptive on this protocol version and is not an acceptance value"
                )
            elif f"threshold:{tid}" not in unresolved:
                issues.append(f"threshold {tid} is already set on this protocol version")
    elif capture.decision_id in decision_ids or capture.field.startswith("decision:"):
        did = capture.decision_id if capture.decision_id in decision_ids else capture.field.removeprefix("decision:")
        if did not in decision_ids:
            issues.append(f"unknown decision {did}")
        if not isinstance(capture.proposed_value, str) or not str(capture.proposed_value).strip():
            issues.append(f"decision {did} requires a non-empty string resolution")
    else:
        issues.append("capture must name a protocol threshold or decision id")
    if capture.approval_status == "owner_approved" and capture.identity_verified:
        issues.append("this tooling cannot mark an owner identity as verified")
    if capture.final and capture.approval_status != "owner_approved":
        issues.append("only an owner_approved capture may be marked final")
    return issues


def unresolved_owner_decisions(protocol: EvaluationProtocol | None = None) -> list[dict[str, Any]]:
    protocol = protocol or load_protocol(REAL_PROTOCOL_PATH)
    rows: list[dict[str, Any]] = []
    for item in protocol.thresholds:
        if item.status == "unresolved":
            rows.append(
                {
                    "id": f"threshold:{item.threshold_id}",
                    "kind": "threshold",
                    "metric_id": item.metric_id,
                    "owner": item.decision_owner,
                    "rationale": item.rationale,
                    "status": "unresolved",
                }
            )
    for item in protocol.decisions:
        if item.status == "unresolved":
            rows.append(
                {
                    "id": f"decision:{item.decision_id}",
                    "kind": "decision",
                    "question": item.question,
                    "owner": item.owner,
                    "status": "unresolved",
                }
            )
    return rows




class HeldOutAccessEvent(_Strict):
    at: str
    actor: str
    action: Literal["declared_custody", "requested_access", "granted_access", "denied_access", "freeze", "revoke"]
    note: str
    actor_identity_verified: Literal[False] = False


class HeldOutCustodyRecord(_Strict):
    """Custody and access metadata for a held-out set. Labels are not verified identity."""

    dataset_id: str
    dataset_version: str
    fingerprint: str
    freeze_status: FreezeStatus = "unfrozen"
    declared_author: str | None = None
    declared_verifier: str | None = None
    declared_custodian: str | None = None
    evaluation_authorization_ref: str | None = None
    access_policy: str
    distinct_from_development: Literal[True] = True
    author_identity_verified: Literal[False] = False
    verifier_identity_verified: Literal[False] = False
    custodian_identity_verified: Literal[False] = False
    audit: list[HeldOutAccessEvent] = Field(default_factory=list)
    limitations: list[str] = Field(
        default_factory=lambda: [
            "A fingerprint is not proof of independent authorship.",
            "A locked repository file is not proof of independent custody.",
            "Declared names are not authenticated or independently verified identities.",
            "Direct filesystem reads are outside this record's enforcement.",
        ]
    )
    synthetic: bool = False


def custody_blocks_evaluation(record: HeldOutCustodyRecord | None, held_out: HeldOutSet | None) -> list[str]:
    blocks: list[str] = []
    if held_out is None:
        blocks.append("no held-out set has been provided")
        return blocks
    if record is None:
        blocks.append("no held-out custody record")
        return blocks
    if record.fingerprint != held_out.fingerprint:
        blocks.append("custody record fingerprint differs from the held-out set")
    if record.freeze_status != "frozen":
        blocks.append(f"held-out set freeze_status is {record.freeze_status}, not frozen")
    if not record.declared_author:
        blocks.append("declared held-out author is missing")
    if not record.declared_verifier:
        blocks.append("declared held-out verifier is missing")
    if not record.declared_custodian:
        blocks.append("declared held-out custodian is missing")
    if record.declared_author and record.declared_verifier and _same_person(record.declared_author, record.declared_verifier):
        blocks.append("held-out verifier matches the declared author")
    if not record.evaluation_authorization_ref:
        blocks.append("evaluation authorization reference is missing")
    return blocks


def held_out_leakage_rules() -> dict[str, Any]:
    """Documented controls. Not an OS isolation boundary against direct file reads."""
    return {
        "protocol_rule": "no_task_identical_to_a_development_task",
        "engineering_rules": [
            "Research agents must not receive held-out expected outputs during development.",
            "Candidate generation must not consume held-out answers.",
            "Thresholds must not change after held-out results are observed without a new protocol version.",
            "Ordinary prompts must not embed protected held-out contents.",
            "Reviewer agents must not receive protected answers before authorization.",
            "Repeated held-out runs for tuning require a new protocol version naming the earlier attempt.",
        ],
        "enforced_in_tooling": [
            "assess_readiness rejects held-out tasks identical to development tasks",
            "preregister refuses incomplete protocols and code drift",
            "HeldOutIdentity rejects development dataset ids/fingerprints",
        ],
        "not_enforced_here": [
            "raw filesystem open() of an external held-out file",
            "operator pasting held-out answers into a prompt",
            "external custody outside this repository",
        ],
    }




def evaluation_lifecycle(
    protocol: EvaluationProtocol,
    *,
    readiness: Readiness | None = None,
    preregistration: dict[str, Any] | None = None,
    attestations: list[Attestation] | None = None,
    run_executed: bool = False,
    results_independently_verified: bool = False,
) -> dict[str, Any]:
    """Machine-checkable lifecycle label. Never upgrades a draft by rewriting status alone."""
    from evaluation.discovery_protocol import verify_preregistration

    readiness = readiness or assess_readiness(protocol, preregistration=preregistration, attestations=attestations)
    allow_synthetic = bool(protocol.synthetic)
    refusals = refuse_incomplete_preregistration(protocol, allow_synthetic=allow_synthetic)
    prereg_issues = (
        verify_preregistration(preregistration, protocol)
        if preregistration is not None
        else ["no preregistration record"]
    )
    if results_independently_verified and run_executed and readiness.status == "ready_for_authorized_evaluation":
        stage: EvaluationLifecycle = "results_verified"
    elif run_executed:
        stage = "evaluation_executed"
    elif readiness.status == "ready_for_authorized_evaluation":
        stage = "evaluation_authorized"
    elif preregistration is not None and not prereg_issues:
        stage = "preregistered"
    elif not refusals:
        stage = "ready_for_preregistration"
    elif protocol.status == "draft":
        stage = "draft"
    else:
        stage = "incomplete"
    return {
        "lifecycle": stage,
        "protocol_id": protocol.protocol_id,
        "protocol_version": protocol.protocol_version,
        "protocol_fingerprint": fingerprint_protocol(protocol),
        "readiness_status": readiness.status,
        "preregistration_refusals": refusals,
        "unresolved": protocol.unresolved(),
        "code_drift": code_drift(protocol),
        "blockers": readiness.blockers,
        "note": "Lifecycle is derived from evidence inputs; changing a status string does not preregister a draft.",
    }


def refuse_incomplete_preregistration(
    protocol: EvaluationProtocol,
    *,
    allow_synthetic: bool = False,
) -> list[str]:
    """Return refusal reasons without writing a preregistration record."""
    problems: list[str] = []
    if protocol.synthetic and not allow_synthetic:
        problems.append("a synthetic test protocol cannot be preregistered as a real evaluation")
    if protocol.status != "complete" or protocol.unresolved():
        problems.append(
            f"the protocol is not complete; unresolved: {', '.join(protocol.unresolved()) or 'status is draft'}"
        )
    drift = code_drift(protocol)
    if drift:
        problems.append(f"evaluated code differs from the recorded identity: {', '.join(drift)}")
    if protocol.held_out is None:
        problems.append("no held-out identity is named on the protocol")
    return problems


def evaluation_evidence_for_report(
    *,
    protocol: EvaluationProtocol | None = None,
    development_summary: dict[str, Any] | None = None,
    custody: HeldOutCustodyRecord | None = None,
    lifecycle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """RP-01-facing evidence panel. Missing evidence stays missing."""
    protocol = protocol or load_protocol(REAL_PROTOCOL_PATH)
    development_summary = development_summary or development_verification_summary()
    lifecycle = lifecycle or evaluation_lifecycle(protocol)
    return {
        "development_data_independently_verified": bool(development_summary.get("independent_verification_complete")),
        "held_out_data_independently_verified": False,
        "protocol_preregistered": lifecycle.get("lifecycle")
        in {"preregistered", "evaluation_authorized", "evaluation_executed", "results_verified"},
        "evaluation_authorized": lifecycle.get("lifecycle")
        in {"evaluation_authorized", "evaluation_executed", "results_verified"},
        "evaluation_performed": lifecycle.get("lifecycle") in {"evaluation_executed", "results_verified"},
        "result_independently_reviewed": False,
        "novelty_independently_confirmed": False,
        "unresolved_decisions": lifecycle.get("unresolved") or [],
        "code_drift": lifecycle.get("code_drift") or [],
        "custody_freeze_status": None if custody is None else custody.freeze_status,
        "limitations": [
            "Scripted or synthetic verification is not independent research verification.",
            "No held-out result is implied by this evidence panel.",
        ],
    }


def _same_person(left: str, right: str) -> bool:
    return left.strip().lower() == right.strip().lower()
