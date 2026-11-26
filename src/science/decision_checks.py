"""Check results (E1 contract) from this domain's records: structured claim checks and registered computations.

These adapters own everything domain-specific. The decision rules see only the field-neutral result.
"""

from __future__ import annotations

from typing import Any

from agents.decision_record import ArtifactRef, CheckerIdentity, CheckResult, CheckScope, EvidenceItem

_REFUTED = ("contradicts_derived_bound", "refuted_by_witness")
_SUPPORTED = ("established_by_checked_derivation", "implied_by_derived_bound", "consistent_with_enumeration")
SIMULATION_LIMITATIONS = (
    "A registered computation under a stated model is not empirical evidence; physical validity is not assessed.",
    "The computation evaluates the planned settings only; it is not compared with the hypothesis's predictions.",
)


def claim_check_result(section: dict[str, Any], *, subject_id: str, reviewer_id: str) -> CheckResult:
    """A claim-check record with its independent audit status, as one mechanical check on the hypothesis's claim."""
    record = section["record"]
    audit = section.get("independent_check")
    claim = record["claim"]
    outcome = record["outcome"]
    bounded = claim.get("high") is not None
    common: dict[str, Any] = {
        "check_id": f"claim_check:{record['fingerprint'][:16]}",
        "purpose": "Check the structured claim against derived bounds, recounted witnesses, enumeration and checked derivations.",
        "subject_id": subject_id,
        "category": "mechanical",
        "evidence_kind": "mathematical",
        "scope": CheckScope(
            description=f"{record['statement']} Applies to the stated integer range only.",
            covers_subject=outcome == "established_by_checked_derivation" or (bounded and outcome in _SUPPORTED),
        ),
        "findings": [f"Outcome {outcome}; independent audit {audit}.", *record.get("reasons", [])],
        "provenance": [
            ArtifactRef(kind="claim_check", reference=record["kind"], fingerprint=record["fingerprint"]),
            ArtifactRef(kind="bound_reference", reference=record["bound_reference"]["reference"]),
        ],
        "assumptions": list(record.get("assumptions", [])),
        "limitations": list(record.get("limitations", [])),
        "checker": CheckerIdentity(implementation="claim_checker", version=record["version"]),
        "reviewer_id": reviewer_id,
    }
    evidence = EvidenceItem(reference=record["fingerprint"], role="context", detail=record["statement"])
    if audit != "matched":
        return CheckResult(**common, status="blocked", evidence=[evidence], abstention_reasons=["audit_rejected"])
    if not record["bound_reference"].get("applies", True):
        return CheckResult(**common, status="inconclusive", evidence=[evidence], abstention_reasons=["out_of_scope"])
    if outcome in _REFUTED:
        counterexamples = [
            f"n = {entry['n']}: {entry['status']}"
            + (f", witness {entry['witness']['values']} with count {entry['witness']['count']}" if entry.get("witness") else "")
            for entry in record["sizes"]
            if entry["status"] in ("contradicted", "refuted")
        ]
        return CheckResult(**common, status="failed", evidence=[evidence], counterexamples=counterexamples)
    if outcome in _SUPPORTED:
        support = evidence.model_copy(update={"role": "supports"})
        return CheckResult(**common, status="passed", evidence=[support])
    return CheckResult(**common, status="inconclusive", evidence=[evidence], abstention_reasons=["insufficient_evidence"])


def simulation_check_result(physics: dict[str, Any], *, subject_id: str, reviewer_id: str) -> CheckResult:
    """A registered computation planned from the hypothesis and its independent recomputation.

    It never passes: computing the planned settings neither supports nor refutes the hypothesis's predictions.
    """
    status = physics.get("status")
    audit = physics.get("audit") if isinstance(physics.get("audit"), dict) else {}
    operation = f"{physics.get('operation')}@{physics.get('operation_version')}"
    errors = [f"{item.get('code')}: {item.get('message')}" for item in physics.get("errors") or [] if isinstance(item, dict)]
    common: dict[str, Any] = {
        "check_id": f"computation:{physics.get('computation_result_id') or physics.get('template_id') or status}",
        "purpose": "Compute the hypothesis's planned settings with a registered operation and recompute them independently.",
        "subject_id": subject_id,
        "category": "mechanical",
        "evidence_kind": "simulated_performance",
        "scope": CheckScope(
            description=f"Operation {operation} at the planned inputs with tolerances "
            f"{physics.get('absolute_tolerance')} absolute and {physics.get('relative_tolerance')} relative.",
            covers_subject=False,
        ),
        "findings": [str(item.get("statement")) for item in physics.get("findings") or [] if isinstance(item, dict) and item.get("statement")]
        + errors,
        "provenance": [
            ArtifactRef(
                kind="computation_request",
                reference=str(physics.get("computation_result_id") or status),
                fingerprint=physics.get("computation_request_fingerprint"),
            )
        ],
        "limitations": list(SIMULATION_LIMITATIONS),
        "checker": CheckerIdentity(implementation=str(physics.get("engine") or "registered_operation"), version=str(physics.get("stage_version"))),
        "reviewer_id": reviewer_id,
    }
    if status in ("computed", "evaluated") and audit.get("status") == "matched":
        evidence = [EvidenceItem(reference=str(physics["computation_result_id"]), role="context", detail=f"Audit matched ({operation}).")]
        return CheckResult(**common, status="inconclusive", evidence=evidence, abstention_reasons=["prediction_not_compared"])
    if status == "failed":
        reason = "audit_rejected" if audit.get("status") not in (None, "matched") else "tool_failure"
        return CheckResult(**common, status="blocked", abstention_reasons=[reason])
    reason = "unsupported" if status == "unsupported" else "refused"
    return CheckResult(**common, status="blocked", abstention_reasons=[reason])
