"""One locked held-out evaluation attempt per preregistration and held-out set . ``begin_locked_run`` refuses unless readiness is ``ready_for_authorized_evaluation`` for the given evidence, then
writes a lock record with exclusive create; the lock is the attempt. A second attempt with the same protocol version
and held-out set is refused, including after a crash. A repeat needs a new protocol version whose change record names
the earlier lock and a reason. ``complete_locked_run`` re-checks every identity, computes the preregistered metrics,
keeps every per-problem outcome (failures, ties, exclusions, blocked and inconclusive cases included) and writes the
result once; a mismatch invalidates the result rather than stopping silently. ``audit_run`` re-verifies the chain. The integrity limits in ``discovery_protocol.INTEGRITY`` apply: these are local files, protected against accidental
overwrite by these tools, not against a person with write access."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Any

from evaluation.discovery_protocol import (
    INTEGRITY,
    Attestation,
    EvaluationProtocol,
    HeldOutSet,
    ProtocolError,
    ReferenceVerification,
    assess_readiness,
    code_fingerprints,
    fingerprint_protocol,
    verify_preregistration,
)
from science.independent_validation import canonical_fingerprint

LOCK_KIND = "locked_evaluation_attempt"
RESULT_KIND = "locked_evaluation_result"
_GENERATED = ("generated_seed", "revision")


class RunRefused(ProtocolError):
    """A locked attempt cannot start or be recorded."""


def _seal(record: dict[str, Any]) -> dict[str, Any]:
    record["record_fingerprint"] = canonical_fingerprint({key: value for key, value in record.items() if key != "record_fingerprint"})
    return record


def _sealed(record: dict[str, Any]) -> bool:
    return record.get("record_fingerprint") == canonical_fingerprint({key: value for key, value in record.items() if key != "record_fingerprint"})


def _write_once(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\r\n") as handle:
            handle.write(json.dumps(record, indent=2) + "\n")
    except FileExistsError as exc:
        raise RunRefused(f"{path.name} already exists; locked evaluation records are never overwritten") from exc


def configuration_fingerprint(protocol: EvaluationProtocol) -> str:
    """The parts of the protocol that decide how candidates are generated, compared and scored."""
    fields = ("scope", "generation", "comparison", "metrics", "thresholds", "case_rules", "reference_policy", "execution")
    return canonical_fingerprint(protocol.model_dump(mode="json", include=set(fields)))


def _stem(protocol: EvaluationProtocol, held_out_fingerprint: str) -> str:
    return f"{protocol.protocol_id}_v{protocol.protocol_version}_{held_out_fingerprint[:16]}"


def begin_locked_run(
    *,
    protocol: EvaluationProtocol,
    preregistration: dict[str, Any],
    held_out: HeldOutSet,
    runs_dir: Path | str,
    started_at: str,
    operator: str,
    reference_verifications: list[ReferenceVerification] | None = None,
    attestations: list[Attestation] | None = None,
    allow_synthetic: bool = False,
) -> dict[str, Any]:
    readiness = assess_readiness(
        protocol,
        preregistration=preregistration,
        held_out=held_out,
        reference_verifications=reference_verifications,
        attestations=attestations,
        allow_synthetic=allow_synthetic,
    )
    if readiness.status != "ready_for_authorized_evaluation":
        reasons = [text for items in readiness.blockers.values() for text in items]
        raise RunRefused(f"not ready ({readiness.status}): {'; '.join(reasons)}")
    if preregistration.get("held_out") != held_out.identity().model_dump(mode="json"):
        raise RunRefused("the held-out set differs from the preregistered identity")
    runs_dir = Path(runs_dir)
    earlier = sorted(runs_dir.glob(f"{protocol.protocol_id}_v*_{held_out.fingerprint[:16]}.lock.json"))
    stem = _stem(protocol, held_out.fingerprint)
    for path in earlier:
        if path.name == f"{stem}.lock.json":
            raise RunRefused("this preregistration and held-out set already have a locked attempt; a repeat needs a new protocol version")
        previous = json.loads(path.read_text(encoding="utf-8"))
        change = protocol.change_record[-1]
        if change.repeats_run != previous.get("record_fingerprint"):
            raise RunRefused(f"{path.name} is an earlier attempt on this held-out set; the new version's change record must name it in repeats_run with a reason")
    lock = _seal(
        {
            "kind": LOCK_KIND,
            "synthetic": readiness.synthetic,
            "status": "started",
            "preregistration_fingerprint": preregistration["record_fingerprint"],
            "protocol_fingerprint": fingerprint_protocol(protocol),
            "configuration_fingerprint": configuration_fingerprint(protocol),
            "held_out": held_out.identity().model_dump(mode="json"),
            "code_identity": code_fingerprints(tuple(protocol.code.files)),
            "started_at": started_at,
            "operator": operator,
            "environment": {"python": platform.python_version(), "implementation": platform.python_implementation()},
            "readiness": readiness.model_dump(mode="json"),
        }
    )
    _write_once(runs_dir / f"{stem}.lock.json", lock)
    return lock




def case_of(outcome: dict[str, Any]) -> str | None:
    """Which preregistered case an outcome falls under; None for a run that ended with a selection."""
    if outcome.get("error"):
        return "failed"
    status, result = outcome.get("case_status"), outcome.get("outcome")
    if status == "excluded":
        return "excluded"
    if status == "inconclusive":
        return "inconclusive"
    if result == "blocked":
        return "blocked"
    if result == "tied":
        return "tied"
    if result in ("rejected", "unsupported"):
        return "unsupported"
    if result == "candidate_selected":
        return None
    return "failed"


def compute_metrics(protocol: EvaluationProtocol, outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    treatment = {rule.case: rule.treatment for rule in protocol.case_rules}
    cases = {item["problem_id"]: case_of(item) for item in outcomes}
    counted = [item for item in outcomes if cases[item["problem_id"]] is None or treatment[cases[item["problem_id"]]] == "in_denominator_not_success"]
    excluded = [{"problem_id": item["problem_id"], "case": cases[item["problem_id"]]} for item in outcomes if item not in counted]
    values: dict[str, Any] = {}
    for metric in protocol.metrics:
        if metric.calculation == "generated_selection_rate":
            hits = sum(1 for item in counted if cases[item["problem_id"]] is None and item.get("selected_origin") in _GENERATED)
            values[metric.metric_id] = {"value": hits / len(counted) if counted else None, "numerator": hits, "denominator": len(counted)}
        elif metric.calculation == "verified_optimum_rate":
            eligible = [item for item in counted if item.get("verified_reference") is not None]
            hits = sum(1 for item in eligible if item.get("best_generated_worst_case") == item["verified_reference"])
            values[metric.metric_id] = {"value": hits / len(eligible) if eligible else None, "numerator": hits, "denominator": len(eligible)}
        elif metric.calculation == "evaluator_contradictions":
            flagged = []
            for item in outcomes:
                best = item.get("best_generated_worst_case")
                floors = [value for value in (item.get("derived_lower_bound"), item.get("verified_reference")) if value is not None]
                if item.get("audit_blocked") or (best is not None and any(best < floor for floor in floors)):
                    flagged.append(item["problem_id"])
            values[metric.metric_id] = {"value": len(flagged), "problems": flagged}
        else:
            counts: dict[str, int] = {}
            for case in cases.values():
                counts[case or "selected"] = counts.get(case or "selected", 0) + 1
            values[metric.metric_id] = {"value": None, "counts": dict(sorted(counts.items()))}
    hypotheses = []
    thresholds = {item.threshold_id: item for item in protocol.thresholds}
    for hypothesis in protocol.hypotheses:
        threshold = thresholds[hypothesis.threshold_id]
        value = values[hypothesis.metric_id]["value"]
        if value is None or threshold.value is None:
            verdict = "undetermined"
        else:
            met = value >= threshold.value if threshold.comparator == ">=" else value <= threshold.value
            verdict = "met" if met else "not_met"
        hypotheses.append({"hypothesis_id": hypothesis.hypothesis_id, "metric_id": hypothesis.metric_id, "value": value, "threshold": threshold.value, "comparator": threshold.comparator, "verdict": verdict})
    return {"metrics": values, "hypotheses": hypotheses, "cases": cases, "excluded_from_denominators": excluded}




def complete_locked_run(
    *,
    lock: dict[str, Any],
    protocol: EvaluationProtocol,
    preregistration: dict[str, Any],
    held_out: HeldOutSet,
    outcomes: list[dict[str, Any]],
    runs_dir: Path | str,
    ended_at: str,
    errors: list[str] | None = None,
    deviations: list[str] | None = None,
) -> dict[str, Any]:
    """Record the attempt's result once. Identity mismatches and unpermitted deviations invalidate it; nothing is dropped."""
    invalid: list[str] = []
    if not _sealed(lock):
        invalid.append("the lock record was edited")
    if lock.get("preregistration_fingerprint") != preregistration.get("record_fingerprint"):
        invalid.append("the preregistration differs from the one the attempt started with")
    invalid += verify_preregistration(preregistration, protocol)
    if lock.get("protocol_fingerprint") != fingerprint_protocol(protocol):
        invalid.append("the protocol differs from the one the attempt started with")
    if lock.get("configuration_fingerprint") != configuration_fingerprint(protocol):
        invalid.append("the configuration differs from the one the attempt started with")
    if lock.get("held_out") != held_out.identity().model_dump(mode="json"):
        invalid.append("the held-out set differs from the one the attempt started with")
    current = code_fingerprints(tuple(protocol.code.files))
    if current != lock.get("code_identity"):
        invalid.append("evaluated code changed during the attempt")
    ids = [item.get("problem_id") for item in outcomes]
    if len(ids) != len(held_out.tasks) or len(set(ids)) != len(ids):
        invalid.append(f"{len(set(ids))} distinct outcomes recorded for {len(held_out.tasks)} held-out problems")
    unpermitted = [item for item in deviations or [] if item not in protocol.analysis.permitted_deviations]
    if unpermitted:
        invalid.append(f"deviations not permitted by the protocol: {unpermitted}")
    calculated = compute_metrics(protocol, outcomes)
    output = {"per_problem": outcomes, **calculated}
    result = _seal(
        {
            "kind": RESULT_KIND,
            "synthetic": bool(lock.get("synthetic")),
            "status": "invalidated" if invalid else "completed",
            "invalidation_reasons": invalid,
            "lock_fingerprint": lock.get("record_fingerprint"),
            "preregistration_fingerprint": preregistration.get("record_fingerprint"),
            "protocol_fingerprint": fingerprint_protocol(protocol),
            "configuration_fingerprint": configuration_fingerprint(protocol),
            "held_out": held_out.identity().model_dump(mode="json"),
            "code_identity_at_end": current,
            "started_at": lock.get("started_at"),
            "ended_at": ended_at,
            "errors": list(errors or []),
            "deviations": list(deviations or []),
            **output,
            "output_fingerprint": canonical_fingerprint(output),
            "reproduction": {
                "protocol_fingerprint": fingerprint_protocol(protocol),
                "held_out_fingerprint": held_out.fingerprint,
                "code_identity": current,
                "note": "Rerunning needs the same code, protocol and held-out set; a rerun is a new attempt under a new protocol version.",
            },
            "integrity": INTEGRITY,
        }
    )
    _write_once(Path(runs_dir) / f"{_stem(protocol, held_out.fingerprint)}.result.json", result)
    return result


def audit_run(lock: dict[str, Any], result: dict[str, Any] | None, preregistration: dict[str, Any]) -> list[str]:
    """Issues in the chain preregistration -> lock -> result. A lock without a result is a consumed attempt."""
    issues: list[str] = []
    if not _sealed(preregistration):
        issues.append("the preregistration record was edited")
    if not _sealed(lock):
        issues.append("the lock record was edited")
    if lock.get("preregistration_fingerprint") != preregistration.get("record_fingerprint"):
        issues.append("the lock names another preregistration")
    if result is None:
        issues.append("the attempt started but has no result; it is consumed, and a repeat needs a new protocol version")
        return issues
    if not _sealed(result):
        issues.append("the result record was edited")
    if result.get("lock_fingerprint") != lock.get("record_fingerprint"):
        issues.append("the result names another lock")
    output = {key: result.get(key) for key in ("per_problem", "metrics", "hypotheses", "cases", "excluded_from_denominators")}
    if canonical_fingerprint(output) != result.get("output_fingerprint"):
        issues.append("the result's outputs do not match their fingerprint")
    if result.get("status") == "invalidated":
        issues.append(f"the result is invalidated: {'; '.join(result.get('invalidation_reasons') or [])}")
    return issues
