"""Locked held-out attempts: one per preregistration and held-out set, identity-checked, never overwritten). Everything here uses SYNTHETIC fixtures and invented outcomes; no held-out set exists and no evaluation is run."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import evaluation.locked_run as locked_run
from evaluation.discovery_protocol import preregister
from evaluation.locked_run import RunRefused, audit_run, begin_locked_run, complete_locked_run, compute_metrics
from protocol_fixtures import attestations, held_out, protocol, protocol_data, verifications

OUTCOMES = [
    {"problem_id": "h1", "outcome": "candidate_selected", "case_status": "measured", "selected_origin": "generated_seed", "best_generated_worst_case": 7, "derived_lower_bound": 7, "verified_reference": 7},
    {"problem_id": "h2", "outcome": "tied", "case_status": "measured", "best_generated_worst_case": 8, "derived_lower_bound": 6},
    {"problem_id": "h3", "outcome": "no_candidate_met_criteria", "case_status": "inconclusive", "best_generated_worst_case": 9, "derived_lower_bound": 5},
    {"problem_id": "h4", "outcome": "rejected", "case_status": "excluded", "best_generated_worst_case": None, "derived_lower_bound": 3},
]


def _setup(tmp_path: Path, item: Any = None) -> dict[str, Any]:
    item = item or protocol()
    path = preregister(item, tmp_path / "prereg", created_at="2026-10-26T00:00:00Z", allow_synthetic=True)
    record = json.loads(path.read_text(encoding="utf-8"))
    return {"protocol": item, "preregistration": record, "held_out": held_out(), "runs_dir": tmp_path / "runs"}


def _begin(context: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return begin_locked_run(
        **context,
        started_at="2026-10-26T01:00:00Z",
        operator="Fixture Operator",
        reference_verifications=verifications(),
        attestations=attestations(context["preregistration"]["record_fingerprint"]),
        allow_synthetic=True,
        **extra,
    )


def _complete(context: dict[str, Any], lock: dict[str, Any], outcomes: list[dict[str, Any]] = OUTCOMES, **extra: Any) -> dict[str, Any]:
    return complete_locked_run(lock=lock, outcomes=copy.deepcopy(outcomes), ended_at="2026-10-26T02:00:00Z", **context, **extra)


def test_an_attempt_cannot_start_before_readiness(tmp_path: Path) -> None:
    context = _setup(tmp_path)
    with pytest.raises(RunRefused, match="awaiting_independent_review"):
        begin_locked_run(**context, started_at="t", operator="o", reference_verifications=verifications(), allow_synthetic=True)
    with pytest.raises(RunRefused, match="not_ready"):
        begin_locked_run(**context, started_at="t", operator="o", reference_verifications=verifications(), attestations=attestations(context["preregistration"]["record_fingerprint"]))
    assert not list(context["runs_dir"].glob("*")) if context["runs_dir"].exists() else True


def test_one_attempt_per_preregistration_and_held_out_set(tmp_path: Path) -> None:
    context = _setup(tmp_path)
    lock = _begin(context)
    lock_file = next(context["runs_dir"].glob("*.lock.json"))
    before = lock_file.read_bytes()
    assert lock["status"] == "started" and lock["synthetic"] is True and lock["preregistration_fingerprint"] == context["preregistration"]["record_fingerprint"]
    with pytest.raises(RunRefused, match="already have a locked attempt"):
        _begin(context)
    assert lock_file.read_bytes() == before
    assert "consumed" in audit_run(lock, None, context["preregistration"])[-1]


def test_results_keep_every_outcome_and_are_written_once(tmp_path: Path) -> None:
    context = _setup(tmp_path)
    lock = _begin(context)
    result = _complete(context, lock)
    assert result["status"] == "completed" and result["invalidation_reasons"] == []
    assert [item["problem_id"] for item in result["per_problem"]] == ["h1", "h2", "h3", "h4"]
    assert result["cases"] == {"h1": None, "h2": "tied", "h3": "inconclusive", "h4": "excluded"}
    assert result["excluded_from_denominators"] == [{"problem_id": "h4", "case": "excluded"}]
    assert result["metrics"]["selection_rate"] == {"value": 1 / 3, "numerator": 1, "denominator": 3}
    assert result["metrics"]["optimum_rate"] == {"value": 1.0, "numerator": 1, "denominator": 1}
    assert result["metrics"]["contradictions"]["value"] == 0
    assert result["metrics"]["cases"]["counts"] == {"excluded": 1, "inconclusive": 1, "selected": 1, "tied": 1}
    assert {item["hypothesis_id"]: item["verdict"] for item in result["hypotheses"]} == {"H1": "met", "H2": "not_met"}
    assert audit_run(lock, result, context["preregistration"]) == []
    result_file = next(context["runs_dir"].glob("*.result.json"))
    before = result_file.read_bytes()
    with pytest.raises(RunRefused, match="never overwritten"):
        _complete(context, lock)
    assert result_file.read_bytes() == before


def test_blocked_failed_and_contradicting_outcomes_are_counted_not_dropped() -> None:
    outcomes = [
        {"problem_id": "a", "outcome": "blocked", "case_status": "inconclusive"},
        {"problem_id": "b", "error": "RuntimeError", "outcome": None, "case_status": None},
        {"problem_id": "c", "outcome": "candidate_selected", "case_status": "measured", "selected_origin": "generated_seed", "best_generated_worst_case": 4, "derived_lower_bound": 5},
        {"problem_id": "d", "outcome": "candidate_selected", "case_status": "measured", "selected_origin": "baseline", "audit_blocked": True},
    ]
    calculated = compute_metrics(protocol(), outcomes)
    assert calculated["cases"] == {"a": "inconclusive", "b": "failed", "c": None, "d": None}
    assert calculated["metrics"]["selection_rate"]["denominator"] == 4 and calculated["metrics"]["selection_rate"]["numerator"] == 1
    assert calculated["metrics"]["contradictions"] == {"value": 2, "problems": ["c", "d"]}
    assert calculated["hypotheses"][0]["verdict"] == "not_met"
    empty = compute_metrics(protocol(), [{"problem_id": "x", "outcome": "rejected", "case_status": "excluded"}])
    assert empty["metrics"]["selection_rate"]["value"] is None and empty["hypotheses"][1]["verdict"] == "undetermined"


def test_identity_mismatches_invalidate_the_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    context = _setup(tmp_path)
    lock = _begin(context)
    changed = protocol(thresholds=[protocol_data()["thresholds"][0], {**protocol_data()["thresholds"][1], "value": 0.2}])
    files = dict(lock["code_identity"])
    files["src/science/comparison_generator.py"] = "0" * 64
    monkeypatch.setattr(locked_run, "code_fingerprints", lambda names: files)
    result = complete_locked_run(
        lock=lock, protocol=changed, preregistration=context["preregistration"], held_out=held_out(fingerprint="d" * 64),
        outcomes=OUTCOMES[:3], runs_dir=context["runs_dir"], ended_at="t", deviations=["skipped two problems"],
    )
    reasons = " | ".join(result["invalidation_reasons"])
    assert result["status"] == "invalidated"
    for text in ("amend it as a new version", "protocol differs", "configuration differs", "held-out set differs", "code changed during the attempt", "3 distinct outcomes", "not permitted"):
        assert text in reasons, text
    assert result["per_problem"] and "invalidated" in audit_run(lock, result, context["preregistration"])[-1]


def test_tampering_with_any_record_is_reported_by_the_audit(tmp_path: Path) -> None:
    context = _setup(tmp_path)
    lock = _begin(context)
    result = _complete(context, lock, deviations=["documented infrastructure interruption"])
    assert result["status"] == "completed"
    edited = copy.deepcopy(result)
    edited["metrics"]["selection_rate"]["value"] = 1.0
    assert "the result record was edited" in audit_run(lock, edited, context["preregistration"])
    resealed = locked_run._seal({key: value for key, value in edited.items() if key != "record_fingerprint"})
    assert "outputs do not match their fingerprint" in " ".join(audit_run(lock, resealed, context["preregistration"]))
    forged_lock = {**lock, "operator": "someone else"}
    assert "the lock record was edited" in audit_run(forged_lock, result, context["preregistration"])


def test_a_repeat_needs_a_new_version_naming_the_earlier_attempt(tmp_path: Path) -> None:
    context = _setup(tmp_path)
    first = _begin(context)
    log = protocol_data()["change_record"]
    latest = [context["preregistration"]]

    def amended(**change: Any) -> dict[str, Any]:
        version = change.pop("version")
        entry = {"version": version, "date": "2026-10-27", "change": "repeat", "reason": "documented interruption", "supersedes": latest[-1]["protocol_fingerprint"], **change}
        item = protocol(protocol_version=version, change_record=[*log, entry])
        path = preregister(item, tmp_path / "prereg", created_at="t", allow_synthetic=True)
        latest.append(json.loads(path.read_text(encoding="utf-8")))
        return {**context, "protocol": item, "preregistration": latest[-1]}

    silent = amended(version="1.0.1")
    with pytest.raises(RunRefused, match="must name it in repeats_run"):
        _begin(silent)
    named = amended(version="1.0.2", repeats_run=first["record_fingerprint"])
    second = _begin(named)
    assert second["preregistration_fingerprint"] != first["preregistration_fingerprint"]
    assert len(list(context["runs_dir"].glob("*.lock.json"))) == 2


def test_records_are_reproducible_for_the_same_inputs(tmp_path: Path) -> None:
    results = []
    for name in ("one", "two"):
        context = _setup(tmp_path / name)
        lock = _begin(context)
        results.append(_complete(context, lock))
    assert results[0]["output_fingerprint"] == results[1]["output_fingerprint"]
    assert results[0]["protocol_fingerprint"] == results[1]["protocol_fingerprint"]
    assert results[0]["configuration_fingerprint"] == results[1]["configuration_fingerprint"]
    assert compute_metrics(protocol(), OUTCOMES) == compute_metrics(protocol(), copy.deepcopy(OUTCOMES))
