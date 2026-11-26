"""EVAL-02: deterministic offline research benchmark corpus runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agents.e2e_failure_recovery import record_stage_failure, simulate_failure_matrix
from agents.e2e_research_lifecycle import run_canonical_research_lifecycle
from agents.exp_metrics import evaluate_predictions
from agents.iv_claims import verify_claims
from agents.iv_counterexamples import generate_counterexamples
from agents.iv_math_method import verify_mathematical_formulation
from evaluation.research_quality import evaluate_research_bundle
from science.independent_validation import canonical_fingerprint

CORPUS_KIND = "research_benchmark_corpus"
DEFAULT_CORPUS_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "research_benchmark_corpus.json"


def load_corpus(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else DEFAULT_CORPUS_PATH
    payload = json.loads(target.read_text(encoding="utf-8"))
    if payload.get("kind") != CORPUS_KIND:
        raise ValueError("Invalid research benchmark corpus kind")
    if payload.get("held_out_claimed"):
        raise ValueError("Corpus must not claim a held-out set")
    return payload


def run_benchmark_case(case: dict[str, Any]) -> dict[str, Any]:
    """Execute one corpus case through the appropriate offline path."""
    case_id = str(case.get("case_id") or "case")
    family = str(case.get("family") or "lifecycle")
    inputs = case.get("inputs") if isinstance(case.get("inputs"), dict) else {}
    input_fingerprint = canonical_fingerprint(inputs)
    expected = case.get("expected") if isinstance(case.get("expected"), dict) else {}

    try:
        if family == "failure":
            actual = record_stage_failure(
                stage=str(inputs.get("stage") or case_id),
                code=str(inputs.get("code") or case_id),
                detail=str(inputs.get("detail") or "fixture failure"),
                prior_artifacts=inputs.get("prior_artifacts") or {"seed": True},
                retryable=bool(inputs.get("retryable")),
            )
        elif family == "failure_matrix":
            actual = {"failures": simulate_failure_matrix(inputs.get("prior_artifacts"))}
        elif family == "claim_verification":
            actual = {"records": verify_claims(inputs.get("claims"), inputs.get("evidence"))}
        elif family == "math_verification":
            actual = verify_mathematical_formulation(inputs.get("formulation"), target_id=case_id)
        elif family == "counterexamples":
            actual = generate_counterexamples(**{key: value for key, value in inputs.items() if key in {
                "claims", "hypotheses", "methods", "experiment_specs", "verification_records",
                "evidence", "fixture_evaluation", "max_challenges", "experiment_budget",
            }})
        elif family == "metrics":
            actual = evaluate_predictions(**inputs)
        elif family == "lifecycle":
            actual = run_canonical_research_lifecycle(**inputs)
            actual["quality"] = evaluate_research_bundle(actual, case_id=case_id)
        else:
            actual = {"error": f"unknown_family:{family}"}
        failures = _check_expected(actual, expected)
        status = "passed" if not failures else "failed"
    except Exception as exc:  # noqa: BLE001 - corpus must record failures
        actual = {"error": str(exc)}
        failures = [f"exception:{exc}"]
        status = "failed"

    return {
        "case_id": case_id,
        "family": family,
        "input_fingerprint": input_fingerprint,
        "expected": expected,
        "actual_summary": _summarize(actual),
        "failures": failures,
        "status": status,
        "evaluation_criteria": case.get("evaluation_criteria") or [],
        "corpus_class": case.get("corpus_class") or "development_fixture",
        "held_out": False,
    }


def run_corpus(path: str | Path | None = None) -> dict[str, Any]:
    corpus = load_corpus(path)
    results = [run_benchmark_case(case) for case in corpus.get("cases") or [] if isinstance(case, dict)]
    passed = sum(1 for item in results if item["status"] == "passed")
    return {
        "kind": "research_benchmark_run",
        "corpus_id": corpus.get("corpus_id"),
        "corpus_fingerprint": corpus.get("corpus_fingerprint"),
        "case_count": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
        "held_out_used": False,
        "executed_experiments": False,
    }


def _check_expected(actual: Any, expected: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if not expected:
        return failures
    if "status_in" in expected:
        status = None
        if isinstance(actual, dict):
            status = actual.get("status") or actual.get("outcome") or (actual.get("decision") or {}).get("action")
            if status is None and isinstance(actual.get("final_decision"), dict):
                status = actual["final_decision"].get("action")
            if status is None and actual.get("records"):
                status = actual["records"][0].get("outcome")
        if status not in set(expected["status_in"]):
            failures.append(f"status {status!r} not in {expected['status_in']}")
    if expected.get("executed") is False and isinstance(actual, dict) and actual.get("executed") is True:
        failures.append("executed unexpectedly true")
    if expected.get("execution_dispatcher_invoked") is False and isinstance(actual, dict):
        if actual.get("execution_dispatcher_invoked") is True:
            failures.append("execution_dispatcher_invoked true")
    if expected.get("grants_execution") is False and isinstance(actual, dict):
        decision = actual.get("final_decision") or actual.get("decision") or actual
        if isinstance(decision, dict) and decision.get("grants_execution") is True:
            failures.append("grants_execution true")
    if expected.get("correctness_proven") is False and isinstance(actual, dict):
        if actual.get("correctness_proven") is True:
            failures.append("correctness_proven true")
    if expected.get("advance_blocked") is True and isinstance(actual, dict):
        if actual.get("advance_blocked") is not True:
            failures.append("advance_blocked missing")
    if expected.get("undefined_metric") and isinstance(actual, dict):
        metrics = actual.get("metrics") or {}
        name = expected["undefined_metric"]
        if not (isinstance(metrics.get(name), dict) and metrics[name].get("undefined") is True):
            failures.append(f"metric {name} not undefined")
    if expected.get("min_stages") and isinstance(actual, dict):
        if len(actual.get("stages") or []) < int(expected["min_stages"]):
            failures.append("insufficient stages")
    if expected.get("failure_count") and isinstance(actual, dict):
        if len(actual.get("failures") or []) < int(expected["failure_count"]):
            failures.append("failure matrix too small")
    return failures


def _summarize(actual: Any) -> dict[str, Any]:
    if not isinstance(actual, dict):
        return {"type": type(actual).__name__}
    keys = [
        "kind", "status", "outcome", "executed", "execution_dispatcher_invoked",
        "grants_execution", "correctness_proven", "advance_blocked", "case_count",
    ]
    summary = {key: actual.get(key) for key in keys if key in actual}
    if isinstance(actual.get("final_decision"), dict):
        summary["final_action"] = actual["final_decision"].get("action")
    if isinstance(actual.get("decision"), dict):
        summary["action"] = actual["decision"].get("action")
    if isinstance(actual.get("stages"), list):
        summary["stage_count"] = len(actual["stages"])
    if isinstance(actual.get("failures"), list):
        summary["failure_count"] = len(actual["failures"])
    if isinstance(actual.get("records"), list) and actual["records"]:
        summary["first_outcome"] = actual["records"][0].get("outcome")
    return summary
