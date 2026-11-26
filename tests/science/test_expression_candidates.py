"""The expression-model capability driven through the shared method-development engine.

Observations come from registered in-process simulations. Recovering the law a simulator implements shows that the
loop constructs, checks, diagnoses, revises and selects; it is not a discovery and says nothing about measurements.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from agents.method_development import Observations, ProblemSpecification, develop_methods, reproduce, verify_record
from science.expression_candidates import ExpressionModelCapability

JERK = {"x0": 1.0, "v0": 2.0, "a0": 0.5, "jerk": 0.3, "duration": 4.0, "sample_count": 41}


def _problem(operation: str = "simulate_constant_jerk", request: dict[str, Any] | None = None, **changes: Any) -> dict[str, Any]:
    inputs = {
        "operation": operation,
        "request": request or JERK,
        "fit_until": 2.0,
        "tolerance": 1e-6,
        "max_terms": 5,
        "max_power": 5,
        **changes.pop("inputs", {}),
    }
    problem = {
        "problem_id": "position-model",
        "domain": "physics",
        "question": "What expression in t describes the position of this trajectory?",
        "objective": "Predict position over the whole simulated duration within tolerance.",
        "scope": "Position of the registered trajectory over its simulated duration.",
        "required_evidence": ["simulated_performance"],
        "success_criteria": [
            {"measure": "max_relative_error", "comparator": "<=", "threshold": 1e-6},
            {"measure": "parameter_count", "comparator": "<=", "threshold": 4},
        ],
        "primary": {"measure": "max_relative_error", "direction": "minimize"},
        "resolution": 1e-9,
        "tie_breaks": [{"measure": "parameter_count", "direction": "minimize"}],
        "baselines": [
            {"payload": {"form": "c0", "parameters": ["c0"]}, "rationale": "Constant position."},
            {"payload": {"form": "c0 + c1*t", "parameters": ["c0", "c1"]}, "rationale": "Constant velocity."},
        ],
        "budget": {"max_candidates": 8, "max_revisions": 4, "max_depth": 3},
        "domain_inputs": inputs,
    }
    return {**problem, **changes}


def _seed(form: str, *parameters: str, why: str = "a candidate model") -> dict[str, Any]:
    return {"payload": {"form": form, "parameters": list(parameters)}, "rationale": why}


SEEDS = [
    _seed("a + b*t", "a", "b", why="Linear motion, with renamed parameters."),
    _seed("c0*exp(t)", "c0", why="Exponential growth."),
    _seed("c0 + c1*t + c2*t^2", "c0", "c1", "c2", why="Constant acceleration."),
]


def _by_form(record: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    found: dict[str, list[dict[str, Any]]] = {}
    for item in record["candidates"]:
        found.setdefault(item["payload"]["form"], []).append(item)
    return found


def test_the_loop_rejects_bad_candidates_revises_a_refuted_one_and_selects_the_checked_revision() -> None:
    record = develop_methods(_problem(), SEEDS, ExpressionModelCapability())
    candidates = {item["candidate_id"]: item for item in record["candidates"]}
    assert candidates["cand-003"]["status"] == "duplicate" and candidates["cand-003"]["duplicate_of"] == "cand-002"
    assert candidates["cand-004"]["status"] == "invalid" and "dimensionally invalid" in candidates["cand-004"]["issues"][0]

    quadratic = candidates["cand-005"]
    assert record["decisions"]["cand-005"]["outcome"] == "refuted"
    range_check = next(check for check in record["evaluations"]["cand-005"]["checks"] if check["check_id"] == "range:cand-005")
    assert range_check["status"] == "failed" and any("(held out)" in text for text in range_check["counterexamples"])
    [diagnosis] = [item for item in record["diagnoses"] if item["candidate_id"] == "cand-005"]
    assert "t^3" in diagnosis["weakness"]

    revision = next(item for item in record["candidates"] if item["parent_id"] == quadratic["candidate_id"])
    assert revision["origin"] == "revision" and revision["diagnosis_id"] == diagnosis["diagnosis_id"]
    assert revision["payload"] == {"form": "c0 + c1*t + c2*t^2 + c3*t^3", "parameters": ["c0", "c1", "c2", "c3"]}
    decision = record["decisions"][revision["candidate_id"]]
    assert decision["outcome"] == "supported_within_scope" and decision["maturity"] == "checked"
    parameters = record["evaluations"][revision["candidate_id"]]["artifacts"]["parameters"]
    assert parameters == pytest.approx({"c0": 1.0, "c1": 2.0, "c2": 0.25, "c3": 0.05}, abs=1e-9)

    assert record["selection"]["candidate_id"] == revision["candidate_id"] and record["outcome"] == "candidate_selected"
    baseline_outcomes = {item["baseline_id"]: item["outcome"] for item in record["comparisons"] if item["candidate_id"] == revision["candidate_id"]}
    assert baseline_outcomes == {"cand-001": "better", "cand-002": "better"}
    assert all(record["decisions"][cid]["outcome"] == "refuted" for cid in ("cand-001", "cand-002"))
    assert record["experiment_executed"] is False and record["established"] is False


def test_an_overfitted_candidate_is_pruned_toward_the_complexity_criterion() -> None:
    quartic = _seed("c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4", "c0", "c1", "c2", "c3", "c4", why="A generous quartic.")
    record = develop_methods(_problem(), [quartic], ExpressionModelCapability())
    assert record["decisions"]["cand-003"]["outcome"] == "supported_within_scope"
    assert any("parameter_count" in text for text in record["selection"]["not_eligible"]["cand-003"])
    [diagnosis] = record["diagnoses"]
    assert "c4*t^4" in diagnosis["evidence"][0]
    pruned = record["candidates"][-1]
    assert pruned["parent_id"] == "cand-003" and pruned["payload"]["parameters"] == ["c0", "c1", "c2", "c3"]
    assert record["selection"]["candidate_id"] == pruned["candidate_id"]


def test_reviewer_independence_is_computed_and_reported_honestly() -> None:
    record = develop_methods(_problem(), SEEDS, ExpressionModelCapability())
    decision = record["decisions"][record["selection"]["candidate_id"]]
    independence = {entry["reviewer_id"]: entry["independence"] for entry in decision["ledger"]["entries"]}
    assert independence == {"least_squares_fit": "not_independent", "independent_evaluation": "partially_independent"}
    assert decision["independent_support"] is False
    assert "No reviewer independent of the generator supports this decision." in decision["limitations"]


def test_a_law_outside_the_representation_ends_without_a_selection() -> None:
    harmonic = {"x0": 1.0, "v0": 0.0, "omega": 2.0, "duration": 6.0, "sample_count": 61}
    problem = _problem("simulate_simple_harmonic_motion", harmonic, inputs={"fit_until": 3.0, "max_terms": 4})
    record = develop_methods(problem, [_seed("c0 + c1*t^2", "c0", "c1", why="Small-angle expansion.")], ExpressionModelCapability())
    assert record["outcome"] == "no_candidate_met_criteria" and record["selection"]["candidate_id"] is None
    evaluated = [cid for cid, item in record["decisions"].items() if cid not in ("cand-001", "cand-002")]
    assert evaluated and all(record["decisions"][cid]["outcome"] == "refuted" for cid in evaluated)
    assert record["diagnoses"] and any("no room for another term" in item["weakness"] or "representation may be inadequate" in item["weakness"] for item in record["diagnoses"])
    assert all(cid in record["selection"]["not_eligible"] for cid in evaluated)
    assert any("not a discovery" in text for text in record["limitations"])


def test_a_candidate_that_fits_its_training_samples_can_still_fail_on_held_out_ones() -> None:
    harmonic = {"x0": 1.0, "v0": 0.0, "omega": 1.0, "duration": 6.0, "sample_count": 61}
    problem = _problem("simulate_simple_harmonic_motion", harmonic, inputs={"fit_until": 1.5, "tolerance": 1e-2})
    quartic = _seed("c0 + c1*t^2 + c2*t^4", "c0", "c1", "c2", why="Even Taylor terms of a cosine.")
    record = develop_methods(problem, [quartic], ExpressionModelCapability())
    checks = {check["check_id"]: check for check in record["evaluations"]["cand-003"]["checks"]}
    assert checks["fit:cand-003"]["status"] == "passed"
    assert checks["range:cand-003"]["status"] == "failed" and all("(held out)" in text for text in checks["range:cand-003"]["counterexamples"])
    decision = record["decisions"]["cand-003"]
    assert decision["outcome"] == "refuted" and decision["disagreements"]
    assert record["selection"]["candidate_id"] != "cand-003"


def test_a_failing_candidate_at_the_parameter_limit_is_not_revised() -> None:
    record = develop_methods(_problem(inputs={"max_terms": 3}), [SEEDS[2]], ExpressionModelCapability())
    [diagnosis] = record["diagnoses"]
    assert "no room for another term" in diagnosis["weakness"] and diagnosis["revisions"] == []
    assert record["outcome"] == "no_candidate_met_criteria"


def test_diagnosis_reads_only_training_samples() -> None:
    capability = ExpressionModelCapability()
    problem = ProblemSpecification.model_validate(_problem())
    observations = capability.observations(problem)
    payload = SEEDS[2]["payload"]
    evaluation = capability.evaluate(problem, "cand-x", payload, observations)
    corrupted = Observations(
        reference=observations.reference,
        fingerprint=observations.fingerprint,
        summary=observations.summary,
        data=[(time, value if time <= 2.0 else -1e6) for time, value in observations.data],
    )
    first = capability.diagnose(problem, payload, evaluation, observations, ["shortfall"])
    second = capability.diagnose(problem, payload, evaluation, corrupted, ["shortfall"])
    assert first == second and first.revisions


@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        ({"form": "c0 + c1*t + c2*t", "parameters": ["c0", "c1", "c2"]}, "not identifiable"),
        ({"form": "c0*sqrt(t)", "parameters": ["c0"]}, "not a polynomial in t"),
        ({"form": "c0*c1*t", "parameters": ["c0", "c1"]}, "not linear in its parameters"),
        ({"form": "c0 + d*t", "parameters": ["c0"]}, "neither t nor a declared parameter"),
        ({"form": "c0", "parameters": ["c0", "c1"]}, "does not appear"),
        ({"form": "c0*sin(t)", "parameters": ["c0"]}, "dimensionally invalid"),
        ({"form": "c0*t^7", "parameters": ["c0"]}, "exceeds the allowed power"),
        ({"form": "c0 = t", "parameters": ["c0"]}, "not an equation"),
        ({"form": "c0 + ", "parameters": ["c0"]}, "not in the C1 grammar"),
        ({"form": "t", "parameters": ["t"]}, "other than t"),
        ({"form": "c0", "parameters": ["c0"], "code": "x"}, "exactly a 'form'"),
    ],
)
def test_invalid_candidates_are_refused_before_evaluation(payload: dict[str, Any], fragment: str) -> None:
    issues = ExpressionModelCapability().validate(ProblemSpecification.model_validate(_problem()), payload)
    assert any(fragment in issue for issue in issues), issues


def test_renamed_and_reordered_forms_are_the_same_candidate() -> None:
    capability = ExpressionModelCapability()
    problem = ProblemSpecification.model_validate(_problem())
    first = capability.canonical_key(problem, {"form": "c0 + c1*t + c2*t^2", "parameters": ["c0", "c1", "c2"]})
    second = capability.canonical_key(problem, {"form": "q*t^2 + p + r*t", "parameters": ["p", "q", "r"]})
    third = capability.canonical_key(problem, {"form": "c0 + c1*t + c2*t^2/2", "parameters": ["c0", "c1", "c2"]})
    assert first == second and first != third


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"inputs": {"fit_until": 4.0}}, "fit_until"),
        ({"inputs": {"operation": "count_sorting_comparisons"}}, "is not one of"),
        ({"inputs": {"max_terms": 20}}, "max_terms"),
        ({"primary": {"measure": "runtime", "direction": "minimize"}}, "no measure named runtime"),
        ({"required_evidence": ["empirical"]}, "simulated_performance evidence only"),
    ],
)
def test_problems_outside_the_capability_are_rejected(changes: dict[str, Any], fragment: str) -> None:
    record = develop_methods(_problem(**changes), SEEDS, ExpressionModelCapability())
    assert record["outcome"] == "rejected" and record["candidates"] == []
    assert any(fragment in issue for issue in record["problem_issues"]), record["problem_issues"]


def test_a_simulation_that_produces_nothing_blocks_the_run() -> None:
    record = develop_methods(_problem(request={**JERK, "sample_count": -1}), SEEDS, ExpressionModelCapability())
    assert record["outcome"] == "blocked" and record["evaluations"] == {}
    assert {item["outcome"] for item in record["decisions"].values()} == {"blocked"}


def test_an_empirical_requirement_keeps_every_candidate_unvalidated() -> None:
    problem = _problem(required_evidence=["simulated_performance", "empirical"])
    record = develop_methods(problem, SEEDS, ExpressionModelCapability())
    best = next(item for item in record["candidates"] if item["payload"]["form"] == "c0 + c1*t + c2*t^2 + c3*t^3")
    assert record["decisions"][best["candidate_id"]]["outcome"] == "promising_but_unvalidated"
    assert record["outcome"] == "no_candidate_met_criteria"


def test_the_record_reproduces_from_its_problem_and_seeds() -> None:
    record = develop_methods(_problem(), SEEDS, ExpressionModelCapability())
    loaded = json.loads(json.dumps(record))
    assert verify_record(loaded) == []
    assert reproduce(loaded, ExpressionModelCapability())["reproduced"] is True
    assert record["observations"]["summary"]["training_samples"] == 21 and record["observations"]["summary"]["heldout_samples"] == 20
