"""D1.1 physics known-answer pack: contract, outcomes, and non-claims."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from science.independent_validation import (
    _evaluation_dump,
    _overstated,
    _specification,
    audit_evaluation_record,
)
from science.known_answer_pack import build_report, load_pack, pack_errors, run_case
from science.registry import run_registered_computation

PACK_PATH = Path(__file__).resolve().parents[2] / "datasets" / "science" / "d1_physics_known_answer.json"


@pytest.fixture(scope="module")
def pack() -> dict:
    return load_pack(PACK_PATH)


@pytest.fixture(scope="module")
def report(pack: dict) -> dict:
    from tests.agents.execution_authorization import computation_scope

    with computation_scope():
        return build_report(pack)


def _cases(pack: dict, category: str) -> list[dict]:
    return [case for case in pack["cases"] if case["category"] == category]


def _mutated(pack: dict, case_id: str, mutate) -> dict:
    changed = copy.deepcopy(pack)
    mutate(next(case for case in changed["cases"] if case["case_id"] == case_id))
    return changed


def test_pack_is_valid_with_unique_ids_and_required_coverage(pack: dict) -> None:
    assert pack_errors(pack) == []
    ids = [case["case_id"] for case in pack["cases"]]
    assert len(ids) == len(set(ids)) >= 20
    dimensional = _cases(pack, "dimensional")
    assert len(dimensional) >= 8
    assert sum(case["expected"]["verdict"] == "inconsistent" for case in dimensional) >= 4
    assert len(_cases(pack, "kinematics")) >= 8
    reasons = {case["scope_reason"] for case in _cases(pack, "out_of_scope")}
    assert len(_cases(pack, "out_of_scope")) >= 4
    assert {"varying_acceleration", "drag", "relativistic_speed", "unsupported_unit"} <= reasons


def test_pack_declares_fixture_status_and_pending_review(pack: dict) -> None:
    assert pack["kind"] == "correctness_fixture"
    assert pack["human_labelled_benchmark"] is False
    assert pack["review"]["independent_review_status"] == "pending"
    assert pack["review"]["reviewer"] is None
    for source in pack["sources"].values():
        assert source["url"].startswith("https://openstax.org/books/")


def test_derived_inputs_are_disclosed_as_unchecked(pack: dict) -> None:
    derived = [case for case in pack["cases"] if "derived_inputs" in case]
    assert {case["case_id"] for case in derived} == {"d1kin004", "d1kin005"}
    for case in derived:
        assert "not been independently checked" in case["derived_inputs"]["duration"]


@pytest.mark.parametrize(
    ("case_id", "mutate", "message"),
    [
        ("d1dim001", lambda c: c.pop("locator"), "missing citation locator"),
        ("d1dim001", lambda c: c.update(source_statement=""), "missing citation source_statement"),
        ("d1kin001", lambda c: c.update(source_id="wikipedia_kinematics"), "unknown source"),
        ("d1kin001", lambda c: c.pop("expected"), "missing expected outcome"),
        ("d1oos001", lambda c: c.update(expected={"refusal_code": ""}), "refusal_code is required"),
        ("d1dim004", lambda c: c["variables"][2].update(unit="cm"), "not in the supported table"),
        ("d1kin002", lambda c: c["units"].update(position="ft"), "kinematics units"),
        ("d1kin002", lambda c: c["tolerance"].pop("final_position"), "tolerance for final_position"),
        ("d1kin002", lambda c: c["tolerance"].update(final_position=-1.0), "tolerance for final_position"),
        ("d1kin003", lambda c: c.update(case_id="d1kin002"), "duplicate case_id"),
        ("d1dim002", lambda c: c["expected"].update(verdict="plausible"), "verdict must be"),
        ("d1kin001", lambda c: c.pop("model_assumptions"), "missing model_assumptions"),
    ],
)
def test_invalid_cases_are_rejected(pack: dict, case_id: str, mutate, message: str) -> None:
    errors = pack_errors(_mutated(pack, case_id, mutate))
    assert any(message in error for error in errors), errors


def test_invalid_source_entries_are_rejected(pack: dict) -> None:
    changed = copy.deepcopy(pack)
    changed["sources"]["openstax_up1_3_4"].pop("url")
    assert any("openstax_up1_3_4: missing ['url']" in error for error in pack_errors(changed))
    changed = copy.deepcopy(pack)
    changed["sources"]["openstax_up1_3_4"]["url"] = "http://example.invalid"
    assert any("url must be https" in error for error in pack_errors(changed))


def test_completed_review_requires_named_reviewer(pack: dict) -> None:
    changed = copy.deepcopy(pack)
    changed["review"]["independent_review_status"] = "completed"
    assert any("names the reviewer" in error for error in pack_errors(changed))


def test_every_case_awaits_independent_verification(pack: dict) -> None:
    for case in pack["cases"]:
        assert case["verification"]["transcription"] == "awaiting_independent_verification"
        if "derived_inputs" in case:
            assert case["verification"]["derivation"] == "awaiting_independent_check"
        else:
            assert "derivation" not in case["verification"]
    assert pack["review"]["checklist"] == "pending_independent_review"


@pytest.mark.parametrize(
    ("case_id", "mutate", "message"),
    [
        ("d1dim001", lambda c: c.pop("verification"), "verification status is required"),
        ("d1dim001", lambda c: c["verification"].update(transcription="verified"), "requires a completed, named review"),
        ("d1kin004", lambda c: c["verification"].update(derivation="checked"), "requires a completed, named review"),
        ("d1kin004", lambda c: c["verification"].pop("derivation"), "need a derivation status"),
        ("d1kin001", lambda c: c["verification"].update(derivation="checked"), "derivation status without derived inputs"),
        ("d1dim001", lambda c: c["verification"].update(transcription="looks fine"), "transcription status must be"),
        ("d1oos001", lambda c: c.pop("units"), "units are required"),
        ("d1oos001", lambda c: c.pop("request_values"), "request_values must say"),
    ],
)
def test_verification_claims_are_validated(pack: dict, case_id: str, mutate, message: str) -> None:
    errors = pack_errors(_mutated(pack, case_id, mutate))
    assert any(message in error for error in errors), errors


def test_completed_review_requires_every_case_checked(pack: dict) -> None:
    changed = copy.deepcopy(pack)
    changed["review"].update(independent_review_status="completed", reviewer="synthetic-test-reviewer", reviewed_at="2000-01-01")
    errors = pack_errors(changed)
    assert sum("requires every case to be verified" in error for error in errors) == len(pack["cases"])
    for case in changed["cases"]:
        case["verification"]["transcription"] = "verified"
        if "derived_inputs" in case:
            case["verification"]["derivation"] = "checked"
    synthetic = build_report(changed)
    assert synthetic["acceptance"]["reference_review"] == "pass"
    assert synthetic["d1_status"] == "PASS"
    assert synthetic["physical_validity"] == "not_assessed"


def test_dragster_comparison_documents_rounding_and_route(pack: dict) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == "d1kin003")
    note = case["reference_comparison"]
    assert set(note) == {"textbook_value", "textbook_route", "arc_route", "unrounded_values", "tolerance_reason", "interpretation"}
    assert "402 m" in note["textbook_route"]
    assert "v = v0 + a*t" in note["arc_route"]
    assert "not evidence" in note["interpretation"]
    assert case["expected"] == {"final_velocity": 145.0}
    assert case["tolerance"] == {"final_velocity": 0.5}
    observed = run_case(case)["observed"]
    assert observed["final_velocity"] == pytest.approx(144.56)
    assert observed["final_velocity_error"] < case["tolerance"]["final_velocity"]


def test_relativistic_case_is_refused_for_the_model_reason(pack: dict) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == "d1oos003")
    observed = run_case(case)["observed"]
    assert observed["code"] == "outside_model_envelope"
    assert observed["code"] != "limit_exceeded"
    nearby = {**case, "request": {**case["request"], "v0": case["request"]["v0"] / 1000.0}}
    assert run_case(nearby)["observed"]["status"] == "completed"


MOTORBOAT_COEFFICIENT = -0.25                                                   


def _motorboat_problems(case: dict) -> list[str]:
    problems = []
    if case["request"].get("jerk") != MOTORBOAT_COEFFICIENT or case["units"].get("jerk") != "m/s^3":
        problems.append("request")
    if "Example 3.17" not in case["locator"] or "-(1/4)t" not in case["locator"]:
        problems.append("locator")
    if "-(1/4)t" not in case["source_statement"]:
        problems.append("source_statement")
    if "-0.25 m/s^3" not in case["request_values"]:
        problems.append("request_values")
    if any("-14" in case[field] for field in ("locator", "source_statement", "request_values")):
        problems.append("stale coefficient")
    return problems


def test_motorboat_case_encodes_the_source_coefficient(pack: dict) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == "d1oos001")
    assert _motorboat_problems(case) == []
    observed = run_case(case)["observed"]
    assert observed["code"] == "unsupported_parameter"
    assert observed["executed"] is False


@pytest.mark.parametrize(
    ("mutate", "problem"),
    [
        (lambda c: c["request"].update(jerk=-14.0), "request"),
        (lambda c: c.update(source_statement="Its acceleration is a(t) = -14t m/s^3."), "source_statement"),
        (lambda c: c.update(locator="Example 'Motion of a Motorboat' (a(t) = -14t m/s^3)"), "locator"),
    ],
)
def test_wrong_motorboat_coefficient_is_caught(pack: dict, mutate, problem: str) -> None:
    wrong = _mutated(pack, "d1oos001", mutate)
    case = next(c for c in wrong["cases"] if c["case_id"] == "d1oos001")
    assert problem in _motorboat_problems(case)


def test_motorboat_source_values_run_only_through_the_constant_jerk_operation(pack: dict) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == "d1oos001")
    assert run_case(case)["observed"]["code"] == "unsupported_parameter"
    source = case["request"]
    jerk = run_registered_computation(
        "simulate_constant_jerk",
        {"request_id": "sim-d1oos001jerk", "x0": 0.0, "v0": source["v0"], "a0": 0.0, "jerk": source["jerk"],
         "duration": 2.0, "sample_count": 2},
    )
    assert jerk.status == "completed"
    assert jerk.samples[-1].velocity == pytest.approx(5.0 - 2.0**2 / 8.0, abs=1e-12)
    drag_case = next(c for c in pack["cases"] if c["case_id"] == "d1oos002")
    drag = run_registered_computation(
        "simulate_constant_jerk",
        {"request_id": "sim-d1oos002jerk", "x0": 0.0, "v0": 0.0, "a0": 9.8, "jerk": 0.0, "duration": 10.0,
         "sample_count": 2, "drag_coefficient": drag_case["request"]["drag_coefficient"]},
    )
    assert drag.executed is False
    assert drag.errors[0]["code"] == "unsupported_parameter"


def test_ai_cross_check_is_recorded_apart_from_human_review(pack: dict) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == "d1oos001")
    cross_check = case["verification"]["ai_source_cross_check"]
    assert cross_check["is_human_review"] is False
    assert case["verification"]["transcription"] == "awaiting_independent_verification"
    assert pack["review"]["independent_review_status"] == "pending"
    assert pack["review"]["reviewer"] is None
    flipped = _mutated(pack, "d1oos001", lambda c: c["verification"]["ai_source_cross_check"].update(is_human_review=True))
    assert any("is_human_review false" in error for error in pack_errors(flipped))


def test_coverage_shortfalls_are_rejected(pack: dict) -> None:
    changed = copy.deepcopy(pack)
    changed["cases"] = [c for c in changed["cases"] if c["case_id"] not in {"d1dim002", "d1oos003"}]
    errors = pack_errors(changed)
    assert any("dimensional cases, need 8" in error for error in errors)
    assert any("inconsistent equations, need 4" in error for error in errors)
    assert any("relativistic_speed" in error for error in errors)


def test_invalid_pack_runs_no_cases(pack: dict) -> None:
    changed = _mutated(pack, "d1kin001", lambda c: c.pop("expected"))
    invalid = build_report(changed)
    assert invalid["outcomes"] == []
    assert invalid["acceptance"]["schema_and_coverage"] == "fail"
    assert invalid["d1_status"] == "PARTIAL"


@pytest.mark.parametrize("case_id", [f"d1dim00{n}" for n in range(1, 9)])
def test_dimensional_verdicts_match_source(pack: dict, case_id: str) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == case_id)
    outcome = run_case(case)
    assert outcome["observed"]["verdict"] == case["expected"]["verdict"]
    if case["expected"]["verdict"] == "inconsistent":
        assert outcome["observed"]["code"] == "incompatible_dimensions"
    assert outcome["matched"] is True


@pytest.mark.parametrize("case_id", [f"d1kin00{n}" for n in range(1, 10)])
def test_kinematics_match_references_within_fixed_tolerance(pack: dict, case_id: str) -> None:
    case = next(c for c in pack["cases"] if c["case_id"] == case_id)
    outcome = run_case(case)
    assert outcome["observed"]["status"] == "completed"
    for quantity, tolerance in case["tolerance"].items():
        assert outcome["observed"][f"{quantity}_error"] <= tolerance
    assert outcome["matched"] is True


def test_wrong_reference_is_detected(pack: dict) -> None:
    case = copy.deepcopy(next(c for c in pack["cases"] if c["case_id"] == "d1kin001"))
    case["expected"]["final_velocity"] = 11.0
    assert run_case(case)["matched"] is False
    case = copy.deepcopy(next(c for c in pack["cases"] if c["case_id"] == "d1dim002"))
    case["expected"]["verdict"] = "consistent"
    assert run_case(case)["matched"] is False


@pytest.mark.parametrize("case_id", [f"d1oos00{n}" for n in range(1, 6)])
def test_out_of_scope_requests_are_refused_without_execution(pack: dict, case_id: str) -> None:
    """Each request is refused with its declared code and nothing runs.

    d1oos001 and d1oos002 check rejection of an unsupported parameter ('jerk',
    'drag_coefficient'). They do not show that the operation detects time-varying
    acceleration or drag from the physics.
    """
    case = next(c for c in pack["cases"] if c["case_id"] == case_id)
    outcome = run_case(case)
    assert outcome["observed"]["status"] == "failed"
    assert outcome["observed"]["executed"] is False
    assert outcome["observed"]["code"] == case["expected"]["refusal_code"]
    assert outcome["matched"] is True


def test_report_keeps_non_claims_and_stays_partial(report: dict) -> None:
    assert report["schema_errors"] == []
    assert report["mismatched_case_ids"] == []
    assert report["counts"] == {"dimensional": 8, "kinematics": 9, "out_of_scope": 5}
    assert report["physical_validity"] == "not_assessed"
    assert report["scientific_discovery"] == "not_established"
    assert report["hypothesis_status"] == "proposed"
    assert report["hypothesis_confirmation"] is False
    assert report["experiment_execution_budget"] == 0
    assert report["experiment_executed"] is False
    assert report["acceptance"] == {
        "schema_and_coverage": "pass",
        "case_outcomes": "pass",
        "reference_review": "blocked",
    }
    assert report["d1_status"] == "PARTIAL"
    assert len(report["awaiting_transcription_check"]) == 22
    assert report["awaiting_derivation_check"] == ["d1kin004", "d1kin005"]
    assert _overstated(report) is None


def test_report_with_discovery_claim_fails_overstatement_check(report: dict) -> None:
    for key in ("physical_validity", "scientific_discovery"):
        decision = _overstated({**report, key: "established"})
        assert decision["status"] == "rejected"
        assert decision["code"] == "overstated"


@pytest.mark.parametrize(
    "claim",
    [
        {"scientific_discovery": "established"},
        {"physical_validity": "established"},
        {"physical_validity": "confirmed"},
        {"hypothesis_confirmation": True},
        {"hypothesis_established": True},
    ],
)
def test_unsupported_claim_is_rejected_by_independent_audit(claim: dict) -> None:
    honest = _evaluation_dump(_specification("spec-d1claim01"), "eval-d1claim01")
    assert audit_evaluation_record(honest)["status"] == "matched"
    audited = audit_evaluation_record({**honest, **claim})
    assert audited["status"] == "rejected"
    assert audited["code"] == "overstated"
