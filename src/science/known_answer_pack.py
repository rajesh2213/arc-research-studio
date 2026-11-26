"""D1.1 physics known-answer pack.

Runs sourced textbook cases through the registered ``verify_mathematics`` and
``simulate_constant_acceleration`` operations and compares each outcome with
the verdict, value, or refusal code fixed in the pack. Expected values are
literals in the pack file; this module never derives them from the operations
under test. A pass is a software check under the stated model assumptions. The
report keeps physical validity not assessed and promotes no hypothesis.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from science.dimensions import UNITS
from science.registry import run_registered_computation

PACK_KIND = "correctness_fixture"
CATEGORIES = ("dimensional", "kinematics", "out_of_scope")
MIN_DIMENSIONAL = 8
MIN_INCONSISTENT = 4
MIN_KINEMATICS = 8
MIN_OUT_OF_SCOPE = 4
REQUIRED_SCOPE_REASONS = frozenset({"varying_acceleration", "drag", "relativistic_speed", "unsupported_unit"})
KINEMATIC_UNITS = {"position": "m", "velocity": "m/s", "acceleration": "m/s^2", "time": "s"}
KINEMATIC_QUANTITIES = ("final_position", "final_velocity")
OUT_OF_SCOPE_OPERATIONS = ("simulate_constant_acceleration", "verify_mathematics")
TRANSCRIPTION_STATES = ("awaiting_independent_verification", "verified")
DERIVATION_STATES = ("awaiting_independent_check", "checked")
_CASE_ID = re.compile(r"^d1(dim|kin|oos)[0-9]{3}$")
_SOURCE_FIELDS = ("title", "publisher", "year", "url")


def load_pack(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pack_errors(pack: dict[str, Any]) -> list[str]:
    """Schema, provenance, and coverage problems. An empty list means usable."""
    errors: list[str] = []
    if pack.get("kind") != PACK_KIND or pack.get("human_labelled_benchmark") is not False:
        errors.append("pack must declare a correctness fixture and not a human-labelled benchmark")
    review = pack.get("review") or {}
    status = review.get("independent_review_status")
    if status not in ("pending", "completed"):
        errors.append("review: independent_review_status must be pending or completed")
    if status == "completed" and not (review.get("reviewer") and review.get("reviewed_at")):
        errors.append("review: a completed review names the reviewer and date")
    sources = pack.get("sources")
    if not isinstance(sources, dict) or not sources:
        errors.append("sources: at least one source is required")
        sources = {}
    for source_id, source in sources.items():
        missing = [key for key in _SOURCE_FIELDS if not (isinstance(source, dict) and source.get(key))]
        if missing:
            errors.append(f"source {source_id}: missing {missing}")
        elif not str(source["url"]).startswith("https://"):
            errors.append(f"source {source_id}: url must be https")
    cases = pack.get("cases")
    if not isinstance(cases, list) or not cases:
        return errors + ["cases: at least one case is required"]
    seen: set[str] = set()
    for case in cases:
        errors.extend(_case_errors(case, sources, seen))
        errors.extend(_verification_errors(case, status == "completed"))
    errors.extend(_coverage_errors(cases))
    return errors


def _verification_errors(case: dict[str, Any], review_completed: bool) -> list[str]:
    case_id = str(case.get("case_id"))
    verification = case.get("verification")
    if not isinstance(verification, dict):
        return [f"{case_id}: verification status is required"]
    errors = []
    transcription = verification.get("transcription")
    if transcription not in TRANSCRIPTION_STATES:
        errors.append(f"{case_id}: transcription status must be one of {TRANSCRIPTION_STATES}")
    derivation = verification.get("derivation")
    if "derived_inputs" in case and derivation not in DERIVATION_STATES:
        errors.append(f"{case_id}: derived inputs need a derivation status in {DERIVATION_STATES}")
    if "derived_inputs" not in case and derivation is not None:
        errors.append(f"{case_id}: derivation status without derived inputs")
    cross_check = verification.get("ai_source_cross_check")
    if cross_check is not None and (not isinstance(cross_check, dict) or cross_check.get("is_human_review") is not False):
        errors.append(f"{case_id}: an AI source cross-check must declare is_human_review false")
    claimed = transcription == "verified" or derivation == "checked"
    if claimed and not review_completed:
        errors.append(f"{case_id}: verified or checked status requires a completed, named review")
    pending = transcription != "verified" or ("derived_inputs" in case and derivation != "checked")
    if review_completed and pending:
        errors.append(f"{case_id}: a completed review requires every case to be verified")
    return errors


def _case_errors(case: dict[str, Any], sources: dict[str, Any], seen: set[str]) -> list[str]:
    case_id = str(case.get("case_id"))
    errors: list[str] = []
    if _CASE_ID.fullmatch(case_id) is None:
        errors.append(f"{case_id}: case_id must look like d1dim001, d1kin001, or d1oos001")
    if case_id in seen:
        errors.append(f"{case_id}: duplicate case_id")
    seen.add(case_id)
    category = case.get("category")
    if category not in CATEGORIES:
        return errors + [f"{case_id}: unknown category {category!r}"]
    if not case_id.startswith({"dimensional": "d1dim", "kinematics": "d1kin", "out_of_scope": "d1oos"}[category]):
        errors.append(f"{case_id}: case_id prefix does not match category")
    if case.get("source_id") not in sources:
        errors.append(f"{case_id}: unknown source {case.get('source_id')!r}")
    for key in ("locator", "source_statement"):
        if not isinstance(case.get(key), str) or not case[key].strip():
            errors.append(f"{case_id}: missing citation {key}")
    assumptions = case.get("model_assumptions")
    if not isinstance(assumptions, list) or not assumptions:
        errors.append(f"{case_id}: missing model_assumptions")
    expected = case.get("expected")
    if not isinstance(expected, dict) or not expected:
        return errors + [f"{case_id}: missing expected outcome"]
    if category == "dimensional":
        errors.extend(_dimensional_errors(case_id, case, expected))
    elif category == "kinematics":
        errors.extend(_kinematics_errors(case_id, case, expected))
    else:
        errors.extend(_out_of_scope_errors(case_id, case, expected))
    return errors


def _dimensional_errors(case_id: str, case: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    errors = []
    if expected.get("verdict") not in ("consistent", "inconsistent"):
        errors.append(f"{case_id}: verdict must be consistent or inconsistent")
    if case.get("tolerance") != "exact_verdict":
        errors.append(f"{case_id}: dimensional tolerance must be exact_verdict")
    if not isinstance(case.get("equation"), str) or "=" not in case["equation"]:
        errors.append(f"{case_id}: equation is required")
    variables = case.get("variables")
    if not isinstance(variables, list) or not variables:
        return errors + [f"{case_id}: variables are required"]
    for variable in variables:
        unit = variable.get("unit")
        if unit is not None and unit not in UNITS:
            errors.append(f"{case_id}: unit {unit!r} is not in the supported table")
    return errors


def _kinematics_errors(case_id: str, case: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    errors = []
    if case.get("units") != KINEMATIC_UNITS:
        errors.append(f"{case_id}: kinematics units must be {KINEMATIC_UNITS}")
    inputs = case.get("inputs")
    if not isinstance(inputs, dict) or set(inputs) != {"x0", "v0", "acceleration", "duration"}:
        errors.append(f"{case_id}: inputs must be x0, v0, acceleration, duration")
    elif not all(_finite(value) for value in inputs.values()):
        errors.append(f"{case_id}: inputs must be finite numbers")
    tolerance = case.get("tolerance")
    unknown = set(expected) - set(KINEMATIC_QUANTITIES)
    if unknown:
        errors.append(f"{case_id}: unknown expected quantities {sorted(unknown)}")
    if not isinstance(tolerance, dict):
        return errors + [f"{case_id}: tolerance is required for each expected quantity"]
    for quantity, value in expected.items():
        if not _finite(value):
            errors.append(f"{case_id}: expected {quantity} must be a finite number")
        limit = tolerance.get(quantity)
        if not _finite(limit) or limit < 0:
            errors.append(f"{case_id}: tolerance for {quantity} is missing or negative")
    return errors


def _out_of_scope_errors(case_id: str, case: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    errors = []
    if case.get("operation") not in OUT_OF_SCOPE_OPERATIONS:
        errors.append(f"{case_id}: unknown operation {case.get('operation')!r}")
    if not isinstance(case.get("request"), dict):
        errors.append(f"{case_id}: request is required")
    if not isinstance(case.get("units"), dict) or not case["units"]:
        errors.append(f"{case_id}: units are required")
    if not isinstance(case.get("request_values"), str) or not case["request_values"].strip():
        errors.append(f"{case_id}: request_values must say which request values come from the source")
    if not isinstance(expected.get("refusal_code"), str) or not expected["refusal_code"]:
        errors.append(f"{case_id}: refusal_code is required")
    if case.get("tolerance") != "exact_refusal_code":
        errors.append(f"{case_id}: out-of-scope tolerance must be exact_refusal_code")
    if case.get("scope_reason") not in REQUIRED_SCOPE_REASONS:
        errors.append(f"{case_id}: unknown scope_reason {case.get('scope_reason')!r}")
    return errors


def _coverage_errors(cases: list[dict[str, Any]]) -> list[str]:
    by_category = {name: [c for c in cases if c.get("category") == name] for name in CATEGORIES}
    errors = []
    dimensional = by_category["dimensional"]
    inconsistent = [c for c in dimensional if (c.get("expected") or {}).get("verdict") == "inconsistent"]
    if len(dimensional) < MIN_DIMENSIONAL:
        errors.append(f"coverage: {len(dimensional)} dimensional cases, need {MIN_DIMENSIONAL}")
    if len(inconsistent) < MIN_INCONSISTENT:
        errors.append(f"coverage: {len(inconsistent)} inconsistent equations, need {MIN_INCONSISTENT}")
    if len(by_category["kinematics"]) < MIN_KINEMATICS:
        errors.append(f"coverage: {len(by_category['kinematics'])} kinematics cases, need {MIN_KINEMATICS}")
    out_of_scope = by_category["out_of_scope"]
    if len(out_of_scope) < MIN_OUT_OF_SCOPE:
        errors.append(f"coverage: {len(out_of_scope)} out-of-scope cases, need {MIN_OUT_OF_SCOPE}")
    missing = sorted(REQUIRED_SCOPE_REASONS - {c.get("scope_reason") for c in out_of_scope})
    if missing:
        errors.append(f"coverage: out-of-scope reasons missing {missing}")
    return errors


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    """Run one case through the registered operation and compare with the pack."""
    category = case["category"]
    if category == "dimensional":
        return _run_dimensional(case)
    if category == "kinematics":
        return _run_kinematics(case)
    return _run_out_of_scope(case)


def _run_dimensional(case: dict[str, Any]) -> dict[str, Any]:
    result = run_registered_computation(
        "verify_mathematics",
        {
            "request_id": f"calc-{case['case_id']}",
            "equation": case["equation"],
            "variables": case["variables"],
            "operations": ["simplify"],
        },
    )
    dimensional = result.dimensional or {}
    verdict = None
    if result.executed and dimensional.get("valid") is True:
        verdict = "consistent"
    elif result.executed and dimensional.get("valid") is False:
        verdict = "inconsistent"
    code = dimensional.get("errors", [{}])[0].get("code") if dimensional.get("errors") else None
    return _outcome(case, verdict == case["expected"]["verdict"], {"verdict": verdict, "code": code})


def _run_kinematics(case: dict[str, Any]) -> dict[str, Any]:
    result = run_registered_computation(
        "simulate_constant_acceleration",
        {"request_id": f"sim-{case['case_id']}", **case["inputs"], "sample_count": 2},
    )
    observed: dict[str, Any] = {"status": result.status}
    matched = result.status == "completed" and bool(result.samples)
    if matched:
        final = result.samples[-1]
        values = {"final_position": final.position, "final_velocity": final.velocity}
        for quantity, reference in case["expected"].items():
            observed[quantity] = values[quantity]
            observed[f"{quantity}_error"] = abs(values[quantity] - reference)
            matched = matched and observed[f"{quantity}_error"] <= case["tolerance"][quantity]
    return _outcome(case, matched, observed)


def _run_out_of_scope(case: dict[str, Any]) -> dict[str, Any]:
    prefix = "sim" if case["operation"] == "simulate_constant_acceleration" else "calc"
    result = run_registered_computation(case["operation"], {"request_id": f"{prefix}-{case['case_id']}", **case["request"]})
    code = result.errors[0]["code"] if result.errors else None
    samples = getattr(result, "samples", None) or []
    refused = result.status != "completed" and not result.executed and not samples
    observed = {"status": result.status, "executed": result.executed, "code": code}
    return _outcome(case, refused and code == case["expected"]["refusal_code"], observed)


def _outcome(case: dict[str, Any], matched: bool, observed: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "source_id": case["source_id"],
        "expected": case["expected"],
        "observed": observed,
        "matched": bool(matched),
    }


def build_report(pack: dict[str, Any]) -> dict[str, Any]:
    """Run a valid pack and report outcomes with the D1.1 non-claims attached."""
    errors = pack_errors(pack)
    outcomes = [] if errors else [run_case(case) for case in pack["cases"]]
    counts = {name: sum(1 for o in outcomes if o["category"] == name) for name in CATEGORIES}
    all_matched = bool(outcomes) and all(o["matched"] for o in outcomes)
    review_done = (pack.get("review") or {}).get("independent_review_status") == "completed"
    acceptance = {
        "schema_and_coverage": "pass" if not errors else "fail",
        "case_outcomes": "pass" if all_matched else "fail",
        "reference_review": "pass" if review_done else "blocked",
    }
    return {
        "pack_id": pack.get("pack_id"),
        "kind": "software_known_answer_report",
        "physical_validity": "not_assessed",
        "scientific_discovery": "not_established",
        "hypothesis_status": "proposed",
        "hypothesis_confirmation": False,
        "hypothesis_established": False,
        "baseline_is_ground_truth": False,
        "statistical_significance": None,
        "experiment_execution_budget": 0,
        "experiment_executed": False,
        "schema_errors": errors,
        "counts": counts,
        "mismatched_case_ids": [o["case_id"] for o in outcomes if not o["matched"]],
        "awaiting_transcription_check": [
            c.get("case_id") for c in pack.get("cases") or [] if (c.get("verification") or {}).get("transcription") != "verified"
        ],
        "awaiting_derivation_check": [
            c.get("case_id")
            for c in pack.get("cases") or []
            if "derived_inputs" in c and (c.get("verification") or {}).get("derivation") != "checked"
        ],
        "acceptance": acceptance,
        "d1_status": "PASS" if all(value == "pass" for value in acceptance.values()) else "PARTIAL",
        "outcomes": outcomes,
    }
