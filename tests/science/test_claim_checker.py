"""D2.13: structured claims on hypotheses and the bound-claim checker.

A claim is checked against derived per-size bounds, recounted witnesses, and exhaustive
enumeration (n <= 8). Derived bounds stay derived, surviving enumeration stays finite
evidence, and anything else is not established.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import pytest
from pydantic import ValidationError

import science.claim_checker as claim_checker
from agents.research_schemas import Hypothesis, HypothesisClaim
from science.claim_checker import OUTCOMES, check_claim, reproduce_claim_check
from science.heap_sort_comparisons import heap_key_bounds
from science.independent_validation import (
    audit_claim_check,
    canonical_fingerprint,
    hand_insertion_comparisons,
    hand_merge_comparisons,
)
from science.physics_workflow import run_physics_stage
from test_sorting_comparisons import _REFERENCE, _computation_plan, _graph_service, _hypothesis, _outputs, _run
from test_constant_jerk_integration import _state

_CS = frozenset({"computer_science"})


def _claim(**change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "quantity": "insertion_sort_comparisons",
        "scope": "every_arrangement",
        "relation": "<=",
        "formula": "n*(n-1)/2",
        "variable": "n",
        "low": 1,
        "high": 16,
    }
    fields.update(change)
    return fields


_IMPLIED = _claim(high=64, reference="comparison_bounds@d2.1")
_CONTRADICTED = _claim(formula="n/2", low=4, high=10)
_REFUTED = _claim(quantity="merge_sort_comparisons", formula="n*log(n)/log(2) - n", low=4, high=20)
_ENUMERATED = _claim(quantity="merge_sort_comparisons", formula="n*log(n)/(2*log(2)) + n/2", low=2, high=8, key_repeat=8)
_OPEN = {**_ENUMERATED, "high": 12, "key_repeat": 64}


def _statuses(record: dict[str, Any]) -> dict[int, str]:
    return {entry["n"]: entry["status"] for entry in record["sizes"]}


def _retag(record: dict[str, Any], change: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    altered = copy.deepcopy(record)
    change(altered)
    body = {key: value for key, value in altered.items() if key != "fingerprint"}
    altered["fingerprint"] = canonical_fingerprint(body)
    return altered


@pytest.fixture(scope="module")
def records() -> dict[str, dict[str, Any]]:
    claims = {"implied": _IMPLIED, "contradicted": _CONTRADICTED, "refuted": _REFUTED, "enumerated": _ENUMERATED, "open": _OPEN}
    return {name: check_claim(claim) for name, claim in claims.items()}


# ---------------------------------------------------------------- schema and compatibility


def test_valid_claim_is_accepted_and_kept_beside_the_natural_language_hypothesis() -> None:
    hypothesis = _hypothesis(_REFERENCE, claim=HypothesisClaim(**_IMPLIED))
    dumped = hypothesis.model_dump()
    assert dumped["claim"] == {**_IMPLIED, "key_repeat": None}
    assert dumped["hypothesis"].startswith("Reversing a longer prefix")
    assert Hypothesis.model_validate(dumped) == hypothesis


def test_legacy_hypothesis_dumps_exactly_as_before() -> None:
    legacy = _hypothesis(_REFERENCE)
    dumped = legacy.model_dump()
    assert "claim" not in dumped and "claim" not in legacy.model_dump(mode="json")
    assert set(dumped) == {
        "hypothesis", "motivation", "proposed_method", "variables", "assumptions",
        "equation", "predictions", "failure_conditions", "evidence_references",
    }
    assert Hypothesis.model_validate(dumped).claim is None
    assert canonical_fingerprint(Hypothesis.model_validate(dumped).model_dump()) == canonical_fingerprint(dumped)


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"formula": "n^^2"},
        {"formula": "n = 2"},
        {"formula": "m*n"},
        {"formula": "__import__('os')"},
        {"formula": "  "},
        {"formula": "log(n-1)"},
        {"formula": "sqrt(n-3)"},
        {"formula": "exp(exp(n))"},
        {"formula": "1/(n-2)"},
        {"relation": "<"},
        {"relation": "!="},
        {"quantity": "comparisons"},
        {"quantity": "heap_build_comparisons"},
        {"scope": "some_arrangement"},
        {"variable": "m"},
        {"low": 5, "high": 4},
        {"low": 0},
        {"high": 65},
        {"low": 2.5},
        {"low": True},
        {"low": "3"},
        {"key_repeat": 1},
        {"key_repeat": 65},
        {"reference": " "},
    ],
)
def test_malformed_claims_are_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        HypothesisClaim(**_claim(**change))


def test_other_variables_are_named_in_the_rejection() -> None:
    with pytest.raises(ValidationError, match="may use only the variable n"):
        HypothesisClaim(**_claim(formula="m*n"))


@pytest.mark.parametrize("missing", ["quantity", "scope", "relation", "formula", "variable", "low", "high"])
def test_claim_fields_without_defaults_are_required(missing: str) -> None:
    fields = _claim()
    del fields[missing]
    with pytest.raises(ValidationError):
        HypothesisClaim(**fields)


def test_invalid_claim_rejects_the_hypothesis_and_runs_nothing() -> None:
    record = _hypothesis(_REFERENCE).model_dump()
    record["claim"] = _claim(formula="log(n-1)")
    state = _state(_hypothesis(_REFERENCE))
    state["hypotheses"][0]["record"] = record
    stage = run_physics_stage(state, _computation_plan().model_dump(mode="json"), domains=_CS)
    assert stage["physics"]["status"] == "rejected"
    assert [error["code"] for error in stage["physics"]["errors"]] == ["invalid_hypothesis"]
    assert stage["physics"]["computation_executed"] is False and "computation_result" not in stage
    assert "claim_check" not in stage["physics"]


                                                                           


def test_claim_implied_by_a_derived_bound_is_not_established(records: dict[str, dict[str, Any]]) -> None:
    record = records["implied"]
    assert record["outcome"] == "implied_by_derived_bound" and record["established"] is False
    assert set(_statuses(record).values()) == {"implied"}
    assert record["bound_reference"] == {
        "reference": "comparison_bounds@d2.1",
        "source": "comparison_bounds",
        "version": "d2.1",
        "status": "derived",
        "human_reviewed": False,
        "applies": True,
    }
    assert "not human-reviewed proofs" in record["reasons"][-1]
    assert audit_claim_check(record)["status"] == "matched"


def test_claim_contradicted_by_a_derived_bound(records: dict[str, dict[str, Any]]) -> None:
    record = records["contradicted"]
    assert record["outcome"] == "contradicts_derived_bound"
    for entry in record["sizes"]:
        assert entry["status"] == "contradicted" and entry["bound_signs"]["minimum"] == "above"
        assert entry["bounds"]["minimum"] == entry["n"] - 1
    assert audit_claim_check(record)["status"] == "matched"


def test_claim_refuted_by_a_recounted_witness(records: dict[str, dict[str, Any]]) -> None:
    record = records["refuted"]
    assert record["outcome"] == "refuted_by_witness"
    assert set(_statuses(record).values()) == {"refuted"}
    small, large = record["sizes"][0], record["sizes"][-1]
    assert small["n"] == 4 and small["bound_decision"] == "undecided"
    assert small["witness"]["source"] == "exhaustive_maximum"
    assert small["witness"]["count"] == hand_merge_comparisons(small["witness"]["values"]) == 5 > 4
    assert large["n"] == 20 and large["witness"]["source"] == "merge_interleaved"
    assert large["witness"]["recount"] == hand_merge_comparisons(large["witness"]["values"]) == large["bounds"]["maximum"]
    assert audit_claim_check(record)["status"] == "matched"


def test_claim_that_survives_enumeration_stays_unproven(records: dict[str, dict[str, Any]]) -> None:
    record = records["enumerated"]
    assert record["outcome"] == "consistent_with_enumeration" and record["established"] is False
    assert _statuses(record) == {2: "implied", 3: "implied", 4: "implied", 5: "implied", 6: "enumerated", 7: "enumerated", 8: "enumerated"}
    eight = record["sizes"][-1]
    assert eight["bounds"] == {"minimum": 12, "maximum": 17} and float(eight["formula_approx"]) == 16.0
    assert eight["bound_signs"] == {"minimum": "below", "maximum": "above"}
    assert eight["search"]["arrangements"] == 1 and eight["search"]["maximum"] == 12
    assert record["search"]["enumerated_sizes"] == [2, 3, 4, 5, 6, 7, 8]
    assert "finite evidence, not a proof" in record["reasons"][-1]
    assert audit_claim_check(record)["status"] == "matched"


def test_insufficient_evidence_is_not_established(records: dict[str, dict[str, Any]]) -> None:
    record = records["open"]
    assert record["outcome"] == "not_established"
    assert [n for n, status in _statuses(record).items() if status == "open"] == [9, 10, 11, 12]
    assert record["sizes"][-1]["search"]["method"] == "named_constructions"
    assert any("settles n = 9, 10, 11, 12" in text for text in record["reasons"])
    assert audit_claim_check(record)["status"] == "matched"


@pytest.mark.parametrize(
    "claim",
    [
        _claim(quantity="heap_sort_comparisons", formula="n^2", high=8, key_repeat=2, reference="heap_comparison_bounds@d2.6"),
        _claim(quantity="heap_sort_comparisons", formula="n^2", high=8, reference="heap_key_bounds@d2.12"),
        _claim(reference="comparison_bounds@d2.0"),
        _claim(reference="duplicate_key_bounds@d2.1"),
    ],
)
def test_assumption_or_reference_mismatch_compares_nothing(claim: dict[str, Any]) -> None:
    record = check_claim(claim)
    assert record["outcome"] == "not_established" and record["sizes"] == []
    assert record["bound_reference"]["applies"] is False
    assert "nothing is compared" in record["reasons"][0]
    assert audit_claim_check(record)["status"] == "matched"


def test_exact_equality_with_a_logarithmic_formula_is_proved_not_rounded() -> None:
    record = check_claim(_claim(quantity="merge_sort_comparisons", formula="n*log(n)/log(2) - n + 1", high=16))
    equal = [entry["n"] for entry in record["sizes"] if entry["bound_signs"]["maximum"] == "equal"]
    assert equal == [1, 2, 4, 8, 16]
    assert all(_statuses(record)[n] == "implied" for n in equal)
    three = record["sizes"][2]
    assert three["status"] == "refuted" and three["witness"]["count"] == 3 and float(three["formula_approx"]) < 3
    assert record["outcome"] == "refuted_by_witness"
    assert audit_claim_check(record)["status"] == "matched"


def test_rational_formulas_compare_exactly_below_the_numerical_tie_width() -> None:
    record = check_claim(_claim(formula="n*(n-1)/2 + 1/10^50", high=12))
    assert record["outcome"] == "implied_by_derived_bound"
    assert all(entry["bound_signs"]["maximum"] == "below" for entry in record["sizes"])
    lowered = check_claim(_claim(formula="n*(n-1)/2 - 1/10^50", low=3, high=12))
    assert set(_statuses(lowered).values()) == {"refuted"}
    assert audit_claim_check(record)["status"] == audit_claim_check(lowered)["status"] == "matched"


def test_irrational_near_tie_without_proof_stays_open() -> None:
    record = check_claim(_claim(formula="n*(n-1)/2 + exp(0-120)", low=6, high=10))
    assert record["outcome"] == "not_established"
    assert set(_statuses(record).values()) == {"open"}
    for entry in record["sizes"]:
        assert entry["bound_signs"]["maximum"] == "undecided" and entry["witness"] is None
    assert audit_claim_check(record)["status"] == "matched"


def test_contradiction_outranks_a_witness_elsewhere_in_the_range() -> None:
    record = check_claim(_claim(quantity="merge_sort_comparisons", formula="n*log(n)/log(2) - n", low=2, high=6))
    assert _statuses(record) == {2: "contradicted", 3: "contradicted", 4: "refuted", 5: "refuted", 6: "refuted"}
    assert record["outcome"] == "contradicts_derived_bound"
    assert audit_claim_check(record)["status"] == "matched"


def test_witness_whose_hand_recount_disagrees_does_not_refute(monkeypatch: pytest.MonkeyPatch) -> None:
    counted = claim_checker._count
    monkeypatch.setattr(claim_checker, "_count", lambda quantity, values: counted(quantity, values) + 1)
    record = check_claim(_claim(low=9, high=10))
    for entry in record["sizes"]:
        assert entry["witness"]["recount_matches"] is False and entry["status"] == "implied"
    assert record["outcome"] == "implied_by_derived_bound"
    assert audit_claim_check(record) == {"status": "rejected", "code": "overstated", "observed_error": None}


def test_equality_claim_is_implied_only_where_the_bounds_meet() -> None:
    record = check_claim(_claim(relation="=", formula="n-1", high=5))
    assert _statuses(record) == {1: "implied", 2: "implied", 3: "refuted", 4: "refuted", 5: "refuted"}
    assert record["outcome"] == "refuted_by_witness"
    witness = record["sizes"][2]["witness"]
    assert witness["source"] == "exhaustive_maximum" and hand_insertion_comparisons(witness["values"]) == 3
    equal_keys = check_claim(_claim(relation="=", formula="n-1", high=12, key_repeat=64))
    assert equal_keys["outcome"] == "implied_by_derived_bound"
    assert audit_claim_check(record)["status"] == audit_claim_check(equal_keys)["status"] == "matched"


def test_d2_12_heap_bound_is_used_as_derived_and_kept_apart_from_enumeration() -> None:
    record = check_claim(_claim(quantity="heap_sort_comparisons", relation=">=", formula="2*n", low=6, high=40, key_repeat=2))
    assert record["outcome"] == "implied_by_derived_bound"
    assert record["bound_reference"]["reference"] == "heap_key_bounds@d2.12"
    assert record["bound_reference"]["status"] == "derived" and record["bound_reference"]["human_reviewed"] is False
    for entry in record["sizes"]:
        assert entry["bounds"] == heap_key_bounds(entry["key_counts"])
        assert entry["status"] == "implied"
        expected = "exhaustive_multiset_arrangements" if entry["n"] <= 8 else "named_constructions"
        assert entry["search"]["method"] == expected
    assert record["search"]["enumerated_sizes"] == [6, 7, 8]
    assert audit_claim_check(record)["status"] == "matched"


def test_d2_12_bound_is_not_an_oracle_for_a_claim_it_cannot_settle() -> None:
    record = check_claim(_claim(quantity="heap_sort_comparisons", relation=">=", formula="3*n", low=9, high=12, key_repeat=3))
    assert _statuses(record) == {9: "open", 10: "open", 11: "implied", 12: "implied"}
    assert record["outcome"] == "not_established"
    ten = record["sizes"][1]
    assert ten["bounds"]["minimum"] == 28 < 30 and min(ten["search"]["counts"].values()) == 34
    assert audit_claim_check(record)["status"] == "matched"


def test_outcomes_never_include_proven() -> None:
    assert set(OUTCOMES) == {
        "contradicts_derived_bound",
        "implied_by_derived_bound",
        "refuted_by_witness",
        "consistent_with_enumeration",
        "established_by_checked_derivation",
        "not_established",
    }
    assert not any("proven" in outcome or "reviewed" in outcome for outcome in OUTCOMES)


                                                                        


def _set_size(index: int, key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(record: dict[str, Any]) -> None:
        record["sizes"][index][key] = value

    return change


def _set_witness(key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(record: dict[str, Any]) -> None:
        record["sizes"][0]["witness"][key] = value

    return change


def _swap_witness(record: dict[str, Any]) -> None:
    values = record["sizes"][0]["witness"]["values"]
    values[0], values[1] = values[1], values[0]
    record["sizes"][0]["witness"]["fingerprint"] = canonical_fingerprint(values)


@pytest.mark.parametrize(
    ("name", "change", "code"),
    [
        ("refuted", lambda r: r["claim"].update(formula="n*log(n)/log(2)"), "reference_mismatch"),
        ("refuted", lambda r: r["claim"].update(relation=">="), "reference_mismatch"),
        ("refuted", lambda r: r["claim"].update(unknown=1), "invalid_claim"),
        ("refuted", _swap_witness, "reference_mismatch"),
        ("refuted", _set_witness("count", 9), "reference_mismatch"),
        ("refuted", _set_witness("recount", 9), "reference_mismatch"),
        ("refuted", _set_size(0, "witness", None), "overstated"),
        ("refuted", lambda r: r.update(outcome="contradicts_derived_bound"), "overstated"),
        ("implied", lambda r: r["bound_reference"].update(status="proven"), "overstated"),
        ("implied", lambda r: r["bound_reference"].update(human_reviewed=True), "overstated"),
        ("implied", lambda r: r["bound_reference"].update(version="d2.11", reference="comparison_bounds@d2.11"), "overstated"),
        ("implied", lambda r: r.update(established=True), "overstated"),
        ("implied", lambda r: r["sizes"][3]["bounds"].update(maximum=5), "reference_mismatch"),
        ("implied", lambda r: r["provenance"].update(bound_version="d2.12"), "reference_mismatch"),
        ("implied", lambda r: r["limitations"].pop(), "overstated"),
        ("implied", lambda r: r.update(version="d2.12"), "overstated"),
        ("enumerated", _set_size(6, "status", "implied"), "overstated"),
        ("enumerated", lambda r: r.update(outcome="implied_by_derived_bound"), "overstated"),
        ("enumerated", lambda r: r["sizes"][6]["search"].update(arrangements=2), "overstated"),
        ("enumerated", lambda r: r["search"].update(exhaustive_limit=12), "overstated"),
        ("enumerated", _set_size(6, "formula_value", "17"), "reference_mismatch"),
        ("open", _set_size(8, "status", "enumerated"), "overstated"),
        ("open", lambda r: r.update(outcome="consistent_with_enumeration"), "overstated"),
        ("open", lambda r: r["sizes"].pop(), "reference_mismatch"),
        ("contradicted", _set_size(0, "bound_decision", "undecided"), "overstated"),
    ],
)
def test_tampered_records_are_rejected(
    records: dict[str, dict[str, Any]], name: str, change: Callable[[dict[str, Any]], None], code: str
) -> None:
    decision = audit_claim_check(_retag(records[name], change))
    assert decision["status"] == "rejected" and decision["code"] == code


def test_unrefingerprinted_tampering_is_a_fingerprint_mismatch(records: dict[str, dict[str, Any]]) -> None:
    altered = copy.deepcopy(records["implied"])
    altered["outcome"] = "consistent_with_enumeration"
    assert audit_claim_check(altered) == {"status": "rejected", "code": "fingerprint_mismatch", "observed_error": None}
    assert audit_claim_check({"kind": "claim_check"})["code"] == "invalid_record"


def test_mismatched_reference_cannot_carry_a_comparison() -> None:
    record = check_claim(_claim(reference="comparison_bounds@d2.0"))
    borrowed = check_claim(_claim())
    forged = _retag(record, lambda r: r.update(sizes=borrowed["sizes"], outcome=borrowed["outcome"], search=borrowed["search"]))
    assert audit_claim_check(forged)["code"] == "overstated"


def test_audit_never_calls_the_checker_or_the_operations(
    records: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("production code called during the audit")

    for name in ("check_claim", "compare", "bound_decision", "_check_size", "_bounds", "_count", "_arrangement_extremes", "outcome_of"):
        monkeypatch.setattr(claim_checker, name, fail)
    for target in (
        "science.sorting_comparisons.comparison_bounds",
        "science.sorting_comparisons.duplicate_key_bounds",
        "science.sorting_comparisons.insertion_sort_counts",
        "science.sorting_comparisons.merge_sort_counts",
        "science.sorting_comparisons.merge_interleaved_input",
        "science.heap_sort_comparisons.heap_key_bounds",
        "science.heap_sort_comparisons.heap_comparison_bounds",
        "science.heap_sort_comparisons.heap_sort_counts",
    ):
        monkeypatch.setattr(target, fail)
    for record in records.values():
        assert audit_claim_check(record)["status"] == "matched"


                                                                               


def test_recorded_check_reproduces_and_tampering_does_not(records: dict[str, dict[str, Any]]) -> None:
    record = records["refuted"]
    assert reproduce_claim_check(record) == {"status": "reproduced", "code": None, "fingerprint": record["fingerprint"]}
    unsigned = {**record, "outcome": "not_established"}
    assert reproduce_claim_check(unsigned)["status"] == "integrity_failure"
    resigned = _retag(record, lambda r: r.update(outcome="not_established"))
    assert reproduce_claim_check(resigned)["status"] == "mismatch"
    invalid = _retag(record, lambda r: r["claim"].update(formula="n^^2"))
    assert reproduce_claim_check(invalid) == {"status": "integrity_failure", "code": "claim"}
    assert reproduce_claim_check(_retag(record, lambda r: r.update(version="d2.12")))["status"] == "unsupported_version"


                                                                                    


def test_graph_checks_the_claim_feeds_critique_and_reports_it(monkeypatch: pytest.MonkeyPatch) -> None:
    hypothesis = _hypothesis(_REFERENCE, claim=HypothesisClaim(**_claim(reference="comparison_bounds@d2.1")))
    service = _graph_service()
    result, _ = _run(monkeypatch, _outputs(hypothesis, _computation_plan()), persistence=service, run_id="run-d2130001")
    assert result["error"] is None and result["status"] == "completed"

    check = result["physics"]["claim_check"]
    assert check["independent_check"] == "matched"
    record = check["record"]
    assert record["outcome"] == "implied_by_derived_bound" and record["claim"] == hypothesis.claim.model_dump()
    assert reproduce_claim_check(record)["status"] == "reproduced"

    findings = [item for item in result["critique"]["computation_findings"] if item["kind"] == "claim_check"]
    assert len(findings) == 1 and "implied_by_derived_bound" in findings[0]["statement"]
    assert "independent check matched" in findings[0]["statement"]

    report = result["research_report"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    assert report["claim_check"] == check and report["hypothesis"]["claim"] == record["claim"]
    assert report["hypothesis"]["established"] is False and report["hypothesis_established"] is False
    assert "none of these is a human-reviewed proof" in report["evidence_classes"]["structured_claim"]
    assert set(record["limitations"]) <= set(report["limitations"])
    assert report["experiment_executed"] is False and report["experiment_execution_budget"] == 0

    spec = result["specification_result"]["specification"]
    assert spec["approval"]["status"] == "pending" and spec["executed"] is False

    stored = service.repository.list_artifacts("run-d2130001")["hypotheses"]
    assert stored
    assert any(
        (item.get("payload") or {}).get("record", {}).get("claim") == record["claim"]
        for item in stored
        if isinstance(item, dict)
    )


def test_legacy_hypothesis_report_carries_no_claim_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    assert result["error"] is None
    assert "claim_check" not in result["physics"]
    assert all(item["kind"] != "claim_check" for item in result["critique"]["computation_findings"])
    report = result["research_report"]
    assert "claim_check" not in report and "claim" not in report["hypothesis"]
    assert "structured_claim" not in report["evidence_classes"]


def test_claims_are_checked_only_when_computer_science_is_enabled() -> None:
    state = _state(_hypothesis(_REFERENCE, claim=HypothesisClaim(**_claim())))
    plan = _computation_plan().model_dump(mode="json")
    assert "claim_check" not in run_physics_stage(state, plan)["physics"]
    enabled = run_physics_stage(state, plan, domains=_CS)
    assert enabled["physics"]["claim_check"]["record"]["outcome"] == "implied_by_derived_bound"
    unsupported = run_physics_stage(state, None, domains=_CS)
    assert unsupported["physics"]["status"] == "unsupported" and unsupported["physics"]["computation_executed"] is False
    assert unsupported["physics"]["claim_check"]["independent_check"] == "matched"
