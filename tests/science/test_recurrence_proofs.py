"""D2.15: merge sort bounds through their registered halving recurrence.

A recurrence proof states the recurrence explicitly, checks base cases 1..b-1 exactly, and
discharges the induction step by two polynomial obligations in the half size m: the even
case (n = 2m, halves m and m) and the odd case (n = 2m + 1, halves m and m + 1). Bounded
enumeration is compared as a consistency check only.
"""

from __future__ import annotations

import copy
from itertools import permutations
from typing import Any, Callable

import pytest
from pydantic import ValidationError

import science.independent_validation as independent_validation
import science.proof_checker as proof_checker
from agents.research_schemas import PROOF_ASSUMPTIONS, RECURRENCE_ASSUMPTIONS, HypothesisClaim, ProofObligation, RecurrenceSpec
from science.claim_checker import check_claim, reproduce_claim_check
from science.independent_validation import audit_claim_check, audit_proof_record, canonical_fingerprint, hand_merge_comparisons
from science.proof_checker import check_proof, derive_proof, recurrence_values

_REF = "comparison_bounds@d2.1"
_DUP_REF = "duplicate_key_bounds@d2.1"
                                                                                                                
                                                           
_UPPER = [0, 1, 3, 5, 8, 11, 14, 17, 21, 25]
_LOWER = [0, 1, 2, 4, 5, 7, 9, 12, 13, 15]


def _claim(**change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "quantity": "merge_sort_comparisons",
        "scope": "every_arrangement",
        "relation": "<=",
        "formula": "n^2",
        "variable": "n",
        "low": 1,
        "high": None,
    }
    fields.update(change)
    return fields


def _spec(end: str = "maximum", **change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "form": "halving",
        "quantity": "merge_sort_comparisons",
        "end": end,
        "base_size": 1,
        "base_value": "0",
        "subproblems": ["floor_half", "ceil_half"],
        "cost": "n - 1" if end == "maximum" else "h",
        "operation_version": "d2.1",
        "tie_rule": "left <= right; an equal head is taken from the left half",
        "assumptions": list(RECURRENCE_ASSUMPTIONS),
    }
    fields.update(change)
    return fields


def _step(step_id: str, rule: str, left: str, relation: str, right: str, **extra: Any) -> dict[str, Any]:
    return {"step_id": step_id, "rule": rule, "left": left, "relation": relation, "right": right, "domain_low": 1, **extra}


                                                                                                               
                                                                                          
_UPPER_STEPS = [
    _step("base", "recurrence_base_cases", "count", "<=", "n*(n-1)/2", points=[1]),
    _step("even", "shifted_nonnegative_coefficients", "(n-1)^2", ">=", "0"),
    _step("odd", "shifted_nonnegative_coefficients", "n^2 - n", ">=", "0"),
    _step("rec", "recurrence_induction", "count", "<=", "n*(n-1)/2", uses=["base", "even", "odd"]),
    _step("gap", "shifted_nonnegative_coefficients", "n^2", ">=", "n*(n-1)/2"),
    _step("claim", "conclude_claim", "count", "<=", "n^2", uses=["rec", "gap"]),
]
                                                                                                         
_LOWER_STEPS = [
    _step("base", "recurrence_base_cases", "count", ">=", "n - 1", points=[1]),
    _step("even", "shifted_nonnegative_coefficients", "n - 1", ">=", "0"),
    _step("odd", "shifted_nonnegative_coefficients", "n - 1", ">=", "0"),
    _step("rec", "recurrence_induction", "count", ">=", "n - 1", uses=["base", "even", "odd"]),
    _step("gap", "shifted_nonnegative_coefficients", "0", ">=", "0"),
    _step("claim", "conclude_claim", "count", ">=", "n - 1", uses=["rec", "gap"]),
]


def _obligation(steps: list[dict[str, Any]], spec: dict[str, Any] | None = None, **change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "method": "checked_derivation",
        "rules": sorted({step["rule"] for step in steps}),
        "assumptions": list(PROOF_ASSUMPTIONS),
        "bound_reference": _REF,
        "domain_low": 1,
        "domain_high": None,
        "steps": steps,
        "recurrence": spec if spec is not None else _spec(),
    }
    fields.update(change)
    return fields


def _with_proof(steps: list[dict[str, Any]], spec: dict[str, Any] | None = None, *, change: dict[str, Any] | None = None,
                **claim_change: Any) -> dict[str, Any]:
    fields = _claim(**claim_change)
    obligation = _obligation(copy.deepcopy(steps), spec, domain_low=fields["low"], domain_high=fields["high"], **(change or {}))
    return {**fields, "proof": obligation}


def _record(raw: dict[str, Any], reference: str = _REF) -> tuple[dict[str, Any], HypothesisClaim]:
    claim = HypothesisClaim(**raw)
    return check_proof(claim, reference), claim


def _reasons(record: dict[str, Any]) -> dict[str, str]:
    return {entry["step_id"]: entry["reason"] for entry in record["steps"]}


def _reseal(record: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    return {**body, "fingerprint": canonical_fingerprint(body)}


def _edit(steps: list[dict[str, Any]], index: int, **change: Any) -> list[dict[str, Any]]:
    edited = copy.deepcopy(steps)
    edited[index].update(change)
    return edited


@pytest.fixture(scope="module")
def upper() -> dict[str, Any]:
    return check_claim(_with_proof(_UPPER_STEPS))


@pytest.fixture(scope="module")
def lower() -> dict[str, Any]:
    return check_claim(_with_proof(_LOWER_STEPS, _spec("minimum"), relation=">=", formula="n - 1"))


                                                                                            


def test_registered_recurrences_have_the_known_answers() -> None:
    upper = recurrence_values(RecurrenceSpec(**_spec()), 10)
    lower = recurrence_values(RecurrenceSpec(**_spec("minimum")), 10)
    assert upper is not None and lower is not None
    assert upper[1:] == _UPPER and lower[1:] == _LOWER
    assert proof_checker.registered_recurrence("merge_sort_comparisons", "maximum") == _spec()
    assert proof_checker.registered_recurrence("merge_sort_comparisons", "minimum") == _spec("minimum")
    assert proof_checker.registered_recurrence("heap_sort_comparisons", "maximum") is None
    assert independent_validation._PROOF_RECURRENCE_COSTS == proof_checker.REGISTERED_RECURRENCES


def test_recurrence_agrees_with_bounded_enumeration() -> None:
                                                                                         
    for size in range(1, 8):
        counts = [hand_merge_comparisons(list(order)) for order in permutations(range(size))]
        assert (min(counts), max(counts)) == (_LOWER[size - 1], _UPPER[size - 1])


def test_obligations_without_a_recurrence_dump_as_before() -> None:
    steps = [
        _step("bound", "derived_bound", "count", "<=", "n*(n-1)/2", reference=_REF),
        _step("gap", "shifted_nonnegative_coefficients", "n^2", ">=", "n*(n-1)/2"),
        _step("claim", "conclude_claim", "count", "<=", "n^2", uses=["bound", "gap"]),
    ]
    obligation = ProofObligation(**_obligation(steps) | {"recurrence": None})
    assert "recurrence" not in obligation.model_dump()


                                                                                  


def test_recurrence_proof_establishes_an_upper_bound_for_every_n(upper: dict[str, Any]) -> None:
    assert upper["version"] == "d2.15" and upper["proof"]["version"] == "d2.15"
    assert upper["outcome"] == "established_by_checked_derivation" and upper["established"] is False
    assert upper["proof_audit"] == "matched"
    assert upper["evidence_types"] == [
        "derived_bound_per_size", "exhaustive_enumeration", "checked_derivation", "recurrence_derivation"
    ]
    recurrence = upper["proof"]["recurrence"]
    assert recurrence == {
        "spec": _spec(), "registered": True, "agrees_with_bound": True, "status": "derived", "human_reviewed": False
    }
    assert upper["proof"]["human_reviewed"] is False and "not human-reviewed" in upper["proof"]["conclusion"]
    steps = {entry["step_id"]: entry for entry in upper["proof"]["steps"]}
    assert steps["even"]["polynomial"] == ["1", "-2", "1"] and steps["odd"]["polynomial"] == ["0", "-1", "1"]
    assert all(entry["status"] == "checked" for entry in steps.values())
    assert "registered recurrence" in " ".join(upper["reasons"])
    assert audit_claim_check(upper)["status"] == "matched"


def test_recurrence_proof_establishes_a_lower_bound(lower: dict[str, Any]) -> None:
    assert lower["outcome"] == "established_by_checked_derivation"
    assert lower["proof"]["recurrence"]["spec"]["cost"] == "h"
    assert audit_claim_check(lower)["status"] == "matched"


def test_enumeration_is_reported_apart_from_the_recurrence_proof(upper: dict[str, Any]) -> None:
    for entry in upper["sizes"][:8]:
        assert entry["search"]["method"] == "exhaustive_multiset_arrangements"
        assert entry["search"]["maximum"] == entry["bounds"]["maximum"] == _UPPER[entry["n"] - 1]
    finite = check_claim(_claim(formula="n*(n-1)/2", high=8))
    assert finite["outcome"] == "implied_by_derived_bound" and "recurrence_derivation" not in finite["evidence_types"]
    open_ended = check_claim(_claim(formula="n*(n-1)/2"))
    assert open_ended["outcome"] == "not_established" and open_ended["proof"] is None


@pytest.mark.parametrize(
    ("relation", "formula", "key_repeat", "points"),
    [
        ("<=", "n*(n-1)/2", None, 1),
        ("<=", "n^2/4 + n", None, 6),
        ("<=", "n^2/4 + n", 3, 6),
        (">=", "(n-1)/2", None, 1),
        (">=", "n - 1", 2, 1),
    ],
)
def test_derived_recurrence_proofs_check_and_audit(relation: str, formula: str, key_repeat: int | None, points: int) -> None:
    fields = _claim(relation=relation, formula=formula, key_repeat=key_repeat)
    reference = _REF if key_repeat is None else _DUP_REF
    obligation = derive_proof(HypothesisClaim(**fields), reference)
    assert obligation is not None and obligation.recurrence is not None
    base = next(step for step in obligation.steps if step.rule == "recurrence_base_cases")
    assert base.points == list(range(1, points + 1))
    record = check_claim({**fields, "proof": obligation.model_dump()})
    assert record["outcome"] == "established_by_checked_derivation"
    assert audit_claim_check(record)["status"] == "matched"


def test_more_base_cases_are_needed_when_the_cases_start_late() -> None:
                                                                                                                      
                                                                                                                     
    def steps(points: int) -> list[dict[str, Any]]:
        return [
            _step("base", "recurrence_base_cases", "count", "<=", "n^2/4 + n", points=list(range(1, points + 1))),
            _step("even", "shifted_nonnegative_coefficients", "n^2/2 - 2*n + 1", ">=", "0", domain_low=4),
            _step("odd", "shifted_nonnegative_coefficients", "n^2/2 - 3*n/2", ">=", "0", domain_low=3),
            _step("rec", "recurrence_induction", "count", "<=", "n^2/4 + n", uses=["base", "even", "odd"]),
            _step("gap", "shifted_nonnegative_coefficients", "0", ">=", "0"),
            _step("claim", "conclude_claim", "count", "<=", "n^2/4 + n", uses=["rec", "gap"]),
        ]

    record, claim = _record(_with_proof(steps(6), formula="n^2/4 + n"))
    assert record["status"] == "checked" and audit_proof_record(record, claim)["status"] == "matched"
    # With n = 1..3 only, n = 4 and 5 would need the cases from m = 2, which the stated steps do not cover.
    record, claim = _record(_with_proof(steps(3), formula="n^2/4 + n"))
    assert _reasons(record)["rec"] == "case_mismatch"
    assert audit_proof_record(record, claim)["status"] == "matched"


                                                                                  


def test_false_bound_fails_the_recurrence_step_and_has_a_witness() -> None:
    assert derive_proof(HypothesisClaim(**_claim(formula="2*n")), _REF) is None
    steps = [
        _step("base", "recurrence_base_cases", "count", "<=", "2*n", points=[1]),
        _step("even", "shifted_nonnegative_coefficients", "1 - 2*n", ">=", "0"),
        _step("odd", "shifted_nonnegative_coefficients", "2 - 2*n", ">=", "0"),
        _step("rec", "recurrence_induction", "count", "<=", "2*n", uses=["base", "even", "odd"]),
        _step("gap", "shifted_nonnegative_coefficients", "0", ">=", "0"),
        _step("claim", "conclude_claim", "count", "<=", "2*n", uses=["rec", "gap"]),
    ]
    record = check_claim(_with_proof(steps, formula="2*n"))
    assert _reasons(record["proof"])["even"] == "not_nonnegative"
    assert _reasons(record["proof"])["rec"] == "dependency_failed"
    eight = next(entry for entry in record["sizes"] if entry["n"] == 8)
    assert eight["status"] == "refuted" and eight["witness"]["count"] == eight["witness"]["recount"] == 17
    assert record["outcome"] == "contradicts_derived_bound"
    assert "recurrence_derivation" not in record["evidence_types"]
    assert audit_claim_check(record)["status"] == "matched"


def test_base_cases_must_hold_and_start_at_one() -> None:
    cases = [
        (_edit(_UPPER_STEPS, 0, points=[2]), "missing_base_case"),
        (_edit(_UPPER_STEPS, 0, points=[1, 3]), "missing_base_case"),
        (_edit(_UPPER_STEPS, 0, right="n*(n-1)/2 - 1", left="count"), "base_case_failed"),
    ]
    for steps, reason in cases:
        record, claim = _record(_with_proof(steps))
        assert _reasons(record)["base"] == reason and record["status"] == "failed"
        assert audit_proof_record(record, claim)["status"] == "matched"
    with pytest.raises(ValidationError):
        HypothesisClaim(**_with_proof(_edit(_UPPER_STEPS, 0, points=[])))


@pytest.mark.parametrize(
    ("spec", "reason"),
    [
        (_spec(base_value="1"), "recurrence_mismatch"),
        (_spec(cost="n"), "recurrence_mismatch"),
        (_spec(cost="n/2"), "recurrence_mismatch"),
        (_spec(operation_version="d2.0"), "recurrence_mismatch"),
        (_spec(tie_rule="left < right"), "recurrence_mismatch"),
        (_spec("minimum", cost="n - 1"), "recurrence_mismatch"),
    ],
)
def test_recurrences_other_than_the_registered_one_fail(spec: dict[str, Any], reason: str) -> None:
    record, claim = _record(_with_proof(_UPPER_STEPS, spec))
    assert _reasons(record)["base"] == reason and record["status"] == "failed"
    assert record["recurrence"]["registered"] is False and record["recurrence"]["agrees_with_bound"] is False
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_recurrence_end_must_match_the_relation() -> None:
    record, _ = _record(_with_proof(_LOWER_STEPS, _spec(), relation=">=", formula="n - 1"))
    assert _reasons(record)["base"] == "recurrence_mismatch"


def test_incompatible_bound_version_fails_closed() -> None:
    raw = _with_proof(_UPPER_STEPS, change={"bound_reference": "comparison_bounds@d2.0"})
    record = check_claim(raw)
    assert _reasons(record["proof"])["base"] == "incompatible_bound" and record["outcome"] == "not_established"
    assert audit_claim_check(record)["status"] == "matched"


def test_heap_recurrences_are_unsupported() -> None:
    reference = "heap_comparison_bounds@d2.6"
    raw = _with_proof(
        _UPPER_STEPS, _spec(quantity="heap_sort_comparisons"), quantity="heap_sort_comparisons",
        change={"bound_reference": reference},
    )
    record, claim = _record(raw, reference)
    assert _reasons(record)["base"] == "unsupported_recurrence" and record["recurrence"]["registered"] is False
    assert audit_proof_record(record, claim)["status"] == "matched"


@pytest.mark.parametrize(
    ("index", "change", "reason"),
    [
                                                                                                       
        (2, {"left": "n^2"}, "case_mismatch"),
                              
        (3, {"uses": ["base", "odd", "even"]}, "case_mismatch"),
                                                            
        (1, {"domain_low": 2}, "case_mismatch"),
        (3, {"uses": ["even", "base", "odd"]}, "dependency_mismatch"),
                                                                
        (0, {"right": "n*(n-1)/2 + 1"}, "dependency_mismatch"),
        (3, {"right": "n^2"}, "dependency_mismatch"),
        (3, {"domain_low": 2}, "dependency_mismatch"),
    ],
)
def test_wrong_floor_and_ceiling_handling_fails(index: int, change: dict[str, Any], reason: str) -> None:
    record, claim = _record(_with_proof(_edit(_UPPER_STEPS, index, **change)))
    assert _reasons(record)["rec"] == reason and record["status"] == "failed"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_base_cases_alone_cannot_conclude_a_claim() -> None:
                                                                                            
    steps = _edit(_UPPER_STEPS, 5, uses=["base", "gap"])
    record, claim = _record(_with_proof(steps))
    assert _reasons(record)["claim"] == "dependency_mismatch" and record["status"] == "failed"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_audit_compares_the_recurrence_with_its_own_hand_bounds(
    upper: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    original = independent_validation.hand_comparison_bounds

    def drifted(size: int) -> dict[str, dict[str, int]]:
        bounds = copy.deepcopy(original(size))
        if size == 40:
            bounds["merge_sort_comparisons"]["maximum"] += 1
        return bounds

    monkeypatch.setattr(independent_validation, "hand_comparison_bounds", drifted)
    claim = HypothesisClaim(**upper["claim"])
    assert audit_proof_record(upper["proof"], claim)["code"] == "overstated"


def test_unsupported_bound_expressions_fail_closed() -> None:
    steps = _edit(_UPPER_STEPS, 0, right="n*log(n)")
    record, claim = _record(_with_proof(steps))
    assert _reasons(record)["base"] == "unsupported_expression"
    assert audit_proof_record(record, claim)["status"] == "matched"


@pytest.mark.parametrize(
    "change",
    [
        {"subproblems": ["ceil_half", "floor_half"]},
        {"subproblems": ["floor_half"]},
        {"subproblems": ["floor_half", "ceil_half", "floor_half"]},
        {"subproblems": ["half", "half"]},
        {"cost": "n*log(n)"},
        {"cost": "m - 1"},
        {"cost": "count"},
        {"cost": "n/(n-1)"},
        {"cost": "__import__('os')"},
        {"base_value": "n"},
        {"base_value": "log(2)"},
        {"base_size": 2},
        {"base_size": True},
        {"form": "linear"},
        {"assumptions": list(RECURRENCE_ASSUMPTIONS)[:-1]},
        {"assumptions": [*RECURRENCE_ASSUMPTIONS, "keys_distinct"]},
        {"extra": 1},
    ],
)
def test_unsupported_recurrence_syntax_is_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        RecurrenceSpec(**_spec(**change))


def test_recurrence_and_its_rules_come_together() -> None:
    with pytest.raises(ValidationError):
        ProofObligation(**_obligation(copy.deepcopy(_UPPER_STEPS)) | {"recurrence": None})
    plain = [
        _step("bound", "derived_bound", "count", "<=", "n*(n-1)/2", reference=_REF),
        _step("gap", "shifted_nonnegative_coefficients", "n^2", ">=", "n*(n-1)/2"),
        _step("claim", "conclude_claim", "count", "<=", "n^2", uses=["bound", "gap"]),
    ]
    with pytest.raises(ValidationError):
        ProofObligation(**_obligation(plain))
    with pytest.raises(ValidationError):
        HypothesisClaim(**_with_proof(_UPPER_STEPS, _spec(quantity="insertion_sort_comparisons")))


def test_circular_dependencies_are_rejected() -> None:
    for steps in (
        _edit(_UPPER_STEPS, 3, uses=["base", "even", "rec"]),
        _edit(_UPPER_STEPS, 1, uses=["rec"]),
        _edit(_UPPER_STEPS, 3, uses=["base", "even", "odd", "gap"]),
        _edit(_UPPER_STEPS, 3, uses=["base", "even", "even"]),
    ):
        with pytest.raises(ValidationError):
            ProofObligation(**_obligation(steps))


                                                                                            


def test_recorded_recurrence_proof_is_reproduced(upper: dict[str, Any]) -> None:
    assert reproduce_claim_check(upper)["status"] == "reproduced"
    edited = _reseal({**upper, "proof": {**upper["proof"], "status": "failed"}})
    assert reproduce_claim_check(edited)["status"] == "mismatch"


def test_earlier_versions_cannot_carry_recurrences(upper: dict[str, Any]) -> None:
    raw = _with_proof(_UPPER_STEPS)
    for version in ("d2.13", "d2.14"):
        with pytest.raises(ValueError, match="unsupported_version"):
            check_claim(raw, version=version)
        with pytest.raises(ValueError, match="unsupported_version"):
            check_claim({**raw, "reference": "comparison_bounds@d2.0"}, version=version)
    with pytest.raises(ValueError, match="unsupported_version"):
        check_proof(HypothesisClaim(**raw), _REF, "d2.14")
    downgraded = _reseal({**upper, "version": "d2.14"})
    assert audit_claim_check(downgraded)["status"] == "rejected"


def test_polynomial_proofs_keep_their_d2_14_records() -> None:
    raw = {
        **_claim(quantity="insertion_sort_comparisons"),
        "proof": derive_proof(HypothesisClaim(**_claim(quantity="insertion_sort_comparisons")), _REF).model_dump(),  # type: ignore[union-attr]
    }
    old = check_claim(raw, version="d2.14")
    assert old["version"] == old["proof"]["version"] == "d2.14" and "recurrence" not in old["proof"]
    assert "recurrence" not in old["claim"]["proof"]
    assert audit_claim_check(old)["status"] == "matched" and reproduce_claim_check(old)["status"] == "reproduced"
    new = check_claim(raw)
    assert new["outcome"] == old["outcome"] == "established_by_checked_derivation"
    assert new["proof"]["recurrence"] is None and "recurrence_derivation" not in new["evidence_types"]
    assert audit_claim_check(new)["status"] == "matched"
    mixed = _reseal({**old, "proof": _reseal({**old["proof"], "version": "d2.15"})})
    assert audit_claim_check(mixed)["status"] == "rejected"
                                                                                         
    assert audit_proof_record(new["proof"], HypothesisClaim(**raw))["status"] == "matched"
    assert audit_claim_check(_reseal({**old, "proof": new["proof"]}))["status"] == "rejected"


                                                                        


def _proof_change(change: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def apply(record: dict[str, Any]) -> dict[str, Any]:
        altered = copy.deepcopy(record)
        change(altered)
        return _reseal(altered)

    return apply


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (lambda r: r["recurrence"].update(registered=False), "overstated"),
        (lambda r: r["recurrence"].update(agrees_with_bound=False), "overstated"),
        (lambda r: r["recurrence"].update(status="proven"), "overstated"),
        (lambda r: r["recurrence"].update(human_reviewed=True), "overstated"),
        (lambda r: r["recurrence"]["spec"].update(cost="n"), "overstated"),
        (lambda r: r.update(recurrence=None), "overstated"),
        (lambda r: r.pop("recurrence"), "invalid_record"),
        (lambda r: r["obligation"]["recurrence"].update(cost="n"), "reference_mismatch"),
        (lambda r: r["obligation"]["recurrence"]["subproblems"].reverse(), "reference_mismatch"),
        (lambda r: r["obligation"]["steps"][0].update(points=[1, 2]), "reference_mismatch"),
        (lambda r: r["obligation"]["steps"][3].update(uses=["base", "odd", "even"]), "reference_mismatch"),
        (lambda r: r["obligation"].update(assumptions=list(PROOF_ASSUMPTIONS)[1:]), "reference_mismatch"),
        (lambda r: r["steps"][3].update(status="failed"), "overstated"),
        (lambda r: r["steps"][1].update(polynomial=["1", "-2", "2"]), "reference_mismatch"),
        (lambda r: r.update(version="d2.14"), "overstated"),
        (lambda r: r["limitations"].pop(), "overstated"),
        (lambda r: r.update(human_reviewed=True), "overstated"),
    ],
)
def test_tampered_recurrence_records_are_rejected(
    upper: dict[str, Any], change: Callable[[dict[str, Any]], None], code: str
) -> None:
    claim = HypothesisClaim(**upper["claim"])
    forged = _proof_change(change)(upper["proof"])
    decision = audit_proof_record(forged, claim)
    assert decision["status"] == "rejected" and decision["code"] == code
    assert audit_claim_check(_reseal({**upper, "proof": forged}))["status"] == "rejected"


def test_recurrence_fingerprints_are_checked(upper: dict[str, Any]) -> None:
    claim = HypothesisClaim(**upper["claim"])
    forged = copy.deepcopy(upper["proof"])
    forged["recurrence"]["registered"] = False
    assert audit_proof_record(forged, claim)["code"] == "fingerprint_mismatch"


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(evidence_types=r["evidence_types"][:-1]),
        lambda r: r.update(proof_audit="rejected"),
        lambda r: r.update(outcome="implied_by_derived_bound"),
        lambda r: r["claim"]["proof"]["recurrence"].update(cost="n"),
        lambda r: r["claim"]["proof"]["recurrence"].update(operation_version="d2.0"),
        lambda r: r["limitations"].pop(),
    ],
)
def test_tampered_claim_records_with_recurrences_are_rejected(
    upper: dict[str, Any], change: Callable[[dict[str, Any]], None]
) -> None:
    altered = copy.deepcopy(upper)
    change(altered)
    assert audit_claim_check(_reseal(altered))["status"] == "rejected"


def test_failed_recurrence_proof_cannot_be_promoted() -> None:
    raw = _with_proof(_edit(_UPPER_STEPS, 2, left="n^2"))
    record, claim = _record(raw)
    for entry in record["steps"]:
        entry.update(status="checked", reason="checked")
    record.update(status="checked", conclusion=proof_checker.conclusion_statement(claim))
    assert audit_proof_record(_reseal(record), claim)["status"] == "rejected"


def test_audit_does_not_call_production_recurrence_code(
    upper: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("audit called production proof code")

    for name in (
        "check_proof", "polynomial", "substitute", "shift", "compose", "difference", "value_at", "case_gaps",
        "case_starts", "recurrence_values", "recurrence_status", "registered_recurrence", "derive_proof", "_check_step",
        "_check_recurrence_step",
    ):
        monkeypatch.setattr(proof_checker, name, forbidden)
    claim = HypothesisClaim(**upper["claim"])
    assert audit_proof_record(upper["proof"], claim)["status"] == "matched"
    assert audit_claim_check(upper)["status"] == "matched"


def test_audit_recurrence_table_is_built_independently() -> None:
    table = independent_validation._proof_recurrence_table(_spec(), 10)
    assert table is not None and table[1:] == _UPPER
    assert independent_validation._proof_registered_recurrence("merge_sort_comparisons", "minimum") == _spec("minimum")
