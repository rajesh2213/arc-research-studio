"""D2.14: proof obligations on structured claims, the limited proof checker, and its audit.

A checked derivation applies a few exact polynomial rules to a derived closed-form bound. It
is a different kind of evidence from per-size bounds, witnesses, and enumeration, it is not
human-reviewed, and it upgrades a claim only when the independent audit matches it.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any, Callable

import pytest
from pydantic import ValidationError

import science.claim_checker as claim_checker
import science.independent_validation as independent_validation
import science.proof_checker as proof_checker
from agents.research_schemas import PROOF_ASSUMPTIONS, HypothesisClaim, ProofObligation
from science.claim_checker import check_claim, reproduce_claim_check
from science.independent_validation import audit_claim_check, audit_proof_record, canonical_fingerprint
from science.proof_checker import check_proof, derive_proof

_REF = "comparison_bounds@d2.1"
_DUP_REF = "duplicate_key_bounds@d2.1"


def _claim(**change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "quantity": "insertion_sort_comparisons",
        "scope": "every_arrangement",
        "relation": "<=",
        "formula": "n^2",
        "variable": "n",
        "low": 1,
        "high": None,
    }
    fields.update(change)
    return fields


def _step(step_id: str, rule: str, left: str, relation: str, right: str, **extra: Any) -> dict[str, Any]:
    return {"step_id": step_id, "rule": rule, "left": left, "relation": relation, "right": right, "domain_low": 1, **extra}


def _bound(right: str = "n*(n-1)/2", relation: str = "<=", reference: str = _REF) -> dict[str, Any]:
    return _step("bound", "derived_bound", "count", relation, right, reference=reference)


def _obligation(steps: list[dict[str, Any]], **change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "method": "checked_derivation",
        "rules": sorted({step["rule"] for step in steps}),
        "assumptions": list(PROOF_ASSUMPTIONS),
        "bound_reference": _REF,
        "domain_low": 1,
        "domain_high": None,
        "steps": steps,
    }
    fields.update(change)
    return fields


                                                                                         
_INDUCTION_STEPS = [
    _bound(),
    _step("base", "base_cases", "n^2", ">=", "n*(n-1)/2", points=[1]),
    _step("rise", "shifted_nonnegative_coefficients", "n + 1", ">=", "0"),
    _step("gap", "induction", "n^2", ">=", "n*(n-1)/2", uses=["base", "rise"]),
    _step("claim", "conclude_claim", "count", "<=", "n^2", uses=["bound", "gap"]),
]


def _with_proof(steps: list[dict[str, Any]], *, obligation: dict[str, Any] | None = None, **change: Any) -> dict[str, Any]:
    fields = _claim(**change)
    proof = obligation or _obligation(steps, domain_low=fields["low"], domain_high=fields["high"])
    return {**fields, "proof": proof}


def _derived(**change: Any) -> dict[str, Any]:
    claim = HypothesisClaim(**_claim(**change))
    source = _DUP_REF if claim.key_repeat is not None else _REF
    obligation = derive_proof(claim, source)
    assert obligation is not None
    return {**_claim(**change), "proof": obligation.model_dump()}


def _proof_record(raw: dict[str, Any], reference: str = _REF) -> tuple[dict[str, Any], HypothesisClaim]:
    claim = HypothesisClaim(**raw)
    return check_proof(claim, reference), claim


def _reseal(record: dict[str, Any]) -> dict[str, Any]:
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    return {**body, "fingerprint": canonical_fingerprint(body)}


def _reasons(record: dict[str, Any]) -> dict[str, str]:
    return {entry["step_id"]: entry["reason"] for entry in record["steps"]}


@pytest.fixture(scope="module")
def established() -> dict[str, Any]:
    return check_claim(_with_proof(_INDUCTION_STEPS))


@pytest.fixture(scope="module")
def finite_only() -> dict[str, Any]:
    steps = [
        _bound(),
        _step("gap", "shifted_nonnegative_coefficients", "100 - n", ">=", "0"),
        _step("claim", "conclude_claim", "count", "<=", "n*(n-1)/2 + 100 - n", uses=["bound", "gap"]),
    ]
    return check_claim(_with_proof(steps, formula="n*(n-1)/2 + 100 - n"))


                                                                         


def test_legacy_claims_serialize_without_a_proof_field() -> None:
    claim = HypothesisClaim(**_claim(high=16))
    assert "proof" not in claim.model_dump() and claim.proof is None
    assert HypothesisClaim.model_validate(claim.model_dump()) == claim


def test_open_ended_domains_need_a_polynomial_formula() -> None:
    assert HypothesisClaim(**_claim(formula="n*(n-1)/2 + 3")).high is None
    with pytest.raises(ValidationError):
        HypothesisClaim(**_claim(formula="n*log(n)/log(2)"))
    with pytest.raises(ValidationError):
        HypothesisClaim(**_claim(formula="2^n"))


@pytest.mark.parametrize(
    "change",
    [
        {"assumptions": [a for a in PROOF_ASSUMPTIONS if a != "keys_as_claimed"]},
        {"assumptions": [*PROOF_ASSUMPTIONS, "n_is_integer"]},
        {"assumptions": [*PROOF_ASSUMPTIONS, "count_is_small"]},
        {"method": "human_review"},
        {"rules": ["derived_bound"]},
        {"rules": [*sorted({s["rule"] for s in _INDUCTION_STEPS}), "multiply_inequalities"]},
        {"bound_reference": "comparison_bounds@d2.0"},
        {"domain_low": 0},
        {"steps": []},
    ],
)
def test_malformed_obligations_are_rejected(change: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ProofObligation(**{**_obligation(copy.deepcopy(_INDUCTION_STEPS)), **change})


def test_proof_domain_must_match_the_claim() -> None:
    with pytest.raises(ValidationError):
        HypothesisClaim(**_with_proof(_INDUCTION_STEPS, obligation=_obligation(_INDUCTION_STEPS, domain_low=2)))
    with pytest.raises(ValidationError):
        HypothesisClaim(**_with_proof(_INDUCTION_STEPS, obligation=_obligation(_INDUCTION_STEPS, domain_high=64)))


def test_circular_and_forward_dependencies_are_rejected() -> None:
    forward = copy.deepcopy(_INDUCTION_STEPS)
    forward[1]["uses"] = ["gap"]
    with pytest.raises(ValidationError, match="circular or forward dependency"):
        ProofObligation(**_obligation(forward))
    circular = copy.deepcopy(_INDUCTION_STEPS)
    circular[3]["uses"] = ["base", "gap"]
    with pytest.raises(ValidationError):
        ProofObligation(**_obligation(circular))
    repeated = copy.deepcopy(_INDUCTION_STEPS)
    repeated[3]["uses"] = ["base", "base"]
    with pytest.raises(ValidationError):
        ProofObligation(**_obligation(repeated))


@pytest.mark.parametrize(
    "step",
    [
        _step("x", "rational_identity", "n", "<=", "n"),
        _step("x", "base_cases", "n", ">=", "0"),
        _step("x", "base_cases", "n", ">=", "0", points=[0]),
        _step("x", "base_cases", "n", ">=", "0", points=[2, 2]),
        _step("x", "induction", "n", "=", "n"),
        _step("x", "shifted_nonnegative_coefficients", "n", ">=", "0", points=[1]),
        _step("x", "shifted_nonnegative_coefficients", "m", ">=", "0"),
        _step("x", "shifted_nonnegative_coefficients", "count", ">=", "0"),
        _step("x", "derived_bound", "n", "<=", "n"),
        _step("x", "rational_identity", "n", "=", "__import__('os')"),
        _step("x", "rational_identity", "n", "=", "n", domain_low=0),
        _step("x", "rational_identity", "n", "=", "n", reference=_REF),
        _step("X", "rational_identity", "n", "=", "n"),
    ],
)
def test_malformed_steps_are_rejected(step: dict[str, Any]) -> None:
    steps = [step, *copy.deepcopy(_INDUCTION_STEPS)]
    rules = sorted({s["rule"] for s in steps if s["rule"]})
    with pytest.raises(ValidationError):
        ProofObligation(**_obligation(steps, rules=rules))


def test_conclusion_must_be_the_single_last_step() -> None:
    swapped = copy.deepcopy(_INDUCTION_STEPS)
    swapped.append(_step("extra", "rational_identity", "n", "=", "n"))
    with pytest.raises(ValidationError):
        ProofObligation(**_obligation(swapped))


                                                                           


def test_inequality_implied_by_a_compatible_bound_without_a_proof() -> None:
    record = check_claim(_claim(formula="n*(n-1)/2 + n", high=16))
    assert record["outcome"] == "implied_by_derived_bound"
    assert record["proof"] is None and record["proof_audit"] is None
    assert "checked_derivation" not in record["evidence_types"]
    assert audit_claim_check(record)["status"] == "matched"


def test_base_case_and_induction_proof_establishes_the_claim_for_every_n(established: dict[str, Any]) -> None:
    record = established
    assert record["outcome"] == "established_by_checked_derivation"
    assert record["established"] is False
    assert record["proof"]["status"] == "checked" and record["proof_audit"] == "matched"
    assert all(entry["status"] == "checked" for entry in record["proof"]["steps"])
    assert record["proof"]["bound"]["status"] == "derived" and record["proof"]["bound"]["human_reviewed"] is False
    assert record["proof"]["human_reviewed"] is False
    assert "not human-reviewed" in record["proof"]["conclusion"] and "n >= 1" in record["proof"]["conclusion"]
    assert record["statement"].startswith("For every integer n >= 1 ")
    assert [entry["n"] for entry in record["sizes"]] == list(range(1, 65))
    assert record["evidence_types"] == ["derived_bound_per_size", "exhaustive_enumeration", "checked_derivation"]
    assert claim_checker.LIMITATION_DERIVATION in record["limitations"]
    assert audit_claim_check(record)["status"] == "matched"
    gap = next(entry for entry in record["proof"]["steps"] if entry["step_id"] == "gap")
    assert gap["polynomial"] == ["0", "1/2", "1/2"]


def test_derived_proofs_use_forward_differences_and_split_domains() -> None:
    raw = _derived(formula="(n-3)^2 + n*(n-1)/2")
    ids = [step["step_id"] for step in raw["proof"]["steps"]]
    assert ids == ["bound", "top2", "base1", "step1", "base0", "step0", "early", "whole", "claim"]
    early = next(step for step in raw["proof"]["steps"] if step["step_id"] == "early")
    assert early["points"] == [1, 2]
    record = check_claim(raw)
    assert record["outcome"] == "established_by_checked_derivation"
    assert audit_claim_check(record)["status"] == "matched"


def test_lower_bound_proofs_and_repeated_keys() -> None:
    record = check_claim(_derived(relation=">=", formula="(n-1)/2", key_repeat=2))
    assert record["outcome"] == "established_by_checked_derivation"
    assert record["proof"]["bound"]["applicable"] == _DUP_REF
    assert record["proof"]["bound"]["symbolic_forms"] == {"minimum": "n - 1"}
    assert audit_claim_check(record)["status"] == "matched"


def test_false_inequality_has_a_small_counterexample_and_no_derivation() -> None:
    assert derive_proof(HypothesisClaim(**_claim(formula="n")), _REF) is None
    steps = [
        _bound(),
        _step("gap", "shifted_nonnegative_coefficients", "n", ">=", "n*(n-1)/2"),
        _step("claim", "conclude_claim", "count", "<=", "n", uses=["bound", "gap"]),
    ]
    record = check_claim(_with_proof(steps, formula="n"))
    assert record["outcome"] == "refuted_by_witness"
    assert _reasons(record["proof"]) == {"bound": "checked", "gap": "not_nonnegative", "claim": "dependency_failed"}
    four = next(entry for entry in record["sizes"] if entry["n"] == 4)
    assert four["status"] == "refuted" and four["witness"]["count"] == four["witness"]["recount"] == 6
    assert "recounted_witness" in record["evidence_types"] and "checked_derivation" not in record["evidence_types"]
    assert audit_claim_check(record)["status"] == "matched"


def test_claim_true_only_on_a_finite_range_is_not_established(finite_only: dict[str, Any]) -> None:
    formula = "n*(n-1)/2 + 100 - n"
    assert derive_proof(HypothesisClaim(**_claim(formula=formula)), _REF) is None
    assert {entry["status"] for entry in finite_only["sizes"]} == {"implied"}
    assert finite_only["outcome"] == "not_established"
    assert _reasons(finite_only["proof"])["gap"] == "not_nonnegative"
    assert finite_only["proof"]["conclusion"] is None
    assert claim_checker.LIMITATION_UNBOUNDED in finite_only["limitations"]
    assert audit_claim_check(finite_only)["status"] == "matched"
    bounded = check_claim(_claim(formula=formula, high=64))
    assert bounded["outcome"] == "implied_by_derived_bound"


def test_unbounded_claim_without_a_proof_is_never_established_by_sizes() -> None:
    record = check_claim(_claim(formula="n*(n-1)/2"))
    assert {entry["status"] for entry in record["sizes"]} == {"implied"}
    assert record["outcome"] == "not_established" and record["proof"] is None


@pytest.mark.parametrize(
    ("step", "reason"),
    [
        (_step("x", "rational_identity", "n^2", "=", "n*n + 1"), "not_identical"),
        (_step("x", "rational_identity", "n*log(n)", "=", "n*log(n)"), "unsupported_expression"),
        (_step("x", "rational_identity", "2^n", "=", "2^n"), "unsupported_expression"),
        (_step("x", "rational_identity", "n^(1/2)", "=", "n^(1/2)"), "unsupported_expression"),
        (_step("x", "rational_identity", "n/(n-1)", "=", "n/(n-1)"), "unsupported_expression"),
        (_step("x", "rational_identity", "n^13", "=", "n^13"), "unsupported_expression"),
        (_step("x", "rational_identity", "n*(n-1)", "=", "0"), "not_identical"),
        (_step("x", "rational_identity", "n*(n-1)*(n-2)", "=", "0"), "not_identical"),
        (_step("x", "base_cases", "n", ">=", "3", points=[2, 3]), "base_case_failed"),
        (_step("x", "shifted_nonnegative_coefficients", "n^2", ">=", "3*n"), "not_nonnegative"),
        (_step("x", "shifted_nonnegative_coefficients", "n", ">=", "2"), "not_nonnegative"),
        (_step("x", "shifted_nonnegative_coefficients", "n", "<=", "0"), "not_nonnegative"),
    ],
)
def test_unsupported_or_false_steps_fail_closed(step: dict[str, Any], reason: str) -> None:
    steps = [step, *copy.deepcopy(_INDUCTION_STEPS)]
    record, claim = _proof_record(_with_proof(steps))
    assert _reasons(record)["x"] == reason
    assert record["status"] == "failed" and record["conclusion"] is None
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_shifted_coefficients_are_taken_at_the_domain_start() -> None:
                                                                          
    steps = [_step("x", "shifted_nonnegative_coefficients", "n", ">=", "2", domain_low=2), *copy.deepcopy(_INDUCTION_STEPS)]
    record, claim = _proof_record(_with_proof(steps))
    assert _reasons(record)["x"] == "checked"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_steps_written_with_at_most_read_the_gap_the_other_way() -> None:
    steps = copy.deepcopy(_INDUCTION_STEPS)
    for index in (1, 3):
        steps[index].update(left="n*(n-1)/2", relation="<=", right="n^2")
    record, claim = _proof_record(_with_proof(steps))
    assert record["status"] == "checked"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_split_domain_needs_every_early_point() -> None:
                                                                                           
    def steps(points: list[int]) -> list[dict[str, Any]]:
        return [
            _bound(),
            _step("late", "shifted_nonnegative_coefficients", "(n-3)^2", ">=", "0", domain_low=3),
            _step("early", "base_cases", "(n-3)^2", ">=", "0", points=points),
            _step("whole", "split_domain", "(n-3)^2", ">=", "0", uses=["early", "late"]),
            _step("claim", "conclude_claim", "count", "<=", "n*(n-1)/2 + (n-3)^2", uses=["bound", "whole"]),
        ]

    formula = "n*(n-1)/2 + (n-3)^2"
    record, claim = _proof_record(_with_proof(steps([1, 2]), formula=formula))
    assert record["status"] == "checked" and audit_proof_record(record, claim)["status"] == "matched"
    record, claim = _proof_record(_with_proof(steps([1]), formula=formula))
    assert _reasons(record)["whole"] == "domain_mismatch"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_conclusion_needs_the_gap_between_formula_and_bound() -> None:
    steps = [
        _bound(),
        _step("gap", "shifted_nonnegative_coefficients", "n + 1", ">=", "0"),
        _step("claim", "conclude_claim", "count", "<=", "n^2", uses=["bound", "gap"]),
    ]
    record, claim = _proof_record(_with_proof(steps))
    assert _reasons(record) == {"bound": "checked", "gap": "checked", "claim": "dependency_mismatch"}
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_identities_are_checked_by_exact_expansion() -> None:
    steps = [_step("x", "rational_identity", "(n+1)^2 - 2*n", "=", "n^2 + 1"), *copy.deepcopy(_INDUCTION_STEPS)]
    record, claim = _proof_record(_with_proof(steps))
    assert record["status"] == "checked" and audit_proof_record(record, claim)["status"] == "matched"


@pytest.mark.parametrize(
    ("index", "change", "target", "reason"),
    [
        (3, {"uses": ["rise", "base"]}, "gap", "dependency_mismatch"),
        (3, {"domain_low": 2}, "gap", "dependency_mismatch"),
        (2, {"left": "n + 2"}, "gap", "dependency_mismatch"),
        (1, {"points": [2]}, "gap", "dependency_mismatch"),
        (0, {"right": "n^2/2"}, "bound", "bound_mismatch"),
        (0, {"right": "n*(n-1)/2 + n*(n-1)*(n-2)"}, "bound", "bound_mismatch"),
        (4, {"right": "n^2 + 1"}, "claim", "conclusion_mismatch"),
        (4, {"domain_low": 2}, "claim", "conclusion_mismatch"),
    ],
)
def test_steps_that_do_not_connect_fail(index: int, change: dict[str, Any], target: str, reason: str) -> None:
    steps = copy.deepcopy(_INDUCTION_STEPS)
    steps[index].update(change)
    record, claim = _proof_record(_with_proof(steps))
    assert _reasons(record)[target] == reason
    assert record["status"] == "failed"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_induction_rejects_a_rise_that_starts_later_than_the_base() -> None:
    steps = copy.deepcopy(_INDUCTION_STEPS)
    steps[2]["domain_low"] = 2
    record, _ = _proof_record(_with_proof(steps))
    assert _reasons(record)["gap"] == "dependency_mismatch"


def test_equality_conclusions_are_unsupported() -> None:
    record, claim = _proof_record(_with_proof(_INDUCTION_STEPS, relation="=", formula="n^2"))
    assert _reasons(record)["claim"] == "relation_unsupported" and record["status"] == "failed"
    assert audit_proof_record(record, claim)["status"] == "matched"


def test_incompatible_bound_version_fails_closed() -> None:
    steps = copy.deepcopy(_INDUCTION_STEPS)
    steps[0]["reference"] = "comparison_bounds@d2.0"
    raw = _with_proof(steps, obligation=_obligation(steps, bound_reference="comparison_bounds@d2.0"))
    record = check_claim(raw)
    assert _reasons(record["proof"])["bound"] == "incompatible_bound"
    assert record["outcome"] == "not_established"
    assert audit_claim_check(record)["status"] == "matched"
    mismatched = check_claim({**_with_proof(_INDUCTION_STEPS), "reference": "comparison_bounds@d2.0"})
    assert mismatched["proof"] is None and mismatched["outcome"] == "not_established"


def test_merge_and_heap_bounds_have_no_closed_form_and_fail_closed() -> None:
    assert derive_proof(HypothesisClaim(**_claim(quantity="heap_sort_comparisons")), "heap_comparison_bounds@d2.6") is None
    for quantity, reference in [("merge_sort_comparisons", _REF), ("heap_sort_comparisons", "heap_comparison_bounds@d2.6")]:
        steps = copy.deepcopy(_INDUCTION_STEPS)
        steps[0]["reference"] = reference
        raw = _with_proof(steps, quantity=quantity, obligation=_obligation(steps, bound_reference=reference))
        record, claim = _proof_record(raw, reference)
        assert _reasons(record)["bound"] == "unsupported_bound" and record["status"] == "failed"
        assert record["bound"]["symbolic_forms"] == {}
        assert audit_proof_record(record, claim)["status"] == "matched"


def test_repeated_key_maximum_has_no_closed_form() -> None:
    claim = HypothesisClaim(**_claim(key_repeat=2))
    assert derive_proof(claim, _DUP_REF) is None
    steps = copy.deepcopy(_INDUCTION_STEPS)
    steps[0]["reference"] = _DUP_REF
    record, _ = _proof_record(_with_proof(steps, key_repeat=2, obligation=_obligation(steps, bound_reference=_DUP_REF)), _DUP_REF)
    assert _reasons(record)["bound"] == "unsupported_bound"


def test_a_failed_audit_blocks_the_upgrade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        independent_validation, "audit_proof_record", lambda record, claim: {"status": "rejected", "code": "x", "observed_error": None}
    )
    record = check_claim(_with_proof(_INDUCTION_STEPS))
    assert record["proof"]["status"] == "checked" and record["proof_audit"] == "rejected"
    assert record["outcome"] == "not_established"
    assert "checked_derivation" not in record["evidence_types"]


def test_outcome_order_puts_contradiction_before_a_derivation() -> None:
    assert claim_checker.outcome_of(["contradicted"], established=True) == "contradicts_derived_bound"
    assert claim_checker.outcome_of(["refuted"], established=True) == "refuted_by_witness"
    assert claim_checker.outcome_of(["implied", "open"], established=True) == "established_by_checked_derivation"
    assert claim_checker.outcome_of(["implied"], bounded=False) == "not_established"
    assert claim_checker.outcome_of([], established=True) == "not_established"


def test_evidence_types_stay_separate(established: dict[str, Any]) -> None:
    enumerated = check_claim(
        {**_claim(quantity="merge_sort_comparisons", formula="n*log(n)/(2*log(2)) + n/2", low=2, high=8, key_repeat=8)}
    )
    assert enumerated["outcome"] == "consistent_with_enumeration"
    assert enumerated["evidence_types"] == ["derived_bound_per_size", "exhaustive_enumeration"]
    refuted = check_claim(_claim(quantity="merge_sort_comparisons", formula="n*log(n)/log(2) - n", low=4, high=20))
    assert "recounted_witness" in refuted["evidence_types"] and "checked_derivation" not in refuted["evidence_types"]
    assert established["evidence_types"][-1] == "checked_derivation"
    assert claim_checker.EVIDENCE_TYPES == (
        "derived_bound_per_size", "recounted_witness", "exhaustive_enumeration", "checked_derivation", "recurrence_derivation"
    )
    assert "recurrence_derivation" not in established["evidence_types"]


                                                                                            


def test_legacy_d2_13_records_are_still_produced_and_reproduced() -> None:
    raw = _claim(formula="n*(n-1)/2", high=12)
    old = check_claim(raw, version="d2.13")
    assert old["version"] == "d2.13" and not {"proof", "proof_audit", "evidence_types"} & set(old)
    assert old["provenance"]["checker_version"] == "d2.13"
    assert claim_checker.LIMITATION_DERIVATION not in old["limitations"]
    assert audit_claim_check(old)["status"] == "matched"
    assert reproduce_claim_check(old)["status"] == "reproduced"
    new = check_claim(raw)
    assert new["outcome"] == old["outcome"] and new["sizes"] == old["sizes"]
    assert new["proof"] is None and audit_claim_check(new)["status"] == "matched"


def test_d2_13_cannot_express_proofs_or_open_domains() -> None:
    with pytest.raises(ValueError, match="unsupported_version"):
        check_claim(_with_proof(_INDUCTION_STEPS), version="d2.13")
    with pytest.raises(ValueError, match="unsupported_version"):
        check_claim(_claim(), version="d2.13")
    with pytest.raises(ValueError, match="unsupported_version"):
        check_claim(_claim(high=8), version="d2.16")


def test_legacy_record_carrying_proof_fields_is_rejected() -> None:
    old = check_claim(_claim(formula="n*(n-1)/2", high=8), version="d2.13")
    forged = _reseal({**old, "proof": None, "proof_audit": None, "evidence_types": []})
    assert audit_claim_check(forged)["status"] == "rejected"
    upgraded = _reseal({**old, "version": "d2.14"})
    assert audit_claim_check(upgraded)["status"] == "rejected"


def test_recorded_proof_is_reproduced(established: dict[str, Any]) -> None:
    assert reproduce_claim_check(established) == {
        "status": "reproduced", "code": None, "fingerprint": established["fingerprint"]
    }
    edited = _reseal({**established, "proof": {**established["proof"], "status": "failed"}})
    assert reproduce_claim_check(edited)["status"] == "mismatch"


                                                                        


def _proof_change(change: Callable[[dict[str, Any]], None]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def apply(record: dict[str, Any]) -> dict[str, Any]:
        altered = copy.deepcopy(record)
        change(altered)
        return _reseal(altered)

    return apply


def _set_step(index: int, key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(record: dict[str, Any]) -> None:
        record["steps"][index][key] = value

    return change


def _set_obligation_step(index: int, key: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(record: dict[str, Any]) -> None:
        record["obligation"]["steps"][index][key] = value

    return change


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (_set_step(1, "status", "failed"), "overstated"),
        (_set_step(1, "reason", "not_nonnegative"), "overstated"),
        (_set_step(3, "polynomial", ["0", "1/2", "1"]), "reference_mismatch"),
        (_set_step(3, "step_id", "other"), "reference_mismatch"),
        (_set_step(3, "rule", "split_domain"), "reference_mismatch"),
        (lambda r: r["steps"].pop(), "invalid_record"),
        (lambda r: r["steps"][0].update(extra=1), "invalid_record"),
        (_set_obligation_step(1, "points", [2]), "reference_mismatch"),
        (_set_obligation_step(3, "uses", ["rise", "base"]), "reference_mismatch"),
        (lambda r: r["obligation"].update(assumptions=list(PROOF_ASSUMPTIONS)[:-1]), "reference_mismatch"),
        (lambda r: r.update(status="failed"), "overstated"),
        (lambda r: r.update(conclusion=None), "overstated"),
        (lambda r: r.update(conclusion=r["conclusion"].replace(" (not human-reviewed)", "")), "overstated"),
        (lambda r: r.update(human_reviewed=True), "overstated"),
        (lambda r: r.update(evidence_type="human_reviewed_proof"), "overstated"),
        (lambda r: r.update(version="d2.13"), "overstated"),
        (lambda r: r["limitations"].pop(), "overstated"),
        (lambda r: r["bound"].update(status="proven"), "overstated"),
        (lambda r: r["bound"].update(human_reviewed=True), "overstated"),
        (lambda r: r["bound"]["symbolic_forms"].update(maximum="n^2"), "overstated"),
        (lambda r: r["bound"].update(applicable="comparison_bounds@d2.0"), "overstated"),
        (lambda r: r.update(claim_fingerprint="0" * 64), "reference_mismatch"),
        (lambda r: r.update(extra=1), "invalid_record"),
    ],
)
def test_tampered_proof_records_are_rejected(
    established: dict[str, Any], change: Callable[[dict[str, Any]], None], code: str
) -> None:
    claim = HypothesisClaim(**established["claim"])
    forged = _proof_change(change)(established["proof"])
    decision = audit_proof_record(forged, claim)
    assert decision["status"] == "rejected" and decision["code"] == code
    record = _reseal({**established, "proof": forged})
    assert audit_claim_check(record)["status"] == "rejected"


def test_proof_fingerprint_is_checked(established: dict[str, Any]) -> None:
    claim = HypothesisClaim(**established["claim"])
    forged = {**established["proof"], "status": "failed"}
    assert audit_proof_record(forged, claim)["code"] == "fingerprint_mismatch"


def test_failed_proof_cannot_be_promoted(finite_only: dict[str, Any]) -> None:
    claim = HypothesisClaim(**finite_only["claim"])
    proof = copy.deepcopy(finite_only["proof"])
    for entry in proof["steps"]:
        entry.update(status="checked", reason="checked")
    proof.update(status="checked", conclusion=proof_checker.conclusion_statement(claim))
    proof = _reseal(proof)
    assert audit_proof_record(proof, claim)["status"] == "rejected"
    promoted = _reseal(
        {
            **finite_only,
            "proof": proof,
            "proof_audit": "matched",
            "outcome": "established_by_checked_derivation",
            "evidence_types": [*finite_only["evidence_types"], "checked_derivation"],
        }
    )
    assert audit_claim_check(promoted)["status"] == "rejected"


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(proof_audit="rejected"),
        lambda r: r.update(outcome="implied_by_derived_bound"),
        lambda r: r.update(established=True),
        lambda r: r.update(evidence_types=r["evidence_types"][:-1]),
        lambda r: r.update(evidence_types=["checked_derivation"]),
        lambda r: r.update(proof=None, proof_audit=None),
        lambda r: r["claim"].pop("proof"),
        lambda r: r["claim"]["proof"]["steps"][1].update(points=[1, 2]),
    ],
)
def test_tampered_claim_records_with_proofs_are_rejected(
    established: dict[str, Any], change: Callable[[dict[str, Any]], None]
) -> None:
    altered = copy.deepcopy(established)
    change(altered)
    assert audit_claim_check(_reseal(altered))["status"] == "rejected"


def test_a_proof_attached_to_another_claim_is_rejected(established: dict[str, Any]) -> None:
    other = HypothesisClaim(**_with_proof(_INDUCTION_STEPS, low=1, formula="n^2", relation="<=", high=None, key_repeat=2))
    assert audit_proof_record(established["proof"], other)["status"] == "rejected"
    no_proof = HypothesisClaim(**_claim())
    assert audit_proof_record(established["proof"], no_proof)["code"] == "invalid_claim"


def test_audit_does_not_call_the_production_proof_checker(
    established: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("audit called the production proof checker")

    for name in ("check_proof", "polynomial", "shift", "difference", "value_at", "render", "derive_proof", "_check_step"):
        monkeypatch.setattr(proof_checker, name, forbidden)
    claim = HypothesisClaim(**established["claim"])
    assert audit_proof_record(established["proof"], claim)["status"] == "matched"
    assert audit_claim_check(established)["status"] == "matched"
    source = inspect.getsource(independent_validation)
    assert "proof_checker" not in source and "sympy" not in inspect.getsource(independent_validation._proof_step_outcome)


def test_audit_bound_table_matches_the_hand_bounds() -> None:
    assert independent_validation._proof_forms_consistent() is True
    assert independent_validation._PROOF_BOUND_FORMS == proof_checker.SYMBOLIC_BOUNDS
