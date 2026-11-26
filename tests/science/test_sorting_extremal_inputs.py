"""D2.3: attainment of the per-size comparison bounds by explicit inputs.

These are software-contract tests and algorithm-analysis checks, not empirical
evidence; nothing is timed. Three kinds of support are kept apart:

- Construction with derivation (every n). Insertion sort: the element at position i
  with d larger predecessors makes d+1 comparisons if d < i and i if d = i. Sorted
  gives 1 each (n-1); reversed gives i each (n(n-1)/2). Merge sort: a merge of sorted
  distinct lists makes p+q-t comparisons, t = elements of the list holding the
  maximum that exceed the other list's maximum. Sorted gives t = q (L(n)); the
  interleaved input (odd ranks left, even ranks right at every node) splits each
  node's two largest values, so t = 1 (U(n)). The derivation is the coding
  assistant's and has not been reviewed by a person.
- Finite verification. Exhaustive enumeration of all n! inputs, n <= 8 only.
- Recounted witness. At a given n the witness is rebuilt and recounted by the audit.

Counts of extremal inputs, derived by choosing at each step independently and then
checked only by the finite enumeration (n <= 8):
    insertion minimum: 1 for n = 1, else 2 (element 1 may precede element 0 and still
        cost 1, because it reaches the front); insertion maximum: 2**(n-1).
    merge minimum: M(s) = (2 if p == q else 1) * M(p) * M(q);
    merge maximum: W(s) = 2 * C(s-2, p-1) * W(p) * W(q), p = s // 2, q = s - p, M(1) = W(1) = 1.

Hand traces:
    interleaved n=5 [3, 1, 2, 4, 0]: [3,1] 1; [2] with [4,0]->[0,4] (1) costs 2, so 3;
        [1,3] with [0,2,4]: 1-0, 1-2, 3-2, 3-4 = 4. Total 8 = U(5).
    interleaved n=8 [7, 3, 5, 1, 6, 2, 4, 0]: every merge costs s-1: 4*1 + 2*3 + 7 = 17 = U(8).
    reversed n=8 under merge sort: 12 = L(8), not U(8) = 17.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest

import science.physics_workflow as workflow
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from science.independent_validation import (
    MAX_EXHAUSTIVE_SIZE,
    audit_bound_row,
    canonical_fingerprint,
    exhaustive_comparison_extremes,
    hand_comparison_bounds,
    hand_insertion_comparisons,
    hand_merge_comparisons,
    hand_merge_interleaved,
    hand_witness,
)
from science.sorting_comparisons import (
    EXTREMAL_WITNESSES,
    comparison_bounds,
    count_sorting_comparisons,
    extremal_input,
    merge_interleaved_input,
    merge_sort_counts,
)
from test_sorting_comparisons import _RUN, _computation_plan, _graph_service, _outputs, _run, _sweep
from test_sorting_reversed_runs import _runs_evaluate, _runs_hypothesis, _runs_plan

_OUTPUTS = ("insertion_sort_comparisons", "merge_sort_comparisons")


def _rows(n: int, m: int = 0, r: int | None = None) -> dict[str, dict[str, Any]]:
    request: dict[str, Any] = {"request_id": "sim-d2300001", "input_size": n, "reversed_prefix": m}
    if r is not None:
        request["run_length"] = r
    record = count_sorting_comparisons(request).model_dump(mode="json")
    return {row["output"]: row for row in workflow._derived_conclusions(record) if row["kind"] == "per_size_bounds"}


def _merge_minimizers(s: int) -> int:
    if s <= 1:
        return 1
    p = s // 2
    return (2 if p == s - p else 1) * _merge_minimizers(p) * _merge_minimizers(s - p)


def _merge_maximizers(s: int) -> int:
    if s <= 1:
        return 1
    p = s // 2
    return 2 * math.comb(s - 2, p - 1) * _merge_maximizers(p) * _merge_maximizers(s - p)


                                                                                


def test_witnesses_match_hand_traced_small_cases() -> None:
    assert hand_merge_interleaved(5) == merge_interleaved_input(5) == [3, 1, 2, 4, 0]
    assert hand_merge_interleaved(8) == merge_interleaved_input(8) == [7, 3, 5, 1, 6, 2, 4, 0]
    assert hand_merge_comparisons([3, 1, 2, 4, 0]) == 8 and hand_merge_comparisons([7, 3, 5, 1, 6, 2, 4, 0]) == 17
    assert merge_sort_counts([7, 3, 5, 1, 6, 2, 4, 0])[1] == 17
    assert hand_witness("reversed", 5) == extremal_input("reversed", 5) == [4, 3, 2, 1, 0]
    assert hand_insertion_comparisons([4, 3, 2, 1, 0]) == 10
    assert hand_merge_interleaved(1) == [0] and hand_merge_interleaved(2) == [1, 0]
    assert hand_witness("quicksort_worst", 8) is None
    with pytest.raises(ValueError, match="unknown_construction"):
        extremal_input("quicksort_worst", 8)


@pytest.mark.parametrize("n", [*range(1, 129), 255, 256, 257, 511, 512])
def test_every_witness_is_a_permutation_attaining_its_bound(n: int) -> None:
    bounds = hand_comparison_bounds(n)
    for output, ends in EXTREMAL_WITNESSES.items():
        for end, name in ends.items():
            values = hand_witness(name, n)
            assert values == extremal_input(name, n) and sorted(values) == list(range(n))
            count = hand_insertion_comparisons(values) if output == _OUTPUTS[0] else hand_merge_comparisons(values)
            assert count == bounds[output][end] == comparison_bounds(n)[output][end]


@pytest.mark.parametrize(("n", "lower", "upper"), [(8, 12, 17), (16, 32, 49), (5, 5, 8)])
def test_the_insertion_worst_case_is_not_the_merge_worst_case(n: int, lower: int, upper: int) -> None:
    reversed_values = hand_witness("reversed", n)
    assert hand_merge_comparisons(reversed_values) < upper
    assert comparison_bounds(n)["merge_sort_comparisons"] == {"minimum": lower, "maximum": upper}
    assert hand_insertion_comparisons(hand_merge_interleaved(n)) < n * (n - 1) // 2


                                                                                      


@pytest.mark.parametrize("n", range(1, MAX_EXHAUSTIVE_SIZE + 1))
def test_exhaustive_enumeration_agrees_with_bounds_and_derived_counts(n: int) -> None:
    """Finite verification over all n! inputs for this n only."""
    result = exhaustive_comparison_extremes(n)
    assert result["status"] == "verified" and result["inputs_checked"] == math.factorial(n)
    bounds = comparison_bounds(n)
    for output in _OUTPUTS:
        row = result[output]
        assert row["method"] == "exhaustive_enumeration" and row["limit"] == 8
        assert (row["minimum"], row["maximum"]) == (bounds[output]["minimum"], bounds[output]["maximum"])
    assert result["insertion_sort_comparisons"]["minimum_inputs"] == (1 if n == 1 else 2)
    assert result["insertion_sort_comparisons"]["maximum_inputs"] == 2 ** (n - 1)
    assert result["merge_sort_comparisons"]["minimum_inputs"] == _merge_minimizers(n)
    assert result["merge_sort_comparisons"]["maximum_inputs"] == _merge_maximizers(n)


@pytest.mark.parametrize(
    ("n", "code"), [(0, "invalid_range"), (-1, "invalid_range"), (8.0, "invalid_range"), (True, "invalid_range"), ("8", "invalid_range"), (9, "limit_exceeded"), (512, "limit_exceeded")]
)
def test_exhaustive_verifier_refuses_sizes_outside_its_limit(n: Any, code: str) -> None:
    assert exhaustive_comparison_extremes(n) == {"status": "refused", "code": code}


def test_exhaustive_results_are_copies() -> None:
    first = exhaustive_comparison_extremes(4)
    first["merge_sort_comparisons"]["maximum"] = 99
    assert exhaustive_comparison_extremes(4)["merge_sort_comparisons"]["maximum"] == 5


                                                                                              


def test_rows_report_attainment_observed_gaps_and_finite_checks() -> None:
    rows = _rows(8, 8, 3)
    merge = rows["merge_sort_comparisons"]
    assert (merge["minimum"], merge["maximum"], merge["observed"]) == (12, 17, 15)
    assert merge["observed_attains_minimum"] is False and merge["observed_attains_maximum"] is False
    assert merge["attainment"]["maximum"] == {
        "witness": "merge_interleaved",
        "witness_fingerprint": canonical_fingerprint([7, 3, 5, 1, 6, 2, 4, 0]),
        "witness_comparisons": 17,
        "equals_bound": True,
    }
    assert merge["attainment"]["minimum"]["witness"] == "sorted" and merge["attainment"]["minimum"]["equals_bound"] is True
    assert merge["finite_verification"]["status"] == "verified" and merge["finite_verification"]["maximum_inputs"] == 10240
    assert "not been reviewed by a person" in merge["attainment_status"] and "n <= 8 only" in merge["attainment_status"]
    assert "t = 1 at every merge" in merge["derivation"]
    insertion = rows["insertion_sort_comparisons"]
    assert (insertion["observed"], insertion["attainment"]["maximum"]["witness"]) == (12, "reversed")
    assert all(row["independent_check"] == "matched" for row in rows.values())

    reversed_rows = _rows(8, 8)
    assert reversed_rows["insertion_sort_comparisons"]["observed_attains_maximum"] is True
    assert reversed_rows["merge_sort_comparisons"]["observed_attains_minimum"] is True
    assert reversed_rows["merge_sort_comparisons"]["observed_attains_maximum"] is False

    large = _rows(16, 10)["merge_sort_comparisons"]
    assert large["finite_verification"] == {"method": "exhaustive_enumeration", "status": "not_run", "limit": 8}
    assert large["independent_check"] == "matched" and large["attainment"]["maximum"]["witness_comparisons"] == 49


def _edited(edit, n: int = 8, output: str = "merge_sort_comparisons") -> dict[str, Any]:
    row = copy.deepcopy(_rows(n, n, 3)[output])
    row.pop("independent_check")
    edit(row)
    return row


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda r: r["attainment"]["maximum"].update(witness="reversed"), "unsupported"),
        (lambda r: r["attainment"]["maximum"].update(witness_fingerprint=canonical_fingerprint(list(range(8)))), "reference_mismatch"),
        (lambda r: r["attainment"]["maximum"].update(witness_comparisons=16), "reference_mismatch"),
        (lambda r: r["attainment"]["maximum"].update(witness_comparisons=17.0), "reference_mismatch"),
        (lambda r: r["attainment"]["maximum"].update(equals_bound=False), "overstated"),
        (lambda r: r["attainment"].pop("minimum"), "unsupported"),
        (lambda r: r.update(maximum=16), "reference_mismatch"),
        (lambda r: r.update(observed_attains_maximum=True), "inconsistent_metadata"),
        (lambda r: r.update(observed=True), "missing_metric"),
        (lambda r: r["finite_verification"].update(maximum_inputs=10241), "reference_mismatch"),
        (lambda r: r["finite_verification"].update(minimum=12.0), "reference_mismatch"),
        (lambda r: r.update(output="quicksort_comparisons"), "unsupported"),
        (lambda r: r.update(input_size=8.0), "invalid_range"),
    ],
)
def test_bound_row_audit_rejects_tampered_construction_claims(edit, code: str) -> None:
    assert audit_bound_row(_edited(edit))["code"] == code


def test_finite_verification_claimed_beyond_the_limit_is_overstated() -> None:
    row = copy.deepcopy(_rows(16, 10)["merge_sort_comparisons"])
    row["finite_verification"] = {**exhaustive_comparison_extremes(8)["merge_sort_comparisons"]}
    assert audit_bound_row(row)["code"] == "overstated"
    assert audit_bound_row(_edited(lambda r: r.update(finite_verification={"method": "exhaustive_enumeration", "status": "not_run", "limit": 8})))["code"] == "reference_mismatch"


def test_bound_row_audit_does_not_call_the_production_code(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = _rows(8, 8, 3)
    for name in ("extremal_input", "merge_interleaved_input", "insertion_sort_counts", "merge_sort_counts", "comparison_bounds"):
        monkeypatch.setattr(f"science.sorting_comparisons.{name}", lambda *args: pytest.fail("called"))
    for row in rows.values():
        clean = {key: value for key, value in row.items() if key != "independent_check"}
        assert audit_bound_row(clean)["status"] == "matched"


def test_a_wrong_production_witness_is_caught_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workflow, "extremal_input", lambda name, n: list(range(n)))
    rows = _rows(8, 8, 3)
    assert rows["merge_sort_comparisons"]["attainment"]["maximum"]["equals_bound"] is False
    assert rows["merge_sort_comparisons"]["independent_check"] == "rejected"
    assert rows["insertion_sort_comparisons"]["independent_check"] == "rejected"


                                                                                      


def test_baseline_and_run_length_sweep_are_placed_against_the_bounds() -> None:
    result = _runs_evaluate(sensitivity=_sweep("run_length", 1, 9))
    assert result.status == "completed", result.errors
    bounds = comparison_bounds(8)
    rows = {row.metric: row for row in result.comparisons}
                                                                                            
    assert rows["insertion_sort_comparisons"].baseline_value == bounds["insertion_sort_comparisons"]["maximum"]
    assert rows["merge_sort_comparisons"].baseline_value == bounds["merge_sort_comparisons"]["minimum"]
    points = result.sensitivity["samples"]
    for point in points:
        for output in _OUTPUTS:
            assert bounds[output]["minimum"] <= point[output] <= bounds[output]["maximum"]
    assert [point["merge_sort_comparisons"] == 17 for point in points] == [False, False, False]
    assert points[0]["insertion_sort_comparisons"] == bounds["insertion_sort_comparisons"]["minimum"]


# ---------------------------------------------------------------- graph, report, compatibility


def test_report_carries_audited_attainment_and_reproduces(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _graph_service()
    result, _ = _run(monkeypatch, _outputs(_runs_hypothesis(), _runs_plan()), persistence=service, run_id=_RUN)
    artifacts = service.repository.list_artifacts(_RUN)
    rows = {row["result_id"]: row for row in artifacts["computations"]}
    assert len(rows) == 2 and rows[result["computation_result"]["result_id"]]["payload"] == result["computation_result"]
    manifest = service.repository.get_manifest(_RUN)
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )
    report = result["research_report"]
    assert report["results"]["computation"]["counts"] == rows[report["results"]["computation"]["result_id"]]["payload"]["counts"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    assert report["evidence_classes"]["empirical_evidence"] == "none"
    assert "attaining constructions" in report["evidence_classes"]["derived_conclusions"]
    rows = [row for row in report["derived_conclusions"] if row["kind"] == "per_size_bounds"]
    assert {row["output"] for row in rows} == set(_OUTPUTS)
    for row in rows:
        assert row["independent_check"] == "matched" and row["finite_verification"]["status"] == "verified"
        assert all(claim["equals_bound"] is True for claim in (row["attainment"]["minimum"], row["attainment"]["maximum"]))
        assert audit_bound_row({key: value for key, value in row.items() if key != "independent_check"})["status"] == "matched"
    assert report["hypothesis_established"] is False
    again, _ = _run(monkeypatch, _outputs(_runs_hypothesis(), _runs_plan()))
    assert again["research_report"]["report_fingerprint"] == report["report_fingerprint"]


def test_d21_report_at_n16_states_that_no_exhaustive_check_ran(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    rows = [row for row in result["research_report"]["derived_conclusions"] if row["kind"] == "per_size_bounds"]
    assert [row["finite_verification"]["status"] for row in rows] == ["not_run", "not_run"]
    assert all(row["independent_check"] == "matched" for row in rows)


def test_existing_requests_and_records_are_unchanged() -> None:
    old = count_sorting_comparisons({"request_id": "sim-d2300001", "input_size": 16, "reversed_prefix": 10}).model_dump(mode="json")
    runs = count_sorting_comparisons(
        {"request_id": "sim-d2300001", "input_size": 8, "reversed_prefix": 8, "run_length": 3}
    ).model_dump(mode="json")
    assert old["provenance"]["simulator_version"] == runs["provenance"]["simulator_version"] == "d2.1"
    assert sorted(old["inputs"]) == ["input_family", "input_size", "reversed_prefix"]
    assert old["counts"]["merge_sort_comparisons"] == 34 and runs["counts"]["merge_sort_comparisons"] == 15
    refused = count_sorting_comparisons(
        {"request_id": "sim-d2300001", "input_size": 8, "reversed_prefix": 0, "input_family": "merge_interleaved"}
    )
    assert refused.status == "failed" and [error["code"] for error in refused.errors] == ["unsupported_model"]
