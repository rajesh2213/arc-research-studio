"""D2.7: the repeated-keys input family, run by all three sorting operations with their own tie rules.

Family (n, m, r optional, g): the reversed-prefix input of 0..n-1 (reversed in runs
of r positions when r is given) with each value v replaced by the key v // g. Each
key occurs g times, the largest possibly fewer; g = 1 is the distinct input and
g >= n makes every key equal. Requests without g are the distinct D2.1/D2.2 families.

Tie rules, unchanged: insertion sort stops at a[j] > key false (stable), merge sort
takes the left head on left <= right (stable), heap sort keeps the left child and
stops at the parent on a tie.

Hand examples, worked comparison by comparison:

    n=4 g>=4  [0,0,0,0]: insertion 3 (0 shifts), merge 1+1+2 = 4, heap build 1+2 = 3,
              extraction 2+1 = 3, total 6 (every sift stops at its first test).
    n=6 m=6 r=2 g=2  [1,0,3,2,5,4] -> [0,0,1,1,2,2], sorted: insertion 5, merge 2+2+3 = 7 = L(6).
    n=8 m=8 g=2  [3,3,2,2,1,1,0,0], non-increasing: insertion 1+2+...+7 = 28 (24 shifts);
              merge 4+4+4 = 12.
    n=8 m=8 r=3 g=2  [2,1,0,5,4,3,7,6] -> [1,0,0,2,2,1,3,3]: insertion 1+2+1+1+3+1+1 = 10
              (4 shifts); merge 5+4+5 = 14; heap build 1+2+3+5 = 11, extraction
              4+4+4+3+2+1 = 18, total 29, the shape maximum for n = 8.
    The same arrangement with g = 1 (distinct) gives insertion 12, merge 15, heap 27.

Bounds over every arrangement of a multiset with multiplicities c_1..c_k: insertion
[n-1, n(n-1)/2 - sum C(c_j - 1, 2)], both attained; merge [L(n), U(n)] with L attained
and U's attainment depending on the multiset; heap within its D2.8 key-dependent bounds
(tests/science/test_heap_key_bounds.py), the d2.6 refinements not applied. The derivations are the coding assistant's and have not
been reviewed by a person. Enumeration below covers small n only and is not a proof.
These are software-contract checks, not runtime measurements or empirical evidence.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

import pytest

from agents.research_schemas import Hypothesis, HypothesisVariables
from persistence.manifest import request_fingerprint
from persistence.reproduction import (
    ARTIFACT_INTEGRITY_FAILURE,
    REPRODUCED_COMPARISON,
    UNSUPPORTED_REPRODUCTION,
    verify_cross_algorithm_reproduction,
)
from persistence.service import ResearchPersistenceService, _with_operation
from science.evaluation import evaluate_experiment
from science.experiment_specification import generate_experiment_specification
from science.experiment_templates import get_template
from science.heap_sort_comparisons import (
    HEAP_ASSUMPTIONS,
    HEAP_REPEATED_KEYS_ASSUMPTIONS,
    count_heap_sort_comparisons,
    heap_comparison_bounds,
    heap_shape_bounds,
    heap_sort_counts,
)
from science.independent_validation import (
    _audit_heap_sort_run,
    _audit_sorting_run,
    audit_cross_algorithm,
    audit_duplicate_bound_row,
    audit_evaluation_record,
    audit_heap_sort_record,
    audit_sorting_record,
    canonical_fingerprint,
    hand_duplicate_bounds,
    hand_family_values,
    hand_heap_sort_counts,
    hand_insertion_comparisons,
    hand_merge_comparisons,
)
from science.physics_workflow import _derived_conclusions
from science.sorting_comparisons import (
    MODEL_ASSUMPTIONS,
    REPEATED_KEYS_ASSUMPTIONS,
    RUNS_ASSUMPTIONS,
    comparison_bounds,
    count_sorting_comparisons,
    duplicate_key_bounds,
    family_input,
    insertion_sort_counts,
    merge_sort_counts,
)
from test_constant_jerk_integration import _state
from test_cross_algorithm_reproduction import _forged, _row, _stored
from test_heap_sort_comparisons import _HEAP
from test_sorting_comparisons import (
    _METRICS,
    _OPERATION,
    _REFERENCE,
    _RUN,
    _computation_plan,
    _graph_service,
    _outputs,
    _repository,
    _run,
    _settings,
    _sweep,
)

_MATCHED = {"status": "matched", "code": None, "observed_error": 0.0}


def _request(n: int, m: int, r: int | None = None, g: int | None = None, request_id: str = "sim-d2700001") -> dict[str, Any]:
    request: dict[str, Any] = {"request_id": request_id, "input_size": n, "reversed_prefix": m}
    if r is not None:
        request["run_length"] = r
    if g is not None:
        request["key_repeat"] = g
    return request


def _sorting(n: int, m: int, r: int | None = None, g: int | None = None) -> dict[str, Any]:
    result = count_sorting_comparisons(_request(n, m, r, g))
    assert result.status == "completed", result.errors
    return result.model_dump(mode="json")


def _heap(n: int, m: int, r: int | None = None, g: int | None = None) -> dict[str, Any]:
    result = count_heap_sort_comparisons(_request(n, m, r, g))
    assert result.status == "completed", result.errors
    return result.model_dump(mode="json")


def _counts(n: int, m: int, r: int | None = None, g: int | None = None) -> tuple[int, int, int, int]:
    sorting, heap = _sorting(n, m, r, g)["counts"], _heap(n, m, r, g)["counts"]
    return (
        sorting["insertion_sort_comparisons"],
        sorting["insertion_sort_shifts"],
        sorting["merge_sort_comparisons"],
        heap["heap_sort_comparisons"],
    )


                                                                                                       


def test_keys_are_reconstructed_from_the_stated_parameters_only() -> None:
    assert family_input(8, 8, 3, 2) == [1, 0, 0, 2, 2, 1, 3, 3]
    assert family_input(8, 8, None, 2) == [3, 3, 2, 2, 1, 1, 0, 0]
    assert family_input(6, 6, 2, 2) == [0, 0, 1, 1, 2, 2]
    assert family_input(4, 4, None, 7) == [0, 0, 0, 0]
    assert family_input(5, 0, None, 2) == [0, 0, 1, 1, 2]
    assert family_input(8, 8, 3, 1) == family_input(8, 8, 3) == [2, 1, 0, 5, 4, 3, 7, 6]
    for n, m, r, g in itertools.product(range(1, 9), range(0, 9), [None, 1, 2, 3, 8], [None, 1, 2, 3, 8, 9]):
        if m <= n:
            assert family_input(n, m, r, g) == hand_family_values(n, m, r, g)


def test_record_echoes_every_parameter_and_states_the_tie_rules() -> None:
    record = _sorting(8, 8, 3, 2)
    assert record["inputs"] == {
        "input_size": {"value": 8.0, "unit": "1"},
        "reversed_prefix": {"value": 8.0, "unit": "1"},
        "run_length": {"value": 3.0, "unit": "1"},
        "key_repeat": {"value": 2.0, "unit": "1"},
        "input_family": "repeated_keys",
    }
    assert set(_sorting(8, 8, None, 2)["inputs"]) == {"input_size", "reversed_prefix", "key_repeat", "input_family"}
    assert record["assumptions"] == list(REPEATED_KEYS_ASSUMPTIONS)
    assert "left head" in REPEATED_KEYS_ASSUMPTIONS[2] and "distinct integers" not in REPEATED_KEYS_ASSUMPTIONS[1]
    assert _heap(8, 8, 3, 2)["assumptions"] == list(HEAP_REPEATED_KEYS_ASSUMPTIONS)
    assert "left child" in HEAP_REPEATED_KEYS_ASSUMPTIONS[2]
    assert record["consistency"] == {"within_tolerance": True, "check": "both_outputs_equal_the_sorted_input"}
    assert record["measures_runtime"] is False and record["experiment_execution_budget"] == 0


def test_request_fingerprints_separate_every_parameter_and_the_legacy_family() -> None:
    def fingerprint(operation: Any, **change: Any) -> str | None:
        inputs = {"n": 8, "m": 8, "r": 3, "g": 2, **change}
        result = operation(_request(inputs["n"], inputs["m"], inputs["r"], inputs["g"], "sim-d2700009"))
        return request_fingerprint(_with_operation(result.model_dump(mode="json")))

    base = fingerprint(count_sorting_comparisons)
    assert base == fingerprint(count_sorting_comparisons) and base is not None
    variants = {
        fingerprint(count_sorting_comparisons, g=3),
        fingerprint(count_sorting_comparisons, g=1),
        fingerprint(count_sorting_comparisons, g=None),
        fingerprint(count_sorting_comparisons, r=None),
        fingerprint(count_sorting_comparisons, m=7),
        fingerprint(count_heap_sort_comparisons),
    }
    assert len(variants) == 6 and base not in variants


def test_distinct_and_legacy_requests_are_unchanged() -> None:
    legacy, runs = _sorting(16, 10), _sorting(16, 10, 4)
    assert legacy["inputs"]["input_family"] == "reversed_prefix" and "key_repeat" not in legacy["inputs"]
    assert legacy["assumptions"] == list(MODEL_ASSUMPTIONS) and runs["assumptions"] == list(RUNS_ASSUMPTIONS)
    assert _heap(16, 10, 4)["assumptions"] == list(HEAP_ASSUMPTIONS)
    assert _counts(8, 8, 3) == _counts(8, 8, 3, 1) == (12, 7, 15, 27)
    for n, m, r in [(8, 8, None), (16, 10, 4), (5, 3, 2)]:
        assert _counts(n, m, r) == _counts(n, m, r, 1)
        assert audit_sorting_record(_sorting(n, m, r)) == audit_heap_sort_record(_heap(n, m, r)) == _MATCHED


                                                                                                              


@pytest.mark.parametrize(
    ("n", "m", "r", "g", "expected"),
    [
        (4, 4, None, 7, (3, 0, 4, 6)),
        (4, 4, None, 4, (3, 0, 4, 6)),
        (6, 6, 2, 2, (5, 0, 7, 15)),
        (8, 8, None, 2, (28, 24, 12, 23)),
        (8, 8, 3, 2, (10, 4, 14, 29)),
        (8, 8, 3, 1, (12, 7, 15, 27)),
    ],
)
def test_hand_examples(n: int, m: int, r: int | None, g: int, expected: tuple[int, int, int, int]) -> None:
    assert _counts(n, m, r, g) == expected
    assert audit_sorting_record(_sorting(n, m, r, g)) == audit_heap_sort_record(_heap(n, m, r, g)) == _MATCHED


def test_heap_phases_of_the_worked_example() -> None:
    counts = _heap(8, 8, 3, 2)["counts"]
    assert (counts["heap_build_comparisons"], counts["heap_extraction_comparisons"]) == (11, 18)
    assert hand_heap_sort_counts([0, 0, 0, 0]) == {"heap_build_comparisons": 3, "heap_extraction_comparisons": 3, "heap_sort_comparisons": 6}


def test_tie_rules_of_the_hand_counters_follow_the_implementations() -> None:
                                                                                                  
    assert merge_sort_counts([0, 1, 0, 1]) == ([0, 0, 1, 1], 5) and hand_merge_comparisons([0, 1, 0, 1]) == 5
                                                                                   
    assert heap_sort_counts([0, 0, 0, 0]) == ([0, 0, 0, 0], 3, 3)
    assert insertion_sort_counts([1, 1, 0]) == ([0, 1, 1], 3, 2) and hand_insertion_comparisons([1, 1, 0]) == 3


@pytest.mark.timeout(300)
def test_every_small_family_member_sorts_and_matches_the_independent_audit() -> None:
    for n in range(1, 9):
        for m, r, g in itertools.product(range(0, n + 1), [None, 1, 2, 3, n], [1, 2, 3, n, n + 1]):
            sorting, heap = _sorting(n, m, r, g), _heap(n, m, r, g)
            assert sorting["consistency"]["within_tolerance"] is True and heap["consistency"]["within_tolerance"] is True
            assert audit_sorting_record(sorting) == audit_heap_sort_record(heap) == _MATCHED


def test_hand_counters_equal_the_implementations_on_every_small_multiset_arrangement() -> None:
    for n in range(1, 7):
        for counts in _compositions(n):
            for values in set(itertools.permutations(_multiset(counts))):
                values = list(values)
                assert hand_insertion_comparisons(values) == insertion_sort_counts(values)[1]
                assert hand_merge_comparisons(values) == merge_sort_counts(values)[1]
                recount = hand_heap_sort_counts(values)
                assert recount is not None and recount["heap_sort_comparisons"] == sum(heap_sort_counts(values)[1:])


def test_all_equal_keys_cost_the_least_each_algorithm_can_make() -> None:
    for n in (2, 5, 8, 33, 512):
        insertion, shifts, merge, heap = _counts(n, n, None, n)
        assert (insertion, shifts) == (n - 1, 0)
        assert merge == comparison_bounds(n)["merge_sort_comparisons"]["minimum"]
        assert heap == heap_shape_bounds(n)["minimum"]
    assert _counts(16, 16, None, 16)[3] < heap_comparison_bounds(16)["minimum"]


                                                                                                


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"key_repeat": 0}, "invalid_key_repeat"),
        ({"key_repeat": -2}, "invalid_key_repeat"),
        ({"key_repeat": 513}, "limit_exceeded"),
        ({"key_repeat": True}, "malformed"),
        ({"key_repeat": 2.5}, "malformed"),
        ({"key_repeat": 2.0}, "malformed"),
        ({"key_repeat": "2"}, "malformed"),
        ({"input_family": "repeated_keys"}, "unsupported_model"),
        ({"key_repeat": 2, "input_family": "reversed_prefix"}, "unsupported_model"),
        ({"key_repeat": 2, "run_length": 3, "input_family": "reversed_runs"}, "unsupported_model"),
        ({"key_repeat": 2, "input_family": "random_keys"}, "unsupported_model"),
        ({"key_repeat": 2, "duplicates": 3}, "unsupported_model"),
        ({"key_repeat": 2, "distribution": "zipf"}, "unsupported_model"),
        ({"key_repeat": 2, "values": [1, 1, 0]}, "unsupported_model"),
        ({"key_repeat": 2, "seed": 7}, "unsupported_model"),
        ({"key_repeat": 2, "key_values": [0, 0, 1]}, "unsupported_parameter"),
        ({"key_repeat": 2, "duplicate_fraction": 0.5}, "unsupported_parameter"),
        ({"key_repeat": 2, "input_size": 513}, "limit_exceeded"),
        ({"key_repeat": 2, "reversed_prefix": 9}, "invalid_prefix"),
    ],
)
@pytest.mark.parametrize("operation", [count_sorting_comparisons, count_heap_sort_comparisons])
def test_invalid_or_unsupported_duplicate_requests_are_refused_without_counts(operation: Any, change: dict[str, Any], code: str) -> None:
    result = operation({"request_id": "sim-d2700002", "input_size": 8, "reversed_prefix": 8, **change})
    assert result.status == "failed" and result.executed is False and result.counts is None
    assert [error["code"] for error in result.errors] == [code]


                                                                                              


def test_record_audits_do_not_call_the_operations(monkeypatch: pytest.MonkeyPatch) -> None:
    sorting, heap = _sorting(16, 13, 4, 3), _heap(16, 13, 4, 3)
    for target in (
        "science.sorting_comparisons.family_input",
        "science.sorting_comparisons.request_inputs",
        "science.sorting_comparisons.insertion_sort_counts",
        "science.sorting_comparisons.merge_sort_counts",
        "science.heap_sort_comparisons.heap_sort_counts",
        "science.heap_sort_comparisons.request_inputs",
    ):
        monkeypatch.setattr(target, lambda *args: pytest.fail("called"))
    assert audit_sorting_record(sorting) == audit_heap_sort_record(heap) == _MATCHED


def _drop_key_repeat(record: dict[str, Any]) -> None:
    del record["inputs"]["key_repeat"]


def _relabel_legacy(record: dict[str, Any]) -> None:
    record["inputs"]["input_family"] = "reversed_runs"
    del record["inputs"]["key_repeat"]


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda p: p["inputs"]["key_repeat"].update(value=3), "reference_mismatch"),
        (lambda p: p["inputs"]["key_repeat"].update(value=0), "missing_inputs"),
        (lambda p: p["inputs"]["key_repeat"].update(unit="items"), "missing_inputs"),
        (_drop_key_repeat, "missing_inputs"),
        (lambda p: p["inputs"].update(input_family="reversed_prefix"), "missing_inputs"),
        (_relabel_legacy, "inconsistent_metadata"),
        (lambda p: p.update(assumptions=list(RUNS_ASSUMPTIONS)), "inconsistent_metadata"),
        (lambda p: p["provenance"].update(merge_sort="top-down, ties take the right head"), "inconsistent_metadata"),
        (lambda p: p["counts"].update(merge_sort_comparisons=15), "reference_mismatch"),
        (lambda p: p["counts"].update(insertion_sort_shifts=5), "reference_mismatch"),
    ],
)
def test_tampered_duplicate_sorting_records_are_rejected(edit: Any, code: str) -> None:
    record = copy.deepcopy(_sorting(8, 8, 3, 2))
    edit(record)
    assert audit_sorting_record(record)["code"] == code


def test_tampered_duplicate_heap_records_are_rejected() -> None:
    record = copy.deepcopy(_heap(8, 8, 3, 2))
    record["counts"].update(heap_extraction_comparisons=17, heap_sort_comparisons=28)
    assert audit_heap_sort_record(record)["code"] == "reference_mismatch"
    record = copy.deepcopy(_heap(8, 8, 3, 2))
    record["assumptions"] = list(HEAP_ASSUMPTIONS)
    assert audit_heap_sort_record(record)["code"] == "inconsistent_metadata"
    legacy = copy.deepcopy(_heap(8, 8, 3))
    legacy["inputs"]["input_family"] = "repeated_keys"
    assert audit_heap_sort_record(legacy)["code"] == "missing_inputs"


                                                                                            


def _compositions(n: int) -> list[list[int]]:
    """Every list of positive multiplicities summing to n (key order matters for the multiset's keys only)."""
    if n == 0:
        return [[]]
    return [[first, *rest] for first in range(1, n + 1) for rest in _compositions(n - first)]


def _multiset(counts: list[int]) -> list[int]:
    return [key for key, count in enumerate(counts) for _ in range(count)]


def test_duplicate_bounds_hand_values() -> None:
    assert duplicate_key_bounds([2, 2, 2, 2]) == {
        "insertion_sort_comparisons": {"minimum": 7, "maximum": 28},
        "merge_sort_comparisons": {"minimum": 12, "maximum": 17},
    }
                                                          
    assert duplicate_key_bounds([3, 3, 2])["insertion_sort_comparisons"] == {"minimum": 7, "maximum": 26}
    for n in (1, 2, 7, 512):
        assert duplicate_key_bounds([n])["insertion_sort_comparisons"] == {"minimum": max(n - 1, 0), "maximum": max(n - 1, 0)}
    for counts in ([2, 2, 2, 2], [3, 3, 2], [1, 4, 1], [8]):
        assert hand_duplicate_bounds("insertion_sort_comparisons", counts) == duplicate_key_bounds(counts)["insertion_sort_comparisons"]


def test_duplicate_bounds_hold_on_every_arrangement_of_small_multisets() -> None:
    """Finite check for n <= 6: insertion bounds are the exact extremes, merge stays in [L, U] with L reached,
    heap stays within its shape bounds. This checks the derivations; it does not prove them for larger n."""
    for n in range(1, 7):
        shape = heap_shape_bounds(n)
        for counts in _compositions(n):
            bounds = duplicate_key_bounds(counts)
            arrangements = [list(values) for values in set(itertools.permutations(_multiset(counts)))]
            insertion = [insertion_sort_counts(values)[1] for values in arrangements]
            merge = [merge_sort_counts(values)[1] for values in arrangements]
            heap = [sum(heap_sort_counts(values)[1:]) for values in arrangements]
            assert (min(insertion), max(insertion)) == tuple(bounds["insertion_sort_comparisons"].values())
            assert min(merge) == bounds["merge_sort_comparisons"]["minimum"]
            assert max(merge) <= bounds["merge_sort_comparisons"]["maximum"]
            assert shape["minimum"] <= min(heap) and max(heap) <= shape["maximum"]


def test_d2_6_heap_bounds_do_not_hold_for_duplicate_keys() -> None:
                                                                                                                   
    for n in (7, 8, 16):
        assert _counts(n, n, None, n)[3] == heap_shape_bounds(n)["minimum"] < heap_comparison_bounds(n)["minimum"]


def _rows(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["output"]: row for row in _derived_conclusions(record) if row["kind"] == "duplicate_key_bounds"}


def test_duplicate_rows_replace_distinct_rows_only_when_keys_repeat() -> None:
    distinct = _derived_conclusions(_sorting(8, 8, 3, 1))
    assert {row["kind"] for row in distinct} == {"per_size_bounds", "scope"}
    rows = _derived_conclusions(_sorting(8, 8, 3, 2))
    assert [row["kind"] for row in rows] == ["duplicate_key_bounds", "duplicate_key_bounds", "scope"]
    assert [row["kind"] for row in _derived_conclusions(_heap(8, 8, 3, 2))] == ["duplicate_key_bounds", "scope"]


def test_sorting_rows_for_the_worked_example() -> None:
    rows = _rows(_sorting(8, 8, 3, 2))
    insertion, merge = rows["insertion_sort_comparisons"], rows["merge_sort_comparisons"]
    assert insertion["key_counts"] == [2, 2, 2, 2] and insertion["multiset_fingerprint"] == canonical_fingerprint([0, 0, 1, 1, 2, 2, 3, 3])
    assert (insertion["minimum"], insertion["maximum"], insertion["observed"]) == (7, 28, 10)
    assert insertion["attainment"]["minimum"]["witness"] == "sorted" and insertion["attainment"]["maximum"]["witness"] == "non_increasing"
    assert insertion["attainment_status"] == {"minimum": "attained", "maximum": "attained"}
    assert (merge["minimum"], merge["maximum"], merge["observed"]) == (12, 17, 14)
    assert merge["attainment"]["maximum"]["witness"] == "merge_interleaved"
    assert merge["attainment"]["maximum"]["values"] == [3, 1, 2, 0, 3, 1, 2, 0]
    for row in rows.values():
        assert row["distinct_key_bounds_applied"] is False and row["independent_check"] == "matched"
        assert row["finite_verification"]["status"] == "verified" and row["finite_bound_attainment"] == {"minimum": True, "maximum": True}
        assert "not a proof" in row["scope"] and "not been reviewed" in row["scope"]


def test_heap_row_uses_key_dependent_bounds_with_certified_ends() -> None:
    row = _rows(_heap(8, 8, 3, 2))["heap_sort_comparisons"]
    assert row["shape_bounds"] == heap_shape_bounds(8) == {"minimum": 18, "maximum": 29}
                                                                             
    assert row["forced_steps"] == [3, 5, 7] and (row["minimum"], row["maximum"]) == (20, 29)
    assert row["observed"] == 29 and row["observed_attains_maximum"] is True
    assert row["attainment"]["minimum"]["witness"] == "exhaustive_extremiser"
    assert row["attainment"]["minimum"]["values"] == [3, 1, 0, 0, 3, 2, 2, 1]
    assert row["attainment"]["maximum"]["witness"] == "recorded_input"
    assert row["attainment"]["maximum"]["values"] == [1, 0, 0, 2, 2, 1, 3, 3]
    assert row["attainment_status"] == {"minimum": "attained", "maximum": "attained"}
    assert row["finite_verification"] == {
        "method": "exhaustive_multiset_arrangements", "status": "verified", "limit": 8, "minimum": 20, "maximum": 29
    }
    assert row["finite_bound_attainment"] == {"minimum": True, "maximum": True}
    assert "the d2.6 searched gap assumes distinct keys and is not applied" in row["derivation"]
    assert row["independent_check"] == "matched"


def test_rows_beyond_the_enumeration_limit_claim_no_finite_result() -> None:
    row = _rows(_heap(16, 16, 4, 2))["heap_sort_comparisons"]
    assert row["finite_verification"] == {"method": "exhaustive_multiset_arrangements", "status": "not_run", "limit": 8}
    assert row["finite_bound_attainment"] is None and row["independent_check"] == "matched"
    assert row["attainment_status"] == {"minimum": "not_established", "maximum": "not_established"}
    merge = _rows(_sorting(9, 9, None, 9))["merge_sort_comparisons"]
    assert merge["attainment_status"] == {"minimum": "attained", "maximum": "not_established"}


def test_row_audit_does_not_call_the_operations_or_production_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    record, sorting = _heap(8, 8, 3, 2), _sorting(8, 8, 3, 2)
    row = _rows(record)["heap_sort_comparisons"]
    sorting_row = _rows(sorting)["merge_sort_comparisons"]
    for target in (
        "science.sorting_comparisons.family_input",
        "science.sorting_comparisons.duplicate_key_bounds",
        "science.sorting_comparisons.key_counts",
        "science.sorting_comparisons.insertion_sort_counts",
        "science.sorting_comparisons.merge_sort_counts",
        "science.heap_sort_comparisons.heap_sort_counts",
        "science.heap_sort_comparisons.heap_shape_bounds",
        "science.heap_sort_comparisons.heap_key_bounds",
        "science.heap_sort_comparisons.heap_forced_steps",
        "science.physics_workflow._duplicate_extremes",
        "science.physics_workflow._duplicate_extremisers",
        "science.physics_workflow._counter",
    ):
        monkeypatch.setattr(target, lambda *args: pytest.fail("called"))
    assert audit_duplicate_bound_row(row, record)["status"] == "matched"
    assert audit_duplicate_bound_row(sorting_row, sorting)["status"] == "matched"


def _set(path: tuple[Any, ...], value: Any):
    def edit(row: dict[str, Any]) -> None:
        target = row
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_set(("maximum",), 28), "reference_mismatch"),
        (_set(("minimum",), 21), "reference_mismatch"),
        (_set(("key_counts",), [2, 2, 2, 1]), "malformed"),
        (_set(("key_counts",), [1, 1, 1, 1, 1, 1, 1, 1]), "inconsistent_metadata"),
        (_set(("key_counts",), [3, 1, 2, 2]), "reference_mismatch"),
        (_set(("multiset_fingerprint",), "0" * 64), "reference_mismatch"),
        (_set(("distinct_key_bounds_applied",), True), "overstated"),
        (_set(("observed_attains_maximum",), False), "inconsistent_metadata"),
        (_set(("attainment", "minimum"), None), "overstated"),
        (_set(("attainment", "maximum", "witness"), "merge_interleaved"), "malformed"),
        (_set(("attainment", "maximum", "values"), [3, 3, 2, 2, 1, 1, 0, 0]), "reference_mismatch"),
        (_set(("attainment", "maximum", "witness_comparisons"), 28), "reference_mismatch"),
        (_set(("finite_verification", "minimum"), 18), "reference_mismatch"),
        (_set(("finite_bound_attainment", "minimum"), False), "overstated"),
        (_set(("output",), "quick_sort_comparisons"), "unsupported"),
    ],
)
def test_tampered_heap_rows_are_rejected(edit: Any, code: str) -> None:
    record = _heap(8, 8, 3, 2)
    row = copy.deepcopy(_rows(record)["heap_sort_comparisons"])
    edit(row)
    assert audit_duplicate_bound_row(row, record)["code"] == code


def test_heap_row_with_d2_6_bounds_is_rejected() -> None:
    record = _heap(8, 8, 3, 2)
    row = copy.deepcopy(_rows(record)["heap_sort_comparisons"])
    row.update(heap_comparison_bounds(8))
    assert audit_duplicate_bound_row(row, record)["code"] == "reference_mismatch"


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_set(("attainment", "maximum"), None), "inconsistent_metadata"),
        (_set(("attainment_status", "maximum"), "not_established"), "inconsistent_metadata"),
        (_set(("maximum",), 28 - 1), "reference_mismatch"),
        (_set(("attainment", "minimum", "equals_bound"), False), "overstated"),
    ],
)
def test_tampered_insertion_rows_are_rejected(edit: Any, code: str) -> None:
    record = _sorting(8, 8, 3, 2)
    row = copy.deepcopy(_rows(record)["insertion_sort_comparisons"])
    edit(row)
    assert audit_duplicate_bound_row(row, record)["code"] == code


def test_rows_are_checked_against_the_record_they_describe() -> None:
    row = _rows(_heap(8, 8, 3, 2))["heap_sort_comparisons"]
    assert audit_duplicate_bound_row(row, _heap(8, 8, 3, 3))["code"] == "reference_mismatch"
                                                                         
    assert audit_duplicate_bound_row(row, _heap(8, 8, 3))["code"] == "inconsistent_metadata"
    without_repeat = copy.deepcopy(_heap(8, 8, 3, 2))
    without_repeat["inputs"].pop("key_repeat")
    assert audit_duplicate_bound_row(row, without_repeat)["code"] == "missing_inputs"
                                                                                
    assert audit_duplicate_bound_row(row, _heap(8, 8, None, 2))["code"] == "reference_mismatch"
    assert audit_duplicate_bound_row(row, _sorting(8, 8, 3, 2))["code"] == "inconsistent_metadata"
    assert audit_duplicate_bound_row(row)["code"] == "missing_inputs"


                                                                                                   


def test_evaluation_runs_recorded_with_and_without_key_repeat_are_recounted() -> None:
    config = {"input_size": 8.0, "reversed_prefix": 8.0, "run_length": 3.0}
    legacy = {"status": "completed", "executed": True, "configuration": config, "operation": _OPERATION,
              "insertion_sort_comparisons": 12, "insertion_sort_shifts": 7, "merge_sort_comparisons": 15}
    assert _audit_sorting_run(legacy)["status"] == "matched"
    keyed = {**legacy, "configuration": {**config, "key_repeat": 2.0}}
    assert _audit_sorting_run(keyed)["code"] == "reference_mismatch"
    keyed.update(insertion_sort_comparisons=10, insertion_sort_shifts=4, merge_sort_comparisons=14)
    assert _audit_sorting_run(keyed)["status"] == "matched"
    heap = {"status": "completed", "executed": True, "configuration": {**config, "key_repeat": 2.0}, "operation": _HEAP,
            "heap_build_comparisons": 11, "heap_extraction_comparisons": 18, "heap_sort_comparisons": 29}
    assert _audit_heap_sort_run(heap)["status"] == "matched"
    assert _audit_heap_sort_run({**heap, "configuration": {**config, "key_repeat": 0.0}})["code"] == "inconsistent_metadata"


def test_templates_carry_the_parameter_and_older_template_versions_are_retired() -> None:
    sorting, heap = get_template("sorting_comparisons", "3"), get_template("heap_sort_comparisons", "2")
    assert sorting is not None and heap is not None
    for template in (sorting, heap):
        [parameter] = [item for item in template["parameters"] if item["name"] == "key_repeat"]
        assert (parameter["minimum"], parameter["maximum"], parameter["baseline"], parameter["integer"]) == (1, 512, 1, True)
    assert sorting["assumptions"] == REPEATED_KEYS_ASSUMPTIONS and heap["assumptions"] == HEAP_REPEATED_KEYS_ASSUMPTIONS
    assert get_template("sorting_comparisons", "2") is None and get_template("heap_sort_comparisons", "1") is None


                                                                                                  


def _key_hypothesis(operation: str = _OPERATION, reference: str = _REFERENCE) -> Hypothesis:
    dependent = list(_METRICS) if operation == _OPERATION else ["heap_sort_comparisons"]
    return Hypothesis(
        hypothesis="Repeating each key twice lowers insertion-sort comparisons more than merge-sort comparisons.",
        motivation="Insertion sort stops at an equal key; merge sort's split tree is fixed.",
        proposed_method=operation,
        variables=HypothesisVariables(
            independent=["key_repeat"], dependent=dependent, controlled=["input_size", "reversed_prefix", "run_length"]
        ),
        assumptions=["Comparisons stand in for cost."],
        predictions=["Insertion-sort comparisons fall when keys repeat."],
        failure_conditions=["Insertion-sort comparisons do not fall when keys repeat."],
        evidence_references=[reference],
    )


def _key_settings(key_repeat: int = 2) -> list[dict[str, Any]]:
    return _settings(input_size=8, reversed_prefix=8, run_length=3, key_repeat=key_repeat)


def _key_spec(**values: Any):
    settings = {"input_size": 8, "reversed_prefix": 8, "run_length": 3, "key_repeat": 2, **values}
    return generate_experiment_specification(
        {
            "state": _state(_key_hypothesis(reference="lora_2021_chunk_001")),
            "request": {
                "specification_id": "spec-d2700001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "sorting_comparisons",
                "template_version": "3",
                "planned_settings": _settings(**settings),
                "trials": 1,
            },
        }
    )


def _key_evaluate(spec=None, **overrides: Any):
    chosen = spec or _key_spec().specification
    request = {
        "evaluation_id": "eval-d2700001",
        "specification_id": chosen.specification_id,
        "specification_fingerprint": chosen.reproducibility.fingerprint,
        "template_id": "sorting_comparisons",
        "template_version": "3",
        "simulator_version": "d2.1",
        "metrics": list(_METRICS),
        "baseline": [item.model_dump() for item in chosen.baseline],
        "candidate": [item.model_dump() for item in chosen.planned_settings],
    }
    request.update(overrides)
    return evaluate_experiment({"specification": chosen, "request": request})


def test_key_repeat_baseline_keeps_the_arrangement_and_restores_distinct_keys() -> None:
    spec = _key_spec().specification
    assert {item.name: item.value for item in spec.baseline} == {
        "input_size": 8.0, "reversed_prefix": 8.0, "run_length": 3.0, "key_repeat": 1.0
    }
    result = _key_evaluate(spec)
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}
    assert rows == {"insertion_sort_comparisons": (12, 10), "merge_sort_comparisons": (15, 14)}
    assert result.comparison_basis["changed_parameters"] == ["key_repeat"]
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_reversed_prefix_comparison_keeps_the_planned_key_repeat() -> None:
    hypothesis = _key_hypothesis(reference="lora_2021_chunk_001")
    hypothesis = hypothesis.model_copy(
        update={"variables": HypothesisVariables(
            independent=["reversed_prefix"], dependent=list(_METRICS), controlled=["input_size", "run_length", "key_repeat"]
        )}
    )
    spec = generate_experiment_specification(
        {
            "state": _state(hypothesis),
            "request": {
                "specification_id": "spec-d2700002",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "sorting_comparisons",
                "template_version": "3",
                "planned_settings": _key_settings(),
                "trials": 1,
            },
        }
    ).specification
    assert {item.name: item.value for item in spec.baseline}["key_repeat"] == 2.0
    result = _key_evaluate(spec)
    assert result.status == "completed", result.errors
                                                                                                       
    rows = {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}
    assert rows == {"insertion_sort_comparisons": (7, 10), "merge_sort_comparisons": (12, 14)}


def test_key_repeat_sweep_reports_exact_counts_at_integer_points() -> None:
    result = _key_evaluate(sensitivity=_sweep("key_repeat", 1, 9))
    assert result.status == "completed", result.errors
    points = [(p["input"], p["insertion_sort_comparisons"], p["merge_sort_comparisons"]) for p in result.sensitivity["samples"]]
                                                                                                                 
    assert points == [(1.0, 12, 15), (5.0, 9, 14), (9.0, 7, 12)]
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


@pytest.mark.parametrize(
    ("values", "code"),
    [({"key_repeat": 0}, "invalid_range"), ({"key_repeat": 513}, "invalid_range"), ({"key_repeat": 2.5}, "invalid_range")],
)
def test_invalid_key_repeat_specifications_are_rejected(values: dict[str, Any], code: str) -> None:
    result = _key_spec(**values)
    assert result.lifecycle == "rejected" and result.executed is False
    assert any(item["code"] == code for item in result.errors), result.errors


                                                                                                            


def _key_plan(operation: str = _OPERATION):
    return _computation_plan(operation=operation, planned_settings=_key_settings(), sensitivity=_sweep("key_repeat", 1, 9))


def _graph(monkeypatch: pytest.MonkeyPatch, operation: str = _OPERATION) -> tuple[ResearchPersistenceService, dict[str, Any]]:
    service = _graph_service()
    result, _ = _run(monkeypatch, _outputs(_key_hypothesis(operation), _key_plan(operation)), persistence=service, run_id=_RUN)
    assert result["error"] is None and result["status"] == "completed"
    return service, result


def test_duplicate_question_is_specified_computed_audited_compared_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    _, result = _graph(monkeypatch)
    stage = result["physics"]
    assert stage["status"] == "evaluated" and stage["audit"] == _MATCHED
    assert stage["computation_request"]["key_repeat"] == 2
    assert result["computation_result"]["inputs"]["input_family"] == "repeated_keys"
    rows = {row["metric"]: (row["baseline_value"], row["candidate_value"]) for row in result["evaluation_result"]["comparisons"]}
    assert rows == {"insertion_sort_comparisons": (12, 10), "merge_sort_comparisons": (15, 14)}

    report = result["research_report"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    section = report["cross_algorithm"]
    assert section["status"] == "compared" and section["independent_check"] == "matched"
    assert section["counts"] == {"heap_sort_comparisons": 29, "insertion_sort_comparisons": 10, "merge_sort_comparisons": 14}
    assert section["input_sequence_fingerprint"] == canonical_fingerprint([1, 0, 0, 2, 2, 1, 3, 3])
    assert audit_cross_algorithm(section)["status"] == "matched"
    kinds = [row["kind"] for row in report["derived_conclusions"]]
    assert kinds == ["duplicate_key_bounds", "duplicate_key_bounds", "scope"]
    assert all(row["independent_check"] == "matched" for row in report["derived_conclusions"][:2])
    assert not any(text.startswith("Unresolved:") for text in report["unresolved_questions"])
    assert report["evidence_classes"]["empirical_evidence"] == "none" and report["hypothesis_established"] is False


def test_heap_report_carries_its_certified_key_dependent_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    _, result = _graph(monkeypatch, _HEAP)
    report = result["research_report"]
    [row] = [item for item in report["derived_conclusions"] if item["kind"] == "duplicate_key_bounds"]
    assert (row["minimum"], row["maximum"]) == (20, 29) and row["independent_check"] == "matched"
    assert row["attainment_status"] == {"minimum": "attained", "maximum": "attained"}
    assert not any(item.startswith("Unresolved:") for item in report["unresolved_questions"])
    assert report["cross_algorithm"]["counts"]["heap_sort_comparisons"] == 29


def test_cross_algorithm_audit_rejects_a_changed_key_repeat(monkeypatch: pytest.MonkeyPatch) -> None:
    _, result = _graph(monkeypatch)
    section = copy.deepcopy(result["research_report"]["cross_algorithm"])
    section["inputs"]["key_repeat"]["value"] = 3
    assert audit_cross_algorithm(section)["code"] == "reference_mismatch"
    section["inputs"]["key_repeat"]["value"] = 1
    section["input_sequence_fingerprint"] = canonical_fingerprint([2, 1, 0, 5, 4, 3, 7, 6])
    assert audit_cross_algorithm(section)["code"] == "reference_mismatch"


def test_duplicate_comparison_persists_and_reproduces(monkeypatch: pytest.MonkeyPatch) -> None:
    service, result = _graph(monkeypatch)
    report = result["research_report"]
    manifest, artifacts = _stored(service)
    for entry in report["cross_algorithm"]["records"]:
        payload = _row(artifacts, entry["operation"])["payload"]
        assert payload["inputs"]["key_repeat"] == {"value": 2.0, "unit": "1"}
        assert canonical_fingerprint(payload) == entry["record_fingerprint"]
    outcome = service.reproduce_cross_algorithm(_RUN, report)
    assert outcome["status"] == REPRODUCED_COMPARISON and outcome["execution_reproduced"] is True
    assert verify_cross_algorithm_reproduction(manifest, report, artifacts)["status"] == REPRODUCED_COMPARISON


@pytest.mark.parametrize(
    ("edit", "status"),
    [
        (lambda p: p["inputs"]["key_repeat"].update(value=3), ARTIFACT_INTEGRITY_FAILURE),
        (lambda p: p["counts"].update(insertion_sort_comparisons=12), ARTIFACT_INTEGRITY_FAILURE),
        (lambda p: p.update(assumptions=list(RUNS_ASSUMPTIONS)), ARTIFACT_INTEGRITY_FAILURE),
        (lambda p: p["provenance"].update(simulator_version="d2.0"), UNSUPPORTED_REPRODUCTION),
    ],
)
def test_forged_duplicate_records_are_not_reproduced(monkeypatch: pytest.MonkeyPatch, edit: Any, status: str) -> None:
    service, result = _graph(monkeypatch)
    manifest, artifacts, forged = _forged(*_stored(service), result["research_report"], _OPERATION, edit)
    outcome = verify_cross_algorithm_reproduction(manifest, forged, artifacts)
    assert outcome["status"] == status and outcome["execution_reproduced"] is False


def test_stored_duplicate_record_reruns_to_the_same_output() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    request = _request(8, 8, 3, 2)
    outcome = service.execute_registered(_RUN, _OPERATION, request)
    [row] = service.repository.list_artifacts(_RUN)["computations"]
    assert row["payload"] == outcome["result"] and audit_sorting_record(row["payload"]) == _MATCHED
    assert service.compare_registered_rerun(_RUN, _OPERATION, request, row["payload"])["status"] == "outputs_match"
    assert service.compare_registered_rerun(_RUN, _OPERATION, {**request, "key_repeat": 3}, row["payload"])["status"] != "outputs_match"


def test_unsupported_duplicate_questions_are_refused_explicitly(monkeypatch: pytest.MonkeyPatch) -> None:
    declined = _computation_plan(operation=None, planned_settings=[], sensitivity=None,
                                 unsupported_reason="Random duplicate distributions are outside the registered key families.")
    result, _ = _run(monkeypatch, _outputs(None, declined))
    assert result["physics"]["status"] == "unsupported" and result["physics"]["computation_executed"] is False
    assert result["physics"]["errors"][0]["code"] == "unsupported_question"
    assert "computation_result" not in result

    extra = _computation_plan(planned_settings=[*_settings(), {"name": "duplicate_fraction", "value": 0.5, "unit": "1"}])
    result, _ = _run(monkeypatch, _outputs(None, extra))
    assert result["physics"]["status"] == "rejected" and result["physics"]["computation_executed"] is False
    assert "computation_result" not in result
