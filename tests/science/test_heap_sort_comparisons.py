"""D2.4: key-comparison counts of a fixed bottom-up heap sort, and cross-algorithm comparison on identical inputs.

These are software-contract tests and algorithm-analysis checks, not empirical
evidence; nothing is timed.

Counted comparisons are the key-to-key tests a[2i+2] > a[2i+1] (pick the larger
child) and a[child] > a[i] (swap or stop). Index checks are not counted. Build is
bottom-up (sift_down(i, n), i = n//2-1..0); extraction swaps a[0] with a[end] and
sifts the root down in size end, end = n-1..1.

Hand traces (build + extraction):
    [0, 1]            1 + 0 = 1     [1, 0]          1 + 0 = 1
    [0, 1, 2]         2 + 1 = 3
    [0, 1, 2, 3]      4 + 3 = 7     i=1: 3>1 swap (1); i=0: 2>3 no, 3>0 swap, 1>0 swap (3);
                                    sizes 3, 2, 1 cost 2, 1, 0
    [3, 2, 1, 0]      3 + 3 = 6     i=1: 0>2 no (1); i=0: 1>2 no, 2>3 no (2); sizes 3, 2, 1 cost 2, 1, 0
    [1, 0, 2, 3]      4 + 3 = 7
    [0, 1, 2, 3, 4]   6 + 6 = 12    i=1: 4>3, 4>1 swap (2); i=0: 2>4 no, 4>0 swap, 1>3 no, 3>0 swap (4);
                                    sizes 4, 3, 2, 1 cost 3, 2, 1, 0
    [4, 3, 2, 1, 0]   4 + 6 = 10

Shape-only bounds (the derivation is in heap_comparison_bounds): n = 4 gives
[6, 7], n = 5 gives [9, 12]. The sorted input reaches the maximum at n = 4 and 5,
and the reversed input the minimum at n = 4; these are single traced cases, not
general claims. Exhaustive enumeration over all n! inputs (finite verification,
n <= 8 only) finds the maximum reached for every n <= 8 and the minimum reached for
n <= 6 but not at n = 7 (least count 16, bound 15) or n = 8 (21, bound 18).
Insertion and merge values come from the D2.1 hand derivations: n = 4 sorted 3 and
4, reversed 6 and 4. These hand values have not been reviewed by a person.
"""

from __future__ import annotations

import copy
from itertools import permutations
from typing import Any

import pytest

import science.registry as registry
from agents.research_schemas import Hypothesis, HypothesisVariables
from persistence.manifest import request_fingerprint
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import _with_operation
from science.evaluation import evaluate_experiment
from science.experiment_specification import generate_experiment_specification
from science.heap_sort_comparisons import (
    HeapSortResult,
    count_heap_sort_comparisons,
    heap_comparison_bounds,
    heap_shape_bounds,
    heap_sort_counts,
)
from science.independent_validation import (
    audit_bound_row,
    audit_cross_algorithm,
    audit_evaluation_record,
    audit_heap_sort_record,
    canonical_fingerprint,
    exhaustive_comparison_extremes,
    hand_heap_bounds,
    hand_heap_shape_bounds,
    hand_heap_sort_counts,
    hand_reversed_runs,
)
from science.physics_workflow import _derived_conclusions, compare_on_identical_input
from science.sorting_comparisons import count_sorting_comparisons
from test_constant_jerk_integration import _state
from test_sorting_comparisons import _RUN, _computation_plan, _graph_service, _outputs, _run, _settings, _sweep

_HEAP = "count_heap_sort_comparisons"
_SORT = "count_sorting_comparisons"
_REFERENCE = "sorting_chunk_001"


def _record(n: int, m: int, r: int | None = None, request_id: str = "sim-d2400001") -> dict[str, Any]:
    request: dict[str, Any] = {"request_id": request_id, "input_size": n, "reversed_prefix": m}
    if r is not None:
        request["run_length"] = r
    result = count_heap_sort_comparisons(request)
    assert result.status == "completed", result.errors
    dumped = result.model_dump(mode="json")
    dumped["operation"] = _HEAP
    return dumped


def _sorting_record(n: int, m: int, r: int | None = None) -> dict[str, Any]:
    request: dict[str, Any] = {"request_id": "sim-d2400001", "input_size": n, "reversed_prefix": m}
    if r is not None:
        request["run_length"] = r
    dumped = count_sorting_comparisons(request).model_dump(mode="json")
    dumped["operation"] = _SORT
    return dumped


_MATCHED = {"status": "matched", "code": None, "observed_error": 0.0}


                                                                                            


@pytest.mark.parametrize(
    ("values", "build", "extraction"),
    [
        ([0], 0, 0),
        ([0, 1], 1, 0),
        ([1, 0], 1, 0),
        ([0, 1, 2], 2, 1),
        ([0, 1, 2, 3], 4, 3),
        ([3, 2, 1, 0], 3, 3),
        ([1, 0, 2, 3], 4, 3),
        ([0, 1, 2, 3, 4], 6, 6),
        ([4, 3, 2, 1, 0], 4, 6),
    ],
)
def test_counts_match_hand_traces(values: list[int], build: int, extraction: int) -> None:
    assert heap_sort_counts(values) == (sorted(values), build, extraction)
    assert hand_heap_sort_counts(values) == {
        "heap_build_comparisons": build,
        "heap_extraction_comparisons": extraction,
        "heap_sort_comparisons": build + extraction,
    }


def test_empty_input_counts_nothing_but_the_operation_requires_at_least_one_element() -> None:
    assert heap_sort_counts([]) == ([], 0, 0)
    assert hand_heap_sort_counts([]) == {"heap_build_comparisons": 0, "heap_extraction_comparisons": 0, "heap_sort_comparisons": 0}
    refused = count_heap_sort_comparisons({"request_id": "sim-d2400001", "input_size": 0, "reversed_prefix": 0})
    assert refused.status == "failed" and [error["code"] for error in refused.errors] == ["invalid_size"]


@pytest.mark.parametrize(
    ("n", "m", "r", "total"),
    [(1, 0, None, 0), (1, 1, None, 0), (4, 0, None, 7), (4, 4, None, 6), (4, 2, None, 7), (5, 0, None, 12), (5, 5, None, 10), (4, 4, 1, 7), (4, 4, 4, 6)],
)
def test_operation_records_hand_values_for_each_family(n: int, m: int, r: int | None, total: int) -> None:
    record = _record(n, m, r)
    assert record["counts"]["heap_sort_comparisons"] == total
    assert record["inputs"]["input_family"] == ("reversed_prefix" if r is None else "reversed_runs")
    assert record["provenance"]["counted_comparisons"].startswith("key-to-key comparisons")
    assert record["measures_runtime"] is False and record["experiment_execution_budget"] == 0
    assert audit_heap_sort_record(record) == _MATCHED


def test_recount_agrees_with_the_operation_on_every_order_up_to_seven_and_every_family_input_up_to_twenty() -> None:
    for n in range(1, 8):
        for order in permutations(range(n)):
            _, build, extraction = heap_sort_counts(list(order))
            recount = hand_heap_sort_counts(list(order))
            assert (recount["heap_build_comparisons"], recount["heap_extraction_comparisons"]) == (build, extraction)
    for n in range(1, 21):
        for m in range(n + 1):
            for r in range(1, n + 2):
                values = hand_reversed_runs(n, m, r)
                assert sum(heap_sort_counts(values)[1:]) == hand_heap_sort_counts(values)["heap_sort_comparisons"]


def test_record_audit_does_not_call_the_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _record(16, 13, 4)
    for name in ("heap_sort_counts", "_sift_down", "count_heap_sort_comparisons", "request_inputs"):
        monkeypatch.setattr(f"science.heap_sort_comparisons.{name}", lambda *args: pytest.fail("called"))
    for name in ("reversed_runs_input", "family_input", "request_inputs"):
        monkeypatch.setattr(f"science.sorting_comparisons.{name}", lambda *args: pytest.fail("called"))
    assert audit_heap_sort_record(record) == _MATCHED


def _tampered(edit) -> dict[str, Any]:
    record = copy.deepcopy(_record(8, 8, 3))
    edit(record)
    return record


@pytest.mark.parametrize(
    ("edit", "status", "code"),
    [
        (lambda d: d["counts"].update(heap_build_comparisons=11, heap_sort_comparisons=28), "rejected", "reference_mismatch"),
        (lambda d: d["counts"].update(heap_build_comparisons=11, heap_extraction_comparisons=16), "rejected", "reference_mismatch"),
        (lambda d: d["counts"].update(heap_sort_comparisons=27.0), "rejected", "missing_metric"),
        (lambda d: d["counts"].update(insertion_sort_comparisons=12), "rejected", "missing_metric"),
        (lambda d: d["inputs"]["run_length"].update(value=2), "rejected", "reference_mismatch"),
        (lambda d: d["inputs"].pop("run_length"), "unverifiable", "missing_inputs"),
        (lambda d: d["inputs"]["input_size"].update(value=600), "unverifiable", "missing_inputs"),
        (lambda d: d["provenance"].update(counted_comparisons="all comparisons including index checks"), "rejected", "inconsistent_metadata"),
        (lambda d: d["provenance"].update(cost_model="key_and_index_comparisons"), "rejected", "inconsistent_metadata"),
        (lambda d: d["provenance"].update(simulator_version="d2.1"), "rejected", "unsupported"),
        (lambda d: d["provenance"].update(simulator="sorting_comparisons"), "rejected", "unsupported"),
        (lambda d: d.update(model="sorting_comparisons"), "rejected", "inconsistent_metadata"),
        (lambda d: d.update(assumptions=[]), "rejected", "inconsistent_metadata"),
        (lambda d: d.update(measures_runtime=True), "rejected", "overstated"),
        (lambda d: d.update(experiment_execution_budget=1), "rejected", "limit_exceeded"),
    ],
)
def test_record_audit_rejects_tampered_records(edit, status: str, code: str) -> None:
    decision = audit_heap_sort_record(_tampered(edit))
    assert (decision["status"], decision["code"]) == (status, code)


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"input_size": 513, "reversed_prefix": 0}, "limit_exceeded"),
        ({"input_size": 8, "reversed_prefix": 9}, "invalid_prefix"),
        ({"input_size": 8, "reversed_prefix": 8, "run_length": 0}, "invalid_run_length"),
        ({"input_size": 8, "reversed_prefix": 8, "run_length": 513}, "limit_exceeded"),
        ({"input_size": 8.0, "reversed_prefix": 0}, "malformed"),
        ({"input_size": 8, "reversed_prefix": 0, "simulator": "sorting_comparisons"}, "unsupported"),
        ({"input_size": 8, "reversed_prefix": 0, "simulator_version": "d2.1"}, "unsupported"),
        ({"input_size": 8, "reversed_prefix": 0, "algorithm": "heap_sort"}, "unsupported_model"),
        ({"input_size": 8, "reversed_prefix": 0, "duplicates": True}, "unsupported_model"),
        ({"input_size": 8, "reversed_prefix": 0, "values": [2, 1, 0]}, "unsupported_model"),
        ({"input_size": 8, "reversed_prefix": 0, "timing": True}, "unsupported_model"),
        ({"input_size": 8, "reversed_prefix": 0, "input_family": "reversed_runs"}, "unsupported_model"),
        ({"input_size": 8, "reversed_prefix": 0, "count_unit": "s"}, "unknown_unit"),
        ({"input_size": 8, "reversed_prefix": 0, "heap_arity": 3}, "unsupported_parameter"),
    ],
)
def test_invalid_or_unsupported_requests_are_refused_without_counts(fields: dict[str, Any], code: str) -> None:
    result = count_heap_sort_comparisons({"request_id": "sim-d2400001", **fields})
    assert result.status == "failed" and result.executed is False and result.counts is None
    assert [error["code"] for error in result.errors] == [code]
    assert result.result_id.startswith("heapres-")


                                                                                                 


@pytest.mark.parametrize(("n", "low", "high"), [(1, 0, 0), (2, 1, 1), (3, 3, 3), (4, 6, 7), (5, 9, 12), (8, 18, 29)])
def test_shape_bounds_match_hand_values(n: int, low: int, high: int) -> None:
    assert heap_shape_bounds(n) == hand_heap_shape_bounds(n) == {"minimum": low, "maximum": high}


def test_shape_bounds_agree_across_both_computations() -> None:
    for n in [*range(1, 65), 255, 256, 257, 511, 512]:
        assert heap_shape_bounds(n) == hand_heap_shape_bounds(n)


@pytest.mark.parametrize(
    ("n", "least", "most"), [(1, 0, 0), (2, 1, 1), (3, 3, 3), (4, 6, 7), (5, 9, 12), (6, 12, 17), (7, 16, 22), (8, 21, 29)]
)
def test_exhaustive_heap_extremes_are_a_finite_check_of_the_bounds(n: int, least: int, most: int) -> None:
    """Finite verification over all n! inputs at this n only."""
    found = exhaustive_comparison_extremes(n)["heap_sort_comparisons"]
    assert (found["minimum"], found["maximum"]) == (least, most)
    shape = hand_heap_shape_bounds(n)
    assert found["maximum"] == shape["maximum"]
    assert (found["minimum"] == shape["minimum"]) is (n <= 6)
    assert {end: found[end] for end in ("minimum", "maximum")} == hand_heap_bounds(n) == heap_comparison_bounds(n)


                                                                              


def _heap_row(n: int, m: int, r: int | None = None) -> dict[str, Any]:
    [row] = [item for item in _derived_conclusions(_record(n, m, r)) if item["kind"] == "per_size_bounds"]
    return row


def test_heap_rows_carry_recounted_witnesses_and_the_finite_check() -> None:
    row = _heap_row(8, 8, 3)
    assert (row["minimum"], row["maximum"], row["observed"]) == (21, 29, 27)
    assert row["shape_bounds"] == {"minimum": 18, "maximum": 29} and row["bound_version"] == "d2.6"
    for end in ("minimum", "maximum"):
        entry = row["attainment"][end]
        assert entry["witness_comparisons"] == row[end] == hand_heap_sort_counts(entry["values"])["heap_sort_comparisons"]
    assert "not been reviewed by a person" in row["attainment_status"]
    assert row["finite_verification"]["status"] == "verified"
    assert row["finite_bound_attainment"] == {"minimum": True, "maximum": True}
    assert row["independent_check"] == "matched"
    large = _heap_row(16, 10)
    assert (large["minimum"], large["maximum"]) == (63, 90)
    assert large["finite_verification"]["status"] == "not_run" and large["finite_bound_attainment"] is None
    assert all(large["attainment"][end]["equals_bound"] for end in ("minimum", "maximum"))
    assert large["independent_check"] == "matched"
    beyond = _heap_row(32, 10)
    assert beyond["attainment"] == {"minimum": None, "maximum": None} and beyond["independent_check"] == "matched"


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda r: r.update(attainment={"maximum": {"witness": "sorted"}}), "malformed"),
        (lambda r: r["attainment"]["maximum"].update(witness_comparisons=28), "reference_mismatch"),
        (lambda r: r.update(finite_bound_attainment={"minimum": False, "maximum": True}), "overstated"),
        (lambda r: r.update(maximum=30), "reference_mismatch"),
        (lambda r: r["finite_verification"].update(minimum=18), "reference_mismatch"),
        (lambda r: r.update(observed_attains_maximum=True), "inconsistent_metadata"),
    ],
)
def test_heap_row_audit_rejects_tampered_claims(edit, code: str) -> None:
    row = copy.deepcopy(_heap_row(8, 8, 3))
    row.pop("independent_check")
    edit(row)
    assert audit_bound_row(row)["code"] == code


def test_heap_row_claiming_a_finite_check_beyond_the_limit_is_overstated() -> None:
    row = copy.deepcopy(_heap_row(16, 10))
    row["finite_bound_attainment"] = {"minimum": True, "maximum": True}
    assert audit_bound_row(row)["code"] == "overstated"


                                                                                             


def _pair(heap: dict[str, Any], sorting: dict[str, Any]) -> list[tuple[str, dict[str, Any], dict[str, Any]]]:
    return [(_HEAP, heap, audit_heap_sort_record(heap)), (_SORT, sorting, _audit_sorting(sorting))]


def _audit_sorting(record: dict[str, Any]) -> dict[str, Any]:
    from science.independent_validation import audit_sorting_record

    return audit_sorting_record(record)


@pytest.mark.parametrize(
    ("m", "heap", "insertion", "merge"),
    [(0, 7, 3, 4), (4, 6, 6, 4)],
)
def test_identical_input_comparison_matches_hand_values(m: int, heap: int, insertion: int, merge: int) -> None:
    section = compare_on_identical_input(_pair(_record(4, m), _sorting_record(4, m)))
    assert section["status"] == "compared" and section["measures_runtime"] is False
    assert section["counts"] == {"heap_sort_comparisons": heap, "insertion_sort_comparisons": insertion, "merge_sort_comparisons": merge}
    assert section["differences"] == [
        {"output": "heap_sort_comparisons", "against": "insertion_sort_comparisons", "difference": heap - insertion},
        {"output": "heap_sort_comparisons", "against": "merge_sort_comparisons", "difference": heap - merge},
    ]
    assert section["input_sequence_fingerprint"] == canonical_fingerprint([m - 1 - i if i < m else i for i in range(4)])
    definitions = {entry["operation"]: entry["definitions"] for entry in section["records"]}
    assert set(definitions[_HEAP]) == {"heap_sort", "counted_comparisons"}
    assert set(definitions[_SORT]) == {"insertion_sort", "merge_sort"}
    assert audit_cross_algorithm(section) == {"status": "matched", "code": None, "observed_error": None}


def test_incompatible_comparison_bases_are_refused() -> None:
    heap = _record(8, 8, 3)
    assert compare_on_identical_input(_pair(heap, _sorting_record(9, 8, 3)))["code"] == "incompatible_inputs"
    assert compare_on_identical_input(_pair(heap, _sorting_record(8, 8, 4)))["code"] == "incompatible_inputs"
    assert compare_on_identical_input(_pair(heap, _sorting_record(8, 8)))["code"] == "incompatible_inputs"
    unaudited = [(_HEAP, heap, {"status": "rejected"}), (_SORT, _sorting_record(8, 8, 3), {"status": "matched"})]
    assert compare_on_identical_input(unaudited)["code"] == "unverified_record"
    relabelled = copy.deepcopy(heap)
    relabelled["provenance"]["cost_model"] = "key_and_index_comparisons"
    mixed = [(_HEAP, relabelled, {"status": "matched"}), (_SORT, _sorting_record(8, 8, 3), {"status": "matched"})]
    assert compare_on_identical_input(mixed)["code"] == "incompatible_comparison_definition"
    assert compare_on_identical_input([(_HEAP, heap, {"status": "matched"})])["code"] == "no_comparison"
    assert compare_on_identical_input([(_HEAP, heap, {"status": "matched"})] * 2)["code"] == "no_comparison"
    refused = compare_on_identical_input(_pair(heap, _sorting_record(9, 8, 3)))
    assert refused["counts"] is None and refused["differences"] == []
    assert audit_cross_algorithm(refused)["status"] == "matched"


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda s: s["counts"].update(heap_sort_comparisons=26), "reference_mismatch"),
        (lambda s: s["counts"].update(merge_sort_comparisons=15.0), "reference_mismatch"),
        (lambda s: s["differences"][0].update(difference=14), "reference_mismatch"),
        (lambda s: s.update(input_sequence_fingerprint="0" * 64), "reference_mismatch"),
        (lambda s: s["inputs"]["run_length"].update(value=4), "reference_mismatch"),
        (lambda s: s["inputs"]["input_size"].update(value=600), "missing_inputs"),
        (lambda s: s.update(measures_runtime=True), "overstated"),
        (lambda s: s["records"].pop(), "inconsistent_metadata"),
        (lambda s: s["records"][1].update(cost_model="wall_clock"), "inconsistent_metadata"),
        (lambda s: s["records"][0].update(audit="rejected"), "inconsistent_metadata"),
        (lambda s: s.update(status="refused"), "fabricated_output"),
    ],
)
def test_cross_algorithm_audit_rejects_tampered_sections(edit, code: str) -> None:
    section = copy.deepcopy(compare_on_identical_input(_pair(_record(8, 8, 3), _sorting_record(8, 8, 3))))
    edit(section)
    assert audit_cross_algorithm(section)["code"] == code


def test_cross_algorithm_audit_does_not_call_production_code(monkeypatch: pytest.MonkeyPatch) -> None:
    section = compare_on_identical_input(_pair(_record(8, 8, 3), _sorting_record(8, 8, 3)))
    for target in (
        "science.heap_sort_comparisons.heap_sort_counts",
        "science.sorting_comparisons.insertion_sort_counts",
        "science.sorting_comparisons.merge_sort_counts",
        "science.sorting_comparisons.reversed_runs_input",
    ):
        monkeypatch.setattr(target, lambda *args: pytest.fail("called"))
    assert audit_cross_algorithm(section)["status"] == "matched"


                                                                                                  


def _heap_hypothesis(reference: str = _REFERENCE) -> Hypothesis:
    return Hypothesis(
        hypothesis="Reversing a prefix changes heap-sort key comparisons less than insertion-sort comparisons.",
        motivation="Heap sort rebuilds order through a heap whatever the input order.",
        proposed_method=_HEAP,
        variables=HypothesisVariables(
            independent=["reversed_prefix"], dependent=["heap_sort_comparisons"], controlled=["input_size", "run_length", "key_repeat"]
        ),
        assumptions=["Key comparisons stand in for cost."],
        predictions=["Heap-sort comparisons change little with the reversed prefix."],
        failure_conditions=["Heap-sort comparisons change as much as insertion-sort comparisons."],
        evidence_references=[reference],
    )


def _heap_spec(template_id: str = "heap_sort_comparisons", template_version: str = "2", **values: Any):
    settings = {"input_size": 4, "reversed_prefix": 4, "run_length": 512, **values}
    return generate_experiment_specification(
        {
            "state": _state(_heap_hypothesis("lora_2021_chunk_001")),
            "request": {
                "specification_id": "spec-d2400001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": template_id,
                "template_version": template_version,
                "planned_settings": _settings(**settings),
                "trials": 1,
            },
        }
    )


def _heap_evaluate(spec=None, **overrides: Any):
    chosen = spec or _heap_spec().specification
    request = {
        "evaluation_id": "eval-d2400001",
        "specification_id": chosen.specification_id,
        "specification_fingerprint": chosen.reproducibility.fingerprint,
        "template_id": "heap_sort_comparisons",
        "template_version": "2",
        "simulator_version": "d2.4",
        "metrics": ["heap_sort_comparisons"],
        "baseline": [item.model_dump() for item in chosen.baseline],
        "candidate": [item.model_dump() for item in chosen.planned_settings],
    }
    request.update(overrides)
    return evaluate_experiment({"specification": chosen, "request": request})


def test_heap_baseline_is_the_sorted_input_of_the_same_size_and_sweeps_are_exact() -> None:
    spec = _heap_spec().specification
    assert spec.operation == _HEAP and spec.operation_version == "d2.4"
    assert {item.name: item.value for item in spec.baseline} == {
        "input_size": 4.0, "reversed_prefix": 0.0, "run_length": 512.0, "key_repeat": 1.0
    }
    result = _heap_evaluate(spec, sensitivity=_sweep("reversed_prefix", 0, 4))
    assert result.status == "completed", result.errors
    [row] = result.comparisons
    assert (row.metric, row.baseline_value, row.candidate_value, row.absolute_difference) == ("heap_sort_comparisons", 7, 6, 1)
    assert result.comparison_basis["changed_parameters"] == ["reversed_prefix"]
    assert result.provenance["engine"] == "c4/heap-sort-comparisons"
    points = [(p["input"], p["heap_sort_comparisons"]) for p in result.sensitivity["samples"]]
    assert points == [(0.0, 7), (2.0, 7), (4.0, 6)]
    assert result.sensitivity["measures_runtime"] is False
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"
    tampered = copy.deepcopy(result.model_dump(mode="json"))
    tampered["runs"][1]["heap_sort_comparisons"] += 1
    assert audit_evaluation_record(tampered)["status"] == "rejected"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"metrics": ["insertion_sort_comparisons"]}, "invalid_metric"),
        ({"metrics": ["heap_sort_comparisons", "merge_sort_comparisons"]}, "invalid_metric"),
        ({"template_id": "sorting_comparisons", "template_version": "3"}, None),
        ({"simulator_version": "d2.1"}, "unknown_operation"),
        ({"sensitivity": _sweep("reversed_prefix", 0, 3)}, "invalid_range"),
    ],
)
def test_heap_evaluations_refuse_other_algorithms_metrics_and_identities(overrides: dict[str, Any], code: str | None) -> None:
    result = _heap_evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    if code is not None:
        assert result.errors[0]["code"] == code


def test_heap_hypothesis_cannot_use_the_sorting_template() -> None:
    result = _heap_spec(template_id="sorting_comparisons", template_version="3")
    assert result.lifecycle == "incomplete" and result.executed is False and result.specification is None
    assert [item["code"] for item in result.errors] == ["incomplete"]


                                                                                        


def test_request_fingerprints_separate_the_two_operations_on_identical_inputs() -> None:
    heap = request_fingerprint(_with_operation(count_heap_sort_comparisons({"request_id": "sim-d2400001", "input_size": 8, "reversed_prefix": 8}).model_dump(mode="json")))
    again = request_fingerprint(_with_operation(count_heap_sort_comparisons({"request_id": "sim-d2400002", "input_size": 8, "reversed_prefix": 8}).model_dump(mode="json")))
    sorting = request_fingerprint(_with_operation(count_sorting_comparisons({"request_id": "sim-d2400001", "input_size": 8, "reversed_prefix": 8}).model_dump(mode="json")))
    other = request_fingerprint(_with_operation(count_heap_sort_comparisons({"request_id": "sim-d2400001", "input_size": 8, "reversed_prefix": 7}).model_dump(mode="json")))
    assert heap == again and heap is not None
    assert len({heap, sorting, other}) == 3


def _heap_plan(**change: Any):
    fields = {
        "operation": _HEAP,
        "planned_settings": _settings(input_size=8, reversed_prefix=8, run_length=3),
        "sensitivity": _sweep("reversed_prefix", 0, 8),
    }
    return _computation_plan(**{**fields, **change})


def test_heap_question_is_specified_computed_audited_compared_persisted_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _graph_service()
    result, model = _run(monkeypatch, _outputs(_heap_hypothesis(), _heap_plan()), persistence=service, run_id=_RUN)
    assert result["error"] is None and result["status"] == "completed"
    assert [row["operation"] for row in model.inputs[-1]["algorithm_operations"]] == [_SORT, _HEAP]

    stage = result["physics"]
    assert stage["status"] == "evaluated" and stage["errors"] == [] and stage["operation"] == _HEAP
    assert stage["engine"] == "d2.4/heap-sort-comparisons" and stage["audit"] == _MATCHED
    assert stage["experiment_executed"] is False and stage["experiment_execution_budget"] == 0
    spec = result["specification_result"]["specification"]
    assert spec["lifecycle"] == "awaiting_approval" and spec["approval"]["status"] == "pending" and spec["executed"] is False
    counts = result["computation_result"]["counts"]
    recount = hand_heap_sort_counts(hand_reversed_runs(8, 8, 3))
    assert counts == {**recount, "unit": "1"}

    evaluation = result["evaluation_result"]
    [row] = evaluation["comparisons"]
    sorted_count = hand_heap_sort_counts(list(range(8)))["heap_sort_comparisons"]
    assert (row["metric"], row["baseline_value"], row["candidate_value"]) == ("heap_sort_comparisons", sorted_count, recount["heap_sort_comparisons"])

    report = result["research_report"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    cross = report["cross_algorithm"]
    assert cross["status"] == "compared" and cross["independent_check"] == "matched"
    assert cross["counts"] == {"heap_sort_comparisons": recount["heap_sort_comparisons"], "insertion_sort_comparisons": 12, "merge_sort_comparisons": 15}
    assert [entry["operation"] for entry in cross["records"]] == [_HEAP, _SORT]
    assert "not runtime" in cross["statement"]
    assert report["evidence_classes"]["empirical_evidence"] == "none"
    assert "identical input" in report["evidence_classes"]["cross_algorithm"]
    [bounds] = [item for item in report["derived_conclusions"] if item["kind"] == "per_size_bounds"]
    assert bounds["output"] == "heap_sort_comparisons" and bounds["independent_check"] == "matched"
    assert bounds["bound_version"] == "d2.6" and bounds["attainment"]["maximum"]["witness_comparisons"] == bounds["maximum"]
    assert report["hypothesis_established"] is False

    artifacts = service.repository.list_artifacts(_RUN)
    rows = {row["operation"]: row for row in artifacts["computations"]}
    assert sorted(rows) == [_HEAP, _SORT]
    computation_row = rows[_HEAP]
    assert computation_row["payload"] == result["computation_result"]
    assert rows[_SORT]["result_id"] == cross["records"][1]["result_id"]
    assert audit_heap_sort_record(computation_row["payload"]) == _MATCHED
    manifest = service.repository.get_manifest(_RUN)
    assert {"name": _HEAP, "version": "d2.4", "invoked": True} in manifest["manifest"]["registered_operations"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == REPRODUCIBLE_CONFIGURATION
    rerun = service.compare_registered_rerun(_RUN, _HEAP, stage["computation_request"], computation_row["payload"])
    assert rerun["status"] == "outputs_match"
    [spec_row] = artifacts["specifications"]
    [evaluation_row] = artifacts["evaluations"]
    evaluation_rerun = service.compare_evaluation_rerun(_RUN, stage["evaluation_request"], spec_row["payload"], evaluation_row["payload"])
    assert evaluation_rerun["status"] == "outputs_match"

    again, _ = _run(monkeypatch, _outputs(_heap_hypothesis(), _heap_plan()))
    assert again["research_report"]["report_fingerprint"] == report["report_fingerprint"]


def test_sorting_reports_compare_against_heap_sort_on_the_same_input(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    cross = result["research_report"]["cross_algorithm"]
    assert cross["status"] == "compared" and cross["independent_check"] == "matched"
    assert [entry["operation"] for entry in cross["records"]] == [_SORT, _HEAP]
    assert cross["counts"]["insertion_sort_comparisons"] == 51 and cross["counts"]["merge_sort_comparisons"] == 34
    assert cross["counts"]["heap_sort_comparisons"] == hand_heap_sort_counts([9 - i if i < 10 else i for i in range(16)])["heap_sort_comparisons"]


def test_plan_naming_the_other_sorting_operation_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(_heap_hypothesis(), _heap_plan(operation=_SORT)))
    assert result["physics"]["status"] == "rejected"
    assert [error["code"] for error in result["physics"]["errors"]] == ["mismatched_hypothesis"]
    assert "computation_result" not in result


def test_heap_sort_needs_the_algorithm_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _ = _run(monkeypatch, _outputs(_heap_hypothesis()), algorithm_computation=False, physics_computation=True)
    assert result["physics"]["status"] == "unsupported" and "computation_result" not in result


def test_corrupted_heap_output_fails_the_independent_recount(monkeypatch: pytest.MonkeyPatch) -> None:
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        result = original(name, request)
        if name != _HEAP:
            return result
        dumped = result.model_dump(mode="json")
        dumped["counts"]["heap_extraction_comparisons"] += 1
        dumped["counts"]["heap_sort_comparisons"] += 1
        return HeapSortResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    result = _heap_evaluate()
    assert result.status == "failed" and result.failure_stage == "reference_check"
    assert result.errors[0]["code"] == "reference_mismatch"


def test_existing_sorting_records_are_unchanged() -> None:
    old = count_sorting_comparisons({"request_id": "sim-d2400001", "input_size": 16, "reversed_prefix": 10}).model_dump(mode="json")
    assert old["provenance"]["simulator_version"] == "d2.1" and old["result_id"].startswith("sortres-")
    assert sorted(old["counts"]) == ["insertion_sort_comparisons", "insertion_sort_shifts", "merge_sort_comparisons", "unit"]
    assert (old["counts"]["insertion_sort_comparisons"], old["counts"]["merge_sort_comparisons"]) == (51, 34)
