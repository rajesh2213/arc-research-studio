"""D2.6: refined comparison bounds for the d2.4 bottom-up heap sort.

Semantics are those of ``heap_sort_comparisons`` d2.4: Floyd build sift_down(i, n),
i = n//2-1..0; extraction swaps a[0] and a[end], then sift_down(0, end), end = n-1..1;
a sift-down at a node with two children compares them (one comparison) and compares the
larger with the sifted key (one comparison); with one child it makes only the second.

What is checked here, and how:
- Proven lower bound. Each extraction sift-down at size e >= 3 costs at least
  children(0, e) + children(2, e): checked step by step on every input order for n <= 7.
- Reductions. The input equal to a heap builds in n-1 comparisons, and every heap has an
  input whose build costs the shape maximum: checked for every heap with n <= 7.
- Gaps. The least total gap of the extraction steps to their per-step targets is computed
  by two separate complete reverse searches (production and audit) and compared with a
  test-local enumeration of all heaps for n <= 10. That gap never decreases with n, so the
  value found at n = 16 (minimum side, 2) and n = 13 (maximum side, 1) holds for all larger n.
- Values: n = 13 gives [46, 66]. A one-off enumeration of all 506880 heaps of 13 elements
  (outside the suite, about 75 s) found exactly 46 and 66; that run is not repeated here.
- Witnesses are inputs of 0..n-1, recounted by the hand counter.
These are software checks of a derivation written by the coding assistant. No person has
reviewed it, and passing tests are not a mathematical proof.
"""

from __future__ import annotations

import copy
from itertools import combinations, permutations
from typing import Any

import pytest

from science.heap_sort_comparisons import (
    MAXIMUM_GAP_SIZE,
    MINIMUM_GAP_SIZE,
    WITNESS_LIMITS,
    _best,
    _children,
    heap_bound_witness,
    heap_comparison_bounds,
    heap_shape_bounds,
    least_extraction_gap,
)
from science.independent_validation import (
    MAX_GAP_SEARCH_SIZE,
    audit_bound_row,
    canonical_fingerprint,
    hand_extraction_gap,
    hand_heap_bounds,
    hand_heap_sort_counts,
)
from science.physics_workflow import _derived_conclusions
from test_heap_sort_comparisons import _record


def _trace(values: list[int]) -> tuple[int, list[int]]:
    """Build cost and the cost of each extraction step, keyed by heap size e (index e-1)."""
    a = list(values)

    def sift(i: int, size: int) -> int:
        cost = 0
        while 2 * i + 1 < size:
            c = 2 * i + 1
            if c + 1 < size:
                cost += 1
                if a[c + 1] > a[c]:
                    c += 1
            cost += 1
            if not a[c] > a[i]:
                break
            a[i], a[c] = a[c], a[i]
            i = c
        return cost

    n = len(a)
    build = sum(sift(i, n) for i in range(n // 2 - 1, -1, -1))
    steps = [0] * max(n - 1, 0)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        steps[end - 1] = sift(0, end)
    return build, steps


def _heaps(n: int):
    """Every max-heap array of 0..n-1: the root takes the largest key and each child subtree a subset."""
    sizes = [0] * n
    for i in reversed(range(n)):
        sizes[i] = 1 + sum(sizes[c] for c in (2 * i + 1, 2 * i + 2) if c < n)

    def fill(i: int, keys: list[int]):
        if i >= n:
            yield {}
            return
        rest = keys[:-1]
        left = 2 * i + 1
        take = sizes[left] if left < n else 0
        for chosen in combinations(range(len(rest)), take):
            picked = set(chosen)
            for low in fill(left, [rest[k] for k in chosen]):
                for high in fill(left + 1, [rest[k] for k in range(len(rest)) if k not in picked]):
                    yield {i: keys[-1], **low, **high}

    for mapping in fill(0, list(range(n))):
        yield [mapping[k] for k in range(n)]


def _step_minimum(e: int) -> int:
    return _children(0, e) + (_children(2, e) if e >= 3 else 0)


                                                                                                                


@pytest.mark.parametrize("n", range(1, 8))
def test_every_extraction_step_pays_at_least_the_forced_cost(n: int) -> None:
    for order in permutations(range(n)):
        build, steps = _trace(list(order))
        assert build >= n - 1
        assert all(cost >= _step_minimum(e) for e, cost in enumerate(steps, start=1))
        assert all(cost <= _best(0, e) for e, cost in enumerate(steps, start=1))


@pytest.mark.parametrize("n", range(1, 8))
def test_every_heap_has_inputs_with_the_least_and_the_greatest_build(n: int) -> None:
    builds: dict[tuple[int, ...], list[int]] = {}
    for order in permutations(range(n)):
        a = list(order)
        build, _ = _trace(a)
        heap = tuple(_after_build(a))
        builds.setdefault(heap, []).append(build)
    least = sum(_children(i, n) for i in range(n // 2))
    most = sum(_best(i, n) for i in range(n // 2))
    assert len(builds) == sum(1 for _ in _heaps(n))
    for heap, costs in builds.items():
        assert min(costs) == least == max(0, n - 1) and _trace(list(heap))[0] == least
        assert max(costs) == most


def _after_build(values: list[int]) -> list[int]:
    a = list(values)
    n = len(a)
    for start in range(n // 2 - 1, -1, -1):
        i = start
        while 2 * i + 1 < n:
            c = 2 * i + 1
            if c + 1 < n and a[c + 1] > a[c]:
                c += 1
            if not a[c] > a[i]:
                break
            a[i], a[c] = a[c], a[i]
            i = c
    return a


def test_forced_term_closed_form_agrees_with_the_per_size_sum() -> None:
    for n in range(1, 513):
        assert sum(_children(2, e) for e in range(3, n)) == max(0, 2 * n - 13)


                                                                                                        


@pytest.mark.parametrize("n", range(1, 11))
def test_both_gap_searches_match_the_enumeration_of_all_heaps(n: int) -> None:
    minimum = sum(_step_minimum(e) for e in range(1, n))
    maximum = sum(_best(0, e) for e in range(1, n))
    extractions = [sum(_trace(heap)[1]) for heap in _heaps(n)]
    expected = {"minimum": min(extractions) - minimum, "maximum": maximum - max(extractions)}
    for end in ("minimum", "maximum"):
        assert least_extraction_gap(end, n) == hand_extraction_gap(end, n) == expected[end]


@pytest.mark.parametrize(
    ("end", "gaps"),
    [
        ("minimum", {n: 0 for n in range(1, 16)} | {16: 2}),
        ("maximum", {n: 0 for n in range(1, 13)} | {n: 1 for n in range(13, 21)}),
    ],
)
def test_gaps_agree_and_never_decrease(end: str, gaps: dict[int, int]) -> None:
    found = {n: least_extraction_gap(end, n) for n in gaps}
    assert found == {n: hand_extraction_gap(end, n) for n in gaps} == gaps
    ordered = [found[n] for n in sorted(found)]
    assert ordered == sorted(ordered)


def test_the_strengthened_minimum_is_not_attained_at_seventeen() -> None:
    """A finite fact (gap 4 > 2 at n = 17); by monotonicity the minimum is not attained for any n >= 17."""
    assert hand_extraction_gap("minimum", 17) == least_extraction_gap("minimum", 17) == 4


def test_gap_search_limits_are_explicit() -> None:
    assert MAX_GAP_SEARCH_SIZE == 20 and hand_extraction_gap("minimum", 21) is None
    assert hand_extraction_gap("maximum", 0) is None
    assert (MINIMUM_GAP_SIZE, MAXIMUM_GAP_SIZE) == (16, 13)


                                                                                       


@pytest.mark.parametrize(
    ("n", "low", "high"),
    [(1, 0, 0), (2, 1, 1), (6, 12, 17), (7, 16, 22), (8, 21, 29), (12, 41, 59), (13, 46, 66), (16, 63, 90), (17, 68, 101)],
)
def test_bounds_match_hand_values(n: int, low: int, high: int) -> None:
    assert heap_comparison_bounds(n) == hand_heap_bounds(n) == {"minimum": low, "maximum": high}


def test_bounds_agree_across_both_computations_and_never_leave_the_shape_bounds() -> None:
    for n in [*range(1, 65), 255, 256, 257, 511, 512]:
        bounds, shape = heap_comparison_bounds(n), heap_shape_bounds(n)
        assert bounds == hand_heap_bounds(n)
        assert shape["minimum"] <= bounds["minimum"] <= bounds["maximum"] <= shape["maximum"]
    assert heap_comparison_bounds(512) == {"minimum": 2543, "maximum": 8176}


@pytest.mark.parametrize("end", ["minimum", "maximum"])
def test_witnesses_attain_each_bound_within_their_limits(end: str) -> None:
    for n in range(1, WITNESS_LIMITS[end] + 1):
        values = heap_bound_witness(end, n)
        assert values is not None and sorted(values) == list(range(n))
        assert hand_heap_sort_counts(values)["heap_sort_comparisons"] == hand_heap_bounds(n)[end]
    assert heap_bound_witness(end, WITNESS_LIMITS[end] + 1) is None and heap_bound_witness(end, 0) is None


def test_shape_maximum_is_not_attained_from_thirteen_and_shape_minimum_from_seven() -> None:
    for n in range(13, 21):
        assert hand_heap_bounds(n)["maximum"] == heap_shape_bounds(n)["maximum"] - 1
    for n in range(7, 21):
        assert hand_heap_bounds(n)["minimum"] > heap_shape_bounds(n)["minimum"]


def test_hand_bounds_do_not_use_the_production_search(monkeypatch: pytest.MonkeyPatch) -> None:
    hand_extraction_gap.cache_clear()
    for name in ("least_extraction_gap", "_gap_search", "heap_bound_witness", "heap_comparison_bounds"):
        monkeypatch.setattr(f"science.heap_sort_comparisons.{name}", lambda *args: pytest.fail("called"))
    assert hand_heap_bounds(16) == {"minimum": 63, "maximum": 90}


                                                                              


def _row(n: int, m: int) -> dict[str, Any]:
    [row] = [item for item in _derived_conclusions(_record(n, m)) if item["kind"] == "per_size_bounds"]
    return row


def _signed_values(row: dict[str, Any], end: str, values: list[int]) -> None:
    entry = row["attainment"][end]
    entry["values"] = values
    entry["witness_fingerprint"] = canonical_fingerprint(values)
    entry["witness_comparisons"] = hand_heap_sort_counts(values)["heap_sort_comparisons"]


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda r: r.update(minimum=62), "reference_mismatch"),
        (lambda r: r.update(maximum=91), "reference_mismatch"),
        (lambda r: r.update(shape_bounds={"minimum": 61, "maximum": 91}), "reference_mismatch"),
        (lambda r: r.update(bound_version="d2.4"), "reference_mismatch"),
        (lambda r: r["attainment"].pop("minimum"), "malformed"),
        (lambda r: r["attainment"]["maximum"].update(note="extra"), "malformed"),
        (lambda r: r["attainment"]["maximum"].update(witness="sorted"), "malformed"),
        (lambda r: r["attainment"]["maximum"]["values"].reverse(), "reference_mismatch"),
        (lambda r: r["attainment"]["maximum"]["values"].__setitem__(0, 99), "reference_mismatch"),
        (lambda r: r["attainment"]["minimum"].update(witness_fingerprint="0" * 64), "reference_mismatch"),
        (lambda r: r["attainment"]["minimum"].update(witness_comparisons=62), "reference_mismatch"),
        (lambda r: r["attainment"]["minimum"].update(equals_bound=False), "overstated"),
        (lambda r: _signed_values(r, "maximum", list(range(16))), "overstated"),
        (lambda r: _signed_values(r, "minimum", list(range(15, -1, -1))), "overstated"),
        (lambda r: r.update(observed_attains_minimum=True), "inconsistent_metadata"),
    ],
)
def test_row_audit_rejects_tampered_bounds_witnesses_and_claims(edit, code: str) -> None:
    row = copy.deepcopy(_row(16, 10))
    row.pop("independent_check")
    assert audit_bound_row(row)["status"] == "matched"
    edit(row)
    assert audit_bound_row(row)["code"] == code


def test_rows_beyond_the_witness_limits_claim_nothing_and_still_audit() -> None:
    row = _row(64, 10)
    assert row["attainment"] == {"minimum": None, "maximum": None} and row["independent_check"] == "matched"
    assert (row["minimum"], row["maximum"]) == tuple(hand_heap_bounds(64).values())
