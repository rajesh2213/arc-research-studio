"""D2.8-D2.12: key-dependent lower bounds for heap-sort comparisons, unchanged algorithm and tie rules.

Heap sort, as implemented: bottom-up max-heap build, then for end = n-1..1 swap a[0] with
a[end] and sift the root down within a[0:end]. A sift at i compares a[2i+2] > a[2i+1]
when both children exist (a tie keeps the left child) and then a[child] > a[i] (a tie
stops). Only these key comparisons are counted; index checks are not.

Bound. Before the extraction step with end = e the heap holds the e+1 smallest keys
s_0 <= ... <= s_e, because each step removes a maximum. The key x moved from position e
is sifted from the root over s_0..s_{e-1}. The depth(e) - 1 ancestors of position e other
than the root stay in the heap and are each >= x, so x can be the maximum s_{e-1} only if
s_{e-1} occurs at least depth(e) times among s_0..s_{e-1}. When it occurs fewer times the
step is forced: the root pays its children, the larger child c (1 or 2) strictly exceeds x,
and the sift pays children(c, e) >= children(2, e) at c. So

    minimum = shape minimum + sum over forced e >= 3 of children(2, e),  maximum = shape maximum.

Distinct keys force every e >= 3, giving the d2.6 derived forced term max(0, 2n - 13)
without its computer-searched gap; all-equal keys force nothing, giving the shape minimum.
Worked example, counts [2, 2, 2, 2] (n = 8): e = 3 (one copy of key 1, depth 2) forced,
adds 0; e = 4 (two copies of key 1, depth 2) not forced; e = 5 (one copy of 2) forced,
adds 0; e = 6 (two copies of 2, depth 2) not forced; e = 7 (one copy of 3, depth 3) forced,
adds 2 (nodes 5 and 6). Bound 18 + 2 = 20, the enumerated minimum.

D2.9 windows. A free step leaves positions 1..e-1 unchanged apart from removing the last
one. So for a run of steps e, ..., low whose maxima s_{e-1}, ..., s_{low-1} are one key v,
all steps free means every step's path (its position and ancestors below the root) holds
v before step e, among the copies of v in s_0..s_{e-1}. Fewer copies than path positions
forces a descent somewhere in the run, charged min children(2, w) over the run; disjoint
runs charge distinct steps. A run of one step is the d2.8 forced step. Worked example,
counts [4, 4] (n = 8): run 7..6 has 3 copies of key 1 against paths {7, 3, 1} and {6, 2},
5 positions, so one of steps 7 and 6 descends, charge min(2, 1) = 1. Bound 19; the
enumerated minimum is 20.

D2.10 left-child charge. After the swap at step w the heap holds s_0..s_{w-1} with x at the
root; nodes 1 and 2 head heaps, so the root's larger child is the largest non-root key M,
and a descent means M > x, so M = s_{w-1} and all its copies in s_0..s_{w-1} are below the
root. Moving to child 2 needs a[2] > a[1], which puts all of node 1's subtree below M, so
every copy must fit in node 2's subtree. With more copies than that subtree has nodes
(below size w) the descent goes to child 1 and pays children(1, w); such steps are a
window's left_steps, and the run is charged the least of its step charges. Worked
example, [2, 4] (n = 6): run 5..4 must descend; step 5 has 3 copies of key 1 and step 4
has 2, against one node (2) under node 2, so both go left; charge min(2, 1) = 1, bound 13,
the enumerated minimum. [4, 4] is unchanged by D2.10: in run 7..6 the copies (3 and 2)
fit under node 2 (3 and 2 nodes).

D2.11 held-left charge. Only the run's first descending step w is charged. The steps
above it in the run are free, and a free step e holds v on its whole path before its
swap and changes only the root and position e, so before step w those path positions
below w still hold v. If one of those steps lies in node 1's subtree, node 1 is on its
path, a[1] = v is the largest non-root key, a[2] > a[1] fails (ties keep the left child),
and a descent at w goes to child 1: such steps are a window's held_left_steps. Worked
example, [4, 4]: step 7 descends at children(2, 7) = 2, or step 7 is free, leaving 7, 3, 1
holding key 1, and step 6 goes left at children(1, 6) = 2; charge 2, bound 20, the
enumerated minimum. D2.11 is still loose at n = 8 on [2, 6], [2, 5, 1], [1, 1, 6] and
[1, 1, 5, 1] (bound 20, minimum 21).

D2.12 split counts. Within a run with top key v, track l, the copies of v in node 1's
subtree, and c(t) - l, those in node 2's, before each step's swap. A free step or a move to
child 1 leaves node 2's subtree unchanged apart from removing position t; a move to child 2
leaves node 1's. A maximal block of free steps needs all its path positions to hold v at
its top step; a move to child 1 needs a copy at node 1 (l >= 1), a move to child 2 needs
none in node 1's subtree (l = 0); position t holds the moved key, not a copy. Copies are
closed under parents, so below the child the sift follows them while its subtree holds two
or more. The run charge is the least extra over every consistent sequence. Worked example,
[2, 6], run 7..3, one branch: free steps 7 and 6 need {7, 3, 1} and {6, 2}, so l = 3, and
step 5 must move to child 1 (cost 2), leaving a copy at node 2; step 4 would need {4, 1}
with only 2 copies, one of them at node 2, so it must descend too (cost 1). Every branch
costs at least 3: charge 3, bound 21, the enumerated minimum (D2.11: 2). [6, 6] at n = 12 is the smallest size where following the copies below
the child adds to the child-level charge (36 -> 38, the heap-enumerated minimum).

Exact minimum (derived): every build sift-down at node i costs at least children(i, n), and
an input that is already a heap costs exactly that, so the least total is the shape build
minimum plus the least extraction cost over heaps of the multiset. Heaps are enumerated
below for n <= 9.

The derivations are the coding assistant's and have not been reviewed by a person. These
tests establish that the implementation, the independent audit and the bounded
enumeration agree, not that the derivations are true. Enumeration here is limited to
n <= 7 for every arrangement, n <= 9 for every heap (single multisets to n = 12), and the
rows' own enumeration to n <= 8.
"""

from __future__ import annotations

import copy
import itertools
from typing import Any

import pytest

from persistence.reproduction import REPRODUCED_COMPARISON
from science.heap_sort_comparisons import (
    HEAP_ASSUMPTIONS,
    HEAP_BOUND_VERSION,
    HEAP_KEY_BOUND_VERSION,
    heap_comparison_bounds,
    heap_forced_steps,
    heap_forced_windows,
    heap_key_bounds,
    heap_run_charges,
    heap_shape_bounds,
)
from science.independent_validation import (
    audit_duplicate_bound_row,
    canonical_fingerprint,
    hand_duplicate_bounds,
    hand_duplicate_extremes,
    hand_heap_forced_steps,
    hand_heap_sort_counts,
    hand_heap_windows,
)
from science.physics_workflow import _derived_conclusions, _unresolved_bounds
from test_cross_algorithm_reproduction import _row, _stored
from test_duplicate_key_sorting import _graph, _heap, _rows, _set, _sorting
from test_heap_sort_comparisons import _HEAP
from test_sorting_comparisons import _RUN

_HEAP_OUTPUT = "heap_sort_comparisons"
_ENUMERATION_LIMIT = 7
_HEAP_LIMIT = 12


def _compositions(n: int) -> list[list[int]]:
    if n == 0:
        return [[]]
    return [[first, *rest] for first in range(1, n + 1) for rest in _compositions(n - first)]


def _children(node: int, size: int) -> int:
    return sum(1 for child in (2 * node + 1, 2 * node + 2) if child < size)


def _true_minimum(counts: list[int]) -> int:
    assert sum(counts) <= _ENUMERATION_LIMIT + 1
    return hand_duplicate_extremes(_HEAP_OUTPUT, tuple(counts))["minimum"]


                                                                                                  


def test_distinct_keys_recover_the_d2_6_derived_forced_term() -> None:
    for n in range(2, 65):
        bounds = heap_key_bounds([1] * n)
        assert heap_forced_steps([1] * n) == list(range(3, n))
        assert bounds["minimum"] == heap_shape_bounds(n)["minimum"] + max(0, 2 * n - 13)
        assert bounds["minimum"] <= heap_comparison_bounds(n)["minimum"]
        assert bounds["maximum"] == heap_shape_bounds(n)["maximum"]


def test_all_equal_keys_force_nothing_and_give_the_attained_shape_minimum() -> None:
    for n in range(2, 65):
        assert heap_forced_steps([n]) == []
        assert heap_key_bounds([n]) == heap_shape_bounds(n)
    for n in range(2, _ENUMERATION_LIMIT + 1):
        assert _true_minimum([n]) == heap_shape_bounds(n)["minimum"]


def test_worked_example_of_two_copies_of_four_keys() -> None:
    assert heap_forced_steps([2, 2, 2, 2]) == [3, 5, 7]
    assert heap_key_bounds([2, 2, 2, 2]) == {"minimum": 20, "maximum": 29}
    assert _true_minimum([2, 2, 2, 2]) == 20


@pytest.mark.parametrize(
    ("counts", "steps", "minimum"),
    [
        ([1, 1], [], 1),
        ([1, 1, 1, 1], [3], 6),
        ([2, 2], [3], 6),
        ([1, 1, 2], [3], 6),
        ([1, 1, 1, 1, 1, 1, 1], [3, 4, 5, 6], 16),
        ([1, 1, 1, 1, 3], [3, 4, 5], 15),
    ],
)
def test_small_multisets_against_hand_and_enumerated_counts(counts: list[int], steps: list[int], minimum: int) -> None:
                                                                                                         
    assert heap_forced_steps(counts) == hand_heap_forced_steps(counts) == steps
    expected = heap_shape_bounds(sum(counts))["minimum"] + sum(_children(2, step) for step in steps)
    assert heap_key_bounds(counts)["minimum"] == expected == minimum
    assert _true_minimum(counts) >= minimum


def test_production_and_hand_bounds_agree_on_every_composition_up_to_twelve() -> None:
    for n in range(2, 13):
        for counts in _compositions(n):
            assert heap_forced_steps(counts) == hand_heap_forced_steps(counts)
            assert heap_key_bounds(counts) == hand_duplicate_bounds(_HEAP_OUTPUT, counts)


def test_every_arrangement_up_to_seven_reaches_the_d2_11_minimum_and_d2_9_leaves_known_gaps() -> None:
                                                                                                                          
    loose: dict[int, list[list[int]]] = {}
    for n in range(2, _ENUMERATION_LIMIT + 1):
        for counts in _compositions(n):
            extremes = hand_duplicate_extremes(_HEAP_OUTPUT, tuple(counts))
            bounds = heap_key_bounds(counts)
            assert extremes["status"] == "verified"
            assert bounds["minimum"] == extremes["minimum"] and extremes["maximum"] <= bounds["maximum"]
            if _d2_9_minimum(counts) != extremes["minimum"]:
                assert extremes["minimum"] == _d2_9_minimum(counts) + 1
                loose.setdefault(n, []).append(counts)
    assert set(loose) == {6, 7}
    assert loose[6] == [[1, 1, 3, 1], [1, 1, 4], [2, 3, 1], [2, 4]]
    assert loose[7] == [[1, 1, 3, 1, 1], [1, 1, 3, 2], [1, 1, 4, 1], [1, 1, 5], [2, 3, 1, 1], [2, 3, 2], [2, 4, 1], [2, 5]]


                                                                                                                   


def _heaps(counts: list[int]) -> Any:
    """Every max-heap arrangement of the multiset, filled position by position."""
    size, remaining, items = sum(counts), list(counts), []

    def extend() -> Any:
        if len(items) == size:
            yield list(items)
            return
        cap = items[(len(items) - 1) // 2] if items else len(counts) - 1
        for key in range(cap, -1, -1):
            if remaining[key]:
                remaining[key] -= 1
                items.append(key)
                yield from extend()
                items.pop()
                remaining[key] += 1

    yield from extend()


def _heap_minimum(counts: list[int]) -> int:
    assert sum(counts) <= _HEAP_LIMIT
    return min(hand_heap_sort_counts(heap)[_HEAP_OUTPUT] for heap in _heaps(counts))


def _d2_8_minimum(counts: list[int]) -> int:
    return heap_shape_bounds(sum(counts))["minimum"] + sum(_children(2, step) for step in heap_forced_steps(counts))


def _right_nodes(size: int) -> int:
    count = 0
    for position in range(1, size):
        while position > 2:
            position = (position - 1) // 2
        count += position == 2
    return count


def _left_charge(counts: list[int]) -> Any:
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    return lambda run: min(
        _children(1 if keys[:step].count(keys[step - 1]) > _right_nodes(step) else 2, step) for step in run
    )


def _d2_9_minimum(counts: list[int]) -> int:
    return _window_minimum(counts, lambda c, p: c < p, lambda run: min(_children(2, step) for step in run))


def _d2_10_minimum(counts: list[int]) -> int:
    return _window_minimum(counts, lambda c, p: c < p, _left_charge(counts))


def _under_node_one(position: int) -> bool:
    while position > 2:
        position = (position - 1) // 2
    return position == 1


def _held_step_charges(counts: list[int], run: range, top: int | None = None) -> list[int]:
    """Step charges of a run, top step first; a step is held left by any step above it up to ``top``."""
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    top = run[-1] if top is None else top
    charges = []
    for step in reversed(run):
        held = any(_under_node_one(above) for above in range(step + 1, top + 1))
        left = held or keys[:step].count(keys[step - 1]) > _right_nodes(step)
        charges.append(_children(1 if left else 2, step))
    return charges


def _held_charge(counts: list[int]) -> Any:
    return lambda run: min(_held_step_charges(counts, run))


def _d2_11_minimum(counts: list[int]) -> int:
    return _window_minimum(counts, lambda c, p: c < p, _held_charge(counts))


def test_least_count_over_heaps_equals_the_least_count_over_arrangements() -> None:
    for n in range(2, 7):
        for counts in _compositions(n):
            assert _heap_minimum(counts) == _true_minimum(counts)
    assert _heap_minimum([4, 4]) == _true_minimum([4, 4]) == 20


def test_node_two_subtree_sizes() -> None:
                                                                          
    assert [_right_nodes(size) for size in range(1, 16)] == [0, 0, 1, 1, 1, 2, 3, 3, 3, 3, 3, 4, 5, 6, 7]


def _version_gaps(n: int) -> dict[str, dict[int, int]]:
    gaps: dict[str, dict[int, int]] = {"d2.8": {}, "d2.9": {}, "d2.10": {}, "d2.11": {}, "d2.12": {}}
    for counts in _compositions(n):
        exact = _heap_minimum(counts)
        values = {
            "d2.8": _d2_8_minimum(counts),
            "d2.9": _d2_9_minimum(counts),
            "d2.10": _d2_10_minimum(counts),
            "d2.11": _d2_11_minimum(counts),
            "d2.12": heap_key_bounds(counts)["minimum"],
        }
        assert values["d2.8"] <= values["d2.9"] <= values["d2.10"] <= values["d2.11"] <= values["d2.12"] <= exact, counts
        for version, value in values.items():
            gaps[version][exact - value] = gaps[version].get(exact - value, 0) + 1
    return gaps


def test_gaps_at_eight_for_each_bound_version() -> None:
                                                          
    assert _version_gaps(8) == {
        "d2.8": {0: 86, 1: 14, 2: 24, 3: 4},
        "d2.9": {0: 86, 1: 38, 3: 4},
        "d2.10": {0: 108, 1: 20},
        "d2.11": {0: 124, 1: 4},
        "d2.12": {0: 128},
    }


def test_gaps_at_nine_for_the_last_versions() -> None:
                                                                                  
    gaps = _version_gaps(9)
    assert gaps["d2.10"] == {0: 176, 1: 56, 2: 8, 3: 16} and gaps["d2.11"] == {0: 192, 1: 40, 2: 24}
    assert gaps["d2.12"] == {0: 256}


def test_the_d2_11_loose_multisets_at_eight_are_closed_by_split_counts() -> None:
    loose = [counts for counts in _compositions(8) if _d2_11_minimum(counts) < _heap_minimum(counts)]
    assert loose == [[1, 1, 5, 1], [1, 1, 6], [2, 5, 1], [2, 6]]
    for counts in loose:
        assert _d2_11_minimum(counts) == 20 and _heap_minimum(counts) == 21 == heap_key_bounds(counts)["minimum"]
        assert heap_run_charges(counts) == [{"high": 7, "low": 3, "charge": 3}]
        assert [(w["high"], w["low"], w["charge"]) for w in heap_forced_windows(counts)] == [(7, 5, 2)]


@pytest.mark.parametrize(
    "counts",
    [[1, 1, 1, 2, 3, 1, 1], [1, 1, 1, 2, 3, 2], [1, 2, 2, 3, 1, 1], [1, 2, 2, 3, 2], [1, 7, 1, 1],
     [1, 7, 2], [2, 1, 2, 3, 1, 1], [2, 1, 2, 3, 2], [3, 2, 3, 1, 1], [3, 2, 3, 2]],
)
def test_split_counts_leave_gaps_of_one_at_ten(counts: list[int]) -> None:
                                                                                                         
    assert heap_key_bounds(counts)["minimum"] + 1 == _heap_minimum(counts)


def test_following_copies_below_the_child_first_matters_at_twelve() -> None:
    assert heap_run_charges([6, 6]) == [{"high": 11, "low": 7, "charge": 8}]
    assert _brute_bound([6, 6], _child_cost) == 36 and _brute_bound([6, 6], _follow_cost) == 38
    assert heap_key_bounds([6, 6])["minimum"] == 38 == _heap_minimum([6, 6])
    for n in range(2, 12):
        for counts in _compositions(n):
            assert heap_key_bounds(counts)["minimum"] == _brute_bound(counts, _child_cost), counts


def _child_cost(node: int, copies: int, step: int) -> int:
    return _children(node, step)


def _room(node: int, size: int) -> int:
    return 0 if node >= size else 1 + _room(2 * node + 1, size) + _room(2 * node + 2, size)


def _follow_cost(node: int, copies: int, step: int) -> int:
    """Every split of the copies below ``node`` is tried; the sift follows a child holding a copy, left first."""
    cost = _children(node, step)
    if copies < 2:
        return cost
    left, right = 2 * node + 1, 2 * node + 2
    return cost + min(
        _follow_cost(left, k, step) if k else _follow_cost(right, copies - 1, step)
        for k in range(copies)
        if k <= _room(left, step) and copies - 1 - k <= _room(right, step)
    )


def _brute_bound(counts: list[int], cost: Any) -> int:
    """Shape minimum plus, per one-key run, the least cost over every move sequence, by depth-first search."""
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    total, high = heap_shape_bounds(len(keys))["minimum"], len(keys) - 1
    while high >= 3:
        low = high
        while low > 3 and keys[low - 2] == keys[high - 1]:
            low -= 1
        total += _brute_run(keys, high, low, cost)
        high = low - 1
    return total


def _brute_run(keys: list[int], high: int, low: int, cost: Any) -> int:
    v = keys[high - 1]
    left_room = lambda t: sum(1 for p in range(1, t + 1) if _under_node_one(p))

    def block_ok(block: list[int], top_count: int) -> bool:
        union = set().union(*(_upper_path_of(step) for step in block))
        need_left = sum(1 for p in union if _under_node_one(p))
        return top_count >= need_left and keys[: block[0]].count(v) - top_count >= len(union) - need_left

    def walk(t: int, count: int, block: list[int], top_count: int) -> float:
        if t < low:
            return 0 if not block or block_ok(block, top_count) else float("inf")
        copies = keys[:t].count(v)
        if not (0 <= count <= left_room(t) and 0 <= copies - count <= t - left_room(t)):
            return float("inf")
        best = walk(t - 1, count - _under_node_one(t), block + [t], count if not block else top_count)
        if block and not block_ok(block, top_count):
            return best
        spare = left_room(t) - count if _under_node_one(t) else t - left_room(t) - (copies - count)
        if spare >= 1 and count >= 1:
            best = min(best, cost(1, count, t) + walk(t - 1, count - 1, [], 0))
        if spare >= 1 and count == 0:
            best = min(best, cost(2, copies, t) + walk(t - 1, 0, [], 0))
        return best

    return int(min(walk(high, count, [], 0) for count in range(keys[:high].count(v) + 1)))


def _upper_path_of(position: int) -> set[int]:
    nodes = set()
    while position:
        nodes.add(position)
        position = (position - 1) // 2
    return nodes


def test_production_matches_a_brute_force_search_over_move_sequences() -> None:
    for n in range(2, 11):
        for counts in _compositions(n):
            assert heap_key_bounds(counts)["minimum"] == _brute_bound(counts, _follow_cost), counts


def test_split_counts_never_lower_d2_11_and_every_window_lies_in_one_run() -> None:
    for n in range(2, 13):
        for counts in _compositions(n):
            runs = heap_run_charges(counts)
            assert heap_key_bounds(counts)["minimum"] >= _d2_11_minimum(counts), counts
            for window in heap_forced_windows(counts):
                [run] = [run for run in runs if run["low"] <= window["low"] <= window["high"] <= run["high"]]
                inside = [w for w in heap_forced_windows(counts) if run["low"] <= w["low"] and w["high"] <= run["high"]]
                assert run["charge"] >= sum(w["charge"] for w in inside)


def test_all_equal_and_distinct_keys_keep_their_bounds() -> None:
    for n in range(2, 65):
        assert heap_run_charges([n]) == [] and heap_key_bounds([n]) == heap_shape_bounds(n)
        assert heap_key_bounds([1] * n)["minimum"] == heap_shape_bounds(n)["minimum"] + max(0, 2 * n - 13)


def test_charging_a_move_to_child_2_like_one_to_child_1_exceeds_the_true_minimum() -> None:
                                                                                           
    assert _true_minimum([1, 1, 1, 1, 1]) == 9 == heap_key_bounds([1, 1, 1, 1, 1])["minimum"]
    assert _brute_bound([1, 1, 1, 1, 1], lambda node, k, t: _children(1, t)) == 10


def test_two_copies_of_four_keys_are_closed_by_the_held_left_step() -> None:
                                                                                                                    
                                                                                                              
    assert heap_forced_steps([4, 4]) == [5] and _d2_8_minimum([4, 4]) == 18 and _d2_9_minimum([4, 4]) == 19
    assert _d2_10_minimum([4, 4]) == 19
    assert heap_forced_windows([4, 4]) == [
        {"high": 7, "low": 6, "copies": 3, "path_positions": 5, "left_steps": [], "held_left_steps": [6], "charge": 2}
    ]
    assert (7, 6, 3, 5, (), (6,), 2) in hand_heap_windows([4, 4])
    assert heap_key_bounds([4, 4]) == {"minimum": 20, "maximum": 29} and _heap_minimum([4, 4]) == _true_minimum([4, 4]) == 20


def test_smallest_multisets_raised_by_the_held_left_step() -> None:
    raised = {n: [c for c in _compositions(n) if _d2_11_minimum(c) > _d2_10_minimum(c)] for n in range(2, 9)}
    assert all(not raised[n] for n in range(2, 8))
    assert len(raised[8]) == 16 and [4, 4] in raised[8] and [1, 1, 1, 1, 4] in raised[8]
    for counts in raised[8]:
        assert _d2_11_minimum(counts) == _d2_10_minimum(counts) + 1 == _heap_minimum(counts)
        assert [(w["high"], w["low"], w["held_left_steps"], w["charge"]) for w in heap_forced_windows(counts)][0] == (7, 6, [6], 2)


@pytest.mark.parametrize(
    ("counts", "reason"),
    [
        ([3, 5], "run 7..6 as in [4, 4], step 6 held left, but both steps are already left-forced"),
        ([2, 6], "run 7..5 held left at 6 and 5, all already left-forced; still 1 below the minimum"),
        ([1, 7], "run 7..4 held left at 6..4, but step 4 pays only children(1, 4) = 1 either way"),
        ([5, 3], "the chosen runs 7..7 and 6..6 have one step, so nothing above is held"),
        ([7, 1], "no run must descend"),
    ],
)
def test_similar_multisets_that_the_held_left_step_does_not_raise(counts: list[int], reason: str) -> None:
    assert _d2_11_minimum(counts) == _d2_10_minimum(counts), reason
    assert heap_key_bounds(counts)["minimum"] <= _heap_minimum(counts)


@pytest.mark.parametrize(
    ("counts", "windows", "d2_9", "minimum", "exact"),
    [
        ([2, 4], [(5, 4, 3, 4, [5, 4], [], 1)], 12, 13, 13),
        ([1, 1, 3, 1], [(5, 4, 3, 4, [5, 4], [], 1)], 12, 13, 13),
        ([2, 5], [(5, 4, 3, 4, [5, 4], [], 1)], 15, 16, 16),
        ([1, 1, 5], [(5, 4, 3, 4, [5, 4], [], 1)], 15, 16, 16),
        ([2, 6], [(7, 5, 5, 6, [7, 6, 5], [6, 5], 2)], 18, 20, 21),
        ([1, 7], [(7, 4, 6, 7, [7, 6, 5, 4], [6, 5, 4], 1)], 18, 19, 19),
        ([3, 5], [(7, 6, 4, 5, [7, 6], [6], 2)], 19, 20, 20),
        ([2, 2, 2, 2], [(7, 7, 1, 3, [], [], 2)], 20, 20, 20),
        ([1, 1, 1, 1, 1, 1, 1, 1], [(7, 7, 1, 3, [], [], 2), (6, 6, 1, 2, [], [], 1)], 21, 21, 21),
    ],
)
def test_known_multisets_at_six_to_eight(counts: list[int], windows: list[tuple[Any, ...]], d2_9: int, minimum: int, exact: int) -> None:
    listed = [tuple(window.values()) for window in heap_forced_windows(counts)]
    assert listed == windows
    assert {(*window[:4], tuple(window[4]), tuple(window[5]), window[6]) for window in listed} <= set(hand_heap_windows(counts))
    assert _d2_9_minimum(counts) == d2_9 and _d2_11_minimum(counts) == minimum and _heap_minimum(counts) == exact
    assert heap_key_bounds(counts)["minimum"] == exact


def test_left_forcing_needs_strictly_more_copies_than_node_two_holds() -> None:
                                                                                              
    assert _d2_10_minimum([1, 1, 1, 1, 1]) == 9 == _true_minimum([1, 1, 1, 1, 1])
                                                                                                            
    assert heap_forced_windows([2, 4])[0]["left_steps"] == [5, 4]


def test_held_left_steps_follow_a_higher_step_under_node_one() -> None:
                                                                           
    assert [p for p in range(3, 15) if _under_node_one(p)] == [3, 4, 7, 8, 9, 10]
    assert heap_forced_windows([1, 1, 1, 1, 4])[0]["held_left_steps"] == [6]
                                                                                 
    assert heap_forced_windows([5, 5])[0]["held_left_steps"] == [8]
    for n in range(2, 13):
        for counts in _compositions(n):
            windows = heap_forced_windows(counts)
            assert heap_shape_bounds(n)["minimum"] + sum(w["charge"] for w in windows) == _d2_11_minimum(counts)
            for window in windows:
                assert window["high"] not in window["held_left_steps"]


def test_d2_11_never_lowers_d2_10_and_reduces_to_it_for_distinct_or_equal_keys() -> None:
    for n in range(2, 13):
        for counts in _compositions(n):
            assert heap_key_bounds(counts)["minimum"] >= _d2_10_minimum(counts) >= _d2_9_minimum(counts) >= _d2_8_minimum(counts)
    for n in range(2, 65):
        assert all(
            window["low"] == window["high"] and window["left_steps"] == window["held_left_steps"] == []
            for window in heap_forced_windows([1] * n)
        )
        assert heap_forced_windows([n]) == []
        assert heap_key_bounds([1] * n)["minimum"] == _d2_10_minimum([1] * n)


                                                                                                         


def _forced_minimum(counts: list[int], forced: Any, node: int = 2) -> int:
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    total = heap_shape_bounds(len(keys))["minimum"]
    for size in range(3, len(keys)):
        multiplicity = keys[:size].count(keys[size - 1])
        if forced(multiplicity, (size + 1).bit_length() - 1):
            total += _children(node, size)
    return total


@pytest.mark.parametrize(
    ("name", "counts", "candidate", "true_minimum"),
    [
        ("forced when multiplicity <= depth", [1, 1, 1, 1, 2, 1], lambda c: _forced_minimum(c, lambda m, d: m <= d), 15),
        ("every step forced", [1, 1, 1, 1, 2, 1], lambda c: _forced_minimum(c, lambda m, d: True), 15),
        ("child 1 charged", [1, 1, 1, 1, 1], lambda c: _forced_minimum(c, lambda m, d: m < d, node=1), 9),
        ("d2.6 minimum", [1, 1, 1, 1, 2, 1], lambda c: heap_comparison_bounds(sum(c))["minimum"], 15),
    ],
)
def test_stronger_candidates_exceed_the_true_minimum(name: str, counts: list[int], candidate: Any, true_minimum: int) -> None:
    assert _true_minimum(counts) == true_minimum
    assert candidate(counts) == true_minimum + 1, name
    assert heap_key_bounds(counts)["minimum"] <= true_minimum


def _window_minimum(counts: list[int], qualifies: Any, charge: Any) -> int:
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    best = [0] * max(len(keys), 3)
    for high in range(3, len(keys)):
        best[high] = best[high - 1]
        copies, covered = keys[:high].count(keys[high - 1]), set()
        for low in range(high, 2, -1):
            if keys[low - 1] != keys[high - 1]:
                break
            node = low
            while node:
                covered.add(node)
                node = (node - 1) // 2
            if qualifies(copies, len(covered)):
                best[high] = max(best[high], charge(range(low, high + 1)) + best[low - 1])
    return heap_shape_bounds(len(keys))["minimum"] + (best[-1] if len(keys) > 3 else 0)


@pytest.mark.parametrize(
    ("name", "counts", "qualifies", "charge", "true_minimum"),
    [
        ("runs with copies <= positions", [1, 1, 1, 1, 2, 1], lambda c, p: c <= p, lambda r: min(_children(2, s) for s in r), 15),
        ("largest child count in the run", [1, 1, 1, 1, 2, 1], lambda c, p: c < p, lambda r: max(_children(2, s) for s in r), 15),
        ("node 1's children in the run", [1, 1, 1, 1, 1], lambda c, p: c < p, lambda r: min(_children(1, s) for s in r), 9),
        (
            "left when copies >= node 2's subtree",
            [1, 1, 1, 1, 1],
            lambda c, p: c < p,
            lambda r: min(_children(1 if 1 >= _right_nodes(s) else 2, s) for s in r),
            9,
        ),
    ],
)
def test_stronger_window_candidates_exceed_the_true_minimum(name: str, counts: list[int], qualifies: Any, charge: Any, true_minimum: int) -> None:
    assert _true_minimum(counts) == true_minimum
    assert _window_minimum(counts, qualifies, charge) == true_minimum + 1, name
    assert _d2_9_minimum(counts) <= heap_key_bounds(counts)["minimum"] <= true_minimum


def _two_steps(charges: list[int]) -> int:
    return min(a + b for a, b in zip(charges, charges[1:])) if len(charges) > 1 else charges[0]


@pytest.mark.parametrize(
    ("name", "counts", "charge", "candidate", "true_minimum"),
    [
        ("costliest held-left step of the run", [1, 1, 2, 1], lambda c: lambda r: max(_held_step_charges(c, r)), 10, 9),
        ("first descent and the next step both charged", [1, 1, 2, 1], lambda c: lambda r: _two_steps(_held_step_charges(c, r)), 10, 9),
        (
            "held left by every later step, not only the run's",
            [1] * 8,
            lambda c: lambda r: min(_held_step_charges(c, r, top=sum(c) - 1)),
            25,
            21,
        ),
    ],
)
def test_stronger_held_left_candidates_exceed_the_true_minimum(
    name: str, counts: list[int], charge: Any, candidate: int, true_minimum: int
) -> None:
                                                                                                           
    assert _true_minimum(counts) == true_minimum
    assert _window_minimum(counts, lambda c, p: c < p, charge(counts)) == candidate, name
    assert heap_key_bounds(counts)["minimum"] <= true_minimum


                                                                                                     


def test_row_binds_versions_fingerprint_and_tie_rule() -> None:
    record = _heap(8, 8, 3, 2)
    row = _rows(record)[_HEAP_OUTPUT]
    assert row["bound_version"] == HEAP_KEY_BOUND_VERSION == "d2.12"
    assert row["forced_windows"] == heap_forced_windows([2, 2, 2, 2])
    assert row["run_charges"] == heap_run_charges([2, 2, 2, 2]) == [{"high": 7, "low": 7, "charge": 2}]
    assert row["operation_version"] == record["provenance"]["simulator_version"] == "d2.4"
    assert row["input_fingerprint"] == canonical_fingerprint([1, 0, 0, 2, 2, 1, 3, 3])
    assert row["tie_rule"].startswith("a[2i+2] > a[2i+1] and a[child] > a[i]")
    assert row["bound_status"] == {"minimum": "derived", "maximum": "derived"}
    for output, sorting_row in _rows(_sorting(8, 8, 3, 2)).items():
        assert sorting_row["operation_version"] == "d2.1" and sorting_row["bound_version"] == "d2.12"
        assert not {"shape_bounds", "forced_steps", "forced_windows", "run_charges"} & set(sorting_row), output


def test_two_copies_of_four_keys_row_now_attains_its_minimum_but_not_its_maximum() -> None:
    record = _heap(8, 8, None, 4)
    row = _rows(record)[_HEAP_OUTPUT]
    assert row["key_counts"] == [4, 4] and row["forced_steps"] == [5]
    assert row["forced_windows"] == [_WINDOW]
    assert (row["minimum"], row["finite_verification"]["minimum"]) == (20, 20)
    assert row["attainment"]["minimum"]["witness"] == "exhaustive_extremiser"
    assert row["attainment_status"] == {"minimum": "attained", "maximum": "not_attained_by_enumeration"}
    assert row["finite_bound_attainment"] == {"minimum": True, "maximum": False} and row["independent_check"] == "matched"
    assert [item for item in _unresolved_bounds([row]) if " minimum " in item] == []
    [text] = [item for item in _unresolved_bounds([row]) if " maximum " in item]
    assert text == (
        "Unresolved: the derived maximum bound 29 for heap_sort_comparisons is not reached by this multiset of keys; "
        "enumerating every arrangement at n = 8 gives 27. A tighter key-dependent bound is not established; "
        "the enumeration settles this n only."
    )


def test_every_family_heap_row_up_to_eight_attains_its_minimum() -> None:
                                                                                         
    for n in range(4, 9):
        for repeat in range(2, n + 1):
            row = _rows(_heap(n, n, None, repeat))[_HEAP_OUTPUT]
            assert row["attainment_status"]["minimum"] == "attained", (n, repeat)


def test_enumeration_limit_boundary() -> None:
    assert hand_duplicate_extremes(_HEAP_OUTPUT, (2, 2, 2, 2))["status"] == "verified"
    assert hand_duplicate_extremes(_HEAP_OUTPUT, (2, 2, 2, 2, 1)) == {
        "method": "exhaustive_multiset_arrangements", "status": "not_run", "limit": 8
    }
    row = _rows(_heap(9, 9, None, 2))[_HEAP_OUTPUT]
    assert row["finite_verification"]["status"] == "not_run" and row["finite_bound_attainment"] is None
    assert row["attainment"]["minimum"] is None and row["attainment_status"]["minimum"] == "not_established"
    assert row["independent_check"] == "matched"
    [text] = [item for item in _unresolved_bounds([row]) if " minimum " in item]
    assert text.startswith("Unresolved: no derivation or witness here shows whether heap_sort_comparisons reaches")


def test_wording_separates_derivation_from_finite_evidence() -> None:
    row = _rows(_heap(8, 8, 3, 2))[_HEAP_OUTPUT]
    assert "the d2.6 searched gap assumes distinct keys and is not applied" in row["derivation"]
    assert "not a proof" in row["scope"] and "not been reviewed" in row["scope"]
    for text in (row["derivation"], row["scope"]):
        assert "proven" not in text.lower() and "universal" not in text.lower()


                                                                                    


def _other_minimiser(row: dict[str, Any]) -> list[int]:
    first = row["attainment"]["minimum"]["values"]
    for values in sorted(set(itertools.permutations(sorted(first)))):
        values = list(values)
        if values != first and hand_heap_sort_counts(values)[_HEAP_OUTPUT] == row["minimum"]:
            return values
    raise AssertionError("no second minimiser")


def _replace_minimum_witness(row: dict[str, Any]) -> None:
    values = _other_minimiser(row)
    row["attainment"]["minimum"].update(values=values, witness_fingerprint=canonical_fingerprint(values))


def _drop_minimum_certificate(row: dict[str, Any]) -> None:
                                                                                                               
    row["attainment"]["minimum"] = None
    row["attainment_status"]["minimum"] = "not_attained_by_enumeration"


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_set(("forced_steps",), [3, 5, 6, 7]), "reference_mismatch"),
        (_set(("forced_steps",), [3, 7]), "reference_mismatch"),
        (_set(("shape_bounds", "minimum"), 17), "reference_mismatch"),
        (_set(("minimum",), 21), "reference_mismatch"),
        (_set(("tie_rule",), "a[2i+2] >= a[2i+1] and a[child] >= a[i]"), "inconsistent_metadata"),
        (_set(("operation_version",), "d2.1"), "unsupported"),
        (_set(("bound_version",), HEAP_BOUND_VERSION), "unsupported"),
        (_set(("bound_status", "minimum"), "proven_attained"), "overstated"),
        (_set(("bound_status", "maximum"), "finitely_verified"), "overstated"),
        (_set(("input_fingerprint",), "0" * 64), "reference_mismatch"),
        (_replace_minimum_witness, "reference_mismatch"),
        (_set(("attainment", "minimum", "witness"), "non_increasing"), "reference_mismatch"),
        (_set(("attainment_status", "minimum"), "not_attained_by_enumeration"), "inconsistent_metadata"),
        (_drop_minimum_certificate, "inconsistent_metadata"),
        (lambda row: row.pop("forced_steps"), "malformed"),
        (lambda row: row.pop("bound_version"), "unsupported"),
    ],
)
def test_tampered_key_bound_rows_are_rejected(edit: Any, code: str) -> None:
    record = _heap(8, 8, 3, 2)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    edit(row)
    assert audit_duplicate_bound_row(row, record)["code"] == code


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (lambda r: r["provenance"].update(simulator_version="d2.5"), "inconsistent_metadata"),
        (lambda r: r.update(assumptions=list(HEAP_ASSUMPTIONS)), "inconsistent_metadata"),
        (lambda r: r.update(model="sorting_comparisons"), "inconsistent_metadata"),
        (lambda r: r["counts"].update(heap_sort_comparisons=28), "reference_mismatch"),
        (lambda r: r["inputs"]["key_repeat"].update(value=3), "reference_mismatch"),
        (lambda r: r.pop("inputs"), "missing_inputs"),
    ],
)
def test_rows_are_rejected_against_a_tampered_record(edit: Any, code: str) -> None:
    record = _heap(8, 8, 3, 2)
    row = _rows(record)[_HEAP_OUTPUT]
    forged = copy.deepcopy(record)
    edit(forged)
    assert audit_duplicate_bound_row(row, forged)["code"] == code


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_set(("attainment_status", "maximum"), "not_established"), "inconsistent_metadata"),
        (_set(("attainment_status", "maximum"), "attained"), "overstated"),
        (_set(("finite_bound_attainment", "maximum"), True), "overstated"),
        (_set(("maximum",), 27), "reference_mismatch"),
        (_set(("minimum",), 19), "reference_mismatch"),
        (_set(("attainment_status", "minimum"), "not_attained_by_enumeration"), "inconsistent_metadata"),
    ],
)
def test_tampered_not_tight_rows_are_rejected(edit: Any, code: str) -> None:
    record = _heap(8, 8, None, 4)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    edit(row)
    assert audit_duplicate_bound_row(row, record)["code"] == code


def test_unsupported_universal_attainment_beyond_the_enumeration_limit_is_rejected() -> None:
    record = _heap(9, 9, None, 2)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    values = [key // 2 for key in range(9)]
    for status in ("attained", "not_attained_by_enumeration"):
        claimed = copy.deepcopy(row)
        claimed["attainment_status"]["minimum"] = status
        assert audit_duplicate_bound_row(claimed, record)["status"] == "rejected"
    claimed = copy.deepcopy(row)
    claimed["attainment"]["minimum"] = {
        "witness": "exhaustive_extremiser", "values": values, "witness_fingerprint": canonical_fingerprint(values),
        "witness_comparisons": row["minimum"], "equals_bound": True,
    }
    claimed["attainment_status"]["minimum"] = "attained"
    assert audit_duplicate_bound_row(claimed, record)["code"] == "reference_mismatch"


_WINDOW = {"high": 7, "low": 6, "copies": 3, "path_positions": 5, "left_steps": [], "held_left_steps": [6], "charge": 2}


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_set(("forced_windows",), []), "reference_mismatch"),
        (_set(("forced_windows", 0, "charge"), 1), "reference_mismatch"),
        (_set(("forced_windows", 0, "charge"), 3), "reference_mismatch"),
        (_set(("forced_windows", 0, "held_left_steps"), []), "reference_mismatch"),
        (_set(("forced_windows", 0, "held_left_steps"), [7, 6]), "reference_mismatch"),
        (_set(("forced_windows", 0, "held_left_steps"), [6, 6]), "reference_mismatch"),
        (_set(("forced_windows", 0, "held_left_steps"), ["6"]), "malformed"),
        (_set(("forced_windows", 0, "held_left_steps"), 6), "malformed"),
        (lambda row: row["forced_windows"][0].pop("held_left_steps"), "malformed"),
        (lambda row: row["forced_windows"][0].update(excluded_steps=[]), "malformed"),
        (
            lambda row: row["forced_windows"][0].update(held_left_steps=[], charge=1, left_steps=[]) or row.update(minimum=19),
            "reference_mismatch",
        ),
        (_set(("forced_windows", 0, "copies"), 4), "reference_mismatch"),
        (_set(("forced_windows", 0, "path_positions"), 4), "reference_mismatch"),
        (_set(("forced_windows", 0, "low"), 5), "reference_mismatch"),
        (_set(("forced_windows",), [_WINDOW, _WINDOW]), "reference_mismatch"),
        (_set(("forced_windows", 0, "charge"), True), "malformed"),
        (lambda row: row["forced_windows"][0].update(steps=[7, 6]), "malformed"),
        (_set(("forced_windows", 0, "left_steps"), [7]), "reference_mismatch"),
        (_set(("forced_windows", 0, "left_steps"), None), "malformed"),
        (lambda row: row.pop("forced_windows"), "malformed"),
        (_set(("minimum",), 18), "reference_mismatch"),
        (_set(("bound_version",), "d2.8"), "unsupported"),
        (_set(("bound_version",), "d2.10"), "unsupported"),
    ],
)
def test_tampered_forced_windows_are_rejected(edit: Any, code: str) -> None:
    record = _heap(8, 8, None, 4)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    assert row["forced_windows"] == [_WINDOW] and audit_duplicate_bound_row(row, record)["status"] == "matched"
    edit(row)
    assert audit_duplicate_bound_row(row, record)["code"] == code


def test_listed_windows_must_keep_one_key_and_run_downward() -> None:
    record = _heap(9, 9, None, 7)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    assert row["key_counts"] == [7, 2]
    assert row["forced_windows"] == [
        {"high": 8, "low": 8, "copies": 1, "path_positions": 3, "left_steps": [], "held_left_steps": [], "charge": 2}
    ]
                                                                                                
    row["forced_windows"] = [
        {"high": 8, "low": 7, "copies": 1, "path_positions": 4, "left_steps": [], "held_left_steps": [7], "charge": 2}
    ]
    assert audit_duplicate_bound_row(row, record)["code"] == "reference_mismatch"
    record = _heap(8, 8, None, 5)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    assert [window["high"] for window in row["forced_windows"]] == [7, 6] and audit_duplicate_bound_row(row, record)["status"] == "matched"
    row["forced_windows"].reverse()
    assert audit_duplicate_bound_row(row, record)["code"] == "reference_mismatch"


@pytest.mark.parametrize(
    ("left_steps", "code"),
    [([9], None), ([], "reference_mismatch"), ([9, 8], "reference_mismatch"), ([8], "reference_mismatch"), (["9"], "malformed"), ([True], "malformed")],
)
def test_left_steps_are_rechecked_against_the_multiset(left_steps: list[Any], code: str | None) -> None:
                                                                                                          
    record = _heap(10, 10, None, 5)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    assert row["forced_windows"][0] == {
        "high": 9, "low": 8, "copies": 4, "path_positions": 5, "left_steps": [9], "held_left_steps": [8], "charge": 2
    }
    row["forced_windows"][0]["left_steps"] = left_steps
    assert audit_duplicate_bound_row(row, record)["code"] == code


@pytest.mark.parametrize(
    ("held", "code"),
    [([8], None), ([], "reference_mismatch"), ([9, 8], "reference_mismatch"), ([9], "reference_mismatch"), ([True], "malformed")],
)
def test_held_left_steps_are_rechecked_against_the_run(held: list[Any], code: str | None) -> None:
    # [5, 5] at n = 10, run 9..8: step 9 is under node 1 (9 -> 4 -> 1), so step 8 is held; the top step never is.
    record = _heap(10, 10, None, 5)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    row["forced_windows"][0]["held_left_steps"] = held
    assert audit_duplicate_bound_row(row, record)["code"] == code


_RUN_CHARGE = {"high": 9, "low": 6, "charge": 5}


@pytest.mark.parametrize(
    ("edit", "code"),
    [
        (_set(("run_charges", 0, "charge"), 4), "reference_mismatch"),
        (_set(("run_charges", 0, "charge"), 6), "reference_mismatch"),
        (_set(("run_charges", 0, "low"), 7), "reference_mismatch"),
        (_set(("run_charges",), []), "reference_mismatch"),
        (_set(("run_charges",), [_RUN_CHARGE, _RUN_CHARGE]), "reference_mismatch"),
        (_set(("run_charges",), [_RUN_CHARGE, {"high": 5, "low": 3, "charge": 0}]), "reference_mismatch"),
        (_set(("run_charges", 0, "charge"), True), "malformed"),
        (_set(("run_charges", 0, "charge"), "5"), "malformed"),
        (lambda row: row["run_charges"][0].update(copies=4), "malformed"),
        (lambda row: row["run_charges"][0].pop("low"), "malformed"),
        (_set(("run_charges",), None), "malformed"),
        (lambda row: row.pop("run_charges"), "malformed"),
        (lambda row: row.update(minimum=row["minimum"] - 1), "reference_mismatch"),
        (_set(("bound_version",), "d2.11"), "unsupported"),
    ],
)
def test_tampered_run_charges_are_rejected(edit: Any, code: str) -> None:
                                                                                                                    
    record = _heap(10, 10, None, 5)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    assert row["run_charges"] == [_RUN_CHARGE] and audit_duplicate_bound_row(row, record)["status"] == "matched"
    edit(row)
    assert audit_duplicate_bound_row(row, record)["code"] == code


def test_windows_are_checked_against_the_d2_11_total_not_the_d2_12_minimum() -> None:
                                                                                                                        
    record = _heap(8, 8, None, 4)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    assert sum(w["charge"] for w in row["forced_windows"]) == 2 == sum(r["charge"] for r in row["run_charges"])
    row["forced_windows"][0]["charge"] = 3
    assert audit_duplicate_bound_row(row, record)["code"] == "reference_mismatch"


def test_every_window_keeps_one_maximum_across_its_run() -> None:
    for n in range(2, 11):
        for counts in _compositions(n):
            keys = [key for key, count in enumerate(counts) for _ in range(count)]
            for window in heap_forced_windows(counts):
                assert len({keys[index] for index in range(window["low"] - 1, window["high"])}) == 1, counts


def test_a_d2_8_row_is_no_longer_certified() -> None:
    record = _heap(8, 8, None, 4)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    row.pop("forced_windows")
    row.update(bound_version="d2.8", minimum=18)
    decision = audit_duplicate_bound_row(row, record)
    assert (decision["status"], decision["code"]) == ("rejected", "unsupported")


def test_sorting_rows_reject_heap_only_fields() -> None:
    record = _sorting(8, 8, 3, 2)
    row = copy.deepcopy(_rows(record)["merge_sort_comparisons"])
    row["forced_steps"] = []
    assert audit_duplicate_bound_row(row, record)["code"] == "malformed"


def test_audit_recomputes_without_the_production_bound_or_generator(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [(_rows(record)[_HEAP_OUTPUT], record) for record in (_heap(8, 8, 3, 2), _heap(8, 8, None, 4), _heap(12, 6, None, 3))]
    for target in (
        "science.heap_sort_comparisons.heap_key_bounds",
        "science.heap_sort_comparisons.heap_forced_steps",
        "science.heap_sort_comparisons.heap_forced_windows",
        "science.heap_sort_comparisons.heap_run_charges",
        "science.heap_sort_comparisons._split_run_charge",
        "science.heap_sort_comparisons._descent_cost",
        "science.heap_sort_comparisons._subtree_positions",
        "science.heap_sort_comparisons._held_left_steps",
        "science.heap_sort_comparisons._run_charge",
        "science.heap_sort_comparisons._left_forced",
        "science.heap_sort_comparisons.heap_shape_bounds",
        "science.heap_sort_comparisons.heap_sort_counts",
        "science.sorting_comparisons.family_input",
        "science.sorting_comparisons.key_counts",
        "science.physics_workflow._duplicate_extremes",
        "science.physics_workflow._duplicate_extremisers",
        "science.physics_workflow._counter",
    ):
        monkeypatch.setattr(target, lambda *args: pytest.fail("called"))
    for row, record in rows:
        assert audit_duplicate_bound_row(row, record)["status"] == "matched"


                                                                                                         


def test_heap_comparison_persists_reproduces_and_rederives_the_same_row(monkeypatch: pytest.MonkeyPatch) -> None:
    service, result = _graph(monkeypatch, _HEAP)
    report = result["research_report"]
    [row] = [item for item in report["derived_conclusions"] if item["kind"] == "duplicate_key_bounds"]
    assert row["input_fingerprint"] == report["cross_algorithm"]["input_sequence_fingerprint"]
    _, artifacts = _stored(service)
    payloads = [_row(artifacts, entry["operation"])["payload"] for entry in report["cross_algorithm"]["records"]]
    [heap] = [payload for payload in payloads if payload["model"] == _HEAP_OUTPUT]
    assert [item for item in _derived_conclusions(heap) if item["kind"] == "duplicate_key_bounds"] == [row]
    assert audit_duplicate_bound_row(row, heap)["status"] == "matched"
    assert service.reproduce_cross_algorithm(_RUN, report)["status"] == REPRODUCED_COMPARISON


def test_distinct_key_heap_rows_keep_the_d2_6_bounds() -> None:
    for n in (7, 8, 12):
        [row, _] = _derived_conclusions(_heap(n, n, None, 1))
        assert row["kind"] == "per_size_bounds" and row["bound_version"] == HEAP_BOUND_VERSION == "d2.6"
        assert {end: row[end] for end in ("minimum", "maximum")} == heap_comparison_bounds(n)


def test_legacy_duplicate_rows_without_a_bound_version_are_unsupported() -> None:
    record = _heap(8, 8, 3, 2)
    row = copy.deepcopy(_rows(record)[_HEAP_OUTPUT])
    for key in ("bound_version", "operation_version", "tie_rule", "input_fingerprint", "bound_status", "shape_bounds", "forced_steps"):
        row.pop(key)
    decision = audit_duplicate_bound_row(row, record)
    assert (decision["status"], decision["code"]) == ("rejected", "unsupported")
