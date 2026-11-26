"""Bounded key-comparison counts for one fixed heap sort on the sorting input families.

Inputs are those of ``count_sorting_comparisons``: the distinct integers 0..n-1
with the first m positions reversed (``reversed_prefix``) or reversed in runs of
r positions (``reversed_runs``), integer n in 1..512, or either arrangement with
each value v replaced by the key v // g (``repeated_keys``).

The implementation is a max-heap in an array, a[0] the root and a[2i+1], a[2i+2]
the children of a[i]:

    build       bottom-up (Floyd): sift_down(i, n) for i = n//2 - 1 down to 0
    extraction  for end = n-1 down to 1: swap a[0] and a[end], then sift_down(0, end)
    sift_down(i, size)
                stop if 2i+1 >= size; the child is 2i+1, or 2i+2 if 2i+2 < size and
                a[2i+2] > a[2i+1]; stop unless a[child] > a[i]; swap them and repeat
                from the child

Counted comparisons are the key-to-key comparisons ``a[2i+2] > a[2i+1]`` and
``a[child] > a[i]``. Index and bound checks are not counted. On equal keys the
rule keeps the left child and stops at the parent; distinct-key families never
compare equal keys. The output must equal the sorted input. A count is a
property of this implementation on this input; it is not wall-clock time.
"""

from __future__ import annotations

from bisect import bisect_left
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from science.constant_acceleration import _contains_secret
from science.sorting_comparisons import (
    _CODES,
    _FIELDS,
    _MESSAGES,
    _REQUEST_ID,
    INPUT_FAMILIES,
    INPUT_FAMILY,
    REPEATED_KEYS_INPUTS,
    UNSUPPORTED_MODEL_FIELDS,
    SortingInputs,
    SortingRequest,
    _safe_request_id,
    _safe_task_id,
    request_inputs,
)

HEAP_SCHEMA_VERSION = 1
HEAP_SIMULATOR_NAME = "heap_sort_comparisons"
HEAP_SIMULATOR_VERSION = "d2.4"
HEAP_SORT_DEFINITION = (
    "max-heap, bottom-up build sift_down(i, n) for i = n//2-1..0, then swap a[0] with a[end] and sift_down(0, end) "
    "for end = n-1..1; sift_down picks 2i+2 only if a[2i+2] > a[2i+1] and swaps only if a[child] > a[i]"
)
COUNTED_COMPARISONS = "key-to-key comparisons a[2i+2] > a[2i+1] and a[child] > a[i]; index and bound checks are not counted"
HEAP_ASSUMPTIONS = (
    "Cost is the number of key-to-key comparisons made by the stated bottom-up heap sort; index checks are not counted.",
    "Inputs are the distinct integers 0..n-1 with the first m positions reversed, in runs of r positions when r is given; "
    "other input orders are outside this model.",
    "Comparison counts are not wall-clock time; hardware, memory, language, and constant factors are outside this model.",
)
HEAP_REPEATED_KEYS_ASSUMPTIONS = (
    HEAP_ASSUMPTIONS[0],
    REPEATED_KEYS_INPUTS,
    "On equal keys the heap keeps the left child because a[2i+2] > a[2i+1] is false, and stops at the parent because "
    "a[child] > a[i] is false.",
    HEAP_ASSUMPTIONS[2],
)
_WARNINGS = (
    "Counts cover this heap sort implementation on this input family only.",
    "A comparison count is not a runtime measurement and not empirical evidence about real systems.",
)


class HeapSortRequest(SortingRequest):
    """One heap-sort comparison request; inputs and limits are those of the sorting operation."""

    simulator: Literal["heap_sort_comparisons"] = "heap_sort_comparisons"  # type: ignore[assignment]
    simulator_version: Literal["d2.4"] = "d2.4"  # type: ignore[assignment]


class HeapSortCounts(BaseModel):
    """Key comparisons of the build phase, the extraction phase, and their sum."""

    model_config = ConfigDict(extra="forbid")

    heap_build_comparisons: int
    heap_extraction_comparisons: int
    heap_sort_comparisons: int
    unit: Literal["1"] = "1"

    @model_validator(mode="after")
    def _sum(self) -> HeapSortCounts:
        if self.heap_build_comparisons + self.heap_extraction_comparisons != self.heap_sort_comparisons:
            raise ValueError("malformed")
        return self


class HeapSortConsistency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    within_tolerance: bool
    check: Literal["output_equals_the_sorted_input"] = "output_equals_the_sorted_input"


class HeapSortProvenance(BaseModel):
    """Fixed identity of this bounded operation."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["d2.4/heap-sort-comparisons"] = "d2.4/heap-sort-comparisons"
    simulator: Literal["heap_sort_comparisons"] = "heap_sort_comparisons"
    simulator_version: Literal["d2.4"] = "d2.4"
    method: Literal["instrumented_fixed_implementation"] = "instrumented_fixed_implementation"
    heap_sort: Literal[HEAP_SORT_DEFINITION] = HEAP_SORT_DEFINITION  # type: ignore[valid-type]
    counted_comparisons: Literal[COUNTED_COMPARISONS] = COUNTED_COMPARISONS  # type: ignore[valid-type]
    cost_model: Literal["element_comparisons"] = "element_comparisons"
    executes_generated_code: Literal[False] = False
    bounded_computation: Literal[True] = True
    general_experiment: Literal[False] = False
    spends_experiment_budget: Literal[False] = False
    agent_tool: Literal[False] = False


class HeapSortResult(BaseModel):
    """One finished or refused heap-sort comparison computation."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int = HEAP_SCHEMA_VERSION
    executed: bool
    status: Literal["completed", "failed"]
    model: Literal["heap_sort_comparisons"] = "heap_sort_comparisons"
    inputs: SortingInputs | None = None
    counts: HeapSortCounts | None = None
    consistency: HeapSortConsistency | None = None
    errors: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    measures_runtime: Literal[False] = False
    scientific_discovery: Literal["not_established"] = "not_established"
    hypothesis_confirmation: Literal[False] = False
    hypothesis_established: Literal[False] = False
    baseline_is_ground_truth: Literal[False] = False
    statistical_significance: None = None
    experiment_execution_budget: Literal[0] = 0
    experiment_executed: Literal[False] = False
    provenance: HeapSortProvenance

    @model_validator(mode="after")
    def _consistent(self) -> HeapSortResult:
        if self.status == "completed":
            if not self.executed or self.errors or self.counts is None:
                raise ValueError("malformed")
            if self.consistency is None or not self.consistency.within_tolerance:
                raise ValueError("malformed")
        if not self.executed and self.counts is not None:
            raise ValueError("malformed")
        return self


def _sift_down(items: list[int], index: int, size: int) -> int:
    comparisons = 0
    while 2 * index + 1 < size:
        child = 2 * index + 1
        if child + 1 < size:
            comparisons += 1
            if items[child + 1] > items[child]:
                child += 1
        comparisons += 1
        if not items[child] > items[index]:
            break
        items[index], items[child] = items[child], items[index]
        index = child
    return comparisons


def heap_sort_counts(values: list[int]) -> tuple[list[int], int, int]:
    """Sorted copy, build-phase comparisons, and extraction-phase comparisons."""
    items = list(values)
    size = len(items)
    build = sum(_sift_down(items, index, size) for index in range(size // 2 - 1, -1, -1))
    extraction = 0
    for end in range(size - 1, 0, -1):
        items[0], items[end] = items[end], items[0]
        extraction += _sift_down(items, 0, end)
    return items, build, extraction


def heap_shape_bounds(input_size: int) -> dict[str, int]:
    """Least and greatest counts that the heap shape alone allows (the d2.4 bounds).

    A sift-down from node i in a heap of s elements makes children(i, s) comparisons at
    i if i has a child, and then stops or continues at one child. So it makes at least
    children(i, s) and at most best(i, s), where best is 0 at a leaf and otherwise
    children(i, s) plus the larger best of i's children. Summing over the build sift-downs
    (i = n//2-1..0, size n) and the extraction sift-downs (i = 0, size n-1..1) gives the
    bounds. They use the shape only; the order of the values decides which is reached.
    """
    build = range(input_size // 2 - 1, -1, -1)
    sizes = range(input_size - 1, 0, -1)
    return {
        "minimum": sum(_children(i, input_size) for i in build) + sum(_children(0, s) for s in sizes),
        "maximum": sum(_best(i, input_size) for i in build) + sum(_best(0, s) for s in sizes),
    }


HEAP_KEY_BOUND_VERSION = "d2.12"


def heap_forced_steps(counts: list[int]) -> list[int]:
    """Heap sizes e >= 3 at which the extraction sift-down of the root must descend, for any arrangement.

    ``counts`` are the key multiplicities in increasing key order. Before the step with
    end = e the heap holds the e+1 smallest keys s_0 <= ... <= s_e (each step removes a
    maximum); s_e leaves and the key x from position e is sifted from the root over
    s_0..s_{e-1}. The ancestors of position e other than the root, depth(e) - 1 of them,
    stay in the heap and are each >= x. If x were a maximum of s_0..s_{e-1} they would all
    equal it, so the largest of those keys would occur at least depth(e) times. When it
    occurs fewer times, x is not a maximum, the root's larger child strictly exceeds it, and
    the sift moves to child 1 or 2. Distinct keys give every e >= 3.
    """
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    steps = []
    for size in range(3, len(keys)):
        top = keys[size - 1]
        multiplicity = size - bisect_left(keys, top)
        if multiplicity < (size + 1).bit_length() - 1:
            steps.append(size)
    return steps


def _upper_path(position: int) -> set[int]:
    nodes = set()
    while position:
        nodes.add(position)
        position = (position - 1) // 2
    return nodes


def _right_subtree_size(size: int) -> int:
    count, frontier = 0, [2]
    while frontier:
        node = frontier.pop()
        if node < size:
            count += 1
            frontier += [2 * node + 1, 2 * node + 2]
    return count


def _left_forced(keys: list[int], step: int) -> bool:
    """Whether a descending sift at this step must move to child 1 (d2.10).

    After the swap the heap holds s_0..s_{w-1} with x at the root, and nodes 1 and 2 head
    heaps, so the root's larger child is the largest non-root key M. A descent means
    M > x, so M = s_{w-1} and every copy of it in s_0..s_{w-1} is below the root. Moving to
    child 2 needs a[2] > a[1], so a[1] < M and node 1's whole subtree is below M: all those
    copies must then fit in node 2's subtree. More copies than that subtree has nodes
    forces the move to child 1.
    """
    return step - bisect_left(keys, keys[step - 1]) > _right_subtree_size(step)


def _held_left_steps(high: int, low: int) -> list[int]:
    """Steps of the run high..low below a higher step of the run that lies in node 1's subtree (d2.11).

    Let w be the run's first descending step from the top. Steps high..w+1 are free; a free
    step e holds the top key v on every position of its path before its swap and changes
    only the root and position e, so before step w each of those path positions below w
    still holds v, and a[w] is no larger than v. If node 1 is one of them, a[1] = v is the
    largest non-root key, a[2] > a[1] fails (a tie keeps the left child), and a descent at
    w moves to child 1. Node 1 is on the path of e exactly when e is in its subtree.
    """
    return [step for step in range(high - 1, low - 1, -1) if any(_in_left_subtree(above) for above in range(step + 1, high + 1))]


def _in_left_subtree(position: int) -> bool:
    return 1 in _upper_path(position)


def _run_charge(keys: list[int], high: int, low: int) -> int:
    """Least extra cost of the run's first descending step: children(1, w) at a left-forced or
    held-left step, else children(2, w)."""
    held = _held_left_steps(high, low)
    return min(
        _children(1 if step in held or _left_forced(keys, step) else 2, step) for step in range(low, high + 1)
    )


def heap_forced_windows(counts: list[int]) -> list[dict[str, Any]]:
    """Disjoint runs of extraction steps, each containing a step whose root sift-down must descend.

    A step is free (its sift stops at the root) only when the key x moved from position e
    is a maximum of s_0..s_{e-1}; then every position on the path from e up to, but not
    including, the root holds that maximum. Take a run of steps e, e-1, ..., low whose
    maxima s_{e-1}, ..., s_{low-1} are one key v. If every step in the run is free, the
    steps leave positions 1..e-1 unchanged apart from removing the last one, so all of
    their paths hold v before step e, among the ``copies`` of v in s_0..s_{e-1} that sit
    below the root. Fewer copies than path positions means some step in the run descends
    and pays children(c, w) more at the child c it moves to: children(1, w) at a
    ``left_steps`` step, where the move must be to child 1, and at least children(2, w)
    elsewhere. The run's first descending step is the one charged, so a step after a
    higher step of the run in node 1's subtree (``held_left_steps``) also pays
    children(1, w). The run is charged the least of these step charges; its top step has
    no held-left condition, and every step charge is at least its d2.10 one. Disjoint
    runs charge distinct descending steps; the
    largest total charge over disjoint runs is chosen. A run of one step is a d2.8 forced
    step.
    """
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    size = len(keys)
    best: list[int] = [0] * max(size, 3)
    choice: list[tuple[int, int, int, int] | None] = [None] * max(size, 3)
    for high in range(3, size):
        best[high] = best[high - 1]
        top = keys[high - 1]
        copies = high - bisect_left(keys, top)
        covered: set[int] = set()
        for low in range(high, 2, -1):
            if keys[low - 1] != top:
                break
            covered |= _upper_path(low)
            if copies < len(covered):
                charge = _run_charge(keys, high, low)
                if charge + best[low - 1] > best[high]:
                    best[high], choice[high] = charge + best[low - 1], (low, copies, len(covered), charge)
    windows = []
    high = size - 1
    while high >= 3:
        picked = choice[high]
        if picked is None:
            high -= 1
            continue
        low, copies, positions, charge = picked
        windows.append({
            "high": high,
            "low": low,
            "copies": copies,
            "path_positions": positions,
            "left_steps": [step for step in range(high, low - 1, -1) if _left_forced(keys, step)],
            "held_left_steps": _held_left_steps(high, low),
            "charge": charge,
        })
        high = low - 1
    return windows


def heap_run_charges(counts: list[int]) -> list[dict[str, int]]:
    """Least extra extraction cost of each maximal run of steps with one top key (d2.12), runs with a positive charge.

    A run is high..low (low >= 3) with s_{high-1} = ... = s_{low-1} = v. Before step t's swap
    positions 1..t hold s_0..s_{t-1}, with c(t) copies of v; write l for those in node 1's
    subtree and c(t) - l for those in node 2's. The key x = a[t] goes to the root:
      x = v   the step is free; its path holds v (D2.8). Steps then change only the root
              and position t, so a maximal block of free steps t..m needs every position of
              the union of their paths to hold v at step t: l and c(t) - l cover that union's
              parts in node 1's and node 2's subtrees. Afterwards l falls by the block's
              steps that lie in node 1's subtree.
      x < v   the root's larger child is v, so the sift descends. To child 2 only if
              a[2] > a[1], so a[1] < v and l = 0; it leaves node 1's subtree untouched.
              Otherwise a[1] = v, l >= 1; it leaves node 2's subtree untouched, and l falls
              by 1. Position t holds x, so it is not one of the copies. Below the child the
              sift follows the copies (``_descent_cost`` with l or c(t) copies).
    Copies never exceed the positions of their subtree. The charge is the least total over
    every sequence of these moves that keeps the counts consistent; each run starts from any
    consistent l. An actual heap follows one such sequence and pays at least that much over
    children(0, t) per step, and distinct steps are summed once, so no descent is counted twice.
    """
    keys = [key for key, count in enumerate(counts) for _ in range(count)]
    size = len(keys)
    side = [0] * max(size, 1)
    for position in range(1, size):
        side[position] = position if position <= 2 else side[(position - 1) // 2]
    runs, high = [], size - 1
    while high >= 3:
        low = high
        while low > 3 and keys[low - 2] == keys[high - 1]:
            low -= 1
        charge = _split_run_charge(keys, side, high, low)
        if charge:
            runs.append({"high": high, "low": low, "charge": charge})
        high = low - 1
    return runs


@lru_cache(maxsize=None)
def _subtree_positions(node: int, size: int) -> int:
    return 0 if node >= size else 1 + _subtree_positions(2 * node + 1, size) + _subtree_positions(2 * node + 2, size)


@lru_cache(maxsize=None)
def _descent_cost(node: int, copies: int, size: int) -> int:
    """Least comparisons from ``node`` down once the moved key x reaches it, when node's subtree held ``copies`` of v.

    The copies sit on a set closed under parents, so with two or more the larger child of
    ``node`` holds v > x and the sift continues: to the left child if it holds a copy, else
    to the right. With one copy the sift may stop. Fewer copies never lengthen the path (by
    induction on the subtree, removing one copy from the followed child), so the cheapest
    placements send the fewest copies left that the right subtree's positions allow, or none.
    """
    cost = _children(node, size)
    if copies < 2:
        return cost
    left, right, rest = 2 * node + 1, 2 * node + 2, copies - 1
    options = []
    fewest = max(1, rest - _subtree_positions(right, size))
    if fewest <= _subtree_positions(left, size):
        options.append(_descent_cost(left, fewest, size))
    if rest <= _subtree_positions(right, size):
        options.append(_descent_cost(right, rest, size))
    return cost + min(options)


def _split_run_charge(keys: list[int], side: list[int], high: int, low: int) -> int:
    first = bisect_left(keys, keys[high - 1])
    left_positions = [0] * (high + 1)
    for position in range(1, high + 1):
        left_positions[position] = left_positions[position - 1] + (side[position] == 1)
    free: dict[int, dict[int, int]] = {low - 1: {}}
    descend: dict[int, dict[int, int]] = {low - 1: {}}

    def after(step: int, count: int) -> int | None:
        return 0 if step < low else free[step].get(count)

    for step in range(low, high + 1):
        copies, in_left = step - first, left_positions[step]
        in_right = step - in_left
        states = range(max(0, copies - in_right), min(copies, in_left) + 1)
        descend[step], free[step] = {}, {}
        for count in states:
            options = []
            if (in_left - count if side[step] == 1 else in_right - copies + count) >= 1:
                if count >= 1 and (rest := after(step - 1, count - 1)) is not None:
                    options.append(_descent_cost(1, count, step) + rest)
                if count == 0 and (rest := after(step - 1, 0)) is not None:
                    options.append(_descent_cost(2, copies, step) + rest)
            if options:
                descend[step][count] = min(options)
        blocks, union, block_left, need_left = [], set(), 0, 0
        for bottom in range(step, low - 1, -1):
            added = _upper_path(bottom) - union
            union |= added
            need_left += sum(1 for position in added if side[position] == 1)
            block_left += side[bottom] == 1
            blocks.append((bottom, need_left, len(union) - need_left, block_left))
        for count in states:
            options = [descend[step][count]] if count in descend[step] else []
            for bottom, need_left, need_right, block_left in blocks:
                if count < need_left or copies - count < need_right:
                    break
                rest = 0 if bottom == low else descend[bottom - 1].get(count - block_left)
                if rest is not None:
                    options.append(rest)
            if options:
                free[step][count] = min(options)
    return min(free[high].values())


def heap_key_bounds(counts: list[int]) -> dict[str, int]:
    """Least and greatest counts over every arrangement of one multiset of keys (d2.12).

    Minimum: the shape minimum plus the run charges. Every arrangement's build costs at least
    the shape build minimum and leaves a heap, whose extraction pays children(0, t) at every
    step plus at least the run charges. Every d2.11 window lies in one run and forces a
    distinct descent there that the run charge also pays for, so this is never below d2.11.
    Maximum: the shape maximum. Neither end is claimed to be attained by this derivation.
    """
    size = sum(counts)
    shape = heap_shape_bounds(size)
    return {
        "minimum": shape["minimum"] + sum(run["charge"] for run in heap_run_charges(counts)),
        "maximum": shape["maximum"],
    }


HEAP_BOUND_VERSION = "d2.6"
MINIMUM_GAP_SIZE = 16
MAXIMUM_GAP_SIZE = 13
WITNESS_LIMITS = {"minimum": 16, "maximum": 24}


def heap_comparison_bounds(input_size: int) -> dict[str, int]:
    """Least and greatest counts of this heap sort over all orders of n distinct keys (d2.6 bounds).

    Write E(e) for the extraction sift-down of the root in a heap of e elements.

    Minimum. The build costs at least n-1 (children(i, n) per sift-down), and the input that
    is already a heap costs exactly n-1. For e >= 3 the key x moved to the root came from
    position e, whose parent p > 0 holds a larger key that stays in the heap; the root's
    larger child is at least that key, so E(e) pays 2 at the root, moves to child c in {1, 2},
    and pays children(c, e) >= children(2, e) more. So E(e) >= step_minimum(e).
    Maximum. Undoing every build sift-down along a costliest path, root first, turns any
    heap into an input whose build costs its maximum, so the shape maximum is reached iff
    some heap makes every E(e) take a costliest path.
    Gap. After one extraction step a heap of n elements is a heap of n-1 elements with the
    same remaining per-size targets, so the least total gap of the extraction steps below
    the per-step maxima (or above the per-step minima) never decreases with n. The complete
    reverse search finds it at MINIMUM_GAP_SIZE and MAXIMUM_GAP_SIZE, and that value holds
    for every larger n. The gaps are computed here, not copied.
    """
    shape = heap_shape_bounds(input_size)
    forced = sum(_children(2, e) for e in range(3, input_size))
    return {
        "minimum": shape["minimum"] + forced + least_extraction_gap("minimum", min(input_size, MINIMUM_GAP_SIZE)),
        "maximum": shape["maximum"] - least_extraction_gap("maximum", min(input_size, MAXIMUM_GAP_SIZE)),
    }


def _step_target(end: str, size: int) -> int:
    if end == "maximum":
        return _best(0, size)
    return _children(0, size) + (_children(2, size) if size >= 3 else 0)


def _path(node: int) -> list[int]:
    nodes = [node]
    while node:
        node = (node - 1) // 2
        nodes.append(node)
    return nodes[::-1]


def _stop_cost(node: int, size: int) -> int:
    return sum(_children(step, size) for step in _path(node))


def _unextract(items: list[int], stop: int, end: int) -> list[int] | None:
    """The array before the extraction step of ``end`` whose root sift-down stopped at ``stop``, or None.

    ``items`` holds a heap in 0..end-1 and the removed maximum at ``end``. The keys on the
    path move down one level, the stopped key goes to ``end``, and the maximum to the root.
    Because ``items`` is a heap, the forward sift-down from that array follows exactly this
    path and stops at ``stop``; the array is a heap iff the parent of ``end`` exceeds the
    stopped key, which is the only check needed.
    """
    before = list(items)
    nodes = _path(stop)
    moved = before[stop]
    for depth in range(len(nodes) - 1, 0, -1):
        before[nodes[depth]] = before[nodes[depth - 1]]
    before[0], before[end] = items[end], moved
    return before if before[(end - 1) // 2] > moved else None


@lru_cache(maxsize=None)
def _gap_search(end: str, input_size: int, slack: int) -> tuple[int, ...] | None:
    """A heap of 0..n-1 whose extraction steps miss their per-step targets by at most ``slack`` in total.

    Every heap is reached from the sorted array by undoing its extraction steps, so trying
    every stop node whose gap fits the slack is a complete search.
    """
    sign = 1 if end == "minimum" else -1
    gaps = {
        size: sorted(
            (gap, node)
            for node in range(size)
            if (gap := sign * (_stop_cost(node, size) - _step_target(end, size))) >= 0
        )
        for size in range(1, input_size)
    }
    failed: set[tuple[tuple[int, ...], int, int]] = set()

    def undo(items: list[int], size: int, left: int) -> list[int] | None:
        if size >= input_size:
            return items
        key = (tuple(items[: size + 1]), size, left)
        if key in failed:
            return None
        for gap, node in gaps[size]:
            if gap > left:
                break
            before = _unextract(items, node, size)
            found = undo(before, size + 1, left - gap) if before is not None else None
            if found is not None:
                return found
        failed.add(key)
        return None

    found = undo(list(range(input_size)), 1, slack)
    return tuple(found) if found is not None else None


@lru_cache(maxsize=None)
def least_extraction_gap(end: str, input_size: int) -> int:
    """Least total gap of the extraction steps over every heap of n elements (complete search)."""
    slack = 0
    while _gap_search(end, input_size, slack) is None:
        slack += 1
    return slack


def _unbuild(heap: list[int]) -> list[int]:
    """An input whose build turns into ``heap`` with every build sift-down taking a costliest path."""
    items, size = list(heap), len(heap)
    for start in range(size // 2):
        node = start
        while 2 * node + 1 < size:
            node = max((child for child in (2 * node + 1, 2 * node + 2) if child < size), key=lambda c: _best(c, size))
        nodes = _path(node)
        nodes = nodes[nodes.index(start):]
        moved = items[node]
        for depth in range(len(nodes) - 1, 0, -1):
            items[nodes[depth]] = items[nodes[depth - 1]]
        items[start] = moved
    return items


def heap_bound_witness(end: str, input_size: int) -> list[int] | None:
    """An input attaining the d2.6 bound ``end`` at this n, or None outside ``WITNESS_LIMITS`` or if none exists.

    The minimum witness is a heap (its build costs n-1); the maximum witness undoes a costliest build.
    """
    if not 1 <= input_size <= WITNESS_LIMITS[end]:
        return None
    gap_size = MINIMUM_GAP_SIZE if end == "minimum" else MAXIMUM_GAP_SIZE
    heap = _gap_search(end, input_size, least_extraction_gap(end, min(input_size, gap_size)))
    if heap is None:
        return None
    return list(heap) if end == "minimum" else _unbuild(list(heap))


def _children(index: int, size: int) -> int:
    return sum(1 for child in (2 * index + 1, 2 * index + 2) if child < size)


@lru_cache(maxsize=None)
def _best(index: int, size: int) -> int:
    kids = [child for child in (2 * index + 1, 2 * index + 2) if child < size]
    return 0 if not kids else len(kids) + max(_best(child, size) for child in kids)


def count_heap_sort_comparisons(raw: HeapSortRequest | dict[str, object]) -> HeapSortResult:
    """Validate one request, heap-sort its input, and count key comparisons."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if isinstance(raw, HeapSortRequest):
        request = raw
    elif isinstance(raw, dict):
        refused = _precheck(raw)
        if refused is not None:
            return refused
        try:
            request = HeapSortRequest.model_validate(raw)
        except ValidationError as exc:
            return _refused(_safe_request_id(raw), _code_from(exc), _safe_task_id(raw))
    else:
        return _refused("sim-rejected", "malformed")
    if _contains_secret(request.model_dump(mode="json")):
        return _refused(request.request_id, "malformed")
    values, inputs = request_inputs(request)
    output, build, extraction = heap_sort_counts(values)
    consistent = output == sorted(values)
    assumptions = HEAP_REPEATED_KEYS_ASSUMPTIONS if request.key_repeat is not None else HEAP_ASSUMPTIONS
    return HeapSortResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question,
        executed=True,
        status="completed" if consistent else "failed",
        inputs=inputs,
        counts=HeapSortCounts(
            heap_build_comparisons=build,
            heap_extraction_comparisons=extraction,
            heap_sort_comparisons=build + extraction,
        )
        if consistent
        else None,
        consistency=HeapSortConsistency(within_tolerance=consistent),
        errors=[] if consistent else [{"code": "reference_mismatch", "message": "The heap sort output is not the sorted input"}],
        warnings=list(_WARNINGS),
        assumptions=list(assumptions) + list(request.assumptions),
        checks=["schema", "limits", "sorted_output"],
        provenance=HeapSortProvenance(),
    )


def _precheck(raw: dict[str, object]) -> HeapSortResult | None:
    request_id, task_id = _safe_request_id(raw), _safe_task_id(raw)
    if _contains_secret(raw):
        return _refused(request_id, "malformed")
    if set(raw) & UNSUPPORTED_MODEL_FIELDS:
        return _refused(request_id, "unsupported_model", task_id)
    if set(raw) - _FIELDS:
        return _refused(request_id, "unsupported_parameter", task_id)
    if raw.get("count_unit", "1") != "1":
        return _refused(request_id, "unknown_unit", task_id)
    if raw.get("input_family", INPUT_FAMILY) not in INPUT_FAMILIES:
        return _refused(request_id, "unsupported_model", task_id)
    if raw.get("simulator", HEAP_SIMULATOR_NAME) != HEAP_SIMULATOR_NAME:
        return _refused(request_id, "unsupported", task_id)
    if raw.get("simulator_version", HEAP_SIMULATOR_VERSION) != HEAP_SIMULATOR_VERSION:
        return _refused(request_id, "unsupported", task_id)
    return None


def _refused(request_id: str, code: str, task_id: str | None = None) -> HeapSortResult:
    return HeapSortResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        task_id=task_id,
        executed=False,
        status="failed",
        errors=[{"code": code, "message": _MESSAGES[code]}],
        checks=["schema"],
        provenance=HeapSortProvenance(),
    )


def _result_id(request_id: str) -> str:
    suffix = request_id.removeprefix("sim-") if _REQUEST_ID.fullmatch(request_id) else "rejected"
    return f"heapres-{suffix}"


def _code_from(exc: ValidationError) -> str:
    text = str(exc)
    for code in _CODES:
        if code in text:
            return code
    return "malformed"
