"""Bounded element-comparison counts for two sorting algorithms on two input families.

``reversed_prefix`` (n, m): the distinct integers 0..n-1 in ascending order,
except that the first m positions hold m-1, ..., 0. m = 0 and m = 1 give the
sorted input, and m = n gives the fully reversed input.

``reversed_runs`` (n, m, r): as above, except that the first m positions are
split into consecutive runs of r positions (the last run keeps the remainder)
and each run holds its own positions' values in descending order. A run
covering positions s..e-1 holds e-1, ..., s. r >= m gives the reversed-prefix
input, and r = 1 or m = 0 gives the sorted input.

``repeated_keys`` (n, m, r optional, g): the reversed-prefix input, or the
reversed-runs input when r is given, with each value v replaced by the key
v // g. Keys 0..(n-1)//g each occur g times, the largest possibly fewer, and
equal keys are the values of g consecutive ranks. g = 1 keeps distinct keys and
g >= n makes every key equal. Requests without g keep the distinct families.

Two fixed implementations sort that input and count every element comparison:

    insertion sort  for i in 1..n-1, compare a[j] > key for j = i-1, i-2, ...
                    shifting each larger element and stopping at the first
                    smaller one or at the start of the list
    merge sort      top-down, split at n // 2, merge by comparing the two heads
                    until one half is exhausted

On equal keys insertion sort stops (a[j] > key is false) and merge sort takes
the left head (left <= right), so both are stable. Both outputs must equal the
sorted input. The module accepts integers only, never code,
comparators, or algorithm names, and does not spend the experiment-execution
budget. A count is a property of these implementations on this input. It is not
wall-clock time and says nothing about other inputs, hardware, or languages.

``comparison_bounds`` gives, for size n, the least and greatest comparison counts
each implementation can make on any input of distinct values; see its docstring
for the derivation.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from science.constant_acceleration import ScalarInput, _contains_secret

SORTING_SCHEMA_VERSION = 1
SORTING_SIMULATOR_NAME = "sorting_comparisons"
SORTING_SIMULATOR_VERSION = "d2.1"
MAX_INPUT_SIZE = 512
INPUT_FAMILY = "reversed_prefix"
RUNS_FAMILY = "reversed_runs"
REPEATED_KEYS_FAMILY = "repeated_keys"
INPUT_FAMILIES = (INPUT_FAMILY, RUNS_FAMILY, REPEATED_KEYS_FAMILY)
_REQUEST_ID = re.compile(r"^sim-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_FIELDS = {
    "request_id",
    "simulator",
    "simulator_version",
    "task_id",
    "question",
    "input_size",
    "reversed_prefix",
    "run_length",
    "key_repeat",
    "input_family",
    "count_unit",
    "assumptions",
    "schema_version",
}
# Requests that name another input distribution, algorithm, or cost model are refused by name.
UNSUPPORTED_MODEL_FIELDS = frozenset(
    {
        "algorithm",
        "algorithms",
        "code",
        "source",
        "comparator",
        "key_function",
        "seed",
        "random_seed",
        "distribution",
        "permutation",
        "values",
        "data",
        "dataset",
        "duplicates",
        "runtime",
        "wall_clock",
        "timing",
        "memory",
        "cache",
        "hardware",
        "pivot",
    }
)
_MESSAGES = {
    "malformed": "Computation request is invalid",
    "invalid_size": "Input size is not valid",
    "invalid_prefix": "Reversed prefix must be between 0 and the input size",
    "invalid_run_length": "Run length must be at least 1",
    "invalid_key_repeat": "Key repeat must be at least 1",
    "limit_exceeded": "Computation limit exceeded",
    "unsupported_model": "Requested analysis is outside the sorting-comparison model",
    "unknown_unit": "Unit is not supported",
    "unsupported_parameter": "Computation parameter is not supported",
    "unsupported": "Computation parameter is not supported",
    "reference_mismatch": "A sorting output is not the sorted input",
}
_CODES = (
    "invalid_size",
    "invalid_prefix",
    "invalid_run_length",
    "invalid_key_repeat",
    "limit_exceeded",
    "unknown_unit",
    "unsupported_parameter",
    "unsupported_model",
    "unsupported",
)
MODEL_ASSUMPTIONS = (
    "Cost is the number of element comparisons made by the stated insertion sort and top-down merge sort.",
    "Inputs are the distinct integers 0..n-1 with the first m positions reversed; other input orders are outside this model.",
    "Comparison counts are not wall-clock time; hardware, memory, language, and constant factors are outside this model.",
)
RUNS_ASSUMPTIONS = (
    MODEL_ASSUMPTIONS[0],
    "Inputs are the distinct integers 0..n-1 whose first m positions form consecutive reversed runs of r positions; "
    "other input orders are outside this model.",
    MODEL_ASSUMPTIONS[2],
)
REPEATED_KEYS_INPUTS = (
    "Inputs replace each value v of the reversed-prefix input of 0..n-1 (reversed in runs of r positions when r is "
    "given) by the key v // g, so each key occurs g times, the largest possibly fewer; g = 1 keeps distinct keys. "
    "Other input orders and key distributions are outside this model."
)
REPEATED_KEYS_ASSUMPTIONS = (
    MODEL_ASSUMPTIONS[0],
    REPEATED_KEYS_INPUTS,
    "On equal keys insertion sort stops because a[j] > key is false, and merge sort takes the left head because "
    "left <= right; both are stable.",
    MODEL_ASSUMPTIONS[2],
)
_WARNINGS = (
    "Counts cover these two implementations on this input family only.",
    "A comparison count is not a runtime measurement and not empirical evidence about real systems.",
)
INSERTION_SORT_DEFINITION = "for i in 1..n-1: compare a[j] > key for j = i-1 down to 0, stop at the first false"
MERGE_SORT_DEFINITION = "top-down, split at n // 2, compare heads until one half is exhausted"


class SortingRequest(BaseModel):
    """One sorting-comparison request. Creating it does not run the computation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    simulator: Literal["sorting_comparisons"] = "sorting_comparisons"
    simulator_version: Literal["d2.1"] = "d2.1"
    task_id: str | None = None
    question: str | None = None
    input_size: int
    reversed_prefix: int
    run_length: int | None = None
    key_repeat: int | None = None
    input_family: Literal["reversed_prefix", "reversed_runs", "repeated_keys"] = "reversed_prefix"
    count_unit: Literal["1"] = "1"
    assumptions: list[str] = Field(default_factory=list)
    schema_version: int = SORTING_SCHEMA_VERSION

    @field_validator("request_id")
    @classmethod
    def _request_id(cls, value: str) -> str:
        if not isinstance(value, str) or _REQUEST_ID.fullmatch(value) is None:
            raise ValueError("malformed")
        return value

    @field_validator("task_id")
    @classmethod
    def _task_id(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or _TASK_ID.fullmatch(value) is None):
            raise ValueError("malformed")
        return value

    @field_validator("question")
    @classmethod
    def _question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise ValueError("malformed")
        return value.strip()

    @field_validator("assumptions")
    @classmethod
    def _assumptions(cls, values: list[str]) -> list[str]:
        if len(values) > 8 or any(not isinstance(item, str) or not item.strip() or len(item) > 200 for item in values):
            raise ValueError("malformed")
        return [item.strip() for item in values]

    @field_validator("input_size", "reversed_prefix", "run_length", "key_repeat", "schema_version", mode="before")
    @classmethod
    def _ints(cls, value: object) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("malformed")
        return value

    @model_validator(mode="after")
    def _bounds(self) -> SortingRequest:
        if self.schema_version != SORTING_SCHEMA_VERSION:
            raise ValueError("malformed")
        if self.input_size < 1:
            raise ValueError("invalid_size")
        if self.input_size > MAX_INPUT_SIZE:
            raise ValueError("limit_exceeded")
        if not 0 <= self.reversed_prefix <= self.input_size:
            raise ValueError("invalid_prefix")
        if self.run_length is not None:
            if self.run_length < 1:
                raise ValueError("invalid_run_length")
            if self.run_length > MAX_INPUT_SIZE:
                raise ValueError("limit_exceeded")
        if self.key_repeat is not None:
            if self.key_repeat < 1:
                raise ValueError("invalid_key_repeat")
            if self.key_repeat > MAX_INPUT_SIZE:
                raise ValueError("limit_exceeded")
        # The family follows from key_repeat and run_length; a family named explicitly must agree with it.
        if self.key_repeat is not None:
            family = REPEATED_KEYS_FAMILY
        else:
            family = INPUT_FAMILY if self.run_length is None else RUNS_FAMILY
        if "input_family" in self.model_fields_set and self.input_family != family:
            raise ValueError("unsupported_model")
        self.input_family = family
        return self


class SortingInputs(BaseModel):
    """Validated inputs echoed with units. ``run_length`` and ``key_repeat`` are omitted when not given."""

    model_config = ConfigDict(extra="forbid")

    input_size: ScalarInput
    reversed_prefix: ScalarInput
    run_length: ScalarInput | None = None
    key_repeat: ScalarInput | None = None
    input_family: Literal["reversed_prefix", "reversed_runs", "repeated_keys"] = "reversed_prefix"

    @model_serializer(mode="wrap")
    def _family_fields(self, handler: Any) -> dict[str, Any]:
        dumped = handler(self)
        for name in ("run_length", "key_repeat"):
            if dumped.get(name) is None:
                dumped.pop(name, None)
        return dumped


class SortingCounts(BaseModel):
    """Element comparisons, and insertion-sort element shifts, for one input."""

    model_config = ConfigDict(extra="forbid")

    insertion_sort_comparisons: int
    insertion_sort_shifts: int
    merge_sort_comparisons: int
    unit: Literal["1"] = "1"


class SortingConsistency(BaseModel):
    """Both implementations returned the sorted input."""

    model_config = ConfigDict(extra="forbid")

    within_tolerance: bool
    check: Literal["both_outputs_equal_the_sorted_input"] = "both_outputs_equal_the_sorted_input"


class SortingProvenance(BaseModel):
    """Fixed identity of this bounded operation."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["d2.1/sorting-comparisons"] = "d2.1/sorting-comparisons"
    simulator: Literal["sorting_comparisons"] = "sorting_comparisons"
    simulator_version: Literal["d2.1"] = "d2.1"
    method: Literal["instrumented_fixed_implementations"] = "instrumented_fixed_implementations"
    insertion_sort: Literal[
        "for i in 1..n-1: compare a[j] > key for j = i-1 down to 0, stop at the first false"
    ] = INSERTION_SORT_DEFINITION
    merge_sort: Literal["top-down, split at n // 2, compare heads until one half is exhausted"] = MERGE_SORT_DEFINITION
    cost_model: Literal["element_comparisons"] = "element_comparisons"
    executes_generated_code: Literal[False] = False
    bounded_computation: Literal[True] = True
    general_experiment: Literal[False] = False
    spends_experiment_budget: Literal[False] = False
    agent_tool: Literal[False] = False


class SortingResult(BaseModel):
    """One finished or refused sorting-comparison computation."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int = SORTING_SCHEMA_VERSION
    executed: bool
    status: Literal["completed", "failed"]
    model: Literal["sorting_comparisons"] = "sorting_comparisons"
    inputs: SortingInputs | None = None
    counts: SortingCounts | None = None
    consistency: SortingConsistency | None = None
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
    provenance: SortingProvenance

    @model_validator(mode="after")
    def _consistent(self) -> SortingResult:
        if self.status == "completed":
            if not self.executed or self.errors or self.counts is None:
                raise ValueError("malformed")
            if self.consistency is None or not self.consistency.within_tolerance:
                raise ValueError("malformed")
        if not self.executed and self.counts is not None:
            raise ValueError("malformed")
        return self


def reversed_prefix_input(input_size: int, reversed_prefix: int) -> list[int]:
    """0..n-1 ascending, with the first m positions reversed."""
    return list(range(reversed_prefix - 1, -1, -1)) + list(range(reversed_prefix, input_size))


def reversed_runs_input(input_size: int, reversed_prefix: int, run_length: int) -> list[int]:
    """0..n-1 ascending, with the first m positions reversed run by run, r positions per run."""
    values: list[int] = []
    for start in range(0, reversed_prefix, run_length):
        end = min(start + run_length, reversed_prefix)
        values.extend(range(end - 1, start - 1, -1))
    return values + list(range(reversed_prefix, input_size))


def family_input(input_size: int, reversed_prefix: int, run_length: int | None = None, key_repeat: int | None = None) -> list[int]:
    """The input of one request: the reversed-prefix or reversed-runs arrangement, keyed by v // g when g is given."""
    values = (
        reversed_prefix_input(input_size, reversed_prefix)
        if run_length is None
        else reversed_runs_input(input_size, reversed_prefix, run_length)
    )
    return values if key_repeat is None else [value // key_repeat for value in values]


def request_inputs(request: SortingRequest) -> tuple[list[int], SortingInputs]:
    """The input sequence of a validated request and its echo with units."""
    values = family_input(request.input_size, request.reversed_prefix, request.run_length, request.key_repeat)
    echo = SortingInputs(
        input_size=ScalarInput(value=request.input_size, unit="1"),
        reversed_prefix=ScalarInput(value=request.reversed_prefix, unit="1"),
        run_length=ScalarInput(value=request.run_length, unit="1") if request.run_length is not None else None,
        key_repeat=ScalarInput(value=request.key_repeat, unit="1") if request.key_repeat is not None else None,
        input_family=request.input_family,
    )
    return values, echo


def key_counts(values: list[int]) -> list[int]:
    """Multiplicity of each distinct key, in increasing key order."""
    counts: dict[int, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return [counts[key] for key in sorted(counts)]


def duplicate_key_bounds(counts: list[int]) -> dict[str, dict[str, int]]:
    """Least and greatest comparison counts over every arrangement of one multiset of keys.

    ``counts`` are the key multiplicities c_1..c_k, n = their sum. Insertion sort: the
    element at position i with d strictly larger predecessors makes d + 1 comparisons
    if d < i and i if d = i. With e >= 1 equal predecessors d <= i - e < i, so it makes
    at most i - e + 1; the first element of its key makes at most i. Summing gives
    n(n-1)/2 - sum C(c_j - 1, 2), reached when every element follows all larger keys
    (the non-increasing arrangement); every element makes at least one, reached by the
    sorted arrangement. Merge sort: a merge of sorted lists of sizes p <= q stops when one
    list is exhausted, after at least p and at most p + q - 1 comparisons whatever the
    keys, so L(n) and U(n) still bound it; the sorted arrangement reaches L(n) because
    ties take the left head. Whether U(n) is reached depends on the multiset and is not
    established here.
    """
    size = sum(counts)
    return {
        "insertion_sort_comparisons": {
            "minimum": max(size - 1, 0),
            "maximum": size * (size - 1) // 2 - sum((c - 1) * (c - 2) // 2 for c in counts),
        },
        "merge_sort_comparisons": {"minimum": _merge_lower(size), "maximum": _merge_upper(size)},
    }


EXTREMAL_WITNESSES = {
    "insertion_sort_comparisons": {"minimum": "sorted", "maximum": "reversed"},
    "merge_sort_comparisons": {"minimum": "sorted", "maximum": "merge_interleaved"},
}


def merge_interleaved_input(input_size: int) -> list[int]:
    """0..n-1 placed so that each node of the n // 2 split tree sends its odd ranks left and its even ranks right.

    A node of s >= 2 values has s // 2 odd ranks, matching its left half. Its two largest
    ranks s-1 and s-2 differ in parity, so they land in different halves and the merge
    at that node makes s - 1 comparisons.
    """

    def place(values: list[int]) -> list[int]:
        return list(values) if len(values) <= 1 else place(values[1::2]) + place(values[0::2])

    return place(list(range(input_size)))


def extremal_input(name: str, input_size: int) -> list[int]:
    if name == "sorted":
        return list(range(input_size))
    if name == "reversed":
        return list(range(input_size - 1, -1, -1))
    if name == "merge_interleaved":
        return merge_interleaved_input(input_size)
    raise ValueError("unknown_construction")


def comparison_bounds(input_size: int) -> dict[str, dict[str, int]]:
    """Least and greatest comparison counts over all inputs of n distinct values.

    Insertion sort: the element at position i with d larger predecessors makes d + 1
    comparisons if d < i and i if d = i, so between 1 and i, and the total lies in
    [n-1, n(n-1)/2]. The sorted input makes 1 per element and the reversed input i.

    Merge sort: the split tree depends only on n. Merging sorted distinct lists of
    sizes p <= q makes p + q - t comparisons, where t >= 1 counts the elements of the
    list holding the largest value that exceed the other list's largest value; so
    between p and p + q - 1. Summing over the tree gives
    L(n) = L(n//2) + L(n - n//2) + n//2 and U(n) = U(n//2) + U(n - n//2) + n - 1,
    with L(1) = U(1) = 0. Each merge depends only on which values reach each half, and
    each half's cost only on its own order, so every level can be extremal at once:
    the sorted input gives t = q at every merge (L(n)), and merge_interleaved_input
    gives t = 1 at every merge (U(n)).
    """
    return {
        "insertion_sort_comparisons": {"minimum": input_size - 1, "maximum": input_size * (input_size - 1) // 2},
        "merge_sort_comparisons": {"minimum": _merge_lower(input_size), "maximum": _merge_upper(input_size)},
    }


@lru_cache(maxsize=None)
def _merge_lower(size: int) -> int:
    return 0 if size <= 1 else _merge_lower(size // 2) + _merge_lower(size - size // 2) + size // 2


@lru_cache(maxsize=None)
def _merge_upper(size: int) -> int:
    return 0 if size <= 1 else _merge_upper(size // 2) + _merge_upper(size - size // 2) + size - 1


def insertion_sort_counts(values: list[int]) -> tuple[list[int], int, int]:
    """Sorted copy, element comparisons, and element shifts."""
    items = list(values)
    comparisons = shifts = 0
    for i in range(1, len(items)):
        key = items[i]
        j = i - 1
        while j >= 0:
            comparisons += 1
            if items[j] > key:
                items[j + 1] = items[j]
                shifts += 1
                j -= 1
            else:
                break
        items[j + 1] = key
    return items, comparisons, shifts


def merge_sort_counts(values: list[int]) -> tuple[list[int], int]:
    """Sorted copy and element comparisons of a top-down merge sort."""
    if len(values) <= 1:
        return list(values), 0
    middle = len(values) // 2
    left, left_count = merge_sort_counts(values[:middle])
    right, right_count = merge_sort_counts(values[middle:])
    merged: list[int] = []
    i = j = comparisons = 0
    while i < len(left) and j < len(right):
        comparisons += 1
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged, left_count + right_count + comparisons


def count_sorting_comparisons(raw: SortingRequest | dict[str, object]) -> SortingResult:
    """Validate one request, sort its input with both implementations, and count comparisons."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if isinstance(raw, SortingRequest):
        request = raw
    elif isinstance(raw, dict):
        refused = _precheck(raw)
        if refused is not None:
            return refused
        try:
            request = SortingRequest.model_validate(raw)
        except ValidationError as exc:
            return _refused(_safe_request_id(raw), _code_from(exc), _safe_task_id(raw))
    else:
        return _refused("sim-rejected", "malformed")
    if _contains_secret(request.model_dump(mode="json")):
        return _refused(request.request_id, "malformed")
    values, inputs = request_inputs(request)
    insertion_output, insertion_comparisons, shifts = insertion_sort_counts(values)
    merge_output, merge_comparisons = merge_sort_counts(values)
    expected = sorted(values)
    consistent = insertion_output == expected and merge_output == expected
    if request.key_repeat is not None:
        assumptions = REPEATED_KEYS_ASSUMPTIONS
    else:
        assumptions = RUNS_ASSUMPTIONS if request.run_length is not None else MODEL_ASSUMPTIONS
    return SortingResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question,
        executed=True,
        status="completed" if consistent else "failed",
        inputs=inputs,
        counts=SortingCounts(
            insertion_sort_comparisons=insertion_comparisons,
            insertion_sort_shifts=shifts,
            merge_sort_comparisons=merge_comparisons,
        )
        if consistent
        else None,
        consistency=SortingConsistency(within_tolerance=consistent),
        errors=[] if consistent else [{"code": "reference_mismatch", "message": _MESSAGES["reference_mismatch"]}],
        warnings=list(_WARNINGS),
        assumptions=list(assumptions) + list(request.assumptions),
        checks=["schema", "limits", "sorted_outputs"],
        provenance=SortingProvenance(),
    )


def _precheck(raw: dict[str, object]) -> SortingResult | None:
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
    if raw.get("simulator", SORTING_SIMULATOR_NAME) != SORTING_SIMULATOR_NAME:
        return _refused(request_id, "unsupported", task_id)
    if raw.get("simulator_version", SORTING_SIMULATOR_VERSION) != SORTING_SIMULATOR_VERSION:
        return _refused(request_id, "unsupported", task_id)
    return None


def _refused(request_id: str, code: str, task_id: str | None = None) -> SortingResult:
    return SortingResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        task_id=task_id,
        executed=False,
        status="failed",
        errors=[{"code": code, "message": _MESSAGES[code]}],
        checks=["schema"],
        provenance=SortingProvenance(),
    )


def _safe_request_id(raw: dict[str, object]) -> str:
    value = raw.get("request_id")
    if isinstance(value, str) and _REQUEST_ID.fullmatch(value) and not _contains_secret(value):
        return value
    return "sim-rejected"


def _safe_task_id(raw: dict[str, object]) -> str | None:
    value = raw.get("task_id")
    if isinstance(value, str) and _TASK_ID.fullmatch(value) and not _contains_secret(value):
        return value
    return None


def _result_id(request_id: str) -> str:
    suffix = request_id.removeprefix("sim-") if _REQUEST_ID.fullmatch(request_id) else "rejected"
    return f"sortres-{suffix}"


def _code_from(exc: ValidationError) -> str:
    text = str(exc)
    for code in _CODES:
        if code in text:
            return code
    return "malformed"
