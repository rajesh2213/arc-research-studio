"""Restricted comparison programs over a fixed number of keys (, C6 capability). A program is a JSON tree of four node kinds and nothing else: * ``{"op": "seq", "steps": [...]}`` runs its steps in order;
* ``{"op": "cmp_swap", "i": p, "j": q}`` compares the keys at positions p and q and swaps them when the key at p is larger, so afterwards position p holds the smaller key (one comparison);
* ``{"op": "if_le", "i": p, "j": q, "then": node, "else": node}`` compares the keys at p and q and continues with ``then`` when the key at p is less than or equal to the key at q, otherwise with ``else`` (one comparison);
* ``{"op": "permute", "order": [...]}`` rearranges positions without comparing: new position k receives the key that was at ``order[k]``. There are no loops, names, arithmetic or calls, so every program terminates after at most its node count steps.
Programs only compare keys with each other, so their behaviour on an input depends only on its order type (which
keys are smaller, equal or larger). Enumerating every order type of n keys therefore covers every input of n keys,
ties included; it says nothing about any other n. This module is the representation, its validator, its interpreter, an identity tracer used to recognise duplicate
candidates, the trusted references, and a symbolic order-entailment proof. It runs nothing but these in-process
walks of a validated tree; it never evaluates text or code."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from itertools import product
from math import comb, factorial
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

FAMILIES = ("sort", "select", "min_max", "merge")
MIN_SIZE = 2
MAX_SIZE = 6
MAX_NODES = 4096
MAX_NESTING = 64
_NODE_KEYS = {
    "seq": {"op", "steps"},
    "cmp_swap": {"op", "i", "j"},
    "if_le": {"op", "i", "j", "then", "else"},
    "permute": {"op", "order"},
}
# Published minimum worst-case comparison counts, transcribed for the sizes this capability supports. They are
# references for an audit, not results ARC derived, and no person has reviewed the transcription here.
_SORT_OPTIMA = {2: 1, 3: 3, 4: 5, 5: 7, 6: 10}
_SORT_SOURCE = "Knuth, The Art of Computer Programming Vol. 3, Sec. 5.3.1 (minimum-comparison sorting, n <= 6)"
_MIN_MAX_SOURCE = "Pohl (1972), A sorting problem and its complexity: ceil(3n/2) - 2"
_SELECT_EXTREME_SOURCE = "Every key other than the selected extreme must lose (or win) at least one comparison: n - 1"
_SELECT_SECOND_SOURCE = "Kislitsyn (1964); Knuth, The Art of Computer Programming Vol. 3, Sec. 5.3.3: n - 2 + ceil(log2 n)"
_MERGE_INSERT_SOURCE = "Knuth, The Art of Computer Programming Vol. 3, Sec. 5.3.2 (binary insertion is optimal): ceil(log2(n + 1))"
_MERGE_BALANCED_SOURCE = "Knuth, The Art of Computer Programming Vol. 3, Sec. 5.3.2 (Graham and Karp): M(m, m) = 2m - 1, M(m, m + 1) = 2m"


class AlgorithmTask(BaseModel):
    """One problem of the family: which goal, how many keys, and the typed limits candidates must respect."""

    model_config = ConfigDict(extra="forbid")

    family: Literal["sort", "select", "min_max", "merge"]
    size: int = Field(ge=MIN_SIZE, le=MAX_SIZE)
    rank: int | None = None
    split: int | None = None
    max_comparisons: int | None = Field(default=None, ge=1)
    max_nodes: int | None = Field(default=None, ge=1, le=MAX_NODES)

    @model_validator(mode="after")
    def _consistent(self) -> "AlgorithmTask":
        if (self.family == "select") != (self.rank is not None):
            raise ValueError("rank is required for select and only for select")
        if self.rank is not None and not 0 <= self.rank < self.size:
            raise ValueError(f"rank must be from 0 to {self.size - 1}")
        if (self.family == "merge") != (self.split is not None):
            raise ValueError("split is required for merge and only for merge")
        if self.split is not None and not 1 <= self.split < self.size:
            raise ValueError(f"split must be from 1 to {self.size - 1}")
        if self.max_comparisons is not None:
            if self.max_comparisons > comb(self.size, 2):
                raise ValueError(f"max_comparisons may be at most {comb(self.size, 2)}, the number of distinct pairs")
            if self.max_comparisons < lower_bound(self):
                raise ValueError(
                    f"max_comparisons {self.max_comparisons} is below the information-theoretic lower bound {lower_bound(self)}; "
                    "no comparison procedure can meet it"
                )
        return self

    @property
    def comparisons_budget(self) -> int:
        return self.max_comparisons or comb(self.size, 2)

    @property
    def nodes_budget(self) -> int:
        return self.max_nodes or MAX_NODES

    def outputs(self) -> list[int]:
        """Positions whose final contents the goal constrains."""
        if self.family == "select":
            return [self.rank]
        if self.family == "min_max":
            return [0, self.size - 1]
        return list(range(self.size))

    def describe(self) -> str:
        if self.family == "sort":
            return f"sort {self.size} keys into nondecreasing order"
        if self.family == "select":
            return f"place the key of rank {self.rank} (0 = smallest) among {self.size} keys at position {self.rank}"
        if self.family == "min_max":
            return f"place the smallest of {self.size} keys at position 0 and the largest at position {self.size - 1}"
        return f"merge sorted runs of {self.split} and {self.size - self.split} keys into one nondecreasing sequence"


def parse_task(raw: Any) -> tuple[AlgorithmTask | None, list[dict[str, str]]]:
    """A task, or field-level issues. ``outside_capability`` marks a well-formed request this capability cannot serve."""
    if isinstance(raw, AlgorithmTask):
        return raw, []
    if not isinstance(raw, dict):
        return None, [{"field": "task", "code": "invalid", "message": "The task must be a mapping with at least 'family' and 'size'."}]
    family, size = raw.get("family"), raw.get("size")
    outside = []
    if isinstance(family, str) and family not in FAMILIES:
        outside.append(
            {
                "field": "family",
                "code": "outside_capability",
                "message": f"a representation, validator and evaluation for the '{family}' family (this capability covers {', '.join(FAMILIES)})",
            }
        )
    if isinstance(size, int) and not isinstance(size, bool) and size > MAX_SIZE:
        outside.append(
            {
                "field": "size",
                "code": "outside_capability",
                "message": f"an exhaustive checker for more than {MAX_SIZE} keys (this capability enumerates every order type, so it is bounded to {MAX_SIZE})",
            }
        )
    if outside:
        return None, outside
    try:
        return AlgorithmTask.model_validate(raw), []
    except ValidationError as exc:
        return None, [
            {"field": ".".join(str(part) for part in error["loc"]) or "task", "code": error["type"], "message": error["msg"]}
            for error in exc.errors()
        ]


def lower_bound(task: AlgorithmTask) -> int:
    """ceil(log2(number of possible answers)): any comparison procedure needs at least this many in the worst case."""
    n = task.size
    if task.family == "sort":
        outcomes = factorial(n)
    elif task.family == "merge":
        outcomes = comb(n, task.split)
    elif task.family == "select":
        outcomes = n * comb(n - 1, task.rank)
    else:
        outcomes = n * (n - 1)
    return (outcomes - 1).bit_length()


def known_optimum(task: AlgorithmTask) -> dict[str, Any] | None:
    """The published minimum worst-case comparison count for this task, when one is recorded here."""
    n = task.size
    if task.family == "sort":
        return {"value": _SORT_OPTIMA[n], "source": _SORT_SOURCE}
    if task.family == "min_max":
        return {"value": (3 * n + 1) // 2 - 2, "source": _MIN_MAX_SOURCE}
    if task.family == "select":
        if task.rank in (0, n - 1):
            return {"value": n - 1, "source": _SELECT_EXTREME_SOURCE}
        if task.rank in (1, n - 2):
            return {"value": n - 2 + (n - 1).bit_length(), "source": _SELECT_SECOND_SOURCE}
        return None
    small, large = sorted((task.split, n - task.split))
    if small == 1:
        return {"value": large.bit_length(), "source": _MERGE_INSERT_SOURCE}
    if large - small <= 1:
        return {"value": small + large - 1, "source": _MERGE_BALANCED_SOURCE}
    return None




@lru_cache(maxsize=None)
def order_types(size: int) -> tuple[tuple[int, ...], ...]:
    """Every order type of ``size`` keys, ties included, as values 0..k-1 with every value used."""
    return tuple(values for values in product(range(size), repeat=size) if set(values) == set(range(max(values) + 1)))


def satisfies_precondition(task: AlgorithmTask, values: tuple[int, ...]) -> bool:
    if task.family != "merge":
        return True
    first, second = values[: task.split], values[task.split :]
    return list(first) == sorted(first) and list(second) == sorted(second)


def task_inputs(task: AlgorithmTask) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Every admissible order type, and the subset with distinct keys."""
    inputs = [values for values in order_types(task.size) if satisfies_precondition(task, values)]
    return inputs, [values for values in inputs if len(set(values)) == task.size]


def goal_met(task: AlgorithmTask, values: tuple[int, ...] | list[int], output: list[int]) -> bool:
    """The trusted reference: Python's ``sorted`` of the input, compared with the output keys the goal constrains."""
    reference = sorted(values)
    if sorted(output) != reference:
        return False
    if task.family == "select":
        return output[task.rank] == reference[task.rank]
    if task.family == "min_max":
        return output[0] == reference[0] and output[-1] == reference[-1]
    return output == reference




def program_issues(program: Any, size: int, *, max_nodes: int = MAX_NODES) -> list[str]:
    """Structural problems, found by walking the tree without running it. Stops after ``max_nodes`` nodes."""
    issues: list[str] = []
    stack = [(program, 1)]
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > max_nodes:
            return [f"The program has more than {max_nodes} nodes."]
        if depth > MAX_NESTING:
            return [f"The program nests deeper than {MAX_NESTING} levels."]
        if not isinstance(node, dict) or node.get("op") not in _NODE_KEYS:
            issues.append(f"Node {_short(node)} is not one of {', '.join(sorted(_NODE_KEYS))}.")
            continue
        op = node["op"]
        if set(node) != _NODE_KEYS[op]:
            issues.append(f"A {op} node needs exactly {', '.join(sorted(_NODE_KEYS[op]))}.")
            continue
        if op == "seq":
            if not isinstance(node["steps"], list):
                issues.append("A seq node's steps must be a list.")
                continue
            stack.extend((step, depth + 1) for step in node["steps"])
        elif op == "permute":
            order = node["order"]
            if not isinstance(order, list) or sorted(order) != list(range(size)) or any(isinstance(item, bool) for item in order):
                issues.append(f"A permute order must list each position 0..{size - 1} exactly once.")
        else:
            positions = [node["i"], node["j"]]
            if any(isinstance(item, bool) or not isinstance(item, int) or not 0 <= item < size for item in positions):
                issues.append(f"Positions must be integers from 0 to {size - 1}.")
            elif node["i"] == node["j"]:
                issues.append(f"A {op} node compares position {node['i']} with itself.")
            if op == "if_le":
                stack.extend([(node["then"], depth + 1), (node["else"], depth + 1)])
    return issues


def _short(node: Any) -> str:
    text = json.dumps(node, sort_keys=True, default=str)
    return text if len(text) <= 60 else text[:57] + "..."


def node_count(program: dict[str, Any]) -> int:
    stack, count = [program], 0
    while stack:
        node = stack.pop()
        count += 1
        if node["op"] == "seq":
            stack.extend(node["steps"])
        elif node["op"] == "if_le":
            stack.extend([node["then"], node["else"]])
    return count


def static_comparisons(program: dict[str, Any]) -> int:
    """Comparisons on the longest syntactic path, feasible or not; an upper bound on the true worst case."""
    op = program["op"]
    if op == "seq":
        return sum(static_comparisons(step) for step in program["steps"])
    if op == "cmp_swap":
        return 1
    if op == "if_le":
        return 1 + max(static_comparisons(program["then"]), static_comparisons(program["else"]))
    return 0


def straight_line(program: dict[str, Any]) -> bool:
    op = program["op"]
    if op == "seq":
        return all(straight_line(step) for step in program["steps"])
    return op != "if_le"




def run(program: dict[str, Any], values: tuple[int, ...] | list[int]) -> tuple[list[int], int]:
    """Execute a validated program on one input: the final arrangement (input positions) and the comparisons made."""
    items = list(range(len(values)))
    count = 0
    stack = [program]
    while stack:
        node = stack.pop()
        op = node["op"]
        if op == "seq":
            stack.extend(reversed(node["steps"]))
        elif op == "permute":
            items = [items[k] for k in node["order"]]
        else:
            count += 1
            i, j = node["i"], node["j"]
            smaller_or_equal = values[items[i]] <= values[items[j]]
            if op == "if_le":
                stack.append(node["then"] if smaller_or_equal else node["else"])
            elif not smaller_or_equal:
                items[i], items[j] = items[j], items[i]
    return items, count


def _trace(node: dict[str, Any], values: tuple[int, ...], items: list[int], trace: list[tuple[int, int]]) -> list[int]:
    op = node["op"]
    if op == "seq":
        for step in node["steps"]:
            items = _trace(step, values, items, trace)
        return items
    if op == "permute":
        return [items[k] for k in node["order"]]
    i, j = node["i"], node["j"]
    trace.append((items[i], items[j]))
    if op == "if_le":
        return _trace(node["then"] if values[items[i]] <= values[items[j]] else node["else"], values, items, trace)
    if values[items[i]] > values[items[j]]:
        items = list(items)
        items[i], items[j] = items[j], items[i]
    return items


def behaviour_key(program: dict[str, Any], task: AlgorithmTask) -> str:
    """Which keys are compared, in order, and where every key ends up, on every admissible distinct-key input.

    Two programs with the same key compare the same keys and produce the same arrangement everywhere, so they are
    one method however their trees are written. Computed by a separate recursive tracer, not the interpreter.
    """
    _, distinct = task_inputs(task)
    signature = []
    for values in distinct:
        trace: list[tuple[int, int]] = []
        signature.append([list(values), trace, _trace(program, values, list(range(task.size)), trace)])
    return hashlib.sha256(json.dumps(signature, separators=(",", ":")).encode("utf-8")).hexdigest()



_UNKNOWN, _LE, _LT = 0, 1, 2


def _assume(relation: tuple[tuple[int, ...], ...], low: int, high: int, strict: bool) -> tuple[tuple[int, ...], ...] | None:
    """Add key(low) <= key(high) (or <) to a transitively closed relation; None when that contradicts it."""
    if relation[high][low] == _LT or (strict and relation[high][low] >= _LE):
        return None
    rows = [list(row) for row in relation]
    size = len(rows)
    below = [(x, relation[x][low]) for x in range(size) if x == low or relation[x][low]]
    above = [(y, relation[high][y]) for y in range(size) if y == high or relation[high][y]]
    for x, left in below:
        for y, right in above:
            level = _LT if strict or left == _LT or right == _LT else _LE
            if x == y:
                if level == _LT:
                    return None
                continue
            if level > rows[x][y]:
                rows[x][y] = level
    return tuple(tuple(row) for row in rows)


def _unmet(task: AlgorithmTask, relation: tuple[tuple[int, ...], ...], items: tuple[int, ...]) -> list[str]:
    """Goal facts this path's comparisons do not entail."""
    n = task.size

    def known(a: int, b: int) -> bool:
        return a == b or relation[a][b] >= _LE

    if task.family in ("sort", "merge"):
        return [f"key {items[p]} <= key {items[p + 1]}" for p in range(n - 1) if not known(items[p], items[p + 1])]
    if task.family == "min_max":
        low, high = items[0], items[-1]
        return [f"key {low} <= key {y}" for y in range(n) if not known(low, y)] + [f"key {y} <= key {high}" for y in range(n) if not known(y, high)]
    chosen = items[task.rank]
    below = sum(1 for y in range(n) if y != chosen and known(y, chosen))
    above = sum(1 for y in range(n) if y != chosen and known(chosen, y))
    if below >= task.rank and above >= n - 1 - task.rank:
        return []
    return [f"key {chosen} has {below} keys known <= it and {above} known >= it; rank {task.rank} needs {task.rank} and {n - 1 - task.rank}"]


def _copy(program: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(program))


def _indexed(program: dict[str, Any]) -> dict[int, int]:
    """Pre-order index of every comparison node, keyed by object identity of the given (unshared) tree."""
    index: dict[int, int] = {}
    stack = [program]
    position = 0
    while stack:
        node = stack.pop()
        if node["op"] in ("cmp_swap", "if_le"):
            index[id(node)] = position
        position += 1
        if node["op"] == "seq":
            stack.extend(reversed(node["steps"]))
        elif node["op"] == "if_le":
            stack.extend([node["else"], node["then"]])
    return index


def prove(program: dict[str, Any], task: AlgorithmTask) -> dict[str, Any]:
    """Walk every feasible comparison path symbolically and check that each path's facts entail the goal.

    Facts are ``key(a) <= key(b)`` and ``key(a) < key(b)`` over input keys, closed transitively; a branch whose facts
    contradict is infeasible and skipped. Every feasible path is realised by some input, so the longest one is the
    exact worst case over all inputs of this size. For a path that does not entail the goal, a witness input is
    searched among the order types that satisfy the path's facts. This uses no interpreter and no reference sort.
    """
    program = _copy(program)
    index = _indexed(program)
    n = task.size
    relation: tuple[tuple[int, ...], ...] | None = tuple(tuple(_UNKNOWN for _ in range(n)) for _ in range(n))
    if task.family == "merge":
        for start, stop in ((0, task.split), (task.split, n)):
            for key in range(start, stop - 1):
                relation = _assume(relation, key, key + 1, False)
    outcomes: dict[int, set[str]] = {}
    leaves = 0
    worst = 0
    unproven: list[dict[str, Any]] = []
    work: list[tuple[tuple[dict[str, Any], ...], tuple[int, ...], Any, int, tuple[tuple[int, str, int], ...]]] = [
        ((program,), tuple(range(n)), relation, 0, ())
    ]
    while work:
        rest, items, relation, count, path = work.pop()
        if not rest:
            leaves += 1
            worst = max(worst, count)
            unmet = _unmet(task, relation, items)
            if unmet:
                unproven.append({"path": [list(step) for step in path], "arrangement": list(items), "unmet": unmet})
            continue
        node, rest = rest[0], rest[1:]
        op = node["op"]
        if op == "seq":
            work.append((tuple(node["steps"]) + rest, items, relation, count, path))
            continue
        if op == "permute":
            work.append((rest, tuple(items[k] for k in node["order"]), relation, count, path))
            continue
        a, b = items[node["i"]], items[node["j"]]
        seen = outcomes.setdefault(index[id(node)], set())
        swapped = list(items)
        swapped[node["i"]], swapped[node["j"]] = swapped[node["j"]], swapped[node["i"]]
        greater = _assume(relation, b, a, True)
        if greater is not None:
            seen.add("gt")
            following = (node["else"], *rest) if op == "if_le" else rest
            work.append((following, items if op == "if_le" else tuple(swapped), greater, count + 1, (*path, (b, "<", a))))
        smaller = _assume(relation, a, b, False)
        if smaller is not None:
            seen.add("le")
            following = (node["then"], *rest) if op == "if_le" else rest
            work.append((following, items, smaller, count + 1, (*path, (a, "<=", b))))
    witnesses = [_witness(task, item) for item in unproven]
    found = [item for item in witnesses if item is not None]
    return {
        "proven": not unproven,
        "feasible_paths": leaves,
        "worst_case": worst,
        "unproven_paths": len(unproven),
        "unproven_example": unproven[0] if unproven else None,
        "witnesses": found[:5],
        "witness_count": len(found),
        "outcomes": {str(key): sorted(value) for key, value in sorted(outcomes.items())},
    }


def _witness(task: AlgorithmTask, unproven: dict[str, Any]) -> dict[str, Any] | None:
    """An admissible input that follows this path and misses the goal, if one exists."""
    inputs, _ = task_inputs(task)
    for values in inputs:
        if all(values[a] <= values[b] if rel == "<=" else values[a] < values[b] for a, rel, b in unproven["path"]):
            output = [values[k] for k in unproven["arrangement"]]
            if not goal_met(task, values, output):
                return {"input": list(values), "output": output, "path": unproven["path"]}
    return None


def simplify(program: dict[str, Any], outcomes: dict[str, list[str]], size: int) -> dict[str, Any]:
    """Remove comparisons whose result is the same on every feasible path through them.

    A comparison that always takes one branch is replaced by that branch (a swap that always happens becomes a
    permute), so the program behaves identically on every input and makes fewer comparisons.
    """
    program = _copy(program)
    index = _indexed(program)

    def rebuild(node: dict[str, Any]) -> dict[str, Any] | None:
        op = node["op"]
        if op == "seq":
            steps = []
            for step in node["steps"]:
                kept = rebuild(step)
                if kept is None:
                    continue
                steps.extend(kept["steps"] if kept["op"] == "seq" else [kept])
            return {"op": "seq", "steps": steps}
        if op == "permute":
            return node
        seen = set(outcomes.get(str(index[id(node)]), []))
        if op == "cmp_swap":
            if seen == {"gt"}:
                order = list(range(size))
                order[node["i"]], order[node["j"]] = order[node["j"]], order[node["i"]]
                return {"op": "permute", "order": order}
            return None if seen != {"le", "gt"} else node
        if seen == {"le"}:
            return rebuild(node["then"])
        if seen == {"gt"}:
            return rebuild(node["else"])
        if not seen:
            return None
        empty = {"op": "seq", "steps": []}
        return {"op": "if_le", "i": node["i"], "j": node["j"], "then": rebuild(node["then"]) or empty, "else": rebuild(node["else"]) or empty}

    return rebuild(program) or {"op": "seq", "steps": []}
