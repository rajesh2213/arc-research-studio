"""Scripted candidate generator for comparison programs (, C6 capability). The generator turns an ``AlgorithmTask`` into several candidate programs by declared strategies, each labelled by
how it was obtained: * ``search``: a decision tree built by searching over the key orderings still consistent with the comparisons made so far, choosing each comparison by a stated splitting rule. No known algorithm is encoded; the rule and the goal are all it uses. Three rules are tried: minimax, balanced and first-unresolved;
* ``known_method``: a transcription of a textbook procedure (odd-even transposition);
* ``transformation``: a justified rewrite of another construction (pruning comparators that cannot reach the positions the goal constrains). Every construction is validated, checked against the typed budgets, and compared with the baselines and earlier
constructions by behaviour before it becomes a seed; rejected constructions are kept in the report with a typed
reason. Nothing here calls a model or runs candidate code. A future model-assisted generator can replace this class
by returning the same ``GenerationResult``."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import permutations
from typing import Any, Callable, Literal

from agents.decision_record import ArtifactRef
from agents.method_development import CandidateSeed
from science.comparison_programs import (
    MAX_NODES,
    AlgorithmTask,
    node_count,
    program_issues,
    static_comparisons,
    straight_line,
)
from science.independent_validation import canonical_fingerprint

GENERATOR_NAME = "scripted_comparison_generator"
GENERATOR_VERSION = "d3.0"
ConstructionKind = Literal["search", "known_method", "transformation"]


@dataclass(frozen=True)
class Construction:
    """One strategy's output: a program, or the reason the strategy does not apply to this task."""

    strategy: str
    kind: ConstructionKind
    description: str
    program: dict[str, Any] | None = None
    not_applicable: str | None = None
    derived_from: str | None = None


@dataclass(frozen=True)
class GenerationResult:
    seeds: list[CandidateSeed] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


Strategy = Callable[[AlgorithmTask], Construction]




def _admissible(task: AlgorithmTask) -> list[tuple[int, ...]]:
    """Rank vectors (rank of the key at each position) consistent with the task's precondition."""
    ranks = list(permutations(range(task.size)))
    if task.family != "merge":
        return ranks
    split = task.split
    return [r for r in ranks if list(r[:split]) == sorted(r[:split]) and list(r[split:]) == sorted(r[split:])]


def _goal(task: AlgorithmTask, ranks: tuple[int, ...]) -> Any:
    if task.family == "select":
        return ranks.index(task.rank)
    if task.family == "min_max":
        return ranks.index(0), ranks.index(task.size - 1)
    return ranks


def _leaf(task: AlgorithmTask, ranks: tuple[int, ...]) -> dict[str, Any]:
    n = task.size
    if task.family == "select":
        order = list(range(n))
        chosen = ranks.index(task.rank)
        order[task.rank], order[chosen] = order[chosen], order[task.rank]
    elif task.family == "min_max":
        low, high = ranks.index(0), ranks.index(n - 1)
        order = [low, *(k for k in range(n) if k not in (low, high)), high]
    else:
        order = sorted(range(n), key=lambda k: ranks[k])
    return {"op": "seq", "steps": []} if order == list(range(n)) else {"op": "permute", "order": order}


def _decision_tree(task: AlgorithmTask, rule: str) -> dict[str, Any]:
    """Compare positions i < j only, so equal keys follow the branch of their input order and stay correct."""
    pairs = [(i, j) for i in range(task.size) for j in range(i + 1, task.size)]

    def build(group: list[tuple[int, ...]]) -> dict[str, Any]:
        if len({_goal(task, ranks) for ranks in group}) == 1:
            return _leaf(task, group[0])
        best = None
        for i, j in pairs:
            low = [ranks for ranks in group if ranks[i] < ranks[j]]
            high = [ranks for ranks in group if ranks[i] > ranks[j]]
            if not low or not high:
                continue
            goals = (len({_goal(task, r) for r in low}), len({_goal(task, r) for r in high}))
            if rule == "minimax":
                score: tuple[int, ...] = (max(goals), max(len(low), len(high)))
            elif rule == "balanced":
                score = (goals[0] ** 2 + goals[1] ** 2, len(low) ** 2 + len(high) ** 2)
            else:
                score = ()
            if best is None or score < best[0]:
                best = (score, i, j, low, high)
            if rule == "first_unresolved":
                break
        _, i, j, low, high = best
        return {"op": "if_le", "i": i, "j": j, "then": build(low), "else": build(high)}

    return build(_admissible(task))


def greedy_minimax(task: AlgorithmTask) -> Construction:
    return Construction(
        "greedy_minimax",
        "search",
        "Decision tree: at each step compare the pair that minimises the larger number of answers still possible.",
        _decision_tree(task, "minimax"),
    )


def greedy_balanced(task: AlgorithmTask) -> Construction:
    return Construction(
        "greedy_balanced",
        "search",
        "Decision tree: at each step compare the pair that minimises the sum of squared answer counts of the two branches.",
        _decision_tree(task, "balanced"),
    )


def first_unresolved(task: AlgorithmTask) -> Construction:
    return Construction(
        "first_unresolved",
        "search",
        "Decision tree: at each step compare the first pair, in index order, whose order is still unknown.",
        _decision_tree(task, "first_unresolved"),
    )




def _odd_even_transposition(size: int) -> dict[str, Any]:
    return {
        "op": "seq",
        "steps": [{"op": "cmp_swap", "i": i, "j": i + 1} for round_ in range(size) for i in range(round_ % 2, size - 1, 2)],
    }


def odd_even_transposition(task: AlgorithmTask) -> Construction:
    return Construction(
        "odd_even_transposition",
        "known_method",
        "Textbook odd-even transposition network: n rounds of adjacent compare-exchanges, which sorts every input.",
        _odd_even_transposition(task.size),
    )


def prune_to_outputs(program: dict[str, Any], outputs: list[int]) -> dict[str, Any]:
    """Drop compare-exchanges that cannot influence the constrained positions (straight-line programs only).

    Walking backwards, a position is live if its contents can still reach a constrained position. A
    compare-exchange touching no live position changes only contents that never reach one, so removing it leaves
    every constrained position's final key unchanged on every input.
    """
    live = set(outputs)
    kept = []
    for step in reversed(program["steps"]):
        if step["i"] in live or step["j"] in live:
            live |= {step["i"], step["j"]}
            kept.append(step)
    return {"op": "seq", "steps": list(reversed(kept))}


def pruned_odd_even_transposition(task: AlgorithmTask) -> Construction:
    return Construction(
        "pruned_odd_even_transposition",
        "transformation",
        "Odd-even transposition with every compare-exchange removed that cannot reach a position the goal constrains.",
        prune_to_outputs(_odd_even_transposition(task.size), task.outputs()),
        derived_from="odd_even_transposition",
    )


DEFAULT_STRATEGIES: tuple[Strategy, ...] = (
    greedy_minimax,
    greedy_balanced,
    first_unresolved,
    odd_even_transposition,
    pruned_odd_even_transposition,
)




class ScriptedComparisonGenerator:
    """Runs each strategy, screens its construction, and returns the accepted ones as ``generated`` seeds."""

    name = GENERATOR_NAME
    version = GENERATOR_VERSION

    def __init__(self, strategies: tuple[Strategy, ...] = DEFAULT_STRATEGIES) -> None:
        self.strategies = tuple(strategies)

    def generate(self, task: AlgorithmTask, baselines: list[dict[str, Any]], key: Callable[[dict[str, Any]], str]) -> GenerationResult:
        """``baselines`` are baseline payloads; ``key`` is the capability's identity for a valid payload."""
        known = {key(payload): f"baseline {index + 1}" for index, payload in enumerate(baselines)}
        proposals: list[dict[str, Any]] = []
        seeds: list[CandidateSeed] = []
        for strategy in self.strategies:
            construction = strategy(task)
            entry: dict[str, Any] = {
                "strategy": construction.strategy,
                "kind": construction.kind,
                "description": construction.description,
                "derived_from": construction.derived_from,
            }
            status, detail = self._screen(task, construction, known, key)
            entry.update(status=status, **detail)
            proposals.append(entry)
            if status != "accepted":
                continue
            program = construction.program
            known[detail["behaviour_key"]] = construction.strategy
            seeds.append(
                CandidateSeed(
                    payload={"program": program},
                    rationale=f"Generated by {construction.strategy} ({construction.kind}): {construction.description}",
                    origin="generated",
                    source=ArtifactRef(
                        kind=f"generator_{construction.kind}",
                        reference=f"{self.name}:{construction.strategy}",
                        fingerprint=canonical_fingerprint(program),
                    ),
                )
            )
        body = {
            "generator": self.name,
            "version": self.version,
            "task": task.model_dump(mode="json"),
            "proposals": proposals,
            "accepted": len(seeds),
            "rejected": len(proposals) - len(seeds),
            "model_used": False,
        }
        return GenerationResult(seeds=seeds, report={**body, "generation_fingerprint": canonical_fingerprint(body)})

    @staticmethod
    def _screen(
        task: AlgorithmTask, construction: Construction, known: dict[str, str], key: Callable[[dict[str, Any]], str]
    ) -> tuple[str, dict[str, Any]]:
        program = construction.program
        if program is None:
            return "not_applicable", {"reason": construction.not_applicable or "The strategy does not apply to this task."}
        issues = program_issues(program, task.size, max_nodes=MAX_NODES)
        if issues:
            return "malformed", {"reason": "; ".join(issues)}
        nodes, comparisons = node_count(program), static_comparisons(program)
        sizes = {"nodes": nodes, "static_comparisons": comparisons, "straight_line": straight_line(program)}
        if nodes > task.nodes_budget:
            return "out_of_budget", {**sizes, "reason": f"{nodes} nodes exceed the budget of {task.nodes_budget}."}
        if comparisons > task.comparisons_budget:
            return "out_of_budget", {**sizes, "reason": f"Up to {comparisons} comparisons exceed the budget of {task.comparisons_budget}."}
        identity = key({"program": program})
        if identity in known:
            return "duplicate", {**sizes, "reason": f"Behaves identically to {known[identity]} on every input.", "duplicate_of": known[identity]}
        return "accepted", {**sizes, "behaviour_key": identity}
