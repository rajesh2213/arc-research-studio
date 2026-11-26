"""D3/C6: comparison programs, the scripted generator, and their evaluation through the shared engine.

Everything here is deterministic and in-process. These tests show that candidates are constructed, screened,
checked and compared as specified; they are not a discovery evaluation, and matching a published optimum is a
rediscovery of a known result.
"""

from __future__ import annotations

import copy
import inspect
from pathlib import Path
from typing import Any

import pytest

import science.comparison_candidates as comparison_candidates
from agents.method_development import CapabilityUnavailable, MethodBudget, ProblemSpecification, develop_methods, reproduce, verify_record
from agents.method_stage import MethodStageConfig, StageInputs, build_problem
from science.comparison_candidates import ComparisonProgramCapability
from science.comparison_generator import (
    Construction,
    ScriptedComparisonGenerator,
    first_unresolved,
    greedy_minimax,
    odd_even_transposition,
)
from science.comparison_programs import (
    AlgorithmTask,
    behaviour_key,
    known_optimum,
    lower_bound,
    order_types,
    parse_task,
    program_issues,
    prove,
    run,
    task_inputs,
)
from science.comparison_seeding import ComparisonSeeding, default_baselines

_SRC = Path(__file__).resolve().parents[2] / "src"


def _swap(i: int, j: int) -> dict[str, Any]:
    return {"op": "cmp_swap", "i": i, "j": j}


def _seq(*steps: dict[str, Any]) -> dict[str, Any]:
    return {"op": "seq", "steps": list(steps)}


def _oet(size: int) -> dict[str, Any]:
    return odd_even_transposition(AlgorithmTask(family="sort", size=size)).program


def _caller(program: dict[str, Any], text: str = "Supplied by the author.") -> dict[str, Any]:
    return {"payload": {"program": program}, "rationale": text}


def _problem(task: dict[str, Any], *, caller: list[dict[str, Any]] | None = None, budget: MethodBudget | None = None, seeding: Any = None, **preferences: Any):
    seeding = seeding or ComparisonSeeding()
    inputs = StageInputs(
        question="Which comparison procedure solves this task with fewest worst-case comparisons?",
        hypotheses=[],
        critique=None,
        evidence_ids=[],
        computation=None,
        caller_seeds=list(caller or []),
        preferences={"task": task, **preferences},
    )
    result = seeding.seed(inputs)
    config = MethodStageConfig(
        capability=ComparisonProgramCapability(), seeding=seeding, budget=budget or MethodBudget(max_candidates=10, max_revisions=4, max_depth=2)
    )
    return build_problem(inputs, result.framing, config), result


def _develop(task: dict[str, Any], **kwargs: Any) -> tuple[dict[str, Any], Any]:
    problem, result = _problem(task, **kwargs)
    return develop_methods(problem, result.seeds, ComparisonProgramCapability()), result


def _by_origin(record: dict[str, Any], origin: str) -> list[dict[str, Any]]:
    return [item for item in record["candidates"] if item["origin"] == origin]


                                                                                    


@pytest.mark.parametrize(
    ("raw", "field", "code"),
    [
        ({"family": "select", "size": 5}, "task", "value_error"),
        ({"family": "select", "size": 5, "rank": 5}, "task", "value_error"),
        ({"family": "merge", "size": 4, "split": 4}, "task", "value_error"),
        ({"family": "sort", "size": 4, "rank": 1}, "task", "value_error"),
        ({"family": "sort", "size": 5, "max_comparisons": 6}, "task", "value_error"),
        ({"family": "sort", "size": 1}, "size", "greater_than_equal"),
        ({"family": "sort", "size": 4, "colour": "red"}, "colour", "extra_forbidden"),
    ],
)
def test_malformed_tasks_get_field_level_errors(raw: dict[str, Any], field: str, code: str) -> None:
    task, errors = parse_task(raw)
    assert task is None and {"field": field, "code": code} in [{"field": item["field"], "code": item["code"]} for item in errors]


def test_well_formed_requests_beyond_the_capability_are_outside_it_not_invalid() -> None:
    for raw, field in (({"family": "hash_lookup", "size": 4}, "family"), ({"family": "sort", "size": 7}, "size")):
        task, errors = parse_task(raw)
        assert task is None and [(item["field"], item["code"]) for item in errors] == [(field, "outside_capability")]
    _, errors = parse_task({"family": "sort", "size": 5, "max_comparisons": 6})
    assert "below the information-theoretic lower bound 7" in errors[0]["message"]


def test_inputs_cover_every_order_type_and_references_are_exact() -> None:
    assert [len(order_types(n)) for n in range(2, 6)] == [3, 13, 75, 541]
    inputs, distinct = task_inputs(AlgorithmTask(family="merge", size=4, split=2))
    assert all(list(v[:2]) == sorted(v[:2]) and list(v[2:]) == sorted(v[2:]) for v in inputs) and len(distinct) == 6
    assert [lower_bound(AlgorithmTask(family="sort", size=n)) for n in range(2, 7)] == [1, 3, 5, 7, 10]
    assert known_optimum(AlgorithmTask(family="min_max", size=6))["value"] == 7
    assert known_optimum(AlgorithmTask(family="select", size=5, rank=2)) is None


                                                                                     


@pytest.mark.parametrize(
    ("program", "fragment"),
    [
        ({"op": "loop", "body": []}, "is not one of"),
        ({"op": "cmp_swap", "i": 0, "j": 1, "k": 2}, "needs exactly"),
        (_swap(0, 4), "integers from 0 to 3"),
        (_swap(True, 1), "integers from 0 to 3"),
        (_swap(2, 2), "with itself"),
        ({"op": "permute", "order": [0, 0, 1, 2]}, "exactly once"),
        ({"op": "seq", "steps": "cmp_swap"}, "must be a list"),
        ("print('x')", "is not one of"),
    ],
)
def test_static_validation_rejects_malformed_programs_without_running_them(program: Any, fragment: str) -> None:
    assert any(fragment in issue for issue in program_issues(program, 4))


def test_nesting_and_size_limits_are_enforced() -> None:
    deep: dict[str, Any] = _swap(0, 1)
    for _ in range(70):
        deep = _seq(deep)
    assert "nests deeper" in program_issues(deep, 4)[0]
    assert "more than 10 nodes" in program_issues(_seq(*[_swap(0, 1)] * 20), 4, max_nodes=10)[0]


def test_the_interpreter_matches_the_reference_on_every_order_type() -> None:
    for values in order_types(4):
        arrangement, comparisons = run(_oet(4), values)
        assert [values[k] for k in arrangement] == sorted(values) and comparisons == 6


def test_identity_is_behaviour_not_spelling() -> None:
    task = AlgorithmTask(family="sort", size=3)
    plain = _seq(_swap(0, 1), _swap(1, 2), _swap(0, 1))
    nested = _seq(_seq(_swap(0, 1)), _seq(_swap(1, 2), _seq(_swap(0, 1))))
    branching = _seq(
        {"op": "if_le", "i": 0, "j": 1, "then": _seq(), "else": {"op": "permute", "order": [1, 0, 2]}},
        _swap(1, 2),
        _swap(0, 1),
    )
    assert behaviour_key(plain, task) == behaviour_key(nested, task) == behaviour_key(branching, task)
    assert behaviour_key(_seq(_swap(1, 2), _swap(0, 1), _swap(1, 2)), task) != behaviour_key(plain, task)


                                                                                   


def test_the_proof_and_execution_agree_on_correct_programs_and_their_worst_case() -> None:
    task = AlgorithmTask(family="sort", size=5)
    proof = prove(_oet(5), task)
    assert proof["proven"] and proof["worst_case"] == 10 and proof["witnesses"] == []
    tree = greedy_minimax(task).program
    proof = prove(tree, task)
    executed = max(run(tree, values)[1] for values in order_types(5))
    assert proof["proven"] and proof["worst_case"] == executed == 7


def test_ties_are_covered_a_program_correct_on_distinct_keys_can_fail_on_equal_ones() -> None:
    task = AlgorithmTask(family="sort", size=3)
    oet = _oet(3)
    trap = {"op": "if_le", "i": 0, "j": 1, "then": {"op": "if_le", "i": 1, "j": 0, "then": _seq(), "else": oet}, "else": oet}
    _, distinct = task_inputs(task)
    assert all([v[k] for k in run(trap, v)[0]] == sorted(v) for v in distinct)
    proof = prove(trap, task)
    assert not proof["proven"] and proof["witnesses"]
    witness = proof["witnesses"][0]
    assert len(set(witness["input"])) < 3 and witness["output"] != sorted(witness["input"])
    assert [witness["input"][k] for k in run(trap, witness["input"])[0]] == witness["output"]


                                                                                      


def _key(task: AlgorithmTask):
    return lambda payload: f"registered:{payload['registered']}" if "registered" in payload else behaviour_key(payload["program"], task)


def test_generation_is_deterministic_diverse_and_labelled() -> None:
    task = AlgorithmTask(family="sort", size=5)
    baselines = [seed.payload for seed in default_baselines(task)]
    first = ScriptedComparisonGenerator().generate(task, baselines, _key(task))
    second = ScriptedComparisonGenerator().generate(task, baselines, _key(task))
    assert first.report == second.report and [s.model_dump() for s in first.seeds] == [s.model_dump() for s in second.seeds]
    statuses = {item["strategy"]: item["status"] for item in first.report["proposals"]}
    assert statuses == {
        "greedy_minimax": "accepted",
        "greedy_balanced": "duplicate",
        "first_unresolved": "accepted",
        "odd_even_transposition": "accepted",
        "pruned_odd_even_transposition": "duplicate",
    }
    assert len({behaviour_key(seed.payload["program"], task) for seed in first.seeds}) == len(first.seeds) == 3
    assert {seed.origin for seed in first.seeds} == {"generated"} and first.report["model_used"] is False
    assert [seed.source.kind for seed in first.seeds] == ["generator_search", "generator_search", "generator_known_method"]
    pruned = next(item for item in first.report["proposals"] if item["strategy"] == "pruned_odd_even_transposition")
    assert pruned["kind"] == "transformation" and pruned["derived_from"] == "odd_even_transposition" and pruned["duplicate_of"] == "odd_even_transposition"


def test_search_strategies_choose_different_comparisons() -> None:
    task = AlgorithmTask(family="min_max", size=4)
    scan, tournament = first_unresolved(task).program, greedy_minimax(task).program
    assert (scan["i"], scan["j"]) == (tournament["i"], tournament["j"]) == (0, 1)
    assert (scan["then"]["i"], scan["then"]["j"]) == (0, 2)
    assert (tournament["then"]["i"], tournament["then"]["j"]) == (2, 3)


def test_constructions_are_rejected_with_typed_reasons_before_any_evaluation() -> None:
    task = AlgorithmTask(family="merge", size=5, split=1, max_comparisons=4)
    baselines = [seed.payload for seed in default_baselines(task)]

    def malformed(task: AlgorithmTask) -> Construction:
        return Construction("self_compare", "search", "Compares a position with itself.", _swap(1, 1))

    def unsupported(task: AlgorithmTask) -> Construction:
        return Construction("needs_loops", "search", "Would need a loop.", not_applicable="The representation has no loops.")

    def copy_of_baseline(task: AlgorithmTask) -> Construction:
        return Construction("renamed_linear_merge", "known_method", "The linear merge again.", copy.deepcopy(baselines[0]["program"]))

    generator = ScriptedComparisonGenerator((malformed, unsupported, copy_of_baseline, odd_even_transposition, greedy_minimax))
    report = generator.generate(task, baselines, _key(task)).report
    statuses = [(item["strategy"], item["status"]) for item in report["proposals"]]
    assert statuses == [
        ("self_compare", "malformed"),
        ("needs_loops", "not_applicable"),
        ("renamed_linear_merge", "duplicate"),
        ("odd_even_transposition", "out_of_budget"),
        ("greedy_minimax", "accepted"),
    ]
    assert report["proposals"][2]["duplicate_of"] == "baseline 1" and "budget of 4" in report["proposals"][3]["reason"]
    assert report["accepted"] == 1 and report["rejected"] == 4


                                                                                         


def test_a_generated_candidate_is_selected_only_after_correctness_and_baseline_comparison() -> None:
    record, result = _develop({"family": "sort", "size": 5})
    assert record["outcome"] == "candidate_selected" and verify_record(record) == []
    selected = record["selection"]["candidate_id"]
    chosen = next(item for item in record["candidates"] if item["candidate_id"] == selected)
    assert chosen["origin"] == "generated_seed" and chosen["source"]["reference"].endswith(":greedy_minimax")
    evaluation = record["evaluations"][selected]
    assert evaluation["measures"]["worst_case_comparisons"] == 7.0
    assert [check["status"] for check in evaluation["checks"]] == ["passed", "passed", "passed"]
    audit = evaluation["checks"][2]["findings"]
    assert any("meets the published optimum 7" in text for text in audit)
    assert all(item["outcome"] == "better" for item in record["comparisons"] if item["candidate_id"] == selected)
    for baseline in _by_origin(record, "baseline"):
        assert record["decisions"][baseline["candidate_id"]]["outcome"] == "promising_but_unvalidated"
    assert any("rediscovery, not a discovery" in text for text in record["limitations"])
    assert reproduce(record, ComparisonProgramCapability())["reproduced"] is True


def test_matching_a_baseline_is_reported_as_no_qualifying_candidate() -> None:
    record, _ = _develop({"family": "sort", "size": 4})
    assert record["outcome"] == "no_candidate_met_criteria" and record["selection"]["candidate_id"] is None
    best = min(record["evaluations"][item["candidate_id"]]["measures"]["worst_case_comparisons"] for item in _by_origin(record, "generated_seed"))
    assert best == 5.0
    assert any("tie" in text for items in record["selection"]["not_eligible"].values() for text in items)


def test_indistinguishable_candidates_tie_and_declared_tie_breaks_decide() -> None:
    tournament = _seq(_swap(0, 1), _swap(2, 3), _swap(0, 2), _swap(1, 3))
    problem, result = _problem({"family": "min_max", "size": 4}, caller=[_caller(tournament, "Pairwise tournament (known method).")])
    capability = ComparisonProgramCapability()
    untied = develop_methods(problem.model_copy(update={"tie_breaks": []}), result.seeds, capability)
    assert untied["outcome"] == "tied" and len(untied["selection"]["tied"]) == 2
    decided = develop_methods(problem, result.seeds, capability)
    winner = next(item for item in decided["candidates"] if item["candidate_id"] == decided["selection"]["candidate_id"])
    assert decided["outcome"] == "candidate_selected" and winner["origin"] == "caller_seed"
    assert any("program_size" in text for text in decided["selection"]["basis"])


def _search_only() -> ComparisonSeeding:
    return ComparisonSeeding(ScriptedComparisonGenerator((greedy_minimax,)))


def test_failed_candidates_keep_counterexamples_and_are_repaired_within_budget() -> None:
    broken = _seq(*_oet(4)["steps"][:-1])
    record, _ = _develop({"family": "sort", "size": 4}, caller=[_caller(broken)], seeding=_search_only())
    caller = _by_origin(record, "caller_seed")[0]
    evaluation = record["evaluations"][caller["candidate_id"]]
    assert record["decisions"][caller["candidate_id"]]["outcome"] == "refuted"
    assert [check["status"] for check in evaluation["checks"][:2]] == ["failed", "failed"]
    assert evaluation["failures"] and {item["found_by"] for item in evaluation["artifacts"]["counterexamples"]} == {"exhaustive_execution", "order_entailment"}
    repair = next(item for item in record["candidates"] if item["parent_id"] == caller["candidate_id"])
    diagnosis = next(item for item in record["diagnoses"] if item["candidate_id"] == caller["candidate_id"])
    assert repair["origin"] == "revision" and repair["diagnosis_id"] == diagnosis["diagnosis_id"] and "Counterexample" in diagnosis["evidence"][0]
    assert record["decisions"][repair["candidate_id"]]["outcome"] == "supported_within_scope"

    frozen, _ = _develop(
        {"family": "sort", "size": 4}, caller=[_caller(broken)], budget=MethodBudget(max_candidates=10, max_revisions=0, max_depth=2), seeding=_search_only()
    )
    assert not any(item["origin"] == "revision" for item in frozen["candidates"])
    assert any("revision budget of 0 is spent" in text for text in frozen["notes"])

    duplicate, _ = _develop({"family": "sort", "size": 4}, caller=[_caller(broken)])
    repaired = next(item for item in duplicate["candidates"] if item["origin"] == "revision")
    network = next(item for item in duplicate["candidates"] if (item.get("source") or {}).get("reference", "").endswith(":odd_even_transposition"))
    assert repaired["status"] == "duplicate" and repaired["duplicate_of"] == network["candidate_id"]


def test_a_candidate_wrong_only_on_equal_keys_is_refuted_by_both_checks() -> None:
    def branch(i: int, j: int, then: dict[str, Any], otherwise: dict[str, Any]) -> dict[str, Any]:
        return {"op": "if_le", "i": i, "j": j, "then": then, "else": otherwise}

    def to_front(k: int) -> dict[str, Any]:
        order = [0, 1, 2]
        order[0], order[k] = order[k], order[0]
        return {"op": "permute", "order": order}

                                                                                                                     
    trap = branch(0, 1, branch(1, 0, _seq(), branch(0, 2, _seq(), to_front(2))), branch(1, 2, to_front(1), to_front(2)))
    record, _ = _develop({"family": "select", "size": 3, "rank": 0}, caller=[_caller(trap)], seeding=_search_only())
    caller = _by_origin(record, "caller_seed")[0]
    checks = record["evaluations"][caller["candidate_id"]]["checks"]
    assert record["decisions"][caller["candidate_id"]]["outcome"] == "refuted"
    assert [check["status"] for check in checks[:2]] == ["failed", "failed"]
    witness = record["evaluations"][caller["candidate_id"]]["artifacts"]["counterexamples"][0]
    assert len(set(witness["input"])) < 3


def test_redundant_comparisons_are_removed_and_the_rewrite_can_win() -> None:
    padded = _seq(_swap(0, 1), _swap(2, 3), _swap(0, 2), _swap(1, 3), _swap(0, 3))
    record, _ = _develop({"family": "min_max", "size": 4}, caller=[_caller(padded)], seeding=_search_only())
    caller = _by_origin(record, "caller_seed")[0]
    assert record["decisions"][caller["candidate_id"]]["outcome"] == "supported_within_scope"
    diagnosis = next(item for item in record["diagnoses"] if item["candidate_id"] == caller["candidate_id"])
    assert "same result on every feasible path" in diagnosis["evidence"][0]
    revision = next(item for item in record["candidates"] if item["parent_id"] == caller["candidate_id"])
    assert revision["payload"]["program"]["steps"] == padded["steps"][:4]
    assert record["evaluations"][revision["candidate_id"]]["measures"]["worst_case_comparisons"] == 4.0
    assert record["selection"]["candidate_id"] == revision["candidate_id"]


def test_registered_methods_are_baselines_only_and_budgets_are_enforced() -> None:
    record, _ = _develop(
        {"family": "sort", "size": 4, "max_comparisons": 5},
        caller=[{"payload": {"registered": "merge_sort"}, "rationale": "Renamed baseline."}, _caller(_oet(4))],
    )
    registered, oversized = _by_origin(record, "caller_seed")
    assert registered["status"] == "duplicate" or "only be declared as one" in " ".join(registered["issues"])
    assert oversized["status"] == "invalid" and "budget is 5" in oversized["issues"][0]


def test_a_count_disagreement_blocks_the_candidate_instead_of_ranking_it(monkeypatch: pytest.MonkeyPatch) -> None:
    real = comparison_candidates.prove

    def understated(program: dict[str, Any], task: AlgorithmTask) -> dict[str, Any]:
        return {**real(program, task), "worst_case": 1}

    monkeypatch.setattr(comparison_candidates, "prove", understated)
    record, _ = _develop({"family": "sort", "size": 5})
    for item in _by_origin(record, "generated_seed"):
        decision = record["decisions"][item["candidate_id"]]
        assert decision["outcome"] == "blocked" and "audit_rejected" in decision["checks"][2]["abstention_reasons"]
    assert record["outcome"] == "no_candidate_met_criteria"


def test_a_claim_to_beat_a_published_optimum_is_rejected_as_a_measurement_fault(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(comparison_candidates, "known_optimum", lambda task: {"value": 9, "source": "a deliberately wrong table"})
    record, _ = _develop({"family": "sort", "size": 5})
    winner = next(item for item in _by_origin(record, "generated_seed") if record["evaluations"][item["candidate_id"]]["measures"]["worst_case_comparisons"] == 7.0)
    assert record["decisions"][winner["candidate_id"]]["outcome"] == "blocked"


class _Offline(ComparisonProgramCapability):
    def observations(self, problem: ProblemSpecification) -> Any:
        raise CapabilityUnavailable("enumeration disabled")


def test_a_blocked_run_evaluates_nothing() -> None:
    problem, result = _problem({"family": "sort", "size": 4})
    record = develop_methods(problem, result.seeds, _Offline())
    assert record["outcome"] == "blocked" and record["evaluations"] == {}
    assert all(item["status"] == "blocked" for item in record["candidates"])


@pytest.mark.parametrize(
    "task",
    [{"family": "select", "size": 5, "rank": 0}, {"family": "min_max", "size": 5}, {"family": "merge", "size": 5, "split": 1}, {"family": "select", "size": 5, "rank": 2}],
)
def test_every_family_runs_through_the_same_engine(task: dict[str, Any]) -> None:
    record, result = _develop(task)
    assert verify_record(record) == [] and result.generation["accepted"] >= 2
    generated = _by_origin(record, "generated_seed")
    assert generated and all(record["decisions"][item["candidate_id"]]["outcome"] == "supported_within_scope" for item in generated)
    assert record["outcome"] in ("candidate_selected", "no_candidate_met_criteria", "tied")


                                                                                        


def test_no_check_is_presented_as_independent_of_the_generator() -> None:
    record, _ = _develop({"family": "sort", "size": 4})
    decision = next(iter(record["decisions"].values()))
    assert {entry["independence"] for entry in decision["ledger"]["entries"]} == {"partially_independent"}
    assert all(item["independent_support"] is False for item in record["decisions"].values())
    assert record["experiment_executed"] is False and record["established"] is False and record["validated"] is False


def test_the_domain_executes_no_code_and_the_engine_names_no_comparison_construct() -> None:
    for name in ("comparison_programs", "comparison_generator", "comparison_candidates", "comparison_seeding"):
        text = (_SRC / "science" / f"{name}.py").read_text(encoding="utf-8")
        for forbidden in ("eval(", "exec(", "compile(", "subprocess", "import os", "__import__", "importlib"):
            assert forbidden not in text, (name, forbidden)
    for module in ("method_development", "method_stage", "research_intake"):
        text = (_SRC / "agents" / f"{module}.py").read_text(encoding="utf-8")
        for construct in ("cmp_swap", "if_le", "comparison_program", "order_type"):
            assert construct not in text, (module, construct)
    assert "generate" not in inspect.getsource(develop_methods)
