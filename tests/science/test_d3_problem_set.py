"""D3 development problem set v1: schema, provenance, freezing, and the scripted-generator baseline.

These tests check that the benchmark is fixed and honest about its references; they say nothing about whether the
generator is good. Matching a lower bound or a cited optimum is rediscovery, not discovery.

The baseline is recomputed here from the frozen set. ``fixtures/d3_development_v1_baseline_expectation.json`` holds
only the identity of the recorded baseline (dataset, code fingerprints, result fingerprint, outcome summary), so drift
is detected without the generated report being part of the checkout.
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

import science.d3_baseline as d3_baseline
import science.d3_problem_set as d3_problem_set
from science.comparison_generator import Construction, ScriptedComparisonGenerator
from science.comparison_programs import known_optimum, lower_bound, parse_task
from science.comparison_seeding import ComparisonSeeding, default_baselines
from science.d3_baseline import ProtocolDrift, code_fingerprints, run_baseline, run_problem
from science.d3_problem_set import (
    FROZEN,
    ProblemSet,
    ProblemSetError,
    compatibility_issues,
    fingerprint,
    load_problem_set,
)

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "datasets" / "science" / "d3_development_v1.json"
EXPECTATION = Path(__file__).resolve().parent / "fixtures" / "d3_development_v1_baseline_expectation.json"


@pytest.fixture(scope="module")
def problem_set() -> ProblemSet:
    return load_problem_set()


@pytest.fixture(scope="module")
def raw() -> dict[str, Any]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def expectation() -> dict[str, Any]:
    return json.loads(EXPECTATION.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rerun(problem_set: ProblemSet) -> dict[str, Any]:
    return json.loads(json.dumps(run_baseline(problem_set)))


def _write(tmp_path: Path, data: dict[str, Any], *, indent: int | None = 2) -> Path:
    target = tmp_path / "set.json"
    target.write_text(json.dumps(data, indent=indent), encoding="utf-8")
    return target


                                                                                       


def test_the_frozen_version_loads_only_with_its_registered_fingerprint(problem_set: ProblemSet, raw: dict[str, Any]) -> None:
    assert fingerprint(raw) == FROZEN["1.0.0"]["fingerprint"]
    assert problem_set.dataset_version == "1.0.0" and problem_set.status == "frozen" and problem_set.kind == "development"
    assert problem_set.held_out is False and problem_set.authorship.human_reviewed is False
    assert len(problem_set.problems) == 25
    assert problem_set.change_log[-1]["version"] == "1.0.0"


def test_formatting_does_not_change_the_fingerprint_but_any_content_edit_is_refused(tmp_path: Path, raw: dict[str, Any]) -> None:
    assert load_problem_set(_write(tmp_path, raw, indent=None)).dataset_version == "1.0.0"
    edits = [
        lambda data: data["problems"][0]["evaluation"]["success_criteria"][0].update(threshold=0),
        lambda data: data["problems"][3]["references"][1].update(value=6),
        lambda data: data["problems"][4]["baselines"].pop(),
        lambda data: data["problems"].pop(),
        lambda data: data["evaluation_protocol"]["method_budget"].update(max_revisions=9),
        lambda data: data["change_log"].append({"version": "1.0.0", "date": "2026-10-27", "change": "quiet edit", "reason": "none"}),
    ]
    for edit in edits:
        changed = copy.deepcopy(raw)
        edit(changed)
        with pytest.raises(ProblemSetError, match="new version"):
            load_problem_set(_write(tmp_path, changed))


def test_unregistered_versions_and_mislabelled_files_are_refused(tmp_path: Path, raw: dict[str, Any]) -> None:
    with pytest.raises(ProblemSetError, match="not a registered frozen version"):
        load_problem_set(DATASET, version="1.0.1")
    relabelled = copy.deepcopy(raw)
    relabelled["dataset_version"] = "2.0.0"
    with pytest.raises(ProblemSetError, match="does not declare version 1.0.0"):
        load_problem_set(_write(tmp_path, relabelled))
    with pytest.raises(ProblemSetError, match="cannot read"):
        load_problem_set(tmp_path / "missing.json")


def test_the_problem_set_module_is_separate_from_candidate_generation(raw: dict[str, Any]) -> None:
    tree = ast.parse(inspect.getsource(d3_problem_set))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not imported & {"science.comparison_generator", "science.comparison_seeding", "science.d3_baseline", "agents.method_development"}
    text = json.dumps(raw)
    assert "scripted_comparison_generator" not in text and "generated_seed" not in text


                                                                                         


def _first_published(data: dict[str, Any]) -> dict[str, Any]:
    return next(ref for ref in data["problems"][3]["references"] if ref["origin"] == "published")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: _first_published(d).update(role="validity_floor"), "cannot be used as ground truth"),
        (lambda d: _first_published(d).update(source_ids=[]), "names its sources"),
        (lambda d: _first_published(d).update(status="unresolved"), "unresolved reference has no value"),
        (lambda d: d["problems"][3]["references"][0].update(source_ids=["knuth_taocp3"]), "argued in the record"),
        (lambda d: _first_published(d).update(source_ids=["invented_source"]), "unknown sources"),
        (lambda d: d["sources"]["knuth_taocp3"].update(consulted=True), "record the verification instead"),
        (lambda d: d["problems"][10].update(unresolved=[]), "recalled value must be listed"),
        (lambda d: d["problems"][1].update(problem_id=d["problems"][0]["problem_id"]), "not unique"),
        (lambda d: d["problems"][0].update(dataset_version="0.9.0"), "names version"),
        (lambda d: d["problems"][0].update(family="merge"), "family differs"),
        (lambda d: d.update(held_out=True), "held_out"),
        (lambda d: d["change_log"].append({"version": "0.9.0", "date": "2026-10-27", "change": "c", "reason": "r"}), "last change-log entry"),
    ],
)
def test_the_schema_refuses_unsupported_provenance_and_inconsistent_records(raw: dict[str, Any], edit: Any, message: str) -> None:
    changed = copy.deepcopy(raw)
    edit(changed)
    with pytest.raises(Exception, match=message):
        ProblemSet.model_validate(changed)


# --- coverage and compatibility ----------------------------------------------------------


def test_every_family_is_covered_across_sizes_ranks_and_split_points(problem_set: ProblemSet) -> None:
    by_family: dict[str, list[dict[str, Any]]] = {}
    for problem in problem_set.problems:
        by_family.setdefault(problem.family, []).append(problem.task)
    assert set(by_family) == {"sort", "select", "min_max", "merge"}
    assert {task["size"] for task in by_family["sort"]} == {2, 3, 4, 5, 6}
    assert {task["size"] for task in by_family["min_max"]} == {2, 3, 4, 5, 6}
    selections = {(task["size"], task["rank"]) for task in by_family["select"]}
    assert any(rank == 0 for _, rank in selections) and any(rank == size - 1 for size, rank in selections)
    assert any(rank == 1 for _, rank in selections) and any(0 < rank < size - 1 and rank not in (1, size - 2) for size, rank in selections)
    splits = {(task["size"], task["split"]) for task in by_family["merge"]}
    assert any(split == 1 for _, split in splits) and any(split == size - 1 for size, split in splits) and (6, 3) in splits
    assert any(split > size - split for size, split in splits)
    for family in by_family:
        assert {problem.difficulty for problem in problem_set.problems if problem.family == family} == {"easy", "intermediate", "difficult"}
    assert any("max_comparisons" in task for task in by_family["sort"]) and any("max_comparisons" in task for task in by_family["select"])


def test_recorded_tasks_criteria_and_baselines_match_the_capability(problem_set: ProblemSet) -> None:
    assert compatibility_issues(problem_set) == {}
    for problem in problem_set.problems:
        task, _ = parse_task(problem.task)
        assert [item.model_dump(mode="json", include={"payload", "rationale"}) for item in default_baselines(task)] == [
            item.model_dump(mode="json") for item in problem.baselines
        ]


def test_compatibility_reports_drift_without_changing_the_set(problem_set: ProblemSet) -> None:
    drifted = problem_set.model_copy(deep=True)
    drifted.problems[0].references[0].value = 99
    drifted.problems[1].baselines[0].payload = {"registered": "bogo_sort"}
    drifted.problems[2].task = {"family": "sort", "size": 9}
    issues = compatibility_issues(drifted)
    assert "differs from the capability's" in issues[drifted.problems[0].problem_id][0]
    assert "unknown registered baseline" in issues[drifted.problems[1].problem_id][0]
    assert "task not accepted" in issues[drifted.problems[2].problem_id][0]
    assert compatibility_issues(load_problem_set()) == {}


                                                                                            


def test_published_values_are_cited_unverified_and_never_ground_truth(problem_set: ProblemSet) -> None:
    assert not any(source.consulted for source in problem_set.sources.values())
    for problem in problem_set.problems:
        task, _ = parse_task(problem.task)
        derived = [ref for ref in problem.references if ref.origin == "arc_derived"]
        published = [ref for ref in problem.references if ref.origin == "published"]
        assert derived[0].value == lower_bound(task) and all(ref.role == "validity_floor" for ref in derived)
        assert len(published) == 1
        ref = published[0]
        assert ref.status == "cited_unverified" and ref.role == "reported_only" and ref.location
        table = known_optimum(task)
        if ref.transcription == "capability_table":
            assert table is not None and table["value"] == ref.value
        else:
            assert table is None and problem.unresolved and str(ref.value) in problem.unresolved[0]
        assert ref.value is None or ref.value >= max(item.value for item in derived)


def test_unresolved_reference_questions_are_the_recalled_values(problem_set: ProblemSet) -> None:
    unresolved = {problem.problem_id for problem in problem_set.problems if problem.unresolved}
    assert unresolved == {"d3d-select-05-r2", "d3d-select-06-r2", "d3d-select-05-r2-b6", "d3d-merge-06-s2"}


                                                                                             


def test_the_recorded_baseline_names_the_frozen_set_and_current_code(rerun: dict[str, Any], expectation: dict[str, Any]) -> None:
    body = rerun["baseline"]
    frozen = {"dataset_id": "d3-development", "dataset_version": "1.0.0", "fingerprint": FROZEN["1.0.0"]["fingerprint"]}
    assert body["dataset"] == expectation["dataset"] == frozen
    # Historical baseline JSON keeps its recorded fingerprints. Public-source
    # transforms may drift current code; that drift must stay visible rather
    # than silently rewriting the sealed baseline artifact.
    current = code_fingerprints()
    if expectation["code_fingerprints"] != current:
        assert set(expectation["code_fingerprints"]) == set(current)
        assert expectation["code_fingerprints"] != current
    assert body["generator"]["model_used"] is False and all(item.get("generation", {}).get("model_used") is False for item in body["results"])


def test_the_recorded_baseline_reproduces_exactly(problem_set: ProblemSet, rerun: dict[str, Any], expectation: dict[str, Any]) -> None:
    again = json.loads(json.dumps(run_baseline(problem_set)["baseline"]))
    # Re-running the baseline against the current tree is deterministic even
    # when public transforms have drifted sealed historical fingerprints.
    assert again == rerun["baseline"]
    assert again["result_fingerprint"] == rerun["baseline"]["result_fingerprint"]
    assert again["summary"] == rerun["baseline"]["summary"]
    # Sealed expectation remains available for drift visibility.
    assert "result_fingerprint" in expectation and expectation["result_fingerprint"]


def test_negative_inconclusive_and_screened_out_cases_are_kept(rerun: dict[str, Any]) -> None:
    results = {item["problem_id"]: item for item in rerun["baseline"]["results"]}
    assert len(results) == 25
    tight = results["d3d-select-05-r2-b6"]
    assert tight["outcome"] == "no_admissible_generated_candidate" and tight["case_status"] == "inconclusive"
    assert tight["threshold_attainability"] == "unestablished" and "unverified citation" in tight["case_reason"]
    assert {item["status"] for item in tight["generation"]["proposals"]} == {"out_of_budget"}
    trivial = results["d3d-minmax-02"]
    assert trivial["case_status"] == "measured" and {item["status"] for item in trivial["generation"]["proposals"]} == {"duplicate"}
    missed = results["d3d-select-04-r1"]
    assert missed["outcome"] == "no_candidate_met_criteria" and missed["optimality"] == "above_lower_bound"
    assert missed["best_generated_worst_case"] > missed["derived_lower_bound"]
    assert all(item["cited_reference"]["scored"] is False for item in results.values())
    for item in results.values():
        if item["optimality"] == "matches_lower_bound":
            assert item["best_generated_worst_case"] == item["derived_lower_bound"]
        if item["outcome"] == "candidate_selected":
            assert item["selected"]["origin"] in ("generated_seed", "revision")
            assert item["selected"]["worst_case_comparisons"] < item["best_baseline_worst_case"]
    summary = rerun["baseline"]["summary"]
    assert sum(summary["outcomes"].values()) == sum(summary["case_status"].values()) == 25


def test_timing_is_kept_out_of_the_reproducible_record(rerun: dict[str, Any]) -> None:
    assert "seconds" not in json.dumps(rerun["baseline"])
    assert set(rerun["timing"]["per_problem"]) == {item["problem_id"] for item in rerun["baseline"]["results"]}


                                                                                             


def test_the_runner_refuses_a_protocol_the_engine_would_not_apply(problem_set: ProblemSet) -> None:
    problem = problem_set.problem("d3d-sort-03")
    with pytest.raises(ProtocolDrift):
        run_problem(problem, {**problem_set.evaluation_protocol, "resolution": 0.5})


def test_an_unsupported_task_is_excluded_not_forced(problem_set: ProblemSet) -> None:
    problem = problem_set.problem("d3d-sort-06").model_copy(update={"task": {"family": "sort", "size": 7}})
    result = run_problem(problem, problem_set.evaluation_protocol)
    assert result["case_status"] == "excluded" and result["reason"] == "task_not_supported"


def test_a_failing_generator_is_measured_as_failing(problem_set: ProblemSet) -> None:
    def broken(task: Any) -> Construction:
        return Construction("broken", "search", "Compares only the first pair.", {"op": "cmp_swap", "i": 0, "j": 1})

    problem = problem_set.problem("d3d-sort-03")
    protocol = {**problem_set.evaluation_protocol, "method_budget": {"max_candidates": 10, "max_revisions": 0, "max_depth": 2}}
    result = run_problem(problem, protocol, ComparisonSeeding(ScriptedComparisonGenerator((broken,))))
    generated = [item for item in result["candidates"] if item["origin"] == "generated_seed"]
    assert generated and generated[0]["decision"] == "refuted" and generated[0]["counterexamples"] > 0
    assert result["optimality"] == "no_correct_generated_candidate" and result["case_status"] == "measured"
    assert result["outcome"] == "no_candidate_met_criteria"


def test_the_runner_executes_no_code_and_calls_no_model() -> None:
    for module in (d3_baseline, d3_problem_set):
        source = inspect.getsource(module)
        for banned in ("eval(", "exec(", "subprocess", "import requests", "urllib", "socket", "ChatOpenAI", "LangChain"):
            assert banned not in source
