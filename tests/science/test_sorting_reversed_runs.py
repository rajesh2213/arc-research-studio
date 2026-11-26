"""D2.2: the reversed-runs input family and per-size comparison bounds, end to end.

These are software-contract tests and algorithm-analysis checks. They establish
that the code computes and audits what it states; they are not empirical
evidence. No runtime is measured and no dataset or benchmark is used.

Family (n, m, r): 0..n-1 ascending, with positions 0..m-1 cut into consecutive
runs of r positions (the last run keeps the remainder) and each run reversed.
r >= m is the D2.1 reversed prefix; r = 1 or m = 0 is the sorted input.

Insertion sort, worked by hand: an element moves left only past larger elements
of its own run, so shifts I = q*r(r-1)/2 + t(t-1)/2 for m = q*r + t. Every
element after the first makes one comparison more than its shifts unless it
reaches the front, which only the elements of the first run past its first do
(L = min(r, m) - 1). Comparisons = I + n - 1 - L.

    n=8 m=8: r=1 -> 7/0, r=2 -> 10/4, r=3 -> 12/7, r=5 -> 16/13, r=8 -> 28/28.
    n=16 m=16 r=4 -> 36/24.

Merge sort, worked merge by merge on the same split tree as D2.1:
    n=8 m=8 r=2: [1,0,3,2 | 5,4,7,6]: four pairs 1 each, two 4-merges 2 each, final 4 -> 12.
    n=8 m=8 r=3: [2,1,0,5,4,3,7,6] -> 15.  r=5: [4,3,2,1,0,7,6,5] -> 14.
    n=16 m=16 r=4 -> 32.

Per-size bounds over all inputs of n distinct values: insertion [n-1, n(n-1)/2];
merge L(n) = L(n//2) + L(n-n//2) + n//2 and U(n) = U(n//2) + U(n-n//2) + n-1,
L(1) = U(1) = 0, so n=8 gives [12, 17]. These hand values have not been reviewed
by a person.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from agents.research_schemas import Hypothesis, HypothesisVariables
from persistence.manifest import build_run_manifest, request_fingerprint
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService, _with_operation
from science.evaluation import evaluate_experiment
from science.experiment_specification import generate_experiment_specification
from science.independent_validation import (
    audit_comparison_bounds,
    audit_evaluation_record,
    audit_sorting_record,
    canonical_fingerprint,
    hand_comparison_bounds,
    hand_insertion_comparisons,
    hand_inversions,
    hand_merge_comparisons,
    hand_reversed_runs,
)
from science.sorting_comparisons import (
    MODEL_ASSUMPTIONS,
    RUNS_ASSUMPTIONS,
    comparison_bounds,
    count_sorting_comparisons,
    reversed_runs_input,
)
from test_constant_jerk_integration import _state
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


def _record(n: int, m: int, r: int | None = None, request_id: str = "sim-d2200001") -> dict[str, Any]:
    request: dict[str, Any] = {"request_id": request_id, "input_size": n, "reversed_prefix": m}
    if r is not None:
        request["run_length"] = r
    result = count_sorting_comparisons(request)
    assert result.status == "completed", result.errors
    return result.model_dump(mode="json")


def _counts(n: int, m: int, r: int | None = None) -> dict[str, int]:
    counts = _record(n, m, r)["counts"]
    return {key: value for key, value in counts.items() if key != "unit"}


                                                                                        


@pytest.mark.parametrize(
    ("n", "m", "r", "insertion", "shifts", "merge"),
    [
        (8, 8, 1, 7, 0, 12),
        (8, 8, 2, 10, 4, 12),
        (8, 8, 3, 12, 7, 15),
        (8, 8, 5, 16, 13, 14),
        (8, 8, 8, 28, 28, 12),
        (8, 8, 512, 28, 28, 12),
        (8, 0, 3, 7, 0, 12),
        (1, 1, 1, 0, 0, 0),
        (16, 16, 4, 36, 24, 32),
    ],
)
def test_runs_counts_match_hand_derived_values(n: int, m: int, r: int, insertion: int, shifts: int, merge: int) -> None:
    assert _counts(n, m, r) == {
        "insertion_sort_comparisons": insertion,
        "insertion_sort_shifts": shifts,
        "merge_sort_comparisons": merge,
    }


def test_hand_input_construction_matches_small_cases_written_out() -> None:
    assert hand_reversed_runs(8, 8, 3) == [2, 1, 0, 5, 4, 3, 7, 6]
    assert hand_reversed_runs(8, 5, 2) == [1, 0, 3, 2, 4, 5, 6, 7]
    assert hand_reversed_runs(5, 0, 2) == [0, 1, 2, 3, 4]
    assert reversed_runs_input(8, 8, 3) == hand_reversed_runs(8, 8, 3)


def test_runs_closed_form_and_recount_agree_on_every_small_case() -> None:
    for n in range(1, 17):
        for m in range(n + 1):
            for r in range(1, n + 2):
                values = hand_reversed_runs(n, m, r)
                assert sorted(values) == list(range(n))
                q, t = divmod(m, r)
                inversions = q * r * (r - 1) // 2 + t * (t - 1) // 2
                front = min(r, m) - 1 if m else 0
                counts = _counts(n, m, r)
                assert hand_inversions(values) == inversions == counts["insertion_sort_shifts"]
                assert hand_insertion_comparisons(values) == inversions + n - 1 - front
                assert counts["insertion_sort_comparisons"] == inversions + n - 1 - front
                assert counts["merge_sort_comparisons"] == hand_merge_comparisons(values)


def test_one_run_equals_the_d21_family_and_old_records_are_unchanged() -> None:
    for n, m in [(1, 1), (8, 8), (16, 10), (16, 0)]:
        assert _counts(n, m, max(m, 1)) == _counts(n, m) == _counts(n, m, 512)
    old = _record(16, 10)
    assert sorted(old["inputs"]) == ["input_family", "input_size", "reversed_prefix"]
    assert old["inputs"]["input_family"] == "reversed_prefix" and old["assumptions"] == list(MODEL_ASSUMPTIONS)
    runs = _record(16, 10, 4)
    assert runs["inputs"]["input_family"] == "reversed_runs"
    assert runs["inputs"]["run_length"] == {"value": 4, "unit": "1"}
    assert runs["assumptions"] == list(RUNS_ASSUMPTIONS) and runs["assumptions"] != old["assumptions"]
    assert runs["provenance"]["simulator_version"] == old["provenance"]["simulator_version"] == "d2.1"
    assert runs["measures_runtime"] is False and runs["experiment_execution_budget"] == 0


def test_runs_record_audit_matches_without_calling_the_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    dumped = _record(16, 13, 4)
    monkeypatch.setattr("science.sorting_comparisons.insertion_sort_counts", lambda values: pytest.fail("called"))
    monkeypatch.setattr("science.sorting_comparisons.merge_sort_counts", lambda values: pytest.fail("called"))
    monkeypatch.setattr("science.sorting_comparisons.reversed_runs_input", lambda *args: pytest.fail("called"))
    assert audit_sorting_record(dumped) == {"status": "matched", "code": None, "observed_error": 0.0}


def _tampered(edit) -> dict[str, Any]:
    dumped = copy.deepcopy(_record(8, 8, 3))
    edit(dumped)
    return dumped


@pytest.mark.parametrize(
    ("edit", "status", "code"),
    [
        (lambda d: d["inputs"]["run_length"].update(value=4), "rejected", "reference_mismatch"),
        (lambda d: d["counts"].update(merge_sort_comparisons=12), "rejected", "reference_mismatch"),
        (lambda d: d["counts"].update(insertion_sort_shifts=28), "rejected", "reference_mismatch"),
        (lambda d: d["inputs"].pop("run_length"), "unverifiable", "missing_inputs"),
        (lambda d: d["inputs"].update(input_family="reversed_prefix"), "unverifiable", "missing_inputs"),
        (lambda d: d["inputs"]["run_length"].update(value=0), "unverifiable", "missing_inputs"),
        (lambda d: d["inputs"]["run_length"].update(value=513), "unverifiable", "missing_inputs"),
        (lambda d: d["inputs"]["run_length"].update(value=3.5), "unverifiable", "missing_inputs"),
        (lambda d: d["inputs"]["run_length"].update(unit="items"), "unverifiable", "missing_inputs"),
        (lambda d: d.update(assumptions=list(MODEL_ASSUMPTIONS)), "rejected", "inconsistent_metadata"),
        (lambda d: d.update(measures_runtime=True), "rejected", "overstated"),
    ],
)
def test_runs_record_audit_rejects_tampered_records(edit, status: str, code: str) -> None:
    decision = audit_sorting_record(_tampered(edit))
    assert (decision["status"], decision["code"]) == (status, code)


def test_old_family_record_relabelled_as_runs_is_not_verified() -> None:
    old = copy.deepcopy(_record(16, 10))
    old["inputs"]["input_family"] = "reversed_runs"
    assert audit_sorting_record(old)["code"] == "missing_inputs"
    old = copy.deepcopy(_record(16, 10))
    old["inputs"]["run_length"] = {"value": 512, "unit": "1"}
    assert audit_sorting_record(old)["code"] == "missing_inputs"


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"run_length": 0}, "invalid_run_length"),
        ({"run_length": -2}, "invalid_run_length"),
        ({"run_length": 513}, "limit_exceeded"),
        ({"run_length": 3.0}, "malformed"),
        ({"run_length": True}, "malformed"),
        ({"run_length": 3, "input_family": "reversed_prefix"}, "unsupported_model"),
        ({"input_family": "reversed_runs"}, "unsupported_model"),
        ({"run_length": 3, "input_family": "random_runs"}, "unsupported_model"),
        ({"run_length": 3, "algorithm": "timsort"}, "unsupported_model"),
    ],
)
def test_invalid_or_unsupported_runs_requests_are_refused_without_counts(fields: dict[str, Any], code: str) -> None:
    result = count_sorting_comparisons({"request_id": "sim-d2200001", "input_size": 16, "reversed_prefix": 10, **fields})
    assert result.status == "failed" and result.executed is False and result.counts is None
    assert [error["code"] for error in result.errors] == [code]


                                                                                  


@pytest.mark.parametrize(
    ("n", "insertion", "merge"),
    [(1, (0, 0), (0, 0)), (2, (1, 1), (1, 1)), (3, (2, 3), (2, 3)), (5, (4, 10), (5, 8)), (8, (7, 28), (12, 17)), (16, (15, 120), (32, 49))],
)
def test_bounds_match_hand_recurrence_values(n: int, insertion: tuple[int, int], merge: tuple[int, int]) -> None:
    expected = {
        "insertion_sort_comparisons": {"minimum": insertion[0], "maximum": insertion[1]},
        "merge_sort_comparisons": {"minimum": merge[0], "maximum": merge[1]},
    }
    assert comparison_bounds(n) == hand_comparison_bounds(n) == expected
    assert audit_comparison_bounds(n, expected)["status"] == "matched"


def test_bounds_are_audited_on_every_size_and_contain_every_computed_count() -> None:
    for n in range(1, 513):
        assert audit_comparison_bounds(n, comparison_bounds(n))["status"] == "matched"
    for n in range(1, 13):
        bounds = comparison_bounds(n)
        for m in range(n + 1):
            for r in range(1, n + 1):
                counts = _counts(n, m, r)
                for output in _METRICS:
                    assert bounds[output]["minimum"] <= counts[output] <= bounds[output]["maximum"]
    assert _counts(8, 0)["merge_sort_comparisons"] == comparison_bounds(8)["merge_sort_comparisons"]["minimum"]


@pytest.mark.parametrize("n", [0, 513, 8.5, True, "8"])
def test_bounds_audit_refuses_sizes_outside_the_model(n: Any) -> None:
    assert audit_comparison_bounds(n, {}) == {"status": "rejected", "code": "invalid_range", "observed_error": None}


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("merge_sort_comparisons", "maximum"), 18),
        (("merge_sort_comparisons", "minimum"), 11),
        (("insertion_sort_comparisons", "maximum"), 27),
        (("insertion_sort_comparisons", "minimum"), 7.0),
    ],
)
def test_bounds_audit_rejects_tampered_bounds(path: tuple[str, str], value: Any) -> None:
    reported = copy.deepcopy(comparison_bounds(8))
    reported[path[0]][path[1]] = value
    assert audit_comparison_bounds(8, reported)["code"] == "reference_mismatch"
    assert audit_comparison_bounds(8, {"merge_sort_comparisons": reported["merge_sort_comparisons"]})["code"] == (
        "reference_mismatch"
    )


def test_bounds_audit_rejects_a_wrong_recurrence_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    import science.independent_validation as validation

    def shifted(n: int) -> dict[str, dict[str, int]]:
        bounds = {"insertion_sort_comparisons": {"minimum": n - 1, "maximum": n * (n - 1) // 2}}
        upper = [0, 1]
        for size in range(2, n + 1):
            upper.append(upper[size // 2] + upper[size - size // 2] + size - 1)
        lower = [0, 1]
        for size in range(2, n + 1):
            lower.append(lower[size // 2] + lower[size - size // 2] + size // 2)
        bounds["merge_sort_comparisons"] = {"minimum": lower[n], "maximum": upper[n]}
        return bounds

    monkeypatch.setattr(validation, "hand_comparison_bounds", shifted)
    assert audit_comparison_bounds(8, shifted(8))["code"] == "reference_mismatch"


                                                                                                  


def _runs_hypothesis(reference: str = _REFERENCE) -> Hypothesis:
    return Hypothesis(
        hypothesis="Shorter reversed runs over the same prefix lower insertion-sort comparisons more than merge-sort comparisons.",
        motivation="Insertion sort only moves an element within its own reversed run.",
        proposed_method=_OPERATION,
        variables=HypothesisVariables(
            independent=["run_length"], dependent=list(_METRICS), controlled=["input_size", "reversed_prefix", "key_repeat"]
        ),
        assumptions=["Comparisons stand in for cost."],
        predictions=["Insertion-sort comparisons fall as the run length falls; merge-sort comparisons change little."],
        failure_conditions=["Merge-sort comparisons change as much as insertion-sort comparisons."],
        evidence_references=[reference],
    )


def _runs_spec(**values: Any):
    settings = {"input_size": 8, "reversed_prefix": 8, "run_length": 3, **values}
    result = generate_experiment_specification(
        {
            "state": _state(_runs_hypothesis("lora_2021_chunk_001")),
            "request": {
                "specification_id": "spec-d2200001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "sorting_comparisons",
                "template_version": "3",
                "planned_settings": _settings(**settings),
                "trials": 1,
            },
        }
    )
    return result


def _runs_evaluate(spec=None, **overrides: Any):
    chosen = spec or _runs_spec().specification
    request = {
        "evaluation_id": "eval-d2200001",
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


def test_runs_baseline_is_one_reversed_run_of_the_same_prefix_and_size() -> None:
    spec = _runs_spec().specification
    assert {item.name: item.value for item in spec.baseline} == {
        "input_size": 8.0, "reversed_prefix": 8.0, "run_length": 512.0, "key_repeat": 1.0
    }
    result = _runs_evaluate(spec)
    assert result.status == "completed", result.errors
    rows = {row.metric: (row.baseline_value, row.candidate_value) for row in result.comparisons}
    assert rows == {"insertion_sort_comparisons": (28, 12), "merge_sort_comparisons": (12, 15)}
    basis = result.comparison_basis
    assert basis["changed_parameters"] == ["run_length"]
    assert basis["differences"] == [{"parameter": "run_length", "unit": "1", "baseline": 512.0, "candidate": 3.0}]
    assert basis["fixed"] == [
        {"name": "input_size", "value": 8.0, "unit": "1"},
        {"name": "key_repeat", "value": 1.0, "unit": "1"},
        {"name": "reversed_prefix", "value": 8.0, "unit": "1"},
    ]
    assert result.baseline_is_ground_truth is False and result.hypothesis_established is False
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_run_length_sweep_reports_exact_counts_at_integer_points_only() -> None:
    result = _runs_evaluate(sensitivity=_sweep("run_length", 1, 9), uncertainty=_sweep("run_length", 2, 4))
    assert result.status == "completed", result.errors
    points = [(p["input"], p["insertion_sort_comparisons"], p["merge_sort_comparisons"]) for p in result.sensitivity["samples"]]
    assert points == [(1.0, 7, 12), (5.0, 16, 14), (9.0, 28, 12)]
    assert result.sensitivity["measures_runtime"] is False
                                                                                                               
    observed = result.uncertainty["observed"]
    assert (observed["insertion_sort_comparisons"]["minimum"], observed["insertion_sort_comparisons"]["maximum"]) == (10, 16)
    assert (observed["merge_sort_comparisons"]["minimum"], observed["merge_sort_comparisons"]["maximum"]) == (12, 15)
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"sensitivity": _sweep("run_length", 1, 8)}, "invalid_range"),
        ({"sensitivity": _sweep("run_length", 0, 8)}, "invalid_range"),
        ({"sensitivity": _sweep("run_length", 1, 600)}, "invalid_range"),
        ({"sensitivity": _sweep("run_length", 1, 9, 6)}, "limit_exceeded"),
    ],
)
def test_invalid_run_length_sweeps_are_rejected_without_runs(overrides: dict[str, Any], code: str) -> None:
    result = _runs_evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    assert result.errors[0]["code"] == code


@pytest.mark.parametrize(
    "baseline",
    [
        [("input_size", 16.0), ("reversed_prefix", 8.0), ("run_length", 512.0)],
        [("input_size", 8.0), ("reversed_prefix", 0.0), ("run_length", 512.0)],
        [("input_size", 8.0), ("reversed_prefix", 8.0), ("run_length", 1.0)],
    ],
)
def test_baselines_with_unequal_size_or_undeclared_structure_are_rejected(baseline: list[tuple[str, float]]) -> None:
    result = _runs_evaluate(baseline=[{"name": name, "value": value, "unit": "1"} for name, value in baseline])
    assert result.status == "rejected" and result.executed is False and result.runs == []


@pytest.mark.parametrize(
    ("values", "code"),
    [
        ({"run_length": 0}, "invalid_range"),
        ({"run_length": 513}, "invalid_range"),
        ({"run_length": 2.5}, "invalid_range"),
        ({"run_length": 3.0}, "invalid_range"),
    ],
)
def test_invalid_run_length_specifications_are_rejected(values: dict[str, Any], code: str) -> None:
    result = _runs_spec(**values)
    assert result.lifecycle == "rejected" and result.executed is False
    assert any(item["code"] == code for item in result.errors), result.errors


                                                                              


def test_runs_result_persists_reproduces_and_fingerprints_every_input() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    request = {"request_id": "sim-d2200001", "input_size": 8, "reversed_prefix": 8, "run_length": 3}
    outcome = service.execute_registered(_RUN, _OPERATION, request)
    artifacts = service.repository.list_artifacts(_RUN)
    [row] = artifacts["computations"]
    assert row["payload"] == outcome["result"] and audit_sorting_record(row["payload"])["status"] == "matched"
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Sorting?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )
    assert request_fingerprint(row["payload"]) in manifest["manifest"]["request_fingerprints"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )
    assert service.compare_registered_rerun(_RUN, _OPERATION, request, row["payload"])["status"] == "outputs_match"

    def fingerprint(**change: Any) -> str | None:
        inputs = {"input_size": 8, "reversed_prefix": 8, "run_length": 3, **change}
        return request_fingerprint(_with_operation(count_sorting_comparisons({"request_id": "sim-d2200002", **inputs}).model_dump(mode="json")))

    base = fingerprint()
    assert base == request_fingerprint(row["payload"])
    variants = {fingerprint(run_length=4), fingerprint(reversed_prefix=7), fingerprint(input_size=9)}
    old = request_fingerprint(_with_operation(count_sorting_comparisons({"request_id": "sim-d2200003", "input_size": 8, "reversed_prefix": 8}).model_dump(mode="json")))
    assert len(variants | {old}) == 4 and base not in variants | {old}


                                                                                 


def _runs_plan(run_length: int = 3):
    return _computation_plan(
        planned_settings=_settings(input_size=8, reversed_prefix=8, run_length=run_length),
        sensitivity=_sweep("run_length", 1, 9),
    )


def test_run_length_question_flows_to_an_audited_report_with_derived_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _graph_service()
    result, _ = _run(monkeypatch, _outputs(_runs_hypothesis(), _runs_plan()), persistence=service, run_id=_RUN)
    assert result["error"] is None and result["status"] == "completed"

    stage = result["physics"]
    assert stage["status"] == "evaluated" and stage["errors"] == []
    assert stage["computation_request"]["run_length"] == 3
    assert stage["audit"]["status"] == "matched"
    assert stage["experiment_executed"] is False and stage["experiment_execution_budget"] == 0
    spec = result["specification_result"]["specification"]
    assert spec["lifecycle"] == "awaiting_approval" and spec["approval"]["status"] == "pending" and spec["executed"] is False
    assert result["computation_result"]["inputs"]["input_family"] == "repeated_keys"
    assert result["computation_result"]["inputs"]["key_repeat"] == {"value": 1, "unit": "1"}

    evaluation = result["evaluation_result"]
    rows = {row["metric"]: (row["baseline_value"], row["candidate_value"]) for row in evaluation["comparisons"]}
    assert rows == {"insertion_sort_comparisons": (28, 12), "merge_sort_comparisons": (12, 15)}

    findings = {item["kind"]: item["statement"] for item in result["critique"]["computation_findings"]}
    assert "not a growth-rate or asymptotic claim" in findings["sensitivity"]
    assert "run_length 512.0 -> 3.0 1" in findings["comparison"]

    report = result["research_report"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    assert report["evidence_classes"]["empirical_evidence"] == "none"
    bounds = {row["output"]: row for row in report["derived_conclusions"] if row["kind"] == "per_size_bounds"}
    assert (bounds["insertion_sort_comparisons"]["minimum"], bounds["insertion_sort_comparisons"]["maximum"]) == (7, 28)
    assert (bounds["merge_sort_comparisons"]["minimum"], bounds["merge_sort_comparisons"]["maximum"]) == (12, 17)
    assert bounds["insertion_sort_comparisons"]["observed"] == 12 and bounds["merge_sort_comparisons"]["observed"] == 15
    for row in bounds.values():
        assert row["input_size"] == 8 and row["observed_within_bounds"] is True and row["independent_check"] == "matched"
        assert row["derivation"] and "at this n only" in row["scope"]
    [scope] = [row for row in report["derived_conclusions"] if row["kind"] == "scope"]
    assert "No growth rate is inferred" in scope["statement"]
    assert report["hypothesis_established"] is False

    artifacts = service.repository.list_artifacts(_RUN)
    assert len(artifacts["computations"]) == 2
    for computation_row in artifacts["computations"]:
        assert computation_row["payload"]["inputs"]["run_length"] == {"value": 3, "unit": "1"}
    manifest = service.repository.get_manifest(_RUN)
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )

    again, _ = _run(monkeypatch, _outputs(_runs_hypothesis(), _runs_plan()))
    assert again["research_report"]["report_fingerprint"] == report["report_fingerprint"]
    other, _ = _run(
        monkeypatch,
        _outputs(_runs_hypothesis(), _runs_plan(run_length=5)),
    )
    assert other["research_report"]["report_fingerprint"] != report["report_fingerprint"]
