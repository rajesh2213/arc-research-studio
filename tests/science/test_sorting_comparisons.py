"""D2.1: element-comparison counts of insertion sort and merge sort through specification, evaluation, graph, and persistence.

These are software-contract tests and algorithm-analysis checks. They are not
empirical evidence: no runtime is measured and no dataset is used. The fixture
passage below is test text, not a retrieved source.

Expected counts were worked by hand for the input 0..n-1 with the first m
positions reversed.

    insertion sort  m = 0: n - 1.  m >= 1: m(m-1)/2 (prefix elements each move to
                    the front) + (n - m) (one stopping comparison each after it).
                    Shifts are the m(m-1)/2 inversions.
    merge sort      sorted input:   M(n) = M(n//2) + M(n - n//2) + n//2,  M(1) = 0
                    reversed input: R(n) = R(n//2) + R(n - n//2) + (n - n//2), R(1) = 0
                    so M(2) = 1, M(4) = 4, M(5) = 5, M(8) = 12, M(16) = 32 and
                    R(3) = 3, R(5) = 7, R(8) = 12, R(16) = 32.

n = 16, m = 10, worked merge by merge: the left half 9..2 is reversed (R(8) = 12);
the right half 1, 0, 10..15 costs 1 + 1 + 2 for [1, 0, 10, 11], 4 for 12..15, and
4 to merge them (12); the final merge compares 0, 1, then 2..9 against 10 and
leaves 10..15 uncompared (16 - 6 = 10). Total 34. The same steps give 32 at
m = 8 and 36 at m = 12. These values have not been reviewed by a person.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

import science.registry as registry
from agents.research_graph import build_research_graph
from agents.research_schemas import (
    CritiqueWeakness,
    GapEvidence,
    Hypothesis,
    HypothesisVariables,
    PhysicsComputationPlan,
    ResearchCritique,
    ResearchGap,
    ResearchPlan,
    ResearchTaskPlan,
    SynthesisResult,
)
from agents.research_task_planner import partial_task_plan
from persistence.manifest import build_run_manifest, request_fingerprint
from persistence.repository import ResearchRunRepository
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService, _with_operation
from persistence.sqlite import isolated_sqlite_factory
from science.evaluation import evaluate_experiment
from science.experiment_specification import generate_experiment_specification
from science.independent_validation import (
    audit_evaluation_record,
    audit_sorting_record,
    canonical_fingerprint,
    hand_insertion_comparisons,
    hand_inversions,
    hand_merge_comparisons,
)
from science.operation_contract import CONTRACTS_BY_OPERATION
from science.physics_workflow import algorithm_catalog, physics_catalog, run_physics_stage
from science.sorting_comparisons import SortingResult, count_sorting_comparisons, insertion_sort_counts, merge_sort_counts
from test_constant_jerk_integration import _state
from tests.agents.test_research_graph import FakeStructuredModel, RecordingExecutor
from tests.tools.test_langchain_tools import FakeGraphRepository
from tests.tools.test_retrieve_evidence import FakeRetrievalFacade, _hit
from tools.executor import ToolDependencies, ToolExecutor

_OPERATION = "count_sorting_comparisons"
_RUN = "run-d2100001"
_REFERENCE = "sorting_chunk_001"
_QUESTION = "How does reversing a prefix of a sorted input change the comparisons insertion sort and merge sort make?"
_UNITS = {"input_size": "1", "reversed_prefix": "1", "run_length": "1", "key_repeat": "1"}
_METRICS = ["insertion_sort_comparisons", "merge_sort_comparisons"]


def _counts(n: int, m: int) -> dict[str, int]:
    result = count_sorting_comparisons({"request_id": "sim-d2100001", "input_size": n, "reversed_prefix": m})
    assert result.status == "completed", result.errors
    return result.counts.model_dump(exclude={"unit"})


                                                                                           


@pytest.mark.parametrize(
    ("n", "m", "insertion", "shifts", "merge"),
    [
        (1, 0, 0, 0, 0),
        (1, 1, 0, 0, 0),
        (2, 0, 1, 0, 1),
        (2, 2, 1, 1, 1),
        (5, 0, 4, 0, 5),
        (5, 5, 10, 10, 7),
        (3, 3, 3, 3, 3),
        (8, 0, 7, 0, 12),
        (8, 8, 28, 28, 12),
        (16, 0, 15, 0, 32),
        (16, 8, 36, 28, 32),
        (16, 10, 51, 45, 34),
        (16, 12, 70, 66, 36),
        (16, 16, 120, 120, 32),
    ],
)
def test_counts_match_hand_derived_values(n: int, m: int, insertion: int, shifts: int, merge: int) -> None:
    assert _counts(n, m) == {
        "insertion_sort_comparisons": insertion,
        "insertion_sort_shifts": shifts,
        "merge_sort_comparisons": merge,
    }


def test_independent_recount_agrees_with_the_closed_form_on_every_small_case() -> None:
    for n in range(1, 25):
        for m in range(n + 1):
            values = [m - 1 - i if i < m else i for i in range(n)]
            closed = n - 1 if m == 0 else m * (m - 1) // 2 + n - m
            assert hand_insertion_comparisons(values) == closed
            assert hand_inversions(values) == m * (m - 1) // 2
            assert _counts(n, m)["merge_sort_comparisons"] == hand_merge_comparisons(values)


def test_instrumented_sorts_return_the_sorted_input_and_count_small_lists_by_hand() -> None:
                                                                                                                   
    assert insertion_sort_counts([2, 0, 1]) == ([0, 1, 2], 3, 2)
                                                                                                        
    assert merge_sort_counts([2, 0, 1]) == ([0, 1, 2], 3)


def test_record_audit_matches_and_does_not_call_the_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    record = count_sorting_comparisons({"request_id": "sim-d2100001", "input_size": 16, "reversed_prefix": 10})
    dumped = record.model_dump(mode="json")
    monkeypatch.setattr("science.sorting_comparisons.insertion_sort_counts", lambda values: pytest.fail("called"))
    monkeypatch.setattr("science.sorting_comparisons.merge_sort_counts", lambda values: pytest.fail("called"))
    assert audit_sorting_record(dumped) == {"status": "matched", "code": None, "observed_error": 0.0}


def _tamper(path: tuple[str, ...], value: Any) -> dict[str, Any]:
    record = count_sorting_comparisons({"request_id": "sim-d2100001", "input_size": 16, "reversed_prefix": 10})
    dumped = copy.deepcopy(record.model_dump(mode="json"))
    target = dumped
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return dumped


@pytest.mark.parametrize(
    ("path", "value", "status", "code"),
    [
        (("counts", "insertion_sort_comparisons"), 52, "rejected", "reference_mismatch"),
        (("counts", "insertion_sort_shifts"), 44, "rejected", "reference_mismatch"),
        (("counts", "merge_sort_comparisons"), 32, "rejected", "reference_mismatch"),
        (("counts", "merge_sort_comparisons"), 34.0, "rejected", "missing_metric"),
        (("inputs", "reversed_prefix", "value"), 9.0, "rejected", "reference_mismatch"),
        (("inputs", "reversed_prefix", "value"), 17.0, "unverifiable", "missing_inputs"),
        (("inputs", "input_size", "value"), 16.5, "unverifiable", "missing_inputs"),
        (("inputs", "input_size", "unit"), "items", "unverifiable", "missing_inputs"),
        (("provenance", "executes_generated_code"), True, "rejected", "inconsistent_metadata"),
        (("provenance", "simulator_version"), "d2.0", "rejected", "unsupported"),
        (("measures_runtime",), True, "rejected", "overstated"),
        (("hypothesis_confirmation",), True, "rejected", "overstated"),
        (("experiment_execution_budget",), 1, "rejected", "limit_exceeded"),
        (("assumptions",), [], "rejected", "inconsistent_metadata"),
    ],
)
def test_record_audit_rejects_tampered_records(path: tuple[str, ...], value: Any, status: str, code: str) -> None:
    decision = audit_sorting_record(_tamper(path, value))
    assert (decision["status"], decision["code"]) == (status, code)


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"input_size": 0, "reversed_prefix": 0}, "invalid_size"),
        ({"input_size": 513, "reversed_prefix": 0}, "limit_exceeded"),
        ({"input_size": 16, "reversed_prefix": 17}, "invalid_prefix"),
        ({"input_size": 16, "reversed_prefix": -1}, "invalid_prefix"),
        ({"input_size": 16.0, "reversed_prefix": 0}, "malformed"),
        ({"input_size": True, "reversed_prefix": 0}, "malformed"),
        ({"input_size": 16, "reversed_prefix": 0, "seed": 7}, "unsupported_model"),
        ({"input_size": 16, "reversed_prefix": 0, "algorithm": "quicksort"}, "unsupported_model"),
        ({"input_size": 16, "reversed_prefix": 0, "values": [3, 1, 2]}, "unsupported_model"),
        ({"input_size": 16, "reversed_prefix": 0, "code": "sorted(x)"}, "unsupported_model"),
        ({"input_size": 16, "reversed_prefix": 0, "input_family": "random"}, "unsupported_model"),
        ({"input_size": 16, "reversed_prefix": 0, "count_unit": "s"}, "unknown_unit"),
        ({"input_size": 16, "reversed_prefix": 0, "absolute_tolerance": 1e-8}, "unsupported_parameter"),
    ],
)
def test_invalid_or_unsupported_operation_requests_are_refused_without_counts(fields: dict[str, Any], code: str) -> None:
    result = count_sorting_comparisons({"request_id": "sim-d2100001", **fields})
    assert result.status == "failed" and result.executed is False and result.counts is None
    assert [error["code"] for error in result.errors] == [code]


                                                                                               


def _hypothesis(reference: str = "lora_2021_chunk_001", **change: Any) -> Hypothesis:
    fields: dict[str, Any] = {
        "hypothesis": "Reversing a longer prefix of a sorted input raises insertion-sort comparisons much more than merge-sort comparisons.",
        "motivation": "Insertion-sort cost depends on input order; merge-sort splits are fixed.",
        "proposed_method": _OPERATION,
        "variables": HypothesisVariables(
            independent=["reversed_prefix"],
            dependent=list(_METRICS),
            controlled=["input_size", "run_length", "key_repeat"],
        ),
        "assumptions": ["Comparisons stand in for cost."],
        "predictions": ["Insertion-sort comparisons grow faster with the reversed prefix than merge-sort comparisons."],
        "failure_conditions": ["Merge-sort comparisons grow as fast as insertion-sort comparisons."],
        "evidence_references": [reference],
    }
    fields.update(change)
    return Hypothesis(**fields)


def _settings(**values: Any) -> list[dict[str, Any]]:
                                                                                                               
                                     
    planned: dict[str, Any] = {"input_size": 16, "reversed_prefix": 10, "run_length": 512, "key_repeat": 1}
    planned.update(values)
    return [{"name": name, "value": value, "unit": _UNITS[name]} for name, value in planned.items()]


def _generate(settings: list[dict[str, Any]] | None = None):
    return generate_experiment_specification(
        {
            "state": _state(_hypothesis()),
            "request": {
                "specification_id": "spec-d2100001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "sorting_comparisons",
                "template_version": "3",
                "planned_settings": settings if settings is not None else _settings(),
                "trials": 1,
            },
        }
    )


def _spec(**values: Any):
    result = _generate(_settings(**values))
    assert result.lifecycle == "validated", result.errors
    return result.specification


def _sweep(parameter: str, lower: float, upper: float, samples: int = 3) -> dict[str, Any]:
    return {"parameter": parameter, "lower": lower, "upper": upper, "samples": samples, "unit": "1"}


def _evaluate(spec=None, **overrides: Any):
    chosen = spec or _spec()
    request = {
        "evaluation_id": "eval-d2100001",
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


def test_specification_uses_the_sorting_template_with_its_own_limits() -> None:
    spec = _spec()
    assert spec.operation == _OPERATION and spec.operation_version == "d2.1"
    assert {item.name: (item.value, item.unit) for item in spec.planned_settings} == {
        "input_size": (16.0, "1"),
        "reversed_prefix": (10.0, "1"),
        "run_length": (512.0, "1"),
        "key_repeat": (1.0, "1"),
    }
    assert {item.name: item.value for item in spec.baseline} == {
        "input_size": 16.0, "reversed_prefix": 0.0, "run_length": 512.0, "key_repeat": 1.0
    }
    limits = spec.resource_limits.model_dump(mode="json")
    assert limits == {
        "max_input_size": 512,
        "max_trials": 1,
        "max_absolute_tolerance": 1e-6,
        "max_relative_tolerance": 1e-6,
        "experiment_execution_budget": 0,
    }
    assert spec.executed is False and spec.trials == 1


def test_physics_specification_dumps_keep_only_their_own_resource_caps() -> None:
    from test_projectile_integration import _spec as projectile_spec

    limits = projectile_spec().resource_limits.model_dump(mode="json")
    assert "max_input_size" not in limits and {"max_sample_count", "max_duration_seconds", "max_abs_state"} <= set(limits)


@pytest.mark.parametrize(
    ("settings", "code"),
    [
        (_settings(reversed_prefix=17), "invalid_range"),
        (_settings(input_size=600, reversed_prefix=0), "invalid_range"),
        (_settings(input_size=0, reversed_prefix=0), "invalid_range"),
        (_settings(input_size=16.5), "invalid_range"),
        (_settings(input_size=16.0), "invalid_range"),
        ([{"name": "input_size", "value": 16, "unit": "items"}, *_settings()[1:]], "invalid_unit"),
        (_settings()[:1], "invalid_range"),
        ([*_settings(), {"name": "seed", "value": 1, "unit": "1"}], "invalid_range"),
    ],
)
def test_invalid_specifications_are_rejected_before_anything_runs(settings: list[dict[str, Any]], code: str) -> None:
    result = _generate(settings)
    assert result.lifecycle == "rejected" and result.executed is False
    assert result.specification is None or result.specification.lifecycle == "rejected"
    assert any(item["code"] == code for item in result.errors), result.errors


def test_baseline_comparison_is_against_the_sorted_input_of_the_same_size() -> None:
    result = _evaluate()
    assert result.status == "completed", result.errors
    rows = {row.metric: row for row in result.comparisons}
    assert (rows["insertion_sort_comparisons"].baseline_value, rows["insertion_sort_comparisons"].candidate_value) == (15, 51)
    assert (rows["merge_sort_comparisons"].baseline_value, rows["merge_sort_comparisons"].candidate_value) == (32, 34)
    assert rows["insertion_sort_comparisons"].absolute_difference == 36
    assert rows["insertion_sort_comparisons"].relative_difference == pytest.approx(36 / 15)
    assert rows["merge_sort_comparisons"].relative_difference == pytest.approx(2 / 32)
    assert all(row.unit == "1" for row in result.comparisons)
    assert result.comparison_basis["changed_parameters"] == ["reversed_prefix"]
    assert result.comparison_basis["fixed"] == [
        {"name": "input_size", "value": 16.0, "unit": "1"},
        {"name": "key_repeat", "value": 1.0, "unit": "1"},
        {"name": "run_length", "value": 512.0, "unit": "1"},
    ]
    assert result.provenance["engine"] == "c4/sorting-comparisons" and "physical_validity" not in result.provenance
    assert result.numerical_error["max_absolute_error"] == 0.0
    assert all(run["operation"] == _OPERATION for run in result.runs)
    assert result.baseline_is_ground_truth is False and result.hypothesis_established is False
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


def test_sensitivity_and_interval_report_exact_counts_without_runtime_claims() -> None:
    result = _evaluate(sensitivity=_sweep("reversed_prefix", 0, 16), uncertainty=_sweep("reversed_prefix", 8, 12))
    assert result.status == "completed", result.errors
    points = result.sensitivity["samples"]
    assert [(p["input"], p["insertion_sort_comparisons"], p["merge_sort_comparisons"]) for p in points] == [
        (0.0, 15, 32),
        (8.0, 36, 32),
        (16.0, 120, 32),
    ]
    slopes = {row["output"]: row["finite_difference"] for row in result.sensitivity["estimates"]}
    assert slopes == {"insertion_sort_comparisons": pytest.approx(105 / 16), "merge_sort_comparisons": 0.0}
    assert result.sensitivity["measures_runtime"] is False and result.sensitivity["global_sensitivity"] is False
    interval = result.uncertainty
    assert interval["status"] == "observed_range" and interval["distribution"] is None
    assert interval["observed"]["insertion_sort_comparisons"]["minimum"] == 36
    assert interval["observed"]["insertion_sort_comparisons"]["maximum"] == 70
    assert interval["observed"]["merge_sort_comparisons"]["minimum"] == 32
    assert interval["observed"]["merge_sort_comparisons"]["maximum"] == 36
    assert interval["real_world_prediction"] is False and interval["measures_runtime"] is False
    assert audit_evaluation_record(result.model_dump(mode="json"))["status"] == "matched"


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"metrics": ["final_position"]}, "invalid_metric"),
        ({"simulator_version": "d1.3"}, "unknown_operation"),
        ({"template_id": "projectile_motion"}, "unknown_template"),
        ({"specification_fingerprint": "0" * 64}, "fingerprint_mismatch"),
        ({"sensitivity": _sweep("reversed_prefix", 0, 5)}, "invalid_range"),
        ({"sensitivity": _sweep("input_size", 4, 16)}, "outside_model_envelope"),
        ({"uncertainty": _sweep("input_size", 16, 600)}, "invalid_range"),
        ({"sensitivity": _sweep("reversed_prefix", 0, 16, 6)}, "limit_exceeded"),
        ({"sensitivity": {**_sweep("reversed_prefix", 0, 16), "unit": "s"}}, "invalid_unit"),
    ],
)
def test_mismatched_or_out_of_bounds_evaluations_are_rejected_without_runs(overrides: dict[str, Any], code: str) -> None:
    result = _evaluate(**overrides)
    assert result.status == "rejected" and result.executed is False and result.runs == []
    assert result.errors[0]["code"] == code


def test_corrupted_operation_output_fails_the_independent_recount(monkeypatch: pytest.MonkeyPatch) -> None:
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        dumped = original(name, request).model_dump(mode="json")
        dumped["counts"]["merge_sort_comparisons"] += 1
        return SortingResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    result = _evaluate()
    assert result.status == "failed" and result.failure_stage == "reference_check"
    assert result.errors[0]["code"] == "reference_mismatch"


def test_evaluation_audit_rejects_tampered_or_relabelled_records() -> None:
    record = _evaluate(sensitivity=_sweep("reversed_prefix", 0, 16)).model_dump(mode="json")
    run = copy.deepcopy(record)
    run["runs"][1]["insertion_sort_comparisons"] += 1
    assert audit_evaluation_record(run)["code"] == "reference_mismatch"
    row = copy.deepcopy(record)
    row["comparisons"][0]["candidate_value"] += 1
    row["comparisons"][0]["absolute_difference"] += 1
    assert audit_evaluation_record(row)["status"] == "rejected"
    point = copy.deepcopy(record)
    point["sensitivity"]["samples"][1]["merge_sort_comparisons"] = 31
    assert audit_evaluation_record(point)["code"] == "inconsistent_metric"
    runtime = copy.deepcopy(record)
    runtime["sensitivity"]["measures_runtime"] = True
    assert audit_evaluation_record(runtime)["code"] == "overstated"
    relabelled = copy.deepcopy(record)
    relabelled["provenance"]["engine"] = "c4/projectile-motion"
    assert audit_evaluation_record(relabelled)["status"] == "rejected"
    moved = copy.deepcopy(record)
    moved["runs"][1]["configuration"]["reversed_prefix"] = 20.0
    assert audit_evaluation_record(moved)["code"] == "inconsistent_metadata"


                                                                              


def _repository() -> ResearchRunRepository:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": "Sorting?", "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    return repository


def _payload(request_id: str = "sim-d2100001", **change: int) -> dict[str, Any]:
    inputs = {"input_size": 16, "reversed_prefix": 10, **change}
    return _with_operation(count_sorting_comparisons({"request_id": request_id, **inputs}).model_dump(mode="json"))


def test_result_and_evaluation_round_trip_through_sqlite_and_reproduce() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    request = {"request_id": "sim-d2100001", "input_size": 16, "reversed_prefix": 10}
    outcome = service.execute_registered(_RUN, _OPERATION, request)
    assert outcome["result"]["operation"] == _OPERATION
    spec = _spec()
    evaluation = _evaluate(spec).model_dump(mode="json")
    service.repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(_RUN, evaluation, task_id="step-experiment")
    artifacts = service.repository.list_artifacts(_RUN)
    [row] = artifacts["computations"]
    assert row["simulator_version"] == "d2.1" and row["payload"] == outcome["result"]
    assert row["payload"]["result_id"] == "sortres-d2100001"
    assert audit_sorting_record(row["payload"])["status"] == "matched"
    assert artifacts["evaluations"][0]["payload"] == evaluation
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Sorting?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )
    body = manifest["manifest"]
    assert request_fingerprint(row["payload"]) in body["request_fingerprints"]
    assert body["incomplete_request_results"] == []
    assert {"name": _OPERATION, "version": "d2.1", "invoked": True} in body["registered_operations"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )
    rerun = service.compare_registered_rerun(_RUN, _OPERATION, request, row["payload"])
    assert rerun["status"] == "outputs_match"


def test_request_fingerprint_covers_every_input_and_ignores_the_request_id() -> None:
    base = request_fingerprint(_payload())
    assert request_fingerprint(_payload("sim-d2100002")) == base
    changes = [{"input_size": 17}, {"reversed_prefix": 9}]
    fingerprints = {request_fingerprint(_payload(**change)) for change in changes}
    assert len(fingerprints) == len(changes) and base not in fingerprints
    refused = _with_operation(count_sorting_comparisons({"request_id": "sim-d2100004", "seed": 1}).model_dump(mode="json"))
    assert request_fingerprint(refused) is None


                                                                                 


_PLAN = ResearchPlan(
    subquestions=["How do input order and algorithm change comparison counts?"],
    search_queries=["insertion sort comparisons"],
    required_evidence=["insertion sort comparisons order"],
)
_SYNTHESIS = SynthesisResult(
    methods=["Comparison counting"],
    agreements=["Insertion-sort comparisons depend on the order of the input"],
    contradictions=[],
    limitations=["The fixture passage reports no measured runtimes."],
    evidence_references=[_REFERENCE],
)


def _executor() -> RecordingExecutor:
    hit = _hit(
        chunk_id=_REFERENCE,
        paper_id="sorting_notes",
        paper_title="Sorting test fixture",
        text="Test fixture passage: insertion sort comparisons depend on the order of the input.",
    )
    return RecordingExecutor(
        inner=ToolExecutor(
            ToolDependencies(retrieval_facade=FakeRetrievalFacade([hit]), graph_repository=FakeGraphRepository())
        )
    )


def _graph_service() -> ResearchPersistenceService:
    factory, label = isolated_sqlite_factory("sqlite://")
    return ResearchPersistenceService(ResearchRunRepository(factory, backend_label=label), enabled=True)


def _computation_plan(**change: Any) -> PhysicsComputationPlan:
    fields: dict[str, Any] = {
        "operation": _OPERATION,
        "planned_settings": _settings(),
        "sensitivity": _sweep("reversed_prefix", 0, 16),
        "uncertainty": None,
        "unsupported_reason": None,
    }
    fields.update(change)
    return PhysicsComputationPlan(**fields)


def _outputs(hypothesis: Hypothesis | None = None, *plans: Any) -> list[Any]:
    return [
        _PLAN,
        _SYNTHESIS,
        ResearchGap(
            gap="The fixture passage gives no counts for a structured input.",
            evidence=[
                GapEvidence(
                    paper_id=_REFERENCE,
                    finding="The passage says order matters.",
                    how_it_supports_gap="It gives no counts.",
                )
            ],
            why_unsolved="No worked count is available.",
        ),
        hypothesis or _hypothesis(_REFERENCE),
        ResearchCritique(
            weaknesses=[
                CritiqueWeakness(
                    issue="Comparison counts are treated as cost without a runtime check.",
                    severity="potential",
                    why_it_matters="Memory traffic and constant factors also set runtime.",
                )
            ],
            counterexamples=[],
            missing_baselines=[],
            proposed_tests=[],
        ),
        partial_task_plan(_QUESTION, _REFERENCE),
        *plans,
    ]


def _run(
    monkeypatch: pytest.MonkeyPatch,
    outputs: list[Any],
    *,
    algorithm_computation: bool = True,
    physics_computation: bool = False,
    persistence: Any = None,
    run_id: str | None = None,
) -> tuple[dict[str, Any], FakeStructuredModel]:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    from tests.agents.execution_authorization import execution_grant

    model = FakeStructuredModel(outputs)
    from science.physics_workflow import graph_computation_kwargs

    graph = build_research_graph(
        model,
        _executor(),
        evidence_judgement=False,
        persistence=persistence,
        run_id=run_id,
        **graph_computation_kwargs(physics=physics_computation, algorithm=algorithm_computation),
        **execution_grant(_QUESTION, run_id, "computation", "method_development"),
    )
    return graph.invoke({"question": _QUESTION}), model


def test_catalogs_split_the_registered_operations_by_domain() -> None:
    assert [row["operation"] for row in algorithm_catalog()] == [_OPERATION, "count_heap_sort_comparisons"]
    assert _OPERATION not in {row["operation"] for row in physics_catalog()}
    assert CONTRACTS_BY_OPERATION[_OPERATION].domain == "computer_science"
    row = algorithm_catalog()[0]
    assert [(item["name"], item["integer"]) for item in row["parameters"]] == [
        ("input_size", True),
        ("reversed_prefix", True),
        ("run_length", True),
        ("key_repeat", True),
    ]


def test_sorting_question_is_specified_computed_audited_evaluated_and_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model = _run(monkeypatch, _outputs(None, _computation_plan()))

    assert result["error"] is None and result["status"] == "completed"
    assert model.schemas[-2:] == [ResearchTaskPlan, PhysicsComputationPlan]
    assert model.inputs[3]["algorithm_operations"] == algorithm_catalog()
    assert "physics_operations" not in model.inputs[3] and "physics_operations" not in model.inputs[-1]
    assert model.inputs[-1]["algorithm_operations"] == algorithm_catalog()

    stage = result["physics"]
    assert stage["status"] == "evaluated" and stage["errors"] == []
    assert stage["operation"] == _OPERATION and stage["engine"] == "d2.1/sorting-comparisons"
    assert stage["computation_request"] == {
        "request_id": stage["computation_request"]["request_id"],
        "input_size": 16,
        "reversed_prefix": 10,
        "run_length": 512,
        "key_repeat": 1,
    }
    assert stage["audit"] == {"status": "matched", "code": None, "observed_error": 0.0}
    assert stage["experiment_executed"] is False and stage["experiment_execution_budget"] == 0

    spec = result["specification_result"]["specification"]
    assert spec["lifecycle"] == "awaiting_approval" and spec["approval"]["status"] == "pending"
    assert spec["operation"] == _OPERATION and spec["executed"] is False

    counts = result["computation_result"]["counts"]
    assert counts == {"insertion_sort_comparisons": 51, "insertion_sort_shifts": 45, "merge_sort_comparisons": 34, "unit": "1"}
    assert result["computation_result"]["measures_runtime"] is False

    evaluation = result["evaluation_result"]
    assert evaluation["status"] == "completed"
    rows = {row["metric"]: (row["baseline_value"], row["candidate_value"]) for row in evaluation["comparisons"]}
    assert rows == {"insertion_sort_comparisons": (15, 51), "merge_sort_comparisons": (32, 34)}
    assert audit_evaluation_record(evaluation, expected_request_fingerprint=evaluation["request_fingerprint"])["status"] == (
        "matched"
    )

    findings = {item["kind"]: item["statement"] for item in result["critique"]["computation_findings"]}
    assert findings["mathematical_check"].startswith(f"{_OPERATION} matched the independent recount audit")
    assert "No benchmark, runtime measurement, or dataset was used." in findings["empirical_status"]
    assert "reversed_prefix 0.0 -> 10.0 1" in findings["comparison"] and "input_size = 16.0 1" in findings["comparison"]

    report = result["research_report"]
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)
    assert report["kind"] == "algorithm_research_report"
    assert report["evidence_classes"] == {
        "mathematical_correctness": "operation matched the independent recount audit",
        "model_assumptions": "stated, not tested",
        "empirical_evidence": "none",
        "derived_conclusions": "per-size bounds and attaining constructions from stated derivations, witnesses independently recounted",
        "cross_algorithm": "exact counts of each registered sorting operation on the identical input, each record independently audited",
    }
    assert report["results"]["computation"]["counts"] == counts
    assert any(text.startswith("Model assumption: Comparison counts are not wall-clock time") for text in report["limitations"])
    assert any("predict runtime on real hardware" in text for text in report["unresolved_questions"])
    assert report["hypothesis_established"] is False and "remains proposed" in report["conclusion"]


def test_same_inputs_reproduce_the_report_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    first, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    second, _ = _run(monkeypatch, _outputs(None, _computation_plan()))
    assert first["research_report"]["report_fingerprint"] == second["research_report"]["report_fingerprint"]
    third, _ = _run(monkeypatch, _outputs(None, _computation_plan(planned_settings=_settings(reversed_prefix=12))))
    assert third["research_report"]["report_fingerprint"] != first["research_report"]["report_fingerprint"]


def test_question_outside_the_model_is_declined_with_the_stated_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    declined = PhysicsComputationPlan(operation=None, unsupported_reason="The question asks for wall-clock runtime.")
    result, _ = _run(monkeypatch, _outputs(None, declined))
    assert result["physics"]["status"] == "unsupported" and result["physics"]["computation_executed"] is False
    assert result["physics"]["errors"] == [{"code": "unsupported_question", "message": "The question asks for wall-clock runtime."}]
    assert "computation_result" not in result


def test_hypothesis_naming_an_unregistered_algorithm_is_unsupported_without_a_plan_call(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model = _run(monkeypatch, _outputs(_hypothesis(_REFERENCE, proposed_method="count_quicksort_comparisons")))
    assert PhysicsComputationPlan not in model.schemas
    assert result["physics"]["status"] == "unsupported"
    assert [error["code"] for error in result["physics"]["errors"]] == ["unknown_operation"]


@pytest.mark.parametrize(
    ("settings", "codes"),
    [
        (_settings(reversed_prefix=20), {"invalid_range"}),
        (_settings(input_size=1000, reversed_prefix=0), {"invalid_range"}),
        (_settings(input_size=16.0), {"invalid_range"}),
    ],
)
def test_invalid_planned_inputs_are_rejected_and_nothing_is_persisted(
    monkeypatch: pytest.MonkeyPatch, settings: list[dict[str, Any]], codes: set[str]
) -> None:
    service = _graph_service()
    plan = _computation_plan(planned_settings=settings, sensitivity=None)
    result, _ = _run(monkeypatch, _outputs(None, plan), persistence=service, run_id=_RUN)
    assert result["physics"]["status"] == "rejected" and result["physics"]["computation_executed"] is False
    assert {error["code"] for error in result["physics"]["errors"]} == codes
    artifacts = service.repository.list_artifacts(_RUN)
    assert artifacts["specifications"] == [] and artifacts["computations"] == [] and artifacts["evaluations"] == []


def test_persisted_sorting_run_stores_linked_artifacts_and_reproduces(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _graph_service()
    result, _ = _run(monkeypatch, _outputs(None, _computation_plan()), persistence=service, run_id=_RUN)
    assert result["error"] is None and result["lifecycle"] == "completed"
    artifacts = service.repository.list_artifacts(_RUN)
    [spec_row] = artifacts["specifications"]
    rows = {row["operation"]: row for row in artifacts["computations"]}
    assert sorted(rows) == ["count_heap_sort_comparisons", _OPERATION]
    computation_row = rows[_OPERATION]
    [evaluation_row] = artifacts["evaluations"]
    assert computation_row["payload"] == result["computation_result"]
    assert evaluation_row["payload"]["specification_id"] == spec_row["specification_id"]
    manifest = service.repository.get_manifest(_RUN)
    assert {"name": _OPERATION, "version": "d2.1", "invoked": True} in manifest["manifest"]["registered_operations"]
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )
    rerun = service.compare_evaluation_rerun(
        _RUN, result["physics"]["evaluation_request"], spec_row["payload"], evaluation_row["payload"]
    )
    assert rerun["status"] == "outputs_match" and rerun["execution_reproduced"] is True
    computation_rerun = service.compare_registered_rerun(
        _RUN, _OPERATION, result["physics"]["computation_request"], computation_row["payload"]
    )
    assert computation_rerun["status"] == "outputs_match"


# ---------------------------------------------------------------- default-off compatibility


def test_algorithm_stage_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model = _run(monkeypatch, _outputs(), algorithm_computation=False)
    assert result["error"] is None and result["status"] == "completed"
    assert PhysicsComputationPlan not in model.schemas
    assert "algorithm_operations" not in model.inputs[3] and "physics_operations" not in model.inputs[3]
    for key in ("physics", "specification_result", "computation_result", "evaluation_result", "research_report"):
        assert key not in result


def test_physics_flag_alone_does_not_enable_the_sorting_operation(monkeypatch: pytest.MonkeyPatch) -> None:
    result, model = _run(monkeypatch, _outputs(), algorithm_computation=False, physics_computation=True)
    assert PhysicsComputationPlan not in model.schemas
    assert "algorithm_operations" not in model.inputs[3]
    assert [row["operation"] for row in model.inputs[3]["physics_operations"]] == [
        row["operation"] for row in physics_catalog()
    ]
    assert result["physics"]["status"] == "unsupported"
    assert [error["code"] for error in result["physics"]["errors"]] == ["unknown_operation"]
    assert "computation_result" not in result


def test_workflow_default_domains_refuse_the_sorting_operation() -> None:
    state = _state(_hypothesis())
    plan = _computation_plan().model_dump(mode="json")
    assert run_physics_stage(state, plan)["physics"]["status"] == "unsupported"
    from tests.agents.execution_authorization import stage_authorization

    enabled = run_physics_stage(
        state,
        plan,
        domains=frozenset({"computer_science"}),
        **stage_authorization(state["question"]),
    )
    assert enabled["physics"]["status"] == "evaluated", enabled["physics"]["errors"]
