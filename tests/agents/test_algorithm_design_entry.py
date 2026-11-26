"""D3/C6 through B6: an algorithm-design problem from intake, through the graph, to the report and checkpoint.

The model is scripted and retrieval is a fake facade; the generator is scripted. Nothing here is live-model
behaviour or a discovery.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

import agents.research_intake as research_intake
from agents.method_development import MethodBudget, reproduce
from agents.method_stage import GENERATED_STAGE_LIMITATION, MethodStageConfig, SeedingResult, StageInputs, verify_stage
from agents.decision_inputs import decision_evidence
from agents.research_checkpoint import CHECKPOINT_INCOMPATIBLE, checkpoint_fingerprint, create_checkpoint, decisions_from_checkpoint, validate_checkpoint
from agents.research_graph import build_research_graph
from agents.research_refinement import RefinementPolicy
from agents.research_intake import ResearchEntryPoint, ResearchProblem
from tests.agents.execution_authorization import execution_grant
from science.comparison_candidates import ComparisonProgramCapability
from science.comparison_seeding import ComparisonSeeding
from science.expression_candidates import ExpressionModelCapability
from science.expression_seeding import ExpressionSeeding
from agents.research_task_planner import partial_task_plan
from tests.agents.test_method_stage import _QUESTION, _REFERENCE, _hypothesis, _jerk_plan, _outputs
from tests.agents.test_research_graph import FakeStructuredModel
from tests.science.test_physics_research_workflow import _executor

_ALGORITHM_QUESTION = "Which comparison procedure sorts five keys with the fewest comparisons in the worst case?"
_SORT5 = {"family": "sort", "size": 5}


@pytest.fixture(autouse=True)
def _no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def _algorithms(**change: Any) -> MethodStageConfig:
    fields: dict[str, Any] = {"capability": ComparisonProgramCapability(), "seeding": ComparisonSeeding()}
    fields.update(change)
    return MethodStageConfig(**fields)


def _literature_outputs() -> list[Any]:
    outputs = _outputs(_hypothesis(), None)
    outputs[-1] = partial_task_plan(_ALGORITHM_QUESTION, _REFERENCE)
    return outputs


def _entry(outputs: list[Any], **change: Any) -> ResearchEntryPoint:
    fields: dict[str, Any] = {
        "adapter": FakeStructuredModel(outputs),
        "executor": _executor(),
        "computation_domains": frozenset({"physics"}),
        "method_capabilities": (MethodStageConfig(capability=ExpressionModelCapability(), seeding=ExpressionSeeding()), _algorithms()),
        "require_approval": False,
        "evidence_judgement": False,
    }
    fields.update(change)
    entry = ResearchEntryPoint(**fields)
    submit = entry.submit

    def bound(raw: ResearchProblem | dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        question = raw.get("question") if isinstance(raw, dict) else getattr(raw, "question", None)
        if not isinstance(question, str) or not question.strip():
            return submit(raw, **kwargs)
        run_id = kwargs.get("run_id")
        if run_id is None:
            run_id = "run-" + uuid.uuid4().hex[:16]
            kwargs["run_id"] = run_id
        grant = execution_grant(question, run_id, "computation", "method_development")
        entry.execution_authorizer = grant["execution_authorizer"]
        entry.authorization_journal = grant["authorization_journal"]
        entry.explicit_authorization = grant["explicit_authorization"]
        return submit(raw, **kwargs)

    entry.submit = bound  # type: ignore[method-assign]
    return entry


def _problem(**change: Any) -> dict[str, Any]:
    return {"question": _ALGORITHM_QUESTION, "domain": "computer_science", "method_task": dict(_SORT5), **change}


@pytest.fixture
def no_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no investigation should start")

    monkeypatch.setattr(research_intake, "build_research_graph", never)


@pytest.fixture
def no_comparison_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(self: Any, inputs: StageInputs) -> SeedingResult:
        raise AssertionError("an unrelated problem reached the comparison-program adapter")

    monkeypatch.setattr(ComparisonSeeding, "seed", never)


                                                                                    


def test_an_algorithm_task_is_routed_generated_checked_and_reported() -> None:
    result = _entry(_literature_outputs()).submit(_problem(), source="test-suite")
    assert result["status"] == "investigated" and result["run"]["lifecycle"] == "completed"
    assert [item["name"] for item in result["routing"]["selected"]] == ["literature_review", "method_development:computer_science:comparison_program"]
    method = result["findings"]["method_development"]
    assert method["outcome"] == "candidate_selected"
    assert method["generated"] == {"generator": "scripted_comparison_generator", "accepted": 3, "rejected": 2}
    stage = result["artifacts"]["method_development"]
    assert verify_stage(stage) == [] and stage["limitations"][0] == GENERATED_STAGE_LIMITATION
    record = stage["record"]
    selected = next(item for item in record["candidates"] if item["candidate_id"] == record["selection"]["candidate_id"])
    assert selected["origin"] == "generated_seed" and record["evaluations"][selected["candidate_id"]]["measures"]["worst_case_comparisons"] == 7.0
    assert "hypothesis-1" in {item["source"] for item in stage["seeding"]["unconverted"]}
    assert reproduce(record, ComparisonProgramCapability())["reproduced"] is True

    report_lines = result["artifacts"]["decision_report"]["lines"]
    for fragment in (
        "Generator scripted_comparison_generator (model used: no):",
        "greedy_balanced (search) duplicate",
        "pruned_odd_even_transposition (transformation, from odd_even_transposition) duplicate",
        "Reviewer exhaustive_execution: partially_independent.",
        "Framing baselines: capability default (proposed, not declared).",
    ):
        assert any(fragment in line for line in report_lines), fragment
    assert any("Generated candidates: 3 accepted, 2 rejected" in line for line in result["lines"])
    assert any("scripted generator" in text for text in result["non_claims"])
    assert result["findings"]["hypotheses"][0]["outcome"] != "supported_within_scope"
    assert result["experiment_executed"] is False and result["established"] is False


def test_declared_baselines_and_criteria_replace_the_capability_defaults() -> None:
    raw = _problem(
        baselines=[{"payload": {"registered": "merge_sort"}, "rationale": "Only the registered merge sort."}],
        success_criteria=[{"measure": "worst_case_comparisons", "comparator": "<=", "threshold": 7}],
    )
    result = _entry(_literature_outputs()).submit(raw)
    stage = result["artifacts"]["method_development"]
    problem = stage["record"]["problem"]
    assert [item["payload"] for item in problem["baselines"]] == [{"registered": "merge_sort"}]
    assert problem["success_criteria"] == raw["success_criteria"] and stage["declared_framing"] == ["baselines", "success_criteria"]
    sources = result["artifacts"]["decision_report"]["method_development"]["framing_source"]
    assert sources["baselines"] == "declared by the problem's author" and sources["primary"].startswith("capability default")
    assert result["findings"]["method_development"]["outcome"] == "candidate_selected"


def test_the_entry_point_preserves_the_graph_outputs() -> None:
    via_entry = _entry(_literature_outputs()).submit(_problem(), run_id="run-d3entry0001")
    direct = build_research_graph(
        FakeStructuredModel(_literature_outputs()),
        _executor(),
        evidence_judgement=False,
        method_development=_algorithms(),
        run_id="run-d3entry0001",
        **execution_grant(_ALGORITHM_QUESTION, "run-d3entry0001", "computation", "method_development"),
    ).invoke({"question": _ALGORITHM_QUESTION, "method_seeds": [], "method_preferences": {"task": dict(_SORT5)}})
    for key in ("research_report", "decision_records", "decision_report", "method_development", "hypotheses", "synthesis"):
        assert via_entry["artifacts"][key] == direct.get(key), key
    assert direct["method_development"]["record"]["outcome"] == "candidate_selected"


def test_a_checkpoint_of_the_generated_run_verifies_rebuilds_and_reproduces() -> None:
                                                                                                       
    adapter = FakeStructuredModel(_literature_outputs())
    state = build_research_graph(
        adapter,
        _executor(),
        evidence_judgement=False,
        method_development=_algorithms(),
        run_id="run-d3entry0002",
        **execution_grant(_ALGORITHM_QUESTION, "run-d3entry0002", "computation", "method_development"),
    ).invoke(
        {"question": _ALGORITHM_QUESTION, "method_seeds": [], "method_preferences": {"task": dict(_SORT5)}}
    )
    snapshot = {**state, "decision_evidence": decision_evidence(state, model_identity="LangChainModelAdapter", judge_enabled=False)}
    checkpoint = create_checkpoint(snapshot, policy=RefinementPolicy(), stage="finish", lifecycle="completed", run_id="run-d3entry0002")
    stage = state["method_development"]
    loaded = validate_checkpoint(checkpoint.model_dump(mode="json"))
    assert loaded.decision_evidence["method_development"] == stage
    rebuilt = decisions_from_checkpoint(loaded)
    assert rebuilt["decision_report"]["method_development"] == state["decision_report"]["method_development"]
    assert reproduce(loaded.decision_evidence["method_development"]["record"], ComparisonProgramCapability())["reproduced"] is True

    payload = checkpoint.model_dump(mode="json")
    generated = next(item for item in payload["decision_evidence"]["method_development"]["record"]["candidates"] if item["origin"] == "generated_seed")
    generated["payload"]["program"] = {"op": "seq", "steps": []}
    payload["fingerprint"] = checkpoint_fingerprint(payload)
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        validate_checkpoint(payload)


                                                                                       


@pytest.mark.usefixtures("no_comparison_adapter")
def test_without_a_task_the_algorithm_capability_is_not_used() -> None:
    plain = _entry(_literature_outputs()).submit({"question": _ALGORITHM_QUESTION, "domain": "computer_science"})
    assert plain["status"] == "investigated" and [item["activity"] for item in plain["routing"]["selected"]] == ["literature"]
    assert any("needs a typed task" in text for text in plain["routing"]["notes"])
    assert plain["artifacts"]["method_development"] is None


def test_an_explicit_request_without_a_task_abstains(no_graph: None) -> None:
    result = _entry([]).submit({"question": _ALGORITHM_QUESTION, "domain": "computer_science", "investigation": ["method_development"]})
    assert result["status"] == "needs_information"
    [abstention] = result["routing"]["abstentions"]
    assert abstention["reason"] == "task_required" and "will not derive one from the question text" in abstention["message"]


@pytest.mark.parametrize(
    ("task", "field", "code"),
    [
        ({"family": "select", "size": 5}, "method_task", "value_error"),
        ({"family": "sort", "size": "five"}, "method_task.size", "int_parsing"),
        ({"family": "sort", "size": 5, "max_comparisons": 3}, "method_task", "value_error"),
    ],
)
def test_a_malformed_task_is_invalid_with_actionable_errors(no_graph: None, task: dict[str, Any], field: str, code: str) -> None:
    result = _entry([]).submit(_problem(method_task=task))
    assert result["status"] == "invalid" and result["intake"] is not None and result["run"] is None
    assert {"field": field, "code": code} in [{"field": item["field"], "code": item["code"]} for item in result["errors"]]
    assert all(item["message"] for item in result["errors"])


def test_a_task_beyond_the_capability_is_unsupported_and_kept_for_later(no_graph: None) -> None:
    for task, fragment in (({"family": "hash_lookup", "size": 4}, "'hash_lookup' family"), ({"family": "sort", "size": 9}, "more than 6 keys")):
        result = _entry([]).submit(_problem(method_task=task))
        assert result["status"] == "unsupported" and result["run"] is None
        [gap] = result["routing"]["gaps"]
        assert gap["reason"] == "outside_capability" and any(fragment in text for text in gap["missing"])
        assert any("can be routed again later" in line for line in result["lines"])
        assert result["intake"]["problem"]["method_task"] == task


def test_a_task_is_refused_where_it_cannot_apply(no_graph: None) -> None:
    physics = _entry([]).submit({"question": _QUESTION, "domain": "physics", "method_task": dict(_SORT5)})
    assert physics["status"] == "invalid" and physics["errors"][0]["code"] == "not_accepted"
    undeclared = _entry([]).submit({"question": _ALGORITHM_QUESTION, "method_task": dict(_SORT5)})
    assert undeclared["status"] == "needs_information" and undeclared["routing"]["abstentions"][0]["reason"] == "no_field_declared"
    unused = _entry([]).submit(_problem(investigation=["literature"]))
    assert unused["status"] == "invalid" and unused["errors"][0]["code"] == "not_used"
    biology = _entry([]).submit({"question": "q", "domain": "biology", "method_task": dict(_SORT5)})
    assert biology["status"] == "unsupported" and biology["routing"]["gaps"][0]["reason"] == "no_capability"


@pytest.mark.usefixtures("no_comparison_adapter")
def test_unrelated_problems_never_reach_the_comparison_adapter() -> None:
    physics = _entry(_outputs(_hypothesis(), _jerk_plan())).submit({"question": _QUESTION, "domain": "physics"})
    assert physics["status"] == "investigated" and physics["findings"]["method_development"]["outcome"] == "candidate_selected"
    assert physics["artifacts"]["method_development"]["capability"]["representation"] == "c1_expression_linear_in_parameters"
    plain = _entry(_outputs(_hypothesis(), None)).submit({"question": _QUESTION})
    assert plain["status"] == "investigated" and plain["artifacts"]["method_development"] is None


def test_an_algorithm_problem_never_reaches_the_trajectory_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(self: Any, inputs: StageInputs) -> SeedingResult:
        raise AssertionError("an algorithm problem reached the trajectory adapter")

    monkeypatch.setattr(ExpressionSeeding, "seed", never)
    result = _entry(_literature_outputs()).submit(_problem(method_task={"family": "min_max", "size": 4}))
    assert result["findings"]["method_development"]["outcome"] == "candidate_selected"


                                                                                        


def test_safety_controls_and_budgets_are_unchanged(no_graph: None) -> None:
    refused = _entry([]).submit(_problem(safety={"allow_code_execution": True}))
    assert refused["status"] == "refused" and refused["errors"][0]["field"] == "safety.allow_code_execution"
    over = _entry([]).submit(_problem(limits={"method_budget": {"max_candidates": 50, "max_revisions": 0, "max_depth": 0}}))
    assert over["status"] == "invalid" and over["errors"][0]["field"] == "limits.method_budget.max_candidates"


def test_a_tightened_budget_bounds_the_generated_run() -> None:
    result = _entry(_literature_outputs()).submit(_problem(limits={"method_budget": {"max_candidates": 1, "max_revisions": 0, "max_depth": 0}}))
    stage = result["artifacts"]["method_development"]
    assert stage["budget"] == MethodBudget(max_candidates=1, max_revisions=0, max_depth=0).model_dump()
    record = stage["record"]
    assert record["budget_used"] == {"candidates": 1, "revisions": 0} and record["stop_reason"] == "candidate_budget_exhausted"
    assert [item["status"] for item in record["candidates"] if item["origin"] == "generated_seed"].count("not_evaluated") == 2
    assert result["experiment_executed"] is False and record["experiment_executed"] is False
