"""B6 entry point: a user-supplied problem through intake, routing and the research graph, or to an explained gap.

The model is scripted and retrieval is a fake facade; nothing here is live-model behaviour or a discovery.
"""

from __future__ import annotations

import copy
import json
import uuid
from typing import Any

import pytest

import agents.research_intake as research_intake
from agents.method_development import MethodBudget
from agents.method_stage import MethodStageConfig, SeedingResult, StageInputs
from agents.research_checkpoint import MemoryCheckpointStore
from agents.research_graph import build_research_graph
from agents.research_intake import (
    ResearchEntryPoint,
    ResearchProblem,
    parse_problem,
    verify_intake,
    with_resolved_entry_mode,
)
from science.expression_candidates import ExpressionModelCapability
from science.expression_seeding import ExpressionSeeding
from tests.agents.execution_authorization import execution_grant
from tests.agents.test_method_stage import _QUESTION, _UnavailableCapability, _hypothesis, _jerk_plan, _outputs
from tests.agents.test_research_graph import FakeStructuredModel
from tests.science.test_physics_research_workflow import _PLAN, _executor
from tests.tools.test_langchain_tools import FakeGraphRepository
from tests.tools.test_retrieve_evidence import FakeRetrievalFacade
from tools.executor import ToolDependencies, ToolExecutor

_CUBIC_FORM = "c0 + c1*t + c2*t^2 + c3*t^3"


@pytest.fixture(autouse=True)
def _no_client(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ChatOpenAI should not be constructed")

    monkeypatch.setattr("agents.langchain_adapter.ChatOpenAI", fail)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def _method(**change: Any) -> MethodStageConfig:
    fields: dict[str, Any] = {"capability": ExpressionModelCapability(), "seeding": ExpressionSeeding()}
    fields.update(change)
    return MethodStageConfig(**fields)


def _entry(outputs: list[Any], **change: Any) -> ResearchEntryPoint:
    fields: dict[str, Any] = {
        "adapter": FakeStructuredModel(outputs),
        "executor": _executor(),
        "computation_domains": frozenset({"physics", "computer_science"}),
        "method_capabilities": (_method(),),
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


def _physics_outputs(expression: str | None = None) -> list[Any]:
    hypothesis = _hypothesis(expression) if expression else _hypothesis()
    return _outputs(hypothesis, _jerk_plan())


def _literature_outputs() -> list[Any]:
    return _outputs(_hypothesis(), None)


def _caller(form: str, *parameters: str) -> dict[str, Any]:
    return {"payload": {"form": form, "parameters": list(parameters)}, "rationale": "Supplied by the author."}


@pytest.fixture
def no_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no investigation should start")

    monkeypatch.setattr(research_intake, "build_research_graph", never)


@pytest.fixture
def no_trajectory_adapter(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(self: Any, inputs: StageInputs) -> SeedingResult:
        raise AssertionError("an unrelated problem reached the trajectory adapter")

    monkeypatch.setattr(ExpressionSeeding, "seed", never)


                                                                                


@pytest.mark.parametrize(
    ("raw", "field", "code"),
    [
        ({}, "question", "missing"),
        ({"question": "   "}, "question", "string_too_short"),
        ({"question": "q", "domain": "Physics!"}, "domain", "value_error"),
        ({"question": "q", "colour": "blue"}, "colour", "extra_forbidden"),
        ({"question": "q", "assumptions": ["ok", " "]}, "assumptions", "value_error"),
        ({"question": "q", "limits": {"max_refinement_rounds": 0}}, "limits.max_refinement_rounds", "greater_than_equal"),
        (
            {"question": "q", "success_criteria": [{"measure": "m", "comparator": ">=", "threshold": 2}, {"measure": "m", "comparator": "<=", "threshold": 1}]},
            "success_criteria",
            "contradictory_criteria",
        ),
        (
            {"question": "q", "success_criteria": [{"measure": "m", "comparator": "<=", "threshold": 1}] * 2},
            "success_criteria.1",
            "duplicate_criterion",
        ),
        (
            {"question": "q", "primary": {"measure": "m", "direction": "minimize"}, "tie_breaks": [{"measure": "m", "direction": "maximize"}]},
            "tie_breaks.0",
            "duplicate_preference",
        ),
        ({"question": "q", "candidates": [{**_caller("c0", "c0"), "origin": "hypothesis"}]}, "candidates.0", "invalid_origin"),
        ({"question": "q", "evidence": [{"kind": "url", "reference": "x"}] * 2}, "evidence", "duplicate_evidence"),
        ({"question": "q", "investigation": ["computation", "computation"]}, "investigation", "duplicate_activity"),
    ],
)
def test_malformed_or_contradictory_problems_are_invalid_with_actionable_errors(no_graph: None, raw: dict[str, Any], field: str, code: str) -> None:
    result = _entry([]).submit(raw)
    assert result["status"] == "invalid" and result["run"] is None
    assert {"field": field, "code": code} in [{"field": item["field"], "code": item["code"]} for item in result["errors"]]
    assert all(item["message"] for item in result["errors"])


def test_missing_optional_information_is_recorded_as_unresolved_not_invalid() -> None:
    problem, errors = parse_problem({"question": "  How does jerk shape position?  ", "objective": " "})
    assert errors == [] and problem.question == "How does jerk shape position?" and problem.objective is None
    result = _entry(_literature_outputs()).submit({"question": _QUESTION}, source="test-suite")
    assert result["status"] == "investigated" and result["errors"] == []
    unresolved = " ".join(result["unresolved"])
    for fragment in ("No objective", "No scope", "No field was declared", "No success criteria", "No baselines", "No evidence"):
        assert fragment in unresolved
    assert [item["name"] for item in result["routing"]["selected"]] == ["literature_review"]


def test_deployment_limits_can_be_tightened_but_not_exceeded(no_graph: None) -> None:
    result = _entry([]).submit(
        {"question": "q", "domain": "physics", "limits": {"max_refinement_rounds": 2, "method_budget": {"max_candidates": 9, "max_revisions": 0, "max_depth": 0}}}
    )
    assert result["status"] == "invalid" and result["intake"] is not None
    assert {item["field"] for item in result["errors"]} == {"limits.max_refinement_rounds", "limits.method_budget.max_candidates"}


def test_safety_requests_are_refused_not_judged(no_graph: None) -> None:
    result = _entry([]).submit({"question": "q", "safety": {"allow_experiment_execution": True, "allow_network": True}})
    assert result["status"] == "refused"
    assert [item["field"] for item in result["errors"]] == ["safety.allow_experiment_execution", "safety.allow_network"]
    assert all(item["code"] == "safety_refused" for item in result["errors"])
    assert result["intake"]["problem"]["safety"]["allow_experiment_execution"] is True


                                                                                  


def test_the_problem_and_its_provenance_are_recorded_exactly_and_can_be_routed_again(no_graph: None) -> None:
    raw = {
        "question": "Which mechanism explains the observed resistance?",
        "domain": "biology",
        "investigation": ["computation"],
        "objective": "Identify a mechanism.",
        "evidence": [{"kind": "dataset", "reference": "lab-plate-7"}, {"kind": "url", "reference": "https://example.org/x"}],
    }
    result = _entry([]).submit(raw, source="alice")
    intake = result["intake"]
    assert verify_intake(intake) == [] and intake["provenance"]["source"] == "alice"
    assert intake["problem"] == with_resolved_entry_mode(ResearchProblem.model_validate(raw)).model_dump(mode="json")
    assert any("Dataset lab-plate-7" in text for text in intake["unresolved"]) and any("does not access the network" in text for text in intake["unresolved"])
    assert any("can be routed again later" in line for line in result["lines"])
    again = _entry([]).resubmit(intake)
    assert again["intake"] == intake and again["status"] == "unsupported"
    tampered = copy.deepcopy(intake)
    tampered["problem"]["domain"] = "physics"
    with pytest.raises(ValueError, match="fingerprint"):
        _entry([]).resubmit(tampered)


                                                                                  


def test_a_physics_problem_routes_to_computation_and_method_development(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _entry(_physics_outputs()).submit({"question": _QUESTION, "domain": "physics"})
    assert result["status"] == "investigated" and result["run"]["lifecycle"] == "completed"
    assert [item["activity"] for item in result["routing"]["selected"]] == ["literature", "computation", "method_development"]
    method = result["findings"]["method_development"]
    assert method["outcome"] == "candidate_selected" and method["declared_framing"] == []
    section = result["artifacts"]["decision_report"]["method_development"]
    assert set(section["framing_source"].values()) == {"capability default (proposed, not declared)"}
    assert result["findings"]["question"]["outcome"] and result["findings"]["hypotheses"][0]["outcome"] != "supported_within_scope"
    assert result["artifacts"]["research_report"] is not None
    assert any("Method development: candidate_selected" in line for line in result["lines"])
    assert result["experiment_executed"] is False and result["established"] is False


def test_declared_criteria_baselines_and_candidates_replace_capability_defaults() -> None:
    raw = {
        "question": _QUESTION,
        "domain": "physics",
        "assumptions": ["Samples are exact."],
        "constraints": ["Use at most four parameters."],
        "success_criteria": [{"measure": "max_relative_error", "comparator": "<=", "threshold": 1e-7}],
        "primary": {"measure": "max_relative_error", "direction": "minimize"},
        "baselines": [_caller("c0 + c1*t + c2*t^2", "c0", "c1", "c2")],
        "candidates": [_caller(_CUBIC_FORM, "c0", "c1", "c2", "c3")],
    }
    result = _entry(_physics_outputs("x = x0 + v0*t")).submit(raw)
    stage = result["artifacts"]["method_development"]
    problem = stage["record"]["problem"]
    assert stage["declared_framing"] == ["baselines", "primary", "success_criteria"]
    assert problem["success_criteria"] == raw["success_criteria"] and [item["payload"] for item in problem["baselines"]] == [raw["baselines"][0]["payload"]]
    assert problem["assumptions"][0] == "Samples are exact." and problem["constraints"][0] == "Declared: Use at most four parameters."
    caller = next(item for item in stage["record"]["candidates"] if item["origin"] == "caller_seed")
    assert caller["payload"]["form"] == _CUBIC_FORM and stage["record"]["selection"]["candidate_id"] == caller["candidate_id"]
    sources = result["artifacts"]["decision_report"]["method_development"]["framing_source"]
    assert sources["success_criteria"] == "declared by the problem's author" and sources["tie_breaks"].startswith("capability default")


def test_a_declared_measure_the_capability_lacks_is_a_rejected_problem_not_a_result() -> None:
    raw = {"question": _QUESTION, "domain": "physics", "success_criteria": [{"measure": "accuracy", "comparator": ">=", "threshold": 0.9}]}
    method = _entry(_physics_outputs()).submit(raw)["findings"]["method_development"]
    assert method["outcome"] == "rejected" and method["selected"] is None


@pytest.mark.usefixtures("no_trajectory_adapter")
def test_unrelated_problems_never_reach_the_trajectory_adapter() -> None:
    plain = _entry(_literature_outputs()).submit({"question": _QUESTION})
    assert plain["status"] == "investigated" and plain["artifacts"]["method_development"] is None
    algorithms = _entry(_literature_outputs()).submit({"question": _QUESTION, "domain": "computer_science"})
    assert [item["name"] for item in algorithms["routing"]["selected"]] == ["literature_review", "registered_operations:computer_science"]
    assert algorithms["artifacts"]["method_development"] is None
    biology = _entry(_literature_outputs()).submit({"question": _QUESTION, "domain": "biology"})
    assert biology["status"] == "investigated" and [item["activity"] for item in biology["routing"]["selected"]] == ["literature"]
    assert any("no capability specific to biology" in text for text in biology["routing"]["notes"])


def test_unsupported_requests_explain_the_missing_capability(no_graph: None) -> None:
    result = _entry([]).submit({"question": "q", "domain": "biology", "investigation": ["method_development"]})
    assert result["status"] == "unsupported" and result["run"] is None
    [gap] = result["routing"]["gaps"]
    assert gap["activity"] == "method_development" and gap["domain"] == "biology"
    assert any("representation" in text for text in gap["missing"]) and any("validator" in text for text in gap["missing"])
    candidates = _entry([]).submit({"question": "q", "domain": "computer_science", "candidates": [_caller("c0", "c0")]})
    assert candidates["status"] == "unsupported" and candidates["routing"]["gaps"][0]["activity"] == "method_development"
    no_corpus = _entry([], executor=None).submit({"question": "q"})
    assert no_corpus["status"] == "unsupported" and "evidence source" in no_corpus["routing"]["gaps"][0]["missing"][0]


class _OtherCapability(ExpressionModelCapability):
    representation = "another_representation"


def test_ambiguous_or_underspecified_requests_abstain(no_graph: None) -> None:
    undeclared = _entry([]).submit({"question": "q", "candidates": [_caller("c0", "c0")]})
    assert undeclared["status"] == "needs_information"
    assert undeclared["routing"]["abstentions"][0]["reason"] == "no_field_declared"
    two = (_method(), _method(capability=_OtherCapability()))
    ambiguous = _entry([], method_capabilities=two).submit({"question": "q", "domain": "physics"})
    assert ambiguous["status"] == "needs_information"
    [abstention] = ambiguous["routing"]["abstentions"]
    assert abstention["reason"] == "ambiguous" and len(abstention["options"]) == 2


def test_naming_a_capability_resolves_the_ambiguity() -> None:
    two = (_method(), _method(capability=_OtherCapability()))
    entry = _entry(_physics_outputs(), method_capabilities=two)
    result = entry.submit({"question": _QUESTION, "domain": "physics", "method_capability": "c1_expression_linear_in_parameters"})
    assert result["status"] == "investigated" and result["findings"]["method_development"]["outcome"] == "candidate_selected"


                                                                                  


def test_blocked_and_insufficient_evidence_outcomes_are_distinguished() -> None:
    blocked = _entry(_physics_outputs(), method_capabilities=(_method(capability=_UnavailableCapability()),)).submit(
        {"question": _QUESTION, "domain": "physics"}
    )
    assert blocked["findings"]["method_development"]["outcome"] == "blocked"
    empty = ToolExecutor(ToolDependencies(retrieval_facade=FakeRetrievalFacade([]), graph_repository=FakeGraphRepository()))
    starved = _entry([_PLAN], executor=empty).submit({"question": _QUESTION})
    categories = [item["category"] for item in starved["findings"]["categories"]]
    assert "insufficient_evidence" in categories and "scientific_rejection" not in categories
    assert starved["status"] == "investigated" and starved["artifacts"]["method_development"] is None


def test_supplied_corpus_evidence_is_checked_against_what_the_run_retrieved() -> None:
    raw = {"question": _QUESTION, "evidence": [{"kind": "corpus_chunk", "reference": "kinematics_chunk_001"}, {"kind": "corpus_chunk", "reference": "absent_chunk"}]}
    result = _entry(_literature_outputs()).submit(raw)
    assert result["evidence_check"] == {"retrieved": ["kinematics_chunk_001"], "not_retrieved": ["absent_chunk"]}
    assert any("absent_chunk" in line for line in result["lines"])


                                                                                      


def test_the_entry_point_preserves_the_graph_outputs() -> None:
    entry = _entry(_physics_outputs())
    via_entry = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-intake00001")
    from science.physics_workflow import graph_computation_kwargs

    direct = build_research_graph(
        FakeStructuredModel(_physics_outputs()),
        _executor(),
        evidence_judgement=False,
        method_development=_method(),
        run_id="run-intake00001",
        **graph_computation_kwargs(physics=True),
        **execution_grant(_QUESTION, "run-intake00001", "computation", "method_development"),
    ).invoke({"question": _QUESTION, "method_seeds": [], "method_preferences": {}})
    artifacts = via_entry["artifacts"]
    for key in ("research_report", "decision_records", "decision_report", "method_development", "hypotheses", "synthesis"):
        assert artifacts[key] == direct[key], key


def test_paused_runs_resume_through_the_entry_point() -> None:
    store = MemoryCheckpointStore()
    entry = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-intake00002")
    assert paused["run"]["lifecycle"] == "paused" and paused["run"]["approval"]["status"] == "pending"
    assert "awaiting_approval" in [item["category"] for item in paused["findings"]["categories"]]
    assert any("Resume from checkpoint" in line for line in paused["lines"])
    action = paused["run"]["approval"]["action_id"]

    approved = entry.resume(paused, {"action_id": action, "action_type": "experiment_execution", "decision": "approved", "decision_id": "decision-intake-ok"})
    assert approved["run"]["lifecycle"] == "limited" and approved["run"]["resumed_from"] == paused["run"]["checkpoint_id"]
    assert approved["artifacts"]["method_development"] == paused["artifacts"]["method_development"]
    assert approved["artifacts"]["research_report"] == paused["artifacts"]["research_report"]
    assert approved["artifacts"]["decision_report"]["method_development"]["outcome"] == "candidate_selected"
    assert approved["intake"] == paused["intake"]

    decision = {"action_id": action, "action_type": "experiment_execution", "decision": "rejected", "decision_id": "decision-intake-no"}
    tampered = copy.deepcopy(paused)
    tampered["intake"]["problem"]["question"] = "Another question?"
    with pytest.raises(ValueError, match="fingerprint"):
        entry.resume(tampered, decision)
    other = research_intake.record_intake(ResearchProblem(question="Another question?"), source="caller")
    with pytest.raises(ValueError, match="different problem"):
        entry.resume({**paused, "intake": other}, decision)


def test_a_refused_approval_is_reported_as_a_refusal_not_a_rejection_of_the_hypothesis() -> None:
    store = MemoryCheckpointStore()
    entry = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-intake00003")
    action = paused["run"]["approval"]["action_id"]
    refused = entry.resume(paused, {"action_id": action, "action_type": "experiment_execution", "decision": "rejected", "decision_id": "decision-intake-no"})
    categories = [item["category"] for item in refused["findings"]["categories"]]
    assert refused["run"]["lifecycle"] == "rejected" and "approval_refused" in categories and "scientific_rejection" not in categories


def test_budgets_and_approval_controls_cannot_be_loosened() -> None:
    with pytest.raises(ValueError, match="No registered operations"):
        _entry([], computation_domains=frozenset({"biology"}))
    store = MemoryCheckpointStore()
    strict = _entry(_physics_outputs(), checkpoint_store=store, require_approval=True)
    paused = strict.submit({"question": _QUESTION, "domain": "physics", "safety": {"require_approval": False}}, run_id="run-intake00004")
    assert paused["run"]["lifecycle"] == "paused"
    lenient = _entry(_physics_outputs(), checkpoint_store=MemoryCheckpointStore())
    requested = lenient.submit({"question": _QUESTION, "domain": "physics", "safety": {"require_approval": True}}, run_id="run-intake00005")
    assert requested["run"]["lifecycle"] == "paused"
    small = _entry(_physics_outputs()).submit(
        {"question": _QUESTION, "domain": "physics", "limits": {"method_budget": {"max_candidates": 1, "max_revisions": 0, "max_depth": 0}}}
    )
    stage = small["artifacts"]["method_development"]
    assert stage["budget"] == MethodBudget(max_candidates=1, max_revisions=0, max_depth=0).model_dump()
    assert stage["record"]["budget_used"]["candidates"] <= 1
    report = small["artifacts"]["research_report"]
    assert small["experiment_executed"] is False and report is not None


def _ungated_entry(outputs: list[Any]) -> ResearchEntryPoint:
    return ResearchEntryPoint(
        adapter=FakeStructuredModel(outputs),
        executor=_executor(),
        computation_domains=frozenset({"physics", "computer_science"}),
        method_capabilities=(_method(),),
        require_approval=False,
        evidence_judgement=False,
    )


def test_literature_retrieval_does_not_require_an_execution_record() -> None:
    entry = ResearchEntryPoint(
        adapter=FakeStructuredModel(_literature_outputs()),
        executor=_executor(),
        require_approval=False,
        evidence_judgement=False,
    )
    result = entry.submit({"question": _QUESTION}, run_id="run-literature01")
    assert result["status"] == "investigated"
    assert result["artifacts"]["method_development"] is None
    assert result["experiment_executed"] is False
    assert result["routing"]["selected"][0]["activity"] == "literature"


def test_intake_and_a_direct_graph_refuse_execution_without_a_record() -> None:
    result = _ungated_entry(_physics_outputs()).submit({"question": _QUESTION, "domain": "physics"}, run_id="run-unauthorised")
    stage = result["artifacts"]["method_development"]
    assert result["status"] == "investigated"
    assert stage["status"] == "unavailable" and stage["reason"] == "authorization_missing" and stage["record"] is None
    assert result["artifacts"]["research_report"]["physics_status"] == "refused"
    assert result["experiment_executed"] is False

    from science.physics_workflow import graph_computation_kwargs

    direct = build_research_graph(
        FakeStructuredModel(_physics_outputs()),
        _executor(),
        evidence_judgement=False,
        method_development=_method(),
        run_id="run-unauthorised",
        **graph_computation_kwargs(physics=True),
    ).invoke({"question": _QUESTION, "method_seeds": [], "method_preferences": {}})
    assert direct["method_development"]["reason"] == "authorization_missing"
    assert direct["method_development"]["record"] is None
    assert direct["physics"]["status"] == "refused" and direct["physics"]["computation_executed"] is False
    assert "computation_result" not in direct


def test_a_live_denial_and_a_different_question_do_not_run_the_stage() -> None:
    from tests.permissions.test_permission_enforcement import _authorizer

    run_id = "run-livemismatch"
    grant = execution_grant(_QUESTION, run_id, "computation", "method_development")
    denied = _ungated_entry(_physics_outputs())
    denied.execution_authorizer = _authorizer({})
    denied.authorization_journal = grant["authorization_journal"]
    denied.explicit_authorization = grant["explicit_authorization"]
    refused = denied.submit({"question": _QUESTION, "domain": "physics"}, run_id=run_id)
    assert refused["artifacts"]["method_development"]["reason"] == "no_grant"
    assert refused["artifacts"]["method_development"]["record"] is None

    mismatched = _ungated_entry(_physics_outputs())
    other = execution_grant("a different question", run_id, "computation", "method_development")
    mismatched.execution_authorizer = other["execution_authorizer"]
    mismatched.authorization_journal = other["authorization_journal"]
    mismatched.explicit_authorization = other["explicit_authorization"]
    moved = mismatched.submit({"question": _QUESTION, "domain": "physics"}, run_id=run_id)
    assert moved["artifacts"]["method_development"]["reason"] == "scope_mismatch"
    assert moved["artifacts"]["research_report"]["physics_status"] == "refused"


def test_a_journal_write_failure_does_not_run_the_stage() -> None:
    from permissions.authorization import AuthorizationJournal, AuthorizationPersistenceError

    class _Broken(AuthorizationJournal):
        def append(self, record: Any) -> None:
            raise AuthorizationPersistenceError()

    run_id = "run-persistfail1"
    grant = execution_grant(_QUESTION, run_id, "computation", "method_development")
    entry = _ungated_entry(_physics_outputs())
    entry.execution_authorizer = grant["execution_authorizer"]
    entry.authorization_journal = _Broken(grant["authorization_journal"].root)
    entry.explicit_authorization = grant["explicit_authorization"]
    result = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id=run_id)
    assert result["artifacts"]["method_development"]["reason"] == "persistence_failed"
    assert result["artifacts"]["method_development"]["record"] is None
    assert result["artifacts"]["research_report"]["physics_status"] == "refused"


def test_the_recorded_principal_is_not_a_verified_person() -> None:
    entry = _entry(_physics_outputs())
    result = entry.submit({"question": _QUESTION, "domain": "physics"}, run_id="run-intakeident1")
    assert result["findings"]["method_development"]["outcome"] == "candidate_selected"
    stored = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in entry.authorization_journal.directory(create=False).glob("authz-*.json")
    ]
    assert stored
    assert all(body["authenticated_principal"] is False for body in stored)
    assert all(body["explicit_authorization"]["authenticated"] is False for body in stored)
    assert all(body["explicit_authorization"]["principal"] == "operator.local" for body in stored)
