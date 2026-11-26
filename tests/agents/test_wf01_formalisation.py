"""WF-01: declared objective, scope, assumptions, constraints and criteria reach the planner."""

from __future__ import annotations

from typing import Any

from agents.research_intake import problem_formalisation, parse_problem
from agents.research_graph import build_research_graph
from agents.research_report import assemble_research_report
from agents.research_schemas import ResearchPlan
from tests.science.test_physics_research_workflow import _executor


class _CapturingAdapter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def with_structured_output(self, schema: type) -> "_Bound":
        return _Bound(self, schema)


class _Bound:
    def __init__(self, parent: _CapturingAdapter, schema: type) -> None:
        self.parent = parent
        self.schema = schema

    def invoke(self, payload: dict[str, Any]) -> Any:
        self.parent.calls.append({"schema": self.schema.__name__, "payload": payload})
        if self.schema is ResearchPlan:
            return ResearchPlan(
                subquestions=["What bounds apply?"],
                search_queries=["jerk trajectory bound"],
                required_evidence=["analytic bound"],
            )
        raise AssertionError(f"unexpected schema {self.schema}")


def test_declared_constraint_reaches_planner_invoke_on_graph() -> None:
    problem, errors = parse_problem(
        {
            "question": "How does jerk affect short trajectories?",
            "objective": "Bound relative error under declared limits.",
            "scope": "Registered kinematics only.",
            "domain": "physics",
            "assumptions": ["Samples are exact."],
            "constraints": ["Use at most four parameters."],
            "success_criteria": [{"measure": "max_relative_error", "comparator": "<=", "threshold": 1e-6}],
        }
    )
    assert problem is not None and not errors
    formal = problem_formalisation(problem)
    adapter = _CapturingAdapter()
    graph = build_research_graph(adapter, _executor(), evidence_judgement=False, require_approval=False)
    result = graph.invoke({"question": problem.question, "problem_context": formal})
    assert adapter.calls, "planner was not invoked"
    payload = adapter.calls[0]["payload"]
    assert payload["constraints"] == ["Use at most four parameters."]
    assert payload["objective"] == "Bound relative error under declared limits."
    assert payload["assumptions"] == ["Samples are exact."]
    assert payload["success_criteria"][0]["measure"] == "max_relative_error"
                                                                                       
    other = problem_formalisation(
        parse_problem(
            {
                "question": problem.question,
                "objective": problem.objective,
                "scope": problem.scope,
                "domain": "physics",
                "assumptions": list(problem.assumptions),
                "constraints": ["Use at most two parameters."],
                "success_criteria": [item.model_dump(mode="json") for item in problem.success_criteria],
            }
        )[0]  # type: ignore[index]
    )
    assert other["constraints"] != formal["constraints"]
    assert result.get("plan") is not None or result.get("error") is not None


def test_report_retains_formalisation_from_stored_configuration() -> None:
    report = assemble_research_report(
        project="lab",
        status={"run_id": "run-wf01", "lifecycle": "completed", "stop_reason": "no_actionable_tasks", "state": "completed"},
        stored={
            "question": "How does jerk affect short trajectories?",
            "lifecycle": "completed",
            "stop_reason": "no_actionable_tasks",
            "configuration": {
                "experiment_execution_budget": 0,
                "formalisation": {
                    "objective": "Bound relative error",
                    "scope": "kinematics",
                    "domain": "physics",
                    "assumptions": ["Samples are exact."],
                    "constraints": ["Use at most four parameters."],
                    "success_criteria": [{"measure": "max_relative_error", "comparator": "<=", "threshold": 1e-6}],
                },
            },
        },
        artifacts={},
        checkpoint=None,
        events=[],
    )
    overview = report["overview"]
    assert overview["objective"] == "Bound relative error"
    assert overview["constraints"] == ["Use at most four parameters."]
    assert overview["assumptions"] == ["Samples are exact."]
    assert overview["success_criteria"][0]["measure"] == "max_relative_error"
    assert "stored with the run" in overview["objective_note"]
    assert report["research_outcome"]["outcome_class"]
