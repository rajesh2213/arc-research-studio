"""WF-04: bounded feedback stops with typed reasons and revision lineage."""

from __future__ import annotations

from agents.method_development import develop_methods
from agents.research_refinement import RefinementPolicy, limited_stop, run_refinement
from tests.agents.test_method_development import ThresholdCapability, _problem, _seed


def test_method_revision_links_parent_and_respects_budget() -> None:
    record = develop_methods(
        _problem(budget={"max_candidates": 5, "max_revisions": 1, "max_depth": 1}),
        [_seed(2)],
        ThresholdCapability(),
    )
    revision = next(item for item in record["candidates"] if item["origin"] == "revision")
    assert revision["parent_id"] is not None
    assert revision["depth"] == 1
    assert record.get("selection") is not None or record.get("outcome") is not None


def test_refinement_stop_reasons_are_limited_completions() -> None:
    for reason in (
        "budget_exhausted",
        "maximum_rounds_reached",
        "repeated_failure",
        "no_material_progress",
        "evidence_unresolved",
        "cancelled",
    ):
        assert limited_stop(reason) is True
    assert limited_stop("completed") is False


def test_refinement_policy_rejects_nonzero_experiment_budget() -> None:
    try:
        RefinementPolicy(experiment_execution_budget=1)
    except Exception as exc:
        assert "experiment" in str(exc).lower()
    else:
        raise AssertionError("nonzero experiment budget must be rejected")


def test_empty_plan_stops_with_typed_reason_not_success() -> None:
    result = run_refinement(
        {"research_task_plan": {"tasks": []}, "evidence": [], "claims": []},
        executor=None,
        policy=RefinementPolicy(),
    )
    assert result.get("stop_reason") in {
        "refinement_failed",
        "planning_failed",
        "no_actionable_tasks",
        "no_material_progress",
    }
    assert result.get("stop_reason") != "completed"
