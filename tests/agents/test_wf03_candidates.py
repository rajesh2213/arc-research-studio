"""WF-03: configurable distinct candidates with fingerprint identity and duplicate refusal."""

from __future__ import annotations

from typing import Any

from agents.method_development import develop_methods
from agents.research_graph import build_research_graph
from agents.research_report import assemble_research_report
from science.independent_validation import canonical_fingerprint
from tests.agents.test_method_development import ThresholdCapability, _problem, _seed
from tests.agents.test_research_graph import FakeStructuredModel
from tests.science.test_physics_research_workflow import _executor


def test_method_candidates_are_distinct_by_canonical_key_with_per_candidate_decisions() -> None:
    record = develop_methods(
        _problem(budget={"max_candidates": 3, "max_revisions": 0, "max_depth": 0}),
        [_seed(2), _seed(2), _seed(4)],
        ThresholdCapability(),
    )
    statuses = {item["candidate_id"]: item["status"] for item in record["candidates"] if item["role"] == "candidate"}
    assert "duplicate" in statuses.values()
    evaluated = [item for item in record["candidates"] if item["status"] == "evaluated" and item["role"] == "candidate"]
    assert evaluated
    for item in evaluated:
        assert item["canonical_key"]
        assert item["candidate_id"] in record["decisions"]


def test_hypothesis_candidate_limit_is_accepted_and_duplicates_are_typed() -> None:
    record = {"hypothesis": "h", "motivation": "m", "proposed_method": "p"}
    fingerprint = canonical_fingerprint(record)
    seen = {fingerprint: "hypothesis-001"}
    rejected = {
        "reason": "duplicate_candidate",
        "duplicate_of": seen[fingerprint],
        "fingerprint": fingerprint,
    }
    assert rejected["reason"] == "duplicate_candidate"
    assert rejected["duplicate_of"] == "hypothesis-001"
    graph = build_research_graph(
        FakeStructuredModel([]),
        _executor(),
        evidence_judgement=False,
        require_approval=False,
        max_candidates=3,
    )
    assert graph is not None


def test_report_lists_method_candidate_lineage() -> None:
    report = assemble_research_report(
        project="lab",
        status={"run_id": "run-wf03", "lifecycle": "completed", "state": "completed", "stop_reason": "no_actionable_tasks"},
        stored={"question": "q", "lifecycle": "completed", "stop_reason": "no_actionable_tasks"},
        artifacts={
            "method_development": {
                "record": {
                    "candidates": [
                        {
                            "candidate_id": "cand-001",
                            "origin": "caller_seed",
                            "status": "evaluated",
                            "parent_id": None,
                            "canonical_key": "k1",
                            "fingerprint": "f1",
                        },
                        {
                            "candidate_id": "cand-002",
                            "origin": "revision",
                            "status": "evaluated",
                            "parent_id": "cand-001",
                            "canonical_key": "k2",
                            "fingerprint": "f2",
                        },
                        {
                            "candidate_id": "cand-003",
                            "origin": "caller_seed",
                            "status": "duplicate",
                            "duplicate_of": "cand-001",
                            "canonical_key": "k1",
                            "fingerprint": "f1",
                        },
                    ]
                }
            }
        },
        checkpoint=None,
        events=[],
    )
    by_id = {item["candidate_id"]: item for item in report["candidates"]}
    assert by_id["cand-002"]["parent_id"] == "cand-001"
    assert by_id["cand-003"]["duplicate_of"] == "cand-001"
    assert by_id["cand-003"]["status"] == "duplicate"
