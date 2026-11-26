""" — idea-driven and gap-driven entry modes on one research spine."""

from __future__ import annotations

from typing import Any

import pytest

import agents.research_intake as research_intake
from agents.research_intake import (
    SHARED_RESEARCH_ARTIFACT_KINDS,
    ResearchEntryPoint,
    entry_mode_abstentions,
    parse_problem,
    problem_formalisation,
    resolve_entry_mode,
    with_resolved_entry_mode,
)
from tests.agents.test_research_intake import _entry, _literature_outputs, _physics_outputs


@pytest.fixture
def no_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("no investigation should start")

    monkeypatch.setattr(research_intake, "build_research_graph", never)


def test_mode_a_synthetic_theory_formalisation() -> None:
    problem, errors = parse_problem(
        {
            "question": "Does Bounded Linear Drift hold under additive noise?",
            "entry_mode": "idea",
            "domain": "mathematics",
            "assumptions": ["Noise is mean-zero with bounded variance."],
            "idea": {
                "equations": ["y(t) = a + b*t + e(t)"],
                "predictions": ["Doubling the step span doubles expected |Delta y| when b!=0."],
                "failure_conditions": ["A required quadratic term falsifies the linear theory."],
            },
        }
    )
    assert problem is not None and errors == []
    assert resolve_entry_mode(problem) == "idea"
    formal = problem_formalisation(problem)
    assert formal["entry_mode"] == "idea"
    assert formal["idea_artifact"]["present"] is True
    assert formal["idea_artifact"]["equations"] == ["y(t) = a + b*t + e(t)"]
    assert formal["gap_artifact"] is None
    assert formal["shared_artifact_kinds"] == list(SHARED_RESEARCH_ARTIFACT_KINDS)


def test_mode_b_paper_gap_formalisation() -> None:
    problem, errors = parse_problem(
        {
            "question": "Can we improve LoRA under a shared adaptation budget?",
            "entry_mode": "gap",
            "domain": "computer_science",
            "gap": {
                "claimed_limitation": "Existing adapters do not compare under a shared parameter budget.",
                "sources": [
                    {"kind": "arxiv", "value": "2106.09685", "note": "LoRA"},
                    {"kind": "doi", "value": "10.48550/arXiv.2106.09685"},
                ],
            },
            "baselines": [{"payload": {"name": "lora"}, "rationale": "Published adapter."}],
        }
    )
    assert problem is not None and errors == []
    assert resolve_entry_mode(problem) == "gap"
    formal = problem_formalisation(problem)
    assert formal["entry_mode"] == "gap"
    assert formal["gap_artifact"]["present"] is True
    assert formal["gap_artifact"]["claimed_limitation"].startswith("Existing adapters")
    assert formal["gap_artifact"]["baseline_count"] == 1
    assert formal["idea_artifact"] is None
    assert set(formal["shared_artifact_kinds"]) == set(SHARED_RESEARCH_ARTIFACT_KINDS)


def test_idea_and_gap_converge_on_shared_artifact_kinds() -> None:
    idea = problem_formalisation(parse_problem({"question": "q", "entry_mode": "idea", "idea": {"predictions": ["p"]}})[0])
    gap = problem_formalisation(
        parse_problem(
            {
                "question": "q",
                "entry_mode": "gap",
                "gap": {"claimed_limitation": "missing baseline", "sources": [{"kind": "title", "value": "Paper"}]},
            }
        )[0]
    )
    assert idea["shared_artifact_kinds"] == gap["shared_artifact_kinds"]


def test_gap_without_details_needs_information(no_graph: None) -> None:
    entry = _entry(_literature_outputs())
    result = entry.submit({"question": "Is there a gap?", "entry_mode": "gap"})
    assert result["status"] == "needs_information"
    assert any(item["code"] == "gap_details_required" for item in result["errors"])


def test_infer_gap_from_payload_only() -> None:
    problem, errors = parse_problem(
        {
            "question": "Address the limitation in prior work",
            "gap": {"claimed_limitation": "No shared-budget comparison."},
        }
    )
    assert problem is not None and not errors
    assert resolve_entry_mode(problem) == "gap"
    resolved = with_resolved_entry_mode(problem)
    assert resolved.entry_mode == "gap"


def test_hybrid_requires_both_sides() -> None:
    missing = entry_mode_abstentions(
        parse_problem({"question": "q", "entry_mode": "hybrid", "idea": {"predictions": ["p"]}})[0]
    )
    assert any(item["code"] == "hybrid_details_required" for item in missing)


def test_mode_a_routes_through_same_entry_point_spine() -> None:
    entry = _entry(_physics_outputs())
    result = entry.submit(
        {
            "question": "How does constant acceleration evolve position?",
            "entry_mode": "idea",
            "domain": "physics",
            "investigation": ["literature", "computation"],
            "idea": {
                "equations": ["x = x0 + v0 t + 0.5 a t^2"],
                "predictions": ["Position is quadratic in time under constant a."],
                "failure_conditions": ["Non-constant acceleration invalidates the closed form."],
            },
        }
    )
    assert result["status"] == "investigated"
    assert result["intake"]["problem"]["entry_mode"] == "idea"
    assert result["experiment_executed"] is False


def test_unsupported_domain_still_abstains_for_gap_mode(no_graph: None) -> None:
    entry = ResearchEntryPoint(adapter=object(), executor=None, require_approval=False, evidence_judgement=False)
    result = entry.submit(
        {
            "question": "Solve an unknown-field gap",
            "entry_mode": "gap",
            "domain": "neuroscience",
            "investigation": ["computation"],
            "gap": {
                "claimed_limitation": "No local capability pack.",
                "sources": [{"kind": "title", "value": "Synthetic gap paper"}],
            },
        }
    )
    assert result["status"] in {"unsupported", "needs_information", "invalid"}
    assert result["status"] != "investigated"
