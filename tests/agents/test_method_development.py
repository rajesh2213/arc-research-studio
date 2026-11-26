"""The shared method-development engine, exercised through a toy domain with a discrete representation.

The toy domain is deliberately unlike the expression capability: candidates are integer thresholds, checked by
recounting labelled points. It shows the engine's behaviour, not that any domain is solved.
"""

from __future__ import annotations

import copy
import inspect
import json
from typing import Any

import pytest

import agents.method_development as engine
from agents.decision_record import ArtifactRef, CheckerIdentity, CheckResult, CheckScope, Dependency, EvidenceItem
from agents.method_development import (
    CandidateEvaluation,
    CapabilityUnavailable,
    DiagnosisFinding,
    Observations,
    ProblemSpecification,
    Revision,
    develop_methods,
    reproduce,
    verify_record,
)

POINTS = [[1, False], [2, False], [3, False], [5, True], [6, True], [8, True]]


class ThresholdCapability:
    """Classify integers as positive when ``x >= threshold``; a misclassified point is a counterexample."""

    domain = "toy_threshold"
    representation = "integer_threshold"
    version = "test"

    def __init__(self, *, step: int | None = None, endless: bool = False, fan: int = 0) -> None:
        self.step = step
        self.endless = endless
        self.fan = fan
        self.diagnosed: list[dict[str, Any]] = []

    def problem_issues(self, problem: ProblemSpecification) -> list[str]:
        return [] if "points" in problem.domain_inputs else ["points are required"]

    def observations(self, problem: ProblemSpecification) -> Observations:
        if problem.domain_inputs.get("unavailable"):
            raise CapabilityUnavailable("the labelled points could not be loaded")
        points = problem.domain_inputs["points"]
        return Observations(reference="points", fingerprint=str(len(points)), summary={"count": len(points)}, data=points)

    def validate(self, problem: ProblemSpecification, payload: dict[str, Any]) -> list[str]:
        value = payload.get("threshold")
        return [] if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 20 else ["threshold must be an integer from 0 to 20"]

    def canonical_key(self, problem: ProblemSpecification, payload: dict[str, Any]) -> str:
        return str(payload["threshold"])

    def evaluate(self, problem: ProblemSpecification, candidate_id: str, payload: dict[str, Any], observations: Observations) -> CandidateEvaluation:
        wrong = [x for x, label in observations.data if (x >= payload["threshold"]) != label]
        passed = not wrong
        check = CheckResult(
            check_id=f"recount:{candidate_id}",
            purpose="Recount the labelled points the threshold misclassifies.",
            subject_id=candidate_id,
            status="passed" if passed else "failed",
            category="mechanical",
            evidence_kind="mathematical",
            scope=CheckScope(description="Every labelled point.", covers_subject=True),
            evidence=[EvidenceItem(reference="points", role="supports" if passed else "contradicts", detail="labelled points")],
            counterexamples=[f"x={x}" for x in wrong],
            provenance=[ArtifactRef(kind="observations", reference="points")],
            checker=CheckerIdentity(implementation="recount", version="test"),
            reviewer_id="recount",
        )
        return CandidateEvaluation(
            measures={"errors": float(len(wrong)), "threshold": float(payload["threshold"])},
            checks=[check],
            artifacts={"misclassified": wrong},
            failures=check.counterexamples,
        )

    def diagnose(self, problem, payload, evaluation, observations, shortfalls) -> DiagnosisFinding:
        self.diagnosed.append({"payload": payload, "shortfalls": shortfalls})
        threshold = payload["threshold"]
        if self.fan:
            return DiagnosisFinding(
                weakness="several directions",
                revisions=[Revision(payload={"threshold": 10 + index}, rationale=f"direction {index}") for index in range(self.fan)],
            )
        if self.endless:
            return DiagnosisFinding(weakness="always more", revisions=[Revision(payload={"threshold": (threshold + 1) % 21}, rationale="try the next one")])
        wrong = evaluation.artifacts["misclassified"]
        if not wrong:
            return DiagnosisFinding(weakness="nothing to fix: " + " ".join(shortfalls))
        negatives = [x for x in wrong if x >= threshold]
        target = max(negatives) + 1 if negatives else min(wrong)
        if self.step is not None:
            target = threshold + (self.step if target > threshold else -self.step)
        return DiagnosisFinding(
            weakness=f"Misclassifies {wrong}.",
            evidence=[f"x={x}" for x in wrong],
            revisions=[Revision(payload={"threshold": target}, rationale=f"Move the threshold to {target} past the misclassified points.")],
        )

    def generator_dependencies(self) -> list[Dependency]:
        return [Dependency(kind="implementation", identity="threshold_proposer")]

    def reviewers(self) -> list[dict[str, Any]]:
        return [
            {
                "reviewer_id": "recount",
                "role": "mechanical_verifier",
                "method": "mechanical",
                "implementation": "recount",
                "outcome": "Recounts misclassified points.",
                "dependencies": [Dependency(kind="implementation", identity="recount")],
            }
        ]

    def limitations(self, problem: ProblemSpecification) -> list[str]:
        return ["Toy domain for engine tests."]


def _problem(**changes: Any) -> dict[str, Any]:
    problem = {
        "problem_id": "toy-threshold",
        "domain": "toy_threshold",
        "question": "Which threshold separates the labelled points?",
        "objective": "Classify every labelled point correctly.",
        "scope": "The six labelled points.",
        "required_evidence": ["mathematical"],
        "success_criteria": [{"measure": "errors", "comparator": "<=", "threshold": 0}],
        "primary": {"measure": "errors", "direction": "minimize"},
        "resolution": 0.5,
        "tie_breaks": [],
        "baselines": [{"payload": {"threshold": 0}, "rationale": "Everything positive."}],
        "budget": {"max_candidates": 5, "max_revisions": 4, "max_depth": 3},
        "domain_inputs": {"points": POINTS},
    }
    return {**problem, **changes}


def _seed(threshold: Any, why: str = "a guess") -> dict[str, Any]:
    return {"payload": {"threshold": threshold}, "rationale": why}


def _by_id(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {item["candidate_id"]: item for item in record["candidates"]}


                                                                           


def test_a_failed_candidate_is_diagnosed_revised_and_the_revision_is_selected() -> None:
    record = develop_methods(_problem(), [_seed(2)], ThresholdCapability())
    candidates = _by_id(record)
    assert [item["role"] for item in record["candidates"]] == ["baseline", "candidate", "candidate"]
    seed, revision = candidates["cand-002"], candidates["cand-003"]
    assert record["decisions"]["cand-002"]["outcome"] == "refuted"
    assert record["evaluations"]["cand-002"]["checks"][0]["counterexamples"] == ["x=2", "x=3"]
    [diagnosis] = record["diagnoses"]
    assert diagnosis["candidate_id"] == "cand-002" and diagnosis["evidence"] == ["x=2", "x=3"]
    assert revision["origin"] == "revision" and revision["parent_id"] == "cand-002" and revision["diagnosis_id"] == diagnosis["diagnosis_id"]
    assert revision["payload"] == {"threshold": 4} and revision["depth"] == 1
    assert record["decisions"]["cand-003"]["outcome"] == "supported_within_scope"
    assert record["selection"]["status"] == "selected" and record["selection"]["candidate_id"] == "cand-003"
    assert record["outcome"] == "candidate_selected" and record["stop_reason"] == "no_pending_candidates"
    assert record["budget_used"] == {"candidates": 2, "revisions": 1}
    assert seed["candidate_id"] in record["selection"]["not_eligible"]
    assert record["established"] is False and record["validated"] is False and record["experiment_executed"] is False


def test_negative_results_and_lineage_are_kept_in_the_record() -> None:
    record = develop_methods(_problem(), [_seed(2), _seed(7)], ThresholdCapability())
    refuted = [cid for cid, item in record["decisions"].items() if item["outcome"] == "refuted"]
    assert {"cand-001", "cand-002", "cand-003"} <= set(refuted)
    assert all(cid in record["evaluations"] for cid in refuted)
    parents = {item["candidate_id"]: item["parent_id"] for item in record["candidates"] if item["origin"] == "revision"}
    assert set(parents.values()) <= {"cand-002", "cand-003"}


def test_the_revision_budget_bounds_the_loop() -> None:
    capability = ThresholdCapability(endless=True)
    record = develop_methods(_problem(budget={"max_candidates": 50, "max_revisions": 3, "max_depth": 10}), [_seed(9)], capability)
    assert record["budget_used"]["revisions"] == 3
    assert len([item for item in record["candidates"] if item["origin"] == "revision"]) == 3
    assert any("revision budget of 3 is spent" in note for note in record["notes"])
    assert record["outcome"] == "no_candidate_met_criteria" and record["selection"]["candidate_id"] is None


def test_revisions_beyond_the_budget_from_one_diagnosis_are_dropped() -> None:
    record = develop_methods(_problem(budget={"max_candidates": 50, "max_revisions": 2, "max_depth": 1}), [_seed(2)], ThresholdCapability(fan=3))
    [diagnosis] = [item for item in record["diagnoses"] if item["candidate_id"] == "cand-002"]
    assert [item["payload"] for item in diagnosis["revisions"]] == [{"threshold": 10}, {"threshold": 11}]
    assert len([item for item in record["candidates"] if item["origin"] == "revision"]) == 2
    assert any("A revision of cand-002 was dropped" in note for note in record["notes"])


def test_the_depth_limit_bounds_a_chain_of_revisions() -> None:
    record = develop_methods(_problem(budget={"max_candidates": 50, "max_revisions": 50, "max_depth": 2}), [_seed(15)], ThresholdCapability(step=1))
    assert max(item["depth"] for item in record["candidates"]) == 2
    assert any("revision depth 2 reached" in note for note in record["notes"])
    assert record["outcome"] == "no_candidate_met_criteria"


def test_the_candidate_budget_stops_the_run_and_records_what_was_not_evaluated() -> None:
    record = develop_methods(_problem(budget={"max_candidates": 1, "max_revisions": 0, "max_depth": 3}), [_seed(2), _seed(4)], ThresholdCapability())
    assert record["stop_reason"] == "candidate_budget_exhausted"
    assert _by_id(record)["cand-003"]["status"] == "not_evaluated" and "cand-003" not in record["evaluations"]
    assert record["decision_report"]["lifecycle"] == "limited"
    assert any("revision budget of 0 is spent" in note for note in record["notes"])


def test_no_revision_is_attempted_when_the_budget_is_zero() -> None:
    capability = ThresholdCapability()
    record = develop_methods(_problem(budget={"max_candidates": 5, "max_revisions": 0, "max_depth": 3}), [_seed(2)], capability)
    assert capability.diagnosed == [] and record["diagnoses"] == []
    assert record["outcome"] == "no_candidate_met_criteria"


                                                                                                    


def test_duplicates_and_invalid_candidates_are_recorded_but_never_evaluated() -> None:
    record = develop_methods(_problem(), [_seed(4), _seed(4, "the same threshold again"), _seed(0), _seed("x")], ThresholdCapability())
    candidates = _by_id(record)
    assert candidates["cand-003"]["status"] == "duplicate" and candidates["cand-003"]["duplicate_of"] == "cand-002"
    assert candidates["cand-004"]["status"] == "duplicate" and candidates["cand-004"]["duplicate_of"] == "cand-001"
    assert candidates["cand-005"]["status"] == "invalid" and candidates["cand-005"]["issues"] == ["threshold must be an integer from 0 to 20"]
    assert set(record["evaluations"]) == {"cand-001", "cand-002"}
    assert record["budget_used"]["candidates"] == 1


def test_a_candidate_must_beat_every_baseline_by_more_than_the_resolution() -> None:
    problem = _problem(baselines=[{"payload": {"threshold": 4}, "rationale": "A strong baseline."}])
    record = develop_methods(problem, [_seed(5)], ThresholdCapability())
    assert record["decisions"]["cand-002"]["outcome"] == "supported_within_scope"
    [comparison] = [item for item in record["comparisons"] if item["candidate_id"] == "cand-002"]
    assert comparison["outcome"] == "tie" and comparison["declared_before_results"] is True
    assert any("Not better than baseline cand-001" in text for text in record["selection"]["not_eligible"]["cand-002"])
    assert record["outcome"] == "no_candidate_met_criteria"


def test_without_a_comparable_baseline_no_candidate_is_selected() -> None:
    problem = _problem(baselines=[{"payload": {"threshold": "x"}, "rationale": "A malformed baseline."}])
    record = develop_methods(problem, [_seed(4)], ThresholdCapability())
    assert record["decisions"]["cand-002"]["outcome"] == "supported_within_scope"
    assert record["comparisons"][0]["outcome"] == "not_comparable"
    assert any("No declared baseline could be compared" in text for text in record["selection"]["not_eligible"]["cand-002"])
    assert record["outcome"] == "no_candidate_met_criteria"


def test_candidates_the_declared_measures_cannot_separate_are_tied_not_ranked() -> None:
    record = develop_methods(_problem(), [_seed(4), _seed(5)], ThresholdCapability())
    assert record["selection"]["status"] == "tied" and record["selection"]["tied"] == ["cand-002", "cand-003"]
    assert record["selection"]["candidate_id"] is None and record["outcome"] == "tied"
    broken = develop_methods(_problem(tie_breaks=[{"measure": "threshold", "direction": "maximize"}]), [_seed(4), _seed(5)], ThresholdCapability())
    assert broken["selection"]["candidate_id"] == "cand-003" and broken["outcome"] == "candidate_selected"


                                                                                  


def test_unavailable_observations_block_every_candidate_without_judging_it() -> None:
    record = develop_methods(_problem(domain_inputs={"points": POINTS, "unavailable": True}), [_seed(4)], ThresholdCapability())
    assert record["outcome"] == "blocked" and record["evaluations"] == {}
    assert {item["outcome"] for item in record["decisions"].values()} == {"blocked"}
    check = record["decisions"]["cand-002"]["checks"][0]
    assert check["abstention_reasons"] == ["tool_failure"] and "says nothing about the candidate" in check["findings"][0]
    assert record["selection"]["candidate_id"] is None


@pytest.mark.parametrize(
    ("problem", "seeds", "fragment"),
    [
        (_problem(domain="other"), [_seed(4)], "is not served by"),
        (_problem(), [], "No candidate seed"),
        (_problem(domain_inputs={}), [_seed(4)], "points are required"),
    ],
)
def test_problems_the_capability_cannot_serve_are_rejected_before_anything_runs(problem: dict[str, Any], seeds: list[Any], fragment: str) -> None:
    record = develop_methods(problem, seeds, ThresholdCapability())
    assert record["outcome"] == "rejected" and record["candidates"] == [] and record["decisions"] == {}
    assert any(fragment in issue for issue in record["problem_issues"])
    assert "no decision is implied" in record["decision_report"]["unavailable_reason"]


def test_problem_specifications_need_criteria_baselines_and_bounded_budgets() -> None:
    for change in ({"success_criteria": []}, {"baselines": []}, {"budget": {"max_candidates": 0, "max_revisions": 0, "max_depth": 0}}, {"resolution": 0}):
        with pytest.raises(ValueError):
            ProblemSpecification.model_validate(_problem(**change))


                                                                                                            


def test_decisions_come_from_e1_and_the_report_never_claims_validation() -> None:
    record = develop_methods(_problem(), [_seed(2)], ThresholdCapability())
    report = record["decision_report"]
    assert {item["subject_kind"] for item in report["decisions"]} == {"candidate"}
    assert report["established"] is False and report["validated"] is False
    selected = record["decisions"]["cand-003"]
    assert selected["maturity"] == "checked" and selected["established"] is False
    assert any("nothing here is a discovery claim" in text for text in record["non_claims"])


def test_a_record_reproduces_and_survives_a_json_round_trip() -> None:
    record = develop_methods(_problem(), [_seed(2), _seed(7)], ThresholdCapability())
    loaded = json.loads(json.dumps(record))
    assert verify_record(loaded) == []
    result = reproduce(loaded, ThresholdCapability())
    assert result["reproduced"] is True and result["differences"] == []


@pytest.mark.parametrize(
    ("tamper", "fragment"),
    [
        (lambda record: record["selection"].update(candidate_id="cand-002"), "record fingerprint"),
        (lambda record: record["candidates"][1]["payload"].update(threshold=9), "Candidate cand-002 does not match its fingerprint"),
        (lambda record: record["candidates"][2].update(parent_id="cand-099"), "names a parent that is not in the record"),
        (lambda record: record["decisions"]["cand-002"].update(outcome="supported_within_scope"), "Decision for cand-002 does not follow"),
        (lambda record: record["problem"]["success_criteria"][0].update(threshold=5), "problem fingerprint"),
    ],
)
def test_edited_records_are_detected(tamper: Any, fragment: str) -> None:
    record = develop_methods(_problem(), [_seed(2)], ThresholdCapability())
    edited = copy.deepcopy(record)
    tamper(edited)
    problems = verify_record(edited)
    assert any(fragment in text for text in problems), problems


def test_a_changed_capability_does_not_reproduce() -> None:
    record = develop_methods(_problem(), [_seed(2)], ThresholdCapability())
    result = reproduce(record, ThresholdCapability(step=1))
    assert result["reproduced"] is False and "candidates" in result["differences"]


def test_the_engine_names_no_domain_representation_checker_or_baseline() -> None:
    source = inspect.getsource(engine).lower()
    for term in ("sympy", "numpy", "expression", "polynomial", "physics", "kinematic", "sort", "simulat", "retrieval", "c1 grammar"):
        assert term not in source, term
