"""E1 domain adapters: real claim-check records and computation stages become field-neutral check results.

Two differently shaped checks pass through the same decision rules: a discrete claim over an integer
range (sorting comparisons) and a continuous simulation with tolerances (constant acceleration).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from agents.decision_record import ArtifactRef, DecisionSubject, Dependency, ReviewerLedger, decide, reviewer_entry
from agents.research_schemas import HypothesisClaim
from science.claim_checker import check_claim
from science.decision_checks import claim_check_result, simulation_check_result
from science.independent_validation import audit_claim_check
from science.physics_workflow import run_physics_stage
from test_physics_research_workflow import _REFERENCE as _PHYSICS_REFERENCE
from test_physics_research_workflow import _computation_plan as _physics_plan
from test_physics_research_workflow import _flat_state, _hypothesis as _physics_hypothesis
from test_sorting_comparisons import _REFERENCE, _computation_plan, _graph_service, _hypothesis, _outputs, _run

_GENERATOR = [Dependency(kind="model", identity="model-a"), Dependency(kind="evidence_view", identity="retrieved_evidence")]
_LEDGER = ReviewerLedger(
    generator=_GENERATOR,
    entries=[
        reviewer_entry(
            generator=_GENERATOR,
            reviewer_id="mech",
            role="mechanical_verifier",
            method="mechanical",
            implementation="checker",
            outcome="ran",
            dependencies=[Dependency(kind="implementation", identity="checker")],
        )
    ],
)


def _claim(**change: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "quantity": "insertion_sort_comparisons",
        "scope": "every_arrangement",
        "relation": "<=",
        "formula": "n*(n-1)/2",
        "variable": "n",
        "low": 1,
        "high": 12,
    }
    return {**fields, **change}


_CLAIMS = {
    "implied": _claim(reference="comparison_bounds@d2.1"),
    "contradicted": _claim(formula="n/2", low=4, high=10),
    "enumerated": _claim(quantity="merge_sort_comparisons", formula="n*log(n)/(2*log(2)) + n/2", low=2, high=8, key_repeat=8),
    "open": _claim(quantity="merge_sort_comparisons", formula="n*log(n)/(2*log(2)) + n/2", low=2, high=12, key_repeat=64),
    "other_reference": _claim(reference="comparison_bounds@d2.0"),
}


@pytest.fixture(scope="module")
def sections() -> dict[str, dict[str, Any]]:
    records = {name: check_claim(claim) for name, claim in _CLAIMS.items()}
    return {name: {"record": record, "independent_check": audit_claim_check(record)["status"]} for name, record in records.items()}


def _decision(*checks: Any, required: str = "mathematical") -> Any:
    subject = DecisionSubject(subject_id="h", kind="hypothesis", statement="Claim.", scope="Stated range.", required_evidence=[required])
    return decide(subject, list(checks), ledger=_LEDGER, provenance=[ArtifactRef(kind="run", reference="r")])


@pytest.mark.parametrize(
    ("name", "status", "covers", "reasons", "outcome"),
    [
        ("implied", "passed", True, [], "supported_within_scope"),
        ("enumerated", "passed", True, [], "supported_within_scope"),
        ("contradicted", "failed", False, [], "refuted"),
        ("open", "inconclusive", False, ["insufficient_evidence"], "inconclusive"),
        ("other_reference", "inconclusive", False, ["out_of_scope"], "inconclusive"),
    ],
)
def test_claim_check_records_map_to_check_results(
    sections: dict[str, Any], name: str, status: str, covers: bool, reasons: list[str], outcome: str
) -> None:
    section = sections[name]
    check = claim_check_result(section, subject_id="h", reviewer_id="mech")
    assert (check.status, check.scope.covers_subject, check.abstention_reasons) == (status, covers, reasons)
    assert check.evidence_kind == "mathematical" and check.category == "mechanical"
    assert check.provenance[0].fingerprint == section["record"]["fingerprint"]
    assert set(section["record"]["limitations"]) <= set(check.limitations)
    assert _decision(check).outcome == outcome


def test_a_contradiction_carries_its_counterexamples(sections: dict[str, Any]) -> None:
    check = claim_check_result(sections["contradicted"], subject_id="h", reviewer_id="mech")
    assert check.counterexamples and check.counterexamples[0].startswith("n = 4: contradicted")


def test_a_rejected_audit_blocks_instead_of_deciding(sections: dict[str, Any]) -> None:
    for name in ("implied", "contradicted"):
        section = {**sections[name], "independent_check": "rejected"}
        check = claim_check_result(section, subject_id="h", reviewer_id="mech")
        assert check.status == "blocked" and check.abstention_reasons == ["audit_rejected"]
        assert _decision(check).outcome == "blocked"


@pytest.fixture(scope="module")
def physics_stages() -> dict[str, dict[str, Any]]:
    state = _flat_state(_physics_hypothesis())
    plan = _physics_plan(sensitivity=None, uncertainty=None).model_dump(mode="json")
    from tests.agents.execution_authorization import stage_authorization

    granted = stage_authorization(state["question"])
    return {
        "evaluated": run_physics_stage(state, plan, evidence_ids={_PHYSICS_REFERENCE}, **granted)["physics"],
        "rejected": run_physics_stage(state, plan, evidence_ids={"other_chunk"}, **granted)["physics"],
    }


def test_an_audited_simulation_never_supports_or_validates_the_hypothesis(physics_stages: dict[str, Any]) -> None:
    physics = physics_stages["evaluated"]
    assert physics["status"] == "evaluated" and physics["audit"]["status"] == "matched"
    check = simulation_check_result(physics, subject_id="h", reviewer_id="mech")
    assert check.status == "inconclusive" and check.abstention_reasons == ["prediction_not_compared"]
    assert check.evidence_kind == "simulated_performance" and check.scope.covers_subject is False
    assert check.provenance[0].fingerprint == physics["computation_request_fingerprint"]
    record = _decision(check, required="empirical")
    assert record.outcome == "inconclusive" and "empirical" in record.not_assessed


def test_refused_or_failed_computations_are_blocked(physics_stages: dict[str, Any]) -> None:
    refused = simulation_check_result(physics_stages["rejected"], subject_id="h", reviewer_id="mech")
    assert refused.status == "blocked" and refused.abstention_reasons == ["refused"]
    tampered = copy.deepcopy(physics_stages["evaluated"])
    tampered.update(status="failed", audit={"status": "rejected", "code": "observed_error"})
    assert simulation_check_result(tampered, subject_id="h", reviewer_id="mech").abstention_reasons == ["audit_rejected"]
    assert _decision(refused, required="simulated_performance").outcome == "blocked"


def test_two_domain_shapes_go_through_the_same_rules(sections: dict[str, Any], physics_stages: dict[str, Any]) -> None:
    claim = claim_check_result(sections["implied"], subject_id="h", reviewer_id="mech")
    simulation = simulation_check_result(physics_stages["evaluated"], subject_id="h", reviewer_id="mech")
    assert _decision(claim, simulation).outcome == "supported_within_scope"
    assert _decision(claim, simulation, required="simulated_performance").outcome == "inconclusive"


def test_graph_decides_a_claim_checked_hypothesis(monkeypatch: pytest.MonkeyPatch) -> None:
    hypothesis = _hypothesis(_REFERENCE, claim=HypothesisClaim(**_claim(reference="comparison_bounds@d2.1", high=16)))
    result, _ = _run(monkeypatch, _outputs(hypothesis, _computation_plan()))
    assert result["error"] is None and result["status"] == "completed"
    _question, decided = result["decision_records"]["decisions"]
    assert decided["subject"]["required_evidence"] == ["mathematical"]
    statuses = {check["evidence_kind"]: check["status"] for check in decided["checks"]}
    assert statuses == {"simulated_performance": "inconclusive", "mathematical": "passed"}
    assert decided["outcome"] == "supported_within_scope" and decided["maturity"] == "checked"
    assert decided["independent_support"] is True
    assert {"empirical", "simulated_performance"} <= set(decided["not_assessed"])
    assert [item["severity"] for item in decided["open_objections"]] == ["potential"]
    assert decided["established"] is False and decided["validated"] is False
    assert result["physics"]["experiment_execution_budget"] == 0 and result["physics"]["experiment_executed"] is False
    report = result["decision_report"]
    assert report["research_report_fingerprint"] == result["research_report"]["report_fingerprint"]
    assert [item["outcome"] for item in report["decisions"]] == [_question["outcome"], "supported_within_scope"]


def test_a_persisted_run_rebuilds_the_same_decisions_from_its_stored_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    hypothesis = _hypothesis(_REFERENCE, claim=HypothesisClaim(**_claim(reference="comparison_bounds@d2.1", high=16)))
    service = _graph_service()
    result, _ = _run(monkeypatch, _outputs(hypothesis, _computation_plan()), persistence=service, run_id="run-e1persist01")
    assert result["status"] == "completed"
    checkpoint_id = service.repository.get_run("run-e1persist01")["checkpoint_id"]
    stored = service.repository.load_checkpoint("run-e1persist01", checkpoint_id)
    assert stored["decision_evidence"]["physics"]["claim_check"]["independent_check"] == "matched"
    rebuilt = service.checkpoint_decisions(run_id="run-e1persist01", checkpoint_id=checkpoint_id)
    assert rebuilt["decision_records"]["source"] == "checkpoint"
    assert rebuilt["decision_records"]["decisions"] == result["decision_records"]["decisions"]
    assert rebuilt["decision_report"]["decisions"] == result["decision_report"]["decisions"]
