"""E1 integration: decision reports, claim labels, approval refusals, separating investigations, resume and checkpoints.

Inputs are built here or by existing deterministic code. Nothing calls a model or the network, connects to a
database server, or executes an experiment. Passing tests show the rules are applied, not that decisions are right.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from agents.decision_inputs import LEGACY_CHECKPOINT_NOTE, checkpoint_decisions, run_decisions
from agents.decision_record import DecisionRecord, EvidenceItem
from agents.decision_report import NON_CLAIM, OUTCOME_MEANINGS, render_decision_report
from agents.research_checkpoint import (
    CHECKPOINT_INCOMPATIBLE,
    RUN_NOT_RESUMABLE,
    MemoryCheckpointStore,
    checkpoint_fingerprint,
    decisions_from_checkpoint,
    resume_research,
    validate_checkpoint,
)
from science.independent_validation import canonical_fingerprint
from tests.agents.test_decision_record import _AGAINST, _SUPPORT, _check, _decide, _finding, _judged, _subject
from tests.agents.test_research_checkpoint import _Spy, _checkpoint, _decision, _pending, _state
from tests.agents.test_research_graph import _PLAN, _QUESTION, RecordingExecutor, _graph, _matching_retrieval, _research_tail
from tests.agents.test_research_refinement import _SYNTHESIS_WITH_AGREEMENT


def _records(*records: DecisionRecord, source: str = "graph") -> dict[str, Any]:
    return {"version": "e1.1", "status": "decided", "source": source, "decisions": [item.model_dump(mode="json") for item in records]}


_LITERATURE_CONFLICT = _check(
    "lit",
    "inconclusive",
    kind="literature_support",
    category="model",
    reasons=("conflicting_evidence",),
    evidence=[
        EvidenceItem(reference="a1", role="supports", detail="quote a", verified_by="quotes", source="paper_a"),
        EvidenceItem(reference="b1", role="contradicts", detail="quote b", verified_by="quotes", source="paper_b"),
    ],
)
_OUTCOME_CASES = {
    "supported_within_scope": lambda: _decide(_subject(), _check("c", "passed")),
    "refuted": lambda: _decide(_subject(), _check("c", "failed")),
    "promising_but_unvalidated": lambda: _decide(_subject("empirical"), _check("s", "passed", kind="simulated_performance")),
    "inconclusive": lambda: _decide(_subject(), _check("c", "inconclusive")),
    "conflicting": lambda: _decide(_subject("literature_support", subject_kind="question"), _LITERATURE_CONFLICT),
    "blocked": lambda: _decide(_subject(), _check("c", "blocked", reasons=("approval_refused",))),
}


                                                                                   


@pytest.mark.parametrize("outcome", sorted(_OUTCOME_CASES))
@pytest.mark.parametrize("lifecycle", ["completed", "limited", "failed", "rejected"])
def test_reports_render_every_outcome_for_every_terminal_lifecycle(outcome: str, lifecycle: str) -> None:
    record = _OUTCOME_CASES[outcome]()
    assert record.outcome == outcome
    report = render_decision_report(_records(record), status=lifecycle, lifecycle=lifecycle, stop_reason="why")
    [item] = report["decisions"]
    assert item["outcome"] == outcome and item["outcome_meaning"] == OUTCOME_MEANINGS[outcome]
    assert item["rationale"] == record.rationale and item["limitations"] == record.limitations
    assert [check["check_id"] for check in item["checks"]] == [check.check_id for check in record.checks]
    assert item["record_fingerprint"] == canonical_fingerprint(record.model_dump(mode="json"))
    assert report["established"] is False and report["validated"] is False
    assert report["lifecycle"] == lifecycle and report["run_note"].split()[0] in {"The", "An"}
    assert report["lines"][0].startswith(f"Run {lifecycle} (lifecycle {lifecycle}).")
    assert any(line.startswith(f"s1: {outcome}.") for line in report["lines"])
    assert report["lines"][-1] == NON_CLAIM
    body = {key: value for key, value in report.items() if key != "report_fingerprint"}
    assert report["report_fingerprint"] == canonical_fingerprint(body)


def test_a_checked_hypothesis_is_reported_as_checked_not_established() -> None:
    report = render_decision_report(_records(_OUTCOME_CASES["supported_within_scope"]()), status="completed", lifecycle="completed", stop_reason=None)
    [item] = report["decisions"]
    assert item["maturity"] == "checked" and "not validated, reproduced or established" in item["maturity_meaning"]
    assert "does not imply truth beyond that scope" in item["outcome_meaning"]
    assert not any("established finding" in line and "does not" not in line for line in report["lines"])


def test_unavailable_decisions_are_reported_without_implying_a_decision() -> None:
    report = render_decision_report(
        {"version": "e1.1", "status": "unavailable", "reason": "KeyError", "decisions": []},
        status="failed",
        lifecycle="failed",
        stop_reason="boom",
    )
    assert report["decisions"] == [] and "no decision is implied" in report["unavailable_reason"]
    assert report["lines"][1] == report["unavailable_reason"]


                                                                                                          


def test_check_status_scope_and_decision_outcome_are_distinct() -> None:
    narrow = _decide(_subject(), _check("c", "passed", covers=False))
    assert narrow.checks[0].status == "passed" and narrow.outcome == "inconclusive"
    unrequired = _decide(_subject(), _check("c", "passed"), _check("sim", "blocked", kind="simulated_performance"))
    assert unrequired.checks[1].status == "blocked" and unrequired.outcome == "supported_within_scope"
    model_no = _decide(_subject(), _check("m", "failed", category="model"))
    assert model_no.checks[0].status == "failed" and model_no.outcome == "inconclusive"
    domain_refusal = _decide(_subject(), _check("c", "blocked", reasons=("refused",)))
    assert domain_refusal.outcome == "blocked" and not domain_refusal.checks[0].counterexamples


                                                                                                     


def _hypothesis_state(**extra: Any) -> dict[str, Any]:
    return {
        "question": "q",
        "hypotheses": [{"kind": "proposed", "established": False, "record": {"hypothesis": "Adapters suffice."}}],
        **extra,
    }


def test_an_approval_refusal_blocks_and_is_never_a_refutation() -> None:
    rejected = {**_pending("experiment_execution", "act-step-experiment"), "status": "rejected"}
    out = run_decisions(_hypothesis_state(approval=rejected), model_identity="model-a", judge_enabled=False)
    hypothesis = out["decisions"][1]
    [check] = hypothesis["checks"]
    assert check["status"] == "blocked" and check["abstention_reasons"] == ["approval_refused"]
    assert check["category"] == "human" and check["evidence_kind"] == "empirical" and check["counterexamples"] == []
    assert hypothesis["outcome"] == "blocked" and hypothesis["outcome"] != "refuted"
    assert "not evidence for or against the hypothesis" in check["findings"][0]
    assert {entry["reviewer_id"]: entry["method"] for entry in hypothesis["ledger"]["entries"]} == {"approver": "human"}


def test_approval_outcomes_that_do_not_apply_are_limitations_only() -> None:
    approved = {**_pending("experiment_execution", "act-step-experiment"), "status": "approved"}
    out = run_decisions(_hypothesis_state(approval=approved), model_identity="model-a", judge_enabled=False)
    hypothesis = out["decisions"][1]
    assert hypothesis["checks"] == [] and hypothesis["outcome"] == "inconclusive"
    assert any("approved but not executed" in line for line in hypothesis["limitations"])
    refused_test = {**_pending(), "status": "rejected"}
    other = run_decisions(_hypothesis_state(approval=refused_test), model_identity="model-a", judge_enabled=False)["decisions"][1]
    assert other["checks"] == [] and any("says nothing about the hypothesis" in line for line in other["limitations"])
    rejected = {**_pending("experiment_execution", "act-step-experiment"), "status": "rejected"}
    claimed = _hypothesis_state(approval=rejected)
    claimed["hypotheses"][0]["record"]["claim"] = {"quantity": "q"}
    mathematical = run_decisions(claimed, model_identity="model-a", judge_enabled=False)["decisions"][1]
    assert mathematical["subject"]["required_evidence"] == ["mathematical"] and mathematical["checks"] == []
    assert mathematical["outcome"] == "inconclusive"
    assert any("says nothing about the hypothesis" in line for line in mathematical["limitations"])
    pending = run_decisions(_hypothesis_state(approval=_pending("experiment_execution")), model_identity="model-a", judge_enabled=False)
    assert pending["decisions"][1]["checks"] == [] and pending["decisions"][1]["limitations"] == []


def _labelled(status: str, supporting: list[str], contradicting: list[str]) -> dict[str, Any]:
    return {
        "claim_id": "claim-001",
        "text": "LoRA reduces trainable parameters.",
        "support_status": status,
        "supporting_references": supporting,
        "contradicting_references": contradicting,
        "unresolved_references": [],
        "cited_references": supporting + contradicting,
        "basis": "fixture",
        "verification": {"supported": "quoted_in_source", "contested": "negation_polarity"}.get(status, "citation_only"),
    }


@pytest.mark.parametrize(
    ("status", "supporting", "contradicting", "check_status", "reasons"),
    [
        ("supported", ["lora_2021_chunk_001"], [], "passed", []),
        ("contested", ["lora_2021_chunk_001"], ["qlora_2023_chunk_001"], "inconclusive", ["conflicting_evidence"]),
        ("contested", [], ["qlora_2023_chunk_001"], "inconclusive", ["insufficient_evidence"]),
        ("insufficient", [], [], "inconclusive", ["insufficient_evidence"]),
    ],
)
def test_claim_labels_map_to_mechanical_checks(status: str, supporting: list[str], contradicting: list[str], check_status: str, reasons: list[str]) -> None:
    state = {**_state(), "claims": [_labelled(status, supporting, contradicting)]}
    question = run_decisions(state, model_identity="model-a", judge_enabled=False)["decisions"][0]
    [check] = question["checks"]
    assert (check["status"], check["abstention_reasons"]) == (check_status, reasons)
    assert check["category"] == "mechanical" and check["scope"]["covers_subject"] is False
    assert {item["source"] for item in check["evidence"]} <= {"lora_2021", "qlora_2023"}
    assert question["outcome"] != "refuted"


                                                                                            


def test_a_verified_two_source_conflict_gets_a_separating_investigation() -> None:
    record = _OUTCOME_CASES["conflicting"]()
    [proposal] = record.separating_investigations
    assert proposal.check_id == "lit" and proposal.sources == ["paper_a", "paper_b"] and proposal.executed is False
    assert [item.label for item in proposal.interpretations] == ["supporting_side", "contradicting_side", "scope_difference"]
    assert all(item.favored_if for item in proposal.interpretations)
    assert "paper_a" in proposal.investigation and "paper_b" in proposal.investigation
    assert "runs no computation, model call or experiment" in proposal.why_inexpensive
    assert record.investigation_note is None


def test_judgement_conflicts_carry_their_papers_into_the_proposal() -> None:
    judged = _judged(_finding("accuracy", "answered", _SUPPORT, _AGAINST))
    question = run_decisions({"question": "q", "evidence_judgement": judged}, model_identity="m", judge_enabled=True)["decisions"][0]
    assert question["outcome"] == "conflicting"
    assert question["separating_investigations"][0]["sources"] == ["paper_a", "paper_b"]


@pytest.mark.parametrize(
    ("checks", "fragment"),
    [
        (
            lambda: [_check("x", "inconclusive", kind="literature_support", category="model", reasons=("conflicting_evidence",))],
            "no verified evidence from distinct sources on both sides",
        ),
        (
            lambda: [
                _check(
                    "x",
                    "inconclusive",
                    kind="literature_support",
                    category="model",
                    reasons=("conflicting_evidence",),
                    evidence=[
                        EvidenceItem(reference="a1", role="supports", detail="q", source="paper_a"),
                        EvidenceItem(reference="b1", role="contradicts", detail="q", source="paper_b"),
                    ],
                )
            ],
            "no verified evidence from distinct sources on both sides",
        ),
        (
            lambda: [
                _check(
                    "x",
                    "inconclusive",
                    kind="literature_support",
                    category="model",
                    reasons=("conflicting_evidence",),
                    evidence=[
                        EvidenceItem(reference="a1", role="supports", detail="q", verified_by="quotes", source="paper_a"),
                        EvidenceItem(reference="b1", role="contradicts", detail="q", source="paper_b"),
                    ],
                )
            ],
            "no verified evidence from distinct sources on both sides",
        ),
        (
            lambda: [
                _check(
                    "x",
                    "inconclusive",
                    kind="empirical",
                    category="empirical",
                    reasons=("conflicting_evidence",),
                    evidence=[
                        EvidenceItem(reference="d1", role="supports", detail="d", source="site_a"),
                        EvidenceItem(reference="d2", role="contradicts", detail="d", source="site_b"),
                    ],
                )
            ],
            "empirical has no permitted investigation capability",
        ),
    ],
)
def test_no_proposal_is_invented_when_none_is_defensible(checks: Any, fragment: str) -> None:
    kind = checks()[0].evidence_kind
    record = _decide(_subject(kind), *checks())
    assert record.outcome == "conflicting" and record.separating_investigations == []
    assert record.investigation_note is not None and fragment in record.investigation_note


def test_a_model_verdict_disagreement_gets_no_proposal() -> None:
    record = _decide(_subject(), _check("recount", "passed"), _check("judge-no", "failed", category="model"))
    assert record.outcome == "conflicting" and record.separating_investigations == []
    assert "recount and judge-no" in record.investigation_note


def test_a_proposal_cannot_be_dropped_or_added_by_editing_the_record() -> None:
    dumped = _OUTCOME_CASES["conflicting"]().model_dump(mode="json")
    dropped = json.loads(json.dumps(dumped))
    dropped["separating_investigations"] = []
    with pytest.raises(ValidationError):
        DecisionRecord.model_validate(dropped)
    added = _OUTCOME_CASES["inconclusive"]().model_dump(mode="json")
    added["separating_investigations"] = dumped["separating_investigations"]
    with pytest.raises(ValidationError):
        DecisionRecord.model_validate(added)


                                                                                


@pytest.mark.parametrize("outcome", sorted(_OUTCOME_CASES))
def test_decision_records_round_trip_through_json(outcome: str) -> None:
    record = _OUTCOME_CASES[outcome]()
    restored = DecisionRecord.model_validate(json.loads(json.dumps(record.model_dump(mode="json"))))
    assert restored == record and restored.fingerprint() == record.fingerprint()


                                                                                                      


def test_checkpoints_without_decision_evidence_keep_their_fingerprint_and_validate() -> None:
    legacy = _checkpoint()
    dumped = legacy.model_dump(mode="json")
    assert dumped["decision_evidence"] is None
    without = {key: value for key, value in dumped.items() if key != "decision_evidence"}
    assert validate_checkpoint(without).fingerprint == legacy.fingerprint == checkpoint_fingerprint(without)


def test_stored_decision_evidence_is_fingerprinted_and_checked() -> None:
    stored = {"version": 1, "model_identity": "m", "judge_enabled": False, "evidence_judgement": None, "judgement_unavailable": False, "physics": None}
    checkpoint = _checkpoint(state=_state(decision_evidence=stored))
    assert checkpoint.decision_evidence == stored and checkpoint.fingerprint != _checkpoint().fingerprint
    edited = checkpoint.model_dump(mode="json")
    edited["decision_evidence"]["model_identity"] = "other"
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        validate_checkpoint(edited)
    for physics in ({"experiment_executed": True}, {"hypothesis_established": True}, {"experiment_execution_budget": 1}):
        with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
            _checkpoint(state=_state(decision_evidence={**stored, "physics": physics}))
    with pytest.raises(ValueError, match=CHECKPOINT_INCOMPATIBLE):
        _checkpoint(state=_state(decision_evidence={**stored, "version": 2}))


def test_resuming_a_legacy_checkpoint_rebuilds_decisions_without_inventing_evidence() -> None:
    paused = _checkpoint(stage="gate", lifecycle="paused", approval=_pending("experiment_execution", "act-step-experiment"), run_id="run-e1legacy01")
    result = resume_research(paused, decision=_decision("experiment_execution", "act-step-experiment", "rejected", "decision-e1"), executor=_Spy())
    assert result["lifecycle"] == "rejected"
    records = result["decision_records"]
    assert records["status"] == "decided" and records["source"] == "checkpoint"
    question, hypothesis = records["decisions"]
    assert LEGACY_CHECKPOINT_NOTE in question["limitations"] and LEGACY_CHECKPOINT_NOTE in hypothesis["limitations"]
    assert not any(check["check_id"].startswith("evidence:") for check in question["checks"])
    assert question["outcome"] == "conflicting" and question["separating_investigations"][0]["sources"] == ["lora_2021", "qlora_2023"]
    assert hypothesis["outcome"] == "blocked" and hypothesis["checks"][0]["abstention_reasons"] == ["approval_refused"]
    assert {entry["reviewer_id"]: entry["independence"] for entry in hypothesis["ledger"]["entries"]}["approver"] == "independent"
    assert result["decision_report"]["lifecycle"] == "rejected" and result["decision_report"]["decision_source"] == "checkpoint"


def test_an_interrupted_resume_that_ends_gets_decisions() -> None:
    result = resume_research(_checkpoint(), executor=_Spy())
    assert result["lifecycle"] in {"completed", "limited"} and result["decision_records"]["status"] == "decided"


def test_graph_checkpoints_store_decision_evidence_and_resume_rebuilds_from_it(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryCheckpointStore()
    executor = RecordingExecutor(_matching_retrieval("We propose low-rank adaptation."))
    graph, _model = _graph(
        monkeypatch,
        [_PLAN, _SYNTHESIS_WITH_AGREEMENT(), *_research_tail("lora_2021_chunk_001")],
        executor,
        checkpoint_store=store,
        require_approval=True,
        run_id="run-e1graph001",
    )
    paused = graph.invoke({"question": _QUESTION})
    assert paused["status"] == "paused"
    assert paused.get("decision_records", {}).get("provisional") is True
    assert "Provisional decisions" in str(paused.get("decision_records", {}).get("note") or "")
    assert paused.get("decision_report") is not None
    stored = store.load(paused["run_id"], paused["saved_checkpoint_id"])
    assert stored.decision_evidence is not None and stored.decision_evidence["judge_enabled"] is False
    assert stored.decision_evidence["model_identity"]

    approved = resume_research(
        stored, store=store, decision=_decision("experiment_execution", paused["approval"]["action_id"], "approved", "decision-e1ok"), executor=_Spy()
    )
    assert approved["lifecycle"] == "limited" and approved["action_executed"] is False
    hypothesis = approved["decision_records"]["decisions"][1]
    assert hypothesis["outcome"] != "blocked" and all(check["abstention_reasons"] != ["approval_refused"] for check in hypothesis["checks"])
    assert any("approved but not executed" in line for line in hypothesis["limitations"])
    assert not any(LEGACY_CHECKPOINT_NOTE in line for line in hypothesis["limitations"])


def test_decisions_rebuild_from_a_terminal_checkpoint() -> None:
    store = MemoryCheckpointStore()
    paused = _checkpoint(stage="gate", lifecycle="paused", approval=_pending("experiment_execution", "act-step-experiment"), run_id="run-e1term001")
    result = resume_research(paused, store=store, decision=_decision("experiment_execution", "act-step-experiment", "rejected", "decision-e1t"), executor=_Spy())
    terminal = next(item for (run, _), item in store._items.items() if run == "run-e1term001")
    rebuilt = decisions_from_checkpoint(terminal)
    assert rebuilt["decision_records"] == result["decision_records"]
    with pytest.raises(ValueError, match=RUN_NOT_RESUMABLE):
        decisions_from_checkpoint(paused)


def test_checkpoint_decisions_use_stored_judgement_and_flag_nothing_when_it_is_present() -> None:
    judged = _judged(_finding("accuracy", "answered", _SUPPORT))
    stored = {"version": 1, "model_identity": "m", "judge_enabled": True, "evidence_judgement": judged, "judgement_unavailable": False, "physics": None}
    out = checkpoint_decisions({"question": "q"}, stored)
    assert out["decisions"][0]["outcome"] == "supported_within_scope"
    assert LEGACY_CHECKPOINT_NOTE not in out["decisions"][0]["limitations"]
    unavailable = checkpoint_decisions({"question": "q"}, {**stored, "evidence_judgement": None, "judgement_unavailable": True})
    assert unavailable["decisions"][0]["outcome"] == "blocked"
