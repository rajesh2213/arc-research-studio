"""E1: field-neutral check results, the reviewer ledger, and decisions by 

Every input is built in the test or produced by existing deterministic code. Nothing calls a model,
the network, a database, or executes generated code.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from agents.decision_inputs import run_decisions
from agents.decision_record import (
    ArtifactRef,
    CheckerIdentity,
    CheckResult,
    CheckScope,
    DecisionRecord,
    DecisionSubject,
    Dependency,
    EvidenceItem,
    Objection,
    ReviewerLedger,
    classify_independence,
    decide,
    reviewer_entry,
)
from agents.evidence_judgement import EvidenceJudgement, verify_judgement
from science.independent_validation import canonical_fingerprint
from tests.agents.test_method_proposal import _QUICKSORT, _outputs, _run

_GENERATOR = [Dependency(kind="model", identity="model-a"), Dependency(kind="evidence_view", identity="retrieved_evidence")]


def _entry(reviewer_id: str, method: str, dependencies: list[Dependency], role: str = "validation") -> Any:
    return reviewer_entry(
        generator=_GENERATOR,
        reviewer_id=reviewer_id,
        role=role,
        method=method,
        implementation=dependencies[0].identity,
        outcome="reviewed",
        dependencies=dependencies,
    )


_LEDGER = ReviewerLedger(
    generator=_GENERATOR,
    entries=[
        _entry("recount", "mechanical", [Dependency(kind="implementation", identity="recount")], "mechanical_verifier"),
        _entry("judge", "model", _GENERATOR, "evidence"),
        _entry("critic", "model", _GENERATOR, "adversarial"),
        _entry("quotes", "mechanical", [Dependency(kind="implementation", identity="quote_match"), _GENERATOR[1]], "mechanical_verifier"),
        _entry("lab", "empirical", [Dependency(kind="specification", identity="assay protocol")]),
        _entry("referee", "human", [Dependency(kind="evidence_view", identity="manuscript")], "human"),
        _entry("other-model", "model", [Dependency(kind="model", identity="model-b"), _GENERATOR[1]], "evidence"),
    ],
)
_REVIEWER_FOR = {"mechanical": "recount", "model": "judge", "empirical": "lab", "human": "referee"}


def _subject(*kinds: str, subject_kind: str = "hypothesis") -> DecisionSubject:
    return DecisionSubject(
        subject_id="s1",
        kind=subject_kind,
        statement="The stated idea.",
        scope="The stated scope.",
        required_evidence=list(kinds or ("mathematical",)),
    )


def _check(
    check_id: str,
    status: str,
    *,
    kind: str = "mathematical",
    category: str = "mechanical",
    covers: bool = True,
    reasons: tuple[str, ...] = (),
    evidence: list[EvidenceItem] | None = None,
    reviewer: str | None = None,
    implementation: str = "checker",
) -> CheckResult:
    if evidence is None:
        verified_by = "quotes" if category == "model" else None
        evidence = {
            "passed": [EvidenceItem(reference=f"{check_id}-e", role="supports", detail="supporting item", verified_by=verified_by)],
            "failed": [EvidenceItem(reference=f"{check_id}-e", role="contradicts", detail="contradicting item")],
        }.get(status, [])
    if not reasons and status in ("inconclusive", "blocked"):
        reasons = ("insufficient_evidence",) if status == "inconclusive" else ("tool_failure",)
    return CheckResult(
        check_id=check_id,
        purpose="Check the idea.",
        subject_id="s1",
        status=status,
        category=category,
        evidence_kind=kind,
        scope=CheckScope(description="The checked range.", covers_subject=covers),
        evidence=evidence,
        provenance=[ArtifactRef(kind="record", reference=check_id, fingerprint=canonical_fingerprint(check_id))],
        abstention_reasons=list(reasons),
        checker=CheckerIdentity(implementation=implementation, version="1"),
        reviewer_id=reviewer or _REVIEWER_FOR[category],
    )


def _decide(subject: DecisionSubject, *checks: CheckResult, objections: list[Objection] | None = None) -> DecisionRecord:
    return decide(subject, list(checks), ledger=_LEDGER, objections=objections, provenance=[ArtifactRef(kind="run", reference="run-1")])


                                                                                        


@pytest.mark.parametrize(
    "change",
    [
        {"status": "passed", "evidence": []},
        {"status": "passed", "abstention_reasons": ["insufficient_evidence"]},
        {"status": "failed", "evidence": [], "counterexamples": []},
        {"status": "inconclusive", "abstention_reasons": []},
        {"status": "inconclusive", "abstention_reasons": ["tool_failure"]},
        {"status": "blocked", "abstention_reasons": ["insufficient_evidence"]},
        {"status": "blocked", "abstention_reasons": ["tool_failure", "tool_failure"]},
        {"status": "unknown"},
        {"category": "consensus"},
        {"evidence_kind": "plausibility"},
        {"provenance": []},
        {"established": True},
        {"subject_id": " "},
        {"extra": 1},
    ],
)
def test_invalid_check_results_are_rejected(change: dict[str, Any]) -> None:
    valid = _check("c1", "passed").model_dump()
    with pytest.raises(ValidationError):
        CheckResult.model_validate({**valid, **change})


def test_failed_differs_from_insufficient_evidence() -> None:
    with pytest.raises(ValidationError):
        _check("c1", "failed", evidence=[])
    failed = CheckResult.model_validate({**_check("c1", "failed").model_dump(), "evidence": [], "counterexamples": ["n = 4"]})
    insufficient = _check("c2", "inconclusive")
    assert _decide(_subject(), failed).outcome == "refuted"
    assert _decide(_subject(), insufficient).outcome == "inconclusive"


                                                                           


def test_supported_within_scope_needs_every_required_check_to_pass_and_cover_the_subject() -> None:
    record = _decide(_subject(), _check("c1", "passed"))
    assert record.outcome == "supported_within_scope"
    assert record.deciding_checks == ["c1"] and record.scope_covers_subject is True
    assert record.maturity == "checked" and record.independent_support is True
    assert record.established is False and record.validated is False
    assert "mathematical" not in record.not_assessed and "empirical" in record.not_assessed


def test_refutation_beats_passing_checks_and_endorsements() -> None:
    record = _decide(
        _subject("mathematical"),
        _check("endorse", "passed", category="model"),
        _check("referee", "passed", category="human"),
        _check("witness", "failed"),
    )
    assert record.outcome == "refuted" and record.deciding_checks == ["witness"]
    assert {tuple(item.check_ids) for item in record.disagreements} == {("endorse", "witness"), ("referee", "witness")}
    assert any("outweighs" in line for line in record.rationale)
    assert record.maturity == "candidate"


def test_a_model_verdict_against_the_idea_is_an_objection_not_a_refutation() -> None:
    lone = _decide(_subject(), _check("judge-no", "failed", category="model"))
    assert lone.outcome == "inconclusive"
    assert any("objection, not a refutation" in line for line in lone.limitations)
    disputed = _decide(_subject(), _check("recount", "passed"), _check("judge-no", "failed", category="model"))
    assert disputed.outcome == "conflicting" and disputed.deciding_checks == ["judge-no"]
    assert [item.check_ids for item in disputed.disagreements] == [["recount", "judge-no"]]


def test_conflicting_evidence_on_a_required_kind_is_conflicting() -> None:
    conflict = _check("lit", "inconclusive", kind="literature_support", category="model", reasons=("conflicting_evidence",))
    record = _decide(_subject("literature_support", subject_kind="question"), conflict, _check("lit-2", "passed", kind="literature_support", category="model"))
    assert record.outcome == "conflicting" and record.deciding_checks == ["lit"]
    assert record.maturity is None


def test_a_blocked_required_check_blocks_the_decision() -> None:
    record = _decide(_subject(), _check("c1", "passed"), _check("c2", "blocked", reasons=("audit_rejected",)))
    assert record.outcome == "blocked" and record.deciding_checks == ["c2"]
    assert "audit_rejected" in record.rationale[0]


def test_a_blocked_check_of_a_kind_not_required_is_only_listed() -> None:
    record = _decide(_subject(), _check("c1", "passed"), _check("sim", "blocked", kind="simulated_performance", reasons=("unsupported",)))
    assert record.outcome == "supported_within_scope"
    assert [check.check_id for check in record.checks if check.status == "blocked"] == ["sim"]


def test_a_computation_never_implies_empirical_validity() -> None:
    record = _decide(_subject("empirical"), _check("sim", "passed", kind="simulated_performance"))
    assert record.outcome == "promising_but_unvalidated"
    assert "empirical" in record.not_assessed and "simulated_performance" not in record.not_assessed
    assert record.rationale[0] == "No empirical check ran, so the idea is not validated."


def test_missing_evidence_is_never_positive() -> None:
    empty = _decide(_subject("literature_support", subject_kind="question"))
    assert empty.outcome == "inconclusive" and empty.rationale == ["No literature_support check ran."]
    assert empty.deciding_checks == [] and empty.independent_support is False
    unrelated_inconclusive = _decide(_subject("empirical"), _check("c1", "inconclusive", kind="mathematical"))
    assert unrelated_inconclusive.outcome == "inconclusive"


def test_a_scope_narrower_than_the_claim_is_not_support() -> None:
    record = _decide(_subject(), _check("finite", "passed", covers=False))
    assert record.outcome == "inconclusive" and record.scope_covers_subject is False
    assert record.rationale == ["Passing checks cover less than the subject's scope."]
    assert record.maturity == "candidate"
    out_of_scope = _decide(_subject(), _check("other", "inconclusive", reasons=("out_of_scope",)))
    assert out_of_scope.outcome == "inconclusive"


def test_a_model_pass_counts_only_with_mechanically_verified_evidence() -> None:
    unverified = [EvidenceItem(reference="chunk-1", role="supports", detail="quote")]
    subject = _subject("literature_support", subject_kind="question")
    assert _decide(subject, _check("lit", "passed", kind="literature_support", category="model", evidence=unverified)).outcome == "inconclusive"
    assert _decide(subject, _check("lit", "passed", kind="literature_support", category="model")).outcome == "supported_within_scope"


def test_demonstrated_objections_hold_back_support_and_potential_ones_do_not() -> None:
    demonstrated = Objection(objection_id="o1", reviewer_id="critic", statement="Shown flaw.", severity="demonstrated")
    potential = Objection(objection_id="o2", reviewer_id="critic", statement="Possible flaw.", severity="potential")
    held = _decide(_subject(), _check("c1", "passed"), objections=[demonstrated])
    assert held.outcome == "inconclusive" and "Open demonstrated objection o1." in held.rationale
    assert held.open_objections == [demonstrated]
    assert _decide(_subject(), _check("c1", "passed"), objections=[potential]).outcome == "supported_within_scope"
    assert _decide(_subject("empirical"), _check("s", "passed", kind="simulated_performance"), objections=[demonstrated]).outcome == "inconclusive"


@pytest.mark.parametrize(
    ("higher", "lower", "expected"),
    [
        ("blocked", "refuted", "blocked"),
        ("refuted", "conflicting", "refuted"),
        ("conflicting", "supported", "conflicting"),
        ("supported", "inconclusive", "supported_within_scope"),
    ],
)
def test_precedence_edges(higher: str, lower: str, expected: str) -> None:
    builders = {
        "blocked": lambda: [_check("b", "blocked")],
        "refuted": lambda: [_check("r", "failed")],
        "conflicting": lambda: [_check("x", "inconclusive", reasons=("conflicting_evidence",))],
        "supported": lambda: [_check("p", "passed")],
        "inconclusive": lambda: [_check("i", "inconclusive", kind="software")],
    }
    record = _decide(_subject(), *builders[higher](), *builders[lower]())
    assert record.outcome == expected


def test_promising_beats_inconclusive_only_without_any_open_problem() -> None:
    subject = _subject("mathematical", "empirical")
    assert _decide(subject, _check("p", "passed")).outcome == "promising_but_unvalidated"
    assert _decide(subject, _check("p", "passed"), _check("i", "inconclusive")).outcome == "inconclusive"
    model_failure = _check("no", "failed", kind="software", category="model")
    assert _decide(subject, _check("p", "passed"), model_failure).outcome == "inconclusive"


                                                                                             


def test_decisions_trace_to_fingerprinted_checks_and_provenance() -> None:
    record = _decide(_subject(), _check("c1", "passed"), _check("c2", "inconclusive", kind="software"))
    assert set(record.deciding_checks) <= {check.check_id for check in record.checks}
    assert record.check_fingerprints == {check.check_id: check.fingerprint() for check in record.checks}
    assert all(check.provenance for check in record.checks) and record.provenance[0].reference == "run-1"
    assert {entry.reviewer_id for entry in record.ledger.entries} == {"recount"}
    assert DecisionRecord.model_validate(record.model_dump(mode="json")) == record


@pytest.mark.parametrize(
    "tamper",
    [
        lambda d: d.update(outcome="supported_within_scope"),
        lambda d: d.update(maturity="checked"),
        lambda d: d.update(independent_support=True),
        lambda d: d["checks"][0].update(status="passed", abstention_reasons=[], evidence=[{"reference": "x", "role": "supports", "detail": "y", "verified_by": None}]),
        lambda d: d["ledger"]["entries"][0].update(independence="not_independent"),
        lambda d: d.update(validated=True),
        lambda d: d["checks"][0]["findings"].append("Edited after the decision."),
    ],
)
def test_declared_outcomes_and_altered_checks_are_rejected(tamper: Any) -> None:
    record = _decide(_subject(), _check("c1", "inconclusive"), objections=[Objection(objection_id="o", reviewer_id="critic", statement="s", severity="potential")])
    dumped = record.model_dump(mode="json")
    tamper(dumped)
    with pytest.raises(ValidationError):
        DecisionRecord.model_validate(dumped)


def test_checks_must_match_the_subject_reviewer_and_method() -> None:
    other = CheckResult.model_validate({**_check("c1", "passed").model_dump(), "subject_id": "s2"})
    with pytest.raises(ValueError, match="is about s2"):
        _decide(_subject(), other)
    with pytest.raises(ValueError, match="not in the ledger"):
        _decide(_subject(), _check("c1", "passed", reviewer="ghost"))
    with pytest.raises(ValueError, match="category differs"):
        _decide(_subject(), _check("c1", "passed", category="mechanical", reviewer="judge"))
    model_verified = [EvidenceItem(reference="q", role="supports", detail="q", verified_by="other-model")]
    with pytest.raises(ValueError, match="model cannot verify"):
        _decide(_subject(), _check("c1", "passed", category="model", evidence=model_verified))
    with pytest.raises(ValueError, match="duplicate check id"):
        _decide(_subject(), _check("c1", "passed"), _check("c1", "passed"))


def test_evidence_semantics_do_not_depend_on_checker_or_reviewer_names() -> None:
    renamed = ReviewerLedger(
        generator=_GENERATOR,
        entries=[_entry("zzz", "mechanical", [Dependency(kind="implementation", identity="anything")])],
    )
    for implementation, reviewer, ledger in (("claim_checker", "recount", _LEDGER), ("field_survey", "zzz", renamed)):
        checks = [_check("a", "passed", implementation=implementation, reviewer=reviewer), _check("b", "failed", implementation=implementation, reviewer=reviewer)]
        record = decide(_subject(), checks, ledger=ledger, provenance=[ArtifactRef(kind="run", reference="r")])
        assert record.outcome == "refuted"


                                                                                  


def test_the_same_model_is_never_independent_of_the_generator() -> None:
    assert _LEDGER.entry("judge").independence == "not_independent"
    assert _LEDGER.entry("critic").independence == "not_independent"
    assert "same model is the same reviewer" in _LEDGER.entry("critic").independence_basis[0]
    record = _decide(_subject("literature_support", subject_kind="question"), _check("lit", "passed", kind="literature_support", category="model"))
    assert record.outcome == "supported_within_scope" and record.independent_support is False
    assert "No reviewer independent of the generator supports this decision." in record.limitations


def test_independence_follows_shared_dependencies() -> None:
    assert _LEDGER.entry("other-model").independence == "partially_independent"
    assert _LEDGER.entry("quotes").independence == "partially_independent"
    assert _LEDGER.entry("recount").independence == "independent"
    assert _LEDGER.entry("lab").independence == "independent"
    reuse = classify_independence("mechanical", [Dependency(kind="implementation", identity="gen-code")], [Dependency(kind="implementation", identity="gen-code")])
    assert reuse[0] == "not_independent"
    fresh = classify_independence("model", [Dependency(kind="model", identity="model-b"), Dependency(kind="evidence_view", identity="quotes_only")], _GENERATOR)
    assert fresh[0] == "independent"
    with pytest.raises(ValueError, match="must name its model"):
        classify_independence("model", [Dependency(kind="evidence_view", identity="x")], _GENERATOR)


def test_independence_cannot_be_self_declared() -> None:
    dumped = _LEDGER.model_dump()
    dumped["entries"][1]["independence"] = "independent"
    with pytest.raises(ValidationError, match="does not follow"):
        ReviewerLedger.model_validate(dumped)
    with pytest.raises(ValidationError, match="duplicate reviewer"):
        ReviewerLedger(generator=_GENERATOR, entries=[_LEDGER.entries[0], _LEDGER.entries[0]])


def test_mechanical_and_model_review_stay_distinguishable() -> None:
    methods = {entry.reviewer_id: entry.method for entry in _LEDGER.entries}
    assert methods["recount"] == "mechanical" and methods["judge"] == "model" and methods["referee"] == "human"


                                                                                                                        


def test_differently_shaped_domain_checks_use_the_same_rules() -> None:
    survey = _check(
        "survey",
        "failed",
        kind="empirical",
        category="empirical",
        evidence=[EvidenceItem(reference="dataset-2026-plot-7", role="contradicts", detail="Observed counts fall outside the predicted band.")],
        implementation="field_survey_comparison",
    )
    proof = _check("proof", "passed", kind="mathematical", implementation="proof_assistant_replay")
    ecology = _decide(_subject("empirical"), survey)
    mathematics = _decide(_subject("mathematical"), proof)
    assert ecology.outcome == "refuted" and mathematics.outcome == "supported_within_scope"
    both = _decide(_subject("mathematical", "empirical"), proof, survey)
    assert both.outcome == "refuted"


                                                                                            


_CHUNKS = [
    {"chunk_id": "a1", "paper_id": "paper_a", "text": "Low-rank adapters match full fine-tuning accuracy on the benchmark."},
    {"chunk_id": "b1", "paper_id": "paper_b", "text": "Low-rank adapters fall well short of full fine-tuning accuracy here."},
]


def _judged(*findings: dict[str, Any]) -> dict[str, Any]:
    return verify_judgement(
        EvidenceJudgement(findings=list(findings)),
        requirements=[item["requirement"] for item in findings],
        chunks=_CHUNKS,
        prior_queries=[],
        inspected_papers=[],
        max_actions=2,
    )


def _finding(requirement: str, status: str, *quotes: tuple[str, str, str]) -> dict[str, Any]:
    return {
        "requirement": requirement,
        "status": status,
        "evidence": [{"chunk_id": chunk, "quote": quote, "stance": stance} for chunk, quote, stance in quotes],
        "established": "What the quotes say.",
    }


_SUPPORT = ("a1", "match full fine-tuning accuracy", "supports")
_AGAINST = ("b1", "fall well short of full fine-tuning accuracy", "contradicts")


def _question(state: dict[str, Any], **flags: Any) -> dict[str, Any]:
    out = run_decisions({"question": "Do adapters match fine-tuning?", **state}, model_identity="model-a", judge_enabled=flags.get("judge", True))
    assert out["status"] == "decided"
    return out["decisions"][0]


def test_verified_quotes_feed_literature_checks() -> None:
    record = _question({"evidence_judgement": _judged(_finding("accuracy", "answered", _SUPPORT))})
    assert record["outcome"] == "supported_within_scope"
    [check] = record["checks"]
    assert check["category"] == "model" and check["status"] == "passed"
    assert check["evidence"][0]["verified_by"] == "quote_verifier"
    independence = {entry["reviewer_id"]: entry["independence"] for entry in record["ledger"]["entries"]}
    assert independence == {"evidence_judge": "not_independent", "quote_verifier": "partially_independent"}
    assert record["independent_support"] is False


def test_a_misquoted_answer_is_not_support() -> None:
    misquote = ("a1", "adapters exceed full fine-tuning accuracy", "supports")
    record = _question({"evidence_judgement": _judged(_finding("accuracy", "answered", misquote))})
    assert record["outcome"] == "inconclusive"
    assert record["checks"][0]["abstention_reasons"] == ["insufficient_evidence"]


def test_a_verified_two_paper_conflict_is_conflicting() -> None:
    record = _question({"evidence_judgement": _judged(_finding("accuracy", "answered", _SUPPORT, _AGAINST))})
    assert record["outcome"] == "conflicting"
    roles = sorted(item["role"] for item in record["checks"][0]["evidence"])
    assert roles == ["contradicts", "supports"]


def test_partial_evidence_on_one_requirement_holds_back_the_question() -> None:
    judged = _judged(_finding("accuracy", "answered", _SUPPORT), _finding("cost", "partial", ("a1", "Low-rank adapters match", "partially_supports")))
    assert _question({"evidence_judgement": judged})["outcome"] == "inconclusive"


def test_an_unavailable_judgement_blocks_and_a_disabled_judge_decides_nothing() -> None:
    unavailable = _question({"assessment": {"basis": "lexical_overlap", "judgement_unavailable": True}, "evidence_judgement": None})
    assert unavailable["outcome"] == "blocked" and unavailable["checks"][0]["abstention_reasons"] == ["tool_failure"]
    failed = _question({"error": "Insufficient evidence"})
    assert failed["outcome"] == "blocked"
    disabled = _question({"assessment": {"basis": "lexical_overlap"}}, judge=False)
    assert disabled["outcome"] == "inconclusive" and disabled["checks"] == []


def test_critique_weaknesses_become_objections_on_hypotheses() -> None:
    state = {
        "hypotheses": [{"kind": "proposed", "established": False, "record": {"hypothesis": "Adapters suffice."}}],
        "critique": {"weaknesses": [{"issue": "Shown flaw.", "severity": "demonstrated", "why_it_matters": "It matters."}], "counterexamples": [{"scenario": "Tiny data.", "why_it_challenges_hypothesis": "Overfits."}]},
    }
    out = run_decisions({"question": "q", **state}, model_identity="model-a", judge_enabled=False)
    hypothesis = out["decisions"][1]
    assert hypothesis["subject"]["required_evidence"] == ["empirical"]
    assert [item["severity"] for item in hypothesis["open_objections"]] == ["demonstrated", "potential"]
    assert hypothesis["outcome"] == "inconclusive" and hypothesis["maturity"] == "candidate"
    assert hypothesis["ledger"]["entries"][0]["independence"] == "not_independent"


# ---------------------------------------------------------------- graph compatibility


def test_plain_runs_end_with_decisions_and_keep_their_other_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    result, _model, _executor = _run(monkeypatch, _QUICKSORT, _outputs(_QUICKSORT), algorithm_computation=True)
    assert result["status"] == "completed" and result["follow_up_executed"] is False
    records = result["decision_records"]
    assert records["status"] == "decided"
    question, hypothesis = records["decisions"]
    assert question["outcome"] == "inconclusive" and question["checks"]
    assert {check["check_id"].split(":")[0] for check in question["checks"]} == {"claim_label"}
    assert all(check["category"] == "mechanical" and not check["scope"]["covers_subject"] for check in question["checks"])
    assert hypothesis["subject"]["subject_id"] == "hypothesis-1"
    [blocked] = hypothesis["checks"]
    assert blocked["evidence_kind"] == "simulated_performance" and blocked["abstention_reasons"] == ["unsupported"]
    assert hypothesis["outcome"] == "inconclusive"
    assert "Method proposal status: proposed." in hypothesis["limitations"]
    assert all(item["established"] is False and item["validated"] is False for item in records["decisions"])
    assert "decision_records" not in result["research_report"]
    body = {key: value for key, value in result["research_report"].items() if key != "report_fingerprint"}
    assert result["research_report"]["report_fingerprint"] == canonical_fingerprint(body)
    second, _model, _executor = _run(monkeypatch, _QUICKSORT, _outputs(_QUICKSORT), algorithm_computation=True)
    assert second["decision_records"] == records
