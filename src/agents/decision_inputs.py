"""Build a run's decisions (E1) from the graph state it already produces.

Reads the verified evidence judgement, claim labels, hypotheses, critique, method proposal, approval
and computation records. Nothing here runs a check, calls a model or executes anything.
"""

from __future__ import annotations

from typing import Any

from agents.decision_record import (
    DECISION_RECORD_VERSION,
    ArtifactRef,
    CheckerIdentity,
    CheckResult,
    CheckScope,
    DecisionSubject,
    Dependency,
    EvidenceItem,
    Objection,
    ReviewerEntry,
    ReviewerLedger,
    decide,
    reviewer_entry,
)
from agents.evidence_judgement import JUDGEMENT_BASIS
from agents.evidence_refinement import extract_evidence_records
from science.decision_checks import claim_check_result, simulation_check_result
from science.independent_validation import canonical_fingerprint

EVIDENCE_VIEW = "retrieved_evidence"
DECISION_EVIDENCE_VERSION = 1
UNRECORDED_MODEL = "unrecorded_model"
LEGACY_CHECKPOINT_NOTE = (
    "This checkpoint stores no decision evidence (it predates E1), so the evidence judgement and computation checks "
    "are unavailable here; this decision rests only on the stored claims, hypotheses, critique and approval."
)
CONTESTED_LIMITATION = "Opposition is detected by negation polarity over shared words, not by a verified stance."
_ROLES = {"supports": "supports", "partially_supports": "supports", "contradicts": "contradicts", "does_not_answer": "context"}
_STATUS = {
    "answered": ("passed", []),
    "partial": ("inconclusive", ["insufficient_evidence"]),
    "conflicting": ("inconclusive", ["conflicting_evidence"]),
}


def decision_evidence(state: dict[str, Any], *, model_identity: str, judge_enabled: bool) -> dict[str, Any]:
    """The decision inputs a checkpoint does not otherwise hold, so a resumed or persisted run can rebuild its decisions."""
    assessment = state.get("assessment") if isinstance(state.get("assessment"), dict) else {}
    judgement = state.get("evidence_judgement")
    physics = state.get("physics")
    stored = {
        "version": DECISION_EVIDENCE_VERSION,
        "model_identity": model_identity,
        "judge_enabled": judge_enabled,
        "evidence_judgement": judgement if isinstance(judgement, dict) else None,
        "judgement_unavailable": bool(assessment.get("judgement_unavailable")),
        "physics": physics if isinstance(physics, dict) else None,
    }
    # Only present when the stage ran, so runs without it keep their checkpoint fingerprints.
    if isinstance(state.get("method_development"), dict):
        stored["method_development"] = state["method_development"]
    return stored


def checkpoint_decisions(state: dict[str, Any], stored: dict[str, Any] | None) -> dict[str, Any]:
    """Rebuild decisions from a checkpoint's state and its stored decision evidence; never invent what was not stored."""
    if not isinstance(stored, dict):
        rebuilt = {**state, "evidence_judgement": None, "physics": None, "assessment": None, "method_development": None}
        return run_decisions(rebuilt, model_identity=UNRECORDED_MODEL, judge_enabled=False, notes=[LEGACY_CHECKPOINT_NOTE], source="checkpoint")
    rebuilt = {
        **state,
        "evidence_judgement": stored.get("evidence_judgement"),
        "assessment": {"judgement_unavailable": bool(stored.get("judgement_unavailable"))},
        "physics": stored.get("physics"),
        "method_development": stored.get("method_development"),
    }
    return run_decisions(
        rebuilt,
        model_identity=str(stored.get("model_identity") or UNRECORDED_MODEL),
        judge_enabled=bool(stored.get("judge_enabled")),
        source="checkpoint",
    )


def run_decisions(
    state: dict[str, Any],
    *,
    model_identity: str,
    judge_enabled: bool,
    notes: list[str] | None = None,
    source: str = "graph",
) -> dict[str, Any]:
    """One decision for the question and one per proposed hypothesis."""
    generator = [Dependency(kind="model", identity=model_identity), Dependency(kind="evidence_view", identity=EVIDENCE_VIEW)]
    entries: dict[str, ReviewerEntry] = {}

    def reviewer(reviewer_id: str, **fields: Any) -> str:
        if reviewer_id not in entries:
            entries[reviewer_id] = reviewer_entry(generator=generator, reviewer_id=reviewer_id, **fields)
        return reviewer_id

    def judge() -> str:
        return reviewer(
            "evidence_judge",
            role="evidence",
            method="model",
            implementation=model_identity,
            outcome="Assessed each research requirement against retrieved passages.",
            dependencies=generator,
        )

    sources = _chunk_sources(state)
    question_checks = _judgement_checks(state, judge, reviewer, model_identity, judge_enabled, sources)
    question_checks += _claim_label_checks(state, reviewer, sources)
    hypothesis_inputs = _hypothesis_inputs(state, reviewer, model_identity)
    ledger = ReviewerLedger(generator=generator, entries=list(entries.values()))
    notes = list(notes or [])
    question = state.get("question") if isinstance(state.get("question"), str) and state["question"].strip() else "(no question)"
    decisions = [
        decide(
            DecisionSubject(
                subject_id="question",
                kind="question",
                statement=question,
                scope="The passages retrieved in this run.",
                required_evidence=["literature_support"],
            ),
            question_checks,
            ledger=ledger,
            limitations=notes,
            provenance=_provenance(state, ArtifactRef(kind="question", reference="question", fingerprint=canonical_fingerprint(question))),
        )
    ]
    for subject, checks, objections, limitations, artifact in hypothesis_inputs:
        decisions.append(
            decide(
                subject,
                checks,
                ledger=ledger,
                objections=objections,
                limitations=[*notes, *limitations],
                provenance=_provenance(state, artifact),
            )
        )
    return {
        "version": DECISION_RECORD_VERSION,
        "status": "decided",
        "source": source,
        "decisions": [record.model_dump(mode="json") for record in decisions],
    }


def _chunk_sources(state: dict[str, Any]) -> dict[str, str]:
    try:
        chunks = extract_evidence_records(state.get("evidence") or [], state.get("evidence_metadata") or [])["chunks"]
    except ValueError:
        return {}
    return {
        chunk["chunk_id"]: chunk["paper_id"]
        for chunk in chunks
        if isinstance(chunk.get("chunk_id"), str) and isinstance(chunk.get("paper_id"), str) and chunk["paper_id"].strip()
    }


def _provenance(state: dict[str, Any], source: ArtifactRef) -> list[ArtifactRef]:
    run_id = state.get("run_id")
    return [source, *([ArtifactRef(kind="run", reference=run_id)] if isinstance(run_id, str) and run_id.strip() else [])]


def _judgement_checks(
    state: dict[str, Any], judge: Any, reviewer: Any, model_identity: str, judge_enabled: bool, sources: dict[str, str]
) -> list[CheckResult]:
    judgement = state.get("evidence_judgement")
    checker = CheckerIdentity(implementation="evidence_judge_with_quote_verification", version=JUDGEMENT_BASIS)
    if not isinstance(judgement, dict) or judgement.get("basis") != JUDGEMENT_BASIS:
        if not judge_enabled:
            return []
        assessment = state.get("assessment") if isinstance(state.get("assessment"), dict) else {}
        if not (assessment.get("judgement_unavailable") or state.get("error")):
            return []
        cause = "The evidence judgement was unavailable." if assessment.get("judgement_unavailable") else f"The run failed: {state.get('error')}"
        return [
            CheckResult(
                check_id="evidence:unavailable",
                purpose="Judge what the retrieved passages establish for each research requirement.",
                subject_id="question",
                status="blocked",
                category="model",
                evidence_kind="literature_support",
                scope=CheckScope(description="The passages retrieved in this run.", covers_subject=True),
                findings=[cause],
                provenance=[ArtifactRef(kind="assessment", reference=str(assessment.get("basis") or "none"))],
                abstention_reasons=["tool_failure"],
                checker=checker,
                reviewer_id=judge(),
            )
        ]
    verifier = reviewer(
        "quote_verifier",
        role="mechanical_verifier",
        method="mechanical",
        implementation="evidence_judgement.verify_judgement",
        outcome="Kept only quotes found verbatim in a retrieved passage of the cited paper.",
        dependencies=[
            Dependency(kind="implementation", identity="evidence_judgement.verify_judgement"),
            Dependency(kind="evidence_view", identity=EVIDENCE_VIEW),
        ],
    )
    checks = []
    for finding in judgement.get("findings") or []:
        requirement = str(finding.get("requirement") or "").strip()
        if not requirement:
            continue
        status, reasons = _STATUS.get(finding.get("status"), ("inconclusive", ["insufficient_evidence"]))
        evidence = [
            EvidenceItem(
                reference=quote["chunk_id"],
                role=_ROLES[quote["stance"]],
                detail=quote["quote"],
                verified_by=verifier,
                source=quote.get("paper_id") or sources.get(quote["chunk_id"]),
            )
            for quote in finding.get("quotes") or []
        ]
        checks.append(
            CheckResult(
                check_id=f"evidence:{canonical_fingerprint(requirement)[:16]}",
                purpose=f"Judge whether the retrieved passages answer: {requirement}",
                subject_id="question",
                status=status,
                category="model",
                evidence_kind="literature_support",
                scope=CheckScope(description=f"Requirement '{requirement}' over the passages retrieved in this run.", covers_subject=True),
                findings=[text for text in [str(finding.get("established") or ""), *finding.get("notes", [])] if text.strip()],
                evidence=evidence,
                provenance=[ArtifactRef(kind="evidence_judgement_finding", reference=requirement, fingerprint=canonical_fingerprint(finding))],
                limitations=["Quote presence is verified mechanically; the stance of each quote is the model's judgement."],
                uncertainty=list(finding.get("missing_information") or []),
                abstention_reasons=reasons,
                checker=checker,
                reviewer_id=judge(),
            )
        )
    return checks


def _claim_label_checks(state: dict[str, Any], reviewer: Any, sources: dict[str, str]) -> list[CheckResult]:
    """Claim labels as mechanical checks: a verbatim quote supports; negation polarity against a quote conflicts."""
    claims = [item for item in state.get("claims") or [] if isinstance(item, dict) and item.get("claim_id") and item.get("text")]
    if not claims:
        return []
    labeler = reviewer(
        "claim_labeler",
        role="mechanical_verifier",
        method="mechanical",
        implementation="claim_evidence.assess_claims",
        outcome=f"Labelled {len(claims)} synthesized claims against the retrieved passages.",
        dependencies=[
            Dependency(kind="implementation", identity="claim_evidence.assess_claims"),
            Dependency(kind="evidence_view", identity=EVIDENCE_VIEW),
        ],
    )
    checks = []
    for claim in claims:
        status = claim.get("support_status")
        supporting = list(claim.get("supporting_references") or [])
        contradicting = list(claim.get("contradicting_references") or [])

        def items(references: list[str], role: str) -> list[EvidenceItem]:
            return [
                EvidenceItem(reference=reference, role=role, detail=f"{claim.get('verification')}: {reference}", source=sources.get(reference))
                for reference in references
            ]

        evidence = items(supporting, "supports") + items(contradicting, "contradicts")
        limitations = ["A label compares wording with retrieved passages; it does not show that the passage entails the claim."]
        if status == "supported" and supporting:
            outcome, reasons = "passed", []
        elif status == "contested" and supporting and contradicting:
            outcome, reasons = "inconclusive", ["conflicting_evidence"]
            limitations.append(CONTESTED_LIMITATION)
        else:
            outcome, reasons = "inconclusive", ["insufficient_evidence"]
            if contradicting:
                limitations.append(CONTESTED_LIMITATION)
            evidence += items(list(claim.get("unresolved_references") or []), "context")
        checks.append(
            CheckResult(
                check_id=f"claim_label:{claim['claim_id']}",
                purpose=f"Label whether the retrieved passages contain the synthesized claim: {claim['text']}",
                subject_id="question",
                status=outcome,
                category="mechanical",
                evidence_kind="literature_support",
                scope=CheckScope(description=f"Synthesized claim '{claim['text']}' over the passages retrieved in this run.", covers_subject=False),
                findings=[f"Label {status} ({claim.get('verification')})."],
                evidence=evidence,
                provenance=[ArtifactRef(kind="claim", reference=str(claim["claim_id"]), fingerprint=canonical_fingerprint(claim))],
                limitations=limitations,
                abstention_reasons=reasons,
                checker=CheckerIdentity(implementation="claim_evidence.assess_claims", version=str(claim.get("verification"))),
                reviewer_id=labeler,
            )
        )
    return checks


def _approval_inputs(state: dict[str, Any], reviewer: Any, subject_id: str, required: list[str]) -> tuple[list[CheckResult], list[str]]:
    """A refused experiment is a blocked empirical check; it is never evidence about the hypothesis."""
    approval = state.get("approval")
    if not isinstance(approval, dict) or approval.get("status") not in ("approved", "rejected"):
        return [], []
    action = str(approval.get("action_id") or "unknown_action")
    experiment = approval.get("action_type") == "experiment_execution"
    if approval["status"] == "approved":
        if not experiment:
            return [], []
        return [], [f"Experiment {action} was approved but not executed: the experiment-execution budget is zero, so no empirical check ran."]
    if not experiment or "empirical" not in required:
        return [], [f"Approval for {action} was refused; the action did not run and says nothing about the hypothesis."]
    approver = reviewer(
        "approver",
        role="human",
        method="human",
        implementation="approval gate",
        artifacts_reviewed=[action],
        outcome="Refused experiment execution.",
        dependencies=[Dependency(kind="evidence_view", identity="approval_request")],
    )
    check = CheckResult(
        check_id=f"approval:{action}",
        purpose="Run the proposed experiment that would test the hypothesis empirically.",
        subject_id=subject_id,
        status="blocked",
        category="human",
        evidence_kind="empirical",
        scope=CheckScope(description=f"The experiment proposed by task {approval.get('task_id')}.", covers_subject=False),
        findings=["Execution was refused at the approval gate. No experiment ran, so this is not evidence for or against the hypothesis."],
        provenance=[ArtifactRef(kind="approval", reference=action, fingerprint=canonical_fingerprint(approval))],
        abstention_reasons=["approval_refused"],
        checker=CheckerIdentity(implementation="approval gate", version="b5"),
        reviewer_id=approver,
    )
    return [check], []


def _hypothesis_inputs(state: dict[str, Any], reviewer: Any, model_identity: str) -> list[tuple[Any, ...]]:
    from agents.method_stage import _active_proposed_hypotheses

    items = _active_proposed_hypotheses(state.get("hypotheses"))
    objections = _objections(state, reviewer, model_identity)
    proposal = (state.get("research_task_plan") or {}).get("method_proposal") if isinstance(state.get("research_task_plan"), dict) else None
    limitations = [f"Method proposal status: {proposal['status']}."] if isinstance(proposal, dict) and proposal.get("status") else []
    stage = state.get("method_development")
    if isinstance(stage, dict):
        result = f"outcome {stage['outcome']}" if stage.get("outcome") else f"unavailable ({stage.get('reason')})"
        limitations.append(
            f"Method development {result}. Candidate decisions are reported separately; selecting a candidate is not "
            "evidence that this hypothesis holds."
        )
    physics = state.get("physics") if isinstance(state.get("physics"), dict) else None
    inputs = []
    for index, item in enumerate(items):
        record = item["record"]
        subject_id = f"hypothesis-{index + 1}"
        claim = record.get("claim")
        subject = DecisionSubject(
            subject_id=subject_id,
            kind="hypothesis",
            statement=str(record.get("hypothesis") or "(empty hypothesis)"),
            scope="Its stated structured claim." if claim else "As stated, under its listed assumptions.",
            required_evidence=["mathematical"] if claim else ["empirical"],
        )
        checks: list[CheckResult] = []
        # The computation stage plans from the first hypothesis only.
        if index == 0 and physics is not None and physics.get("status") != "not_run":
            checks.append(simulation_check_result(physics, subject_id=subject_id, reviewer_id=_computation_reviewer(physics, reviewer)))
            section = physics.get("claim_check")
            if isinstance(section, dict) and isinstance(section.get("record"), dict):
                checks.append(claim_check_result(section, subject_id=subject_id, reviewer_id=_claim_reviewer(section, reviewer)))
        refused, approval_notes = _approval_inputs(state, reviewer, subject_id, list(subject.required_evidence))
        source = ArtifactRef(kind="hypothesis", reference=subject_id, fingerprint=canonical_fingerprint(record))
        inputs.append((subject, checks + refused, objections, limitations + approval_notes, source))
    return inputs


def _computation_reviewer(physics: dict[str, Any], reviewer: Any) -> str:
    engine = str(physics.get("engine") or "registered_operation")
    return reviewer(
        "registered_computation",
        role="validation",
        method="mechanical",
        implementation=f"{engine} with independent recomputation",
        artifacts_reviewed=[str(physics.get("computation_result_id") or physics.get("status"))],
        outcome=f"Computation stage {physics.get('status')}.",
        dependencies=[Dependency(kind="implementation", identity=engine), Dependency(kind="specification", identity=f"operation {physics.get('operation')}")],
    )


def _claim_reviewer(section: dict[str, Any], reviewer: Any) -> str:
    record = section["record"]
    return reviewer(
        "claim_checker",
        role="mechanical_verifier",
        method="mechanical",
        implementation=f"claim_checker {record['version']} with audit_claim_check",
        artifacts_reviewed=[record["fingerprint"]],
        findings=[f"Outcome {record['outcome']}; independent audit {section.get('independent_check')}."],
        outcome=str(record["outcome"]),
        dependencies=[
            Dependency(kind="implementation", identity="claim_checker"),
            Dependency(kind="specification", identity=record["bound_reference"]["reference"]),
        ],
    )


def _objections(state: dict[str, Any], reviewer: Any, model_identity: str) -> list[Objection]:
    critique = state.get("critique")
    if not isinstance(critique, dict):
        return []
    weaknesses = [item for item in critique.get("weaknesses") or [] if isinstance(item, dict)]
    counterexamples = [item for item in critique.get("counterexamples") or [] if isinstance(item, dict)]
    if not (weaknesses or counterexamples):
        return []
    critic = reviewer(
        "critic",
        role="adversarial",
        method="model",
        implementation=model_identity,
        outcome=f"{len(weaknesses)} weaknesses and {len(counterexamples)} unchecked counterexample scenarios.",
        dependencies=[Dependency(kind="model", identity=model_identity), Dependency(kind="evidence_view", identity=EVIDENCE_VIEW)],
    )
    objections = [
        Objection(
            objection_id=f"weakness-{index + 1}",
            reviewer_id=critic,
            statement=f"{item.get('issue')} {item.get('why_it_matters')}",
            severity=item.get("severity") if item.get("severity") in ("demonstrated", "potential") else "potential",
        )
        for index, item in enumerate(weaknesses)
    ]
    objections += [
        Objection(
            objection_id=f"counterexample-{index + 1}",
            reviewer_id=critic,
            statement=f"{item.get('scenario')} {item.get('why_it_challenges_hypothesis')}",
            severity="potential",
        )
        for index, item in enumerate(counterexamples)
    ]
    return objections
