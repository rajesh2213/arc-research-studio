"""Bounded evidence recovery after the planned retrieval leaves requirements unresolved.

``build_recovery_plan`` turns each unresolved requirement into a gap. With a
verified evidence judgement (see ``agents.evidence_judgement``) the tasks are
the judge's checked next actions: a targeted or reformulated retrieval, a
retrieval aimed at a verified conflict, or an inspection of a retrieved
paper's catalog record. Without one, tasks are planner subquestions and the
question that have not been searched. ``run_recovery`` executes only those
tasks, through the same retrieval tools and refinement budget as refinement,
and reassesses after each one; with a judge it re-judges and replaces the
tasks it has not started. It never synthesizes, runs a method, or treats
retrieved text as validation of a hypothesis or method.
"""

from __future__ import annotations

from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agents.evidence_judgement import JUDGEMENT_BASIS, LEXICAL_BASIS, judged_assessment
from agents.evidence_refinement import assess_required_evidence, dedupe_chunks, extract_evidence_records
from agents.research_refinement import (
    RefinementPolicy,
    _budget_snapshot,
    _record,
    _restore_budget,
    retrieve_for_task,
)
from agents.research_schemas import ResearchTask
from retrieval.keyword_search import tokenize
from science.independent_validation import canonical_fingerprint

RECOVERY_VERSION = "g2"
RECOVERY_KIND = "evidence_recovery"
RECOVERY_REPORT_KIND = "evidence_recovery_report"
EVIDENCE_UNRESOLVED = "evidence_unresolved"
INSPECT_PREFIX = "inspect "
_TASK_PREFIX = "step-recover-"
_GAP_PREFIX = "evidence-gap-"
_MIN_TOKEN_LENGTH = 4
_TASK_EXTRAS = ("origin", "action", "paper_id", "rationale")

GapCondition = Literal[
    "not_searched",
    "retrieval_incomplete",
    "inadequate",
    "partial",
    "contradictory",
    "inconclusive",
    "unavailable",
    "needs_new_method_or_input",
]
RecoveryOutcome = Literal["pending", "recovered", "unresolved", "interrupted"]
RecoveryStop = Literal[
    "sufficient_evidence",
    "no_recovery_queries",
    "no_permitted_action",
    "recovery_tasks_exhausted",
    "maximum_rounds_reached",
    "budget_exhausted",
    "source_unavailable",
    "no_material_progress",
    "interrupted",
]
Judge = Callable[[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]], dict[str, Any]]

STOPPING_CONDITIONS = (
    "Every required evidence item is answered by a retrieved chunk (a verified quote when a judge is used).",
    "No ready recovery task remains, or the judge proposes no permitted action that could help.",
    "The refinement round, task, or planning budget is spent.",
    "A retrieval or source tool fails.",
    "Recovery tasks stop changing the evidence (the refinement stall limit).",
    "An interrupt is requested; the run stores a resumable checkpoint.",
)
FALLBACK = (
    "If evidence stays insufficient, the run stops as limited with stop reason evidence_unresolved. It reports "
    "each gap and its condition, and it does not synthesize, hypothesize, or run any method."
)
_CONDITION_TEXT = {
    "not_searched": "no query aimed at it has run yet",
    "retrieval_incomplete": "recovery tasks for it were planned but not run before the run stopped",
    "inadequate": "retrieved passages are on topic but do not answer it",
    "partial": "retrieved passages answer only part of it",
    "contradictory": "retrieved passages from different papers disagree about it",
    "inconclusive": "the retrieved passages do not settle it either way",
    "unavailable": "a retrieval or source tool failed while searching for it",
    "needs_new_method_or_input": "every derivable query found nothing; a new source, method, or human input is needed",
}
_STATUS_CONDITION = {
    "not_answered": "inadequate",
    "partial": "partial",
    "conflicting": "contradictory",
    "inconclusive": "inconclusive",
}


class EvidenceGap(BaseModel):
    """One required evidence item and why it is or is not covered."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str
    requirement: str
    status: Literal["open", "resolved"]
    condition: GapCondition | None = None
    why_it_matters: str
    queries: list[str] = Field(default_factory=list)
    found_chunk_ids: list[str] = Field(default_factory=list)
    covered_by: list[str] = Field(default_factory=list)
    judged_status: str | None = None
    established: str = ""
    missing_information: list[str] = Field(default_factory=list)
    supporting_references: list[str] = Field(default_factory=list)
    contradicting_references: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _condition_only_when_open(self) -> "EvidenceGap":
        if (self.status == "open") != (self.condition is not None):
            raise ValueError("an open gap has a condition and a resolved gap has none")
        if (self.status == "resolved") != bool(self.covered_by):
            raise ValueError("a gap is resolved exactly when a chunk covers it")
        if self.condition == "contradictory" and not (self.supporting_references and self.contradicting_references):
            raise ValueError("a contradictory gap names the passages on both sides")
        return self


class EvidenceRecoveryPlan(BaseModel):
    """A recovery plan and its outcome. Recovery retrieves evidence only; it validates nothing."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["evidence_recovery"]
    version: Literal["g2"]
    question: str
    research_plan: dict[str, Any]
    gather_queries: list[str]
    gather_rounds: int
    gaps: list[EvidenceGap] = Field(min_length=1)
    tasks: list[dict[str, Any]]
    permitted_task_types: list[Literal["retrieve_evidence", "investigate_gap"]]
    budget: dict[str, int]
    stopping_conditions: list[str] = Field(min_length=1)
    fallback: str
    outcome: RecoveryOutcome
    stop_reason: RecoveryStop | None = None
    next_step: str | None = None
    searched: list[dict[str, Any]] = Field(default_factory=list)
    contradictions: list[dict[str, Any]] = Field(default_factory=list)
    assessment_basis: Literal["lexical_overlap", "verified_judgement"] = LEXICAL_BASIS
    judgement: dict[str, Any] | None = None
    proposed_actions: list[dict[str, Any]] = Field(default_factory=list)
    rejected_actions: list[dict[str, Any]] = Field(default_factory=list)
    inspected: list[dict[str, Any]] = Field(default_factory=list)
    experiment_executed: Literal[False] = False
    hypotheses_established: Literal[False] = False
    method_validated: Literal[False] = False

    @field_validator("tasks")
    @classmethod
    def _recovery_tasks_only(cls, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        for task in tasks:
            fields = {key: value for key, value in task.items() if key not in _TASK_EXTRAS}
            ResearchTask.model_validate(fields)
            if task.get("origin") != RECOVERY_KIND:
                raise ValueError("a recovery plan holds only recovery tasks")
            retrieval = task.get("task_type") == "retrieve_evidence" and task.get("action", "retrieve") != "inspect_source"
            inspection = task.get("task_type") == "investigate_gap" and task.get("action") == "inspect_source"
            if not (retrieval or inspection):
                raise ValueError("a recovery task retrieves evidence or inspects a retrieved source")
        return tasks

    @model_validator(mode="after")
    def _consistent(self) -> "EvidenceRecoveryPlan":
        if (self.outcome == "pending") != (self.stop_reason is None):
            raise ValueError("only a pending recovery has no stop reason")
        open_gaps = [gap for gap in self.gaps if gap.status == "open"]
        if self.outcome == "recovered" and (open_gaps or self.stop_reason != "sufficient_evidence"):
            raise ValueError("a recovered plan covers every gap")
        if self.outcome == "unresolved" and (not open_gaps or not self.next_step):
            raise ValueError("an unresolved plan names an open gap and a next step")
        if (self.assessment_basis == JUDGEMENT_BASIS) != (self.judgement is not None):
            raise ValueError("a judged recovery keeps its verified judgement")
        return self


def build_recovery_plan(state: dict[str, Any], policy: RefinementPolicy, *, max_tasks: int) -> dict[str, Any]:
    """Gaps from the latest assessment; tasks from the verified judgement or from unsearched queries."""
    question = state.get("question")
    plan = state.get("plan")
    assessment = state.get("assessment")
    if not isinstance(question, str) or not isinstance(plan, dict) or not isinstance(assessment, dict):
        raise ValueError("recovery needs a question, a plan, and an assessment")
    missing = [item.strip() for item in assessment.get("missing") or [] if isinstance(item, str) and item.strip()]
    if not missing:
        raise ValueError("recovery needs an unresolved requirement")
    judgement = state.get("evidence_judgement")
    judged = isinstance(judgement, dict) and judgement.get("basis") == JUDGEMENT_BASIS
    gather_queries = [query for query in state.get("queries_run") or [] if isinstance(query, str)]
    gaps = [
        {
            "gap_id": f"{_GAP_PREFIX}{index:03d}",
            "requirement": requirement,
            "status": "open",
            "condition": "not_searched",
            "why_it_matters": f"The plan requires this evidence before synthesis: {requirement}",
        }
        for index, requirement in enumerate(missing, start=1)
    ]
    record = {
        "kind": RECOVERY_KIND,
        "version": RECOVERY_VERSION,
        "question": question,
        "research_plan": dict(plan),
        "gather_queries": gather_queries,
        "gather_rounds": _plain_round(state.get("round")),
        "gaps": gaps,
        "tasks": [],
        "permitted_task_types": ["retrieve_evidence", "investigate_gap"] if judged else ["retrieve_evidence"],
        "budget": _budget(policy, *_restore_budget(state)[:2]),
        "stopping_conditions": list(STOPPING_CONDITIONS),
        "fallback": FALLBACK,
        "outcome": "pending",
        "assessment_basis": JUDGEMENT_BASIS if judged else LEXICAL_BASIS,
        "judgement": judgement if judged else None,
        "proposed_actions": [],
        "rejected_actions": [],
    }
    if judged:
        _adopt_judgement(record, judgement, max_tasks)
    else:
        record["tasks"] = _lexical_tasks(question, plan, gaps, gather_queries, max_tasks)
    evidence = list(state.get("evidence") or [])
    metadata = list(state.get("evidence_metadata") or [])
    record["gaps"] = _classify(record, evidence, metadata, assessment)
    return EvidenceRecoveryPlan.model_validate(record).model_dump(mode="json")


def run_recovery(
    state: dict[str, Any],
    executor: Any,
    policy: RefinementPolicy,
    judge: Judge | None = None,
) -> dict[str, Any]:
    """Run ready recovery tasks until a stopping condition. Every attempt spends refinement budget."""
    recovery = EvidenceRecoveryPlan.model_validate(state.get("evidence_recovery")).model_dump(mode="json")
    tasks = [dict(task) for task in recovery["tasks"]]
    recovery["tasks"] = tasks
    requirements = list(recovery["research_plan"].get("required_evidence") or [])
    evidence = list(state.get("evidence") or [])
    metadata = list(state.get("evidence_metadata") or [])
    rounds_done, tasks_done, planning_used, stalls, history = _restore_budget(state)
    if recovery["judgement"] is None:
        judge = None

    def assess() -> dict[str, Any]:
        if recovery["judgement"] is not None:
            return judged_assessment(recovery["judgement"], rounds_completed=recovery["gather_rounds"])
        extracted = extract_evidence_records(evidence, metadata)
        return assess_required_evidence(
            requirements,
            dedupe_chunks(extracted["chunks"]),
            extracted["graph_quotes"],
            rounds_completed=recovery["gather_rounds"],
        )

    def stop(reason: str) -> dict[str, Any]:
        assessment = assess()
        if history and history[-1].get("phase") == RECOVERY_KIND and history[-1].get("stop_reason") is None:
            history[-1]["decision"] = "stop"
            history[-1]["stop_reason"] = reason
        recovery["outcome"] = {"sufficient_evidence": "recovered", "interrupted": "interrupted"}.get(reason, "unresolved")
        recovery["stop_reason"] = reason
        recovery["gaps"] = _classify(recovery, evidence, metadata, assessment)
        recovery["budget"] = _budget(policy, rounds_done, tasks_done)
        recovery["searched"] = searched_queries(evidence, metadata)
        recovery["inspected"] = inspected_sources(evidence, metadata)
        recovery["next_step"] = _next_step(recovery) if recovery["outcome"] == "unresolved" else None
        extracted = extract_evidence_records(evidence, metadata)
        update = {
            "evidence": evidence,
            "evidence_metadata": metadata,
            "chunks": dedupe_chunks(extracted["chunks"]),
            "graph_quotes": extracted["graph_quotes"],
            "assessment": assessment,
            "evidence_recovery": EvidenceRecoveryPlan.model_validate(recovery).model_dump(mode="json"),
            "refinement_history": history,
            "refinement_rounds": rounds_done,
            "refinement_budget_used": _budget_snapshot(history, rounds_done),
            "error": None,
        }
        update["evidence_judgement"] = recovery["judgement"]
        return update

    while True:
        if assess()["sufficient"]:
            return stop("sufficient_evidence")
        task = next(
            (
                item
                for item in tasks
                if item.get("status") == "ready" and int(item.get("attempts") or 0) < policy.max_task_attempts
            ),
            None,
        )
        if task is None:
            if any(item.get("attempts") for item in tasks):
                return stop("recovery_tasks_exhausted")
            return stop("no_permitted_action" if recovery["judgement"] is not None else "no_recovery_queries")
        if rounds_done >= policy.max_rounds:
            return stop("maximum_rounds_reached")
        if tasks_done >= policy.max_tasks or planning_used >= policy.max_planning_attempts:
            return stop("budget_exhausted")
        interrupt_after = state.get("interrupt_after_rounds")
        if isinstance(interrupt_after, int) and not isinstance(interrupt_after, bool) and 0 <= interrupt_after <= rounds_done:
            return stop("interrupted")
        before = _chunk_ids(evidence, metadata)
        before_status = _statuses(recovery["judgement"])
        recorded = len(metadata)
        if task.get("action") == "inspect_source":
            outcome, evidence, metadata, inspected_new = _inspect(task, evidence, metadata, executor, rounds_done + 1)
        else:
            outcome, evidence, metadata = retrieve_for_task(task, evidence, metadata, executor, rounds_done + 1)
            inspected_new = False
        for item in metadata[recorded:]:
            item["evidence_recovery"] = True
            item["task_id"] = task["task_id"]
        planning_used += 1
        rounds_done += 1
        tasks_done += 1
        task["attempts"] = int(task.get("attempts") or 0) + 1
        task["executed"] = False
        if outcome != "completed":
            task["status"] = "failed"
            history.append(_history(rounds_done, task, outcome, False, policy, tasks_done, planning_used, "stop", "source_unavailable"))
            return stop("source_unavailable")
        task["status"] = "completed"
        if judge is not None:
            try:
                verified = judge(evidence, metadata, recovery)
            except Exception:
                recovery["judgement"] = None
                recovery["assessment_basis"] = LEXICAL_BASIS
                judge = None
            else:
                recovery["judgement"] = verified
                _supersede(tasks)
                _adopt_judgement(recovery, verified, policy.max_tasks)
        progressed = bool(_chunk_ids(evidence, metadata) - before) or inspected_new or _statuses(recovery["judgement"]) != before_status
        stalls = 0 if progressed else stalls + 1
        stalled = stalls >= policy.max_stalls
        history.append(
            _history(
                rounds_done,
                task,
                outcome,
                progressed,
                policy,
                tasks_done,
                planning_used,
                "stop" if stalled else "continue",
                None,
            )
        )
        if stalled and not assess()["sufficient"]:
            return stop("no_material_progress")


def restore_recovery_state(checkpoint: Any) -> dict[str, Any]:
    """Graph state for resuming an interrupted recovery from its validated checkpoint."""
    recovery = EvidenceRecoveryPlan.model_validate(checkpoint.research_task_plan).model_dump(mode="json")
    recovery.update(outcome="pending", stop_reason=None, next_step=None)
    extracted = extract_evidence_records(checkpoint.evidence, checkpoint.evidence_metadata)
    restored = {
        "question": checkpoint.question,
        "run_id": checkpoint.run_id,
        "plan": recovery["research_plan"],
        "evidence": list(checkpoint.evidence),
        "evidence_metadata": list(checkpoint.evidence_metadata),
        "chunks": dedupe_chunks(extracted["chunks"]),
        "graph_quotes": extracted["graph_quotes"],
        "queries_run": list(recovery["gather_queries"]),
        "round": recovery["gather_rounds"],
        "evidence_recovery": EvidenceRecoveryPlan.model_validate(recovery).model_dump(mode="json"),
        "refinement_history": list(checkpoint.refinement_history),
        "refinement_rounds": checkpoint.budget_used["rounds"],
        "refinement_budget_used": dict(checkpoint.budget_used),
        "lifecycle": None,
        "stop_reason": None,
        "research_stop_reason": None,
    }
    if recovery["judgement"] is not None:
        restored["evidence_judgement"] = recovery["judgement"]
    return restored


def acknowledge_contradictions(recovery: dict[str, Any], claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Record contested claims found after recovery. Coverage does not settle a conflict."""
    record = dict(recovery)
    record["contradictions"] = [
        {
            "claim_id": claim.get("claim_id"),
            "text": claim.get("text"),
            "supporting_references": list(claim.get("supporting_references") or []),
            "contradicting_references": list(claim.get("contradicting_references") or []),
        }
        for claim in claims
        if isinstance(claim, dict) and claim.get("support_status") == "contested"
    ]
    return EvidenceRecoveryPlan.model_validate(record).model_dump(mode="json")


def recovery_findings(recovery: dict[str, Any]) -> list[str]:
    """Plain lines for a report's unresolved questions."""
    lines: list[str] = []
    for gap in recovery.get("gaps") or []:
        if gap.get("status") != "open":
            continue
        line = f"Evidence gap ({gap['condition']}): {gap['requirement']}. {_CONDITION_TEXT[gap['condition']].capitalize()}."
        if gap.get("condition") == "contradictory":
            line += f" Supporting {gap['supporting_references']}, contradicting {gap['contradicting_references']}."
        if gap.get("missing_information"):
            line += " Still unknown: " + "; ".join(gap["missing_information"]) + "."
        lines.append(line)
    lines += [
        f"Contested after evidence recovery: {item['claim_id']}. Supporting {item['supporting_references']}, "
        f"contradicting {item['contradicting_references']}."
        for item in recovery.get("contradictions") or []
    ]
    return lines


def recovery_report(state: dict[str, Any]) -> dict[str, Any]:
    """A report for a run that stopped because evidence stayed insufficient."""
    recovery = EvidenceRecoveryPlan.model_validate(state.get("evidence_recovery")).model_dump(mode="json")
    found = _found_ids(recovery["searched"])
    body = {
        "schema_version": 1,
        "kind": RECOVERY_REPORT_KIND,
        "question": recovery["question"],
        "outcome": recovery["outcome"],
        "stop_reason": recovery["stop_reason"],
        "assessment_basis": recovery["assessment_basis"],
        "searched": recovery["searched"],
        "inspected": recovery["inspected"],
        "found": {"chunk_ids": found},
        "gaps": recovery["gaps"],
        "tasks": [
            {key: task.get(key) for key in ("task_id", "action", "required_evidence", "status", "attempts")}
            for task in recovery["tasks"]
        ],
        "proposed_actions": [{**action, "executed": False} for action in recovery["proposed_actions"]],
        "budget": recovery["budget"],
        "unresolved_questions": recovery_findings(recovery),
        "next_step": recovery["next_step"],
        "conclusion": (
            "The question is unresolved. The evidence ARC could retrieve does not answer every requirement, so no "
            "synthesis, hypothesis, or method was produced, and nothing was validated."
        ),
        "hypothesis_established": False,
        "method_validated": False,
        "experiment_executed": False,
        "experiment_execution_budget": 0,
    }
    return {**body, "report_fingerprint": canonical_fingerprint(body)}


def recovery_summary(recovery: dict[str, Any]) -> dict[str, Any]:
    """The part of a recovery record a research report repeats."""
    return {
        key: recovery.get(key)
        for key in (
            "outcome",
            "stop_reason",
            "assessment_basis",
            "searched",
            "gaps",
            "contradictions",
            "budget",
            "method_validated",
        )
    }


def searched_queries(evidence: list[dict[str, Any]], metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each distinct query, its phase, and the chunk ids it returned."""
    returned = _chunks_by_query(evidence, metadata)
    rows: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for item in metadata:
        query = item.get("query") if isinstance(item, dict) else None
        if not isinstance(query, str) or item.get("inspected_paper"):
            continue
        phase = RECOVERY_KIND if item.get("evidence_recovery") else "gather"
        if (phase, _key(query)) in seen:
            continue
        seen.add((phase, _key(query)))
        rows.append({"query": query, "phase": phase, "found_chunk_ids": returned.get(_key(query), [])})
    return rows


def inspected_sources(evidence: list[dict[str, Any]], metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Catalog records fetched by source inspection. They are context, not chunk evidence."""
    rows: list[dict[str, Any]] = []
    for envelope, item in zip(evidence, metadata):
        if not isinstance(item, dict) or not item.get("inspected_paper"):
            continue
        result = envelope.get("result") if isinstance(envelope, dict) else None
        paper = result.get("paper") if isinstance(result, dict) and result.get("found") is True else None
        row = {"paper_id": item["inspected_paper"], "found": isinstance(paper, dict)}
        if isinstance(paper, dict):
            row.update({key: paper.get(key) for key in ("title", "abstract", "published_at") if isinstance(paper.get(key), str)})
        rows.append(row)
    return rows


def _adopt_judgement(record: dict[str, Any], judgement: dict[str, Any], max_tasks: int) -> None:
    """Turn the judge's checked actions into ready tasks; unexecutable proposals stay proposals."""
    tasks = record["tasks"]
    gap_ids = {_key(gap["requirement"]): gap["gap_id"] for gap in record["gaps"]}
    pending = [task for task in tasks if task.get("status") == "ready" and not task.get("attempts")]
    for action in judgement.get("actions") or []:
        if len(pending) >= max_tasks:
            break
        gap_id = gap_ids.get(_key(action.get("requirement")))
        if gap_id is None:
            continue
        task = _task(len(tasks) + 1, gap_id, action["requirement"], action)
        tasks.append(task)
        pending.append(task)
    known = {(item.get("action"), item.get("requirement")) for item in record["proposed_actions"]}
    for action in judgement.get("proposed") or []:
        if (action.get("action"), action.get("requirement")) not in known:
            record["proposed_actions"].append(dict(action))
    record["rejected_actions"] = record["rejected_actions"] + list(judgement.get("rejected") or [])


def _supersede(tasks: list[dict[str, Any]]) -> None:
    for task in tasks:
        if task.get("status") == "ready" and not task.get("attempts"):
            task["status"] = "blocked"


def _lexical_tasks(
    question: str,
    plan: dict[str, Any],
    gaps: list[dict[str, Any]],
    gather_queries: list[str],
    max_tasks: int,
) -> list[dict[str, Any]]:
    seen = {_key(query) for query in [*gather_queries, *(plan.get("search_queries") or [])] if isinstance(query, str)}
    candidates = [text for text in plan.get("subquestions") or [] if isinstance(text, str) and text.strip()]
    tasks: list[dict[str, Any]] = []
    for gap in gaps:
        wanted = _tokens(gap["requirement"])
        for query in [text for text in candidates if wanted & _tokens(text)] + [question]:
            if len(tasks) >= max_tasks or _key(query) in seen:
                continue
            seen.add(_key(query))
            action = {"action": "retrieve", "query": query.strip(), "rationale": "An unsearched planner query that names the requirement."}
            tasks.append(_task(len(tasks) + 1, gap["gap_id"], gap["requirement"], action))
    return tasks


def _task(number: int, gap_id: str, requirement: str, action: dict[str, Any]) -> dict[str, Any]:
    kind = action.get("action") or "retrieve"
    if kind == "inspect_source":
        paper = action["paper_id"]
        task = ResearchTask(
            task_id=f"{_TASK_PREFIX}{number:03d}",
            task_type="investigate_gap",
            description=f"Inspect the catalog record of retrieved paper {paper} for: {requirement}",
            purpose="Read what the source itself says it covers before searching again.",
            required_inputs=[paper],
            expected_outputs=["paper catalog record"],
            completion_criteria="The paper-details tool returns without failure; the evidence is re-judged afterwards.",
            required_evidence=[requirement],
            status="ready",
            gap_id=gap_id,
        ).model_dump()
        task["paper_id"] = paper
    else:
        query = action["query"]
        task = ResearchTask(
            task_id=f"{_TASK_PREFIX}{number:03d}",
            task_type="retrieve_evidence",
            description=f"Retrieve evidence for the unresolved requirement: {requirement}",
            purpose="Recover evidence that the planned searches did not find.",
            required_inputs=[query],
            expected_outputs=["retrieved chunk ids"],
            completion_criteria="The retrieval tools return without failure; coverage is reassessed afterwards.",
            required_evidence=[query],
            status="ready",
            gap_id=gap_id,
        ).model_dump()
    task["origin"] = RECOVERY_KIND
    task["action"] = kind
    task["rationale"] = str(action.get("rationale") or "")
    return task


def _inspect(
    task: dict[str, Any],
    evidence: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    executor: Any,
    refinement_round: int,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], bool]:
    paper = task["paper_id"]
    envelope = executor.execute("get_paper_details", {"paper_id": paper})
    if not isinstance(envelope, dict) or envelope.get("ok") is not True:
        return "failed", evidence, metadata, False
    result = envelope.get("result")
    if not isinstance(result, dict) or result.get("ok") is not True:
        return "failed", evidence, metadata, False
    found = result.get("found") is True and isinstance(result.get("paper"), dict)
    item = {
        "query": f"{INSPECT_PREFIX}{paper}",
        "round": refinement_round,
        "refinement_round": refinement_round,
        "inspected_paper": paper,
    }
    return "completed", evidence + [envelope], metadata + [item], found


def _classify(
    recovery: dict[str, Any],
    evidence: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    assessment: dict[str, Any],
) -> list[dict[str, Any]]:
    covered = {
        _key(item.get("requirement")): list(item.get("chunk_ids") or [])
        for item in assessment.get("covered") or []
        if isinstance(item, dict)
    }
    judgement = recovery.get("judgement")
    findings = {_key(item["requirement"]): item for item in (judgement or {}).get("findings") or []}
    returned = _chunks_by_query(evidence, metadata)
    gaps = []
    for gap in recovery["gaps"]:
        requirement = gap["requirement"]
        own = [task for task in recovery["tasks"] if task.get("gap_id") == gap["gap_id"]]
        queries = [query for query in recovery["gather_queries"] if _key(query) == _key(requirement)]
        queries += [task["required_evidence"][0] for task in own if task.get("attempts") and task.get("action") != "inspect_source"]
        found = list(dict.fromkeys(chunk for query in queries for chunk in returned.get(_key(query), [])))
        pending = any(task.get("status") == "ready" and not task.get("attempts") for task in own)
        finding = findings.get(_key(requirement))
        record: dict[str, Any] = {
            "gap_id": gap["gap_id"],
            "requirement": requirement,
            "why_it_matters": gap["why_it_matters"],
            "queries": queries,
            "found_chunk_ids": found,
        }
        if finding is not None:
            record.update(
                judged_status=finding["status"],
                established=finding["established"],
                missing_information=list(finding["missing_information"]),
                supporting_references=list(finding["supporting_references"]),
                contradicting_references=list(finding["contradicting_references"]),
                notes=list(finding["notes"]),
            )
        if covered.get(_key(requirement)):
            record.update(status="resolved", condition=None, covered_by=covered[_key(requirement)])
        else:
            if any(task.get("status") == "failed" for task in own):
                condition = "unavailable"
            elif finding is not None and finding["status"] in _STATUS_CONDITION:
                condition = _STATUS_CONDITION[finding["status"]]
            elif finding is not None:
                condition = "retrieval_incomplete" if pending else "needs_new_method_or_input"
            elif not queries:
                condition = "not_searched"
            elif pending:
                condition = "retrieval_incomplete"
            elif found:
                condition = "inadequate"
            else:
                condition = "needs_new_method_or_input"
            record.update(status="open", condition=condition, covered_by=[])
        gaps.append(record)
    return gaps


def _next_step(recovery: dict[str, Any]) -> str:
    open_gaps = [gap for gap in recovery["gaps"] if gap["status"] == "open"]

    def names(*conditions: str) -> str:
        return "; ".join(gap["requirement"] for gap in open_gaps if gap["condition"] in conditions)

    steps: list[str] = []
    if names("unavailable"):
        steps.append(f"Restore the retrieval source, then rerun recovery for: {names('unavailable')}.")
    if names("contradictory"):
        steps.append(
            "Sources disagree; compare the conditions behind the conflicting passages, or find a source that "
            f"reconciles them, for: {names('contradictory')}."
        )
    if names("retrieval_incomplete", "not_searched"):
        steps.append(
            "Recovery tasks remain unrun because the run stopped. A person may rerun with a larger refinement "
            f"budget for: {names('retrieval_incomplete', 'not_searched')}."
        )
    if names("partial"):
        unknown = [text for gap in open_gaps if gap["condition"] == "partial" for text in gap.get("missing_information") or []]
        detail = f" Still unknown: {'; '.join(unknown)}." if unknown else ""
        steps.append(f"Find evidence for the unanswered part of: {names('partial')}.{detail}")
    if names("needs_new_method_or_input"):
        steps.append(f"Add a source that covers, or ask a person to supply evidence for: {names('needs_new_method_or_input')}.")
    if names("inadequate", "inconclusive"):
        steps.append(
            "Reformulate the requirement or the subquestions; retrieved passages did not address: "
            f"{names('inadequate', 'inconclusive')}."
        )
    for action in recovery.get("proposed_actions") or []:
        steps.append(f"Proposed, not executed ({action['action']}): {action['rationale']}")
    return " ".join(steps)


def _history(
    round_number: int,
    task: dict[str, Any],
    outcome: str,
    progressed: bool,
    policy: RefinementPolicy,
    tasks_done: int,
    planning_used: int,
    decision: str,
    stop_reason: str | None,
) -> dict[str, Any]:
    record = _record(
        round_number,
        task,
        outcome,
        False,
        progressed,
        policy,
        round_number,
        tasks_done,
        planning_used,
        decision,
        stop_reason,
    )
    record["phase"] = RECOVERY_KIND
    record["action"] = task.get("action")
    return record


def _statuses(judgement: dict[str, Any] | None) -> list[tuple[str, str]]:
    return [(item["requirement"], item["status"]) for item in (judgement or {}).get("findings") or []]


def _budget(policy: RefinementPolicy, rounds_used: int, tasks_used: int) -> dict[str, int]:
    return {
        "max_rounds": policy.max_rounds,
        "max_tasks": policy.max_tasks,
        "rounds_used": rounds_used,
        "tasks_used": tasks_used,
        "rounds_remaining": max(policy.max_rounds - rounds_used, 0),
        "tasks_remaining": max(policy.max_tasks - tasks_used, 0),
    }


def _found_ids(searched: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(chunk for row in searched for chunk in row.get("found_chunk_ids") or []))


def _chunks_by_query(evidence: list[dict[str, Any]], metadata: list[dict[str, Any]]) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for chunk in extract_evidence_records(evidence, metadata)["chunks"]:
        ids = found.setdefault(_key(chunk.get("query")), [])
        if chunk["chunk_id"] not in ids:
            ids.append(chunk["chunk_id"])
    return found


def _chunk_ids(evidence: list[dict[str, Any]], metadata: list[dict[str, Any]]) -> set[str]:
    return {chunk["chunk_id"] for chunk in extract_evidence_records(evidence, metadata)["chunks"]}


def _tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if len(token) >= _MIN_TOKEN_LENGTH}


def _key(value: Any) -> str:
    return value.strip().casefold() if isinstance(value, str) else ""


def _plain_round(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0
