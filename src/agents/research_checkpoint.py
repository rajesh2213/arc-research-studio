"""Checkpoints, resume, and approval for one research run.

A file checkpoint remains readable by a new store pointed at the same
directory. An in-memory checkpoint does not. Neither store is the database
used for corpus persistence. Experiment approval is recorded and not executed.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.research_refinement import RefinementPolicy, limited_stop, run_refinement
from agents.research_schemas import ResearchClaim

CHECKPOINT_SCHEMA_VERSION = 1
CHECKPOINT_INVALID = "Checkpoint is invalid"
CHECKPOINT_INCOMPATIBLE = "Incompatible checkpoint"
RUN_NOT_RESUMABLE = "Run is not resumable"
RESUME_UNSAFE = "Checkpoint cannot be resumed safely"
APPROVAL_REQUIRED = "Approval is required"
UNKNOWN_APPROVAL = "Unknown approval"
STALE_APPROVAL = "Stale approval"
MISMATCHED_APPROVAL = "Mismatched approval"
DUPLICATE_APPROVAL = "Duplicate approval"
DUPLICATE_RESUME = "Duplicate resume"
EXPERIMENT_UNAVAILABLE = "experiment_execution_unavailable"
PERMISSIONS_CHANGED = "Permissions changed since pause"
CAPABILITY_UNAVAILABLE = "Required capability unavailable on resume"
MISSING_RESUME_INPUT = "Resume is missing required input"
APPROVAL_PAUSE_PROTECTED = "Approval pause cannot be cleared by automated iteration"

_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_CHECKPOINT_ID = re.compile(r"^ckpt-[a-z0-9]{8,32}$")
_ACTION_ID = re.compile(r"^act-[a-z0-9]+(?:-[a-z0-9]+)*$")
_DECISION_ID = re.compile(r"^decision-[a-z0-9]+(?:-[a-z0-9]+)*$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "password",
        "secret",
        "authorization",
        "database_url",
        "openai_api_key",
    }
)
_BUDGET_KEYS = ("rounds", "tasks", "planning_attempts", "stalls")
_POLICY_LIMITS = {
    "rounds": "max_rounds",
    "tasks": "max_tasks",
    "planning_attempts": "max_planning_attempts",
    "stalls": "max_stalls",
}
_TERMINAL = frozenset({"completed", "limited", "failed", "rejected"})
# Every checkpoint kind the product persists as recoverable (WF-07).
_RESUMABLE = {"refine": "interrupted", "gate": "paused", "assess": "interrupted"}


class CheckpointStore(Protocol):
    """Save and load one validated checkpoint."""

    durable: bool

    def save(self, checkpoint: ResearchCheckpoint) -> None: ...

    def load(self, run_id: str, checkpoint_id: str) -> ResearchCheckpoint: ...

    def has_decision(self, run_id: str, decision_id: str) -> bool: ...

    def note_decision(self, run_id: str, decision_id: str) -> None: ...


class ApprovalRequest(BaseModel):
    """One consequential action waiting for a human decision."""

    model_config = ConfigDict(extra="forbid")

    action_id: str
    # experiment_execution: existing live-experiment gate (unchanged).
    # evidence_review: E2.3 review of empty/failed/partial core gathering.
    # test_action: fixture/test only.
    action_type: Literal["experiment_execution", "evidence_review", "test_action"]
    rationale: str
    evidence_references: list[str] = Field(default_factory=list)
    task_id: str | None = None
    status: Literal["pending", "approved", "rejected"]
    # Additive context for evidence_review (ignored for other purposes).
    gather_outcome: dict[str, Any] | None = None
    review_context: dict[str, Any] | None = None


class ApprovalDecision(BaseModel):
    """A decision for one exact pending action."""

    model_config = ConfigDict(extra="forbid")

    action_id: str
    action_type: Literal["experiment_execution", "evidence_review", "test_action"]
    decision: Literal["approved", "rejected"]
    decision_id: str


class ResearchCheckpoint(BaseModel):
    """Validated snapshot of one research run."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    run_id: str
    checkpoint_id: str
    question: str
    stage: Literal[
        "plan",
        "gather",
        "assess",
        "synthesize",
        "claims",
        "gaps",
        "hypothesize",
        "critique",
        "task_plan",
        "refine",
        "gate",
        "finish",
    ]
    lifecycle: Literal[
        "running",
        "paused",
        "interrupted",
        "completed",
        "limited",
        "failed",
        "rejected",
    ]
    policy: dict[str, Any]
    evidence: list[dict[str, Any]]
    evidence_metadata: list[dict[str, Any]]
    evidence_sha256: str
    citation_ids: list[str]
    synthesis: dict[str, Any] | None = None
    claims: list[dict[str, Any]]
    uncertainty: dict[str, Any] | None = None
    gaps: dict[str, Any] | None = None
    hypotheses: list[dict[str, Any]]
    critique: dict[str, Any] | None = None
    research_task_plan: dict[str, Any]
    refinement_history: list[dict[str, Any]]
    budget_used: dict[str, int]
    budget_remaining: dict[str, int]
    research_stop_reason: str | None = None
    stop_reason: str | None = None
    approval: ApprovalRequest | None = None
    decisions: list[ApprovalDecision] = Field(default_factory=list)
    superseded_action_ids: list[str] = Field(default_factory=list)
    # E1 inputs the other fields do not hold. Absent in checkpoints written before E1.
    decision_evidence: dict[str, Any] | None = None
    fingerprint: str


class MemoryCheckpointStore:
    """Process-local checkpoints. A new instance does not see earlier saves."""

    durable = False

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], ResearchCheckpoint] = {}
        self._decisions: set[tuple[str, str]] = set()

    def save(self, checkpoint: ResearchCheckpoint) -> None:
        stored = validate_checkpoint(checkpoint)
        self._items[(stored.run_id, stored.checkpoint_id)] = stored
        for decision in stored.decisions:
            self._decisions.add((stored.run_id, decision.decision_id))

    def load(self, run_id: str, checkpoint_id: str) -> ResearchCheckpoint:
        try:
            return self._items[(_identifier(run_id, _RUN_ID), _identifier(checkpoint_id, _CHECKPOINT_ID))]
        except KeyError:
            raise ValueError(CHECKPOINT_INVALID) from None

    def has_decision(self, run_id: str, decision_id: str) -> bool:
        return (run_id, decision_id) in self._decisions

    def note_decision(self, run_id: str, decision_id: str) -> None:
        self._decisions.add((run_id, decision_id))


class FileCheckpointStore:
    """JSON checkpoints in a directory. A new store reads the same files."""

    durable = True

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)

    def save(self, checkpoint: ResearchCheckpoint) -> None:
        stored = validate_checkpoint(checkpoint)
        path = self._path(stored.run_id, stored.checkpoint_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(stored.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for decision in stored.decisions:
            self.note_decision(stored.run_id, decision.decision_id)

    def load(self, run_id: str, checkpoint_id: str) -> ResearchCheckpoint:
        path = self._path(run_id, checkpoint_id)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise ValueError(CHECKPOINT_INVALID) from None
        return validate_checkpoint(raw)

    def has_decision(self, run_id: str, decision_id: str) -> bool:
        try:
            recorded = json.loads(self._decisions_path(run_id).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return isinstance(recorded, list) and decision_id in recorded

    def note_decision(self, run_id: str, decision_id: str) -> None:
        safe_run = _identifier(run_id, _RUN_ID)
        safe_decision = _identifier(decision_id, _DECISION_ID)
        path = self.directory / safe_run / "decisions.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        current: set[str] = set()
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                current.update(item for item in loaded if isinstance(item, str))
        except (OSError, json.JSONDecodeError):
            current = set()
        current.add(safe_decision)
        path.write_text(json.dumps(sorted(current), indent=2) + "\n", encoding="utf-8")

    def _path(self, run_id: str, checkpoint_id: str) -> Path:
        return self.directory / _identifier(run_id, _RUN_ID) / f"{_identifier(checkpoint_id, _CHECKPOINT_ID)}.json"

    def _decisions_path(self, run_id: str) -> Path:
        return self.directory / _identifier(run_id, _RUN_ID) / "decisions.json"


def create_checkpoint(
    state: dict[str, Any],
    *,
    policy: RefinementPolicy,
    stage: str,
    lifecycle: str,
    run_id: str | None = None,
    checkpoint_id: str | None = None,
    approval: ApprovalRequest | dict[str, Any] | None = None,
) -> ResearchCheckpoint:
    """Build a checkpoint from research state. Invalid state is rejected."""
    if not isinstance(policy, RefinementPolicy):
        raise ValueError(CHECKPOINT_INVALID)
    question = state.get("question")
    plan = state.get("research_task_plan")
    evidence = state.get("evidence")
    claims = state.get("claims")
    if not isinstance(question, str) or not question.strip():
        raise ValueError(CHECKPOINT_INVALID)
    if not isinstance(plan, dict) or not isinstance(evidence, list) or not isinstance(claims, list):
        raise ValueError(CHECKPOINT_INVALID)
    used = _used_budget(state)
    remaining = _remaining(policy, used)
    cited = sorted(_citation_ids(evidence))
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "run_id": run_id or _new_id("run"),
        "checkpoint_id": checkpoint_id or _new_id("ckpt"),
        "question": question.strip(),
        "stage": stage,
        "lifecycle": lifecycle,
        "policy": policy.model_dump(),
        "evidence": evidence,
        "evidence_metadata": list(state.get("evidence_metadata") or []),
        "evidence_sha256": _sha256(evidence),
        "citation_ids": cited,
        "synthesis": state.get("synthesis") if isinstance(state.get("synthesis"), dict) else None,
        "claims": claims,
        "uncertainty": state.get("uncertainty") if isinstance(state.get("uncertainty"), dict) else None,
        "gaps": state.get("gaps") if isinstance(state.get("gaps"), dict) else None,
        "hypotheses": list(state.get("hypotheses") or []),
        "critique": state.get("critique") if isinstance(state.get("critique"), dict) else None,
        "research_task_plan": plan,
        "refinement_history": list(state.get("refinement_history") or []),
        "budget_used": used,
        "budget_remaining": remaining,
        "research_stop_reason": state.get("research_stop_reason") or state.get("stop_reason"),
        "stop_reason": state.get("stop_reason"),
        "approval": _approval_dump(approval),
        "decisions": [],
        "superseded_action_ids": list(state.get("superseded_action_ids") or []),
        "fingerprint": "",
    }
    if isinstance(state.get("decision_evidence"), dict):
        payload["decision_evidence"] = state["decision_evidence"]
    payload["fingerprint"] = checkpoint_fingerprint(payload)
    return validate_checkpoint(payload)


def validate_checkpoint(raw: ResearchCheckpoint | dict[str, Any]) -> ResearchCheckpoint:
    """Reject a malformed, incompatible, or secret-bearing checkpoint."""
    payload = raw.model_dump(mode="json") if isinstance(raw, ResearchCheckpoint) else raw
    if not isinstance(payload, dict) or _has_secret(payload):
        raise ValueError(CHECKPOINT_INVALID)
    try:
        checkpoint = ResearchCheckpoint.model_validate(payload)
    except ValidationError:
        raise ValueError(CHECKPOINT_INVALID) from None
    _check_consistency(checkpoint)
    return checkpoint


def checkpoint_fingerprint(payload: dict[str, Any]) -> str:
    """Stable fingerprint of the fields that must survive a round trip."""
    body = {
        "schema_version": payload.get("schema_version"),
        "run_id": payload.get("run_id"),
        "checkpoint_id": payload.get("checkpoint_id"),
        "question": payload.get("question"),
        "stage": payload.get("stage"),
        "lifecycle": payload.get("lifecycle"),
        "policy": payload.get("policy"),
        "evidence_sha256": payload.get("evidence_sha256"),
        "citation_ids": payload.get("citation_ids"),
        "claims": [
            {
                "claim_id": claim.get("claim_id"),
                "support_status": claim.get("support_status"),
                "supporting_references": claim.get("supporting_references") or [],
                "contradicting_references": claim.get("contradicting_references") or [],
                "unresolved_references": claim.get("unresolved_references") or [],
            }
            for claim in payload.get("claims") or []
            if isinstance(claim, dict)
        ],
        "tasks": [
            {
                "task_id": task.get("task_id"),
                "status": task.get("status"),
                "attempts": task.get("attempts"),
            }
            for task in (payload.get("research_task_plan") or {}).get("tasks") or []
            if isinstance(task, dict)
        ],
        "budget_used": payload.get("budget_used"),
        "budget_remaining": payload.get("budget_remaining"),
        "approval": payload.get("approval"),
        "superseded_action_ids": payload.get("superseded_action_ids") or [],
    }
    # Only present when stored, so checkpoints written before E1 keep their fingerprints.
    if payload.get("decision_evidence") is not None:
        body["decision_evidence"] = payload["decision_evidence"]
    return _sha256(body)


def resume_research(
    checkpoint: ResearchCheckpoint | dict[str, Any],
    *,
    store: CheckpointStore | None = None,
    decision: ApprovalDecision | dict[str, Any] | None = None,
    executor: Any = None,
    budget: Any = None,
    permissions_prior: dict[str, Any] | None = None,
    permissions_current: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Continue a paused or interrupted run. Terminal runs are rejected.

    ``budget`` is the run's ``BudgetManager``, already restored from its persisted
    events when the process is new. An exhausted budget or a passed deadline stops
    the run before any further stage, tool or model call. Completed checkpoint
    state is kept and the decision report is rebuilt.

    When both permission records are supplied, a change refuses resume rather than
    continuing under a different authorization envelope (WF-07).
    """
    loaded = validate_checkpoint(checkpoint)
    if loaded.lifecycle in _TERMINAL:
        raise ValueError(RUN_NOT_RESUMABLE)
    expected = _RESUMABLE.get(loaded.stage)
    if expected is None or loaded.lifecycle != expected:
        raise ValueError(RESUME_UNSAFE)
    if permissions_prior is not None and permissions_current is not None and permissions_prior != permissions_current:
        raise ValueError(PERMISSIONS_CHANGED)
    if budget is not None:
        stopped = _resume_budget_stop(loaded, budget)
        if stopped is not None:
            stopped.update(_decisions(loaded, stopped))
            return stopped
    if loaded.stage == "gate":
        if decision is None:
            raise ValueError(APPROVAL_REQUIRED)
        result = _resume_approval(loaded, decision, store, executor)
    elif loaded.stage == "assess":
        result = _resume_recovery(loaded, store, executor)
    else:
        result = _resume_refinement(loaded, store, executor)
    if result.get("lifecycle") in _TERMINAL:
        result.update(_decisions(loaded, result))
    return result


def approval_pause_blocks_automation(lifecycle: str | None, stop_reason: str | None = None) -> bool:
    """True when IV/AI iteration must not clear or bypass a human approval pause."""
    if lifecycle == "paused":
        return True
    return stop_reason == "awaiting_approval"


def refuse_automation_over_approval_pause(
    *,
    lifecycle: str | None,
    stop_reason: str | None = None,
) -> None:
    """Fail closed when automated iteration would override a pending approval."""
    if approval_pause_blocks_automation(lifecycle, stop_reason):
        raise ValueError(APPROVAL_PAUSE_PROTECTED)


def decisions_from_checkpoint(checkpoint: ResearchCheckpoint | dict[str, Any]) -> dict[str, Any]:
    """Rebuild the E1 decisions and report of a terminal checkpoint, such as one stored with a persisted run."""
    loaded = validate_checkpoint(checkpoint)
    if loaded.lifecycle not in _TERMINAL:
        raise ValueError(RUN_NOT_RESUMABLE)
    state = _base_result(loaded, dict(loaded.research_task_plan))
    state.update(
        lifecycle=loaded.lifecycle,
        status=loaded.lifecycle,
        stop_reason=loaded.stop_reason,
        approval=loaded.approval.model_dump() if loaded.approval else None,
    )
    return _decisions(loaded, state)


def _decisions(checkpoint: ResearchCheckpoint, result: dict[str, Any]) -> dict[str, Any]:
    from agents.decision_inputs import checkpoint_decisions
    from agents.decision_record import DECISION_RECORD_VERSION
    from agents.decision_report import render_decision_report

    try:
        records = checkpoint_decisions({**result, "question": checkpoint.question}, checkpoint.decision_evidence)
    except (ValueError, KeyError, TypeError) as exc:
        records = {"version": DECISION_RECORD_VERSION, "status": "unavailable", "reason": type(exc).__name__, "decisions": []}
    stop = result.get("stop_reason") if isinstance(result.get("stop_reason"), str) else result.get("error")
    report = render_decision_report(
        records,
        status=str(result.get("status") or result["lifecycle"]),
        lifecycle=result["lifecycle"],
        stop_reason=stop if isinstance(stop, str) else None,
        method_development=_method_development(checkpoint),
    )
    return {"decision_records": records, "decision_report": report}


def _method_development(checkpoint: ResearchCheckpoint) -> dict[str, Any] | None:
    """The stored method-development stage; absent when the stage was not configured or the checkpoint predates it."""
    stored = checkpoint.decision_evidence or {}
    stage = stored.get("method_development")
    return stage if isinstance(stage, dict) else None


def experiment_approval(state: dict[str, Any]) -> ApprovalRequest | None:
    """Represent experiment execution as an action that this run cannot perform."""
    plan = state.get("research_task_plan")
    if not isinstance(plan, dict):
        return None
    # Evidence-review placeholder plans are not experiment authorization.
    if plan.get("kind") == "evidence_review":
        return None
    for task in plan.get("tasks") or []:
        if not isinstance(task, dict) or task.get("task_type") != "plan_experiment":
            continue
        task_id = task.get("task_id")
        if not isinstance(task_id, str):
            return None
        references = [
            reference
            for reference in task.get("evidence_references") or []
            if isinstance(reference, str)
        ]
        return ApprovalRequest(
            action_id=f"act-{task_id}",
            action_type="experiment_execution",
            rationale="Experiment execution requires approval. This run cannot execute it.",
            evidence_references=references,
            task_id=task_id,
            status="pending",
        )
    return None


def _evidence_found(evidence: list[Any]) -> bool:
    """True when gather produced citeable passage/chunk evidence (not catalog-only)."""
    for item in evidence:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        result = item.get("result")
        if not isinstance(result, dict) or result.get("found") is not True:
            continue
        if result.get("ok") is False:
            continue
        tool = item.get("tool")
        if tool == "retrieve_evidence":
            rows = result.get("evidence") or []
            if isinstance(rows, list) and any(isinstance(row, dict) for row in rows):
                return True
        elif tool == "query_research_graph":
            for relationship in result.get("relationships") or []:
                if not isinstance(relationship, dict):
                    continue
                rows = relationship.get("evidence") or []
                if isinstance(rows, list) and any(isinstance(row, dict) for row in rows):
                    return True
    return False


def evidence_review_approval(state: dict[str, Any]) -> ApprovalRequest | None:
    """Build an evidence_review approval for empty/failed/partial core gathering.

    Does not authorize experiment execution or invent evidence.
    """
    outcome = state.get("gather_outcome")
    if not isinstance(outcome, dict):
        outcome = {}
    status = outcome.get("status")
    evidence = state.get("evidence") if isinstance(state.get("evidence"), list) else []

    if status not in {"empty", "failed", "partial"}:
        if state.get("error") or outcome.get("core_failed") is True:
            status = "failed"
        elif not evidence or not _evidence_found(evidence):
            status = "empty"
        else:
            return None

    # Optional-tool-only partial (core succeeded) is not an evidence-review gate —
    # that case continues through assess → … → experiment_execution when required.
    if status == "partial" and outcome.get("core_failed") is not True:
        return None

    references = sorted(
        {
            str(ref)
            for item in evidence
            if isinstance(item, dict) and item.get("ok") is True
            for result in [item.get("result")]
            if isinstance(result, dict)
            for row in (result.get("evidence") or [])
            if isinstance(row, dict)
            for ref in (row.get("chunk_id"), row.get("paper_id"))
            if isinstance(ref, str) and ref
        }
    )
    run_id = state.get("run_id") if isinstance(state.get("run_id"), str) else "pending"
    rationale = {
        "empty": (
            "Core evidence gathering completed with zero valid evidence. "
            "Operator review required before continuing; this is not research success."
        ),
        "failed": (
            "Core evidence gathering failed. Operator review required. "
            "Acknowledging does not convert the failure into successful gathering."
        ),
        "partial": (
            "Core gathering produced partial evidence with source failures. "
            "Operator review required; partial is not full gathering success."
        ),
    }.get(str(status), "Core evidence requires operator review.")
    return ApprovalRequest(
        action_id=f"act-evidence-review-{run_id}",
        action_type="evidence_review",
        rationale=rationale,
        evidence_references=references,
        task_id="step-evidence-review",
        status="pending",
        gather_outcome=dict(outcome) if outcome else {"status": status},
        review_context={
            "purpose": "evidence_review",
            "gather_status": status,
            "core_evidence_count": len(references),
            "missing_evidence": status in {"empty", "failed"},
            "original_error": state.get("error"),
            "note": (
                "Evidence review acknowledges research state only. "
                "It does not authorize experiments, issue ExecutionGrants, "
                "or establish scientific adequacy."
            ),
        },
    )


def evidence_review_placeholder_plan(state: dict[str, Any]) -> dict[str, Any]:
    """Minimal task plan so gather-stage evidence_review checkpoints validate."""
    outcome = state.get("gather_outcome") if isinstance(state.get("gather_outcome"), dict) else {}
    status = outcome.get("status") or "empty"
    question = state.get("question") if isinstance(state.get("question"), str) else ""
    return {
        "kind": "evidence_review",
        "schema_version": 1,
        "question": question.strip(),
        "tasks": [
            {
                "task_id": "step-evidence-review",
                "task_type": "review_evidence",
                "status": "pending",
                "attempts": 0,
                "dependencies": [],
                "evidence_references": [],
                "executed": False,
            }
        ],
        "experiment_executed": False,
        "hypotheses_established": False,
        "gather_outcome": dict(outcome) if outcome else {"status": status},
        "unresolved_questions": [
            "Core evidence gathering did not produce sufficient valid evidence."
        ],
        "note": (
            "Placeholder plan for evidence_review checkpoint only. "
            "Not an experiment authorization or research success."
        ),
    }


def lifecycle_for(stop: str | None, error: str | None, lifecycle: str | None = None) -> str:
    """Map an exit onto one explicit lifecycle."""
    if error:
        return "failed"
    if lifecycle in {"paused", "interrupted", "rejected"}:
        return lifecycle
    if stop == "awaiting_approval":
        return "paused"
    if stop == "interrupted":
        return "interrupted"
    if stop == "approval_rejected":
        return "rejected"
    if stop == EXPERIMENT_UNAVAILABLE or (isinstance(stop, str) and limited_stop(stop)):
        return "limited"
    return "completed"


def _resume_budget_stop(checkpoint: ResearchCheckpoint, budget: Any) -> dict[str, Any] | None:
    """Stop before any resumed stage when the restored budget cannot admit more work.

    Returns None when the run may continue. A deadline check that fires records
    exhaustion on ``budget`` through the existing gate. A limit that has nothing
    left is reported from the restored totals and does not open a reservation.
    """
    from budget.errors import BudgetRefused
    from budget.manager import BudgetManager
    from budget.pricing import money_text

    if not isinstance(budget, BudgetManager):
        raise TypeError("budget must be a BudgetManager")
    try:
        budget.check_deadline(stage="resume")
    except BudgetRefused:
        exhaustion = dict(budget.exhausted or {})
    else:
        resource = _depleted_limit(budget)
        if resource is None:
            return None
        limits = budget.contract.limits()
        limit = limits[resource]
        consumed = budget.confirmed[resource]
        text = money_text if resource == "spend_usd" else int
        exhaustion = {
            "code": "budget_exhausted",
            "resource": resource,
            "limit": text(limit),
            "consumed": text(consumed),
            "reason": "no_remaining",
        }
    result = _base_result(checkpoint, dict(checkpoint.research_task_plan))
    result.update(
        lifecycle="limited",
        status="limited",
        stop_reason="budget_exhausted",
        budget_exhaustion=exhaustion,
        budget=budget.summary(),
        error=None,
        action_executed=False,
        follow_up_executed=False,
        experiment_executed=False,
    )
    return result


def _depleted_limit(budget: Any) -> str | None:
    """A limit with nothing left to reserve, or None when further work can still be admitted.

    A zero spend cap that has never been charged is not depleted: local models
    reserve no spend. A zero retry allowance is not depleted either: a retry is
    refused when one is attempted, and that refusal exhausts the budget.
    """
    remaining = budget.remaining()
    for name in ("model_calls", "input_tokens", "output_tokens", "capability_calls"):
        if remaining[name] <= 0:
            return name
    if remaining["spend_usd"] <= 0 and budget.confirmed["spend_usd"] > 0:
        return "spend_usd"
    return None


def _resume_approval(
    checkpoint: ResearchCheckpoint,
    decision: ApprovalDecision | dict[str, Any] | None,
    store: CheckpointStore | None,
    executor: Any,
) -> dict[str, Any]:
    parsed = _parse_decision(decision)
    _reject_bad_decision(checkpoint, parsed, store)
    if store is not None:
        store.note_decision(checkpoint.run_id, parsed.decision_id)
    approval = checkpoint.approval
    assert approval is not None
    updated = approval.model_copy(update={"status": parsed.decision})
    if parsed.decision == "rejected":
        result = _approval_result(
            checkpoint,
            updated,
            parsed,
            store,
            lifecycle="rejected",
            stop_reason=(
                "evidence_review_stopped"
                if approval.action_type == "evidence_review"
                else "approval_rejected"
            ),
            outcome="stopped" if approval.action_type == "evidence_review" else "rejected",
        )
        if approval.action_type == "evidence_review":
            gather = approval.gather_outcome if isinstance(approval.gather_outcome, dict) else {}
            status = gather.get("status") or "empty"
            result["gather_outcome"] = dict(gather) if gather else {"status": status}
            result["evidence_review"] = {
                "purpose": "evidence_review",
                "decision": "rejected",
                "original_gather_status": status,
                "evidence_invented": False,
                "experiment_authorized": False,
                "grant_issued": False,
            }
        return result
    if approval.action_type == "experiment_execution":
        return _approval_result(
            checkpoint,
            updated,
            parsed,
            store,
            lifecycle="limited",
            stop_reason=EXPERIMENT_UNAVAILABLE,
            outcome="not_executed",
        )
    if approval.action_type == "evidence_review":
        # approved = acknowledge insufficient/failed evidence and continue safely.
        # rejected already returned above. Neither invents evidence nor authorizes experiments.
        gather = approval.gather_outcome if isinstance(approval.gather_outcome, dict) else {}
        status = gather.get("status") or "empty"
        stop = (
            "insufficient_evidence_acknowledged"
            if status in {"empty", "partial"}
            else "gather_failure_acknowledged"
        )
        result = _approval_result(
            checkpoint,
            updated,
            parsed,
            store,
            lifecycle="limited",
            stop_reason=stop,
            outcome="acknowledged_insufficient_evidence",
        )
        result["gather_outcome"] = dict(gather) if gather else {"status": status}
        result["evidence_review"] = {
            "purpose": "evidence_review",
            "decision": "approved",
            "original_gather_status": status,
            "evidence_invented": False,
            "experiment_authorized": False,
            "grant_issued": False,
        }
        return result
    research_stop = checkpoint.research_stop_reason
    return _approval_result(
        checkpoint,
        updated,
        parsed,
        store,
        lifecycle=lifecycle_for(research_stop, None),
        stop_reason=research_stop or "no_actionable_tasks",
        outcome="acknowledged",
    )


def _approval_result(
    checkpoint: ResearchCheckpoint,
    approval: ApprovalRequest,
    decision: ApprovalDecision,
    store: CheckpointStore | None,
    *,
    lifecycle: str,
    stop_reason: str,
    outcome: str,
) -> dict[str, Any]:
    plan = dict(checkpoint.research_task_plan)
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    result = _base_result(checkpoint, plan)
    result.update(
        {
            "lifecycle": lifecycle,
            "status": lifecycle,
            "stop_reason": stop_reason,
            "research_stop_reason": checkpoint.research_stop_reason,
            "approval": approval.model_dump(),
            "approval_outcome": outcome,
            "action_executed": False,
            "decisions": [decision.model_dump()],
            "error": None,
            "follow_up_executed": False,
        }
    )
    _save_terminal(checkpoint, result, store, approval, decision)
    return result


def _resume_recovery(
    checkpoint: ResearchCheckpoint,
    store: CheckpointStore | None,
    executor: Any,
) -> dict[str, Any]:
    """Continue an interrupted evidence-recovery checkpoint from durable store."""
    from agents.evidence_recovery import RECOVERY_KIND, restore_recovery_state, run_recovery

    if executor is None:
        raise ValueError(CAPABILITY_UNAVAILABLE)
    if checkpoint.research_task_plan.get("kind") != RECOVERY_KIND:
        raise ValueError(RESUME_UNSAFE)
    marker = f"decision-resume-{checkpoint.checkpoint_id}"
    if store is not None:
        if store.has_decision(checkpoint.run_id, marker):
            raise ValueError(DUPLICATE_RESUME)
        store.note_decision(checkpoint.run_id, marker)
    restored = restore_recovery_state(checkpoint)
    policy = RefinementPolicy.model_validate(checkpoint.policy)
    update = run_recovery(restored, executor, policy)
    lifecycle = lifecycle_for(update.get("stop_reason"), update.get("error"))
    plan = update.get("evidence_recovery") or checkpoint.research_task_plan
    result = _base_result(checkpoint, plan if isinstance(plan, dict) else dict(checkpoint.research_task_plan))
    result.update(update)
    result["lifecycle"] = lifecycle
    result["status"] = lifecycle
    result["follow_up_executed"] = False
    result["action_executed"] = False
    result["research_task_plan"] = plan if isinstance(plan, dict) else checkpoint.research_task_plan
    result["resumed_stage"] = "assess"
    if store is not None and update.get("error") is None:
        saved = create_checkpoint(
            {
                **_state_from_checkpoint(checkpoint),
                **result,
                "question": checkpoint.question,
                "decision_evidence": checkpoint.decision_evidence,
            },
            policy=policy,
            stage="finish",
            lifecycle=lifecycle,
            run_id=checkpoint.run_id,
        )
        store.save(saved)
        result["checkpoint_id"] = saved.checkpoint_id
    return result


def _resume_refinement(
    checkpoint: ResearchCheckpoint,
    store: CheckpointStore | None,
    executor: Any,
) -> dict[str, Any]:
    if executor is None:
        raise ValueError(CAPABILITY_UNAVAILABLE)
    policy = RefinementPolicy.model_validate(checkpoint.policy)
    before = {
        task["task_id"]: (task.get("status"), task.get("attempts"))
        for task in checkpoint.research_task_plan.get("tasks") or []
        if isinstance(task, dict)
    }
    update = run_refinement(_state_from_checkpoint(checkpoint), executor, policy)
    plan = update.get("research_task_plan") or checkpoint.research_task_plan
    for task in plan.get("tasks") or []:
        if not isinstance(task, dict):
            continue
        prior = before.get(task.get("task_id"))
        if prior is None:
            continue
        prior_status, prior_attempts = prior
        attempts = task.get("attempts") or 0
        if prior_status == "completed" and task.get("status") != "completed":
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if isinstance(prior_attempts, int) and isinstance(attempts, int) and attempts < prior_attempts:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
    lifecycle = lifecycle_for(update.get("stop_reason"), update.get("error"))
    result = _base_result(checkpoint, plan)
    result.update(update)
    result["lifecycle"] = lifecycle
    result["status"] = lifecycle
    result["follow_up_executed"] = False
    result["action_executed"] = False
    result["research_task_plan"] = plan
    if store is not None and update.get("error") is None:
        saved = create_checkpoint(
            {
                **_state_from_checkpoint(checkpoint),
                **result,
                "question": checkpoint.question,
                "decision_evidence": checkpoint.decision_evidence,
            },
            policy=policy,
            stage="finish",
            lifecycle=lifecycle,
            run_id=checkpoint.run_id,
        )
        store.save(saved)
        result["checkpoint_id"] = saved.checkpoint_id
        result["run_id"] = saved.run_id
    return result


def _base_result(checkpoint: ResearchCheckpoint, plan: dict[str, Any]) -> dict[str, Any]:
    stage = _method_development(checkpoint)
    return {
        **({"method_development": stage} if stage is not None else {}),
        "question": checkpoint.question,
        "run_id": checkpoint.run_id,
        "evidence": checkpoint.evidence,
        "evidence_metadata": checkpoint.evidence_metadata,
        "claims": checkpoint.claims,
        "uncertainty": checkpoint.uncertainty,
        "synthesis": checkpoint.synthesis,
        "gaps": checkpoint.gaps,
        "hypotheses": checkpoint.hypotheses,
        "critique": checkpoint.critique,
        "research_task_plan": plan,
        "refinement_history": checkpoint.refinement_history,
        "budget_used": dict(checkpoint.budget_used),
        "budget_remaining": dict(checkpoint.budget_remaining),
        "experiment_executed": False,
        "follow_up_executed": False,
        "policy": dict(checkpoint.policy),
    }


def _state_from_checkpoint(checkpoint: ResearchCheckpoint) -> dict[str, Any]:
    return {
        "question": checkpoint.question,
        "evidence": checkpoint.evidence,
        "evidence_metadata": checkpoint.evidence_metadata,
        "claims": checkpoint.claims,
        "uncertainty": checkpoint.uncertainty,
        "synthesis": checkpoint.synthesis or {},
        "gaps": checkpoint.gaps,
        "hypotheses": checkpoint.hypotheses,
        "critique": checkpoint.critique,
        "research_task_plan": checkpoint.research_task_plan,
        "refinement_history": checkpoint.refinement_history,
        "refinement_rounds": checkpoint.budget_used["rounds"],
        "refinement_budget_used": dict(checkpoint.budget_used),
        "stop_reason": checkpoint.research_stop_reason,
    }


def _save_terminal(
    checkpoint: ResearchCheckpoint,
    result: dict[str, Any],
    store: CheckpointStore | None,
    approval: ApprovalRequest,
    decision: ApprovalDecision,
) -> None:
    if store is None:
        return
    payload = checkpoint.model_dump(mode="json")
    payload["checkpoint_id"] = _new_id("ckpt")
    payload["stage"] = "finish"
    payload["lifecycle"] = result["lifecycle"]
    payload["stop_reason"] = result["stop_reason"]
    payload["approval"] = approval.model_dump()
    payload["decisions"] = [decision.model_dump()]
    payload["fingerprint"] = checkpoint_fingerprint(payload)
    store.save(validate_checkpoint(payload))


def _check_consistency(checkpoint: ResearchCheckpoint) -> None:
    if checkpoint.schema_version != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    if checkpoint.fingerprint != checkpoint_fingerprint(checkpoint.model_dump(mode="json")):
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    if _sha256(checkpoint.evidence) != checkpoint.evidence_sha256:
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    cited = sorted(_citation_ids(checkpoint.evidence))
    if cited != list(checkpoint.citation_ids):
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    try:
        policy = RefinementPolicy.model_validate(checkpoint.policy)
    except ValidationError:
        raise ValueError(CHECKPOINT_INCOMPATIBLE) from None
    _check_budget(policy, checkpoint.budget_used, checkpoint.budget_remaining)
    plan = checkpoint.research_task_plan
    if plan.get("question") != checkpoint.question:
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    if plan.get("experiment_executed") is True or plan.get("hypotheses_established") is True:
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    tasks = plan.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError(CHECKPOINT_INVALID)
    known: set[str] = set()
    attempt_total = 0
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError(CHECKPOINT_INVALID)
        task_id = task.get("task_id")
        status = task.get("status")
        attempts = task.get("attempts")
        if not isinstance(task_id, str) or _TASK_ID.fullmatch(task_id) is None or task_id in known:
            raise ValueError(CHECKPOINT_INVALID)
        known.add(task_id)
        if status not in {"pending", "blocked", "ready", "completed", "failed"}:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if status in {"completed", "failed"} and attempts < 1:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if task.get("executed") is True:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        spec = task.get("experiment_spec")
        if isinstance(spec, dict):
            constraints = spec.get("constraints")
            if isinstance(constraints, dict) and constraints.get("code_execution") != "none":
                raise ValueError(CHECKPOINT_INCOMPATIBLE)
        attempt_total += attempts
    if attempt_total != checkpoint.budget_used["tasks"]:
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    for task in tasks:
        for dependency in task.get("dependencies") or []:
            if dependency not in known:
                raise ValueError(CHECKPOINT_INCOMPATIBLE)
    if not checkpoint.claims and plan.get("kind") not in {"evidence_recovery", "evidence_review"}:
        raise ValueError(CHECKPOINT_INVALID)
    if plan.get("kind") == "evidence_recovery" and (
        checkpoint.claims or not all(_recovery_task(task) for task in tasks)
    ):
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    if plan.get("kind") == "evidence_review" and checkpoint.claims:
        # Evidence-review placeholders must not invent claims.
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    for raw_claim in checkpoint.claims:
        try:
            claim = ResearchClaim.model_validate(raw_claim)
        except ValidationError:
            raise ValueError(CHECKPOINT_INVALID) from None
        references = (
            claim.supporting_references
            + claim.contradicting_references
            + claim.unresolved_references
            + claim.cited_references
        )
        if any(reference not in cited for reference in references):
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
    for hypothesis in checkpoint.hypotheses:
        if not isinstance(hypothesis, dict) or hypothesis.get("established") is True:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if hypothesis.get("kind") not in (None, "proposed"):
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
    stored = checkpoint.decision_evidence
    if stored is not None:
        if stored.get("version") != 1:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        physics = stored.get("physics")
        if isinstance(physics, dict) and (
            physics.get("experiment_executed") is True
            or physics.get("hypothesis_established") is True
            or physics.get("experiment_execution_budget", 0) != 0
        ):
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if "method_development" in stored:
            from agents.method_stage import verify_stage

            if verify_stage(stored["method_development"]):
                raise ValueError(CHECKPOINT_INCOMPATIBLE)
    approval = checkpoint.approval
    if checkpoint.lifecycle == "paused":
        if approval is None or approval.status != "pending" or checkpoint.decisions:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
    if approval is not None:
        if _ACTION_ID.fullmatch(approval.action_id) is None:
            raise ValueError(CHECKPOINT_INVALID)
        if approval.task_id is not None and approval.task_id not in known:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if any(reference not in cited for reference in approval.evidence_references):
            raise ValueError(CHECKPOINT_INCOMPATIBLE)


def _check_budget(
    policy: RefinementPolicy,
    used: dict[str, int],
    remaining: dict[str, int],
) -> None:
    if set(used) != set(_BUDGET_KEYS) or set(remaining) != set(_BUDGET_KEYS):
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    for key, limit_name in _POLICY_LIMITS.items():
        spent = used[key]
        left = remaining[key]
        limit = getattr(policy, limit_name)
        if isinstance(spent, bool) or isinstance(left, bool):
            raise ValueError(CHECKPOINT_INCOMPATIBLE)
        if spent < 0 or left < 0 or spent + left != limit or spent > limit:
            raise ValueError(CHECKPOINT_INCOMPATIBLE)


def _reject_bad_decision(
    checkpoint: ResearchCheckpoint,
    decision: ApprovalDecision,
    store: CheckpointStore | None,
) -> None:
    approval = checkpoint.approval
    if approval is None:
        raise ValueError(APPROVAL_REQUIRED)
    if _ACTION_ID.fullmatch(decision.action_id) is None or _DECISION_ID.fullmatch(decision.decision_id) is None:
        raise ValueError(CHECKPOINT_INVALID)
    if any(item.decision_id == decision.decision_id for item in checkpoint.decisions):
        raise ValueError(DUPLICATE_APPROVAL)
    if store is not None and store.has_decision(checkpoint.run_id, decision.decision_id):
        raise ValueError(DUPLICATE_APPROVAL)
    if approval.status != "pending":
        raise ValueError(DUPLICATE_APPROVAL)
    if decision.action_id in checkpoint.superseded_action_ids:
        raise ValueError(STALE_APPROVAL)
    if decision.action_id != approval.action_id:
        raise ValueError(UNKNOWN_APPROVAL)
    if decision.action_type != approval.action_type:
        raise ValueError(MISMATCHED_APPROVAL)


def _parse_decision(decision: ApprovalDecision | dict[str, Any] | None) -> ApprovalDecision:
    if decision is None:
        raise ValueError(APPROVAL_REQUIRED)
    try:
        return decision if isinstance(decision, ApprovalDecision) else ApprovalDecision.model_validate(decision)
    except ValidationError:
        raise ValueError(CHECKPOINT_INVALID) from None


def _used_budget(state: dict[str, Any]) -> dict[str, int]:
    explicit = state.get("refinement_budget_used")
    if isinstance(explicit, dict):
        try:
            return {key: _plain_int(explicit[key]) for key in _BUDGET_KEYS}
        except (KeyError, ValueError):
            raise ValueError(CHECKPOINT_INCOMPATIBLE) from None
    history = [item for item in state.get("refinement_history") or [] if isinstance(item, dict)]
    rounds = state.get("refinement_rounds")
    spent_rounds = rounds if isinstance(rounds, int) and not isinstance(rounds, bool) and rounds >= 0 else 0
    return _snapshot(history, spent_rounds)


def _snapshot(history: list[dict[str, Any]], rounds_done: int) -> dict[str, int]:
    acted = [item for item in history if item.get("task_id")]
    stalls = 0
    for item in reversed(history):
        if not item.get("task_id"):
            continue
        actions = item.get("actions") or []
        outcome = actions[-1].get("outcome") if actions and isinstance(actions[-1], dict) else None
        if item.get("material_progress") is False and outcome == "completed":
            stalls += 1
            continue
        break
    return {
        "rounds": rounds_done,
        "tasks": len(acted),
        "planning_attempts": len(acted),
        "stalls": stalls,
    }


def _remaining(policy: RefinementPolicy, used: dict[str, int]) -> dict[str, int]:
    remaining = {
        "rounds": policy.max_rounds - used["rounds"],
        "tasks": policy.max_tasks - used["tasks"],
        "planning_attempts": policy.max_planning_attempts - used["planning_attempts"],
        "stalls": policy.max_stalls - used["stalls"],
    }
    if any(value < 0 for value in remaining.values()):
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    return remaining


def _approval_dump(approval: ApprovalRequest | dict[str, Any] | None) -> dict[str, Any] | None:
    if approval is None:
        return None
    try:
        parsed = approval if isinstance(approval, ApprovalRequest) else ApprovalRequest.model_validate(approval)
    except ValidationError:
        raise ValueError(CHECKPOINT_INVALID) from None
    return parsed.model_dump()


def _citation_ids(evidence: list[dict[str, Any]]) -> set[str]:
    from agents.research_graph import _citation_ids as cited

    return cited(evidence)


def _plain_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(CHECKPOINT_INCOMPATIBLE)
    return value


def _identifier(value: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str) or pattern.fullmatch(value) is None:
        raise ValueError(CHECKPOINT_INVALID)
    return value


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


def _sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _recovery_task(task: dict[str, Any]) -> bool:
    """Evidence recovery may only retrieve or inspect a retrieved source's catalog record."""
    if task.get("task_type") == "retrieve_evidence":
        return task.get("action", "retrieve") != "inspect_source"
    return task.get("task_type") == "investigate_gap" and task.get("action") == "inspect_source"


def _has_secret(payload: Any) -> bool:
    if isinstance(payload, dict):
        for key, value in payload.items():
            lowered = str(key).lower()
            # Match persistence._reject_secret_shapes: *_path keys are forbidden too.
            if lowered in _SECRET_KEYS or lowered.endswith("_path") or _has_secret(value):
                return True
        return False
    if isinstance(payload, list):
        return any(_has_secret(item) for item in payload)
    if isinstance(payload, str):
        lowered = payload.lower()
        return "sk-" in lowered or "openai_api_key" in lowered or "database_url" in lowered
    return False
