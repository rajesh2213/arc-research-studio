"""One bounded refinement pass over a validated task plan.

The controller runs only ready tasks whose dependencies are completed, using
the registered retrieval tools or a deterministic claim reassessment. It does
not call a model, run code, or execute an experiment specification.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator

from agents.claim_evidence import assess_claims, uncertainty_summary
from agents.evidence_refinement import dedupe_chunks, extract_evidence_records, track_round_metadata

REFINEMENT_FAILED = "Refinement failed"
_EXECUTABLE = frozenset(
    {
        "retrieve_evidence",
        "verify_claim",
        "investigate_contradiction",
        "investigate_gap",
    }
)
_OPEN = frozenset({"contested", "unresolved", "insufficient"})
_LIMITED = frozenset(
    {
        "budget_exhausted",
        "maximum_rounds_reached",
        "repeated_failure",
        "no_material_progress",
        "evidence_unresolved",
        "cancelled",
    }
)
_TOOLS = ("search_papers", "retrieve_evidence", "query_research_graph")


class RefinementPolicy(BaseModel):
    """Caps for refinement. A failed task does not raise any cap."""

    model_config = ConfigDict(extra="forbid")

    max_rounds: int = 1
    max_tasks: int = 2
    max_task_attempts: int = 1
    max_planning_attempts: int = 1
    max_stalls: int = 1
    experiment_execution_budget: int = 0

    @field_validator(
        "max_rounds",
        "max_tasks",
        "max_task_attempts",
        "max_planning_attempts",
        "max_stalls",
        mode="before",
    )
    @classmethod
    def _positive(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("refinement budget is invalid")
        return value

    @field_validator("experiment_execution_budget", mode="before")
    @classmethod
    def _no_experiment_execution(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            raise ValueError("experiment execution is not available")
        return value


def limited_stop(reason: str) -> bool:
    """Budget and progress stops are limited completions, not answered questions."""
    return reason in _LIMITED


def run_refinement(
    state: dict[str, Any],
    executor: Any,
    policy: RefinementPolicy,
) -> dict[str, Any]:
    """Apply the policy until an explicit stop reason is reached."""
    if not isinstance(policy, RefinementPolicy):
        return _failed("refinement_failed")
    plan = state.get("research_task_plan")
    evidence = state.get("evidence")
    claims = state.get("claims")
    if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list):
        return _failed("planning_failed")
    if not isinstance(evidence, list) or not isinstance(claims, list):
        return _failed("refinement_failed")
    tasks = [dict(task) for task in plan["tasks"] if isinstance(task, dict)]
    plan = dict(plan)
    plan["tasks"] = tasks
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    current_evidence = list(evidence)
    metadata = list(state.get("evidence_metadata") or [])
    current_claims = [dict(item) for item in claims if isinstance(item, dict)]
    synthesis = state.get("synthesis") if isinstance(state.get("synthesis"), dict) else {}
    rounds_done, tasks_done, planning_used, stalls, history = _restore_budget(state)
    last_capped_failure = False
    dirty = False
    seen_chunks = _chunk_ids(current_evidence)

    while True:
        if _sufficient(current_claims, plan):
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                "sufficient_evidence",
                state,
                commit=dirty,
            )
        eligible = _eligible(tasks, policy.max_task_attempts)
        if eligible is None:
            reason = "repeated_failure" if last_capped_failure else "no_actionable_tasks"
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                reason,
                state,
                commit=dirty,
            )
        if rounds_done >= policy.max_rounds:
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                "maximum_rounds_reached",
                state,
                commit=dirty,
            )
        if tasks_done >= policy.max_tasks:
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                "budget_exhausted",
                state,
                commit=dirty,
            )
        if planning_used >= policy.max_planning_attempts:
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                "planning_failed",
                state,
                error="Research task planning failed",
                commit=dirty,
            )
        interrupt_after = state.get("interrupt_after_rounds")
        if (
            isinstance(interrupt_after, int)
            and not isinstance(interrupt_after, bool)
            and interrupt_after >= 0
            and rounds_done >= interrupt_after
        ):
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                "interrupted",
                state,
                commit=dirty,
            )
        planning_used += 1
        before_claims = _fingerprint(current_claims)
        before_chunks = set(seen_chunks)
        try:
            outcome, current_evidence, metadata, current_claims = _act(
                eligible,
                synthesis,
                current_evidence,
                metadata,
                current_claims,
                executor,
                rounds_done + 1,
            )
        except Exception:
            eligible["attempts"] = int(eligible.get("attempts") or 0) + 1
            eligible["status"] = "failed"
            eligible["executed"] = False
            rounds_done += 1
            tasks_done += 1
            history.append(
                _record(
                    rounds_done,
                    eligible,
                    "failed",
                    False,
                    False,
                    policy,
                    rounds_done,
                    tasks_done,
                    planning_used,
                    "stop",
                    "refinement_failed",
                )
            )
            return _failed(
                "refinement_failed",
                plan=plan,
                evidence=current_evidence if dirty else None,
                metadata=metadata if dirty else None,
                claims=current_claims if dirty else None,
                history=history,
                rounds_done=rounds_done,
            )
        eligible["attempts"] = int(eligible.get("attempts") or 0) + 1
        eligible["executed"] = False
        rounds_done += 1
        tasks_done += 1
        claims_changed = _fingerprint(current_claims) != before_claims
        chunks_now = _chunk_ids(current_evidence)
        progressed = claims_changed or bool(chunks_now - before_chunks)
        if outcome != "completed":
            last_capped_failure = eligible["attempts"] >= policy.max_task_attempts
            if last_capped_failure:
                eligible["status"] = "failed"
            history.append(
                _record(
                    rounds_done,
                    eligible,
                    outcome,
                    claims_changed,
                    progressed,
                    policy,
                    rounds_done,
                    tasks_done,
                    planning_used,
                    "continue" if not last_capped_failure else "stop",
                    None if not last_capped_failure else "repeated_failure",
                )
            )
            if last_capped_failure:
                return _stop(
                    plan,
                    current_evidence,
                    metadata,
                    current_claims,
                    history,
                    rounds_done,
                    "repeated_failure",
                    state,
                    commit=dirty,
                )
            continue
        eligible["status"] = "completed"
        last_capped_failure = False
        dirty = True
        seen_chunks = chunks_now
        if not progressed:
            stalls += 1
        else:
            stalls = 0
        decision = "stop" if stalls >= policy.max_stalls else "continue"
        reason = "no_material_progress" if stalls >= policy.max_stalls else None
        history.append(
            _record(
                rounds_done,
                eligible,
                outcome,
                claims_changed,
                progressed,
                policy,
                rounds_done,
                tasks_done,
                planning_used,
                decision,
                reason,
            )
        )
        if stalls >= policy.max_stalls:
            return _stop(
                plan,
                current_evidence,
                metadata,
                current_claims,
                history,
                rounds_done,
                "no_material_progress",
                state,
                commit=dirty,
            )


def _act(
    task: dict[str, Any],
    synthesis: dict[str, Any],
    evidence: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    executor: Any,
    refinement_round: int,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    task_type = task.get("task_type")
    if task_type == "retrieve_evidence":
        outcome, merged, merged_meta = retrieve_for_task(task, evidence, metadata, executor, refinement_round)
        if outcome != "completed":
            return outcome, evidence, metadata, claims
        claims = _reassess(synthesis, merged)
        return "completed", merged, merged_meta, claims
    claims = _reassess(synthesis, evidence)
    return "completed", evidence, metadata, claims


def retrieve_for_task(
    task: dict[str, Any],
    evidence: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    executor: Any,
    refinement_round: int,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the registered retrieval tools for one ``retrieve_evidence`` task.

    A failed tool leaves ``evidence`` and ``metadata`` unchanged.
    """
    if task.get("task_type") != "retrieve_evidence":
        raise ValueError("only retrieve_evidence tasks run retrieval")
    query = _query(task)
    gathered: list[dict[str, Any]] = []
    for name in _TOOLS:
        if name == "search_papers":
            arguments = {"query": query}
        elif name == "retrieve_evidence":
            arguments = {"question": query}
        else:
            arguments = {"entity": query}
        envelope = executor.execute(name, arguments)
        if not isinstance(envelope, dict):
            return "failed", evidence, metadata
        gathered.append(envelope)
        if _failed_envelope(envelope):
            return "failed", evidence, metadata
    added_meta = track_round_metadata(gathered, query, refinement_round)
    for item in added_meta:
        item["refinement_round"] = refinement_round
    return "completed", evidence + gathered, metadata + added_meta


def _reassess(synthesis: dict[str, Any], evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    assessed = assess_claims(synthesis, evidence)
    return [claim.model_dump() for claim in assessed]


def _eligible(tasks: list[dict[str, Any]], max_attempts: int) -> dict[str, Any] | None:
    completed = {task.get("task_id") for task in tasks if task.get("status") == "completed"}
    for task in tasks:
        if task.get("task_type") not in _EXECUTABLE or task.get("status") != "ready":
            continue
        attempts = task.get("attempts") or 0
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts >= max_attempts:
            continue
        dependencies = task.get("dependencies") or []
        if any(dependency not in completed for dependency in dependencies):
            continue
        return task
    return None


def _sufficient(claims: list[dict[str, Any]], plan: dict[str, Any]) -> bool:
    if not claims:
        return False
    if any(claim.get("support_status") in _OPEN for claim in claims):
        return False
    unresolved = plan.get("unresolved_questions") or []
    return not unresolved


def _stop(
    plan: dict[str, Any],
    evidence: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
    claims: list[dict[str, Any]],
    history: list[dict[str, Any]],
    rounds_done: int,
    reason: str,
    state: dict[str, Any],
    error: str | None = None,
    commit: bool = False,
) -> dict[str, Any]:
    if history and history[-1].get("stop_reason") is None:
        history[-1]["decision"] = "stop"
        history[-1]["stop_reason"] = reason
    elif not history:
        history.append(
            {
                "round": rounds_done,
                "continue_reason": None,
                "task_id": None,
                "task_type": None,
                "targets": {"evidence_references": [], "claim_ids": []},
                "actions": [],
                "claims_changed": False,
                "gaps_changed": False,
                "hypotheses_changed": False,
                "material_progress": False,
                "budget_remaining": {},
                "decision": "stop",
                "stop_reason": reason,
            }
        )
    update: dict[str, Any] = {
        "research_task_plan": plan,
        "refinement_history": history,
        "stop_reason": reason,
        "refinement_rounds": rounds_done,
        "refinement_budget_used": _budget_snapshot(history, rounds_done),
        "error": None,
    }
    if error is not None:
        update["error"] = error
    if commit:
        update["evidence"] = evidence
        update["evidence_metadata"] = metadata
        update["chunks"] = _chunks(evidence, metadata)
        update["claims"] = claims
        update["uncertainty"] = uncertainty_summary_dicts(claims)
    return update


def uncertainty_summary_dicts(claims: list[dict[str, Any]]) -> dict[str, Any]:
    from agents.research_schemas import ResearchClaim

    return uncertainty_summary([ResearchClaim.model_validate(claim) for claim in claims])


def _failed(
    reason: str,
    *,
    plan: dict[str, Any] | None = None,
    evidence: list[dict[str, Any]] | None = None,
    metadata: list[dict[str, Any]] | None = None,
    claims: list[dict[str, Any]] | None = None,
    history: list[dict[str, Any]] | None = None,
    rounds_done: int = 0,
) -> dict[str, Any]:
    update: dict[str, Any] = {
        "stop_reason": reason,
        "refinement_rounds": rounds_done,
        "refinement_history": history or [],
        "error": REFINEMENT_FAILED if reason == "refinement_failed" else "Research task planning failed",
    }
    if plan is not None:
        update["research_task_plan"] = plan
    if evidence is not None and metadata is not None and claims is not None:
        update["evidence"] = evidence
        update["evidence_metadata"] = metadata
        update["chunks"] = _chunks(evidence, metadata)
        update["claims"] = claims
        update["uncertainty"] = uncertainty_summary_dicts(claims)
    return update


def _record(
    round_number: int,
    task: dict[str, Any],
    outcome: str,
    claims_changed: bool,
    progressed: bool,
    policy: RefinementPolicy,
    rounds_done: int,
    tasks_done: int,
    planning_used: int,
    decision: str,
    stop_reason: str | None,
) -> dict[str, Any]:
    return {
        "round": round_number,
        "continue_reason": f"{task.get('task_id')} is ready",
        "task_id": task.get("task_id"),
        "task_type": task.get("task_type"),
        "targets": {
            "evidence_references": list(task.get("evidence_references") or []),
            "claim_ids": list(task.get("claim_ids") or []),
        },
        "actions": [{"operation": task.get("task_type"), "outcome": outcome}],
        "claims_changed": claims_changed,
        "gaps_changed": False,
        "hypotheses_changed": False,
        "material_progress": progressed,
        "budget_remaining": {
            "rounds": policy.max_rounds - rounds_done,
            "tasks": policy.max_tasks - tasks_done,
            "planning_attempts": policy.max_planning_attempts - planning_used,
        },
        "decision": decision,
        "stop_reason": stop_reason,
    }


def _query(task: dict[str, Any]) -> str:
    required = task.get("required_evidence") or []
    if required and isinstance(required[0], str) and required[0].strip():
        return required[0].strip()
    description = task.get("description")
    if isinstance(description, str) and description.strip():
        return description.strip()
    raise ValueError("refinement query is missing")


def _failed_envelope(envelope: dict[str, Any]) -> bool:
    if envelope.get("ok") is not True:
        return True
    if envelope.get("tool") != "retrieve_evidence":
        return False
    result = envelope.get("result")
    return isinstance(result, dict) and result.get("ok") is False


def _chunk_ids(evidence: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for item in evidence:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        result = item.get("result")
        if not isinstance(result, dict):
            continue
        records = result.get("evidence") or []
        if not isinstance(records, list):
            continue
        for record in records:
            if isinstance(record, dict) and isinstance(record.get("chunk_id"), str):
                found.add(record["chunk_id"])
    return found


def _restore_budget(
    state: dict[str, Any],
) -> tuple[int, int, int, int, list[dict[str, Any]]]:
    used = state.get("refinement_budget_used")
    if not isinstance(used, dict):
        return 0, 0, 0, 0, []
    history = [dict(item) for item in state.get("refinement_history") or [] if isinstance(item, dict)]
    return (
        _stored_counter(used.get("rounds")),
        _stored_counter(used.get("tasks")),
        _stored_counter(used.get("planning_attempts")),
        _stored_counter(used.get("stalls")),
        history,
    )


def _stored_counter(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("refinement budget is invalid")
    return value


def _budget_snapshot(history: list[dict[str, Any]], rounds_done: int) -> dict[str, int]:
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


def _fingerprint(claims: list[dict[str, Any]]) -> tuple[Any, ...]:
    rows = []
    for claim in claims:
        rows.append(
            (
                claim.get("claim_id"),
                claim.get("support_status"),
                tuple(claim.get("supporting_references") or []),
                tuple(claim.get("contradicting_references") or []),
                tuple(claim.get("unresolved_references") or []),
            )
        )
    return tuple(rows)


def _chunks(evidence: list[dict[str, Any]], metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(evidence) != len(metadata):
        return []
    extracted = extract_evidence_records(evidence, metadata)
    return dedupe_chunks(extracted["chunks"])
