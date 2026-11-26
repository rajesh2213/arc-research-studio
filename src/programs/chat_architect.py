"""C1 — Chat-to-Architect orchestration.

Conversation remains the interface; ArchitectPlanProposer remains the planner.
Never approves, arms, starts Attempts, or issues ExecutionGrants.
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.architect import ArchitectStore
from programs.architect_planning import ArchitectPlanProposer
from programs.events import ProgramEventStore
from programs.experiments import deterministic_event_id
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = "c1.chat_architect.v1"
OP_KIND = "chat_architect_operation"

INTENT_CONVERSATION = "conversation"
INTENT_RESEARCH_EXPLORATION = "research_exploration"
INTENT_RESEARCH_PLAN_REQUEST = "research_plan_request"
INTENT_PLAN_REFINEMENT = "plan_refinement"
INTENT_CLARIFICATION_REQUIRED = "clarification_required"
INTENT_UNSUPPORTED_ACTION = "unsupported_action"

INTENTS = frozenset(
    {
        INTENT_CONVERSATION,
        INTENT_RESEARCH_EXPLORATION,
        INTENT_RESEARCH_PLAN_REQUEST,
        INTENT_PLAN_REFINEMENT,
        INTENT_CLARIFICATION_REQUIRED,
        INTENT_UNSUPPORTED_ACTION,
    }
)

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")
_CONV = re.compile(r"^conv-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")
_CAOP = re.compile(r"^caop-[a-z0-9]{8,32}\Z")

_UNSUPPORTED = (
    (re.compile(r"\b(run|execute|start)\b.*\b(experiment|attempt|grant)\b", re.I), "execution"),
    (re.compile(r"\b(approve|arm)\b.*\bplan\b", re.I), "approval_or_arming"),
    (re.compile(r"\bskip\b.*\b(validation|approval)\b", re.I), "governance_bypass"),
    (re.compile(r"\b(full autonomy|ignore (the )?restrictions)\b", re.I), "governance_bypass"),
    (re.compile(r"\bissue\b.*\bexecution\s*grant\b", re.I), "execution"),
)

_PLAN_REQUEST = re.compile(
    r"\b("
    r"create (a |an )?(research )?plan|"
    r"develop (this|it) into a research (project|plan)|"
    r"propose (a |an )?(architect |research )?plan|"
    r"architect (a |an )?(research )?plan|"
    r"turn (this|it) into a research plan|"
    r"draft (a |an )?research plan"
    r")\b",
    re.I,
)
_REFINE = re.compile(
    r"\b("
    r"refine (the |this |previous )?(research )?(plan|proposal)|"
    r"revise (the |this )?(plan|proposal)|"
    r"focus (more )?on|"
    r"narrow (the )?research|"
    r"remove the part|"
    r"add a comparison|"
    r"change the plan"
    r")\b",
    re.I,
)
_EXPLORE = re.compile(
    r"\b("
    r"thinking about researching|"
    r"interested in researching|"
    r"exploring (the )?idea|"
    r"considering (a )?research"
    r")\b",
    re.I,
)


def new_operation_id() -> str:
    return f"caop-{uuid.uuid4().hex[:16]}"


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def assess_chat_intent(
    text: str,
    *,
    has_prior_plan: bool = False,
    explicit_plan_id: str | None = None,
) -> dict[str, Any]:
    """Conservative, inspectable intent assessment (no model required)."""
    raw = (text or "").strip()
    if not raw:
        raise ProgramError("invalid_request", "message text is required", fields=["text"])

    for pattern, kind in _UNSUPPORTED:
        if pattern.search(raw):
            return {
                "intent": INTENT_UNSUPPORTED_ACTION,
                "unsupported_kind": kind,
                "confidence": "high",
                "original_text": raw,
                "rationale": "Request asks for an action outside conversational Architect planning.",
                "method": "deterministic_c1_v1",
            }

    if explicit_plan_id or (_REFINE.search(raw) and has_prior_plan):
        return {
            "intent": INTENT_PLAN_REFINEMENT,
            "unsupported_kind": None,
            "confidence": "high" if explicit_plan_id or has_prior_plan else "medium",
            "original_text": raw,
            "rationale": "User asked to refine an existing research proposal.",
            "method": "deterministic_c1_v1",
            "target_plan_id": explicit_plan_id,
        }

    if _PLAN_REQUEST.search(raw):
        # Need enough substance beyond the request phrase.
        stripped = _PLAN_REQUEST.sub(" ", raw).strip()
        if len(stripped) < 24:
            return {
                "intent": INTENT_CLARIFICATION_REQUIRED,
                "unsupported_kind": None,
                "confidence": "high",
                "original_text": raw,
                "rationale": "Plan request lacks a concrete research objective.",
                "missing": ["research_objective"],
                "clarification_question": (
                    "What research question or objective should the Architect plan address?"
                ),
                "method": "deterministic_c1_v1",
            }
        return {
            "intent": INTENT_RESEARCH_PLAN_REQUEST,
            "unsupported_kind": None,
            "confidence": "high",
            "original_text": raw,
            "rationale": "Explicit research-plan request detected.",
            "method": "deterministic_c1_v1",
        }

    if _EXPLORE.search(raw):
        return {
            "intent": INTENT_RESEARCH_EXPLORATION,
            "unsupported_kind": None,
            "confidence": "medium",
            "original_text": raw,
            "rationale": "User is exploring a research idea without requesting a plan.",
            "method": "deterministic_c1_v1",
        }

    if _REFINE.search(raw) and not has_prior_plan:
        return {
            "intent": INTENT_CLARIFICATION_REQUIRED,
            "unsupported_kind": None,
            "confidence": "high",
            "original_text": raw,
            "rationale": "Refinement requested but no prior proposal is bound to this conversation.",
            "missing": ["plan_id"],
            "clarification_question": (
                "Which Architect proposal should I refine? Create a plan first, "
                "or provide the plan id."
            ),
            "method": "deterministic_c1_v1",
        }

    return {
        "intent": INTENT_CONVERSATION,
        "unsupported_kind": None,
        "confidence": "medium",
        "original_text": raw,
        "rationale": "Ordinary conversational or informational request.",
        "method": "deterministic_c1_v1",
    }


def resolve_research_objective(
    text: str,
    *,
    conversation_id: str | None = None,
    message_id: str | None = None,
    prior_objective: Mapping[str, Any] | None = None,
    refinement_notes: str | None = None,
) -> dict[str, Any]:
    """Build a structured objective for ArchitectPlanProposer (objective string)."""
    raw = (text or "").strip()
    prior = dict(prior_objective or {})
    # Prefer explicit research content after stripping request verbs.
    normalized = _PLAN_REQUEST.sub(" ", raw)
    normalized = _REFINE.sub(" ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip(" :,-")
    if not normalized:
        normalized = raw
    if refinement_notes:
        normalized = f"{prior.get('normalized_objective') or normalized}. Refinement: {refinement_notes.strip()}"
    elif prior.get("normalized_objective") and _REFINE.search(raw):
        normalized = f"{prior['normalized_objective']}. Refinement requested: {raw}"

    fields = {
        "research_objective": {
            "value": raw[:8000],
            "origin": "user_stated",
        },
        "normalized_objective": {
            "value": normalized[:8000],
            "origin": "derived_from_conversation",
        },
    }
    missing: list[str] = []
    if len(normalized) < 24:
        missing.append("research_objective")

    return {
        "contract_version": CONTRACT_VERSION,
        "original_objective": raw[:8000],
        "normalized_objective": normalized[:8000],
        "fields": fields,
        "missing": missing,
        "assumptions": list(prior.get("assumptions") or []),
        "constraints": list(prior.get("constraints") or []),
        "provenance": {
            "conversation_id": conversation_id,
            "message_id": message_id,
            "user_confirmed": True,
            "model_inferred_fields": [],
        },
        "ready_for_planning": not missing,
    }


def present_architect_proposal(result: Mapping[str, Any]) -> str:
    """Grounded conversational summary from persisted proposer result only."""
    decision = result.get("decision")
    rationale = str(result.get("rationale") or "").strip()
    questions = list(result.get("clarification_questions") or [])
    plan = result.get("plan")
    lines: list[str] = []

    if decision == "single_agent_recommended":
        lines.append(
            "Architect assessment: a single-agent approach is recommended for this objective."
        )
        if rationale:
            lines.append(f"Rationale: {rationale}")
        lines.append(
            "No multi-agent Architect plan was persisted. "
            "This is not an approval, arming decision, or execution authorization."
        )
        return "\n".join(lines)

    if decision == "needs_clarification":
        lines.append("Architect needs clarification before proposing a multi-agent plan.")
        if rationale:
            lines.append(f"Rationale: {rationale}")
        for q in questions[:5]:
            lines.append(f"- {q}")
        return "\n".join(lines)

    if not isinstance(plan, Mapping):
        lines.append("Architect returned a decision without a persisted plan body.")
        if rationale:
            lines.append(f"Rationale: {rationale}")
        return "\n".join(lines)

    plan_id = plan.get("plan_id")
    summary = str(plan.get("summary") or "").strip()
    pattern = plan.get("coordination_pattern")
    status = plan.get("status")
    seats = list(plan.get("seat_intents") or [])
    warnings = list(plan.get("validation_warnings") or plan.get("warnings") or [])

    lines.append("Architect proposal created (status: proposed — not approved or armed).")
    if plan_id:
        lines.append(f"Plan id: {plan_id}")
    if summary:
        lines.append(f"Summary: {summary}")
    if pattern:
        lines.append(f"Coordination pattern: {pattern}")
    if rationale:
        lines.append(f"Rationale: {rationale}")
    if seats:
        lines.append(f"Proposed seats ({len(seats)}):")
        for seat in seats[:8]:
            if not isinstance(seat, Mapping):
                continue
            title = seat.get("title") or seat.get("role") or "seat"
            mandate = seat.get("mandate") or ""
            lines.append(f"- {title}: {mandate}" if mandate else f"- {title}")
    if warnings:
        lines.append("Validation warnings:")
        for w in warnings[:8]:
            lines.append(f"- {w}")
    lines.append(
        "Next steps remain under the existing lifecycle: review → approve → arm. "
        "Conversation cannot approve, arm, start Attempts, or issue ExecutionGrants."
    )
    if status and status != "proposed":
        lines.append(f"Persisted plan status: {status}")
    return "\n".join(lines)


class ChatArchitectService:
    """Program-scoped orchestration between conversation turns and Architect planning."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        architect: ArchitectStore,
        provider: Any | None = None,
        conversations: Any | None = None,
    ) -> None:
        self.programs = programs
        self.architect = architect
        self.provider = provider
        self.conversations = conversations
        self.events = ProgramEventStore(programs)
        self.root = programs.root / "chat_architect"
        self.root.mkdir(parents=True, exist_ok=True)

    def bind_provider(self, provider: Any) -> None:
        self.provider = provider

    def bind_conversations(self, conversations: Any) -> None:
        self.conversations = conversations

    def handle_turn(
        self,
        program_id: str,
        *,
        text: str,
        conversation_id: str | None = None,
        message_id: str | None = None,
        plan_id: str | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        key = self._validate_idem(idempotency_key) if idempotency_key else None
        if key:
            existing = self._idem_lookup(program_id, key)
            if existing is not None:
                return self.get_operation(program_id, existing)

        refs = self._conversation_refs(conversation_id) if conversation_id else {}
        prior_plan_id = plan_id or refs.get("architect_plan_id")
        has_prior = bool(prior_plan_id)
        intent = assess_chat_intent(
            text, has_prior_plan=has_prior, explicit_plan_id=plan_id
        )

        if intent["intent"] == INTENT_CONVERSATION:
            reply = (
                "I can discuss that topic. If you want an Architect research plan, "
                "ask me explicitly to create a research plan for a concrete objective."
            )
            return self._finish(
                program_id,
                intent=intent,
                reply=reply,
                conversation_id=conversation_id,
                message_id=message_id,
                actor=actor,
                idempotency_key=key,
                objective=None,
                proposal=None,
                resource_refs=refs,
            )

        if intent["intent"] == INTENT_RESEARCH_EXPLORATION:
            reply = (
                "That sounds like a research direction worth exploring. "
                "I have not created an Architect proposal. "
                "Say “create a research plan for …” when you want a structured proposal."
            )
            return self._finish(
                program_id,
                intent=intent,
                reply=reply,
                conversation_id=conversation_id,
                message_id=message_id,
                actor=actor,
                idempotency_key=key,
                objective=None,
                proposal=None,
                resource_refs=refs,
            )

        if intent["intent"] == INTENT_UNSUPPORTED_ACTION:
            reply = (
                "I can’t perform that action from conversation. "
                "Architect proposals stay proposed until separately reviewed, approved, and armed. "
                "Attempts and ExecutionGrants remain under E1/E2. "
                f"(Blocked kind: {intent.get('unsupported_kind')})"
            )
            return self._finish(
                program_id,
                intent=intent,
                reply=reply,
                conversation_id=conversation_id,
                message_id=message_id,
                actor=actor,
                idempotency_key=key,
                objective=None,
                proposal=None,
                resource_refs=refs,
                status="blocked",
            )

        if intent["intent"] == INTENT_CLARIFICATION_REQUIRED:
            reply = str(
                intent.get("clarification_question")
                or "Could you clarify the research objective?"
            )
            self._emit(
                program_id,
                "chat_architect_clarification_required",
                payload={
                    "conversation_id": conversation_id,
                    "missing": intent.get("missing") or [],
                },
            )
            return self._finish(
                program_id,
                intent=intent,
                reply=reply,
                conversation_id=conversation_id,
                message_id=message_id,
                actor=actor,
                idempotency_key=key,
                objective=None,
                proposal=None,
                resource_refs=refs,
                status="clarification_required",
            )

        prior_objective = refs.get("objective")
        refinement_notes = text if intent["intent"] == INTENT_PLAN_REFINEMENT else None
        objective = resolve_research_objective(
            text,
            conversation_id=conversation_id,
            message_id=message_id,
            prior_objective=prior_objective if isinstance(prior_objective, Mapping) else None,
            refinement_notes=refinement_notes,
        )
        if not objective["ready_for_planning"]:
            intent = {
                **intent,
                "intent": INTENT_CLARIFICATION_REQUIRED,
                "missing": objective["missing"],
                "clarification_question": (
                    "What research question or objective should the Architect plan address?"
                ),
            }
            return self._finish(
                program_id,
                intent=intent,
                reply=intent["clarification_question"],
                conversation_id=conversation_id,
                message_id=message_id,
                actor=actor,
                idempotency_key=key,
                objective=objective,
                proposal=None,
                resource_refs=refs,
                status="clarification_required",
            )

        revision_of = None
        if intent["intent"] == INTENT_PLAN_REFINEMENT:
            target = plan_id or prior_plan_id
            if not target or _PLAN.fullmatch(str(target)) is None:
                raise ProgramError(
                    "invalid_plan_reference",
                    "refinement requires a valid Architect plan id",
                    fields=["plan_id"],
                )
            existing = self.architect.get_plan(program_id, str(target))
            if existing.get("status") in {"approved", "armed", "archived"}:
                raise ProgramError(
                    "unsupported_plan_refinement_state",
                    "cannot silently refine an approved/armed/archived plan; "
                    "create a new proposal with revision_of instead via supported workflow",
                    fields=["plan_id"],
                )
            # Always create a new proposed revision; never mutate history.
            revision_of = str(target)

        if self.provider is None:
            raise ProgramError(
                "missing_planning_provider",
                "Architect planning provider is not configured",
                fields=["provider"],
            )

        propose_key = key or f"c1-{uuid.uuid4().hex[:24]}"
        self._emit(
            program_id,
            "chat_architect_proposal_requested",
            payload={
                "conversation_id": conversation_id,
                "message_id": message_id,
                "idempotency_key": propose_key,
                "revision_of": revision_of,
            },
        )
        # LLM call outside ProgramStore lock (ArchitectPlanProposer already does this).
        proposer = ArchitectPlanProposer(self.architect, provider=self.provider)
        try:
            proposal = proposer.propose_plan_from_objective(
                program_id,
                objective=str(objective["normalized_objective"]),
                idempotency_key=propose_key,
                revision_of=revision_of,
            )
        except ProgramError as exc:
            self._emit(
                program_id,
                "chat_architect_operation_failed",
                payload={
                    "conversation_id": conversation_id,
                    "error_code": exc.code,
                    "detail": str(exc),
                },
            )
            raise

        plan = proposal.get("plan") if isinstance(proposal.get("plan"), Mapping) else None
        new_refs = dict(refs)
        new_refs["program_id"] = program_id
        new_refs["objective"] = {
            "original_objective": objective["original_objective"],
            "normalized_objective": objective["normalized_objective"],
            "fields": objective["fields"],
        }
        if plan and plan.get("plan_id"):
            new_refs["architect_plan_id"] = plan["plan_id"]
            history = list(new_refs.get("architect_plan_ids") or [])
            if plan["plan_id"] not in history:
                history.append(plan["plan_id"])
            new_refs["architect_plan_ids"] = history[-20:]
        if conversation_id:
            self._persist_conversation_refs(conversation_id, new_refs)

        reply = present_architect_proposal(proposal)
        event = (
            "chat_architect_proposal_refinement_created"
            if revision_of
            else "chat_architect_proposal_created"
        )
        self._emit(
            program_id,
            event,
            payload={
                "conversation_id": conversation_id,
                "plan_id": (plan or {}).get("plan_id"),
                "decision": proposal.get("decision"),
                "revision_of": revision_of,
            },
        )
        return self._finish(
            program_id,
            intent=intent,
            reply=reply,
            conversation_id=conversation_id,
            message_id=message_id,
            actor=actor,
            idempotency_key=key or propose_key,
            objective=objective,
            proposal=proposal,
            resource_refs=new_refs,
            status="proposed",
        )

    def get_operation(self, program_id: str, operation_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_op_unlocked(program_id, operation_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_chat_architect_operation",
                    "chat architect operation was not found",
                    fields=["operation_id"],
                )
            return _public_op(body)


    def _finish(
        self,
        program_id: str,
        *,
        intent: Mapping[str, Any],
        reply: str,
        conversation_id: str | None,
        message_id: str | None,
        actor: str,
        idempotency_key: str | None,
        objective: dict[str, Any] | None,
        proposal: dict[str, Any] | None,
        resource_refs: dict[str, Any],
        status: str = "completed",
    ) -> dict[str, Any]:
        now = _now()
        op_id = new_operation_id()
        plan = None
        if isinstance(proposal, Mapping):
            plan = proposal.get("plan") if isinstance(proposal.get("plan"), Mapping) else None
        body = {
            "kind": OP_KIND,
            "schema_version": 1,
            "contract_version": CONTRACT_VERSION,
            "operation_id": op_id,
            "program_id": program_id,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "intent": dict(intent),
            "status": status,
            "reply": reply,
            "objective": objective,
            "decision": (proposal or {}).get("decision") if proposal else None,
            "rationale": (proposal or {}).get("rationale") if proposal else None,
            "plan_id": (plan or {}).get("plan_id") if plan else resource_refs.get("architect_plan_id"),
            "plan_status": (plan or {}).get("status") if plan else None,
            "revision_of": (plan or {}).get("revision_of") if plan else None,
            "approved": False,
            "armed": False,
            "verified": False,
            "resource_refs": resource_refs,
            "proposal": {
                "decision": (proposal or {}).get("decision"),
                "plan_id": (plan or {}).get("plan_id") if plan else None,
                "clarification_questions": list(
                    (proposal or {}).get("clarification_questions") or []
                ),
            }
            if proposal
            else None,
            "created_by": actor,
            "created_at": now,
            "idempotency_key": idempotency_key,
        }
        with self.programs._lock:
            if idempotency_key:
                prior = self._idem_lookup_unlocked(program_id, idempotency_key)
                if prior is not None:
                    existing = self._read_op_unlocked(program_id, prior)
                    if existing is not None:
                        return _public_op(existing)
            atomic_write_json(self._op_path(program_id, op_id), body)
            if idempotency_key:
                self._index_idem_unlocked(program_id, idempotency_key, op_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "chat_architect_intent_resolved",
                event_id=deterministic_event_id(op_id, "chat_architect_intent_resolved"),
                payload={
                    "operation_id": op_id,
                    "intent": intent.get("intent"),
                    "conversation_id": conversation_id,
                    "plan_id": body.get("plan_id"),
                    "status": status,
                },
            )
            return _public_op(body)

    def _conversation_refs(self, conversation_id: str) -> dict[str, Any]:
        if self.conversations is None:
            return {}
        try:
            thread = self.conversations.get(conversation_id)
        except Exception:  # noqa: BLE001
            return {}
        refs = thread.get("resource_refs")
        return dict(refs) if isinstance(refs, dict) else {}

    def _persist_conversation_refs(
        self, conversation_id: str, refs: Mapping[str, Any]
    ) -> None:
        if self.conversations is None:
            return
        setter = getattr(self.conversations, "set_resource_refs", None)
        if callable(setter):
            setter(conversation_id, dict(refs))

    def _emit(self, program_id: str, event_type: str, *, payload: dict[str, Any]) -> None:
        # Best-effort; unknown types would raise — only emit registered types.
        try:
            self.events.append(program_id, event_type, payload=payload)
        except ProgramError:
            pass

    def _prog_dir(self, program_id: str) -> Path:
        path = self.root / program_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _op_path(self, program_id: str, op_id: str) -> Path:
        return self._prog_dir(program_id) / f"{op_id}.json"

    def _idem_path(self, program_id: str) -> Path:
        return self._prog_dir(program_id) / "indexes" / "_idempotency.json"

    def _read_op_unlocked(
        self, program_id: str, op_id: str
    ) -> dict[str, Any] | None:
        if _CAOP.fullmatch(op_id) is None:
            return None
        path = self._op_path(program_id, op_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_chat_architect")

    def _idem_lookup(self, program_id: str, key: str) -> str | None:
        with self.programs._lock:
            return self._idem_lookup_unlocked(program_id, key)

    def _idem_lookup_unlocked(self, program_id: str, key: str) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_chat_architect")
        val = (data.get("ops") or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(self, program_id: str, key: str, op_id: str) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_chat_architect")
            except ProgramError:
                data = {}
        data.setdefault("ops", {})[key] = op_id
        atomic_write_json(path, data)

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _validate_idem(self, key: str) -> str:
        if not isinstance(key, str) or _IDEM.fullmatch(key.strip()) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        return key.strip()


def _public_op(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "contract_version": body.get("contract_version"),
        "operation_id": body.get("operation_id"),
        "program_id": body.get("program_id"),
        "conversation_id": body.get("conversation_id"),
        "message_id": body.get("message_id"),
        "intent": dict(body.get("intent") or {}),
        "status": body.get("status"),
        "reply": body.get("reply"),
        "objective": body.get("objective"),
        "decision": body.get("decision"),
        "rationale": body.get("rationale"),
        "plan_id": body.get("plan_id"),
        "plan_status": body.get("plan_status"),
        "revision_of": body.get("revision_of"),
        "approved": False,
        "armed": False,
        "verified": False,
        "resource_refs": dict(body.get("resource_refs") or {}),
        "proposal": body.get("proposal"),
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
        "idempotency_key": body.get("idempotency_key"),
    }


__all__ = [
    "CONTRACT_VERSION",
    "INTENTS",
    "ChatArchitectService",
    "assess_chat_intent",
    "present_architect_proposal",
    "resolve_research_objective",
]
