"""O3 — Bounded autonomy policy and deterministic enforcement.

Governs research-planning automation only. Never issues ExecutionGrants,
starts live experiments, applies F4 verification, or grants LLM-authored
permissions. Autonomous arming is hard-denied because ArchitectStore.arm
always creates Attempt records.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any, Mapping

from programs.architect_planning import (
    DEFAULT_EXECUTION_MODE,
    EXECUTION_MODES,
    normalise_execution_mode,
)
from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = 1
POLICY_KIND = "research_autonomy_policy"
DECISION_KIND = "research_autonomy_decision"
OP_KIND = "research_autonomy_operation"

DEFAULT_MODE = DEFAULT_EXECUTION_MODE  # ASK

# Permissions — each independently configurable; never inferred from mode alone.
PERMISSIONS = frozenset(
    {
        "generate_plans",
        "select_recommendations",
        "accept_m9_proposals",
        "approve_architect_plans",
        "arm_architect_plans",  # always denied in O3 (arm creates Attempts)
        "create_or_start_attempts",  # always denied
        "execute_live_experiments",  # always denied
        "issue_execution_grants",  # always denied
        "change_autonomy_policy",  # operator only; never autonomous
    }
)

ALWAYS_DENIED = frozenset(
    {
        "arm_architect_plans",
        "create_or_start_attempts",
        "execute_live_experiments",
        "issue_execution_grants",
        "change_autonomy_policy",
    }
)

ACTIONS = frozenset(
    {
        "generate_plans",
        "select_recommendations",
        "accept_m9_proposals",
        "approve_architect_plans",
        "arm_architect_plans",
        "create_or_start_attempts",
        "execute_live_experiments",
        "issue_execution_grants",
        "change_autonomy_policy",
        "pause_autonomy",
        "resume_autonomy",
        "disable_autonomy",
        "emergency_stop",
    }
)

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_POL = re.compile(r"^apol-[a-z0-9]{8,32}\Z")
_ADEC = re.compile(r"^adec-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

DEFAULT_LIMITS = {
    "max_autonomous_approvals": 10,
    "max_autonomous_m9_accepts": 10,
    "max_autonomous_arms": 0,  # hard zero — arm creates Attempts
    "max_seats_per_plan": 6,
    "max_tasks_per_plan": 6,
    "max_concurrent_runs": 4,
    "max_active_workstreams": 16,
    "max_replan_rounds": 3,
}


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def default_permissions_for_mode(mode: str) -> dict[str, bool]:
    """Mode alone does not grant all permissions."""
    base = {p: False for p in sorted(PERMISSIONS)}
    if mode == "ASK":
        return base
    if mode == "SINGLE_AGENT_ONLY":
        base["generate_plans"] = True
        return base
    if mode == "AUTONOMOUS_WITHIN_LIMITS":
        # Opt-in defaults still conservative: generate + select only.
        base["generate_plans"] = True
        base["select_recommendations"] = True
        # accept_m9 / approve remain False until operator enables them.
        return base
    return base


class AutonomyStore:
    """Program-scoped autonomy policy, decisions, and enforcement."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        architect: Any | None = None,
        replanning: Any | None = None,
        workstreams: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "autonomy"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self.architect = architect
        self.replanning = replanning
        self.workstreams = workstreams

    def bind_architect(self, architect: Any) -> None:
        self.architect = architect

    def bind_replanning(self, replanning: Any) -> None:
        self.replanning = replanning

    def bind_workstreams(self, workstreams: Any) -> None:
        self.workstreams = workstreams


    def get_policy(self, program_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_policy_unlocked(program_id)
            if body is None:
                return self._default_policy(program_id)
            return _public_policy(body)

    def ensure_policy(
        self,
        program_id: str,
        *,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Create default ASK policy if missing. Never upgrades mode."""
        self._require_program(program_id)
        key = self._require_idem(idempotency_key or f"ensure:{program_id}")
        with self.programs._lock:
            existing = self._lookup_idem_unlocked(program_id, "ensure", key)
            if existing:
                body = self._read_policy_unlocked(program_id)
                if body is None:
                    raise ProgramError(
                        "corrupt_autonomy",
                        "idempotency references missing policy",
                        fields=["idempotency_key"],
                    )
                return _public_policy(body)
            body = self._read_policy_unlocked(program_id)
            if body is not None:
                self._index_idem_unlocked(
                    program_id, "ensure", key, str(body["policy_id"])
                )
                return _public_policy(body)
            body = self._default_policy(program_id)
            body["created_by"] = actor[:200]
            body["updated_by"] = actor[:200]
            now = _now()
            body["created_at"] = now
            body["updated_at"] = now
            body["effective_at"] = now
            self._write_policy_unlocked(program_id, body)
            self._append_history_unlocked(program_id, body)
            self._index_idem_unlocked(program_id, "ensure", key, body["policy_id"])
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomy_policy_created",
                event_id=deterministic_event_id(
                    body["policy_id"], "autonomy_policy_created"
                ),
                payload={
                    "policy_id": body["policy_id"],
                    "mode": body["mode"],
                    "version": body["policy_version"],
                },
            )
            return _public_policy(body)

    def update_policy(
        self,
        program_id: str,
        *,
        mode: str | None = None,
        permissions: dict[str, bool] | None = None,
        limits: dict[str, int] | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Operator-only policy mutation. Never callable as an autonomous action."""
        self._require_program(program_id)
        key = self._require_idem(idempotency_key or f"upd:{uuid.uuid4().hex[:12]}")
        mode_clean = None
        if mode is not None:
            mode_clean = normalise_execution_mode(mode)
        perms_patch: dict[str, bool] = {}
        if permissions is not None:
            if not isinstance(permissions, dict):
                raise ProgramError(
                    "invalid_autonomy_policy",
                    "permissions must be an object",
                    fields=["permissions"],
                )
            for name, val in permissions.items():
                if name not in PERMISSIONS:
                    raise ProgramError(
                        "invalid_autonomy_policy",
                        f"unknown permission: {name}",
                        fields=["permissions"],
                    )
                if not isinstance(val, bool):
                    raise ProgramError(
                        "invalid_autonomy_policy",
                        "permission values must be boolean",
                        fields=["permissions"],
                    )
                # Never allow always-denied permissions to become True
                if name in ALWAYS_DENIED and val is True:
                    raise ProgramError(
                        "permission_denied",
                        f"permission {name} cannot be enabled under O3",
                        fields=["permissions"],
                    )
                perms_patch[name] = val
        limits_patch = self._validate_limits_patch(limits)

        with self.programs._lock:
            existing_id = self._lookup_idem_unlocked(program_id, "update", key)
            if existing_id:
                body = self._read_policy_unlocked(program_id)
                if body is None:
                    raise ProgramError(
                        "corrupt_autonomy",
                        "update idempotency corrupt",
                        fields=["idempotency_key"],
                    )
                return _public_policy(body)

            body = self._read_policy_unlocked(program_id)
            if body is None:
                body = self._default_policy(program_id)
                body["created_by"] = actor[:200]
                body["created_at"] = _now()

            if body.get("emergency_stopped"):
                raise ProgramError(
                    "autonomy_emergency_stopped",
                    "clear emergency stop before updating policy",
                    fields=["emergency_stopped"],
                )

            prev_mode = body.get("mode")
            if mode_clean is not None:
                body["mode"] = mode_clean
                # Mode change resets to that mode's conservative defaults.
                # Explicit permissions patch (below) may then enable more.
                if mode_clean == "ASK" or prev_mode != mode_clean:
                    body["permissions"] = default_permissions_for_mode(mode_clean)
                for p in ALWAYS_DENIED:
                    body.setdefault("permissions", {})[p] = False

            if perms_patch:
                current = dict(
                    body.get("permissions")
                    or default_permissions_for_mode(
                        str(body.get("mode") or DEFAULT_MODE)
                    )
                )
                current.update(perms_patch)
                for p in ALWAYS_DENIED:
                    current[p] = False
                body["permissions"] = current

            if limits_patch:
                lim = dict(body.get("limits") or DEFAULT_LIMITS)
                lim.update(limits_patch)
                lim["max_autonomous_arms"] = 0
                body["limits"] = lim

            # Enabling AUTONOMOUS requires explicit mode set (not just permissions)
            if body.get("mode") == "AUTONOMOUS_WITHIN_LIMITS" and prev_mode != "AUTONOMOUS_WITHIN_LIMITS":
                body["enabled"] = True
                body["paused"] = False

            if body.get("mode") == "ASK":
                body["enabled"] = False
                body["paused"] = False

            if self._policy_path(program_id).is_file():
                body["policy_version"] = int(body.get("policy_version") or 1) + 1
            else:
                body["policy_version"] = 1
            body["updated_by"] = actor[:200]
            body["updated_at"] = _now()
            body["effective_at"] = body["updated_at"]
            self._write_policy_unlocked(program_id, body)
            self._append_history_unlocked(program_id, body)
            self._index_idem_unlocked(program_id, "update", key, body["policy_id"])

            event = "autonomy_policy_updated"
            if mode_clean == "AUTONOMOUS_WITHIN_LIMITS" and prev_mode != mode_clean:
                event = "autonomy_enabled"
            self.events.append_with_event_id_unlocked(
                program_id,
                event,
                event_id=deterministic_event_id(
                    body["policy_id"], event, str(body["policy_version"])
                ),
                payload={
                    "policy_id": body["policy_id"],
                    "mode": body["mode"],
                    "version": body["policy_version"],
                    "actor": actor,
                },
            )
            return _public_policy(body)

    def pause(self, program_id: str, *, actor: str = "operator.local") -> dict[str, Any]:
        return self._set_control(program_id, paused=True, actor=actor, event="autonomy_paused")

    def resume(self, program_id: str, *, actor: str = "operator.local") -> dict[str, Any]:
        return self._set_control(
            program_id, paused=False, actor=actor, event="autonomy_resumed", require_enabled=True
        )

    def disable(self, program_id: str, *, actor: str = "operator.local") -> dict[str, Any]:
        with self.programs._lock:
            body = self._require_policy_unlocked(program_id)
            body["mode"] = "ASK"
            body["enabled"] = False
            body["paused"] = False
            body["permissions"] = default_permissions_for_mode("ASK")
            body["policy_version"] = int(body.get("policy_version") or 1) + 1
            body["updated_by"] = actor[:200]
            body["updated_at"] = _now()
            body["effective_at"] = body["updated_at"]
            self._write_policy_unlocked(program_id, body)
            self._append_history_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomy_disabled",
                event_id=deterministic_event_id(
                    body["policy_id"], "autonomy_disabled", str(body["policy_version"])
                ),
                payload={"policy_id": body["policy_id"], "actor": actor},
            )
            return _public_policy(body)

    def emergency_stop(
        self, program_id: str, *, actor: str = "operator.local", rationale: str | None = None
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._read_policy_unlocked(program_id)
            if body is None:
                body = self._default_policy(program_id)
                body["created_at"] = _now()
                body["created_by"] = actor[:200]
            body["emergency_stopped"] = True
            body["enabled"] = False
            body["paused"] = True
            body["mode"] = "ASK"
            body["permissions"] = default_permissions_for_mode("ASK")
            body["emergency_stop_rationale"] = (rationale or "emergency_stop")[:4000]
            body["emergency_stopped_by"] = actor[:200]
            body["emergency_stopped_at"] = _now()
            body["policy_version"] = int(body.get("policy_version") or 1) + 1
            body["updated_by"] = actor[:200]
            body["updated_at"] = body["emergency_stopped_at"]
            body["effective_at"] = body["updated_at"]
            self._write_policy_unlocked(program_id, body)
            self._append_history_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomy_emergency_stopped",
                event_id=deterministic_event_id(
                    body["policy_id"], "autonomy_emergency_stopped", str(body["policy_version"])
                ),
                payload={
                    "policy_id": body["policy_id"],
                    "actor": actor,
                    "rationale": rationale,
                },
            )
            return _public_policy(body)

    def clear_emergency_stop(
        self, program_id: str, *, actor: str = "operator.local"
    ) -> dict[str, Any]:
        """Clear stop flag but leave mode ASK — re-enable requires explicit update."""
        with self.programs._lock:
            body = self._require_policy_unlocked(program_id)
            body["emergency_stopped"] = False
            body["mode"] = "ASK"
            body["enabled"] = False
            body["paused"] = False
            body["permissions"] = default_permissions_for_mode("ASK")
            body["policy_version"] = int(body.get("policy_version") or 1) + 1
            body["updated_by"] = actor[:200]
            body["updated_at"] = _now()
            body["effective_at"] = body["updated_at"]
            self._write_policy_unlocked(program_id, body)
            self._append_history_unlocked(program_id, body)
            return _public_policy(body)

    def list_history(self, program_id: str, *, limit: int = 50) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 200:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..200", fields=["limit"]
            )
        with self.programs._lock:
            rows = self._list_history_unlocked(program_id)
        return {
            "program_id": program_id,
            "history": rows[-limit:],
            "count": min(len(rows), limit),
        }


    def authorize(
        self,
        program_id: str,
        *,
        action: str,
        target: dict[str, Any] | None = None,
        resource_usage: dict[str, int] | None = None,
        actor: str = "autonomy.policy",
    ) -> dict[str, Any]:
        """Deterministic authorization. Never trusts LLM fields."""
        self._require_program(program_id)
        if action not in ACTIONS and action not in PERMISSIONS:
            decision = self._decision(
                program_id,
                action=action,
                result="denied",
                reason_code="unknown_action",
                rationale=f"unknown action {action!r}",
                actor=actor,
                target=target,
            )
            self._persist_decision(program_id, decision)
            return decision

        with self.programs._lock:
            policy = self._read_policy_unlocked(program_id)
            if policy is None:
                # Fail closed as ASK without permissions
                policy = self._default_policy(program_id)
            decision = self._evaluate_unlocked(
                program_id,
                policy=policy,
                action=action,
                target=target or {},
                resource_usage=resource_usage or {},
                actor=actor,
            )
            self._write_decision_unlocked(program_id, decision)
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomy_decision_recorded",
                event_id=deterministic_event_id(
                    decision["decision_id"], "autonomy_decision_recorded"
                ),
                payload={
                    "decision_id": decision["decision_id"],
                    "action": action,
                    "result": decision["result"],
                    "reason_code": decision["reason_code"],
                    "policy_version": decision["policy_version"],
                },
            )
            return dict(decision)

    def get_decision(self, program_id: str, decision_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_decision_unlocked(program_id, decision_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_autonomy_decision",
                    "decision was not found",
                    fields=["decision_id"],
                )
            return dict(body)

    def list_decisions(
        self, program_id: str, *, limit: int = 50
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 200:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..200", fields=["limit"]
            )
        with self.programs._lock:
            rows = self._list_decisions_unlocked(program_id)
        return {
            "program_id": program_id,
            "decisions": rows[-limit:],
            "count": min(len(rows), limit),
        }

    def usage_snapshot(self, program_id: str) -> dict[str, Any]:
        """Authoritative usage from stores — unknown usage is not treated as zero."""
        self._require_program(program_id)
        policy = self.get_policy(program_id)
        usage: dict[str, Any] = {
            "autonomous_approvals": self._count_usage(program_id, "approve_architect_plans"),
            "autonomous_m9_accepts": self._count_usage(program_id, "accept_m9_proposals"),
            "autonomous_arms": self._count_usage(program_id, "arm_architect_plans"),
            "active_workstreams": None,
            "architect_plans": None,
        }
        if self.workstreams is not None:
            try:
                listed = self.workstreams.list_workstreams(program_id, limit=500)
                usage["active_workstreams"] = sum(
                    1
                    for w in listed.get("workstreams") or []
                    if w.get("status") not in {"closed", "abandoned"}
                )
            except ProgramError:
                usage["active_workstreams"] = None
                usage["active_workstreams_error"] = "unavailable"
        if self.architect is not None:
            try:
                plans = self.architect.list_plans(program_id)
                usage["architect_plans"] = len(plans)
            except ProgramError:
                usage["architect_plans"] = None
                usage["architect_plans_error"] = "unavailable"
        return {
            "program_id": program_id,
            "policy_version": policy.get("policy_version"),
            "limits": policy.get("limits"),
            "usage": usage,
            "mode": policy.get("mode"),
            "emergency_stopped": policy.get("emergency_stopped"),
            "paused": policy.get("paused"),
            "enabled": policy.get("enabled"),
        }


    def autonomous_accept_m9(
        self,
        program_id: str,
        round_id: str,
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Accept + materialize an M9 round when policy permits.

        Authority actor is autonomy.policy — never a forged operator identity.
        Does not approve or arm the resulting Architect plan.
        """
        if self.replanning is None:
            raise ProgramError(
                "unsupported_autonomy_action",
                "ReplanStore is required",
                fields=["replanning"],
            )
        key = self._require_idem(idempotency_key)
        cached = self._load_op_result(program_id, "m9_accept", key)
        if cached is not None:
            return cached

        auth = self.authorize(
            program_id,
            action="accept_m9_proposals",
            target={"round_id": round_id},
            actor="autonomy.policy",
        )
        if auth["result"] != "allowed":
            result = {
                "authorized": False,
                "decision": auth,
                "round": None,
                "plan": None,
            }
            self._store_op_result(program_id, "m9_accept", key, result)
            return result

        rnd = self.replanning.get_round(program_id, round_id)
        if rnd.get("status") not in {"awaiting_operator_review"}:
            raise ProgramError(
                "invalid_replan_status",
                "round is not awaiting review",
                fields=["status"],
            )
        for rec in rnd.get("recommendations") or []:
            if rec.get("selected") and rec.get("classification") in {
                "advisory_only",
                "blocked",
                "deferred",
            }:
                raise ProgramError(
                    "unsupported_recommendation",
                    "selected recommendation is not autonomously acceptable",
                    fields=["recommendations"],
                )

        # Effective replan allowance = stricter of M9 chain + O3 policy.
        chain = self.replanning.get_chain(program_id, str(rnd["chain_id"]))
        if chain.get("status") not in {"active"}:
            raise ProgramError(
                "invalid_replan_status",
                "replan chain is not active",
                fields=["chain_id"],
            )
        policy = self.get_policy(program_id)
        o3_cap = int((policy.get("limits") or {}).get("max_replan_rounds") or 0)
        m9_cap = int(chain.get("max_rounds") or 0)
        if o3_cap < 1 or m9_cap < 1:
            raise ProgramError(
                "limit_unavailable",
                "effective replan limit cannot be resolved",
                fields=["max_replan_rounds"],
            )
        effective = min(o3_cap, m9_cap)
        if int(rnd.get("round_number") or 0) > effective:
            raise ProgramError(
                "replan_limit_reached",
                f"round exceeds effective limit {effective}",
                fields=["max_replan_rounds"],
            )

        reserved = self._reserve_usage(
            program_id,
            action="accept_m9_proposals",
            usage_key="accept_m9_proposals",
            limit_key="max_autonomous_m9_accepts",
            target={"round_id": round_id},
            expected_policy_version=auth["policy_version"],
        )
        if reserved["result"] != "allowed":
            result = {
                "authorized": False,
                "decision": reserved,
                "round": None,
                "plan": None,
            }
            self._store_op_result(program_id, "m9_accept", key, result)
            return result

        try:
            accepted = self.replanning.accept_round(
                program_id,
                round_id,
                actor="autonomy.policy",
                rationale=(
                    f"autonomous accept under policy {reserved['policy_id']} "
                    f"v{reserved['policy_version']}"
                ),
                idempotency_key=f"o3-accept:{key}",
            )
            materialized = self.replanning.materialize_round(
                program_id,
                round_id,
                actor="autonomy.policy",
                idempotency_key=f"o3-mat:{key}",
            )
        except Exception:
            self._release_usage(program_id, "accept_m9_proposals")
            raise

        with self.programs._lock:
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomous_replan_accepted",
                event_id=deterministic_event_id(
                    round_id, "autonomous_replan_accepted", key
                ),
                payload={
                    "round_id": round_id,
                    "architect_plan_id": (materialized.get("plan") or {}).get(
                        "plan_id"
                    ),
                    "decision_id": reserved["decision_id"],
                    "policy_version": reserved["policy_version"],
                },
            )
        result = {
            "authorized": True,
            "decision": reserved,
            "round": accepted,
            "plan": materialized.get("plan"),
            "note": "Plan remains proposed; O3 did not approve or arm.",
            "verified": False,
        }
        self._store_op_result(program_id, "m9_accept", key, result)
        return result

    def autonomous_approve_plan(
        self,
        program_id: str,
        plan_id: str,
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Approve a proposed Architect plan when policy permits.

        Uses ArchitectStore.approve_plan. Never arms.
        """
        if self.architect is None:
            raise ProgramError(
                "unsupported_autonomy_action",
                "ArchitectStore is required",
                fields=["architect"],
            )
        key = self._require_idem(idempotency_key)
        cached = self._load_op_result(program_id, "plan_approve", key)
        if cached is not None:
            return cached

        auth = self.authorize(
            program_id,
            action="approve_architect_plans",
            target={"plan_id": plan_id},
            actor="autonomy.policy",
        )
        if auth["result"] != "allowed":
            result = {"authorized": False, "decision": auth, "plan": None}
            self._store_op_result(program_id, "plan_approve", key, result)
            return result

        plan = self.architect.get_plan(program_id, plan_id)
        if plan.get("status") != "proposed":
            raise ProgramError(
                "invalid_plan_status",
                "only proposed plans can be autonomously approved",
                fields=["status"],
            )
        policy = self.get_policy(program_id)
        if policy.get("mode") == "SINGLE_AGENT_ONLY":
            intents = plan.get("seat_intents") or []
            if len(intents) > 1:
                raise ProgramError(
                    "permission_denied",
                    "SINGLE_AGENT_ONLY forbids multi-seat autonomous approval",
                    fields=["seat_intents"],
                )
        seats = len(plan.get("seat_intents") or [])
        tasks = seats  # one task intent per seat in Architect plans
        lim = policy.get("limits") or {}
        if seats > int(lim.get("max_seats_per_plan") or 0):
            raise ProgramError(
                "budget_exceeded",
                "plan exceeds max_seats_per_plan",
                fields=["seat_intents"],
            )
        if tasks > int(lim.get("max_tasks_per_plan") or 0):
            raise ProgramError(
                "budget_exceeded",
                "plan exceeds max_tasks_per_plan",
                fields=["seat_intents"],
            )

        reserved = self._reserve_usage(
            program_id,
            action="approve_architect_plans",
            usage_key="approve_architect_plans",
            limit_key="max_autonomous_approvals",
            target={"plan_id": plan_id},
            expected_policy_version=auth["policy_version"],
        )
        if reserved["result"] != "allowed":
            result = {"authorized": False, "decision": reserved, "plan": None}
            self._store_op_result(program_id, "plan_approve", key, result)
            return result

        try:
            approved = self.architect.approve_plan(
                program_id,
                plan_id,
                approved_by="autonomy.policy",
            )
        except Exception:
            self._release_usage(program_id, "approve_architect_plans")
            raise

        with self.programs._lock:
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomous_plan_approved",
                event_id=deterministic_event_id(
                    plan_id, "autonomous_plan_approved", key
                ),
                payload={
                    "plan_id": plan_id,
                    "decision_id": reserved["decision_id"],
                    "policy_version": reserved["policy_version"],
                },
            )
        result = {
            "authorized": True,
            "decision": reserved,
            "plan": approved,
            "note": (
                "Approved only; arming remains a separate permission "
                "and is disabled in O3."
            ),
        }
        self._store_op_result(program_id, "plan_approve", key, result)
        return result

    def autonomous_arm_plan(
        self,
        program_id: str,
        plan_id: str,
        *,
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Hard-denied: ArchitectStore.arm always creates Attempt records."""
        key = self._require_idem(idempotency_key)
        auth = self.authorize(
            program_id,
            action="arm_architect_plans",
            target={"plan_id": plan_id},
            actor="autonomy.policy",
        )
        return {
            "authorized": False,
            "decision": auth,
            "plan": None,
            "note": (
                "O3 hard-denies autonomous arming because ArchitectStore.arm "
                "creates Attempt records even when start_attempts=false."
            ),
        }


    def _evaluate_unlocked(
        self,
        program_id: str,
        *,
        policy: Mapping[str, Any],
        action: str,
        target: Mapping[str, Any],
        resource_usage: Mapping[str, int],
        actor: str,
    ) -> dict[str, Any]:
        if policy.get("emergency_stopped"):
            return self._decision(
                program_id,
                action=action,
                result="denied",
                reason_code="emergency_stopped",
                rationale="emergency stop is active",
                actor=actor,
                target=target,
                policy=policy,
            )
        if policy.get("paused"):
            return self._decision(
                program_id,
                action=action,
                result="denied",
                reason_code="autonomy_paused",
                rationale="autonomy is paused",
                actor=actor,
                target=target,
                policy=policy,
            )

        mode = str(policy.get("mode") or DEFAULT_MODE)
        if mode not in EXECUTION_MODES:
            return self._decision(
                program_id,
                action=action,
                result="denied",
                reason_code="corrupt_policy",
                rationale="policy mode is invalid",
                actor=actor,
                target=target,
                policy=policy,
            )

        # Always-denied actions
        if action in ALWAYS_DENIED:
            return self._decision(
                program_id,
                action=action,
                result="denied",
                reason_code="hard_denied",
                rationale=f"{action} is outside O3 autonomous boundary",
                actor=actor,
                target=target,
                policy=policy,
            )

        if mode == "ASK":
            return self._decision(
                program_id,
                action=action,
                result="requires_operator",
                reason_code="ask_mode",
                rationale="ASK mode requires operator review for all autonomous decisions",
                actor=actor,
                target=target,
                policy=policy,
            )

        if not policy.get("enabled") and mode == "AUTONOMOUS_WITHIN_LIMITS":
            return self._decision(
                program_id,
                action=action,
                result="denied",
                reason_code="autonomy_disabled",
                rationale="AUTONOMOUS_WITHIN_LIMITS is not enabled",
                actor=actor,
                target=target,
                policy=policy,
            )

        perms = dict(policy.get("permissions") or {})
        if action in PERMISSIONS and not perms.get(action):
            return self._decision(
                program_id,
                action=action,
                result="requires_operator",
                reason_code="permission_not_granted",
                rationale=f"permission {action} is not enabled",
                actor=actor,
                target=target,
                policy=policy,
            )

        # Resource limits for countable autonomous actions
        limits = dict(policy.get("limits") or DEFAULT_LIMITS)
        usage_key = None
        limit_key = None
        if action == "approve_architect_plans":
            usage_key, limit_key = "approve_architect_plans", "max_autonomous_approvals"
        elif action == "accept_m9_proposals":
            usage_key, limit_key = "accept_m9_proposals", "max_autonomous_m9_accepts"
        elif action == "arm_architect_plans":
            usage_key, limit_key = "arm_architect_plans", "max_autonomous_arms"

        if usage_key and limit_key:
            try:
                used = self._count_usage_unlocked(program_id, usage_key, fail_closed=True)
            except ProgramError as exc:
                return self._decision(
                    program_id,
                    action=action,
                    result="denied",
                    reason_code=exc.code,
                    rationale=str(exc),
                    actor=actor,
                    target=target,
                    policy=policy,
                )
            cap = limits.get(limit_key)
            if cap is None:
                return self._decision(
                    program_id,
                    action=action,
                    result="denied",
                    reason_code="limit_unavailable",
                    rationale=f"limit {limit_key} cannot be resolved",
                    actor=actor,
                    target=target,
                    policy=policy,
                    usage={usage_key: used},
                )
            if not isinstance(cap, int) or isinstance(cap, bool):
                return self._decision(
                    program_id,
                    action=action,
                    result="denied",
                    reason_code="corrupt_policy",
                    rationale=f"limit {limit_key} is corrupt",
                    actor=actor,
                    target=target,
                    policy=policy,
                )
            if used >= cap:
                return self._decision(
                    program_id,
                    action=action,
                    result="denied",
                    reason_code="budget_exceeded",
                    rationale=f"{usage_key} budget exhausted ({used}/{cap})",
                    actor=actor,
                    target=target,
                    policy=policy,
                    usage={usage_key: used},
                )

        # Workstream limit when known
        if self.workstreams is not None and action in {
            "approve_architect_plans",
            "accept_m9_proposals",
        }:
            # Don't hold nested lock — workstreams.get may lock. Skip under lock;
            # callers re-check via usage_snapshot outside. Conservative: if
            # resource_usage provides active_workstreams, enforce it.
            aws = resource_usage.get("active_workstreams")
            cap_ws = limits.get("max_active_workstreams")
            if aws is not None and cap_ws is not None:
                if not isinstance(aws, int) or isinstance(aws, bool):
                    return self._decision(
                        program_id,
                        action=action,
                        result="denied",
                        reason_code="usage_unavailable",
                        rationale="active_workstreams usage is invalid",
                        actor=actor,
                        target=target,
                        policy=policy,
                    )
                if aws >= int(cap_ws):
                    return self._decision(
                        program_id,
                        action=action,
                        result="denied",
                        reason_code="budget_exceeded",
                        rationale="active workstream budget exhausted",
                        actor=actor,
                        target=target,
                        policy=policy,
                        usage={"active_workstreams": aws},
                    )

        return self._decision(
            program_id,
            action=action,
            result="allowed",
            reason_code="permitted",
            rationale="deterministic policy conditions satisfied",
            actor=actor,
            target=target,
            policy=policy,
        )

    def _decision(
        self,
        program_id: str,
        *,
        action: str,
        result: str,
        reason_code: str,
        rationale: str,
        actor: str,
        target: Mapping[str, Any] | None = None,
        policy: Mapping[str, Any] | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _now()
        return {
            "kind": DECISION_KIND,
            "schema_version": CONTRACT_VERSION,
            "decision_id": f"adec-{uuid.uuid4().hex[:16]}",
            "program_id": program_id,
            "policy_id": (policy or {}).get("policy_id"),
            "policy_version": (policy or {}).get("policy_version"),
            "mode": (policy or {}).get("mode") or DEFAULT_MODE,
            "action": action,
            "target": dict(target or {}),
            "result": result,
            "reason_code": reason_code,
            "rationale": rationale[:4000],
            "usage_snapshot": dict(usage or {}),
            "limits": dict((policy or {}).get("limits") or {}),
            "actor": actor[:200],
            "authority": "autonomy.policy",
            "created_at": now,
        }

    def _persist_decision(self, program_id: str, decision: Mapping[str, Any]) -> None:
        with self.programs._lock:
            self._write_decision_unlocked(program_id, decision)
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomy_decision_recorded",
                event_id=deterministic_event_id(
                    str(decision["decision_id"]), "autonomy_decision_recorded"
                ),
                payload={
                    "decision_id": decision["decision_id"],
                    "action": decision.get("action"),
                    "result": decision.get("result"),
                    "reason_code": decision.get("reason_code"),
                },
            )

    def _set_control(
        self,
        program_id: str,
        *,
        paused: bool,
        actor: str,
        event: str,
        require_enabled: bool = False,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._require_policy_unlocked(program_id)
            if body.get("emergency_stopped"):
                raise ProgramError(
                    "autonomy_emergency_stopped",
                    "clear emergency stop before pause/resume",
                    fields=["emergency_stopped"],
                )
            if require_enabled and body.get("mode") != "AUTONOMOUS_WITHIN_LIMITS":
                raise ProgramError(
                    "autonomy_disabled",
                    "resume requires AUTONOMOUS_WITHIN_LIMITS mode",
                    fields=["mode"],
                )
            body["paused"] = paused
            body["policy_version"] = int(body.get("policy_version") or 1) + 1
            body["updated_by"] = actor[:200]
            body["updated_at"] = _now()
            body["effective_at"] = body["updated_at"]
            self._write_policy_unlocked(program_id, body)
            self._append_history_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                event,
                event_id=deterministic_event_id(
                    body["policy_id"], event, str(body["policy_version"])
                ),
                payload={"policy_id": body["policy_id"], "actor": actor},
            )
            return _public_policy(body)

    def _default_policy(self, program_id: str) -> dict[str, Any]:
        return {
            "kind": POLICY_KIND,
            "schema_version": CONTRACT_VERSION,
            "policy_id": f"apol-{uuid.uuid4().hex[:16]}",
            "program_id": program_id,
            "policy_version": 1,
            "mode": DEFAULT_MODE,
            "enabled": False,
            "paused": False,
            "emergency_stopped": False,
            "permissions": default_permissions_for_mode(DEFAULT_MODE),
            "limits": dict(DEFAULT_LIMITS),
            "usage_counters": {
                "approve_architect_plans": 0,
                "accept_m9_proposals": 0,
                "arm_architect_plans": 0,
            },
            "created_by": "system",
            "updated_by": "system",
            "created_at": None,
            "updated_at": None,
            "effective_at": None,
            "note": (
                "Default ASK. Autonomy requires explicit operator opt-in. "
                "Arming is hard-denied under O3 because arm creates Attempts."
            ),
        }

    def _validate_limits_patch(
        self, limits: dict[str, int] | None
    ) -> dict[str, int]:
        if limits is None:
            return {}
        if not isinstance(limits, dict):
            raise ProgramError(
                "invalid_autonomy_policy",
                "limits must be an object",
                fields=["limits"],
            )
        out: dict[str, int] = {}
        ceilings = {
            "max_autonomous_approvals": 100,
            "max_autonomous_m9_accepts": 100,
            "max_autonomous_arms": 0,
            "max_seats_per_plan": 16,
            "max_tasks_per_plan": 16,
            "max_concurrent_runs": 16,
            "max_active_workstreams": 64,
            "max_replan_rounds": 10,
        }
        for key, val in limits.items():
            if key not in ceilings:
                raise ProgramError(
                    "invalid_autonomy_policy",
                    f"unknown limit: {key}",
                    fields=["limits"],
                )
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ProgramError(
                    "invalid_autonomy_policy",
                    f"limit {key} must be a non-negative integer",
                    fields=["limits"],
                )
            if val > ceilings[key]:
                raise ProgramError(
                    "invalid_autonomy_policy",
                    f"limit {key} exceeds hard ceiling {ceilings[key]}",
                    fields=["limits"],
                )
            if key == "max_autonomous_arms" and val != 0:
                raise ProgramError(
                    "permission_denied",
                    "max_autonomous_arms must remain 0 under O3",
                    fields=["limits"],
                )
            out[key] = val
        return out

    def _reserve_usage(
        self,
        program_id: str,
        *,
        action: str,
        usage_key: str,
        limit_key: str,
        target: Mapping[str, Any],
        expected_policy_version: int | None,
    ) -> dict[str, Any]:
        """Atomically re-authorize and increment the usage counter under lock."""
        with self.programs._lock:
            policy = self._read_policy_unlocked(program_id)
            if policy is None:
                policy = self._default_policy(program_id)
            if (
                expected_policy_version is not None
                and int(policy.get("policy_version") or 0) != int(expected_policy_version)
            ):
                return self._decision(
                    program_id,
                    action=action,
                    result="denied",
                    reason_code="stale_autonomy_authorization",
                    rationale="policy version changed before reservation",
                    actor="autonomy.policy",
                    target=target,
                    policy=policy,
                )
            decision = self._evaluate_unlocked(
                program_id,
                policy=policy,
                action=action,
                target=target,
                resource_usage={},
                actor="autonomy.policy",
            )
            self._write_decision_unlocked(program_id, decision)
            self.events.append_with_event_id_unlocked(
                program_id,
                "autonomy_decision_recorded",
                event_id=deterministic_event_id(
                    decision["decision_id"], "autonomy_decision_recorded"
                ),
                payload={
                    "decision_id": decision["decision_id"],
                    "action": action,
                    "result": decision["result"],
                    "reason_code": decision["reason_code"],
                    "policy_version": decision["policy_version"],
                },
            )
            if decision["result"] != "allowed":
                if decision["reason_code"] == "budget_exceeded":
                    self.events.append_with_event_id_unlocked(
                        program_id,
                        "autonomy_limit_reached",
                        event_id=deterministic_event_id(
                            str(policy.get("policy_id")),
                            "autonomy_limit_reached",
                            usage_key,
                            str(policy.get("policy_version")),
                        ),
                        payload={
                            "usage_key": usage_key,
                            "limit_key": limit_key,
                            "decision_id": decision["decision_id"],
                        },
                    )
                return decision
            counters = dict(policy.get("usage_counters") or {})
            if usage_key not in counters:
                raise ProgramError(
                    "usage_unavailable",
                    f"usage counter {usage_key} is missing",
                    fields=["usage_counters"],
                )
            counters[usage_key] = int(counters[usage_key]) + 1
            policy["usage_counters"] = counters
            policy["updated_at"] = _now()
            self._write_policy_unlocked(program_id, policy)
            return decision

    def _release_usage(self, program_id: str, key: str) -> None:
        with self.programs._lock:
            body = self._read_policy_unlocked(program_id)
            if body is None:
                return
            counters = dict(body.get("usage_counters") or {})
            val = counters.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                counters[key] = val - 1
                body["usage_counters"] = counters
                body["updated_at"] = _now()
                self._write_policy_unlocked(program_id, body)

    def _count_usage(self, program_id: str, key: str) -> int | None:
        with self.programs._lock:
            try:
                return self._count_usage_unlocked(program_id, key, fail_closed=False)
            except ProgramError:
                return None

    def _count_usage_unlocked(
        self, program_id: str, key: str, *, fail_closed: bool
    ) -> int:
        body = self._read_policy_unlocked(program_id)
        if body is None:
            if fail_closed:
                raise ProgramError(
                    "usage_unavailable",
                    "policy missing; usage cannot be resolved",
                    fields=["usage_counters"],
                )
            return 0
        counters = body.get("usage_counters")
        if not isinstance(counters, dict):
            raise ProgramError(
                "corrupt_autonomy",
                "usage counters missing",
                fields=["usage_counters"],
            )
        if key not in counters:
            if fail_closed:
                raise ProgramError(
                    "usage_unavailable",
                    f"usage counter {key} is missing",
                    fields=["usage_counters"],
                )
            return 0
        val = counters[key]
        if isinstance(val, bool) or not isinstance(val, int):
            raise ProgramError(
                "corrupt_autonomy",
                "usage counter is corrupt",
                fields=["usage_counters"],
            )
        return val

    def _load_op_result(
        self, program_id: str, bucket: str, key: str
    ) -> dict[str, Any] | None:
        with self.programs._lock:
            path = self._op_result_path(program_id, bucket, key)
            if not path.is_file():
                return None
            return read_json_object(path, corrupt_code="corrupt_autonomy")

    def _store_op_result(
        self,
        program_id: str,
        bucket: str,
        key: str,
        result: Mapping[str, Any],
    ) -> None:
        with self.programs._lock:
            path = self._op_result_path(program_id, bucket, key)
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(path, dict(result))
            self._index_idem_unlocked(
                program_id,
                bucket,
                key,
                str((result.get("decision") or {}).get("decision_id") or key),
            )

    def _op_result_path(self, program_id: str, bucket: str, key: str):
        safe = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return self._program_root(program_id) / "operations" / bucket / f"{safe}.json"

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _require_idem(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip() or _IDEM.fullmatch(key.strip()) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        return key.strip()

    def _require_policy_unlocked(self, program_id: str) -> dict[str, Any]:
        body = self._read_policy_unlocked(program_id)
        if body is None:
            raise ProgramError(
                "missing_autonomy_policy",
                "autonomy policy does not exist; call ensure_policy first",
                fields=["policy"],
            )
        return body


    def _program_root(self, program_id: str):
        path = self.root / program_id
        (path / "decisions").mkdir(parents=True, exist_ok=True)
        (path / "history").mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        (path / "operations").mkdir(parents=True, exist_ok=True)
        return path

    def _policy_path(self, program_id: str):
        return self._program_root(program_id) / "policy.json"

    def _decision_path(self, program_id: str, decision_id: str):
        return self._program_root(program_id) / "decisions" / f"{decision_id}.json"

    def _idem_path(self, program_id: str):
        return self._program_root(program_id) / "indexes" / "_idempotency.json"

    def _read_policy_unlocked(self, program_id: str):
        path = self._policy_path(program_id)
        if not path.is_file():
            return None
        body = read_json_object(path, corrupt_code="corrupt_autonomy")
        if body.get("kind") != POLICY_KIND:
            raise ProgramError(
                "corrupt_autonomy", "invalid policy kind", fields=["kind"]
            )
        return body

    def _write_policy_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(self._policy_path(program_id), dict(body))

    def _write_decision_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._decision_path(program_id, str(body["decision_id"])), dict(body)
        )

    def _read_decision_unlocked(self, program_id: str, decision_id: str):
        if _ADEC.fullmatch(decision_id) is None:
            return None
        path = self._decision_path(program_id, decision_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_autonomy")

    def _list_decisions_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "decisions"
        rows = []
        for path in sorted(root.glob("adec-*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_autonomy"))
            except ProgramError:
                continue
        return rows

    def _append_history_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        snap = {
            "policy_id": body.get("policy_id"),
            "policy_version": body.get("policy_version"),
            "mode": body.get("mode"),
            "enabled": body.get("enabled"),
            "paused": body.get("paused"),
            "emergency_stopped": body.get("emergency_stopped"),
            "permissions": dict(body.get("permissions") or {}),
            "limits": dict(body.get("limits") or {}),
            "updated_at": body.get("updated_at"),
            "updated_by": body.get("updated_by"),
        }
        path = (
            self._program_root(program_id)
            / "history"
            / f"v{body.get('policy_version')}-{uuid.uuid4().hex[:8]}.json"
        )
        atomic_write_json(path, snap)

    def _list_history_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "history"
        rows = []
        for path in sorted(root.glob("v*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_autonomy"))
            except ProgramError:
                continue
        return rows

    def _lookup_idem_unlocked(
        self, program_id: str, bucket: str, key: str
    ) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_autonomy")
        val = (data.get(bucket) or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(
        self, program_id: str, bucket: str, key: str, entity_id: str
    ) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_autonomy")
            except ProgramError:
                data = {}
        data.setdefault(bucket, {})[key] = entity_id
        atomic_write_json(path, data)


def _public_policy(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "policy_id": body.get("policy_id"),
        "program_id": body.get("program_id"),
        "policy_version": body.get("policy_version"),
        "mode": body.get("mode"),
        "enabled": bool(body.get("enabled")),
        "paused": bool(body.get("paused")),
        "emergency_stopped": bool(body.get("emergency_stopped")),
        "permissions": dict(body.get("permissions") or {}),
        "limits": dict(body.get("limits") or {}),
        "usage_counters": dict(body.get("usage_counters") or {}),
        "created_by": body.get("created_by"),
        "updated_by": body.get("updated_by"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "effective_at": body.get("effective_at"),
        "note": body.get("note"),
        "emergency_stop_rationale": body.get("emergency_stop_rationale"),
    }


__all__ = [
    "ALWAYS_DENIED",
    "AutonomyStore",
    "DEFAULT_LIMITS",
    "DEFAULT_MODE",
    "PERMISSIONS",
    "default_permissions_for_mode",
]
