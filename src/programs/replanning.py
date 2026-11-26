"""M9 — Adaptive replanning and bounded research iteration.

Consumes immutable M8 synthesis versions, proposes operator-reviewed replans,
and materializes accepted proposals as Architect *proposed* plans only.
Never approves, arms, or executes.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any, Mapping

from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = 1
CHAIN_KIND = "research_replan_chain"
ROUND_KIND = "research_replan_round"
OP_KIND = "research_replan_operation"
POLICY_KIND = "research_replan_policy"

DEFAULT_MAX_REPLAN_ROUNDS = 3
HARD_MAX_REPLAN_ROUNDS = 10

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_RPL = re.compile(r"^rpl-[a-z0-9]{8,32}\Z")
_RPR = re.compile(r"^rpr-[a-z0-9]{8,32}\Z")
_RPOP = re.compile(r"^rpop-[a-z0-9]{8,32}\Z")
_PLAN = re.compile(r"^aplan-[a-z0-9]{8,32}\Z")
_SYN = re.compile(r"^syn-[a-z0-9]{8,32}\Z")
_SYNV = re.compile(r"^synv-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

CHAIN_STATUSES = frozenset(
    {"active", "awaiting_research", "limit_reached", "closed"}
)
ROUND_STATUSES = frozenset(
    {
        "awaiting_operator_review",
        "accepted",
        "rejected",
        "materialized",
        "failed",
    }
)
REC_CLASSES = frozenset({"actionable", "advisory_only", "blocked", "deferred"})

# Keywords that cannot be materialized under current Architect/M4 contracts.
_ADVISORY_MARKERS = (
    "l1",
    "live execution",
    "execution grant",
    "verify claim",
    "verified",
    "arm plan",
    "autonomous",
)


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class ReplanStore:
    """Durable Program-scoped adaptive replanning."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        architect: Any | None = None,
        synthesis: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "replanning"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self.architect = architect
        self.synthesis = synthesis

    def bind_architect(self, architect: Any) -> None:
        self.architect = architect

    def bind_synthesis(self, synthesis: Any) -> None:
        self.synthesis = synthesis


    def get_policy(self, program_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_policy_unlocked(program_id)
            if body is None:
                return {
                    "kind": POLICY_KIND,
                    "schema_version": CONTRACT_VERSION,
                    "program_id": program_id,
                    "max_rounds": DEFAULT_MAX_REPLAN_ROUNDS,
                    "hard_maximum": HARD_MAX_REPLAN_ROUNDS,
                    "source": "default",
                    "verified": False,
                }
            return dict(body)

    def set_policy(
        self,
        program_id: str,
        *,
        max_rounds: int,
        actor: str = "operator.local",
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
            raise ProgramError(
                "invalid_replan_policy",
                "max_rounds must be an integer",
                fields=["max_rounds"],
            )
        if max_rounds < 1 or max_rounds > HARD_MAX_REPLAN_ROUNDS:
            raise ProgramError(
                "invalid_replan_policy",
                f"max_rounds must be 1..{HARD_MAX_REPLAN_ROUNDS}",
                fields=["max_rounds"],
            )
        now = _now()
        body = {
            "kind": POLICY_KIND,
            "schema_version": CONTRACT_VERSION,
            "program_id": program_id,
            "max_rounds": max_rounds,
            "hard_maximum": HARD_MAX_REPLAN_ROUNDS,
            "source": "operator",
            "actor": actor[:200],
            "updated_at": now,
            "created_at": now,
        }
        with self.programs._lock:
            prior = self._read_policy_unlocked(program_id)
            if prior is not None:
                body["created_at"] = prior.get("created_at") or now
            atomic_write_json(self._policy_path(program_id), body)
            # Existing chains keep snapshotted max; reductions clamp remaining.
            for chain in self._list_chains_unlocked(program_id):
                if chain.get("status") in {"closed", "limit_reached"}:
                    continue
                snap = int(chain.get("max_rounds") or DEFAULT_MAX_REPLAN_ROUNDS)
                if max_rounds < snap:
                    chain["max_rounds"] = max_rounds
                    if int(chain.get("round_count") or 0) >= max_rounds:
                        chain["status"] = "limit_reached"
                    chain["updated_at"] = now
                    self._write_chain_unlocked(program_id, chain)
            return dict(body)


    def create_chain(
        self,
        program_id: str,
        *,
        baseline_plan_id: str,
        research_objective: str | None = None,
        max_rounds: int | None = None,
        created_by: str = "operator.local",
        idempotency_key: str | None = None,
        allow_m9_child_as_new_objective: bool = False,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if self.architect is None:
            raise ProgramError(
                "architect_required",
                "ArchitectStore is required",
                fields=["architect"],
            )
        if _PLAN.fullmatch(baseline_plan_id) is None:
            raise ProgramError(
                "invalid_plan_id",
                "baseline plan id is invalid",
                fields=["baseline_plan_id"],
            )
        plan = self.architect.get_plan(program_id, baseline_plan_id)
        if plan.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "plan does not belong to this program",
                fields=["baseline_plan_id"],
            )
        meta = dict(plan.get("metadata") or {})
        if meta.get("origin") == "m9_adaptive_replanning" and not allow_m9_child_as_new_objective:
            raise ProgramError(
                "replan_chain_reset_forbidden",
                "cannot silently start a new chain from an M9 child plan; "
                "pass allow_m9_child_as_new_objective with a new objective",
                fields=["baseline_plan_id"],
            )

        policy = self.get_policy(program_id)
        if max_rounds is None:
            snap = int(policy["max_rounds"])
        else:
            if isinstance(max_rounds, bool) or not isinstance(max_rounds, int):
                raise ProgramError(
                    "invalid_replan_policy",
                    "max_rounds must be an integer",
                    fields=["max_rounds"],
                )
            if max_rounds < 1 or max_rounds > HARD_MAX_REPLAN_ROUNDS:
                raise ProgramError(
                    "invalid_replan_policy",
                    f"max_rounds must be 1..{HARD_MAX_REPLAN_ROUNDS}",
                    fields=["max_rounds"],
                )
            # Cannot exceed current policy (policy increase cannot extend via higher create)
            snap = min(max_rounds, int(policy["max_rounds"]))

        objective = (research_objective or plan.get("summary") or "").strip()
        if not objective:
            raise ProgramError(
                "invalid_request",
                "research_objective is required",
                fields=["research_objective"],
            )
        objective = objective[:8000]

        fp = hashlib.sha256(
            _stable_json(
                {
                    "program_id": program_id,
                    "baseline_plan_id": baseline_plan_id,
                    "research_objective": objective,
                    "max_rounds": snap,
                }
            ).encode()
        ).hexdigest()

        key = idempotency_key
        if key:
            key = self._require_idem(key)
            with self.programs._lock:
                existing = self._lookup_idem_unlocked(program_id, "create_chain", key)
                if existing:
                    body = self._read_chain_unlocked(program_id, existing)
                    if body is None:
                        raise ProgramError(
                            "corrupt_replan",
                            "idempotency index references missing chain",
                            fields=["idempotency_key"],
                        )
                    if body.get("request_fingerprint") != fp:
                        raise ProgramError(
                            "idempotency_conflict",
                            "idempotency key bound to different chain input",
                            fields=["idempotency_key"],
                        )
                    return _public_chain(body)

        chain_id = f"rpl-{uuid.uuid4().hex[:16]}"
        now = _now()
        body = {
            "kind": CHAIN_KIND,
            "schema_version": CONTRACT_VERSION,
            "chain_id": chain_id,
            "program_id": program_id,
            "baseline_plan_id": baseline_plan_id,
            "current_plan_id": baseline_plan_id,
            "research_objective": objective,
            "max_rounds": snap,
            "round_count": 0,
            "status": "active",
            "round_ids": [],
            "latest_round_id": None,
            "latest_synthesis_id": None,
            "latest_synthesis_version_id": None,
            "request_fingerprint": fp,
            "idempotency_key": key,
            "created_by": created_by[:200],
            "created_at": now,
            "updated_at": now,
            "provenance": {
                "origin": "m9_adaptive_replanning",
                "baseline_plan_metadata_origin": meta.get("origin"),
            },
        }
        with self.programs._lock:
            self._write_chain_unlocked(program_id, body)
            if key:
                self._index_idem_unlocked(program_id, "create_chain", key, chain_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "replan_chain_created",
                event_id=deterministic_event_id(chain_id, "replan_chain_created"),
                payload={
                    "chain_id": chain_id,
                    "baseline_plan_id": baseline_plan_id,
                    "max_rounds": snap,
                    "round_count": 0,
                },
            )
        return _public_chain(body)

    def get_chain(self, program_id: str, chain_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_chain_unlocked(program_id, chain_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_replan_chain",
                    "replan chain was not found",
                    fields=["chain_id"],
                )
            return _public_chain(body)

    def list_chains(
        self, program_id: str, *, status: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            )
        with self.programs._lock:
            rows = self._list_chains_unlocked(program_id)
        out = []
        for row in rows:
            if status and row.get("status") != status:
                continue
            out.append(_public_chain(row))
            if len(out) >= limit:
                break
        return {"program_id": program_id, "chains": out, "count": len(out)}

    def close_chain(
        self,
        program_id: str,
        chain_id: str,
        *,
        actor: str = "operator.local",
        rationale: str | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._read_chain_unlocked(program_id, chain_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_replan_chain",
                    "replan chain was not found",
                    fields=["chain_id"],
                )
            if body.get("status") == "closed":
                return _public_chain(body)
            body["status"] = "closed"
            body["close_rationale"] = (rationale or "closed")[:4000]
            body["updated_at"] = _now()
            self._write_chain_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                "replan_chain_closed",
                event_id=deterministic_event_id(chain_id, "replan_chain_closed"),
                payload={"chain_id": chain_id, "actor": actor},
            )
            return _public_chain(body)


    def propose_round(
        self,
        program_id: str,
        chain_id: str,
        *,
        synthesis_id: str,
        synthesis_version_id: str,
        selected_recommendation_ids: list[str] | None = None,
        created_by: str = "operator.local",
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Commit a replan round from an exact M8 synthesis version.

        Round allocation is concurrency-safe under ProgramStore lock.
        Provider is not required for deterministic proposal drafting.
        """
        self._require_program(program_id)
        key = self._require_idem(idempotency_key)
        if self.synthesis is None:
            raise ProgramError(
                "invalid_synthesis_reference",
                "SynthesisStore is required",
                fields=["synthesis_id"],
            )
        if _SYN.fullmatch(synthesis_id) is None:
            raise ProgramError(
                "invalid_synthesis_reference",
                "synthesis id is invalid",
                fields=["synthesis_id"],
            )
        if _SYNV.fullmatch(synthesis_version_id) is None:
            raise ProgramError(
                "invalid_synthesis_reference",
                "synthesis version id is invalid",
                fields=["synthesis_version_id"],
            )

        # Load synthesis outside allocation lock section first
        version = self.synthesis.get_version(
            program_id, synthesis_id, synthesis_version_id
        )
        if version.get("verified") is not False:
            raise ProgramError(
                "invalid_synthesis_reference",
                "M8 synthesis must remain verified=false",
                fields=["verified"],
            )
        input_fp = version.get("input_fingerprint")
        if not isinstance(input_fp, str) or not input_fp:
            raise ProgramError(
                "corrupt_synthesis",
                "synthesis version missing input fingerprint",
                fields=["input_fingerprint"],
            )
        if not isinstance(version.get("input_manifest"), dict):
            raise ProgramError(
                "corrupt_synthesis",
                "synthesis version missing input manifest",
                fields=["input_manifest"],
            )

        recommendations = self._extract_recommendations(version)
        selected_ids = list(selected_recommendation_ids or [])
        classified = self._classify_recommendations(
            recommendations,
            selected_ids=selected_ids,
            version=version,
        )

        request_fp = hashlib.sha256(
            _stable_json(
                {
                    "chain_id": chain_id,
                    "synthesis_id": synthesis_id,
                    "synthesis_version_id": synthesis_version_id,
                    "input_fingerprint": input_fp,
                    "selected_recommendation_ids": selected_ids,
                }
            ).encode()
        ).hexdigest()

        op_id = f"rpop-{hashlib.sha256(f'{program_id}:{key}'.encode()).hexdigest()[:16]}"

        with self.programs._lock:
            op = self._read_op_unlocked(program_id, op_id)
            if op is not None:
                if op.get("request_fingerprint") != request_fp:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to different replan input",
                        fields=["idempotency_key"],
                    )
                if op.get("status") == "completed" and op.get("round_id"):
                    rnd = self._read_round_unlocked(program_id, str(op["round_id"]))
                    chain = self._read_chain_unlocked(program_id, chain_id)
                    return {
                        "chain": _public_chain(chain),
                        "round": _public_round(rnd),
                        "recovered": True,
                        "verified": False,
                    }

            chain = self._read_chain_unlocked(program_id, chain_id)
            if chain is None or chain.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_replan_chain",
                    "replan chain was not found",
                    fields=["chain_id"],
                )
            if chain.get("status") in {"closed", "limit_reached"}:
                raise ProgramError(
                    "replan_limit_reached"
                    if chain.get("status") == "limit_reached"
                    else "invalid_replan_status",
                    f"chain status {chain.get('status')} forbids new rounds",
                    fields=["status"],
                )

            round_count = int(chain.get("round_count") or 0)
            max_rounds = int(chain.get("max_rounds") or DEFAULT_MAX_REPLAN_ROUNDS)
            if round_count >= max_rounds:
                chain["status"] = "limit_reached"
                chain["updated_at"] = _now()
                self._write_chain_unlocked(program_id, chain)
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "replan_limit_reached",
                    event_id=deterministic_event_id(
                        chain_id, "replan_limit_reached", str(round_count)
                    ),
                    payload={
                        "chain_id": chain_id,
                        "round_count": round_count,
                        "max_rounds": max_rounds,
                    },
                )
                raise ProgramError(
                    "replan_limit_reached",
                    f"replan round budget exhausted ({round_count}/{max_rounds})",
                    fields=["max_rounds"],
                )

            # Allocate next round number atomically
            next_round = round_count + 1
            round_id = f"rpr-{uuid.uuid4().hex[:16]}"
            now = _now()

            proposal = self._build_proposal(
                chain=chain,
                version=version,
                classified=classified,
                round_number=next_round,
            )

            round_body = {
                "kind": ROUND_KIND,
                "schema_version": CONTRACT_VERSION,
                "round_id": round_id,
                "chain_id": chain_id,
                "program_id": program_id,
                "round_number": next_round,
                "status": "awaiting_operator_review",
                "synthesis_id": synthesis_id,
                "synthesis_version_id": synthesis_version_id,
                "input_fingerprint": input_fp,
                "previous_plan_id": chain.get("current_plan_id"),
                "recommendations": classified,
                "proposal": proposal,
                "architect_plan_id": None,
                "operator_decision": None,
                "decision_actor": None,
                "decision_at": None,
                "decision_rationale": None,
                "created_by": created_by[:200],
                "created_at": now,
                "updated_at": now,
                "idempotency_key": key,
                "request_fingerprint": request_fp,
                "verified": False,
            }

            # Persist round first, then publish counter (immutable round)
            self._write_round_unlocked(program_id, round_body)
            rounds = list(chain.get("round_ids") or [])
            rounds.append(round_id)
            chain["round_ids"] = rounds
            chain["latest_round_id"] = round_id
            chain["round_count"] = next_round
            chain["latest_synthesis_id"] = synthesis_id
            chain["latest_synthesis_version_id"] = synthesis_version_id
            if next_round >= max_rounds:
                # Still allow this round; further proposes will hard-stop
                pass
            chain["updated_at"] = now
            self._write_chain_unlocked(program_id, chain)

            op_body = {
                "kind": OP_KIND,
                "schema_version": CONTRACT_VERSION,
                "operation_id": op_id,
                "idempotency_key": key,
                "request_fingerprint": request_fp,
                "program_id": program_id,
                "chain_id": chain_id,
                "round_id": round_id,
                "status": "completed",
                "created_at": now,
                "updated_at": now,
            }
            self._write_op_unlocked(program_id, op_body)

            self.events.append_with_event_id_unlocked(
                program_id,
                "replan_round_proposed",
                event_id=deterministic_event_id(round_id, "replan_round_proposed"),
                payload={
                    "chain_id": chain_id,
                    "round_id": round_id,
                    "round_number": next_round,
                    "synthesis_version_id": synthesis_version_id,
                    "input_fingerprint": input_fp,
                    "max_rounds": max_rounds,
                },
            )
            return {
                "chain": _public_chain(chain),
                "round": _public_round(round_body),
                "recovered": False,
                "verified": False,
            }

    def get_round(self, program_id: str, round_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_round_unlocked(program_id, round_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_replan_round",
                    "replan round was not found",
                    fields=["round_id"],
                )
            return _public_round(body)

    def list_rounds(self, program_id: str, chain_id: str) -> dict[str, Any]:
        chain = self.get_chain(program_id, chain_id)
        rows = []
        with self.programs._lock:
            for rid in chain.get("round_ids") or []:
                rnd = self._read_round_unlocked(program_id, str(rid))
                if rnd is None:
                    raise ProgramError(
                        "corrupt_replan",
                        "round missing from chain history",
                        fields=["round_id"],
                    )
                rows.append(_public_round(rnd))
        return {"chain_id": chain_id, "rounds": rows, "count": len(rows)}

    def accept_round(
        self,
        program_id: str,
        round_id: str,
        *,
        actor: str = "operator.local",
        rationale: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        key = self._require_idem(idempotency_key or f"accept:{round_id}")
        with self.programs._lock:
            rnd = self._read_round_unlocked(program_id, round_id)
            if rnd is None or rnd.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_replan_round",
                    "replan round was not found",
                    fields=["round_id"],
                )
            existing = self._lookup_idem_unlocked(program_id, "accept", key)
            if existing:
                if existing != round_id:
                    raise ProgramError(
                        "idempotency_conflict",
                        "accept key bound to different round",
                        fields=["idempotency_key"],
                    )
                return _public_round(rnd)
            if rnd.get("status") == "accepted":
                self._index_idem_unlocked(program_id, "accept", key, round_id)
                return _public_round(rnd)
            if rnd.get("status") not in {"awaiting_operator_review"}:
                raise ProgramError(
                    "invalid_replan_status",
                    f"cannot accept round in status {rnd.get('status')}",
                    fields=["status"],
                )
            rnd["status"] = "accepted"
            rnd["operator_decision"] = "accepted"
            rnd["decision_actor"] = actor[:200]
            rnd["decision_at"] = _now()
            rnd["decision_rationale"] = (rationale or "accepted")[:4000]
            rnd["updated_at"] = rnd["decision_at"]
            self._write_round_unlocked(program_id, rnd)
            self._index_idem_unlocked(program_id, "accept", key, round_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "replan_round_accepted",
                event_id=deterministic_event_id(round_id, "replan_round_accepted"),
                payload={
                    "chain_id": rnd["chain_id"],
                    "round_id": round_id,
                    "actor": actor,
                },
            )
            return _public_round(rnd)

    def reject_round(
        self,
        program_id: str,
        round_id: str,
        *,
        actor: str = "operator.local",
        rationale: str,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(rationale, str) or not rationale.strip():
            raise ProgramError(
                "invalid_request",
                "reject requires an explicit rationale",
                fields=["rationale"],
            )
        key = self._require_idem(idempotency_key or f"reject:{round_id}")
        with self.programs._lock:
            rnd = self._read_round_unlocked(program_id, round_id)
            if rnd is None or rnd.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_replan_round",
                    "replan round was not found",
                    fields=["round_id"],
                )
            existing = self._lookup_idem_unlocked(program_id, "reject", key)
            if existing:
                if existing != round_id:
                    raise ProgramError(
                        "idempotency_conflict",
                        "reject key bound to different round",
                        fields=["idempotency_key"],
                    )
                return _public_round(rnd)
            if rnd.get("status") == "rejected":
                self._index_idem_unlocked(program_id, "reject", key, round_id)
                return _public_round(rnd)
            if rnd.get("status") not in {"awaiting_operator_review", "accepted"}:
                raise ProgramError(
                    "invalid_replan_status",
                    f"cannot reject round in status {rnd.get('status')}",
                    fields=["status"],
                )
            # Rejected committed rounds still consume their allocation (already counted)
            rnd["status"] = "rejected"
            rnd["operator_decision"] = "rejected"
            rnd["decision_actor"] = actor[:200]
            rnd["decision_at"] = _now()
            rnd["decision_rationale"] = rationale.strip()[:4000]
            rnd["updated_at"] = rnd["decision_at"]
            self._write_round_unlocked(program_id, rnd)
            self._index_idem_unlocked(program_id, "reject", key, round_id)

            chain = self._read_chain_unlocked(program_id, str(rnd["chain_id"]))
            if chain is not None:
                max_rounds = int(chain.get("max_rounds") or DEFAULT_MAX_REPLAN_ROUNDS)
                if int(chain.get("round_count") or 0) >= max_rounds:
                    chain["status"] = "limit_reached"
                    chain["updated_at"] = _now()
                    self._write_chain_unlocked(program_id, chain)
                    self.events.append_with_event_id_unlocked(
                        program_id,
                        "replan_limit_reached",
                        event_id=deterministic_event_id(
                            chain["chain_id"],
                            "replan_limit_reached",
                            str(chain.get("round_count")),
                        ),
                        payload={
                            "chain_id": chain["chain_id"],
                            "round_count": chain.get("round_count"),
                            "max_rounds": max_rounds,
                            "via": "reject",
                        },
                    )

            self.events.append_with_event_id_unlocked(
                program_id,
                "replan_round_rejected",
                event_id=deterministic_event_id(round_id, "replan_round_rejected"),
                payload={
                    "chain_id": rnd["chain_id"],
                    "round_id": round_id,
                    "actor": actor,
                },
            )
            return _public_round(rnd)

    def materialize_round(
        self,
        program_id: str,
        round_id: str,
        *,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Materialize an accepted round as an Architect *proposed* plan.

        Does not approve or arm. Uses ArchitectStore.propose_plan only.
        """
        if self.architect is None:
            raise ProgramError(
                "architect_required",
                "ArchitectStore is required",
                fields=["architect"],
            )
        key = self._require_idem(idempotency_key or f"materialize:{round_id}")

        # Idempotent replay
        with self.programs._lock:
            existing = self._lookup_idem_unlocked(program_id, "materialize", key)
            if existing:
                rnd = self._read_round_unlocked(program_id, round_id)
                if rnd is None or rnd.get("architect_plan_id") != existing:
                    # Recover by plan id from index
                    pass
                else:
                    plan = None
                    try:
                        # get_plan may lock — call outside
                        pass
                    except Exception:  # noqa: BLE001
                        pass
                if rnd and rnd.get("architect_plan_id"):
                    plan_id = str(rnd["architect_plan_id"])
                else:
                    plan_id = existing
            else:
                rnd = self._read_round_unlocked(program_id, round_id)
                plan_id = None
                if rnd and rnd.get("status") == "materialized" and rnd.get("architect_plan_id"):
                    plan_id = str(rnd["architect_plan_id"])
                    self._index_idem_unlocked(program_id, "materialize", key, plan_id)

        if plan_id:
            plan = self.architect.get_plan(program_id, plan_id)
            rnd = self.get_round(program_id, round_id)
            return {
                "round": rnd,
                "plan": plan,
                "recovered": True,
                "verified": False,
                "note": "Plan remains proposed; M9 does not approve or arm.",
            }

        rnd = self.get_round(program_id, round_id)
        if rnd.get("status") != "accepted":
            raise ProgramError(
                "invalid_replan_status",
                "only accepted rounds can be materialized",
                fields=["status"],
            )
        if rnd.get("architect_plan_id"):
            plan = self.architect.get_plan(program_id, str(rnd["architect_plan_id"]))
            return {
                "round": rnd,
                "plan": plan,
                "recovered": True,
                "verified": False,
                "note": "Plan remains proposed; M9 does not approve or arm.",
            }

        chain = self.get_chain(program_id, str(rnd["chain_id"]))
        proposal = dict(rnd.get("proposal") or {})
        seat_intents = list(proposal.get("seat_intents") or [])
        if not seat_intents:
            raise ProgramError(
                "unsupported_recommendation",
                "no actionable seat intents available to materialize",
                fields=["seat_intents"],
            )

        # Build M5-compatible bindings from intents
        hyp_ids = list(proposal.get("hypothesis_ids") or [])
        bindings = [
            {
                "group_ref": "grp-replan-1",
                "hypothesis_ids": hyp_ids,
                "intent_indexes": list(range(len(seat_intents))),
                "shared_intent_indexes": [],
                "strategy_role": "independent",
            }
        ]
        metadata = {
            "origin": "m9_adaptive_replanning",
            "replan_chain_id": chain["chain_id"],
            "replan_round_id": round_id,
            "previous_plan_id": rnd.get("previous_plan_id"),
            "synthesis_id": rnd.get("synthesis_id"),
            "synthesis_version_id": rnd.get("synthesis_version_id"),
            "input_fingerprint": rnd.get("input_fingerprint"),
            "selected_recommendation_ids": [
                r["recommendation_id"]
                for r in (rnd.get("recommendations") or [])
                if r.get("classification") == "actionable"
                and r.get("selected")
            ],
            "strategy_group_bindings": bindings,
            # Optional: no M4 strategy_proposal_id — M5 m9 path uses bindings only
        }

        # Find existing plan by M9 provenance (recovery)
        existing_plan = self._find_plan_by_round(program_id, round_id)
        if existing_plan is not None:
            plan = existing_plan
        else:
            plan = self.architect.propose_plan(
                program_id,
                summary=str(proposal.get("research_objective") or chain["research_objective"])[
                    :4000
                ],
                seat_intents=seat_intents,
                coordination_pattern=proposal.get("coordination_pattern")
                or "independent_exploration",
                revision_of=str(rnd.get("previous_plan_id"))
                if rnd.get("previous_plan_id")
                else None,
                metadata=metadata,
            )

        if plan.get("status") != "proposed":
            raise ProgramError(
                "plan_authority_violation",
                "M9 materialized plan must remain proposed",
                fields=["status"],
            )

        with self.programs._lock:
            body = self._read_round_unlocked(program_id, round_id)
            if body is None:
                raise ProgramError(
                    "unknown_replan_round",
                    "replan round was not found",
                    fields=["round_id"],
                )
            if body.get("architect_plan_id") and body.get("architect_plan_id") != plan[
                "plan_id"
            ]:
                raise ProgramError(
                    "replan_plan_conflict",
                    "round already linked to a different Architect plan",
                    fields=["architect_plan_id"],
                )
            body["architect_plan_id"] = plan["plan_id"]
            body["status"] = "materialized"
            body["updated_at"] = _now()
            self._write_round_unlocked(program_id, body)

            chain_body = self._read_chain_unlocked(program_id, str(body["chain_id"]))
            if chain_body is not None:
                chain_body["current_plan_id"] = plan["plan_id"]
                max_rounds = int(chain_body.get("max_rounds") or DEFAULT_MAX_REPLAN_ROUNDS)
                if int(chain_body.get("round_count") or 0) >= max_rounds:
                    chain_body["status"] = "limit_reached"
                chain_body["updated_at"] = _now()
                self._write_chain_unlocked(program_id, chain_body)

            self._index_idem_unlocked(
                program_id, "materialize", key, plan["plan_id"]
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "replan_plan_materialized",
                event_id=deterministic_event_id(
                    round_id, "replan_plan_materialized", plan["plan_id"]
                ),
                payload={
                    "chain_id": body["chain_id"],
                    "round_id": round_id,
                    "architect_plan_id": plan["plan_id"],
                    "actor": actor,
                    "status": "proposed",
                },
            )
            if chain_body and chain_body.get("status") == "limit_reached":
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "replan_limit_reached",
                    event_id=deterministic_event_id(
                        chain_body["chain_id"],
                        "replan_limit_reached",
                        "materialize",
                    ),
                    payload={
                        "chain_id": chain_body["chain_id"],
                        "round_count": chain_body.get("round_count"),
                        "max_rounds": chain_body.get("max_rounds"),
                        "via": "materialize",
                    },
                )

        return {
            "round": _public_round(body),
            "plan": plan,
            "recovered": existing_plan is not None,
            "verified": False,
            "note": "Plan remains proposed; M9 does not approve or arm.",
        }


    def _extract_recommendations(self, version: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for index, action in enumerate(version.get("suggested_actions") or []):
            if not isinstance(action, Mapping):
                continue
            text = str(action.get("action") or "").strip()
            if not text:
                continue
            rows.append(
                {
                    "recommendation_id": f"sugg-{index}",
                    "source": "suggested_actions",
                    "action": text,
                    "rationale": str(action.get("rationale") or ""),
                    "related_workstream_ids": list(
                        action.get("related_workstream_ids") or []
                    ),
                    "related_hypothesis_version_ids": list(
                        action.get("related_hypothesis_version_ids") or []
                    ),
                }
            )
        for index, q in enumerate(version.get("unresolved_questions") or []):
            text = str(q).strip()
            if not text:
                continue
            rows.append(
                {
                    "recommendation_id": f"unres-{index}",
                    "source": "unresolved_questions",
                    "action": f"Investigate unresolved question: {text}",
                    "rationale": text,
                    "related_workstream_ids": [],
                    "related_hypothesis_version_ids": [],
                }
            )
        for index, c in enumerate(version.get("contradictions") or []):
            if not isinstance(c, Mapping):
                continue
            rows.append(
                {
                    "recommendation_id": f"contr-{index}",
                    "source": "contradictions",
                    "action": (
                        "Investigate contradiction between workstream findings"
                    ),
                    "rationale": str(c.get("notes") or c.get("finding_a") or ""),
                    "related_workstream_ids": list(c.get("workstream_ids") or []),
                    "related_hypothesis_version_ids": [],
                }
            )
        return rows

    def _classify_recommendations(
        self,
        recommendations: list[dict[str, Any]],
        *,
        selected_ids: list[str],
        version: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        selected = set(selected_ids)
        # Default selection: first actionable items if none specified
        out = []
        for rec in recommendations:
            text = (rec.get("action") or "").lower()
            classification = "actionable"
            reason = "maps to independent researcher follow-up"
            if any(m in text for m in _ADVISORY_MARKERS):
                classification = "advisory_only"
                reason = "requires capabilities outside current Architect/M4 contracts"
            # Scope check: related WS must be in manifest if provided
            manifest_ws = {
                w.get("workstream_id")
                for w in (version.get("input_manifest") or {}).get("workstreams") or []
            }
            related = rec.get("related_workstream_ids") or []
            if related and manifest_ws and not set(related).issubset(manifest_ws):
                classification = "blocked"
                reason = "related workstream outside synthesis scope"

            selected_flag = rec["recommendation_id"] in selected
            if selected and not selected_flag and classification == "actionable":
                classification = "deferred"
                reason = "not selected for this round"
            out.append(
                {
                    **rec,
                    "classification": classification,
                    "classification_reason": reason,
                    "selected": selected_flag
                    if selected
                    else classification == "actionable",
                }
            )

        if not selected:
            # Auto-select up to 2 actionable
            count = 0
            for row in out:
                if row["classification"] == "actionable" and count < 2:
                    row["selected"] = True
                    count += 1
                elif row["classification"] == "actionable":
                    row["selected"] = False
                    row["classification"] = "deferred"
                    row["classification_reason"] = "not selected for this round"
        else:
            known = {r["recommendation_id"] for r in out}
            for sid in selected:
                if sid not in known:
                    raise ProgramError(
                        "invalid_recommendation",
                        f"unknown recommendation id: {sid}",
                        fields=["selected_recommendation_ids"],
                    )
            for row in out:
                if row["recommendation_id"] in selected:
                    if row["classification"] == "blocked":
                        raise ProgramError(
                            "invalid_recommendation",
                            "blocked recommendation cannot be selected",
                            fields=["selected_recommendation_ids"],
                        )
                    if row["classification"] == "advisory_only":
                        raise ProgramError(
                            "unsupported_recommendation",
                            "advisory-only recommendation cannot be materialized",
                            fields=["selected_recommendation_ids"],
                        )
                    row["selected"] = True
                    row["classification"] = "actionable"
                elif row["classification"] == "actionable":
                    row["classification"] = "deferred"
                    row["selected"] = False
        return out

    def _build_proposal(
        self,
        *,
        chain: Mapping[str, Any],
        version: Mapping[str, Any],
        classified: list[dict[str, Any]],
        round_number: int,
    ) -> dict[str, Any]:
        selected = [r for r in classified if r.get("selected")]
        actionable = [r for r in selected if r.get("classification") == "actionable"]
        advisory = [
            r for r in classified if r.get("classification") == "advisory_only"
        ]
        hyp_versions = list(
            (version.get("input_manifest") or {}).get("hypothesis_versions") or []
        )
        hyp_ids = _unique(
            [str(h.get("hypothesis_id")) for h in hyp_versions if h.get("hypothesis_id")]
        )
        hver_ids = _unique(
            [
                str(h.get("hypothesis_version_id"))
                for h in hyp_versions
                if h.get("hypothesis_version_id")
            ]
        )

        seat_intents = []
        for index, rec in enumerate(actionable[:2]):
            seat_intents.append(
                {
                    "role": "researcher",
                    "title": f"Replan R{round_number} follow-up {index + 1}",
                    "mandate": (
                        f"Address: {rec.get('action')} "
                        f"Rationale: {rec.get('rationale') or 'M8 synthesis follow-up'}"
                    )[:2000],
                    "task_title": f"Investigate recommendation {rec['recommendation_id']}",
                    "task_instructions": (
                        "Collect structured evidence for the unresolved research "
                        f"item. Source synthesis version {version.get('version_id')}. "
                        "Do not claim verification."
                    )[:4000],
                }
            )

        # Meaningful change: include synthesis findings delta note
        change_summary = (
            f"Round {round_number} addresses {len(actionable)} actionable "
            f"M8 recommendations from synthesis {version.get('version_id')}."
        )
        if not actionable:
            change_summary = (
                "No actionable recommendations selected; proposal is advisory-only "
                "and cannot materialize Architect seat intents."
            )

        return {
            "research_objective": (
                f"{chain.get('research_objective')} — replan round {round_number}: "
                + "; ".join(r.get("action", "")[:120] for r in actionable[:2])
            )[:4000],
            "coordination_pattern": "independent_exploration",
            "seat_intents": seat_intents,
            "hypothesis_ids": hyp_ids,
            "hypothesis_version_ids": hver_ids,
            "selected_recommendation_ids": [
                r["recommendation_id"] for r in actionable
            ],
            "advisory_recommendation_ids": [
                r["recommendation_id"] for r in advisory
            ],
            "change_summary": change_summary,
            "limitations": list(version.get("limitations") or [])
            + [
                "M9 does not approve or arm Architect plans",
                "M9 does not issue ExecutionGrants or start Attempts",
                "M8 synthesis remains verified=false",
            ],
            "strategy": "C",  # independent workstreams when multi-intent
            "m4_compatible": bool(seat_intents),
        }

    def _find_plan_by_round(
        self, program_id: str, round_id: str
    ) -> dict[str, Any] | None:
        if self.architect is None:
            return None
        try:
            plans = self.architect.list_plans(program_id)
        except Exception:  # noqa: BLE001
            return None
        rows = plans if isinstance(plans, list) else plans.get("plans") or []
        for plan in rows:
            meta = plan.get("metadata") or {}
            if (
                meta.get("origin") == "m9_adaptive_replanning"
                and meta.get("replan_round_id") == round_id
            ):
                return plan
        return None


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

    def _program_root(self, program_id: str):
        path = self.root / program_id
        (path / "rounds").mkdir(parents=True, exist_ok=True)
        (path / "operations").mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _policy_path(self, program_id: str):
        return self._program_root(program_id) / "policy.json"

    def _chain_path(self, program_id: str, chain_id: str):
        return self._program_root(program_id) / f"{chain_id}.json"

    def _round_path(self, program_id: str, round_id: str):
        return self._program_root(program_id) / "rounds" / f"{round_id}.json"

    def _op_path(self, program_id: str, op_id: str):
        return self._program_root(program_id) / "operations" / f"{op_id}.json"

    def _idem_path(self, program_id: str):
        return self._program_root(program_id) / "indexes" / "_idempotency.json"

    def _read_policy_unlocked(self, program_id: str):
        path = self._policy_path(program_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_replan")

    def _read_chain_unlocked(self, program_id: str, chain_id: str):
        if _RPL.fullmatch(chain_id) is None:
            return None
        path = self._chain_path(program_id, chain_id)
        if not path.is_file():
            return None
        body = read_json_object(path, corrupt_code="corrupt_replan")
        if body.get("kind") != CHAIN_KIND:
            raise ProgramError(
                "corrupt_replan", "invalid chain kind", fields=["kind"]
            )
        return body

    def _write_chain_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._chain_path(program_id, str(body["chain_id"])), dict(body)
        )

    def _read_round_unlocked(self, program_id: str, round_id: str):
        if _RPR.fullmatch(round_id) is None:
            return None
        path = self._round_path(program_id, round_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_replan")

    def _write_round_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._round_path(program_id, str(body["round_id"])), dict(body)
        )

    def _read_op_unlocked(self, program_id: str, op_id: str):
        path = self._op_path(program_id, op_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_replan")

    def _write_op_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._op_path(program_id, str(body["operation_id"])), dict(body)
        )

    def _list_chains_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id)
        rows = []
        for path in sorted(root.glob("rpl-*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_replan"))
            except ProgramError:
                continue
        return rows

    def _lookup_idem_unlocked(
        self, program_id: str, bucket: str, key: str
    ) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_replan")
        val = (data.get(bucket) or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(
        self, program_id: str, bucket: str, key: str, entity_id: str
    ) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_replan")
            except ProgramError:
                data = {}
        data.setdefault(bucket, {})[key] = entity_id
        atomic_write_json(path, data)


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _public_chain(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "chain_id": body.get("chain_id"),
        "program_id": body.get("program_id"),
        "baseline_plan_id": body.get("baseline_plan_id"),
        "current_plan_id": body.get("current_plan_id"),
        "research_objective": body.get("research_objective"),
        "max_rounds": body.get("max_rounds"),
        "round_count": body.get("round_count"),
        "baseline_round": 0,
        "status": body.get("status"),
        "round_ids": list(body.get("round_ids") or []),
        "latest_round_id": body.get("latest_round_id"),
        "latest_synthesis_id": body.get("latest_synthesis_id"),
        "latest_synthesis_version_id": body.get("latest_synthesis_version_id"),
        "provenance": dict(body.get("provenance") or {}),
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "verified": False,
    }


def _public_round(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "round_id": body.get("round_id"),
        "chain_id": body.get("chain_id"),
        "program_id": body.get("program_id"),
        "round_number": body.get("round_number"),
        "status": body.get("status"),
        "synthesis_id": body.get("synthesis_id"),
        "synthesis_version_id": body.get("synthesis_version_id"),
        "input_fingerprint": body.get("input_fingerprint"),
        "previous_plan_id": body.get("previous_plan_id"),
        "recommendations": list(body.get("recommendations") or []),
        "proposal": dict(body.get("proposal") or {}),
        "architect_plan_id": body.get("architect_plan_id"),
        "operator_decision": body.get("operator_decision"),
        "decision_actor": body.get("decision_actor"),
        "decision_at": body.get("decision_at"),
        "decision_rationale": body.get("decision_rationale"),
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "verified": False,
    }


__all__ = [
    "DEFAULT_MAX_REPLAN_ROUNDS",
    "HARD_MAX_REPLAN_ROUNDS",
    "ReplanStore",
]
