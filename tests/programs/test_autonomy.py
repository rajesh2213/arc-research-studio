"""O3 — bounded autonomy policy, enforcement, M9/Architect boundaries."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.autonomy import ALWAYS_DENIED, AutonomyStore, DEFAULT_MODE
from programs.claims import ClaimStore
from programs.evidence import EvidenceStore
from programs.events import ProgramEventStore
from programs.experiments import ExperimentStore
from programs.hypotheses import HypothesisStore
from programs.json_io import atomic_write_json
from programs.replanning import ReplanStore
from programs.seats import SeatStore
from programs.shared_evidence import SharedEvidenceService
from programs.store import ProgramError, ProgramStore
from programs.synthesis import SynthesisStore
from programs.workstreams import WorkstreamStore, deterministic_workstream_id


def _stack(tmp_path: Path) -> dict[str, Any]:
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    prog = programs.create_program(
        title="O3",
        objective="Bounded autonomy",
        status="active",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = prog["program_id"]
    claims = ClaimStore(programs)
    evidence = EvidenceStore(programs, claim_lookup=claims)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    workstreams = WorkstreamStore(
        programs, architect=architect, attempts=attempts
    )
    architect.bind_workstreams(workstreams)
    hypotheses = HypothesisStore(programs)
    shared = SharedEvidenceService(
        programs,
        evidence=evidence,
        attempts=attempts,
        workstreams=workstreams,
        hypotheses=hypotheses,
    )
    experiments = ExperimentStore(
        programs,
        hypotheses=hypotheses,
        workstreams=workstreams,
        evidence=evidence,
        shared_evidence=shared,
        attempts=attempts,
    )
    synthesis = SynthesisStore(
        programs,
        workstreams=workstreams,
        hypotheses=hypotheses,
        experiments=experiments,
        evidence=evidence,
        shared_evidence=shared,
        claims=claims,
        provider=None,
    )
    replan = ReplanStore(programs, architect=architect, synthesis=synthesis)
    autonomy = AutonomyStore(
        programs,
        architect=architect,
        replanning=replan,
        workstreams=workstreams,
    )
    return {
        "programs": programs,
        "program_id": program_id,
        "architect": architect,
        "workstreams": workstreams,
        "hypotheses": hypotheses,
        "evidence": evidence,
        "shared": shared,
        "synthesis": synthesis,
        "replan": replan,
        "autonomy": autonomy,
        "attempts": attempts,
        "root": root,
    }


def _intents(n: int = 2):
    return [
        {
            "role": "researcher",
            "title": f"Explorer {i}",
            "mandate": f"Independently investigate angle {i}.",
            "task_title": f"Explore {i}",
            "task_instructions": f"Investigate angle {i} in isolation.",
        }
        for i in range(n)
    ]


def _enable_architect(ctx: dict) -> None:
    ctx["architect"].enable(
        ctx["program_id"],
        mandate="Coordinate independent explorers toward the objective.",
    )


def _propose(ctx: dict, *, n: int = 2) -> dict[str, Any]:
    _enable_architect(ctx)
    return ctx["architect"].propose_plan(
        ctx["program_id"],
        summary="Baseline independent exploration",
        seat_intents=_intents(n),
        coordination_pattern="independent_exploration",
    )


def _seed_ws(ctx: dict, *, suffix: str, hyp_ids: list[str] | None = None) -> str:
    program_id = ctx["program_id"]
    plan_id = "aplan-" + (suffix[:1] * 16)
    ws_id = deterministic_workstream_id(plan_id=plan_id, group_ref=f"grp-{suffix}")
    now = "2026-11-24T00:00:00Z"
    body = {
        "kind": "research_workstream",
        "schema_version": 1,
        "workstream_id": ws_id,
        "program_id": program_id,
        "hypothesis_ids": list(hyp_ids or []),
        "strategy_role": "independent",
        "plan_id": plan_id,
        "seat_ids": [],
        "task_ids": [],
        "execution_refs": [],
        "status": "armed",
        "binding_generation": 1,
        "created_at": now,
        "updated_at": now,
    }
    path = (
        ctx["programs"].root
        / "workstreams"
        / program_id
        / "workstreams"
        / f"{ws_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    return ws_id


def _hyp(ctx: dict, statement: str = "Noise hurts recall") -> dict[str, Any]:
    return ctx["hypotheses"].create_hypothesis(
        ctx["program_id"],
        statement=statement,
        rationale=f"Why {statement}",
        assumptions=["stable"],
        success_criteria=["improves"],
        failure_criteria=["flat"],
        expected_information_gain_band="medium",
        information_gain_rationale="discriminates",
        uncertainty_notes="unknown",
    )


def _synthesis(ctx: dict) -> dict[str, Any]:
    hyp = _hyp(ctx)
    ws1 = _seed_ws(ctx, suffix="a", hyp_ids=[hyp["hypothesis_id"]])
    ws2 = _seed_ws(ctx, suffix="b", hyp_ids=[hyp["hypothesis_id"]])
    evid = ctx["evidence"].create_evidence(
        ctx["program_id"],
        kind="operator_upload",
        role_class="original",
        idempotency_key="o3-ev",
        content_ref={"storage": "inline", "inline_text": "shared obs"},
    )
    ctx["shared"].attach_to_workstream(
        ctx["program_id"],
        evidence_id=evid["evidence_id"],
        workstream_id=ws1,
        idempotency_key="o3-a1",
    )
    ctx["shared"].attach_to_workstream(
        ctx["program_id"],
        evidence_id=evid["evidence_id"],
        workstream_id=ws2,
        idempotency_key="o3-a2",
    )
    syn = ctx["synthesis"].create_synthesis(
        ctx["program_id"],
        title="O3 synth",
        research_objective="Compare workstreams",
        workstream_ids=[ws1, ws2],
        hypothesis_version_ids=[hyp["head_version_id"]],
    )
    out = ctx["synthesis"].generate(
        ctx["program_id"],
        syn["synthesis_id"],
        idempotency_key="o3-gen",
        use_llm=False,
    )
    return {
        "synthesis_id": syn["synthesis_id"],
        "version_id": out["version"]["version_id"],
        "version": out["version"],
        "hyp": hyp,
        "ws": [ws1, ws2],
    }


def _enable_autonomous(
    ctx: dict,
    *,
    permissions: dict[str, bool] | None = None,
    limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    a = ctx["autonomy"]
    pid = ctx["program_id"]
    a.ensure_policy(pid, idempotency_key="ensure-1")
    return a.update_policy(
        pid,
        mode="AUTONOMOUS_WITHIN_LIMITS",
        permissions=permissions,
        limits=limits,
        actor="operator.local",
        idempotency_key="upd-auto",
    )


                                                                                


def test_default_ask_without_explicit_policy(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    policy = ctx["autonomy"].get_policy(ctx["program_id"])
    assert policy["mode"] == DEFAULT_MODE == "ASK"
    assert policy["enabled"] is False
    assert all(v is False for v in policy["permissions"].values())
    decision = ctx["autonomy"].authorize(
        ctx["program_id"], action="approve_architect_plans"
    )
    assert decision["result"] == "requires_operator"
    assert decision["reason_code"] == "ask_mode"


def test_mode_does_not_grant_all_permissions(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    policy = _enable_autonomous(ctx)
    assert policy["mode"] == "AUTONOMOUS_WITHIN_LIMITS"
    assert policy["permissions"]["generate_plans"] is True
    assert policy["permissions"]["accept_m9_proposals"] is False
    assert policy["permissions"]["approve_architect_plans"] is False
    d = ctx["autonomy"].authorize(ctx["program_id"], action="accept_m9_proposals")
    assert d["result"] == "requires_operator"


def test_cannot_enable_always_denied_permissions(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    ctx["autonomy"].ensure_policy(ctx["program_id"], idempotency_key="e1")
    for perm in ALWAYS_DENIED:
        with pytest.raises(ProgramError) as exc:
            ctx["autonomy"].update_policy(
                ctx["program_id"],
                mode="AUTONOMOUS_WITHIN_LIMITS",
                permissions={perm: True},
                idempotency_key=f"bad-{perm}",
            )
        assert exc.value.code == "permission_denied"


def test_corrupt_policy_fails_closed(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    pid = ctx["program_id"]
    ctx["autonomy"].ensure_policy(pid, idempotency_key="e2")
    path = ctx["programs"].root / "autonomy" / pid / "policy.json"
    atomic_write_json(path, {"kind": "not_a_policy", "policy_id": "apol-x"})
    with pytest.raises(ProgramError) as exc:
        ctx["autonomy"].get_policy(pid)
    assert exc.value.code == "corrupt_autonomy"


def test_pause_resume_disable_and_emergency_stop(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    pid = ctx["program_id"]
    _enable_autonomous(
        ctx, permissions={"approve_architect_plans": True}
    )
    paused = ctx["autonomy"].pause(pid)
    assert paused["paused"] is True
    d = ctx["autonomy"].authorize(pid, action="approve_architect_plans")
    assert d["result"] == "denied"
    assert d["reason_code"] == "autonomy_paused"

    resumed = ctx["autonomy"].resume(pid)
    assert resumed["paused"] is False

    stopped = ctx["autonomy"].emergency_stop(pid, rationale="halt")
    assert stopped["emergency_stopped"] is True
    assert stopped["mode"] == "ASK"
    d2 = ctx["autonomy"].authorize(pid, action="approve_architect_plans")
    assert d2["reason_code"] == "emergency_stopped"

                                                 
    autonomy2 = AutonomyStore(
        ctx["programs"],
        architect=ctx["architect"],
        replanning=ctx["replan"],
        workstreams=ctx["workstreams"],
    )
    got = autonomy2.get_policy(pid)
    assert got["emergency_stopped"] is True
    assert got["mode"] == "ASK"

    cleared = autonomy2.clear_emergency_stop(pid)
    assert cleared["emergency_stopped"] is False
    assert cleared["mode"] == "ASK"
    assert cleared["enabled"] is False

    autonomy2.update_policy(
        pid,
        mode="AUTONOMOUS_WITHIN_LIMITS",
        permissions={"approve_architect_plans": True},
        idempotency_key="re-enable",
    )
    autonomy2.disable(pid)
    d3 = autonomy2.authorize(pid, action="approve_architect_plans")
    assert d3["result"] == "requires_operator"
    assert d3["reason_code"] == "ask_mode"


                                                                                


def test_autonomous_approve_when_permitted(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    _enable_autonomous(
        ctx,
        permissions={"approve_architect_plans": True},
        limits={"max_autonomous_approvals": 5},
    )
    out = ctx["autonomy"].autonomous_approve_plan(
        ctx["program_id"], plan["plan_id"], idempotency_key="ap1"
    )
    assert out["authorized"] is True
    assert out["plan"]["status"] == "approved"
    assert out["plan"]["approved_by"] == "autonomy.policy"
    # Retry idempotent
    out2 = ctx["autonomy"].autonomous_approve_plan(
        ctx["program_id"], plan["plan_id"], idempotency_key="ap1"
    )
    assert out2["authorized"] is True
    assert out2["plan"]["plan_id"] == plan["plan_id"]


def test_autonomous_arm_hard_denied(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    ctx["architect"].approve_plan(ctx["program_id"], plan["plan_id"])
    _enable_autonomous(ctx, permissions={"approve_architect_plans": True})
    out = ctx["autonomy"].autonomous_arm_plan(
        ctx["program_id"], plan["plan_id"], idempotency_key="arm1"
    )
    assert out["authorized"] is False
    assert out["decision"]["reason_code"] == "hard_denied"
                                           
    session = ctx["architect"].get_session(ctx["program_id"])
    assert session.get("armed") is False


def test_approve_requires_permission_even_in_autonomous_mode(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    _enable_autonomous(ctx)                       
    out = ctx["autonomy"].autonomous_approve_plan(
        ctx["program_id"], plan["plan_id"], idempotency_key="ap-deny"
    )
    assert out["authorized"] is False
    assert out["decision"]["result"] == "requires_operator"


def test_concurrent_final_approval_budget(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    _enable_architect(ctx)
    p1 = ctx["architect"].propose_plan(
        ctx["program_id"],
        summary="Plan A",
        seat_intents=_intents(1),
        coordination_pattern="independent_exploration",
    )
    p2 = ctx["architect"].propose_plan(
        ctx["program_id"],
        summary="Plan B",
        seat_intents=_intents(1),
        coordination_pattern="independent_exploration",
    )
    _enable_autonomous(
        ctx,
        permissions={"approve_architect_plans": True},
        limits={"max_autonomous_approvals": 1},
    )
    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(2)

    def worker(plan_id: str, key: str) -> None:
        try:
            barrier.wait(timeout=5)
            results.append(
                ctx["autonomy"].autonomous_approve_plan(
                    ctx["program_id"], plan_id, idempotency_key=key
                )
            )
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=worker, args=(p1["plan_id"], "c1"))
    t2 = threading.Thread(target=worker, args=(p2["plan_id"], "c2"))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)
    assert not errors
    allowed = [r for r in results if r.get("authorized")]
    denied = [r for r in results if not r.get("authorized")]
    assert len(allowed) == 1
    assert len(denied) == 1
    assert denied[0]["decision"]["reason_code"] == "budget_exceeded"
    usage = ctx["autonomy"].get_policy(ctx["program_id"])["usage_counters"]
    assert usage["approve_architect_plans"] == 1


def test_emergency_stop_blocks_before_approve(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    _enable_autonomous(
        ctx, permissions={"approve_architect_plans": True}
    )
    ctx["autonomy"].emergency_stop(ctx["program_id"], rationale="stop")
    out = ctx["autonomy"].autonomous_approve_plan(
        ctx["program_id"], plan["plan_id"], idempotency_key="ap-stop"
    )
    assert out["authorized"] is False
    assert out["decision"]["reason_code"] == "emergency_stopped"
    got = ctx["architect"].get_plan(ctx["program_id"], plan["plan_id"])
    assert got["status"] == "proposed"


                                                                                


def test_m9_autonomous_accept_when_enabled(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c1"
    )
    synth = _synthesis(ctx)
    proposed = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="r1",
    )
    round_id = proposed["round"]["round_id"]
    _enable_autonomous(
        ctx,
        permissions={"accept_m9_proposals": True},
        limits={"max_autonomous_m9_accepts": 3, "max_replan_rounds": 3},
    )
    out = ctx["autonomy"].autonomous_accept_m9(
        ctx["program_id"], round_id, idempotency_key="m9a1"
    )
    assert out["authorized"] is True
    assert out["round"]["status"] == "accepted"
    assert out["round"]["decision_actor"] == "autonomy.policy"
    assert out["plan"]["status"] == "proposed"
    assert out["verified"] is False
                           
    assert out["plan"]["status"] != "approved"


def test_m9_manual_default_requires_operator(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    chain = ctx["replan"].create_chain(
        ctx["program_id"], baseline_plan_id=plan["plan_id"], idempotency_key="c2"
    )
    synth = _synthesis(ctx)
    proposed = ctx["replan"].propose_round(
        ctx["program_id"],
        chain["chain_id"],
        synthesis_id=synth["synthesis_id"],
        synthesis_version_id=synth["version_id"],
        idempotency_key="r2",
    )
    _enable_autonomous(ctx)                         
    out = ctx["autonomy"].autonomous_accept_m9(
        ctx["program_id"],
        proposed["round"]["round_id"],
        idempotency_key="m9-deny",
    )
    assert out["authorized"] is False
    assert out["decision"]["result"] == "requires_operator"


def test_hard_deny_execution_actions(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    _enable_autonomous(ctx)
    for action in (
        "create_or_start_attempts",
        "execute_live_experiments",
        "issue_execution_grants",
        "change_autonomy_policy",
        "arm_architect_plans",
    ):
        d = ctx["autonomy"].authorize(ctx["program_id"], action=action)
        assert d["result"] == "denied"
        assert d["reason_code"] == "hard_denied"
        assert d["authority"] == "autonomy.policy"


def test_policy_version_change_invalidates_stale_reservation(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx)
    _enable_autonomous(
        ctx, permissions={"approve_architect_plans": True}
    )
    auth = ctx["autonomy"].authorize(
        ctx["program_id"], action="approve_architect_plans"
    )
    assert auth["result"] == "allowed"
                                        
    ctx["autonomy"].update_policy(
        ctx["program_id"],
        limits={"max_autonomous_approvals": 1},
        idempotency_key="bump-v",
    )
    reserved = ctx["autonomy"]._reserve_usage(
        ctx["program_id"],
        action="approve_architect_plans",
        usage_key="approve_architect_plans",
        limit_key="max_autonomous_approvals",
        target={"plan_id": plan["plan_id"]},
        expected_policy_version=auth["policy_version"],
    )
    assert reserved["result"] == "denied"
    assert reserved["reason_code"] == "stale_autonomy_authorization"


def test_events_emitted(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    pid = ctx["program_id"]
    ctx["autonomy"].ensure_policy(pid, idempotency_key="ev-ensure")
    _enable_autonomous(ctx, permissions={"approve_architect_plans": True})
    plan = _propose(ctx)
    ctx["autonomy"].autonomous_approve_plan(
        pid, plan["plan_id"], idempotency_key="ev-ap"
    )
    ctx["autonomy"].emergency_stop(pid, rationale="audit")
    events = ProgramEventStore(ctx["programs"]).list_events(pid, limit=200)
    types = {e["event_type"] for e in (events.get("events") or [])}
    assert "autonomy_policy_created" in types
    assert "autonomy_enabled" in types
    assert "autonomous_plan_approved" in types
    assert "autonomy_emergency_stopped" in types


def test_single_agent_only_blocks_multi_seat_approve(tmp_path: Path) -> None:
    ctx = _stack(tmp_path)
    plan = _propose(ctx, n=2)
    ctx["autonomy"].ensure_policy(ctx["program_id"], idempotency_key="sa-e")
    ctx["autonomy"].update_policy(
        ctx["program_id"],
        mode="SINGLE_AGENT_ONLY",
        permissions={"approve_architect_plans": True, "generate_plans": True},
        idempotency_key="sa-u",
    )
    with pytest.raises(ProgramError) as exc:
        ctx["autonomy"].autonomous_approve_plan(
            ctx["program_id"], plan["plan_id"], idempotency_key="sa-ap"
        )
    assert exc.value.code == "permission_denied"
