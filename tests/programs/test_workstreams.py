"""M5 — Workstream persistence, arm binding, recovery, lifecycle."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.events import ProgramEventStore
from programs.hypotheses import HypothesisStore
from programs.reconciliation import ReconciliationService
from programs.research_strategy import ResearchStrategyPlanner
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from programs.workstreams import (
    WorkstreamStore,
    arm_operation_id,
    deterministic_workstream_id,
)
from providers import ScriptedModelProvider


def _stack(tmp_path: Path, *, budgets: dict | None = None):
    root = tmp_path / "ws"
    programs = ProgramStore(root)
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
    program = programs.create_program(
        title="P",
        objective="Investigate competing retrieval mechanisms under label noise",
        coordination_mode="independent_exploration",
        status="active",
        budgets=budgets
        or {"max_seats": 8, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    hyp = HypothesisStore(programs)
    return programs, hyp, architect, seats, attempts, workstreams, program["program_id"]


def _fields(statement: str) -> dict[str, Any]:
    return {
        "statement": statement,
        "rationale": f"Why {statement}",
        "assumptions": ["Labels mostly stable"],
        "success_criteria": ["Recall@10 improves"],
        "failure_criteria": ["Recall@10 flat"],
        "expected_information_gain_band": "medium",
        "information_gain_rationale": "Discriminates approaches",
        "uncertainty_notes": "Noise model unknown",
    }


def _seed(hyp: HypothesisStore, program_id: str, *statements: str) -> list[dict]:
    return [hyp.create_hypothesis(program_id, **_fields(s)) for s in statements]


def _reconcile(hyp: HypothesisStore, program_id: str, key: str = "rec-1") -> dict:
    service = ReconciliationService(hyp, provider=None)
    return service.analyze_portfolio(
        program_id, idempotency_key=key, include_semantic=False
    )


def _planner(hyp, architect, script: dict) -> ResearchStrategyPlanner:
    provider = ScriptedModelProvider([script])
    return ResearchStrategyPlanner(hyp, architect, provider=provider)


def _collab(hyp_ids: list[str]) -> dict:
    return {
        "strategy": "B",
        "decision": "collaborative_team_proposed",
        "rationale": "Specialists collaborate on one coupled problem.",
        "coordination_pattern": "specialist_collaboration",
        "groups": [
            {
                "purpose": "Coupled investigation",
                "hypothesis_ids": hyp_ids,
                "responsibilities": ["literature", "analysis", "critique"],
                "required_roles": ["researcher", "analyst", "red_team"],
                "independence": "shared_context",
                "rationale": "Shared mechanism",
            }
        ],
        "seat_intents": [
            {
                "role": "researcher",
                "title": "Literature",
                "mandate": "Survey related work thoroughly.",
                "task_title": "Lit review",
                "task_instructions": "Collect sources.",
            },
            {
                "role": "analyst",
                "title": "Analyst",
                "mandate": "Analyse evidence carefully.",
                "task_title": "Analyse",
                "task_instructions": "Compare findings.",
            },
            {
                "role": "red_team",
                "title": "Red team",
                "mandate": "Challenge weak claims carefully.",
                "task_title": "Critique",
                "task_instructions": "Find gaps.",
            },
        ],
        "uncertainty": "Medium",
        "information_gain_summary": "high",
    }


def _independent(hyp_ids: list[str]) -> dict:
    groups = []
    intents = []
    for i, hid in enumerate(hyp_ids[:3]):
        groups.append(
            {
                "purpose": f"Independent track {i+1}",
                "hypothesis_ids": [hid],
                "responsibilities": [f"track-{i+1}"],
                "required_roles": ["researcher"],
                "independence": "independent",
                "rationale": f"Separate direction {i+1}",
            }
        )
        intents.append(
            {
                "role": "researcher",
                "title": f"Investigator {i+1}",
                "mandate": f"Independently investigate hypothesis track {i+1}.",
                "task_title": f"Explore {i+1}",
                "task_instructions": f"Investigate track {i+1}.",
                "group_refs": [f"grp-{i+1}"],
            }
        )
    return {
        "strategy": "C",
        "decision": "independent_workstreams_proposed",
        "rationale": "Distinct directions warrant independent investigations.",
        "coordination_pattern": "independent_exploration",
        "groups": groups,
        "seat_intents": intents,
        "uncertainty": "Medium",
        "information_gain_summary": "high",
    }


def _hybrid(hyp_ids: list[str]) -> dict:
    g1, g2 = hyp_ids[0], hyp_ids[1]
    return {
        "strategy": "D",
        "decision": "hybrid_proposed",
        "rationale": "Two tracks share a critic specialist.",
        "coordination_pattern": "specialist_collaboration",
        "groups": [
            {
                "purpose": "Track A",
                "hypothesis_ids": [g1],
                "responsibilities": ["a"],
                "required_roles": ["researcher"],
                "independence": "hybrid_node",
                "rationale": "A",
            },
            {
                "purpose": "Track B",
                "hypothesis_ids": [g2],
                "responsibilities": ["b"],
                "required_roles": ["analyst"],
                "independence": "hybrid_node",
                "rationale": "B",
            },
        ],
        "shared_specialists": ["red_team"],
        "seat_intents": [
            {
                "role": "researcher",
                "title": "A lead",
                "mandate": "Lead track A investigation carefully.",
                "group_refs": ["grp-1"],
            },
            {
                "role": "analyst",
                "title": "B lead",
                "mandate": "Lead track B investigation carefully.",
                "group_refs": ["grp-2"],
            },
            {
                "role": "red_team",
                "title": "Shared red team",
                "mandate": "Critique both tracks for shared failure modes.",
                "group_refs": ["grp-1", "grp-2"],
            },
        ],
        "uncertainty": "Medium",
        "information_gain_summary": "high",
    }


def _single_agent() -> dict:
    return {
        "strategy": "A",
        "decision": "single_agent_recommended",
        "rationale": "One investigator is enough.",
        "groups": [],
        "seat_intents": [],
        "uncertainty": "Low",
        "information_gain_summary": "medium",
    }


def _clear_pending(hyp: HypothesisStore, program_id: str, key: str) -> None:
    rec = _reconcile(hyp, program_id, key=key)
    service = ReconciliationService(hyp, provider=None)
    for d in rec["decisions"]:
        if d["status"] == "pending":
            service.reject_decision(program_id, d["decision_id"], rejected_by="op")


def _enable_and_plan(architect, hyp, program_id: str, script: dict, key: str):
    architect.enable(program_id, mandate="Coordinate research honestly.")
    _clear_pending(hyp, program_id, key=f"rec-{key}")
    planner = _planner(hyp, architect, script)
    return planner.plan_from_portfolio(
        program_id, idempotency_key=key, scope_kind="full_portfolio"
    )


                                                                                


def test_strategy_b_arm_creates_one_workstream(tmp_path: Path) -> None:
    programs, hyp, architect, seats, attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(
        hyp,
        program_id,
        "Noise is adversarial",
        "Noise is random",
        "Noise is structured",
    )
    hyp_ids = [r["hypothesis_id"] for r in rows]
    result = _enable_and_plan(architect, hyp, program_id, _collab(hyp_ids), "b1")
    assert result["decision"] == "collaborative_team_proposed"
    plan_id = result["architect_plan_id"]
    assert plan_id

                                                
    assert workstreams.list_workstreams(program_id)["count"] == 0
    architect.approve_plan(program_id, plan_id)
    assert workstreams.list_workstreams(program_id)["count"] == 0

    arm = architect.arm(program_id, plan_id=plan_id)
    assert arm["workstream_binding"]["skipped"] is False
    assert len(arm["workstream_binding"]["workstreams"]) == 1
    ws = arm["workstream_binding"]["workstreams"][0]
    assert ws["status"] == "armed"
    assert set(ws["hypothesis_ids"]) == set(hyp_ids)
    assert len(ws["seat_ids"]) == 3
    assert len(ws["task_ids"]) == 3
                                                                    
    assert ws["execution_refs"] == []
    assert arm["attempts_created"] == 0
    assert attempts.list_program_attempts(program_id) == []
    for item in arm["spawned"]:
        assert item["attempt_id"] is None
        prep = architect.prepare_attempt(
            program_id,
            plan_id=plan_id,
            task_id=item["task_id"],
            seat_id=item["seat_id"],
            workstream_id=ws["workstream_id"],
            idempotency_key=f"ws-prep-{item['task_id']}",
        )
        assert prep["attempt"]["status"] == "queued"
        assert prep["workstream"]["status"] == "armed"

    linked = workstreams.get_workstream(program_id, ws["workstream_id"])
    assert len(linked["execution_refs"]) == 3
    assert linked["status"] == "armed"

    listed = workstreams.list_workstreams(program_id)
    assert listed["count"] == 1


def test_strategy_c_arm_creates_three_workstreams(tmp_path: Path) -> None:
    _programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "H1 alpha", "H2 beta", "H3 gamma")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    result = _enable_and_plan(
        architect, hyp, program_id, _independent(hyp_ids), "c1"
    )
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)
    arm = architect.arm(program_id, plan_id=plan_id)
    wss = arm["workstream_binding"]["workstreams"]
    assert len(wss) == 3
    memberships = [set(w["hypothesis_ids"]) for w in wss]
    assert memberships == [{hyp_ids[0]}, {hyp_ids[1]}, {hyp_ids[2]}]
                                                              
    assert all(len(w["seat_ids"]) >= 1 for w in wss)
    assert workstreams.list_workstreams(program_id)["count"] == 3


def test_strategy_d_shared_specialist_seat(tmp_path: Path) -> None:
    _programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "Track A claim", "Track B claim")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    result = _enable_and_plan(architect, hyp, program_id, _hybrid(hyp_ids), "d1")
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)
    arm = architect.arm(program_id, plan_id=plan_id)
    wss = arm["workstream_binding"]["workstreams"]
    assert len(wss) == 2
    seat_sets = [set(w["seat_ids"]) for w in wss]
    shared = seat_sets[0] & seat_sets[1]
    assert len(shared) == 1                           
                                                
    all_seats = set().union(*seat_sets)
    assert len(all_seats) == 3


def test_strategy_a_creates_no_workstream(tmp_path: Path) -> None:
    _programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    _seed(hyp, program_id, "Simple question")
    result = _enable_and_plan(architect, hyp, program_id, _single_agent(), "a1")
    assert result["architect_plan_id"] is None
    assert workstreams.list_workstreams(program_id)["count"] == 0


def test_operator_plan_unaffected(tmp_path: Path) -> None:
    _programs, _hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    architect.enable(program_id, mandate="Operator authored.")
    plan = architect.propose_plan(
        program_id,
        summary="Manual plan",
        seat_intents=[
            {
                "role": "researcher",
                "title": "Explorer",
                "mandate": "Investigate manually authored plan thoroughly.",
            }
        ],
    )
    architect.approve_plan(program_id, plan["plan_id"])
    arm = architect.arm(program_id, plan_id=plan["plan_id"])
    assert arm["workstream_binding"]["skipped"] is True
    assert arm["workstream_binding"]["reason"] == "no_m4_provenance"
    assert workstreams.list_workstreams(program_id)["count"] == 0
    assert len(arm["spawned"]) == 1


def test_binding_idempotent_replay(tmp_path: Path) -> None:
    _programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "H1", "H2")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    result = _enable_and_plan(
        architect, hyp, program_id, _collab(hyp_ids[:2] + [hyp_ids[0]]), "id1"
    )
                                                     
                                                             
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)
    arm1 = architect.arm(program_id, plan_id=plan_id)
    ws_ids = [w["workstream_id"] for w in arm1["workstream_binding"]["workstreams"]]
    replay = workstreams.bind_after_successful_arm(program_id, plan_id=plan_id)
    assert [w["workstream_id"] for w in replay["workstreams"]] == ws_ids
    assert workstreams.list_workstreams(program_id)["count"] == len(ws_ids)


def test_binding_recovery_after_partial_write(tmp_path: Path) -> None:
    programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "A", "B", "C")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    result = _enable_and_plan(
        architect, hyp, program_id, _independent(hyp_ids), "rec1"
    )
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)

                                                               
    architect.bind_workstreams(None)
    arm = architect.arm(program_id, plan_id=plan_id)
    assert arm.get("workstream_binding") is None
    assert workstreams.list_workstreams(program_id)["count"] == 0

                        
    architect.bind_workstreams(workstreams)
    recovered = workstreams.recover_binding(program_id, plan_id)
    assert recovered["status"] == "completed"
    assert len(recovered["workstreams"]) == 3
    ids1 = [w["workstream_id"] for w in recovered["workstreams"]]

                                                                               
    plan = architect.get_plan(program_id, plan_id)
    op_id = arm_operation_id(
        plan_id=plan_id, executed_round=int(plan.get("executed_round") or 1)
    )
    binding_path = (
        programs.root / "workstreams" / program_id / "bindings" / f"{op_id}.json"
    )
    journal = json.loads(binding_path.read_text(encoding="utf-8"))
                                      
    for ws_id in ids1[1:]:
        (
            programs.root / "workstreams" / program_id / "workstreams" / f"{ws_id}.json"
        ).unlink()
    journal["status"] = "binding"
    for row in journal["expected"]:
        if row["workstream_id"] in ids1[1:]:
            row["persisted"] = False
            row["event_emitted"] = False
    binding_path.write_text(json.dumps(journal, indent=2) + "\n", encoding="utf-8")

    again = workstreams.recover_binding(program_id, plan_id)
    assert again["status"] == "completed"
    ids2 = [w["workstream_id"] for w in again["workstreams"]]
    assert ids2 == ids1
    assert workstreams.list_workstreams(program_id)["count"] == 3


def test_attempt_lifecycle_updates_workstream(tmp_path: Path) -> None:
    _programs, hyp, architect, _seats, attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "L1", "L2")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    script = _collab(hyp_ids + [hyp_ids[0]])
                                
    script["groups"][0]["hypothesis_ids"] = hyp_ids
    result = _enable_and_plan(architect, hyp, program_id, script, "life1")
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)
    arm = architect.arm(program_id, plan_id=plan_id)
    ws = arm["workstream_binding"]["workstreams"][0]
    ws_id = ws["workstream_id"]
    assert ws["status"] == "armed"
    assert ws["execution_refs"] == []

    attempt_ids: list[str] = []
    for index, item in enumerate(arm["spawned"]):
        prep = architect.prepare_attempt(
            program_id,
            plan_id=plan_id,
            task_id=item["task_id"],
            seat_id=item["seat_id"],
            workstream_id=ws_id,
            idempotency_key=f"life-prep-{index}",
        )
        attempt_ids.append(prep["attempt"]["attempt_id"])
    assert len(attempt_ids) >= 2
    assert workstreams.get_workstream(program_id, ws_id)["status"] == "armed"

                                     
    refreshed = workstreams.refresh_status(program_id, ws_id)
    assert refreshed["status"] == "armed"

                           
    attempts.transition(attempt_ids[0], "starting", program_id=program_id)
    attempts.transition(attempt_ids[0], "running", program_id=program_id)
    running = workstreams.get_workstream(program_id, ws_id)
    assert running["status"] == "running"

                                                                                
                                                       
    attempts.transition(attempt_ids[0], "completed", program_id=program_id)
    mid = workstreams.refresh_status(program_id, ws_id)
    assert mid["status"] == "armed"

                                      
    for aid in attempt_ids[1:]:
        attempts.transition(aid, "starting", program_id=program_id)
        attempts.transition(aid, "failed", program_id=program_id)
    done = workstreams.refresh_status(program_id, ws_id)
    assert done["status"] == "reconcile_pending"

    closed = workstreams.close_workstream(
        program_id, ws_id, rationale="Operator review complete"
    )
    assert closed["status"] == "closed"


def test_abandon_requires_rationale(tmp_path: Path) -> None:
    _programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "X", "Y")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    script = _collab(hyp_ids + [hyp_ids[0]])
    script["groups"][0]["hypothesis_ids"] = hyp_ids
    result = _enable_and_plan(architect, hyp, program_id, script, "ab1")
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)
    arm = architect.arm(program_id, plan_id=plan_id)
    ws_id = arm["workstream_binding"]["workstreams"][0]["workstream_id"]
    with pytest.raises(ProgramError) as exc:
        workstreams.abandon_workstream(program_id, ws_id, rationale="  ")
    assert exc.value.code == "invalid_request"
    abandoned = workstreams.abandon_workstream(
        program_id, ws_id, rationale="Operator stopped this investigation"
    )
    assert abandoned["status"] == "abandoned"


def test_workstream_ids_stable_across_recovery(tmp_path: Path) -> None:
    plan_id = "aplan-" + ("a" * 16)
    a = deterministic_workstream_id(plan_id=plan_id, group_ref="grp-1")
    b = deterministic_workstream_id(plan_id=plan_id, group_ref="grp-1")
    c = deterministic_workstream_id(plan_id=plan_id, group_ref="grp-2")
    assert a == b
    assert a != c
    assert a.startswith("ws-")


def test_events_emitted_for_workstream_arm(tmp_path: Path) -> None:
    programs, hyp, architect, _seats, _attempts, workstreams, program_id = _stack(
        tmp_path
    )
    rows = _seed(hyp, program_id, "E1", "E2")
    hyp_ids = [r["hypothesis_id"] for r in rows]
    script = _collab(hyp_ids + [hyp_ids[0]])
    script["groups"][0]["hypothesis_ids"] = hyp_ids
    result = _enable_and_plan(architect, hyp, program_id, script, "ev1")
    plan_id = result["architect_plan_id"]
    architect.approve_plan(program_id, plan_id)
    architect.arm(program_id, plan_id=plan_id)
    events = ProgramEventStore(programs).list_events(program_id, limit=500)
    types = [e["event_type"] for e in events["events"]]
    assert "workstream_armed" in types
    # Idempotent rebind does not duplicate logical event ids
    workstreams.bind_after_successful_arm(program_id, plan_id=plan_id)
    events2 = ProgramEventStore(programs).list_events(program_id, limit=500)
    armed = [e for e in events2["events"] if e["event_type"] == "workstream_armed"]
    ids = [e["event_id"] for e in armed]
    assert len(ids) == len(set(ids))
