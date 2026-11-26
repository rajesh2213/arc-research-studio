"""F3b — Architect domain, plans, patterns, rounds (A1–A3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from programs.architect import (
    DEFAULT_MAX_ROUNDS,
    HARD_CEILING_MAX_ROUNDS,
    ArchitectStore,
    resolve_max_rounds,
    validate_plan,
)
from programs.attempts import AttemptStore
from programs.events import PROGRAM_EVENT_TYPES, ProgramEventStore
from programs.orchestration import prepare_attempt_start
from programs.seats import SeatStore
from programs.store import ProgramError, ProgramStore
from runtime.local_adapter import LocalRuntimeAdapter
from runtime.manager import RunManager
from tests.agents.test_research_graph import _QUESTION
from tests.runtime.test_runtime_composition import _answers, _compose, _config


def _stores(tmp_path: Path, *, budgets: dict | None = None):
    root = tmp_path / "ws"
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace="ws")
    seats = SeatStore(programs, workspace="ws", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="ws", seats=seats, attempts=attempts
    )
    program = programs.create_program(
        title="P",
        objective="Coordinate research",
        coordination_mode="independent_exploration",
        status="active",
        budgets=budgets
        or {"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    return architect, seats, attempts, programs, program["program_id"]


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


def test_enable_creates_architect_seat_and_session(tmp_path: Path) -> None:
    architect, seats, _attempts, _programs, program_id = _stores(tmp_path)
    session = architect.enable(
        program_id,
        mandate="Coordinate independent explorers toward the objective.",
    )
    assert session["enabled"] is True
    assert session["armed"] is False
    assert session["architect_seat_id"].startswith("seat-")
    assert session["round"] == 0
    assert session["max_rounds"] == 3
    assert session["seat"]["role"] == "architect"
    assert session["seat"]["status"] == "active"

                                                  
    with pytest.raises(ProgramError) as exc:
        seats.create_seat(
            program_id,
            role="architect",
            title="Nope",
            mandate="Should fail",
        )
    assert exc.value.code == "role_reserved"

                            
    with pytest.raises(ProgramError) as exc2:
        architect.enable(program_id, mandate="Again")
    assert exc2.value.code == "architect_already_exists"

    events = ProgramEventStore(architect.programs).list_events(program_id)
    types = {e["event_type"] for e in events["events"]}
    assert "architect_enabled" in types
    assert "seat_created" in types


def test_plan_propose_approve_reject_and_edit(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Coordinate research seats.")
    plan = architect.propose_plan(
        program_id,
        summary="Two isolated explorers",
        seat_intents=_intents(2),
        coordination_pattern="independent_exploration",
    )
    assert plan["status"] == "proposed"
    assert plan["plan_id"].startswith("aplan-")

    edited = architect.update_plan(
        program_id,
        plan["plan_id"],
        {"summary": "Two explorers (edited)"},
    )
    assert edited["summary"] == "Two explorers (edited)"
    assert edited["status"] == "proposed"

    approved = architect.approve_plan(program_id, plan["plan_id"])
    assert approved["status"] == "approved"
    assert approved["approved_by"] == "operator.local"

                        
    with pytest.raises(ProgramError) as exc:
        architect.approve_plan(program_id, plan["plan_id"])
    assert exc.value.code == "invalid_plan_status"

                                 
    plan2 = architect.propose_plan(
        program_id,
        summary="Alt",
        seat_intents=_intents(1),
        revision_of=plan["plan_id"],
    )
    rejected = architect.reject_plan(program_id, plan2["plan_id"], reason="nope")
    assert rejected["status"] == "rejected"
    session = architect.get_session(program_id)
    assert session["armed"] is False


def test_invalid_plans_refused(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Coordinate.")
    program = architect.programs.get_program(program_id)

    with pytest.raises(ProgramError) as exc:
        architect.propose_plan(
            program_id,
            summary="Recursive",
            seat_intents=[
                {
                    "role": "architect",
                    "title": "Nested",
                    "mandate": "Should fail",
                }
            ],
        )
    assert exc.value.code in {"invalid_plan", "architect_recursion_forbidden"}

    with pytest.raises(ProgramError):
        validate_plan(
            {
                "kind": "architect_plan",
                "coordination_pattern": "adversarial_review",
                "summary": "Missing red team",
                "seat_intents": [
                    {
                        "role": "researcher",
                        "title": "P",
                        "mandate": "Propose",
                    }
                ],
            },
            program=program,
        )

    with pytest.raises(ProgramError) as exc2:
        architect.propose_plan(
            program_id,
            summary="Bleed",
            seat_intents=[
                {
                    "role": "analyst",
                    "title": "Downstream",
                    "mandate": "Use peer",
                    "declared_deliverables": ["peer_chat:all"],
                }
            ],
            coordination_pattern="specialist_collaboration",
        )
    assert exc2.value.code == "isolation_unsafe"

    with pytest.raises(ProgramError) as exc3:
        architect.propose_plan(
            program_id,
            summary="Too many",
            seat_intents=_intents(10),
        )
    assert exc3.value.code == "seat_cap_exceeded"


def test_arm_spawns_seats_tasks_attempts_and_synthesis(tmp_path: Path) -> None:
    architect, seats, attempts, _programs, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Coordinate explorers.")
    plan = architect.propose_plan(
        program_id,
        summary="Independent pair",
        seat_intents=_intents(2),
    )
    architect.approve_plan(program_id, plan["plan_id"])

                                                                                
    result = architect.arm(program_id, plan_id=plan["plan_id"])
    assert result["session"]["round"] == 1
    assert result["session"]["armed"] is False                           
    assert len(result["spawned"]) == 2
                                   
    assert result["attempts_created"] == 0
    assert result["execution_started"] is False
    assert all(item["attempt_id"] is None for item in result["spawned"])
    assert result["synthesis"]["verified"] is False
    assert result["synthesis"]["draft_phase"] == "plan_setup"
    assert "not a Verified" in result["synthesis"]["uncertainty"]
    assert attempts.list_program_attempts(program_id) == []

    listed = seats.list_seats(program_id)
    roles = {s["role"] for s in listed}
    assert "architect" in roles
    assert "researcher" in roles
    assert len([s for s in listed if s["role"] != "architect"]) == 2

                                                  
    for index, item in enumerate(result["spawned"]):
        prepared = architect.prepare_attempt(
            program_id,
            plan_id=plan["plan_id"],
            task_id=item["task_id"],
            seat_id=item["seat_id"],
            idempotency_key=f"prep-{index}",
        )
        assert prepared["execution_started"] is False
        assert prepared["authorization_granted"] is False
        att = prepared["attempt"]
        assert att["status"] == "queued"
        assert att["seat_id"] == item["seat_id"]

    events = ProgramEventStore(architect.programs).list_events(program_id, limit=200)
    types = {e["event_type"] for e in events["events"]}
    assert "architect_armed" in types
    assert "architect_round_advanced" in types
    assert "architect_task_assigned" in types
    assert "architect_synthesis_drafted" in types
    assert "architect_plan_approved" in types
    assert "attempt_prepared" in types


def test_max_rounds_enforced(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(
        tmp_path, budgets={"max_seats": 8, "max_concurrent_attempts": 4, "max_rounds": 1}
    )
    architect.enable(program_id, mandate="One round only.")
    plan = architect.propose_plan(
        program_id, summary="R1", seat_intents=_intents(1)
    )
    architect.approve_plan(program_id, plan["plan_id"])
    architect.arm(program_id, plan_id=plan["plan_id"])
    session = architect.get_session(program_id)
    assert session["round"] == 1
    assert session["termination_reason"] == "max_rounds_reached"

    plan2 = architect.propose_plan(
        program_id, summary="R2", seat_intents=_intents(1)
    )
    architect.approve_plan(program_id, plan2["plan_id"])
    with pytest.raises(ProgramError) as exc:
        architect.arm(program_id, plan_id=plan2["plan_id"])
    assert exc.value.code == "max_rounds_exceeded"


def test_arm_requires_approval_and_active_program(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Gate test.")
    plan = architect.propose_plan(
        program_id, summary="Needs approve", seat_intents=_intents(1)
    )
    with pytest.raises(ProgramError) as exc:
        architect.arm(program_id, plan_id=plan["plan_id"])
    assert exc.value.code == "plan_approval_required"

    architect.approve_plan(program_id, plan["plan_id"])
    architect.programs.update_program(program_id, {"status": "paused"})
    with pytest.raises(ProgramError) as exc2:
        architect.arm(program_id, plan_id=plan["plan_id"])
    assert exc2.value.code == "program_not_active"


def test_disarm_terminate_and_override_events(tmp_path: Path) -> None:
    architect, seats, *_rest, program_id = _stores(tmp_path)
    session = architect.enable(program_id, mandate="Override test.")
    architect.disarm(program_id, reason="operator_disarm")
    terminated = architect.terminate(program_id, reason="operator_terminate")
    assert terminated["termination_reason"] == "operator_terminate"
    assert terminated["armed"] is False

    seats.deactivate_seat(program_id, session["architect_seat_id"])
    architect.on_architect_seat_deactivated(program_id)
    again = architect.get_session(program_id)
    assert again["enabled"] is False

    events = ProgramEventStore(architect.programs).list_events(program_id, limit=200)
    types = {e["event_type"] for e in events["events"]}
    assert "architect_override" in types
    assert "architect_terminated" in types


def test_adversarial_and_specialist_patterns(tmp_path: Path) -> None:
    architect, seats, *_rest, program_id = _stores(
        tmp_path, budgets={"max_seats": 8, "max_concurrent_attempts": 4, "max_rounds": 3}
    )
    architect.enable(program_id, mandate="Pattern test.")
    plan = architect.propose_plan(
        program_id,
        summary="Adversarial",
        coordination_pattern="adversarial_review",
        seat_intents=[
            {
                "role": "researcher",
                "title": "Proposer",
                "mandate": "Propose a solution.",
            },
            {
                "role": "red_team",
                "title": "Red team",
                "mandate": "Refute the proposal.",
            },
        ],
    )
    architect.approve_plan(program_id, plan["plan_id"])
    result = architect.arm(program_id, plan_id=plan["plan_id"])
    assert result["synthesis"]["coordination_pattern"] == "adversarial_review"
    worker_roles = {
        s["role"]
        for s in seats.list_seats(program_id)
        if s["role"] != "architect"
    }
    assert "red_team" in worker_roles

                                            
    plan2 = architect.propose_plan(
        program_id,
        summary="Specialist",
        coordination_pattern="specialist_collaboration",
        seat_intents=[
            {
                "role": "builder",
                "title": "Upstream",
                "mandate": "Produce artifact A.",
                "declared_deliverables": ["artifact:draft-a"],
            },
            {
                "role": "analyst",
                "title": "Downstream",
                "mandate": "Analyse artifact A only.",
                "declared_deliverables": ["artifact:draft-a"],
            },
        ],
    )
    assert plan2["coordination_pattern"] == "specialist_collaboration"


def test_resolve_max_rounds_defaults_and_ceiling() -> None:
    assert resolve_max_rounds({"budgets": {}}) == DEFAULT_MAX_ROUNDS
    assert resolve_max_rounds({"budgets": {"max_rounds": None}}) == DEFAULT_MAX_ROUNDS
    assert resolve_max_rounds({"budgets": {"max_rounds": 100}}) == HARD_CEILING_MAX_ROUNDS
    assert resolve_max_rounds({"budgets": {"max_rounds": 5}}) == 5


def test_architect_event_types_registered() -> None:
    for name in (
        "architect_enabled",
        "architect_armed",
        "architect_disarmed",
        "architect_plan_proposed",
        "architect_plan_approved",
        "architect_plan_rejected",
        "architect_plan_revised",
        "architect_round_advanced",
        "architect_round_refused",
        "architect_synthesis_drafted",
        "architect_terminated",
        "architect_override",
        "architect_task_assigned",
    ):
        assert name in PROGRAM_EVENT_TYPES


def test_session_persists_on_disk(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Persist.")
    path = tmp_path / "ws" / "programs" / "architect" / f"{program_id}.json"
    assert path.is_file()
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["kind"] == "architect_session"
    assert data["enabled"] is True


def test_bad_refs_and_unknown_plan_rejected(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Ref gates.")

    with pytest.raises(ProgramError) as bad_rev:
        architect.propose_plan(
            program_id,
            summary="Bad revision id",
            seat_intents=_intents(1),
            revision_of="not-a-plan",
        )
    assert bad_rev.value.code == "invalid_plan_id"

    with pytest.raises(ProgramError) as missing:
        architect.propose_plan(
            program_id,
            summary="Missing prior",
            seat_intents=_intents(1),
            revision_of="aplan-doesnotexist01",
        )
    assert missing.value.code == "unknown_plan"

    with pytest.raises(ProgramError) as convo:
        architect.propose_plan(
            program_id,
            summary="Conversation bleed",
            coordination_pattern="specialist_collaboration",
            seat_intents=[
                {
                    "role": "analyst",
                    "title": "Downstream",
                    "mandate": "Use conversation",
                    "declared_deliverables": ["conversation:peer-seat"],
                }
            ],
        )
    assert convo.value.code == "isolation_unsafe"


def test_synthesis_never_marks_verified(tmp_path: Path) -> None:
    architect, *_rest, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="No Verified authority.")
    plan = architect.propose_plan(
        program_id, summary="Synth", seat_intents=_intents(1)
    )
    architect.approve_plan(program_id, plan["plan_id"])
    result = architect.arm(program_id, plan_id=plan["plan_id"])
    assert result["synthesis"]["verified"] is False
                                                                         
    again = architect.draft_synthesis(
        program_id,
        plan_id=plan["plan_id"],
        spawned=result["spawned"],
    )
    assert again["verified"] is False
    assert "not a Verified" in again["uncertainty"]
    for row in architect.list_synthesis(program_id):
        assert row["verified"] is False


def _boom_plan(_schema: Any, _value: Any) -> None:
    raise RuntimeError("scripted architect attempt failure")


def test_lifecycle_start_complete_fail_terminate(tmp_path: Path) -> None:
    """Program → seats/tasks → approve → arm → start → monitor → complete/fail → terminate."""
    runtime, _literature = _compose(
        tmp_path / "rt",
        _config(),
        {("lab", "local-7b"): _answers()},
        require_approval=False,
    )
    manager = RunManager(runtime, max_concurrent_runs=2, recover=False)
    programs = ProgramStore(runtime.workspace.root)
    attempts = AttemptStore(programs, workspace=runtime.workspace.root.name)
    seats = SeatStore(programs, workspace=runtime.workspace.root.name, attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs,
        workspace=runtime.workspace.root.name,
        seats=seats,
        attempts=attempts,
    )
    adapter = LocalRuntimeAdapter(
        manager, workspace=runtime.workspace.root.name, attempt_store=attempts
    )
    program = programs.create_program(
        title="Lifecycle",
        objective=_QUESTION,
        coordination_mode="independent_exploration",
        status="active",
        budgets={"max_seats": 6, "max_concurrent_attempts": 4, "max_rounds": 3},
    )
    program_id = program["program_id"]

    architect.enable(program_id, mandate="Coordinate lifecycle validation.")
    plan = architect.propose_plan(
        program_id,
        summary="One explorer completes, one fails",
        seat_intents=[
            {
                "role": "researcher",
                "title": "Completer",
                "mandate": "Answer the research question.",
                "task_title": "Complete path",
                "task_instructions": _QUESTION,
            },
            {
                "role": "researcher",
                "title": "Failer",
                "mandate": "Scripted failure path.",
                "task_title": "Fail path",
                "task_instructions": _QUESTION,
            },
        ],
    )
    architect.approve_plan(program_id, plan["plan_id"])

                                                                         
    result = architect.arm(program_id, plan_id=plan["plan_id"])
    assert len(result["spawned"]) == 2
    assert result["synthesis"]["verified"] is False
    assert result["attempts_created"] == 0
    assert all(item["attempt_id"] is None for item in result["spawned"])

    terminals: list[str] = []
    for index, item in enumerate(result["spawned"]):
        prep = architect.prepare_attempt(
            program_id,
            plan_id=plan["plan_id"],
            task_id=item["task_id"],
            seat_id=item["seat_id"],
            idempotency_key=f"rt-prep-{index}",
        )
        attempt_id = prep["attempt"]["attempt_id"]
        task_id = item["task_id"]
        assert attempt_id and task_id
        if index == 0:
            runtime._scripts[("lab", "local-7b")] = [_boom_plan]
        else:
            runtime._scripts[("lab", "local-7b")] = list(_answers())
        prepared = prepare_attempt_start(
            attempts,
            program_id,
            task_id,
            attempt_id,
            manager=manager,
        )
        handle = adapter.place(prepared)
        run_id = adapter.allocate_run_id()
        adapter.start(
            handle,
            {
                "execution_kind": "research_run",
                "problem": {"question": _QUESTION},
                "run_id": run_id,
            },
        )
        finished = adapter.manager.wait(run_id, timeout=60)
        reconciled = adapter.reconcile_attempt(run_id)
        assert reconciled is not None
        terminals.append(reconciled["status"])
        assert finished.lifecycle in {"completed", "failed"}

    assert "completed" in terminals
    assert "failed" in terminals

    program_after = programs.get_program(program_id)
    assert program_after["status"] == "active"

    terminated = architect.terminate(program_id, reason="operator_terminate")
    assert terminated["termination_reason"] == "operator_terminate"
    assert terminated["armed"] is False

    with pytest.raises(ProgramError) as refused:
        architect.arm(program_id)
    assert refused.value.code == "architect_terminated"

                                                                        
    assert programs.get_program(program_id)["status"] == "active"
    runtime.close()


def test_arm_after_pause_refuses_without_corrupting_session(tmp_path: Path) -> None:
    architect, _seats, _attempts, programs, program_id = _stores(tmp_path)
    architect.enable(program_id, mandate="Pause override.")
    plan = architect.propose_plan(
        program_id, summary="Paused", seat_intents=_intents(1)
    )
    architect.approve_plan(program_id, plan["plan_id"])
    programs.update_program(program_id, {"status": "paused"})
                                                                      
    paused = architect.on_program_paused(program_id)
    assert paused is not None
    assert paused["armed"] is False
    with pytest.raises(ProgramError) as exc:
        architect.arm(program_id, plan_id=plan["plan_id"])
    assert exc.value.code == "program_not_active"
    session = architect.get_session(program_id)
    assert session["enabled"] is True
    assert session["termination_reason"] is None
