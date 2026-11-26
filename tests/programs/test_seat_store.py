"""F3a — ResearchSeat domain + persistence (Agent A)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from programs.attempts import AttemptStore
from programs.concurrency import (
    DEFAULT_MAX_SEATS,
    HARD_CEILING_MAX_SEATS,
    check_can_create_attempt,
    resolve_max_seats,
)
from programs.events import ProgramEventStore
from programs.seats import (
    SEAT_ROLES,
    SEAT_STATUSES,
    SeatStore,
    validate_seat_transition,
)
from programs.store import ProgramError, ProgramStore


def _stores(tmp_path: Path, *, workspace: str = "ws") -> tuple[SeatStore, AttemptStore, str]:
    root = tmp_path / workspace
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace=workspace)
    seats = SeatStore(programs, workspace=workspace, attempts=attempts)
    attempts.bind_seats(seats)
    program = programs.create_program(
        title="P",
        objective="Explore independently",
        coordination_mode="independent_exploration",
        status="active",
        budgets={"max_seats": 4, "max_concurrent_attempts": 2},
    )
    return seats, attempts, program["program_id"]


def test_create_seat_schema_and_persistence(tmp_path: Path) -> None:
    seats, _attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="researcher",
        title="Explorer A",
        mandate="Independently investigate the program objective.",
        status="active",
        capabilities=["search"],
    )
    assert seat["kind"] == "research_seat"
    assert seat["schema_version"] == 1
    assert seat["seat_id"].startswith("seat-")
    assert seat["program_id"] == program_id
    assert seat["workspace"] == "ws"
    assert seat["role"] == "researcher"
    assert seat["status"] == "active"
    assert seat["model_policy"] == {"mode": "workspace_default"}
    assert seat["assigned_task_ids"] == []
    assert seat["deactivated_at"] is None

    path = tmp_path / "ws" / "programs" / "seats" / f"{seat['seat_id']}.json"
    assert path.is_file()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["seat_id"] == seat["seat_id"]

    prog = seats.programs.get_program(program_id)
    assert prog["seat_ids"] == [seat["seat_id"]]
    assert prog["seat_count"] == 1


def test_list_get_update_and_lifecycle(tmp_path: Path) -> None:
    seats, _attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="analyst",
        title="A",
        mandate="Mandate text for analyst seat.",
        status="draft",
    )
    listed = seats.list_seats(program_id)
    assert [row["seat_id"] for row in listed] == [seat["seat_id"]]

    activated = seats.update_seat(program_id, seat["seat_id"], {"status": "active"})
    assert activated["status"] == "active"

    deactivated = seats.deactivate_seat(program_id, seat["seat_id"])
    assert deactivated["status"] == "deactivated"
    assert deactivated["deactivated_at"] is not None
    assert deactivated["active_attempt_ids"] == []

    reactivated = seats.update_seat(program_id, seat["seat_id"], {"status": "active"})
    assert reactivated["status"] == "active"
    assert reactivated["deactivated_at"] is None

    archived = seats.archive_seat(program_id, seat["seat_id"])
    assert archived["status"] == "archived"
    assert seats.list_seats(program_id) == []
    assert len(seats.list_seats(program_id, include_archived=True)) == 1

    purged = seats.delete_seat(program_id, seat["seat_id"], purge=True)
    assert purged["purged"] is True
    with pytest.raises(ProgramError) as exc:
        seats.get_seat(program_id, seat["seat_id"])
    assert exc.value.code == "unknown_seat"


def test_invalid_transitions_and_architect_reserved(tmp_path: Path) -> None:
    seats, _attempts, program_id = _stores(tmp_path)
    with pytest.raises(ProgramError) as reserved:
        seats.create_seat(
            program_id,
            role="architect",
            title="No",
            mandate="Must not create architect in F3a.",
        )
    assert reserved.value.code == "role_reserved"

    with pytest.raises(ProgramError) as override:
        seats.create_seat(
            program_id,
            role="researcher",
            title="X",
            mandate="Mandate with deferred model policy.",
            model_policy={"mode": "seat_override"},
        )
    assert override.value.code == "model_policy_deferred"

    seat = seats.create_seat(
        program_id,
        role="builder",
        title="B",
        mandate="Build mandate text.",
    )
    with pytest.raises(ProgramError) as bad:
        seats.update_seat(program_id, seat["seat_id"], {"status": "draft"})
    assert bad.value.code == "invalid_status_transition"

    with pytest.raises(ProgramError):
        validate_seat_transition("archived", "active")

    assert SEAT_STATUSES == {"draft", "active", "deactivated", "archived"}
    assert "architect" not in SEAT_ROLES


def test_max_seats_enforced(tmp_path: Path) -> None:
    seats, _attempts, program_id = _stores(tmp_path)
    for index in range(4):
        seats.create_seat(
            program_id,
            role="researcher",
            title=f"S{index}",
            mandate=f"Mandate for seat {index} long enough.",
        )
    with pytest.raises(ProgramError) as capped:
        seats.create_seat(
            program_id,
            role="researcher",
            title="Overflow",
            mandate="Should refuse when max_seats is reached.",
        )
    assert capped.value.code == "seat_cap_exceeded"

                                                                           
    prog = seats.programs.create_program(
        title="Defaults",
        objective="O",
        coordination_mode="independent_exploration",
        status="active",
    )
    assert resolve_max_seats(prog) == DEFAULT_MAX_SEATS
    assert HARD_CEILING_MAX_SEATS == 16


def test_assign_unassign_and_create_assigned_task(tmp_path: Path) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="theorist",
        title="T",
        mandate="Theory mandate for assignment tests.",
    )
    task = seats.programs.create_task(program_id, title="Existing")
    assert task.get("seat_id") is None

    assigned = seats.assign_task(program_id, task["task_id"], seat["seat_id"])
    assert assigned["task"]["seat_id"] == seat["seat_id"]
    assert task["task_id"] in assigned["seat"]["assigned_task_ids"]

    # Idempotent same-seat assign.
    again = seats.assign_task(program_id, task["task_id"], seat["seat_id"])
    assert again["unchanged"] is True

    created = seats.create_assigned_task(
        program_id,
        seat["seat_id"],
        title="Primary",
        instructions="Copy of objective",
        status="ready",
    )
    assert created["task"]["seat_id"] == seat["seat_id"]
    refreshed = seats.get_seat(program_id, seat["seat_id"])
    assert created["task"]["task_id"] in refreshed["assigned_task_ids"]

                               
    attempt = attempts.create_attempt(program_id, created["task"]["task_id"])
    assert attempt["seat_id"] == seat["seat_id"]

    with pytest.raises(ProgramError) as active:
        seats.unassign_task(program_id, created["task"]["task_id"])
    assert active.value.code == "task_has_active_attempt"

    attempts.transition(attempt["attempt_id"], "cancelled")
    unassigned = seats.unassign_task(program_id, created["task"]["task_id"])
    assert unassigned["task"]["seat_id"] is None


def test_assign_to_inactive_and_archived_program(tmp_path: Path) -> None:
    seats, _attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="verifier",
        title="V",
        mandate="Verifier mandate text here.",
    )
    task = seats.programs.create_task(program_id, title="T")
    seats.deactivate_seat(program_id, seat["seat_id"])
    with pytest.raises(ProgramError) as inactive:
        seats.assign_task(program_id, task["task_id"], seat["seat_id"])
    assert inactive.value.code == "seat_not_active"

    seats.programs.update_program(program_id, {"status": "archived"})
    with pytest.raises(ProgramError) as archived:
        seats.create_seat(
            program_id,
            role="researcher",
            title="Late",
            mandate="Cannot create on archived program.",
        )
    assert archived.value.code == "program_archived"


def test_deactivate_with_active_attempts_does_not_auto_cancel(
    tmp_path: Path,
) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="red_team",
        title="R",
        mandate="Red team mandate for deactivate tests.",
    )
    bound = seats.create_assigned_task(
        program_id, seat["seat_id"], title="Attack surface"
    )
    attempt = attempts.create_attempt(program_id, bound["task"]["task_id"])
    attempts.transition(attempt["attempt_id"], "starting")
    attempts.transition(attempt["attempt_id"], "running")

    result = seats.deactivate_seat(
        program_id, seat["seat_id"], cancel_active_attempts=True
    )
    assert result["status"] == "deactivated"
    assert result["cancel_active_attempts"] is True
    assert attempt["attempt_id"] in result["active_attempt_ids"]
                                                                        
    assert attempts.get_attempt(attempt["attempt_id"])["status"] == "running"

    with pytest.raises(ProgramError) as busy:
        seats.archive_seat(program_id, seat["seat_id"])
    assert busy.value.code == "seat_busy"

    with pytest.raises(ProgramError) as no_create:
        attempts.create_attempt(program_id, bound["task"]["task_id"])
    assert no_create.value.code == "active_attempt_exists"

    other = seats.programs.create_task(program_id, title="Other2")
                                                                          
    seats.programs.update_task(
        program_id, other["task_id"], {"seat_id": seat["seat_id"]}
    )
    with pytest.raises(ProgramError) as seat_inactive:
        attempts.create_attempt(program_id, other["task_id"])
    assert seat_inactive.value.code == "seat_not_active"


def test_role_change_refused_when_busy(tmp_path: Path) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="researcher",
        title="Busy",
        mandate="Busy seat mandate for role change.",
    )
    bound = seats.create_assigned_task(program_id, seat["seat_id"], title="Work")
    attempts.create_attempt(program_id, bound["task"]["task_id"])
    with pytest.raises(ProgramError) as busy:
        seats.update_seat(program_id, seat["seat_id"], {"role": "analyst"})
    assert busy.value.code == "seat_busy"


def test_unknown_seat_wrong_program_workspace_isolation(tmp_path: Path) -> None:
    a, _aa, prog_a = _stores(tmp_path, workspace="ws-a")
    b, _ab, prog_b = _stores(tmp_path, workspace="ws-b")
    seat_a = a.create_seat(
        prog_a,
        role="researcher",
        title="Only A",
        mandate="Workspace isolation mandate text.",
    )

    with pytest.raises(ProgramError) as unknown:
        b.get_seat(prog_b, seat_a["seat_id"])
    assert unknown.value.code in {"unknown_seat", "invalid_seat_id", "unknown_program"}

    with pytest.raises(ProgramError) as cross:
        a.get_seat(prog_a, "seat-deadbeefdeadbeef")
    assert cross.value.code == "unknown_seat"

    other = a.programs.create_program(title="Other", objective="O", status="active")
    with pytest.raises(ProgramError) as mismatch:
        a.get_seat(other["program_id"], seat_a["seat_id"])
    assert mismatch.value.code == "unknown_seat"


def test_pre_f3a_task_without_seat_still_creates_attempt(tmp_path: Path) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    task = seats.programs.create_task(program_id, title="Legacy")
    assert task.get("seat_id") is None
    attempt = attempts.create_attempt(program_id, task["task_id"])
    assert attempt["seat_id"] is None
    assert attempt["status"] == "queued"


def test_program_and_seat_concurrency_helpers(tmp_path: Path) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    seat_a = seats.create_seat(
        program_id,
        role="researcher",
        title="A",
        mandate="Concurrency seat A mandate text.",
    )
    seat_b = seats.create_seat(
        program_id,
        role="researcher",
        title="B",
        mandate="Concurrency seat B mandate text.",
    )
    t1 = seats.create_assigned_task(program_id, seat_a["seat_id"], title="T1")
    t2 = seats.create_assigned_task(program_id, seat_b["seat_id"], title="T2")
    t3_seat = seats.create_seat(
        program_id,
        role="analyst",
        title="C",
        mandate="Concurrency seat C mandate text.",
    )
    t3 = seats.create_assigned_task(program_id, t3_seat["seat_id"], title="T3")

    a1 = attempts.create_attempt(program_id, t1["task"]["task_id"])
    a2 = attempts.create_attempt(program_id, t2["task"]["task_id"])
    assert attempts.count_active_attempts_for_program(program_id) == 2

                                              
    with pytest.raises(ProgramError) as prog_cap:
        attempts.create_attempt(program_id, t3["task"]["task_id"])
    assert prog_cap.value.code == "program_concurrency_exceeded"

                                                                               
    attempts.transition(a1["attempt_id"], "cancelled")
    assert attempts.count_active_attempts_for_program(program_id) == 1
    extra_b = seats.create_assigned_task(program_id, seat_b["seat_id"], title="T2b")
    with pytest.raises(ProgramError) as seat_cap:
        check_can_create_attempt(
            attempts, program_id, extra_b["task"]["task_id"], seat_id=seat_b["seat_id"]
        )
    assert seat_cap.value.code == "seat_active_attempt_exists"
    assert a2["seat_id"] == seat_b["seat_id"]


def test_program_events_append_and_list(tmp_path: Path) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    seat = seats.create_seat(
        program_id,
        role="researcher",
        title="E",
        mandate="Events mandate for program event log.",
    )
    bound = seats.create_assigned_task(program_id, seat["seat_id"], title="Evt task")
    attempt = attempts.create_attempt(program_id, bound["task"]["task_id"])

    events = ProgramEventStore(seats.programs)
    batch = events.list_events(program_id, cursor=0, limit=50)
    types = [row["event_type"] for row in batch["events"]]
    assert "seat_created" in types
    assert "task_assigned" in types
    assert "attempt_linked" in types
    assert all(row["program_id"] == program_id for row in batch["events"])
    assert batch["events"][0]["sequence"] == 1

    path = tmp_path / "ws" / "programs" / "events" / f"{program_id}.jsonl"
    assert path.is_file()
    assert attempt["seat_id"] == seat["seat_id"]


def test_restart_persistence_and_secrets_forbidden(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    first = SeatStore(root, workspace="ws")
    program = first.programs.create_program(
        title="P", objective="O", status="active", coordination_mode="operator_directed"
    )
    seat = first.create_seat(
        program["program_id"],
        role="researcher",
        title="Persist",
        mandate="Persistence mandate across restarts.",
    )
    first.create_assigned_task(program["program_id"], seat["seat_id"], title="T")

    second = SeatStore(root, workspace="ws")
    loaded = second.get_seat(program["program_id"], seat["seat_id"])
    assert loaded["title"] == "Persist"
    assert len(loaded["assigned_task_ids"]) == 1

    with pytest.raises(ProgramError) as secrets:
        second.create_seat(
            program["program_id"],
            role="researcher",
            title="No",
            mandate="Secrets must be refused on seat metadata.",
            metadata={"api_key": "sk-secret"},
        )
    assert secrets.value.code == "secrets_forbidden"


def test_duplicate_seat_assignment_move(tmp_path: Path) -> None:
    seats, attempts, program_id = _stores(tmp_path)
    s1 = seats.create_seat(
        program_id, role="researcher", title="S1", mandate="Seat one mandate text."
    )
    s2 = seats.create_seat(
        program_id, role="analyst", title="S2", mandate="Seat two mandate text."
    )
    task = seats.programs.create_task(program_id, title="Movable")
    seats.assign_task(program_id, task["task_id"], s1["seat_id"])
    moved = seats.assign_task(program_id, task["task_id"], s2["seat_id"])
    assert moved["task"]["seat_id"] == s2["seat_id"]
    assert task["task_id"] not in seats.get_seat(program_id, s1["seat_id"])["assigned_task_ids"]
    assert task["task_id"] in seats.get_seat(program_id, s2["seat_id"])["assigned_task_ids"]

                                        
    attempts.create_attempt(program_id, task["task_id"])
    with pytest.raises(ProgramError) as blocked:
        seats.assign_task(program_id, task["task_id"], s1["seat_id"])
    assert blocked.value.code == "task_has_active_attempt"
