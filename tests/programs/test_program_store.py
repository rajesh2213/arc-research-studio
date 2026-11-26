"""F1 — Research Program + Task persistence store."""

from __future__ import annotations

from pathlib import Path

import pytest

from conversations.store import ConversationStore
from programs.store import ProgramError, ProgramStore


def test_program_task_crud_and_relationship(tmp_path: Path) -> None:
    store = ProgramStore(tmp_path)
    program = store.create_program(
        title="Hybrid retrieval",
        objective="Determine whether hybrid retrieval improves recall",
        coordination_mode="independent_exploration",
        budgets={"max_seats": 4, "spend_usd": 25.0},
    )
    assert program["program_id"].startswith("prog-")
    assert program["status"] == "draft"
    assert program["budgets"]["max_seats"] == 4
    assert program["tasks"] == []

    task = store.create_task(
        program["program_id"],
        title="Reproduce baseline",
        instructions="Run held-out split",
        priority=1,
    )
    assert task["task_id"].startswith("task-")
    assert task["program_id"] == program["program_id"]
    assert task["status"] == "pending"

    listed = store.list_programs()
    assert len(listed) == 1
    assert listed[0]["task_count"] == 1

    fetched = store.get_program(program["program_id"])
    assert len(fetched["tasks"]) == 1
    assert fetched["tasks"][0]["task_id"] == task["task_id"]

    tasks = store.list_tasks(program["program_id"])
    assert [row["task_id"] for row in tasks] == [task["task_id"]]


def test_restart_persistence(tmp_path: Path) -> None:
    first = ProgramStore(tmp_path)
    program = first.create_program(title="A", objective="Objective A")
    task = first.create_task(program["program_id"], title="T1")

    second = ProgramStore(tmp_path)
    loaded = second.get_program(program["program_id"])
    assert loaded["title"] == "A"
    assert loaded["tasks"][0]["task_id"] == task["task_id"]


def test_workspace_isolation(tmp_path: Path) -> None:
    a = ProgramStore(tmp_path / "ws-a")
    b = ProgramStore(tmp_path / "ws-b")
    prog_a = a.create_program(title="Only A", objective="A objective")
    a.create_task(prog_a["program_id"], title="A task")

    assert b.list_programs() == []
    with pytest.raises(ProgramError) as exc:
        b.get_program(prog_a["program_id"])
    assert exc.value.code == "unknown_program"


def test_status_transitions_and_archive(tmp_path: Path) -> None:
    store = ProgramStore(tmp_path)
    program = store.create_program(title="P", objective="O")
    store.update_program(program["program_id"], {"status": "active"})
    with pytest.raises(ProgramError) as exc:
        store.update_program(program["program_id"], {"status": "draft"})
    assert exc.value.code == "invalid_status_transition"

    task = store.create_task(program["program_id"], title="T")
    store.update_task(program["program_id"], task["task_id"], {"status": "ready"})
    store.update_task(program["program_id"], task["task_id"], {"status": "in_progress"})
    store.update_task(program["program_id"], task["task_id"], {"status": "completed"})

    archived = store.delete_program(program["program_id"])
    assert archived["status"] == "archived"
    assert store.list_programs() == []
    assert store.list_programs(include_archived=True)[0]["status"] == "archived"

    purged = store.delete_program(program["program_id"], purge=True)
    assert purged["purged"] is True
    with pytest.raises(ProgramError):
        store.get_program(program["program_id"])


def test_invalid_ids_and_payloads(tmp_path: Path) -> None:
    store = ProgramStore(tmp_path)
    with pytest.raises(ProgramError) as exc:
        store.create_program(title="  ", objective="ok")
    assert exc.value.code == "invalid_request"

    with pytest.raises(ProgramError) as bad_mode:
        store.create_program(title="T", objective="O", coordination_mode="telepathy")
    assert bad_mode.value.code == "invalid_coordination_mode"

    with pytest.raises(ProgramError) as bad_id:
        store.get_program("not-a-program")
    assert bad_id.value.code == "invalid_program_id"

    program = store.create_program(title="T", objective="O")
    with pytest.raises(ProgramError) as missing_task:
        store.get_task(program["program_id"], "task-deadbeefdeadbeef")
    assert missing_task.value.code == "unknown_task"


def test_does_not_disturb_conversations(tmp_path: Path) -> None:
    conversations = ConversationStore(tmp_path)
    thread = conversations.create(title="Keep me")
    conversations.append_message(thread["conversation_id"], role="user", text="hello")

    programs = ProgramStore(tmp_path)
    programs.create_program(title="P", objective="O")
    programs.delete_program(programs.list_programs()[0]["program_id"], purge=False)

    still = conversations.get(thread["conversation_id"])
    assert still["title"] == "Keep me"
    assert len(still["messages"]) == 1
    assert (tmp_path / "conversations" / f"{thread['conversation_id']}.json").is_file()
