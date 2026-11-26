"""F2 — Attempt domain + persistence store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from programs.attempts import (
    ATTEMPT_STATUSES,
    DEFAULT_MAX_ATTEMPTS_PER_TASK,
    HARD_CEILING_MAX_ATTEMPTS,
    AttemptStore,
    map_run_observation_to_attempt_status,
    validate_attempt_transition,
)
from programs.store import ProgramError, ProgramStore


def _seed(tmp_path: Path, *, workspace: str = "ws") -> tuple[AttemptStore, str, str]:
    root = tmp_path / workspace
    programs = ProgramStore(root)
    attempts = AttemptStore(programs, workspace=workspace)
    program = programs.create_program(title="P", objective="O")
    task = programs.create_task(program["program_id"], title="T1")
    return attempts, program["program_id"], task["task_id"]


def test_create_attempt_schema_and_ids(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    attempt = store.create_attempt(program_id, task_id)

    assert attempt["kind"] == "research_attempt"
    assert attempt["schema_version"] == 1
    assert attempt["attempt_id"].startswith("att-")
    assert attempt["attempt_id"] != program_id
    assert attempt["attempt_id"] != task_id
    assert attempt["program_id"] == program_id
    assert attempt["task_id"] == task_id
    assert attempt["workspace"] == "ws"
    assert attempt["status"] == "queued"
    assert attempt["execution_kind"] == "research_run"
    assert attempt["placement"] == "local"
    assert attempt["runtime_execution_id"] is None
    assert attempt["run_id"] is None
    assert attempt["lab_session_id"] is None
    assert attempt["retry_of"] is None
    assert attempt["attempt_number"] == 1
    assert attempt["error"] is None
    assert attempt["output_refs"] == []
    assert attempt["started_at"] is None
    assert attempt["finished_at"] is None

    path = tmp_path / "ws" / "programs" / "attempts" / f"{attempt['attempt_id']}.json"
    assert path.is_file()
    on_disk = json.loads(path.read_text(encoding="utf-8"))
    assert on_disk["attempt_id"] == attempt["attempt_id"]

    task = store.programs.get_task(program_id, task_id)
    assert task["attempt_ids"] == [attempt["attempt_id"]]


def test_valid_and_invalid_transitions(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    attempt = store.create_attempt(program_id, task_id)
    aid = attempt["attempt_id"]

    # Identity is idempotent.
    same = store.transition(aid, "queued", program_id=program_id, task_id=task_id)
    assert same["status"] == "queued"

    starting = store.transition(aid, "starting", program_id=program_id, task_id=task_id)
    assert starting["status"] == "starting"
    assert starting["started_at"] is not None

    running = store.transition(aid, "running", program_id=program_id, task_id=task_id)
    assert running["status"] == "running"

    completed = store.transition(aid, "completed", program_id=program_id, task_id=task_id)
    assert completed["status"] == "completed"
    assert completed["finished_at"] is not None

    with pytest.raises(ProgramError) as exc:
        store.transition(aid, "running", program_id=program_id, task_id=task_id)
    assert exc.value.code == "invalid_status_transition"

    with pytest.raises(ProgramError) as bad:
        validate_attempt_transition("queued", "completed")
    assert bad.value.code == "invalid_status_transition"

                                     
    with pytest.raises(ProgramError):
        validate_attempt_transition("running", "queued")
    with pytest.raises(ProgramError):
        validate_attempt_transition("failed", "running")


def test_multiple_attempts_per_task_and_retry_history(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    first = store.create_attempt(program_id, task_id)
    store.transition(first["attempt_id"], "starting")
    store.transition(first["attempt_id"], "running")
    store.transition(
        first["attempt_id"],
        "failed",
        error={"code": "failed", "message": "boom", "runtime_lifecycle": "failed"},
    )

                                                            
    prior = store.get_attempt(first["attempt_id"])
    assert prior["status"] == "failed"
    assert prior["attempt_number"] == 1

    second = store.retry(program_id, task_id, first["attempt_id"])
    assert second["attempt_id"] != first["attempt_id"]
    assert second["retry_of"] == first["attempt_id"]
    assert second["attempt_number"] == 2
    assert second["status"] == "queued"
    assert second["run_id"] is None

    listed = store.list_attempts(program_id, task_id)
    assert [row["attempt_id"] for row in listed] == [
        first["attempt_id"],
        second["attempt_id"],
    ]
    assert store.programs.list_task_attempt_ids(program_id, task_id) == [
        first["attempt_id"],
        second["attempt_id"],
    ]

                                                                     
    assert store.get_attempt(first["attempt_id"])["status"] == "failed"


def test_retry_requires_terminal_and_blocks_active(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    first = store.create_attempt(program_id, task_id)

    with pytest.raises(ProgramError) as active:
        store.create_attempt(program_id, task_id)
    assert active.value.code == "active_attempt_exists"

    with pytest.raises(ProgramError) as not_terminal:
        store.retry(program_id, task_id, first["attempt_id"])
    assert not_terminal.value.code == "retry_not_terminal"

    store.transition(first["attempt_id"], "cancelled")
    second = store.retry(program_id, task_id, first["attempt_id"])
    assert second["retry_of"] == first["attempt_id"]


def test_attempt_cap_default_and_hard_ceiling(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    prior = None
    for index in range(DEFAULT_MAX_ATTEMPTS_PER_TASK):
        if prior is None:
            attempt = store.create_attempt(program_id, task_id)
        else:
            attempt = store.retry(program_id, task_id, prior)
        store.transition(attempt["attempt_id"], "failed", error={"code": "x", "message": "y"})
        prior = attempt["attempt_id"]

    with pytest.raises(ProgramError) as capped:
        store.retry(program_id, task_id, prior)
    assert capped.value.code == "attempt_cap_exceeded"

                                                    
    store2, program_id2, task_id2 = _seed(tmp_path / "cap", workspace="cap")
    prior2 = None
    for _ in range(HARD_CEILING_MAX_ATTEMPTS):
        if prior2 is None:
            attempt = store2.create_attempt(
                program_id2, task_id2, max_attempts=HARD_CEILING_MAX_ATTEMPTS
            )
        else:
            attempt = store2.retry(
                program_id2,
                task_id2,
                prior2,
                max_attempts=HARD_CEILING_MAX_ATTEMPTS,
            )
        store2.transition(
            attempt["attempt_id"], "failed", error={"code": "x", "message": "y"}
        )
        prior2 = attempt["attempt_id"]
    with pytest.raises(ProgramError) as hard:
        store2.retry(
            program_id2,
            task_id2,
            prior2,
            max_attempts=99,
        )
    assert hard.value.code == "attempt_cap_exceeded"


def test_workspace_isolation(tmp_path: Path) -> None:
    a, prog_a, task_a = _seed(tmp_path, workspace="ws-a")
    b, prog_b, task_b = _seed(tmp_path, workspace="ws-b")
    attempt_a = a.create_attempt(prog_a, task_a)

    assert b.list_attempts(prog_b, task_b) == []
    with pytest.raises(ProgramError) as exc:
        b.get_attempt(attempt_a["attempt_id"])
    assert exc.value.code == "unknown_attempt"

                                              
    with pytest.raises(ProgramError):
        a.get_attempt(attempt_a["attempt_id"], program_id=prog_a, task_id="task-deadbeefdeadbeef")


def test_restart_persistence(tmp_path: Path) -> None:
    root = tmp_path / "ws"
    first = AttemptStore(root, workspace="ws")
    program = first.programs.create_program(title="P", objective="O")
    task = first.programs.create_task(program["program_id"], title="T")
    attempt = first.create_attempt(program["program_id"], task["task_id"])
    first.transition(attempt["attempt_id"], "starting")
    first.bind_run(attempt["attempt_id"], "run-abcdef0123456789")
    first.transition(attempt["attempt_id"], "running")

    second = AttemptStore(root, workspace="ws")
    loaded = second.get_attempt(attempt["attempt_id"])
    assert loaded["status"] == "running"
    assert loaded["run_id"] == "run-abcdef0123456789"
    assert loaded["runtime_execution_id"] == "run-abcdef0123456789"
    assert loaded["attempt_id"].startswith("att-")
    assert loaded["run_id"] != loaded["attempt_id"]
    assert second.programs.list_task_attempt_ids(program["program_id"], task["task_id"]) == [
        attempt["attempt_id"]
    ]


def test_bind_run_and_honest_run_mapping(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    attempt = store.create_attempt(program_id, task_id)
    aid = attempt["attempt_id"]

    store.transition(aid, "starting")
    bound = store.bind_run(aid, "run-1111222233334444")
    assert bound["run_id"] == "run-1111222233334444"
    assert bound["runtime_execution_id"] == "run-1111222233334444"
    assert bound["status"] == "starting"                     

    with pytest.raises(ProgramError) as same_id:
        store.bind_run(aid, aid)  # type: ignore[arg-type]
    assert same_id.value.code == "invalid_run_id"

                      
    assert map_run_observation_to_attempt_status(run_state="prepared") == "starting"
    assert map_run_observation_to_attempt_status(run_lifecycle="running") == "running"
    assert map_run_observation_to_attempt_status(run_lifecycle="paused") == "running"
    assert map_run_observation_to_attempt_status(run_lifecycle="completed") == "completed"
    assert map_run_observation_to_attempt_status(run_lifecycle="failed") == "failed"
    assert map_run_observation_to_attempt_status(run_lifecycle="rejected") == "failed"
    assert (
        map_run_observation_to_attempt_status(
            run_lifecycle="limited", stop_reason="token_budget"
        )
        == "failed"
    )
    assert (
        map_run_observation_to_attempt_status(
            run_lifecycle="limited", stop_reason="cancelled"
        )
        == "cancelled"
    )
    assert map_run_observation_to_attempt_status(run_lifecycle="interrupted") == "interrupted"
    assert (
        map_run_observation_to_attempt_status(run_state="cancellation_requested")
        == "cancel_requested"
    )

    reconciled = store.reconcile_from_run(
        aid, run_lifecycle="limited", stop_reason="token_budget"
    )
    assert reconciled["status"] == "failed"
    assert reconciled["error"]["code"] == "limited"
    assert reconciled["error"]["stop_reason"] == "token_budget"
    assert reconciled["status"] != "completed"


def test_cancel_path_and_interrupt(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    attempt = store.create_attempt(program_id, task_id)
    aid = attempt["attempt_id"]
    store.transition(aid, "starting")
    store.transition(aid, "running")
    store.transition(aid, "cancel_requested")
    cancelled = store.reconcile_from_run(
        aid, run_lifecycle="limited", stop_reason="cancelled", run_state="cancelled"
    )
    assert cancelled["status"] == "cancelled"

    store2, program_id2, task_id2 = _seed(tmp_path / "int", workspace="int")
    a2 = store2.create_attempt(program_id2, task_id2)
    store2.transition(a2["attempt_id"], "starting")
    store2.transition(a2["attempt_id"], "running")
    interrupted = store2.reconcile_from_run(
        a2["attempt_id"], run_lifecycle="interrupted"
    )
    assert interrupted["status"] == "interrupted"
    assert interrupted["finished_at"] is not None


def test_lab_session_rejected_and_secrets_forbidden(tmp_path: Path) -> None:
    store, program_id, task_id = _seed(tmp_path)
    with pytest.raises(ProgramError) as lab:
        store.create_attempt(program_id, task_id, execution_kind="lab_session")
    assert lab.value.code == "unsupported_execution_kind"

    with pytest.raises(ProgramError) as secrets:
        store.create_attempt(
            program_id,
            task_id,
            metadata={"api_key": "sk-secret", "note": "nope"},
        )
    assert secrets.value.code == "secrets_forbidden"


def test_all_statuses_recognised() -> None:
    expected = {
        "queued",
        "starting",
        "running",
        "cancel_requested",
        "completed",
        "failed",
        "cancelled",
        "interrupted",
    }
    assert ATTEMPT_STATUSES == expected
