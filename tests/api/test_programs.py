"""F1 — Research Program + Task API (workspace-scoped)."""

from __future__ import annotations

from pathlib import Path

from api.http import ROUTE_CATALOG
from api.programs import PROGRAM_ROUTE_CATALOG
from tests.api.test_local_api import _literature_config, _project, _server


def test_program_routes_are_catalogued() -> None:
    for route in PROGRAM_ROUTE_CATALOG:
        assert route in ROUTE_CATALOG


def test_program_task_api_crud(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())

        created = client.post(
            "/projects/lab-project/programs",
            json={
                "title": "Hybrid retrieval",
                "objective": "Improve recall with hybrid retrieval",
                "coordination_mode": "independent_exploration",
                "budgets": {"max_seats": 3, "max_rounds": 2},
            },
        )
        assert created.status_code == 200, created.text
        program = created.json()["program"]
        program_id = program["program_id"]
        assert program["status"] == "draft"
        assert program["budgets"]["max_seats"] == 3

        listed = client.get("/projects/lab-project/programs")
        assert listed.status_code == 200
        assert listed.json()["programs"][0]["program_id"] == program_id

        patched = client.patch(
            f"/projects/lab-project/programs/{program_id}",
            json={"status": "active", "title": "Hybrid retrieval v2"},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["program"]["status"] == "active"
        assert patched.json()["program"]["title"] == "Hybrid retrieval v2"

        task_resp = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks",
            json={"title": "Baseline metrics", "instructions": "Measure M on holdout", "priority": 2},
        )
        assert task_resp.status_code == 200, task_resp.text
        task_id = task_resp.json()["task"]["task_id"]

        tasks = client.get(f"/projects/lab-project/programs/{program_id}/tasks")
        assert tasks.status_code == 200
        assert tasks.json()["tasks"][0]["task_id"] == task_id

        got_task = client.get(f"/projects/lab-project/programs/{program_id}/tasks/{task_id}")
        assert got_task.status_code == 200
        assert got_task.json()["task"]["title"] == "Baseline metrics"

        task_patch = client.patch(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_id}",
            json={"status": "ready"},
        )
        assert task_patch.status_code == 200
        assert task_patch.json()["task"]["status"] == "ready"

        archived = client.delete(f"/projects/lab-project/programs/{program_id}")
        assert archived.status_code == 200
        assert archived.json()["program"]["status"] == "archived"
    finally:
        server.stop()
        client.close()


def test_cross_workspace_program_rejection(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, name="alpha", config=_literature_config())
        _project(client, name="beta", config=_literature_config())

        created = client.post(
            "/projects/alpha/programs",
            json={"title": "Alpha only", "objective": "Stay in alpha"},
        )
        assert created.status_code == 200
        program_id = created.json()["program"]["program_id"]

        missing = client.get(f"/projects/beta/programs/{program_id}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "unknown_program"

        task_missing = client.post(
            f"/projects/beta/programs/{program_id}/tasks",
            json={"title": "Should fail"},
        )
        assert task_missing.status_code == 404
        assert task_missing.json()["error"]["code"] == "unknown_program"
    finally:
        server.stop()
        client.close()


def test_invalid_program_payloads_and_transitions(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())

        missing_fields = client.post("/projects/lab-project/programs", json={"title": "Only title"})
        assert missing_fields.status_code == 400

        bad_mode = client.post(
            "/projects/lab-project/programs",
            json={"title": "T", "objective": "O", "coordination_mode": "nope"},
        )
        assert bad_mode.status_code == 400
        assert bad_mode.json()["error"]["code"] == "invalid_coordination_mode"

        created = client.post(
            "/projects/lab-project/programs",
            json={"title": "T", "objective": "O"},
        )
        program_id = created.json()["program"]["program_id"]
        client.patch(f"/projects/lab-project/programs/{program_id}", json={"status": "active"})
        illegal = client.patch(
            f"/projects/lab-project/programs/{program_id}",
            json={"status": "draft"},
        )
        assert illegal.status_code == 409
        assert illegal.json()["error"]["code"] == "invalid_status_transition"

        bad_id = client.get("/projects/lab-project/programs/not-valid")
        assert bad_id.status_code == 400
        assert bad_id.json()["error"]["code"] == "invalid_program_id"

        unknown = client.get("/projects/lab-project/programs/prog-deadbeefdeadbeef")
        assert unknown.status_code == 404
    finally:
        server.stop()
        client.close()


def test_programs_do_not_break_conversations_or_require_program(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())

        conversation = client.post("/projects/lab-project/conversations", json={"title": "Ordinary chat"})
        assert conversation.status_code == 200
        conversation_id = conversation.json()["conversation"]["conversation_id"]

                                                                       
        posted = client.post(
            f"/projects/lab-project/conversations/{conversation_id}/messages",
            json={"text": "Just thinking", "start_run": False},
        )
        assert posted.status_code == 200
        assert posted.json()["run"] is None

        program = client.post(
            "/projects/lab-project/programs",
            json={"title": "Optional program", "objective": "Does not own the chat"},
        )
        assert program.status_code == 200

        still = client.get(f"/projects/lab-project/conversations/{conversation_id}")
        assert still.status_code == 200
        assert still.json()["conversation"]["conversation_id"] == conversation_id
        assert len(still.json()["conversation"]["messages"]) >= 1

                                                                           
        program_id = program.json()["program"]["program_id"]
        reloaded = client.get(f"/projects/lab-project/programs/{program_id}")
        assert reloaded.status_code == 200
        assert reloaded.json()["program"]["title"] == "Optional program"
    finally:
        server.stop()
        client.close()


def test_unknown_project_programs_404(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        missing = client.get("/projects/missing-project/programs")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "unknown_project"
    finally:
        server.stop()
        client.close()
