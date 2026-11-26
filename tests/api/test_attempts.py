"""F2 — Attempt API + Program→Task→Attempt→Run integration (real RunManager)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from api.http import ROUTE_CATALOG
from api.attempts import ATTEMPT_ROUTE_CATALOG
from tests.agents.test_research_graph import _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server


def test_attempt_routes_are_catalogued() -> None:
    for route in ATTEMPT_ROUTE_CATALOG:
        assert route in ROUTE_CATALOG


def _seed_program_task(client: Any) -> tuple[str, str]:
    created = client.post(
        "/projects/lab-project/programs",
        json={
            "title": "Attempt program",
            "objective": "Exercise F2 attempts",
            "status": "active",
        },
    )
    assert created.status_code == 200, created.text
    program_id = created.json()["program"]["program_id"]
    task = client.post(
        f"/projects/lab-project/programs/{program_id}/tasks",
        json={
            "title": "Run comparison",
            "description": _QUESTION,
            "instructions": _QUESTION,
            "status": "ready",
        },
    )
    assert task.status_code == 200, task.text
    return program_id, task.json()["task"]["task_id"]


def _base(program_id: str, task_id: str) -> str:
    return f"/projects/lab-project/programs/{program_id}/tasks/{task_id}/attempts"


def _issue_and_start(client: Any, base: str, attempt_id: str) -> dict[str, Any]:
    """E2: issue Attempt-scoped grant then start."""
    grant = client.post(
        f"{base}/{attempt_id}/grants",
        json={"idempotency_key": f"grant-{attempt_id}"},
    )
    assert grant.status_code == 200, grant.text
    grant_id = grant.json()["grant_id"]
    started = client.post(
        f"{base}/{attempt_id}/start",
        json={"grant_id": grant_id, "idempotency_key": f"start-{attempt_id}"},
    )
    assert started.status_code == 200, started.text
    return started.json()["attempt"]


def test_create_start_reconcile_outputs_real_run(tmp_path: Path) -> None:
    """Create Program → Task → grant → start Attempt → real Run."""
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id, task_id = _seed_program_task(client)
        base = _base(program_id, task_id)

        refused = client.post(base, json={"execution_kind": "research_run", "start": True})
        assert refused.status_code == 403, refused.text

        created = client.post(base, json={"execution_kind": "research_run", "start": False})
        assert created.status_code == 200, created.text
        attempt_id = created.json()["attempt"]["attempt_id"]
        attempt = _issue_and_start(client, base, attempt_id)
        assert attempt["attempt_id"].startswith("att-")
        assert attempt["run_id"] is not None
        assert attempt["run_id"].startswith("run-")
        assert attempt["attempt_id"] != attempt["run_id"]
                                                             
        assert attempt["status"] in {"starting", "running", "completed", "failed"}
        run_id = attempt["run_id"]

                                                                                 
        run_get = client.get(f"/projects/lab-project/runs/{run_id}")
        assert run_get.status_code == 200, run_get.text

                                                                      
        deadline = time.time() + 60
        terminal = None
        while time.time() < deadline:
            got = client.get(f"{base}/{attempt['attempt_id']}")
            assert got.status_code == 200, got.text
            terminal = got.json()["attempt"]
            if terminal["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                break
            time.sleep(0.05)
        assert terminal is not None
        assert terminal["status"] == "completed"
        assert terminal["run_id"] == run_id

        events = client.get(f"{base}/{attempt['attempt_id']}/events")
        assert events.status_code == 200, events.text
        body = events.json()
        assert body["run_id"] == run_id
        assert isinstance(body["events"], list)
        assert len(body["events"]) >= 1

        outputs = client.get(f"{base}/{attempt['attempt_id']}/outputs")
        assert outputs.status_code == 200, outputs.text
        refs = outputs.json()["output_refs"]
        assert any(ref.get("kind") == "run_report" and ref.get("run_id") == run_id for ref in refs)

        listed = client.get(base)
        assert listed.status_code == 200
        assert listed.json()["attempts"][0]["attempt_id"] == attempt["attempt_id"]
    finally:
        server.stop()
        client.close()


def test_cancel_active_attempt_cooperative(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id, task_id = _seed_program_task(client)
        base = _base(program_id, task_id)

        queued = client.post(base, json={"start": False})
        assert queued.status_code == 200
        attempt_id = queued.json()["attempt"]["attempt_id"]
        assert queued.json()["attempt"]["status"] == "queued"

        cancelled = client.post(f"{base}/{attempt_id}/cancel")
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["attempt"]["status"] == "cancelled"
        assert cancelled.json()["attempt"]["run_id"] is None
    finally:
        server.stop()
        client.close()


def test_cancel_running_attempt(tmp_path: Path) -> None:
    """Hold planner so Attempt stays non-terminal; cooperative cancel → cancelled."""
    from providers.base import Usage
    from providers.scripted import ScriptedResponse
    from tests.agents.test_research_graph import _PLAN
    import threading

    from api.application import LocalApplication
    from api.http import LocalServer
    from tests.runtime.test_runtime_composition import _Literature, _config
    from tools.executor import ToolDependencies
    import httpx

    started = threading.Event()
    release = threading.Event()

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        started.set()
        release.wait(30)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    application = LocalApplication(
        tmp_path / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        scripts={("lab", "local-7b"): [hold]},
    )
    server = LocalServer(application)
    server.serve_in_thread()
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )
    try:
        _project(client, config=_literature_config())
        program_id, task_id = _seed_program_task(client)
        base = _base(program_id, task_id)

        created = client.post(base, json={"start": False})
        assert created.status_code == 200, created.text
        attempt = _issue_and_start(client, base, created.json()["attempt"]["attempt_id"])
        assert attempt["run_id"]
        assert started.wait(10)

        cancelled = client.post(f"{base}/{attempt['attempt_id']}/cancel")
        assert cancelled.status_code == 200, cancelled.text
        status = cancelled.json()["attempt"]["status"]
        assert status in {"cancel_requested", "cancelled"}

        release.set()
        deadline = time.time() + 30
        final = None
        while time.time() < deadline:
            got = client.get(f"{base}/{attempt['attempt_id']}")
            final = got.json()["attempt"]
            if final["status"] in {"cancelled", "failed", "completed", "interrupted"}:
                break
            time.sleep(0.05)
        assert final is not None
        # Honest terminal — cancel race may complete, but never invent success falsely
        assert final["status"] in {"cancelled", "failed", "completed", "interrupted"}
        if final["status"] == "completed":
            run = client.get(f"/projects/lab-project/runs/{final['run_id']}")
            assert run.json()["lifecycle"] == "completed"
    finally:
        release.set()
        server.stop()
        client.close()


def test_retry_creates_new_attempt_prior_intact(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id, task_id = _seed_program_task(client)
        base = _base(program_id, task_id)

        queued = client.post(base, json={"start": False})
        assert queued.status_code == 200, queued.text
        prior = _issue_and_start(client, base, queued.json()["attempt"]["attempt_id"])
        deadline = time.time() + 60
        while time.time() < deadline:
            got = client.get(f"{base}/{prior['attempt_id']}")
            prior = got.json()["attempt"]
            if prior["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                break
            time.sleep(0.05)
        assert prior["status"] == "completed"
        prior_run = prior["run_id"]
                                                                                   
        server.application._manager("lab-project").wait(prior_run, timeout=60)

        retry = client.post(f"{base}/{prior['attempt_id']}/retry", json={"start": False})
        assert retry.status_code == 200, retry.text
        nxt_queued = retry.json()["attempt"]
        assert nxt_queued["attempt_id"] != prior["attempt_id"]
        assert nxt_queued["retry_of"] == prior["attempt_id"]
        nxt = _issue_and_start(client, base, nxt_queued["attempt_id"])
        assert nxt["attempt_number"] == 2
        assert nxt["run_id"] != prior_run
        assert nxt["attempt_id"].startswith("att-")
        assert nxt["run_id"].startswith("run-")

        prior_again = client.get(f"{base}/{prior['attempt_id']}")
        assert prior_again.json()["attempt"]["status"] == "completed"
        assert prior_again.json()["attempt"]["run_id"] == prior_run

        listed = client.get(base)
        ids = [item["attempt_id"] for item in listed.json()["attempts"]]
        assert prior["attempt_id"] in ids and nxt["attempt_id"] in ids
    finally:
        server.stop()
        client.close()


def test_duplicate_active_and_lab_fail_closed(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id, task_id = _seed_program_task(client)
        base = _base(program_id, task_id)

        first = client.post(base, json={"start": False})
        assert first.status_code == 200
        active_id = first.json()["attempt"]["attempt_id"]

        dup = client.post(base, json={"start": False})
        assert dup.status_code == 409
        assert dup.json()["error"]["code"] == "active_attempt_exists"

        lab = client.post(base, json={"execution_kind": "lab_session"})
                                                            
        client.post(f"{base}/{active_id}/cancel")
        lab = client.post(base, json={"execution_kind": "lab_session"})
        assert lab.status_code == 501
        assert lab.json()["error"]["code"] == "unsupported_execution_kind"
    finally:
        server.stop()
        client.close()


def test_cross_workspace_attempt_isolation(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, name="alpha", config=_literature_config())
        _project(client, name="beta", config=_literature_config())

        prog = client.post(
            "/projects/alpha/programs",
            json={"title": "A", "objective": "alpha only", "status": "active"},
        )
        program_id = prog.json()["program"]["program_id"]
        task = client.post(
            f"/projects/alpha/programs/{program_id}/tasks",
            json={"title": "T", "instructions": _QUESTION},
        )
        task_id = task.json()["task"]["task_id"]
        created = client.post(
            f"/projects/alpha/programs/{program_id}/tasks/{task_id}/attempts",
            json={"start": False},
        )
        attempt_id = created.json()["attempt"]["attempt_id"]

        missing = client.get(
            f"/projects/beta/programs/{program_id}/tasks/{task_id}/attempts/{attempt_id}"
        )
        assert missing.status_code == 404
    finally:
        server.stop()
        client.close()


def test_chat_run_unaffected_without_attempt(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        run = client.post(
            "/projects/lab-project/runs",
            json={"problem": {"question": _QUESTION}},
        )
        assert run.status_code == 200, run.text
        assert run.json()["run_id"].startswith("run-")
        assert "attempt_id" not in run.json()
    finally:
        server.stop()
        client.close()
