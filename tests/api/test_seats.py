"""F3a — Seat API, program events, and multi-seat integration (exact counts)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import httpx

from api.application import LocalApplication
from api.http import ROUTE_CATALOG, LocalServer
from api.seats import SEAT_ROUTE_CATALOG
from providers.base import Usage
from providers.scripted import ScriptedResponse
from tests.agents.test_research_graph import _PLAN, _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server
from tests.runtime.test_runtime_composition import _Literature
from tools.executor import ToolDependencies


def test_seat_routes_are_catalogued() -> None:
    for route in SEAT_ROUTE_CATALOG:
        assert route in ROUTE_CATALOG
                                                              
    assert len(SEAT_ROUTE_CATALOG) == 16


def _parallel_config(*, max_concurrent_runs: int = 2) -> dict[str, Any]:
    config = _literature_config()
    config["budgets"]["max_concurrent_runs"] = max_concurrent_runs
    return config


def _seed_program(client: Any, *, max_concurrent_attempts: int = 2, max_seats: int = 4) -> str:
    created = client.post(
        "/projects/lab-project/programs",
        json={
            "title": "Seat program",
            "objective": _QUESTION,
            "status": "active",
            "coordination_mode": "independent_exploration",
            "budgets": {
                "max_seats": max_seats,
                "max_concurrent_attempts": max_concurrent_attempts,
            },
        },
    )
    assert created.status_code == 200, created.text
    return created.json()["program"]["program_id"]


def _seats_base(program_id: str) -> str:
    return f"/projects/lab-project/programs/{program_id}/seats"


def _create_seat(client: Any, program_id: str, *, title: str = "Explorer A") -> dict[str, Any]:
    resp = client.post(
        _seats_base(program_id),
        json={
            "role": "researcher",
            "title": title,
            "mandate": "Independently investigate the program objective without peer context.",
            "status": "active",
        },
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["seat"]


def _issue_grant(client: Any, program_id: str, task_id: str, attempt_id: str) -> str:
    resp = client.post(
        f"/projects/lab-project/programs/{program_id}/tasks/{task_id}"
        f"/attempts/{attempt_id}/grants",
        json={"idempotency_key": f"seat-grant-{attempt_id}"},
    )
    assert resp.status_code == 200, resp.text
    return str(resp.json()["grant_id"])


def _prepare_and_start_seat(
    client: Any,
    program_id: str,
    seat_id: str,
    task_id: str,
) -> httpx.Response:
    """E2: prepare Attempt → issue grant → start with grant_id."""
    base = _seats_base(program_id)
    prepared = client.post(f"{base}/{seat_id}/start", json={"task_id": task_id})
    assert prepared.status_code == 200, prepared.text
    attempt = prepared.json()["attempt"]
    assert attempt["status"] == "queued"
    grant_id = _issue_grant(client, program_id, task_id, attempt["attempt_id"])
    return client.post(
        f"{base}/{seat_id}/start",
        json={"task_id": task_id, "grant_id": grant_id},
    )


def test_seat_crud_assign_list_and_events(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _seed_program(client)
        base = _seats_base(program_id)

        seat = _create_seat(client, program_id)
        assert seat["seat_id"].startswith("seat-")
        assert seat["status"] == "active"
        assert seat["model_policy"] == {"mode": "workspace_default"}
        assert seat["assigned_task_ids"] == []

        listed = client.get(base)
        assert listed.status_code == 200
        assert len(listed.json()["seats"]) == 1
        assert listed.json()["seats"][0]["seat_id"] == seat["seat_id"]
        assert listed.json()["seats"][0]["busy"] is False

        patched = client.patch(
            f"{base}/{seat['seat_id']}",
            json={"title": "Explorer A v2", "mandate": "Revised independent mandate text."},
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["seat"]["title"] == "Explorer A v2"

                                        
        bound = client.post(
            f"{base}/{seat['seat_id']}/tasks",
            json={
                "title": "Independent pass A",
                "instructions": _QUESTION,
                "status": "ready",
            },
        )
        assert bound.status_code == 200, bound.text
        task_id = bound.json()["task"]["task_id"]
        assert bound.json()["task"]["seat_id"] == seat["seat_id"]

        tasks = client.get(f"{base}/{seat['seat_id']}/tasks")
        assert tasks.status_code == 200
        assert len(tasks.json()["tasks"]) == 1
        assert tasks.json()["tasks"][0]["task_id"] == task_id

                                                
        seat_b = _create_seat(client, program_id, title="Explorer B")
        other = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks",
            json={"title": "Pass B", "instructions": _QUESTION, "status": "ready"},
        )
        assert other.status_code == 200
        other_id = other.json()["task"]["task_id"]
        assigned = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks/{other_id}/assign",
            json={"seat_id": seat_b["seat_id"]},
        )
        assert assigned.status_code == 200, assigned.text
        assert assigned.json()["task"]["seat_id"] == seat_b["seat_id"]
        assert assigned.json()["unchanged"] is False

        events = client.get(f"/projects/lab-project/programs/{program_id}/events")
        assert events.status_code == 200, events.text
        types = [row["event_type"] for row in events.json()["events"]]
                                                                               
        assert types.count("seat_created") == 2
        assert types.count("seat_updated") == 1
        assert types.count("task_assigned") == 2
        assert len(events.json()["events"]) == 5
        for row in events.json()["events"]:
            assert row["program_id"] == program_id
            assert row["event_id"].startswith("pevt-")
            assert isinstance(row["sequence"], int)

        seat_events = client.get(f"{base}/{seat['seat_id']}/events")
        assert seat_events.status_code == 200
        for row in seat_events.json()["events"]:
            assert row["seat_id"] == seat["seat_id"]

        deactivated = client.post(f"{base}/{seat_b['seat_id']}/deactivate", json={})
        assert deactivated.status_code == 200
        assert deactivated.json()["seat"]["status"] == "deactivated"

        archived = client.delete(f"{base}/{seat_b['seat_id']}")
        assert archived.status_code == 200
        assert archived.json()["seat"]["status"] == "archived"
    finally:
        server.stop()
        client.close()


def test_secrets_architect_and_cross_program_rejected(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, name="alpha", config=_literature_config())
        _project(client, name="beta", config=_literature_config())
        program_id = client.post(
            "/projects/alpha/programs",
            json={
                "title": "Alpha",
                "objective": _QUESTION,
                "status": "active",
                "budgets": {"max_seats": 2, "max_concurrent_attempts": 2},
            },
        ).json()["program"]["program_id"]

        architect = client.post(
            f"/projects/alpha/programs/{program_id}/seats",
            json={
                "role": "architect",
                "title": "No",
                "mandate": "Architect seats are F3b only and must refuse here.",
            },
        )
        assert architect.status_code == 400
        assert architect.json()["error"]["code"] == "role_reserved"

        secrets = client.post(
            f"/projects/alpha/programs/{program_id}/seats",
            json={
                "role": "researcher",
                "title": "Secret seat",
                "mandate": "Must not store secrets in seat metadata payloads.",
                "metadata": {"api_key": "sk-leak"},
            },
        )
        assert secrets.status_code == 400
        assert secrets.json()["error"]["code"] == "secrets_forbidden"

        seat = client.post(
            f"/projects/alpha/programs/{program_id}/seats",
            json={
                "role": "researcher",
                "title": "Alpha seat",
                "mandate": "Belong to alpha workspace only.",
            },
        ).json()["seat"]

        missing = client.get(f"/projects/beta/programs/{program_id}/seats/{seat['seat_id']}")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] in {"unknown_program", "unknown_seat"}
    finally:
        server.stop()
        client.close()


def test_seat_cap_exceeded_409(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _seed_program(client, max_seats=2)
        base = _seats_base(program_id)
        for index in range(2):
            seat = _create_seat(client, program_id, title=f"Seat {index}")
            assert seat["seat_id"].startswith("seat-")
        refused = client.post(
            base,
            json={
                "role": "researcher",
                "title": "Overflow",
                "mandate": "Should refuse when max_seats is reached.",
            },
        )
        assert refused.status_code == 409
        assert refused.json()["error"]["code"] == "seat_cap_exceeded"
    finally:
        server.stop()
        client.close()


def test_multi_seat_start_isolation_and_manifest(tmp_path: Path) -> None:
    """Two seats → assign → start; manifests isolate peers (exact)."""
    server, client = _server(tmp_path)
    try:
        _project(client, config=_parallel_config())
        program_id = _seed_program(client, max_concurrent_attempts=2)
        base = _seats_base(program_id)

        seats = []
        for index in range(2):
            seat = _create_seat(client, program_id, title=f"Explorer {index}")
            bound = client.post(
                f"{base}/{seat['seat_id']}/tasks",
                json={
                    "title": f"Pass {index}",
                    "instructions": _QUESTION,
                    "status": "ready",
                },
            )
            assert bound.status_code == 200, bound.text
            seats.append((seat, bound.json()["task"]["task_id"]))

        started = []
        for seat, task_id in seats:
            resp = _prepare_and_start_seat(
                client, program_id, seat["seat_id"], task_id
            )
            assert resp.status_code == 200, resp.text
            attempt = resp.json()["attempt"]
            assert attempt["seat_id"] == seat["seat_id"]
            assert attempt["task_id"] == task_id
            assert attempt["run_id"] is not None
            assert attempt["status"] in {"starting", "running", "completed", "failed"}
            manifest = (attempt.get("metadata") or {}).get("input_manifest") or {}
            assert manifest["isolated"]["peer_attempt_outputs"] is False
            assert manifest["isolated"]["peer_events"] is False
            assert manifest["isolated"]["seat_id"] == seat["seat_id"]
            assert manifest["isolated"]["task_id"] == task_id
            started.append(attempt)

        assert len(started) == 2
        assert started[0]["attempt_id"] != started[1]["attempt_id"]
        assert started[0]["run_id"] != started[1]["run_id"]

                                                          
        for attempt, (_seat, task_id) in zip(started, seats, strict=True):
            deadline = time.time() + 60
            while time.time() < deadline:
                got = client.get(
                    f"/projects/lab-project/programs/{program_id}/tasks/{task_id}"
                    f"/attempts/{attempt['attempt_id']}"
                )
                row = got.json()["attempt"]
                if row["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                    break
                time.sleep(0.05)
            server.application._manager("lab-project").wait(row["run_id"], timeout=60)

        events = client.get(f"/projects/lab-project/programs/{program_id}/events")
        types = [row["event_type"] for row in events.json()["events"]]
        assert types.count("attempt_linked") == 2
        assert "seat_created" in types and "task_assigned" in types
    finally:
        server.stop()
        client.close()


def test_capacity_409_when_run_manager_full(tmp_path: Path) -> None:
    """Default max_concurrent_runs=1 → second start returns capacity 409 (exact)."""
    started = threading.Event()
    release = threading.Event()

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        started.set()
        release.wait(30)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    application = LocalApplication(
        tmp_path / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(
            retrieval_facade=object(), graph_repository=object()
        ),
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
        program_id = _seed_program(client, max_concurrent_attempts=2)
        base = _seats_base(program_id)

        seat_a = _create_seat(client, program_id, title="A")
        seat_b = _create_seat(client, program_id, title="B")
        task_a = client.post(
            f"{base}/{seat_a['seat_id']}/tasks",
            json={"title": "A", "instructions": _QUESTION, "status": "ready"},
        ).json()["task"]["task_id"]
        task_b = client.post(
            f"{base}/{seat_b['seat_id']}/tasks",
            json={"title": "B", "instructions": _QUESTION, "status": "ready"},
        ).json()["task"]["task_id"]

        first = _prepare_and_start_seat(
            client, program_id, seat_a["seat_id"], task_a
        )
        assert first.status_code == 200, first.text
        assert started.wait(10)

        second = _prepare_and_start_seat(
            client, program_id, seat_b["seat_id"], task_b
        )
        assert second.status_code == 409, second.text
        assert second.json()["error"]["code"] == "capacity"

                                                                                   
        listed = client.get(f"{base}/{seat_b['seat_id']}/attempts")
        assert listed.status_code == 200
        statuses = [row["status"] for row in listed.json()["attempts"]]
        assert "queued" not in statuses
        assert "failed" in statuses
        assert len(statuses) == 1
    finally:
        release.set()
        server.stop()
        client.close()


def test_three_overlapping_seat_starts_fourth_capacity_409(tmp_path: Path) -> None:
    """API: three seats overlap under max_concurrent_runs=3; fourth → 409 capacity/failed."""
    from tests.runtime.test_runtime_composition import _answers

    started = [threading.Event() for _ in range(3)]
    releases = [threading.Event() for _ in range(3)]
    entered_at: list[float] = []
    gate = threading.Lock()
    counter = {"n": 0}

    def hold(_schema: Any, _value: Any) -> ScriptedResponse:
        with gate:
            counter["n"] += 1
            which = counter["n"] - 1
            entered_at.append(time.monotonic())
        started[which].set()
        releases[which].wait(30)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    application = LocalApplication(
        tmp_path / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(
            retrieval_facade=object(), graph_repository=object()
        ),
        scripts={("lab", "local-7b"): [hold, *_answers()[1:]]},
    )
    server = LocalServer(application)
    server.serve_in_thread()
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )
    try:
        _project(client, config=_parallel_config(max_concurrent_runs=3))
        program_id = _seed_program(client, max_concurrent_attempts=4, max_seats=4)
        base = _seats_base(program_id)

        seats_tasks: list[tuple[dict[str, Any], str]] = []
        for index in range(3):
            seat = _create_seat(client, program_id, title=f"Overlap {index}")
            task_id = client.post(
                f"{base}/{seat['seat_id']}/tasks",
                json={
                    "title": f"Pass {index}",
                    "instructions": _QUESTION,
                    "status": "ready",
                },
            ).json()["task"]["task_id"]
            seats_tasks.append((seat, task_id))

        run_ids: list[str] = []
        attempt_ids: list[str] = []
        for index, (seat, task_id) in enumerate(seats_tasks):
            resp = _prepare_and_start_seat(
                client, program_id, seat["seat_id"], task_id
            )
            assert resp.status_code == 200, resp.text
            attempt = resp.json()["attempt"]
            assert attempt["run_id"] is not None
            run_ids.append(attempt["run_id"])
            attempt_ids.append(attempt["attempt_id"])
            assert started[index].wait(15), f"seat {index} never entered hold"
            manifest = (attempt.get("metadata") or {}).get("input_manifest") or {}
            assert manifest["isolated"]["peer_attempt_outputs"] is False
            assert manifest["isolated"]["seat_id"] == seat["seat_id"]

        manager = server.application._manager("lab-project")
        assert manager.in_use == 3
        assert manager.capacity == 3
        assert len(set(run_ids)) == 3
        assert len(entered_at) == 3
        assert all(manager.worker_alive(rid) for rid in run_ids)

        seat4 = _create_seat(client, program_id, title="Overlap 3")
        task4 = client.post(
            f"{base}/{seat4['seat_id']}/tasks",
            json={"title": "Pass 3", "instructions": _QUESTION, "status": "ready"},
        ).json()["task"]["task_id"]
        fourth = _prepare_and_start_seat(
            client, program_id, seat4["seat_id"], task4
        )
        assert fourth.status_code == 409, fourth.text
        assert fourth.json()["error"]["code"] == "capacity"
        listed = client.get(f"{base}/{seat4['seat_id']}/attempts")
        statuses = [row["status"] for row in listed.json()["attempts"]]
        assert "queued" not in statuses
        assert "failed" in statuses
        assert manager.in_use == 3
    finally:
        for release in releases:
            release.set()
        server.stop()
        client.close()


def test_cancel_one_peer_continues_via_seat_api(tmp_path: Path) -> None:
    a_started = threading.Event()
    b_started = threading.Event()
    a_release = threading.Event()
    b_release = threading.Event()
    entered = {"n": 0}
    gate = threading.Lock()

    def both(_schema: Any, _value: Any) -> ScriptedResponse:
        with gate:
            entered["n"] += 1
            which = entered["n"]
        (a_started if which == 1 else b_started).set()
        (a_release if which == 1 else b_release).wait(30)
        return ScriptedResponse(_PLAN, usage=Usage("reported", 8, 4, 12))

    from tests.runtime.test_runtime_composition import _answers

    application = LocalApplication(
        tmp_path / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(
            retrieval_facade=object(), graph_repository=object()
        ),
        scripts={("lab", "local-7b"): [both, *_answers()[1:]]},
    )
    server = LocalServer(application)
    server.serve_in_thread()
    client = httpx.Client(
        base_url=f"http://127.0.0.1:{server.server_address[1]}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )
    try:
        _project(client, config=_parallel_config())
        program_id = _seed_program(client, max_concurrent_attempts=2)
        base = _seats_base(program_id)

        started_attempts = []
        for index in range(2):
            seat = _create_seat(client, program_id, title=f"Peer {index}")
            task_id = client.post(
                f"{base}/{seat['seat_id']}/tasks",
                json={"title": f"T{index}", "instructions": _QUESTION, "status": "ready"},
            ).json()["task"]["task_id"]
            resp = _prepare_and_start_seat(
                client, program_id, seat["seat_id"], task_id
            )
            assert resp.status_code == 200, resp.text
            attempt = resp.json()["attempt"]
            started_attempts.append((seat, task_id, attempt))
            assert (a_started if index == 0 else b_started).wait(15)

        seat_a, task_a, attempt_a = started_attempts[0]
        seat_b, task_b, attempt_b = started_attempts[1]

        cancelled = client.post(
            f"{base}/{seat_a['seat_id']}/attempts/{attempt_a['attempt_id']}/cancel"
        )
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["attempt"]["status"] in {"cancel_requested", "cancelled"}

        peer = client.get(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_b}"
            f"/attempts/{attempt_b['attempt_id']}"
        )
        assert peer.status_code == 200
        assert peer.json()["attempt"]["status"] in {"starting", "running"}
        assert peer.json()["attempt"]["status"] not in {"cancel_requested", "cancelled"}

        a_release.set()
        manager = server.application._manager("lab-project")
        manager.wait(attempt_a["run_id"], timeout=60)

                                                     
        mid_peer = client.get(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_b}"
            f"/attempts/{attempt_b['attempt_id']}"
        )
        assert mid_peer.json()["attempt"]["status"] in {"starting", "running"}

        b_release.set()
        manager.wait(attempt_b["run_id"], timeout=60)
        final_b = client.get(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_b}"
            f"/attempts/{attempt_b['attempt_id']}"
        ).json()["attempt"]
        assert final_b["status"] == "completed"
        assert final_b["run_id"] == attempt_b["run_id"]

        final_a = client.get(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_a}"
            f"/attempts/{attempt_a['attempt_id']}"
        ).json()["attempt"]
        assert final_a["status"] in {"cancelled", "failed", "interrupted"}
    finally:
        a_release.set()
        b_release.set()
        server.stop()
        client.close()


def test_retry_via_seat_preserves_history(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _seed_program(client, max_concurrent_attempts=2)
        base = _seats_base(program_id)
        seat = _create_seat(client, program_id)
        task_id = client.post(
            f"{base}/{seat['seat_id']}/tasks",
            json={"title": "Retry me", "instructions": _QUESTION, "status": "ready"},
        ).json()["task"]["task_id"]

        first = _prepare_and_start_seat(
            client, program_id, seat["seat_id"], task_id
        )
        assert first.status_code == 200, first.text
        prior = first.json()["attempt"]
        deadline = time.time() + 60
        while time.time() < deadline:
            got = client.get(f"{base}/{seat['seat_id']}/attempts")
            rows = got.json()["attempts"]
            prior = next(row for row in rows if row["attempt_id"] == prior["attempt_id"])
            if prior["status"] in {"completed", "failed", "cancelled", "interrupted"}:
                break
            time.sleep(0.05)
        assert prior["status"] == "completed"
        prior_run = prior["run_id"]
        server.application._manager("lab-project").wait(prior_run, timeout=60)

                                                                              
        retry = client.post(
            f"{base}/{seat['seat_id']}/attempts/{prior['attempt_id']}/retry",
            json={"start": False},
        )
        assert retry.status_code == 200, retry.text
        nxt = retry.json()["attempt"]
        assert nxt["attempt_id"] != prior["attempt_id"]
        assert nxt["retry_of"] == prior["attempt_id"]
        assert nxt["attempt_number"] == 2
        assert nxt["status"] == "queued"
        grant_id = _issue_grant(client, program_id, task_id, nxt["attempt_id"])
        started = client.post(
            f"{base}/{seat['seat_id']}/start",
            json={"task_id": task_id, "grant_id": grant_id},
        )
        assert started.status_code == 200, started.text
        nxt = started.json()["attempt"]
        assert nxt["run_id"] != prior_run
        assert nxt["seat_id"] == seat["seat_id"]

                                      
        history = client.get(f"{base}/{seat['seat_id']}/attempts")
        ids = [row["attempt_id"] for row in history.json()["attempts"]]
        assert len(ids) == 2
        assert prior["attempt_id"] in ids and nxt["attempt_id"] in ids
        prior_again = next(
            row for row in history.json()["attempts"] if row["attempt_id"] == prior["attempt_id"]
        )
        assert prior_again["status"] == "completed"
        assert prior_again["run_id"] == prior_run
    finally:
        server.stop()
        client.close()


def test_chat_run_unaffected_by_seats(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _seed_program(client)
        _create_seat(client, program_id)
        run = client.post(
            "/projects/lab-project/runs",
            json={"problem": {"question": _QUESTION}},
        )
        assert run.status_code == 200, run.text
        assert run.json()["run_id"].startswith("run-")
        assert "attempt_id" not in run.json()
        assert "seat_id" not in run.json()
    finally:
        server.stop()
        client.close()


def test_f2_attempt_routes_still_work_with_seats_mounted(tmp_path: Path) -> None:
    """Preserve F2 create/list without seats — catalog + path still functional."""
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _seed_program(client)
        task = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks",
            json={"title": "F2 task", "instructions": _QUESTION, "status": "ready"},
        )
        assert task.status_code == 200
        task_id = task.json()["task"]["task_id"]
        created = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_id}/attempts",
            json={"start": False},
        )
        assert created.status_code == 200, created.text
        assert created.json()["attempt"]["status"] == "queued"
        assert created.json()["attempt"]["seat_id"] is None
    finally:
        server.stop()
        client.close()
