"""F3b — Architect HTTP API (A3/A4 backend)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from api.application import LocalApplication
from api.http import LocalServer, ROUTE_CATALOG
from tests.agents.test_research_graph import _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server


@pytest.fixture()
def server(tmp_path: Path):
    app = LocalApplication(tmp_path)
    app.create_project({"name": "demo"})
    srv = LocalServer(app, host="127.0.0.1", port=0)
    srv.serve_in_thread()
    yield srv
    srv.stop()


def _headers(server: LocalServer, *, csrf: bool = True) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {server.launch_token}",
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{server.server_port}",
    }
    if csrf:
        headers["X-ARC-CSRF"] = server.launch_token
    return headers


def _req(server: LocalServer, method: str, path: str, body: dict | None = None):
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}{path}",
        data=data,
        headers=_headers(server, csrf=method != "GET"),
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode("utf-8"))
        return exc.code, payload


def _active_program(server: LocalServer) -> str:
    status, body = _req(
        server,
        "POST",
        "/projects/demo/programs",
        {
            "title": "Architect demo",
            "objective": "Coordinate seats",
            "coordination_mode": "independent_exploration",
            "status": "active",
            "budgets": {
                "max_seats": 6,
                "max_concurrent_attempts": 4,
                "max_rounds": 3,
            },
        },
    )
    assert status == 200, body
    return body["program"]["program_id"]


def test_architect_routes_in_catalog() -> None:
    joined = "\n".join(ROUTE_CATALOG)
    assert "architect/enable" in joined
    assert "architect/arm" in joined
    assert "architect/plans" in joined


def test_enable_plan_approve_arm_flow(server: LocalServer) -> None:
    program_id = _active_program(server)
    base = f"/projects/demo/programs/{program_id}/architect"

    status, session = _req(
        server,
        "POST",
        f"{base}/enable",
        {"mandate": "Coordinate independent explorers."},
    )
    assert status == 200, session
    assert session["enabled"] is True
    assert session["armed"] is False

    status, plan = _req(
        server,
        "POST",
        f"{base}/plans",
        {
            "summary": "Two explorers",
            "coordination_pattern": "independent_exploration",
            "seat_intents": [
                {
                    "role": "researcher",
                    "title": "A",
                    "mandate": "Explore A.",
                },
                {
                    "role": "researcher",
                    "title": "B",
                    "mandate": "Explore B.",
                },
            ],
        },
    )
    assert status == 200, plan
    plan_id = plan["plan_id"]

                               
    status, err = _req(server, "POST", f"{base}/arm", {"plan_id": plan_id})
    assert status == 409
    assert err["error"]["code"] == "plan_approval_required"

    status, approved = _req(
        server, "POST", f"{base}/plans/{plan_id}/approve", {}
    )
    assert status == 200, approved
    assert approved["status"] == "approved"

    status, armed = _req(server, "POST", f"{base}/arm", {"plan_id": plan_id})
    assert status == 200, armed
    assert armed["session"]["round"] == 1
    assert len(armed["spawned"]) == 2
    assert armed["synthesis"]["verified"] is False

    status, seats = _req(server, "GET", f"/projects/demo/programs/{program_id}/seats")
    assert status == 200
    roles = {s["role"] for s in seats["seats"]}
    assert "architect" in roles
    assert "researcher" in roles

    status, syn = _req(server, "GET", f"{base}/synthesis")
    assert status == 200
    assert len(syn["synthesis"]) >= 1


def test_reject_and_terminate(server: LocalServer) -> None:
    program_id = _active_program(server)
    base = f"/projects/demo/programs/{program_id}/architect"
    _req(
        server,
        "POST",
        f"{base}/enable",
        {"mandate": "Terminate path."},
    )
    status, plan = _req(
        server,
        "POST",
        f"{base}/plans",
        {
            "summary": "One",
            "seat_intents": [
                {"role": "analyst", "title": "A", "mandate": "Analyse."}
            ],
        },
    )
    assert status == 200
    status, rejected = _req(
        server,
        "POST",
        f"{base}/plans/{plan['plan_id']}/reject",
        {"reason": "not now"},
    )
    assert status == 200
    assert rejected["status"] == "rejected"

    status, term = _req(server, "POST", f"{base}/terminate", {})
    assert status == 200
    assert term["termination_reason"] == "operator_terminate"


def test_generic_seat_create_still_refuses_architect(server: LocalServer) -> None:
    program_id = _active_program(server)
    status, err = _req(
        server,
        "POST",
        f"/projects/demo/programs/{program_id}/seats",
        {
            "role": "architect",
            "title": "Sneaky",
            "mandate": "Should fail via generic create.",
        },
    )
    assert status == 400
    assert err["error"]["code"] == "role_reserved"


def test_http_lifecycle_start_monitor_terminate(tmp_path: Path) -> None:
    """HTTP: enable → plan → approve → arm(start) → monitor → terminate."""
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        created = client.post(
            "/projects/lab-project/programs",
            json={
                "title": "Architect HTTP lifecycle",
                "objective": _QUESTION,
                "coordination_mode": "independent_exploration",
                "status": "active",
                "budgets": {
                    "max_seats": 6,
                    "max_concurrent_attempts": 4,
                    "max_rounds": 3,
                },
            },
        )
        assert created.status_code == 200, created.text
        program_id = created.json()["program"]["program_id"]
        base = f"/projects/lab-project/programs/{program_id}/architect"

        enabled = client.post(
            f"{base}/enable",
            json={"mandate": "HTTP lifecycle coordination."},
        )
        assert enabled.status_code == 200, enabled.text

        plan = client.post(
            f"{base}/plans",
            json={
                "summary": "Single explorer",
                "coordination_pattern": "independent_exploration",
                "seat_intents": [
                    {
                        "role": "researcher",
                        "title": "Explorer",
                        "mandate": "Answer the question.",
                        "task_title": "Explore",
                        "task_instructions": _QUESTION,
                    }
                ],
            },
        )
        assert plan.status_code == 200, plan.text
        plan_id = plan.json()["plan_id"]

                                                       
        bad = client.post(
            f"{base}/plans",
            json={
                "summary": "Bad ref",
                "seat_intents": [
                    {
                        "role": "analyst",
                        "title": "A",
                        "mandate": "Analyse.",
                        "task_instructions": _QUESTION,
                    }
                ],
                "revision_of": "not-a-plan",
            },
        )
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "invalid_plan_id"

        arm_early = client.post(f"{base}/arm", json={"plan_id": plan_id})
        assert arm_early.status_code == 409
        assert arm_early.json()["error"]["code"] == "plan_approval_required"

        approved = client.post(f"{base}/plans/{plan_id}/approve", json={})
        assert approved.status_code == 200, approved.text

                                                
        refused = client.post(
            f"{base}/arm",
            json={"plan_id": plan_id, "start_attempts": True},
        )
        assert refused.status_code == 409, refused.text
        assert refused.json()["error"]["code"] == "unsupported_arm_execution"

        armed = client.post(
            f"{base}/arm",
            json={"plan_id": plan_id},
        )
        assert armed.status_code == 200, armed.text
        body = armed.json()
        assert body["session"]["round"] == 1
        assert body["synthesis"]["verified"] is False
        assert body["attempts_created"] == 0
        assert body["execution_started"] is False
        assert len(body["spawned"]) == 1
        spawned = body["spawned"][0]
        assert spawned["attempt_id"] is None
        task_id = spawned["task_id"]

        prepared = client.post(
            f"{base}/plans/{plan_id}/prepare-attempt",
            headers={"Idempotency-Key": "api-prep-1"},
            json={"task_id": task_id, "seat_id": spawned["seat_id"]},
        )
        assert prepared.status_code == 200, prepared.text
        prep_body = prepared.json()
        assert prep_body["execution_started"] is False
        assert prep_body["authorization_granted"] is False
        attempt_id = prep_body["attempt"]["attempt_id"]
        assert prep_body["attempt"]["status"] == "queued"

                                                     
        grant = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_id}"
            f"/attempts/{attempt_id}/grants",
            json={"idempotency_key": "arch-grant-1"},
        )
        assert grant.status_code == 200, grant.text
        started = client.post(
            f"/projects/lab-project/programs/{program_id}/tasks/{task_id}"
            f"/attempts/{attempt_id}/start",
            json={
                "grant_id": grant.json()["grant_id"],
                "idempotency_key": "arch-start-1",
            },
        )
        assert started.status_code == 200, started.text

        attempt_path = (
            f"/projects/lab-project/programs/{program_id}/tasks/{task_id}"
            f"/attempts/{attempt_id}"
        )
        deadline = time.time() + 60
        terminal = None
        while time.time() < deadline:
            got = client.get(attempt_path)
            assert got.status_code == 200, got.text
            terminal = got.json()["attempt"]
            if terminal["status"] in {
                "completed",
                "failed",
                "cancelled",
                "interrupted",
            }:
                break
            time.sleep(0.05)
        assert terminal is not None
        assert terminal["status"] in {"completed", "failed"}

        syn = client.get(f"{base}/synthesis")
        assert syn.status_code == 200
        assert all(row["verified"] is False for row in syn.json()["synthesis"])

        term = client.post(f"{base}/terminate", json={})
        assert term.status_code == 200
        assert term.json()["termination_reason"] == "operator_terminate"

        arm_after = client.post(f"{base}/arm", json={"plan_id": plan_id})
        assert arm_after.status_code == 409
        assert arm_after.json()["error"]["code"] == "architect_terminated"

        program = client.get(f"/projects/lab-project/programs/{program_id}")
        assert program.status_code == 200
        assert program.json()["program"]["status"] == "active"
    finally:
        server.stop()
        client.close()
