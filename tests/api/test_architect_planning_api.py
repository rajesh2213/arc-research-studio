"""O1 — Architect propose-from-objective HTTP API (scripted providers)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.application import LocalApplication
from api.http import LocalServer, ROUTE_CATALOG
from config.lab_profile import LAB_MODEL, LAB_PROVIDER


def _multi_decision() -> dict:
    return {
        "decision": "multi_agent_proposed",
        "rationale": "Complementary workstreams.",
        "clarification_questions": [],
        "plan": {
            "coordination_pattern": "independent_exploration",
            "summary": "Two explorers",
            "seat_intents": [
                {
                    "role": "researcher",
                    "title": "A",
                    "mandate": "Explore A.",
                    "task_title": "A",
                    "task_instructions": "Do A.",
                },
                {
                    "role": "analyst",
                    "title": "B",
                    "mandate": "Explore B.",
                    "task_title": "B",
                    "task_instructions": "Do B.",
                },
            ],
        },
    }


def _single_decision() -> dict:
    return {
        "decision": "single_agent_recommended",
        "rationale": "Bounded question.",
        "clarification_questions": [],
        "plan": None,
    }


@pytest.fixture()
def server(tmp_path: Path):
    app = LocalApplication(
        tmp_path,
        scripts={(LAB_PROVIDER, LAB_MODEL): [_multi_decision(), _single_decision(), _multi_decision()]},
    )
    app.create_project({"name": "demo", "profile": "lab"})
    srv = LocalServer(app, host="127.0.0.1", port=0)
    srv.serve_in_thread()
    yield srv
    srv.stop()


def _headers(server: LocalServer, *, csrf: bool = True, idem: str | None = None) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {server.launch_token}",
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{server.server_port}",
    }
    if csrf:
        headers["X-ARC-CSRF"] = server.launch_token
    if idem:
        headers["Idempotency-Key"] = idem
    return headers


def _req(
    server: LocalServer,
    method: str,
    path: str,
    body: dict | None = None,
    *,
    idem: str | None = None,
):
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}{path}",
        data=data,
        headers=_headers(server, csrf=method != "GET", idem=idem),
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
            "title": "Architect LLM demo",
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


def test_propose_from_objective_route_in_catalog() -> None:
    joined = "\n".join(ROUTE_CATALOG)
    assert "architect/plans/propose-from-objective" in joined


def test_propose_from_objective_multi_agent_ask_gate(server: LocalServer) -> None:
    program_id = _active_program(server)
    base = f"/projects/demo/programs/{program_id}/architect"
    status, session = _req(
        server,
        "POST",
        f"{base}/enable",
        {"mandate": "Coordinate research.", "execution_mode": "ASK"},
    )
    assert status == 200, session
    assert session["execution_mode"] == "ASK"

    status, result = _req(
        server,
        "POST",
        f"{base}/plans/propose-from-objective",
        {
            "objective": "Compare three mechanisms with competing literature.",
            "proposal_idempotency_key": "api-multi-1",
        },
    )
    assert status == 200, result
    assert result["decision"] == "multi_agent_proposed"
    plan = result["plan"]
    assert plan["status"] == "proposed"
    assert plan["approved_at"] is None
    assert plan["metadata"]["origin"] == "llm"
    assert session["armed"] is False

                                      
    status, manual = _req(
        server,
        "POST",
        f"{base}/plans",
        {
            "summary": "Operator plan",
            "seat_intents": [
                {"role": "researcher", "title": "Op", "mandate": "Operator authored."}
            ],
        },
    )
    assert status == 200, manual
    assert manual["status"] == "proposed"


def test_propose_from_objective_idempotency_header(server: LocalServer) -> None:
    program_id = _active_program(server)
    base = f"/projects/demo/programs/{program_id}/architect"
    _req(server, "POST", f"{base}/enable", {"mandate": "Coordinate research."})

    status, first = _req(
        server,
        "POST",
        f"{base}/plans/propose-from-objective",
        {"objective": "same"},
        idem="hdr-1",
    )
    assert status == 200, first
    status, second = _req(
        server,
        "POST",
        f"{base}/plans/propose-from-objective",
        {"objective": "same"},
        idem="hdr-1",
    )
    assert status == 200, second
    assert second.get("idempotent_replay") is True
    assert first["plan"]["plan_id"] == second["plan"]["plan_id"]

    status, conflict = _req(
        server,
        "POST",
        f"{base}/plans/propose-from-objective",
        {"objective": "different"},
        idem="hdr-1",
    )
    assert status == 409
    assert conflict["error"]["code"] == "idempotency_conflict"


def test_single_agent_only_mode_via_api(tmp_path: Path) -> None:
    app = LocalApplication(
        tmp_path,
        scripts={(LAB_PROVIDER, LAB_MODEL): [_multi_decision()]},
    )
    app.create_project({"name": "demo", "profile": "lab"})
    srv = LocalServer(app, host="127.0.0.1", port=0)
    srv.serve_in_thread()
    try:
        program_id = _active_program(srv)
        base = f"/projects/demo/programs/{program_id}/architect"
        status, session = _req(
            srv,
            "POST",
            f"{base}/enable",
            {
                "mandate": "Coordinate research.",
                "execution_mode": "SINGLE_AGENT_ONLY",
            },
        )
        assert status == 200, session
        status, result = _req(
            srv,
            "POST",
            f"{base}/plans/propose-from-objective",
            {
                "objective": "fleet request",
                "proposal_idempotency_key": "sao-1",
            },
        )
        assert status == 200, result
        assert result["decision"] == "single_agent_recommended"
        assert result["plan"] is None
    finally:
        srv.stop()
