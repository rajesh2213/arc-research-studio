"""C2 — main conversation message path routes Architect intents through C1."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.application import LocalApplication
from api.http import LocalServer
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


@pytest.fixture()
def server(tmp_path: Path):
    app = LocalApplication(
        tmp_path,
        scripts={(LAB_PROVIDER, LAB_MODEL): [_multi_decision(), _multi_decision()]},
    )
    app.create_project({"name": "demo", "profile": "lab"})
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


def _program_and_conversation(server: LocalServer) -> tuple[str, str]:
    status, prog = _req(
        server,
        "POST",
        "/projects/demo/programs",
        {
            "title": "C2 Studio",
            "objective": "Integrated conversation research",
            "coordination_mode": "independent_exploration",
            "status": "active",
            "budgets": {"max_seats": 4, "max_concurrent_attempts": 2, "max_rounds": 2},
        },
    )
    assert status in {200, 201}, prog
    program_id = prog["program"]["program_id"] if "program" in prog else prog["program_id"]
    _req(
        server,
        "POST",
        f"/projects/demo/programs/{program_id}/architect/enable",
        {"mandate": "Coordinate research from conversation."},
    )
    status, conv = _req(server, "POST", "/projects/demo/conversations", {"title": "C2 chat"})
    assert status in {200, 201}, conv
    conversation_id = conv["conversation"]["conversation_id"]
    return program_id, conversation_id


def test_ordinary_question_without_program_keeps_research_path(server: LocalServer) -> None:
    status, conv = _req(server, "POST", "/projects/demo/conversations", {"title": "plain"})
    assert status in {200, 201}
    conversation_id = conv["conversation"]["conversation_id"]
    status, body = _req(
        server,
        "POST",
        f"/projects/demo/conversations/{conversation_id}/messages",
        {"text": "What is transfer learning?", "start_run": False},
    )
    assert status == 200, body
    assert body.get("c1") in (None, {})
    assert body["assistant_message"]["metadata"].get("c1") is not True


def test_exploration_with_program_does_not_create_plan(server: LocalServer) -> None:
    program_id, conversation_id = _program_and_conversation(server)
    status, body = _req(
        server,
        "POST",
        f"/projects/demo/conversations/{conversation_id}/messages",
        {
            "text": "I'm interested in researching protein folding dynamics",
            "start_run": True,
            "program_id": program_id,
        },
    )
    assert status == 200, body
    assert body["c1"]["intent"]["intent"] == "research_exploration"
    assert body["c1"]["plan_id"] is None
    assert body["can_start_run"] is False
    assert body["run"] is None
    assert body["assistant_message"]["metadata"]["c1"] is True


def test_explicit_plan_request_creates_architect_proposal(server: LocalServer) -> None:
    program_id, conversation_id = _program_and_conversation(server)
    text = (
        "Create a research plan for comparing LoRA and QLoRA fine-tuning "
        "efficiency on a fixed instruction-tuning benchmark"
    )
    status, body = _req(
        server,
        "POST",
        f"/projects/demo/conversations/{conversation_id}/messages",
        {
            "text": text,
            "start_run": True,
            "program_id": program_id,
            "idempotency_key": "c2-plan-1",
        },
    )
    assert status == 200, body
    assert body["c1"]["intent"]["intent"] == "research_plan_request"
    assert body["c1"]["plan_id"]
    assert str(body["c1"]["plan_id"]).startswith("aplan-")
    assert body["can_start_run"] is False
    assert body["run"] is None
    assert body["assistant_message"]["metadata"]["plan_id"] == body["c1"]["plan_id"]
    assert body["assistant_message"]["metadata"]["approved"] is False
    assert body["assistant_message"]["metadata"]["armed"] is False

    status, plans = _req(server, "GET", f"/projects/demo/programs/{program_id}/architect/plans")
    assert status == 200
    plan_list = plans.get("plans") or plans
    assert any(item.get("plan_id") == body["c1"]["plan_id"] for item in plan_list)


def test_clarification_when_plan_request_too_thin(server: LocalServer) -> None:
    program_id, conversation_id = _program_and_conversation(server)
    status, body = _req(
        server,
        "POST",
        f"/projects/demo/conversations/{conversation_id}/messages",
        {"text": "Create a research plan", "program_id": program_id},
    )
    assert status == 200, body
    assert body["c1"]["intent"]["intent"] == "clarification_required"
    assert body["c1"]["plan_id"] is None


def test_unsupported_execution_request_is_blocked(server: LocalServer) -> None:
    program_id, conversation_id = _program_and_conversation(server)
    status, body = _req(
        server,
        "POST",
        f"/projects/demo/conversations/{conversation_id}/messages",
        {
            "text": "Please start the attempt and issue an execution grant now",
            "program_id": program_id,
        },
    )
    assert status == 200, body
    assert body["c1"]["intent"]["intent"] == "unsupported_action"
    assert body["c1"]["status"] == "blocked"
