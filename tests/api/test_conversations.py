""" — conversation API CRUD + submit-from-chat E2E (scripted provider)."""

from __future__ import annotations

from pathlib import Path

from api.http import ROUTE_CATALOG
from tests.api.test_local_api import _literature_config, _project, _server


def test_conversation_routes_are_catalogued() -> None:
    assert "GET /projects/{name}/conversations" in ROUTE_CATALOG
    assert "POST /projects/{name}/conversations/{conversation_id}/messages" in ROUTE_CATALOG


def test_conversation_crud_and_chat_starts_run(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        created = client.post("/projects/lab-project/conversations", json={"title": "Adapters"})
        assert created.status_code == 200, created.text
        conversation_id = created.json()["conversation"]["conversation_id"]
        listed = client.get("/projects/lab-project/conversations")
        assert listed.status_code == 200
        assert listed.json()["conversations"][0]["conversation_id"] == conversation_id

        posted = client.post(
            f"/projects/lab-project/conversations/{conversation_id}/messages",
            json={"text": "Compare LoRA and QLoRA", "start_run": True},
        )
        assert posted.status_code == 200, posted.text
        body = posted.json()
        assert body["assistant_message"]["role"] == "assistant"
        assert "idea-driven" in body["reply"].lower() or "investigate" in body["reply"].lower()
        assert body["run"] is not None
        run_id = body["run"]["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=60)
        assert finished["lifecycle"] in {"completed", "limited", "failed", "rejected"}

        fetched = client.get(f"/projects/lab-project/conversations/{conversation_id}")
        assert fetched.status_code == 200
        thread = fetched.json()["conversation"]
        assert len(thread["messages"]) >= 2
        assert thread["active_run_id"] == run_id
    finally:
        server.stop()
        client.close()


def test_chat_without_start_run_still_persists(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        created = client.post("/projects/lab-project/conversations", json={})
        conversation_id = created.json()["conversation"]["conversation_id"]
        posted = client.post(
            f"/projects/lab-project/conversations/{conversation_id}/messages",
            json={"text": "Just thinking about adapters", "start_run": False},
        )
        assert posted.status_code == 200
        assert posted.json()["run"] is None
        assert posted.json()["can_start_run"] is True
    finally:
        server.stop()
        client.close()


def test_unknown_conversation_is_404(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        missing = client.get("/projects/lab-project/conversations/conv-deadbeefdeadbeef")
        assert missing.status_code == 404
    finally:
        server.stop()
        client.close()
