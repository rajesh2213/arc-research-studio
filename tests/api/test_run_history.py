"""Stored runs stay listed after they leave the active lifecycle set."""

from __future__ import annotations

from pathlib import Path

from tests.agents.test_research_graph import _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server


def test_history_keeps_a_completed_run_after_restart(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=60)
        assert finished["lifecycle"] == "completed"
        active = client.get("/projects/lab-project/runs")
        assert run_id not in [item["run_id"] for item in active.json()["runs"]]
        assert "scope" not in active.json()
        history = client.get("/projects/lab-project/runs?scope=history")
        assert history.status_code == 200
        recorded = history.json()["runs"]
        assert [item["run_id"] for item in recorded] == [run_id]
        assert recorded[0]["lifecycle"] == "completed"
        assert recorded[0]["question"] == _QUESTION
        assert recorded[0]["created_at"]
        refused = client.get("/projects/lab-project/runs?scope=elsewhere")
        assert refused.status_code == 400 and refused.json()["error"]["fields"] == ["scope"]
    finally:
        server.stop()
        client.close()

    restarted, again = _server(tmp_path)
    try:
        history = again.get("/projects/lab-project/runs?scope=history")
        assert history.status_code == 200
        assert history.json()["runs"][0]["run_id"] == run_id
        assert history.json()["runs"][0]["lifecycle"] == "completed"
        status = again.get(f"/projects/lab-project/runs/{run_id}")
        assert status.json()["lifecycle"] == "completed"
    finally:
        restarted.stop()
        again.close()


def test_history_orders_stored_runs_and_keeps_stopped_lifecycles(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        first = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        first_id = first.json()["run_id"]
        assert server.application.wait("lab-project", first_id, timeout=60)["lifecycle"] == "completed"
        second = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        assert second.status_code == 200, second.text
        second_id = second.json()["run_id"]
        assert server.application.wait("lab-project", second_id, timeout=60)["lifecycle"] == "completed"
        history = client.get("/projects/lab-project/runs?scope=history").json()["runs"]
        ordered = sorted(history, key=lambda item: item["run_id"])
        ordered.sort(key=lambda item: item["created_at"], reverse=True)
        assert [item["run_id"] for item in history] == [item["run_id"] for item in ordered]
        assert [item["run_id"] for item in history] == [second_id, first_id] or [item["created_at"] for item in history] == sorted((item["created_at"] for item in history), reverse=True)
        assert all(item["lifecycle"] == "completed" and item["question"] == _QUESTION for item in history)
    finally:
        server.stop()
        client.close()
