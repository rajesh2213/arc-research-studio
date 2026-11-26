"""HTTP: session jobs list/kill + drain invent async path."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from api.application import LocalApplication
from api.http import LocalServer


def _client(server: LocalServer) -> httpx.Client:
    port = server.server_address[1]
    return httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )


def test_http_invent_approve_drain_and_jobs(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        assert client.post("/projects", json={"name": "async-lab", "profile": "invent-lab"}).status_code == 200
        run_id = "run-httpjob1"
        proposed = client.post(
            f"/projects/async-lab/runs/{run_id}/lab-plan/propose",
            json={"prompt": "async invent", "domains": ["physics"]},
        )
        assert proposed.status_code == 200, proposed.text
        proposal_id = proposed.json()["proposal"]["proposal_id"]

        approved = client.post(
            f"/projects/async-lab/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 3,
                "start_session": True,
                "step_approval": True,
                "proposal_id": proposal_id,
                "preferred_sandbox_worker": "fake",
            },
        )
        assert approved.status_code == 200, approved.text
        session = approved.json()["session"]
        assert session["status"] in {"awaiting_human", "queued", "paused"}

        advanced = client.post(
            f"/projects/async-lab/runs/{run_id}/session/advance",
            json={"approve_step": True, "max_steps": 1},
        )
        assert advanced.status_code == 200, advanced.text
        body: dict[str, Any] = advanced.json()
        step0 = body["session"]["steps"][0]
        assert step0["runtime_status"] == "running_async"
        job_id = step0["job_id"]
        assert job_id

        jobs = client.get(f"/projects/async-lab/runs/{run_id}/session/jobs")
        assert jobs.status_code == 200, jobs.text
        assert any(item["job_id"] == job_id for item in jobs.json()["jobs"])

        drained = client.post(
            f"/projects/async-lab/runs/{run_id}/session/advance",
            json={"drain_jobs": True, "reconcile_only": True},
        )
        assert drained.status_code == 200, drained.text
        assert drained.json()["session"]["steps"][0]["runtime_status"] == "completed"

        routes = client.get("/routes").json()["routes"]
        assert "GET /projects/{name}/runs/{run_id}/session/jobs" in routes
        assert "POST /projects/{name}/runs/{run_id}/session/jobs/{job_id}/kill" in routes
    finally:
        server.stop()
        client.close()


def test_http_catalog_approve_still_sync(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        assert client.post("/projects", json={"name": "catalog-sync", "profile": "lab"}).status_code == 200
        run_id = "run-catsync1"
        approved = client.post(
            f"/projects/catalog-sync/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 1,
                "start_session": True,
            },
        )
        assert approved.status_code == 200, approved.text
        session = approved.json()["session"]
        assert session["steps"]
        assert all(step.get("runtime_status") != "running_async" for step in session["steps"])
        assert all(step.get("source", "catalog") != "llm_invented" for step in session["steps"])
    finally:
        server.stop()
        client.close()
