"""HTTP: lab-plan/propose invents; approve without invent stays catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from api.application import LocalApplication
from api.http import LocalServer
from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS


def _client(server: LocalServer) -> httpx.Client:
    port = server.server_address[1]
    return httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )


def test_propose_lab_plan_and_reload(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "invent-demo", "profile": "lab"})
        assert created.status_code == 200, created.text
        run_id = "run-propose01"
        proposed = client.post(
            f"/projects/invent-demo/runs/{run_id}/lab-plan/propose",
            json={"prompt": "Invent a software kinematics check", "domains": ["physics"]},
        )
        assert proposed.status_code == 200, proposed.text
        body: dict[str, Any] = proposed.json()
        assert body["executed"] is False
        proposal = body["proposal"]
        assert proposal["proposal_id"].startswith("prop-")
        assert proposal["lab_plan"]["steps"]
        summary = body["summary"]
        assert summary["step_count"] >= 1
        assert summary["code_summaries"]

        fetched = client.get(
            f"/projects/invent-demo/runs/{run_id}/lab-plan/proposals/{proposal['proposal_id']}"
        )
        assert fetched.status_code == 200, fetched.text
        assert fetched.json()["proposal"]["proposal_id"] == proposal["proposal_id"]

        routes = client.get("/routes").json()["routes"]
        assert "POST /projects/{name}/runs/{run_id}/lab-plan/propose" in routes
        assert "GET /projects/{name}/runs/{run_id}/lab-plan/proposals/{proposal_id}" in routes
    finally:
        server.stop()
        client.close()


def test_approve_without_invent_flag_stays_catalog(tmp_path: Path) -> None:
    assert DEFAULT_UNIVERSAL_ENGINE_FLAGS.invent_and_run_enabled is False
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "catalog-only", "profile": "lab"})
        assert created.status_code == 200, created.text
        run_id = "run-catalog01"
        approved = client.post(
            f"/projects/catalog-only/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 1,
                "start_session": True,
            },
        )
        assert approved.status_code == 200, approved.text
        body = approved.json()
        assert body["grant"]["allow_invented_code"] is False
        session = body["session"]
        assert session is not None
        sources = {step.get("source", "catalog") for step in session["steps"]}
        assert "llm_invented" not in sources
        for step in session["steps"]:
            assert step.get("invented_gated") in {None, False}
            assert step.get("executor") != "invented_sandbox_gated"
    finally:
        server.stop()
        client.close()


def test_approve_with_proposal_gates_invented_steps(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "prop-approve", "profile": "lab"})
        assert created.status_code == 200, created.text
        run_id = "run-propapr01"
        proposed = client.post(
            f"/projects/prop-approve/runs/{run_id}/lab-plan/propose",
            json={"prompt": "Invent gated sandbox step", "domains": ["physics"]},
        )
        assert proposed.status_code == 200, proposed.text
        proposal_id = proposed.json()["proposal"]["proposal_id"]
        approved = client.post(
            f"/projects/prop-approve/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 2,
                "start_session": True,
                "proposal_id": proposal_id,
            },
        )
        assert approved.status_code == 200, approved.text
        body = approved.json()
        assert body["proposal"]["proposal_id"] == proposal_id
        assert body["proposal"]["executed"] is False
        session = body["session"]
        invented = [step for step in session["steps"] if step.get("source") == "llm_invented"]
        assert invented
        for step in invented:
            assert step.get("invented_gated") is True or step.get("status") == "gated" or step.get(
                "runtime_status"
            ) == "completed"
            assert step.get("executor") in {"invented_sandbox_gated", None} or step.get(
                "honesty_badge"
            ) == "generated_sandbox_proposed"
                                              
        assert session.get("discovery_claim") is False
    finally:
        server.stop()
        client.close()
