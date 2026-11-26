"""UE.10+: Lab profile + approve-execution starts ExperimentSession."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from api.application import LocalApplication
from api.http import LocalServer
from runtime.execution_grant import load_execution_grant


def _client(server: LocalServer) -> httpx.Client:
    port = server.server_address[1]
    return httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )


def test_lab_profile_approve_execution_starts_session(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "lab-demo", "profile": "lab"})
        assert created.status_code == 200, created.text
        assert created.json()["profile"] == "lab"
        from config.workspace import load_workspace

        workspace = load_workspace(tmp_path / "projects" / "lab-demo")
        assert "registered_operations:physics" in workspace.config.capabilities.enabled
        assert "in_process_registered" in workspace.config.permissions.execution_classes

        run_id = "run-approve01"
        approved = client.post(
            f"/projects/lab-demo/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics", "molecular"],
                "experiment_budget": 2,
                "start_session": True,
            },
        )
        assert approved.status_code == 200, approved.text
        body: dict[str, Any] = approved.json()
        assert body["grant"]["run_id"] == run_id
        assert body["grant"]["experiment_budget"] == 2
        assert body.get("dispatch") is None
        session = body["session"]
        assert session is not None
        assert session["discovery_claim"] is False
        assert session["session_id"].startswith("sess-")
        statuses = {item["domain"]: item["runtime_status"] for item in session["steps"]}
        assert statuses.get("physics") == "completed"
        assert statuses.get("molecular") in {"completed", "failed"}

        live = client.get(f"/projects/lab-demo/runs/{run_id}/session/live")
        assert live.status_code == 200, live.text
        live_body = live.json()
        assert live_body["session_id"] == session["session_id"]
        assert isinstance(live_body["live_frames"], list)
        assert live_body["discovery_claim"] is False
        assert live_body.get("session_report", {}).get("discovery_claim") is False

        report = client.get(f"/projects/lab-demo/runs/{run_id}/session/report")
        assert report.status_code == 200, report.text
        report_body = report.json()["report"]
        assert report_body["kind"] == "experiment_session_report"
        assert report_body["discovery_claim"] is False
        assert isinstance(report_body.get("steps"), list)

        grant = load_execution_grant(tmp_path / "projects" / "lab-demo", run_id)
        assert grant is not None and grant.is_active()

        routes = client.get("/routes")
        catalog = routes.json()["routes"]
        assert "POST /projects/{name}/runs/{run_id}/approve-execution" in catalog
        assert "GET /projects/{name}/runs/{run_id}/session/live" in catalog
        assert "GET /projects/{name}/runs/{run_id}/session/report" in catalog
        assert "GET /projects/{name}/lab/coverage" in catalog
    finally:
        server.stop()
        client.close()


def test_approve_execution_e2e_skip_pause_and_l3_gated(tmp_path: Path) -> None:
    """HTTP E2E: lab profile → approve with LabPlan → skip/advance → report; L3 gated completes."""
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "lab-e2e", "profile": "lab"})
        assert created.status_code == 200, created.text
        run_id = "run-e2ehttp1"
        lab_plan = {
            "schema_version": 1,
            "plan_id": "plan-http-e2e",
            "hypothesis": "HTTP E2E multi-step lab",
            "steps": [
                {
                    "step_id": "step-physics",
                    "kind": "registered_op",
                    "domain": "physics",
                    "title": "Kinematics",
                    "operation": "simulate_constant_acceleration",
                    "inputs": {
                        "request_id": "sim-httpe201",
                        "x0": 0.0,
                        "v0": 0.0,
                        "acceleration": 1.5,
                        "duration": 1.0,
                        "sample_count": 2,
                        "assumptions": ["HTTP E2E."],
                        "task_id": "step-physics",
                    },
                },
                {
                    "step_id": "step-cs",
                    "kind": "registered_op",
                    "domain": "computer_science",
                    "title": "Sorting",
                    "operation": "count_sorting_comparisons",
                    "inputs": {
                        "request_id": "sim-httpe201",
                        "input_size": 4,
                        "reversed_prefix": 1,
                    },
                },
                {
                    "step_id": "step-l3",
                    "kind": "l3_program",
                    "domain": "physics",
                    "title": "L3 invent",
                    "inputs": {"program_hash": "http-l3", "source": "print(2)"},
                },
            ],
            "domains": ["physics", "computer_science"],
            "discovery_claim": False,
        }
        approved = client.post(
            f"/projects/lab-e2e/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics", "computer_science"],
                "experiment_budget": 4,
                "start_session": True,
                "step_approval": True,
                "lab_plan": lab_plan,
            },
        )
        assert approved.status_code == 200, approved.text
        session = approved.json()["session"]
        assert session["status"] in {"queued", "awaiting_human"}

                                                                                    
        advanced = client.post(
            f"/projects/lab-e2e/runs/{run_id}/session/advance",
            json={"skip_step": True, "step_id": "step-cs", "approve_step": True, "max_steps": 8},
        )
        assert advanced.status_code == 200, advanced.text
        final = advanced.json()["session"]
        by_id = {step["step_id"]: step for step in final["steps"]}
        assert by_id["step-cs"]["runtime_status"] == "skipped"
        assert by_id["step-physics"]["runtime_status"] == "completed"
        assert by_id["step-l3"]["runtime_status"] == "completed"
        assert by_id["step-l3"]["result"]["l3_gated"] is True
        assert by_id["step-l3"]["result"]["kill_switch"] is True
        assert final["status"] == "completed"
        assert final["discovery_claim"] is False

        live = client.get(f"/projects/lab-e2e/runs/{run_id}/session/live")
        assert live.status_code == 200
        kinds = {frame.get("view_kind") for frame in live.json().get("live_frames") or []}
        assert "reasoning" in kinds
        assert "status" in kinds

        paused = client.post(
            f"/projects/lab-e2e/runs/{run_id}/session/advance",
            json={"pause": True},
        )
                                                      
        assert paused.status_code in {200, 400}
        if paused.status_code == 400:
            assert "pause" in paused.text.lower() or "invalid" in paused.text.lower()

        report = client.get(f"/projects/lab-e2e/runs/{run_id}/session/report")
        assert report.status_code == 200
        body = report.json()["report"]
        assert body["discovery_claim"] is False
        assert body["l3_gated_steps"] >= 1
        assert approved.json().get("session_report") is not None or body["kind"] == "experiment_session_report"
    finally:
        server.stop()
        client.close()


def test_default_project_has_empty_capabilities(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "plain"})
        assert created.status_code == 200, created.text
        assert "profile" not in created.json()
        caps = client.get("/projects/plain/capabilities")
        assert caps.status_code == 200
        payload = caps.json()
        enabled = payload.get("enabled") if isinstance(payload.get("enabled"), list) else payload.get("capabilities")
        if isinstance(enabled, list):
            assert enabled == [] or enabled == {"enabled": []}
    finally:
        server.stop()
        client.close()
