"""Invent-lab profile → propose → grant → approve step → fake job → revise_tail."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx

from api.application import LocalApplication
from api.http import LocalServer
from contracts.feature_flags import SIDECAR_FILENAME


def _client(server: LocalServer) -> httpx.Client:
    port = server.server_address[1]
    return httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )


def test_invent_lab_profile_e2e_propose_approve_drain_revise(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        created = client.post("/projects", json={"name": "invent-e2e", "profile": "invent-lab"})
        assert created.status_code == 200, created.text
        assert created.json()["profile"] == "invent-lab"
        assert created.json().get("invent_and_run_enabled") is True
        sidecar = tmp_path / "projects" / "invent-e2e" / SIDECAR_FILENAME
        assert sidecar.is_file()

        run_id = "run-e2e00001"
        proposed = client.post(
            f"/projects/invent-e2e/runs/{run_id}/lab-plan/propose",
            json={"prompt": "invent loop", "domains": ["physics"]},
        )
        assert proposed.status_code == 200, proposed.text
        proposal_id = proposed.json()["proposal"]["proposal_id"]

        approved = client.post(
            f"/projects/invent-e2e/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 4,
                "start_session": True,
                "step_approval": True,
                "proposal_id": proposal_id,
                "allow_adaptive_revise": True,
                "preferred_sandbox_worker": "fake",
            },
        )
        assert approved.status_code == 200, approved.text
        grant = approved.json()["grant"]
        assert grant["allow_invented_code"] is True
        session = approved.json()["session"]
        assert session["invent_and_run_enabled"] is True
        assert session["status"] in {"awaiting_human", "queued", "paused"}

        advanced = client.post(
            f"/projects/invent-e2e/runs/{run_id}/session/advance",
            json={"approve_step": True, "max_steps": 1},
        )
        assert advanced.status_code == 200, advanced.text
        step0 = advanced.json()["session"]["steps"][0]
        assert step0["runtime_status"] == "running_async"
        assert step0["job_id"]

        drained = client.post(
            f"/projects/invent-e2e/runs/{run_id}/session/advance",
            json={"drain_jobs": True, "reconcile_only": True},
        )
        assert drained.status_code == 200, drained.text
        done = drained.json()["session"]["steps"][0]
        assert done["runtime_status"] == "completed"
        assert done["result"]["honesty_badge"] == "generated_sandbox_run"
        assert done["result"].get("discovery_claim") is False
        assert done["result"].get("post_analyze", {}).get("honesty_badge") == "software_lab"

        revised = client.post(
            f"/projects/invent-e2e/runs/{run_id}/session/advance",
            json={
                "tweak_intent": "revise_tail",
                "tweak_payload": {"prompt": "revise remaining"},
                "max_steps": 0,
            },
        )
        assert revised.status_code == 200, revised.text
        body: dict[str, Any] = revised.json()
        remaining = [
            step
            for step in body["session"]["steps"]
            if step.get("runtime_status") not in {"completed", "failed", "skipped"}
        ]
        assert remaining
        assert any(step.get("source") == "llm_invented" for step in remaining)
        report = body["session_report"]
        assert report["sandbox_execution_is_not_discovery"] is True
        assert report["discovery_claim"] is False
    finally:
        server.stop()
        client.close()


def test_catalog_lab_profile_still_sync_without_invent(tmp_path: Path) -> None:
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        assert client.post("/projects", json={"name": "catalog-e2e", "profile": "lab"}).status_code == 200
        run_id = "run-cate2e01"
        approved = client.post(
            f"/projects/catalog-e2e/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 2,
                "start_session": True,
            },
        )
        assert approved.status_code == 200, approved.text
        session = approved.json()["session"]
        assert session.get("invent_and_run_enabled") is False
        assert all(step.get("runtime_status") != "running_async" for step in session["steps"])
        assert all(step.get("source", "catalog") != "llm_invented" for step in session["steps"])
        assert approved.json()["grant"].get("allow_invented_code") is False
    finally:
        server.stop()
        client.close()


def test_propose_without_invent_flag_does_not_auto_admit(tmp_path: Path) -> None:
    """lab profile + proposal: invented steps stay refuse/gated without invent enablement."""
    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        assert client.post("/projects", json={"name": "gated-lab", "profile": "lab"}).status_code == 200
        run_id = "run-gated001"
        proposed = client.post(
            f"/projects/gated-lab/runs/{run_id}/lab-plan/propose",
            json={"prompt": "no invent flag", "domains": ["physics"]},
        )
        assert proposed.status_code == 200, proposed.text
        proposal_id = proposed.json()["proposal"]["proposal_id"]
        approved = client.post(
            f"/projects/gated-lab/runs/{run_id}/approve-execution",
            json={
                "approved_by": "operator.local",
                "domains": ["physics"],
                "experiment_budget": 2,
                "start_session": True,
                "step_approval": True,
                "proposal_id": proposal_id,
                "allow_invented_code": False,
            },
        )
        assert approved.status_code == 200, approved.text
        assert approved.json()["grant"]["allow_invented_code"] is False
        advanced = client.post(
            f"/projects/gated-lab/runs/{run_id}/session/advance",
            json={"approve_step": True, "max_steps": 1},
        )
        assert advanced.status_code == 200, advanced.text
        step0 = advanced.json()["session"]["steps"][0]
                                                                            
        assert step0.get("runtime_status") != "running_async"
        badge = (step0.get("result") or {}).get("honesty_badge")
        assert badge in {None, "policy_refused", "generated_sandbox_proposed", "human_gate", "refused"} or step0[
            "runtime_status"
        ] in {"failed", "paused", "queued", "completed"}
    finally:
        server.stop()
        client.close()
