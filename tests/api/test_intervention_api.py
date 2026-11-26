""" — intervention API + Scenario 6 chat follow-up."""

from __future__ import annotations

from pathlib import Path

from api.http import ROUTE_CATALOG
from lineage.store import LineageStore
from tests.api.test_local_api import _literature_config, _project, _server


def test_intervention_routes_are_catalogued() -> None:
    assert "POST /projects/{name}/interventions" in ROUTE_CATALOG
    assert "GET /projects/{name}/lineage" in ROUTE_CATALOG
    assert "GET /projects/{name}/branches" in ROUTE_CATALOG
    assert "POST /projects/{name}/runs/{run_id}/pause" in ROUTE_CATALOG


def test_scenario6_intervention_api_preserves_upstream(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
                                                                       
        workspace = Path(server.application._workspace("lab-project").root)
        store = LineageStore(workspace)
        run_id = "run-scen6api00000001"
        store.seed_mid_run(
            run_id=run_id,
            completed_stages=["intake", "plan", "gather", "evidence", "hypothesis", "synthesis"],
        )

        posted = client.post(
            "/projects/lab-project/interventions",
            json={
                "intent": "revise_hypothesis",
                "run_id": run_id,
                "note": "try a different hypothesis: quantization-aware adapters",
                "payload": {"hypothesis": "quantization-aware adapters"},
                "pause_first": True,
            },
        )
        assert posted.status_code == 200, posted.text
        body = posted.json()
        assert body["intervention"]["intent"] == "revise_hypothesis"
        assert "evidence" in body["intervention"]["preserved_stages"]
        assert "hypothesis" in body["intervention"]["invalidated_stages"]
        assert body["branch"]["parent_id"] == body["parent_branch"]["branch_id"]
        assert "explanation" in body and body["explanation"]

        lineage = client.get("/projects/lab-project/lineage")
        assert lineage.status_code == 200
        assert len(lineage.json()["interventions"]) >= 1
        branches = client.get("/projects/lab-project/branches")
        assert branches.status_code == 200
        assert len(branches.json()["branches"]) >= 2
    finally:
        server.stop()
        client.close()


def test_chat_mid_run_revise_hypothesis(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        created = client.post("/projects/lab-project/conversations", json={"title": "Adapters"})
        conversation_id = created.json()["conversation"]["conversation_id"]
        started = client.post(
            f"/projects/lab-project/conversations/{conversation_id}/messages",
            json={"text": "Compare LoRA and QLoRA", "start_run": True},
        )
        assert started.status_code == 200, started.text
        run_id = started.json()["run"]["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=60)
        assert finished["lifecycle"] in {"completed", "limited", "failed", "rejected", "paused", "interrupted"}

                                                                                
        workspace = Path(server.application._workspace("lab-project").root)
        LineageStore(workspace).seed_mid_run(
            run_id=run_id,
            completed_stages=["intake", "plan", "gather", "evidence", "hypothesis", "synthesis", "report"],
        )

        follow = client.post(
            f"/projects/lab-project/conversations/{conversation_id}/messages",
            json={
                "text": "try a different hypothesis: memory-bound adapters dominate dense FT",
                "start_run": False,
            },
        )
        assert follow.status_code == 200, follow.text
        body = follow.json()
        assert body["intervention"] is not None
        assert body["intervention"]["intent"] == "revise_hypothesis"
        assert "evidence" in body["intervention"]["preserved_stages"]
        assert "hypothesis" in body["intervention"]["invalidated_stages"]
        assert "different hypothesis" in body["reply"].lower() or "revise_hypothesis" in body["reply"].lower()
        assert body["branch"] is not None
    finally:
        server.stop()
        client.close()
