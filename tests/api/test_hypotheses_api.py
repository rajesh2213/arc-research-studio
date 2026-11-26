"""M1 — hypothesis portfolio HTTP tests."""

from __future__ import annotations

from pathlib import Path

from api.http import ROUTE_CATALOG
from api.hypotheses import HYPOTHESIS_ROUTE_CATALOG
from tests.api.test_local_api import _literature_config, _project, _server


def test_hypothesis_routes_catalogued() -> None:
    for route in HYPOTHESIS_ROUTE_CATALOG:
        assert route in ROUTE_CATALOG


def test_hypothesis_crud_portfolio_and_relationships(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        program_id = _make_program(client)
        base = f"/projects/lab-project/programs/{program_id}"

        missing = client.get(f"{base}/portfolio")
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "unknown_portfolio"

        ensured = client.post(f"{base}/portfolio", json={})
        assert ensured.status_code == 200, ensured.text
        p1 = ensured.json()
        assert p1["portfolio_id"].startswith("hport-")
        assert p1["portfolio_version"] == 1
        snap = p1["objective_snapshot"]

        replay = client.post(f"{base}/portfolio", json={})
        assert replay.status_code == 200
        assert replay.json()["portfolio_id"] == p1["portfolio_id"]
        assert replay.json()["objective_snapshot"] == snap

        created = client.post(
            f"{base}/hypotheses",
            json={
                "statement": "Hybrid retrieval improves noise robustness.",
                "rationale": "Noise hurts recall.",
                "assumptions": ["Labels are stable"],
            },
        )
        assert created.status_code == 200, created.text
        hyp = created.json()
        hyp_id = hyp["hypothesis_id"]
        assert hyp["status"] == "proposed"

        listed = client.get(f"{base}/hypotheses")
        assert listed.status_code == 200
        assert len(listed.json()["hypotheses"]) == 1

        got = client.get(f"{base}/hypotheses/{hyp_id}?include_versions=true")
        assert got.status_code == 200
        assert len(got.json()["versions"]) == 1

        revised = client.post(
            f"{base}/hypotheses/{hyp_id}/revisions",
            json={
                "statement": "Hybrid retrieval improves noise robustness (v2).",
                "rationale": "Pilot results.",
            },
        )
        assert revised.status_code == 200
        assert revised.json()["version"]["revision"] == 2

        accepted = client.post(
            f"{base}/hypotheses/{hyp_id}/transition",
            json={"status": "accepted"},
        )
        assert accepted.status_code == 200
        assert accepted.json()["status"] == "accepted"

        superseded = client.post(
            f"{base}/hypotheses/{hyp_id}/transition",
            json={"status": "superseded"},
        )
        assert superseded.status_code == 400
        assert superseded.json()["error"]["code"] == "successor_required"

        other = client.post(
            f"{base}/hypotheses",
            json={"statement": "Baseline only.", "rationale": "Compare."},
        )
        other_id = other.json()["hypothesis_id"]

        rel = client.post(
            f"{base}/hypotheses/relationships",
            json={
                "relation_kind": "depends_on",
                "source_hypothesis_id": hyp_id,
                "target_hypothesis_id": other_id,
                "rationale": "Needs baseline",
            },
        )
        assert rel.status_code == 200
        assert rel.json()["directional"] is True

        rels = client.get(f"{base}/hypotheses/relationships")
        assert rels.status_code == 200
        assert len(rels.json()["relationships"]) == 1

        portfolio = client.get(f"{base}/portfolio")
        assert portfolio.status_code == 200
        body = portfolio.json()
        assert hyp_id in body["hypothesis_ids"]
        assert body["hypothesis_ids"] == sorted(body["hypothesis_ids"])
        assert body["portfolio_version"] >= 2
    finally:
        server.stop()
        client.close()


def _make_program(client) -> str:
    created = client.post(
        "/projects/lab-project/programs",
        json={
            "title": "Hypothesis program",
            "objective": "Track hypotheses without execution side effects",
            "status": "active",
        },
    )
    assert created.status_code == 200, created.text
    return created.json()["program"]["program_id"]