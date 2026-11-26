"""Literature grants + scholarly search API stay fail-closed without grants."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests.api.test_local_api import _literature_config, _project, _server


def test_literature_grants_and_fixture_search(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        refused = client.post("/projects/lab-project/scholarly", json={"query": "LoRA", "limit": 3})
        assert refused.status_code == 200, refused.text
        body = refused.json()
        assert body["status"] == "refused"
        assert body["code"] == "no_grant"
        assert body["network_used"] is False

        saved = client.put(
            "/projects/lab-project/literature-grants",
            json={"literature_sources": ["arxiv", "openalex", "crossref"]},
        )
        assert saved.status_code == 200, saved.text
        settings = saved.json()
        assert set(settings["permissions"]["literature_sources"]) == {"arxiv", "openalex", "crossref"}
        assert "literature_review" in settings["capabilities"]["enabled"]
        assert settings["scholarly"]["live_connectors_enabled"] is True

        hit = client.post("/projects/lab-project/scholarly", json={"query": "LoRA", "limit": 3})
        assert hit.status_code == 200, hit.text
        payload = hit.json()
        assert payload["found"] is True
        assert payload["network_used"] is False
        assert payload["papers"]
        assert set(payload["enabled_connectors"]) >= {"arxiv"}
    finally:
        server.stop()
        client.close()


def test_empty_literature_grants_clear_sources(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        config = _literature_config()
        config["permissions"]["literature_sources"] = ["arxiv"]
        config["permissions"]["source_actions"] = {"arxiv": ["search", "fetch_metadata"]}
        _project(client, config=config)
        cleared = client.put(
            "/projects/lab-project/literature-grants",
            json={"literature_sources": []},
        )
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["permissions"]["literature_sources"] == []
    finally:
        server.stop()
        client.close()


def test_routes_list_scholarly_endpoints(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        routes = client.get("/routes").json()["routes"]
        assert "PUT /projects/{name}/literature-grants" in routes
        assert "POST /projects/{name}/scholarly" in routes
    finally:
        server.stop()
        client.close()
