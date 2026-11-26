"""Stored scientific artifacts and the water fixture through the local API."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from science.molecular_fixture import CAPABILITY_ID
from tests.agents.test_research_graph import _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server


def _molecular_config() -> dict[str, Any]:
    config = _literature_config()
    config["permissions"]["capability_classes"] = ["literature", "computation"]
    config["permissions"]["execution_classes"] = ["in_process_registered"]
    config["capabilities"]["enabled"] = ["literature_review", "registered_operations:molecular"]
    return config


def _execution() -> dict[str, Any]:
    return {"principal": "operator.local", "decision": "approved", "activities": ["computation"]}


def test_a_research_run_stores_the_water_fixture_and_a_restart_reads_it(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    artifact_id = ""
    run_id = ""
    try:
        _project(client, name="lab-project", config=_molecular_config())
        refused = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        assert refused.status_code == 200, refused.text
        refused_id = refused.json()["run_id"]
        finished_refused = server.application.wait("lab-project", refused_id, timeout=90)
        assert finished_refused["state"] == "completed"
        empty = client.get(f"/projects/lab-project/runs/{refused_id}/stored")
        assert empty.status_code == 200 and empty.json()["artifacts"] == []
        started = client.post(
            "/projects/lab-project/runs",
            json={"problem": {"question": _QUESTION}, "execution": _execution()},
        )
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=90)
        assert finished["state"] == "completed", finished
        listed = client.get(f"/projects/lab-project/runs/{run_id}/stored")
        assert listed.status_code == 200, listed.text
        rows = listed.json()["artifacts"]
        assert len(rows) == 1 and rows[0]["kind"] == "structure"
        artifact_id = rows[0]["artifact_id"]
        detail = client.get(f"/projects/lab-project/runs/{run_id}/stored/{artifact_id}")
        assert detail.status_code == 200, detail.text
        document = detail.json()["document"]
        assert document["evidence_class"] == "synthetic_fixture"
        assert document["units"]["length"] == "angstrom"
        assert document["provenance"]["capability_id"] == CAPABILITY_ID
        assert "not empirical validity" in " ".join(document["limitations"])
        assert "sk-" not in detail.text
        assert client.get(f"/projects/lab-project/runs/{refused_id}/stored/{artifact_id}").status_code == 404
    finally:
        server.stop()
        client.close()
    if not artifact_id:
        return
    restarted, again = _server(tmp_path)
    try:
        detail = again.get(f"/projects/lab-project/runs/{run_id}/stored/{artifact_id}")
        assert detail.status_code == 200
        assert detail.json()["document"]["payload"]["formula"] == "H2O"
        assert detail.json()["document"]["content_fingerprint"]
    finally:
        restarted.stop()
        again.close()


def test_unsupported_bytes_download_as_text_and_secrets_are_not_returned(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=90)
        assert finished["state"] == "completed"
        store = server.application._manager("lab-project").runtime.store.artifacts
        plain = store.put(run_id, b"not a scientific document", media_type="text/plain", kind="log", producer="arc.test")
        secret = store.put(
            run_id,
            b"sk-abcdefghijklmnopqrstuvwxyz0123456789",
            media_type="text/plain",
            kind="log",
            producer="arc.test",
        )
        shown = client.get(f"/projects/lab-project/runs/{run_id}/stored/{plain.artifact_id}")
        assert shown.status_code == 200
        assert shown.json()["unsupported"] is True and shown.json()["document"] is None
        assert shown.json()["text"] == "not a scientific document"
        hidden = client.get(f"/projects/lab-project/runs/{run_id}/stored/{secret.artifact_id}")
        assert hidden.json()["text"] is None
        assert "sk-" not in hidden.text
        assert json.dumps(hidden.json()).find("sk-") == -1
    finally:
        server.stop()
        client.close()
