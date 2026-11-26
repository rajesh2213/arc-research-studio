"""RP-01 report retrieval for a scripted literature run."""

from __future__ import annotations

import json
from pathlib import Path

from tests.agents.test_research_graph import _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server


def test_a_scripted_run_report_is_honest_and_survives_restart(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        run_id = started.json()["run_id"]
        assert server.application.wait("lab-project", run_id, timeout=60)["lifecycle"] == "completed"
        missing = client.get("/projects/lab-project/runs/run-doesnotexist/report")
        assert missing.status_code == 404
        unknown_project = client.get(f"/projects/missing-project/runs/{run_id}/report")
        assert unknown_project.status_code == 404
        first = client.get(f"/projects/lab-project/runs/{run_id}/report")
        assert first.status_code == 200, first.text
        report = first.json()["report"]
        assert report["kind"] == "unified_research_report"
        assert report["report_id"] == f"report-{run_id}"
        assert report["overview"]["question"] == _QUESTION
        assert report["research_outcome"]["objective_achieved"] is False
        assert report["research_outcome"]["disposition"] != "supported"
        assert report["run_completion"]["stop_reason"] == "no_actionable_tasks"
        assert "no_actionable_tasks" in json.dumps(report["research_outcome"])
        rendered = json.dumps(report["export"])
        assert "We propose low-rank adaptation." not in rendered
        assert report["hypotheses"]
        assert all(item["finding"] is False and item["disposition"] == "hypothesis" for item in report["hypotheses"])
        assert report["hypotheses"][0]["statement"]
        assert report["validation"]["evaluations"] == []
        assert report["validation"]["computations"] == []
        fingerprint = report["report_fingerprint"]
        source_ids = [item["source_id"] for item in report["sources"]]
        assert "lora_2021" in source_ids or any(item.get("paper_id") == "lora_2021" for item in report["sources"])
        assert all(item["text_included"] is False for item in report["sources"])
        assert report["provenance"]["full_reproducibility"] is False
        assert report["provenance"]["checkpoint_id"]
    finally:
        server.stop()
        client.close()

    restarted, again = _server(tmp_path)
    try:
        second = again.get(f"/projects/lab-project/runs/{run_id}/report")
        assert second.status_code == 200, second.text
        restored = second.json()["report"]
        assert restored["report_id"] == f"report-{run_id}"
        assert restored["report_fingerprint"] == fingerprint
        assert [item["source_id"] for item in restored["sources"]] == source_ids
        assert restored["research_outcome"]["disposition"] == report["research_outcome"]["disposition"]
    finally:
        restarted.stop()
        again.close()
