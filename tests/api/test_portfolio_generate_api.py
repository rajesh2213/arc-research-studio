"""M2 — portfolio generate HTTP API (scripted providers)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from api.application import LocalApplication
from api.http import LocalServer, ROUTE_CATALOG
from config.lab_profile import LAB_MODEL, LAB_PROVIDER


def _hyp(statement: str = "Noise-aware reranking helps.") -> dict:
    return {
        "statement": statement,
        "rationale": "Prior work suggests calibration gaps.",
        "assumptions": ["Labels stable"],
        "success_criteria": ["Recall improves"],
        "failure_criteria": ["No change"],
        "expected_information_gain_band": "medium",
        "information_gain_rationale": "Discriminates approaches",
        "uncertainty_notes": "Noise model unknown",
        "resource_estimate": {"effort": "low"},
    }


def _generated() -> dict:
    return {
        "decision": "portfolio_generated",
        "rationale": "Competing directions.",
        "clarification_questions": [],
        "hypotheses": [_hyp("A"), _hyp("B"), _hyp("C")],
    }


@pytest.fixture()
def server(tmp_path: Path):
    app = LocalApplication(
        tmp_path,
        scripts={(LAB_PROVIDER, LAB_MODEL): [_generated(), _generated()]},
    )
    app.create_project({"name": "demo", "profile": "lab"})
    srv = LocalServer(app, host="127.0.0.1", port=0)
    srv.serve_in_thread()
    yield srv
    srv.stop()


def _headers(server: LocalServer, *, idem: str | None = None) -> dict[str, str]:
    headers = {
        "Authorization": f"Bearer {server.launch_token}",
        "Content-Type": "application/json",
        "Origin": f"http://127.0.0.1:{server.server_port}",
        "X-ARC-CSRF": server.launch_token,
    }
    if idem:
        headers["Idempotency-Key"] = idem
    return headers


def _req(server: LocalServer, method: str, path: str, body: dict | None = None, *, idem: str | None = None):
    import urllib.error
    import urllib.request

    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(
        f"http://127.0.0.1:{server.server_port}{path}",
        data=data,
        headers=_headers(server, idem=idem),
        method=method,
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        payload = json.loads(exc.read().decode("utf-8"))
        return exc.code, payload


def test_portfolio_generate_route_catalogued() -> None:
    assert (
        "POST /projects/{name}/programs/{program_id}/architect/portfolio/generate"
        in ROUTE_CATALOG
    )


def test_portfolio_generate_and_replay(server: LocalServer) -> None:
    status, prog = _req(
        server,
        "POST",
        "/projects/demo/programs",
        {
            "title": "Portfolio gen",
            "objective": "Improve retrieval under noise",
            "status": "active",
        },
    )
    assert status == 200, prog
    program_id = prog["program"]["program_id"]
    path = f"/projects/demo/programs/{program_id}/architect/portfolio/generate"

    status, body = _req(server, "POST", path, {}, idem="gen-1")
    assert status == 200, body
    assert body["decision"] == "portfolio_generated"
    assert len(body["hypotheses"]) == 3
    assert body["portfolio_id"].startswith("hport-")
    assert body["idempotent_replay"] is False

    status2, replay = _req(server, "POST", path, {}, idem="gen-1")
    assert status2 == 200, replay
    assert replay["idempotent_replay"] is True
    assert replay["generation_id"] == body["generation_id"]
    assert [h["hypothesis_id"] for h in replay["hypotheses"]] == [
        h["hypothesis_id"] for h in body["hypotheses"]
    ]

    status3, missing = _req(server, "POST", path, {})
    assert status3 == 400
    assert missing["error"]["code"] == "invalid_request"
