"""API-01 contract tests against a scripted local runtime. No network provider is called."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from api.application import LocalApplication
from api.http import ROUTE_CATALOG, LocalServer
from credentials.management import CredentialManager
from credentials.store import InMemoryCredentialStore
from tests.agents.test_research_graph import _QUESTION
from tests.runtime.test_runtime_composition import _Literature, _answers, _config
from tools.executor import ToolDependencies

_SECRET = "sk-test-secret-value-not-a-real-key"


def _client(server: LocalServer) -> httpx.Client:
    port = server.server_address[1]
    return httpx.Client(
        base_url=f"http://127.0.0.1:{port}",
        timeout=30,
        headers={"Authorization": f"Bearer {server.launch_token}"},
    )


def _server(tmp_path: Path, **kwargs: Any) -> tuple[LocalServer, httpx.Client]:
    application = LocalApplication(
        tmp_path / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        scripts={("lab", "local-7b"): _answers()},
        **kwargs,
    )
    server = LocalServer(application)
    server.serve_in_thread()
    return server, _client(server)


def _project(client: httpx.Client, name: str = "lab-project", config: Any = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": name}
    if config is not None:
        payload["config"] = config
    response = client.post("/projects", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def _literature_config() -> dict[str, Any]:
    return _config().model_dump(mode="json")


def test_health_ready_routes_and_shutdown(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        health = client.get("/health")
        ready = client.get("/ready")
        routes = client.get("/routes")
        assert health.status_code == 200 and health.json()["status"] == "ok"
        assert health.json()["bind"] == "127.0.0.1"
        assert ready.status_code == 200 and ready.json()["ready"] is True
        assert "POST /projects/{name}/runs" in routes.json()["routes"]
        assert "develop_methods" not in routes.text and "reproduce" not in routes.text
        assert set(routes.json()["routes"]) == set(ROUTE_CATALOG)
    finally:
        server.stop()
        client.close()
    with httpx.Client(timeout=2) as closed:
        try:
            closed.get(f"http://127.0.0.1:{server.server_address[1]}/health")
        except httpx.HTTPError:
            return
        raise AssertionError("the server still accepted a connection after shutdown")


def test_projects_validate_names_and_configuration(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        created = _project(client, config=_literature_config())
        assert created["name"] == "lab-project" and created["fingerprint"]
        again = client.post("/projects", json={"name": "lab-project"})
        assert again.status_code == 409 and again.json()["error"]["code"] == "project_exists"
        invalid = client.post("/projects", json={"name": "../escape"})
        assert invalid.status_code == 400 and "name" in invalid.json()["error"]["fields"]
        missing = client.get("/projects/missing-project")
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "unknown_project"
        opened = client.get("/projects/lab-project")
        assert opened.status_code == 200 and opened.json()["fingerprint"] == created["fingerprint"]
        listed = client.get("/projects")
        assert [item["name"] for item in listed.json()["projects"]] == ["lab-project"]
        budget = _literature_config()
        budget["budgets"]["experiment_execution_budget"] = 1
        refused = client.post("/projects", json={"name": "other-project", "config": budget})
        assert refused.status_code == 400 and refused.json()["error"]["code"] == "invalid_config"
    finally:
        server.stop()
        client.close()


def test_a_scripted_run_uses_the_runtime_and_exposes_lifecycle(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": _QUESTION}})
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]
        finished = server.application.wait("lab-project", run_id, timeout=60)
        assert finished["state"] == "completed" and finished["lifecycle"] == "completed"
        status = client.get(f"/projects/lab-project/runs/{run_id}")
        assert status.json()["state"] == "completed"
        report = client.get(f"/projects/lab-project/runs/{run_id}/report")
        assert report.status_code == 200
        assert report.json()["stored"]["question"] == _QUESTION
        assert report.json()["report"]["kind"] == "unified_research_report"
        assert report.json()["report"]["research_outcome"]["objective_achieved"] is False
        events = client.get(f"/projects/lab-project/runs/{run_id}/events")
        assert events.status_code == 200 and events.json()["events"]
        artifacts = client.get(f"/projects/lab-project/runs/{run_id}/artifacts")
        assert artifacts.status_code == 200
        missing_artifact = client.get(f"/projects/lab-project/runs/{run_id}/artifacts/hypothesis/not-stored")
        assert missing_artifact.status_code == 404 and missing_artifact.json()["error"]["code"] == "unknown_artifact"
        listed_runs = client.get("/projects/lab-project/runs")
        assert listed_runs.status_code == 200
        assert run_id not in [item["run_id"] for item in listed_runs.json()["runs"]]
        cancelled = client.post(f"/projects/lab-project/runs/{run_id}/cancel")
        assert cancelled.status_code == 200 and cancelled.json()["state"] == "completed"
        assert cancelled.json()["lifecycle"] == "completed"
        resume = client.post(f"/projects/lab-project/runs/{run_id}/resume", json={})
        assert resume.status_code == 409 and resume.json()["error"]["code"] == "not_recoverable"
        approval = client.post(
            f"/projects/lab-project/runs/{run_id}/approvals",
            json={"action_id": "act-1", "action_type": "checkpoint", "decision": "approved", "decision_id": "decision-api-1"},
        )
        assert approval.status_code == 409 and approval.json()["error"]["code"] == "not_recoverable"
        capabilities = client.get("/projects/lab-project/capabilities")
        assert capabilities.json()["enabled"] == ["literature_review"]
        providers = client.get("/projects/lab-project/providers")
        assert providers.json()["providers"][0]["credential"] is None
        assert "Traceback" not in report.text
    finally:
        server.stop()
        client.close()


def test_cancel_resume_and_approval_use_the_run_manager(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        missing = client.post("/projects/lab-project/runs/run-missing01/cancel")
        assert missing.status_code == 404
        client.post("/projects", json={"name": "lab-project", "config": _literature_config()})
        unknown = client.post("/projects/lab-project/runs/run-missing01/cancel")
        assert unknown.status_code == 404 and unknown.json()["error"]["code"] == "unknown_run"
        resume = client.post("/projects/lab-project/runs/run-missing01/resume", json={})
        assert resume.status_code == 404
        approval = client.post(
            "/projects/lab-project/runs/run-missing01/approvals",
            json={"action_id": "act-1", "action_type": "experiment_execution", "decision": "approved", "decision_id": "decision-api-1"},
        )
        assert approval.status_code == 404
        malformed = client.post("/projects/lab-project/runs", json={"question": _QUESTION})
        assert malformed.status_code == 400 and malformed.json()["error"]["code"] == "invalid_request"
        assert "sk-" not in malformed.text
    finally:
        server.stop()
        client.close()


def test_local_host_origin_and_payload_limits(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        foreign_host = client.get("/health", headers={"Host": "evil.example"})
        assert foreign_host.status_code == 403 and foreign_host.json()["error"]["code"] == "host_not_local"
        foreign_origin = client.get("/health", headers={"Origin": "http://evil.example"})
        assert foreign_origin.status_code == 403 and foreign_origin.json()["error"]["code"] == "origin_not_local"
        local_origin = client.get("/health", headers={"Origin": "http://127.0.0.1"})
        assert local_origin.status_code == 200
        assert "access-control-allow-origin" not in {key.lower() for key in local_origin.headers}
        oversized = client.post("/projects", content=b'{"name":"x"}' + b" " * 300_000, headers={"Content-Type": "application/json"})
        assert oversized.status_code == 413
        blocked = client.post("/develop_methods", json={"problem": {}})
        assert blocked.status_code == 404 and blocked.json()["error"]["code"] == "not_an_endpoint"
        registry = client.post("/projects/lab-project/verify_mathematics", json={})
        assert registry.status_code == 404 and registry.json()["error"]["code"] == "not_an_endpoint"
    finally:
        server.stop()
        client.close()


def test_credentials_are_write_only(tmp_path: Path) -> None:
    store = InMemoryCredentialStore()
    server, client = _server(tmp_path, credential_manager=CredentialManager(store))
    try:
        stored = client.post("/credentials", json={"reference": "openai.local", "secret": _SECRET})
        assert stored.status_code == 200, stored.text
        body = stored.json()
        assert body["ok"] is True and body["reference"] == "openai.local"
        assert _SECRET not in stored.text
        listed = client.get("/credentials")
        assert _SECRET not in listed.text
        assert listed.json()["credentials"][0]["configured"] is True
        status = client.get("/credentials/openai.local")
        assert status.json()["configured"] is True and _SECRET not in status.text
        replaced = client.post("/credentials", json={"reference": "openai.local", "secret": _SECRET + "-next", "replace": True})
        assert replaced.json()["replaced"] is True and _SECRET not in replaced.text
        removed = client.delete("/credentials/openai.local")
        assert removed.json()["deleted"] is True
        assert store.contains("openai.local") is False
    finally:
        server.stop()
        client.close()


def test_method_development_goes_through_the_stage_and_not_a_direct_endpoint(tmp_path: Path, monkeypatch: Any) -> None:
    calls: list[str] = []

    def _stage(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("stage")
        from agents.method_stage import unavailable_stage

        return unavailable_stage(kwargs.get("config") or args[1], "authorization_missing")

    def _direct(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append("direct")
        return {}

    monkeypatch.setattr("agents.research_graph.run_method_stage", _stage)
    monkeypatch.setattr("agents.method_development.develop_methods", _direct)
    monkeypatch.setattr("agents.method_development.reproduce", _direct)
    from agents.method_stage import MethodStageConfig
    from science.expression_candidates import ExpressionModelCapability
    from science.expression_seeding import ExpressionSeeding

    config = _literature_config()
    config["permissions"]["capability_classes"] = ["literature", "method_development"]
    config["permissions"]["execution_classes"] = ["in_process_registered"]
    config["capabilities"]["enabled"] = [
        "literature_review",
        "method_development:physics:c1_expression_linear_in_parameters",
    ]
    method = MethodStageConfig(capability=ExpressionModelCapability(), seeding=ExpressionSeeding())
    application = LocalApplication(
        tmp_path / "projects",
        tool_registry=_Literature().registry(),
        tool_dependencies=ToolDependencies(retrieval_facade=object(), graph_repository=object()),
        scripts={("lab", "local-7b"): [*_answers(), *_answers(), *_answers()]},
        method_capabilities=(method,),
    )
    server = LocalServer(application)
    server.serve_in_thread()
    client = _client(server)
    try:
        _project(client, config=config)
        started = client.post(
            "/projects/lab-project/runs",
            json={"problem": {"question": _QUESTION, "domain": "physics", "investigation": ["method_development"]}},
        )
        assert started.status_code == 200, started.text
        finished = server.application.wait("lab-project", started.json()["run_id"], timeout=60)
        assert finished["state"] in {"completed", "limited", "failed", "rejected", "cancelled"}
        assert "stage" in calls
        assert "direct" not in calls
        blocked = client.post("/reproduce", json={})
        assert blocked.status_code == 404
        dumped = json.dumps(client.get("/routes").json())
        assert "develop_methods" not in dumped and "reproduce" not in dumped
    finally:
        server.stop()
        client.close()
