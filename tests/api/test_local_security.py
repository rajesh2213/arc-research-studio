"""API-02: launch token, CSRF, Host, Origin, and explicit non-loopback bind."""

from __future__ import annotations

import io
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

from api.errors import ApiError
from api.http import LocalServer
from api.security import resolve_bind
from credentials.management import CredentialManager
from credentials.redaction import redact
from credentials.store import InMemoryCredentialStore
from tests.api.test_local_api import _SECRET, _client, _literature_config, _project, _server

_ROOT = Path(__file__).resolve().parents[2]


def test_each_launch_has_its_own_token_and_tokenless_requests_are_refused(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    other = LocalServer(_server_application(tmp_path / "other"))
    try:
        assert server.launch_token != other.launch_token
        assert len(server.launch_token) >= 32
        missing = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/health", timeout=5)
        assert missing.status_code == 401 and missing.json()["error"]["code"] == "token_required"
        assert server.launch_token not in missing.text
        invalid = httpx.get(
            f"http://127.0.0.1:{server.server_address[1]}/projects",
            headers={"Authorization": "Bearer not-this-launch"},
            timeout=5,
        )
        assert invalid.status_code == 401 and invalid.json()["error"]["code"] == "token_invalid"
        malformed = httpx.get(
            f"http://127.0.0.1:{server.server_address[1]}/health",
            headers={"Authorization": f"Token {server.launch_token}"},
            timeout=5,
        )
        assert malformed.status_code == 401 and malformed.json()["error"]["code"] == "token_invalid"
        foreign = httpx.get(
            f"http://127.0.0.1:{server.server_address[1]}/health",
            headers={"Authorization": f"Bearer {other.launch_token}"},
            timeout=5,
        )
        assert foreign.status_code == 401 and foreign.json()["error"]["code"] == "token_invalid"
        health = client.get("/health")
        assert health.status_code == 200
        assert server.launch_token not in health.text
        assert "access-control-allow-origin" not in {key.lower() for key in health.headers}
        assert redact(server.launch_token) == "<redacted>"
        server.expire_launch_token()
        expired = client.get("/health")
        assert expired.status_code == 401 and expired.json()["error"]["code"] == "token_expired"
        assert server.launch_token not in expired.text
    finally:
        server.stop()
        client.close()
        other.server_close()


def test_browser_requests_need_a_local_origin_and_csrf_on_changes(tmp_path: Path) -> None:
    store = InMemoryCredentialStore()
    server, client = _server(tmp_path, credential_manager=CredentialManager(store))
    token = server.launch_token
    browser = {"Origin": "http://127.0.0.1", "X-ARC-CSRF": token}
    try:
        blocked = client.post("/projects", json={"name": "lab-project", "config": _literature_config()}, headers={"Origin": "http://127.0.0.1"})
        assert blocked.status_code == 403 and blocked.json()["error"]["code"] == "csrf_required"
        assert client.get("/projects").json()["projects"] == []
        forged = client.post(
            "/projects",
            json={"name": "lab-project"},
            headers={"Origin": "http://evil.example", "X-ARC-CSRF": token},
        )
        assert forged.status_code == 403 and forged.json()["error"]["code"] == "origin_not_local"
        wrong = client.post(
            "/projects",
            json={"name": "lab-project"},
            headers={"Origin": "http://127.0.0.1", "X-ARC-CSRF": "not-the-launch-token"},
        )
        assert wrong.status_code == 403 and wrong.json()["error"]["code"] == "csrf_invalid"
        created = client.post("/projects", json={"name": "lab-project", "config": _literature_config()}, headers=browser)
        assert created.status_code == 200, created.text
        refused_run = client.post(
            "/projects/lab-project/runs",
            json={"problem": {"question": "Compare LoRA and QLoRA"}},
            headers={"Origin": "http://localhost"},
        )
        assert refused_run.status_code == 403 and refused_run.json()["error"]["code"] == "csrf_required"
        assert client.get("/projects/lab-project/runs").json()["runs"] == []
        started = client.post(
            "/projects/lab-project/runs",
            json={"problem": {"question": "Compare LoRA and QLoRA"}},
            headers=browser,
        )
        assert started.status_code == 200, started.text
        run_id = started.json()["run_id"]
        server.application.wait("lab-project", run_id, timeout=60)
        cancel = client.post(f"/projects/lab-project/runs/{run_id}/cancel", headers={"Origin": "http://127.0.0.1"})
        assert cancel.status_code == 403 and cancel.json()["error"]["code"] == "csrf_required"
        allowed_cancel = client.post(f"/projects/lab-project/runs/{run_id}/cancel", headers=browser)
        assert allowed_cancel.status_code == 200 and allowed_cancel.json()["lifecycle"] == "completed"
        resume = client.post(
            f"/projects/lab-project/runs/{run_id}/resume",
            json={},
            headers={"Origin": "http://127.0.0.1", "X-ARC-CSRF": "not-the-launch-token"},
        )
        assert resume.status_code == 403 and resume.json()["error"]["code"] == "csrf_invalid"
        approved = client.post(
            f"/projects/lab-project/runs/{run_id}/approvals",
            json={"action_id": "act-1", "action_type": "checkpoint", "decision": "approved", "decision_id": "decision-api-2"},
            headers=browser,
        )
        assert approved.status_code == 409 and approved.json()["error"]["code"] == "not_recoverable"
        secret_blocked = client.post(
            "/credentials",
            json={"reference": "openai.local", "secret": _SECRET},
            headers={"Origin": "http://127.0.0.1"},
        )
        assert secret_blocked.status_code == 403
        assert store.contains("openai.local") is False
        stored = client.post("/credentials", json={"reference": "openai.local", "secret": _SECRET}, headers=browser)
        assert stored.status_code == 200 and _SECRET not in stored.text and token not in stored.text
        delete_blocked = client.delete("/credentials/openai.local", headers={"Origin": "http://127.0.0.1"})
        assert delete_blocked.status_code == 403 and store.contains("openai.local") is True
        removed = client.delete("/credentials/openai.local", headers=browser)
        assert removed.status_code == 200 and store.contains("openai.local") is False
        plain = client.post("/projects", json={"name": "cli-project"})
        assert plain.status_code == 200
    finally:
        server.stop()
        client.close()
        _assert_token_absent(tmp_path, token)


def test_host_checks_reject_a_rebinding_name(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        foreign = client.get("/health", headers={"Host": "evil.example"})
        assert foreign.status_code == 403 and foreign.json()["error"]["code"] == "host_not_local"
        local = client.get("/health", headers={"Host": "localhost"})
        assert local.status_code == 200
    finally:
        server.stop()
        client.close()


def test_non_loopback_bind_is_opt_in_and_still_requires_the_token(tmp_path: Path) -> None:
    application = _server_application(tmp_path)
    with pytest.raises(ApiError) as wildcard:
        LocalServer(application, host="0.0.0.0", allow_remote=True)
    assert wildcard.value.code == "bind_not_allowed"
    with pytest.raises(ApiError) as quiet:
        LocalServer(application, host="192.0.2.10", allow_remote=False)
    assert quiet.value.code == "bind_not_allowed"
    decision = resolve_bind("192.0.2.10", allow_remote=True)
    assert decision.warning is not None
    assert "Other devices on this network" in decision.warning
    assert "does not make that exposure safe" in decision.warning

    server = LocalServer(application, host="127.0.0.2", allow_remote=True)
    assert server.bind_warning is not None and "127.0.0.2" in server.bind_warning
    server.serve_in_thread()
    try:
        base = f"http://127.0.0.2:{server.server_address[1]}"
        missing = httpx.get(f"{base}/health", timeout=5)
        assert missing.status_code == 401 and missing.json()["error"]["code"] == "token_required"
        rebound = httpx.get(
            f"{base}/health",
            headers={"Host": "127.0.0.1", "Authorization": f"Bearer {server.launch_token}"},
            timeout=5,
        )
        assert rebound.status_code == 403 and rebound.json()["error"]["code"] == "host_not_local"
        accepted = httpx.get(f"{base}/health", headers={"Authorization": f"Bearer {server.launch_token}"}, timeout=5)
        assert accepted.status_code == 200
        assert "access-control-allow-origin" not in {key.lower() for key in accepted.headers}
        crossed = httpx.get(
            f"{base}/health",
            headers={"Authorization": f"Bearer {server.launch_token}", "Origin": "http://127.0.0.1"},
            timeout=5,
        )
        assert crossed.status_code == 403 and crossed.json()["error"]["code"] == "origin_not_local"
    finally:
        server.stop()


def test_the_launcher_prints_a_new_token_and_does_not_store_it(tmp_path: Path) -> None:
    first_token, first_error = _launch(tmp_path / "one")
    second_token, second_error = _launch(tmp_path / "two")
    warned_token, warned_error = _launch(tmp_path / "three", "--bind", "127.0.0.2")
    assert first_token != second_token
    assert first_token not in first_error and second_token not in second_error
    assert "WARNING" not in first_error
    assert "Other devices on this network" in warned_error
    assert warned_token not in warned_error
    assert first_token.encode() not in _tree_bytes(tmp_path)


def test_responses_and_logs_do_not_contain_the_launch_token(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    token = server.launch_token
    buffer = io.StringIO()
    handler = logging.StreamHandler(buffer)
    logging.getLogger().addHandler(handler)
    try:
        _project(client, config=_literature_config())
        started = client.post("/projects/lab-project/runs", json={"problem": {"question": "Compare LoRA and QLoRA"}})
        run_id = started.json()["run_id"]
        server.application.wait("lab-project", run_id, timeout=60)
        report = client.get(f"/projects/lab-project/runs/{run_id}/report")
        events = client.get(f"/projects/lab-project/runs/{run_id}/events")
        listed = client.get("/credentials")
        assert token not in report.text
        assert token not in events.text
        assert token not in listed.text
        assert "Traceback" not in report.text
        assert token not in buffer.getvalue()
    finally:
        logging.getLogger().removeHandler(handler)
        server.stop()
        client.close()
        _assert_token_absent(tmp_path, token)


def _launch(directory: Path, *extra: str) -> tuple[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONPATH"] = str(_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, "-m", "api", str(directory), "0", *extra],
        cwd=_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    output_lines: list[str] = []
    error_parts: list[str] = []

    def _read_output() -> None:
        assert proc.stdout is not None
        output_lines.extend(proc.stdout)

    def _read_error() -> None:
        assert proc.stderr is not None
        error_parts.append(proc.stderr.read())

    threads = [threading.Thread(target=_read_output), threading.Thread(target=_read_error)]
    for thread in threads:
        thread.start()
    try:
                                                                            
                                                                                 
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if any(line.startswith("ARC_LAUNCH_TOKEN=") for line in output_lines):
                break
            if proc.poll() is not None:
                break
            time.sleep(0.05)
        proc.terminate()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(10)
        for thread in threads:
            thread.join(5)
    error = "".join(error_parts)
    line = next((item.strip() for item in output_lines if item.startswith("ARC_LAUNCH_TOKEN=")), "")
    assert line, error or "".join(output_lines)
    return line.split("=", 1)[1].strip(), error


def _server_application(root: Path):
    from api.application import LocalApplication

    return LocalApplication(root)


def _assert_token_absent(root: Path, token: str) -> None:
    assert token.encode() not in _tree_bytes(root)


def _tree_bytes(root: Path) -> bytes:
    found = []
    for path in root.rglob("*"):
        if path.is_file():
            found.append(path.read_bytes())
    return b"\n".join(found)
