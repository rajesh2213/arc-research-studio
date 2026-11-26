"""The local API serves the built interface and still requires the launch token for API routes."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

from api.http import LocalServer
from tests.api.test_local_api import _literature_config, _project, _server

_UI = Path(__file__).resolve().parents[2] / "ui" / "src"


def test_the_interface_is_served_without_a_token_and_the_api_is_not(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        page = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/", timeout=5)
        assert page.status_code == 200
        assert "text/html" in page.headers["content-type"]
        assert "<title>ARC</title>" in page.text or "ARC" in page.text
        assert server.launch_token not in page.text
        assert "access-control-allow-origin" not in {key.lower() for key in page.headers}
        script = _asset(page.text)
        asset = httpx.get(f"http://127.0.0.1:{server.server_address[1]}{script}", timeout=5)
        assert asset.status_code == 200
        assert server.launch_token not in asset.text
        blocked = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/projects", timeout=5)
        assert blocked.status_code == 401 and blocked.json()["error"]["code"] == "token_required"
        foreign = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/", headers={"Host": "evil.example"}, timeout=5)
        assert foreign.status_code == 403
        opened = client.get("/health")
        assert opened.status_code == 200
    finally:
        server.stop()
        client.close()


def test_the_interface_source_does_not_call_backend_python_or_execution_endpoints() -> None:
    sources = [path for path in _UI.rglob("*.ts*") if path.is_file() and ".test." not in path.name]
    text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    assert "develop_methods" not in text
    assert "experiment_execution_budget" not in text
    assert 'from "api' not in text
    assert "from 'api" not in text
    assert "subprocess" not in text
    assert "child_process" not in text
    assert "__import__(" not in text
    assert "PythonShell" not in text
    assert "/execution/grant" not in text
    assert "/execution/start" not in text
    assert 'fetch("/python' not in text and "fetch('/python" not in text
    assert "reproduce_experiment" not in text
    visualize = (_UI / "visualize.tsx").read_text(encoding="utf-8")
    assert "0.9572" not in visualize
    assert "18.015" not in visualize
    assert "sk-" not in visualize


def test_the_first_overview_reads_succeed_together(tmp_path: Path) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        port = server.server_address[1]
        token = server.launch_token
        paths = [
            "/projects/lab-project",
            "/projects/lab-project/capabilities",
            "/projects/lab-project/providers",
            "/projects/lab-project/runs",
        ]

        def read(path: str) -> int:
            response = httpx.get(
                f"http://127.0.0.1:{port}{path}",
                headers={"Authorization": f"Bearer {token}", "Origin": f"http://127.0.0.1:{port}"},
                timeout=60,
            )
            return response.status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert list(pool.map(read, paths)) == [200, 200, 200, 200]
    finally:
        server.stop()
        client.close()


def test_a_missing_bundle_does_not_become_an_api_route(tmp_path: Path) -> None:
    from api.application import LocalApplication

    application = LocalApplication(tmp_path / "projects")
    server = LocalServer(application, ui_root=tmp_path / "missing")
    server.serve_in_thread()
    try:
        page = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/", timeout=5)
        assert page.status_code == 404
        assert server.launch_token not in page.text
        blocked = httpx.get(f"http://127.0.0.1:{server.server_address[1]}/projects", timeout=5)
        assert blocked.status_code == 401
    finally:
        server.stop()


def _asset(page: str) -> str:
    marker = 'src="'
    start = page.find(marker)
    assert start > 0
    rest = page[start + len(marker) :]
    return rest.split('"', 1)[0]
