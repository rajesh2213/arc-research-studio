"""CLI against the local API. No live provider."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from cli.__main__ import main
from tests.agents.test_research_graph import _QUESTION
from tests.api.test_local_api import _literature_config, _project, _server

_RUN_ID = re.compile(r"run-[a-z0-9]{8,32}")


def _bind(monkeypatch, server) -> None:
    monkeypatch.setenv("ARC_API", f"http://127.0.0.1:{server.server_address[1]}")
    monkeypatch.setenv("ARC_LAUNCH_TOKEN", server.launch_token)


def _submitted_run_id(stdout: str) -> str:
    match = _RUN_ID.search(stdout)
    assert match is not None, f"CLI submit did not print a run id: {stdout!r}"
    return match.group(0)


def test_help_version_and_workspace_commands(tmp_path: Path, monkeypatch, capsys) -> None:
    assert main(["--help"]) == 0
    help_out = capsys.readouterr().out
                                                                          
    assert "  arc reproduce" not in help_out
    assert "Those names are refused" in help_out
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip()
    server, client = _server(tmp_path)
    try:
        _bind(monkeypatch, server)
        assert main(["workspaces", "create", "lab-project"]) == 0
        capsys.readouterr()
        assert main(["workspaces", "list", "--json"]) == 0
        listed = json.loads(capsys.readouterr().out)
        assert listed["projects"][0]["name"] == "lab-project"
        assert server.launch_token not in json.dumps(listed)
        assert main(["workspaces", "missing"]) == 2
        assert capsys.readouterr().err
    finally:
        server.stop()
        client.close()


def test_run_report_and_provider_commands(tmp_path: Path, monkeypatch, capsys) -> None:
    server, client = _server(tmp_path)
    try:
        _project(client, config=_literature_config())
        _bind(monkeypatch, server)
        capsys.readouterr()
        assert main(["run", "submit", "lab-project", "--question", _QUESTION]) == 0
        started = _submitted_run_id(capsys.readouterr().out)
        assert server.application.wait("lab-project", started, timeout=60)["lifecycle"] == "completed"
        assert main(["runs", "list", "lab-project", "--history"]) == 0
        assert started in capsys.readouterr().out
        assert main(["runs", "status", "lab-project", started, "--json"]) == 0
        status = json.loads(capsys.readouterr().out)
        assert status["lifecycle"] == "completed"
        assert main(["runs", "follow", "lab-project", started]) == 0
        capsys.readouterr()
        export = tmp_path / "report.md"
        assert main(["report", "lab-project", started, "--export", str(export)]) == 0
        text = export.read_text(encoding="utf-8")
        assert _QUESTION in text
        assert "objective achieved: no" in text.lower() or "Objective achieved: no" in text
        assert server.launch_token not in text
        assert main(["providers", "lab-project"]) == 0
        assert "connectivity_not_checked" in capsys.readouterr().out
        assert main(["providers", "lab-project", "test", "lab"]) == 0
        provider_probe = capsys.readouterr().out.lower()
        assert (
            "not been checked" in provider_probe
            or "no network check was needed" in provider_probe
            or "scripted provider" in provider_probe
        )
        assert main(["runs", "cancel", "lab-project", started]) == 0
        assert "completed" in capsys.readouterr().out
        assert main(["runs", "resume", "lab-project", started]) == 1
        assert "resumable" in capsys.readouterr().err.lower()
        assert main(["doctor"]) == 0
        doctor = capsys.readouterr().out
        assert "Python" in doctor and "experiment budget stays at zero" in doctor
        assert "optional tool docker:" in doctor
        assert server.launch_token not in doctor
        assert main(["doctor", "lab-project"]) == 0
        named = capsys.readouterr().out
        assert "credential store:" in named
        assert "configured credentials:" in named
        assert server.launch_token not in named
        # Doctor must never print secret values — only backend name + counts.
        assert "probe-value" not in named
        assert main(["capabilities", "lab-project"]) == 0
        assert "literature_review" in capsys.readouterr().out
        assert main(["runs", "status", "lab-project", "run-doesnotexist"]) == 1
        assert "no such run" in capsys.readouterr().err.lower()
    finally:
        server.stop()
        client.close()


def test_the_token_is_not_an_argument_and_ui_opens_the_local_page(monkeypatch, capsys) -> None:
    monkeypatch.delenv("ARC_LAUNCH_TOKEN", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["workspaces", "list"]) == 2
    assert "argument" not in capsys.readouterr().err
    seen: dict[str, object] = {}

    class Process:
        stdout = iter(["arc api listening on http://127.0.0.1:9\n", "ARC_LAUNCH_TOKEN=not-for-the-url\n"])

        def wait(self) -> int:
            return 0

        def terminate(self) -> None:
            return None

    def popen(argv, **kwargs):
        seen["argv"] = argv
        return Process()

    monkeypatch.setattr("cli.__main__.subprocess.Popen", popen)
    monkeypatch.setattr("cli.__main__.webbrowser.open", lambda url: seen.setdefault("url", url))
    monkeypatch.setenv("ARC_LAUNCH_TOKEN", "not-for-the-url")
    assert main(["ui", "arc-projects", "9"]) == 0
    argv = seen["argv"]
    assert isinstance(argv, list)
    assert "-m" in argv and "api" in argv
    assert "not-for-the-url" not in argv
    assert seen["url"] == "http://127.0.0.1:9/"
    assert "not-for-the-url" not in str(seen["url"])
    printed = capsys.readouterr().out
    assert printed.count("ARC_LAUNCH_TOKEN=") == 1
