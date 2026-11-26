"""RL-05 explicit ``arc workspaces upgrade`` CLI.

Uses disposable synthetic_schema_history_fixture databases only (v2 downgraded
to the recorded v1 layout). Not a previous-release store.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from agents.research_refinement import RefinementPolicy
from cli.__main__ import main
from config.workspace import init_workspace, validate_config
from persistence.schema import METADATA_TABLE, STORE_SCHEMA_VERSION
from persistence.workspace_store import open_workspace_store
from runtime.compose import compose_runtime


_POLICY = RefinementPolicy().model_dump()
_QUESTION = "Compare LoRA and QLoRA"


def _workspace(root: Path):
    root.parent.mkdir(parents=True, exist_ok=True)
    return init_workspace(root, validate_config({"schema_version": 1, "budgets": {"max_model_calls": 4}}))


def _downgrade_to_v1(database: Path) -> None:
    """synthetic_schema_history_fixture: recorded v1 layout, not a prior release DB."""
    connection = sqlite3.connect(database)
    try:
        for table in (
            "research_decisions",
            "research_method_records",
            "research_reports",
            "research_protocol_records",
        ):
            connection.execute(f"DROP TABLE IF EXISTS {table}")
        connection.execute("DROP INDEX IF EXISTS uq_research_run_events_sequence")
        connection.execute("ALTER TABLE research_run_events DROP COLUMN sequence")
        connection.execute("DROP TABLE IF EXISTS research_stored_artifacts")
        connection.execute(f"UPDATE {METADATA_TABLE} SET value = '1' WHERE key = 'schema_version'")
        connection.commit()
    finally:
        connection.close()


def _seed_outdated(root: Path) -> Path:
    workspace = _workspace(root)
    run_id = "run-a1b2c3d4e5f64780"
    with open_workspace_store(workspace.root) as store:
        service = store.persistence()
        service.begin_run(
            run_id=run_id,
            question=_QUESTION,
            configuration=service.run_configuration(_POLICY),
            stage="plan",
        )
        database = store.database_path
    _downgrade_to_v1(database)
    return workspace.root


def test_help_lists_workspaces_upgrade(capsys) -> None:
    assert main(["--help"]) == 0
    text = capsys.readouterr().out
    assert "arc workspaces upgrade PATH [--yes]" in text
    compact = " ".join(text.replace("`", "").split())
    assert "never runs during arc ui" in compact


def test_upgrade_without_yes_refuses_on_non_tty(tmp_path: Path, monkeypatch, capsys) -> None:
    root = _seed_outdated(tmp_path / "ws")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["workspaces", "upgrade", str(root)]) == 2
    err = capsys.readouterr().err
    assert "confirmation" in err.lower()
    assert list(root.joinpath(".arc").glob("*.backup")) == []


def test_upgrade_with_yes_migrates_and_reports_backup(tmp_path: Path, capsys) -> None:
    root = _seed_outdated(tmp_path / "ws")
    assert main(["workspaces", "upgrade", str(root), "--yes", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "upgraded"
    assert payload["previous_version"] == 1
    assert payload["resulting_version"] == STORE_SCHEMA_VERSION
    assert payload["backup_path"]
    assert Path(payload["backup_path"]).is_file()
    assert len(payload["backup_sha256"]) == 64
    with open_workspace_store(root, create=False, upgrade=False) as store:
        assert store.schema_version == STORE_SCHEMA_VERSION
        assert store.repository.get_run("run-a1b2c3d4e5f64780")["lifecycle"] == "running"


def test_upgrade_when_already_current_is_noop(tmp_path: Path, capsys) -> None:
    workspace = _workspace(tmp_path / "ws")
    with open_workspace_store(workspace.root) as store:
        assert store.schema_version == STORE_SCHEMA_VERSION
    assert main(["workspaces", "upgrade", str(workspace.root), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["upgrade_required"] is False
    assert payload["current_version"] == STORE_SCHEMA_VERSION
    assert list(workspace.root.joinpath(".arc").glob("*.backup")) == []


def test_repeat_upgrade_after_success_is_idempotent(tmp_path: Path, capsys) -> None:
    """synthetic fixture only — not previous-release evidence."""
    root = _seed_outdated(tmp_path / "ws")
    assert main(["workspaces", "upgrade", str(root), "--yes", "--json"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "upgraded"
    assert main(["workspaces", "upgrade", str(root), "--yes", "--json"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second.get("status") in {"already_current", None} or second.get("upgrade_required") is False
    assert second.get("current_version") == STORE_SCHEMA_VERSION or second.get("resulting_version") == STORE_SCHEMA_VERSION


def test_backup_integrity_and_restore_helpers(tmp_path: Path) -> None:
    from persistence.workspace_upgrade import restore_workspace_from_backup, verify_backup_integrity, upgrade_workspace

    root = _seed_outdated(tmp_path / "ws")
    result = upgrade_workspace(root, confirmed=True)
    assert result.status == "upgraded"
    assert result.backup_path and result.backup_sha256
    verified = verify_backup_integrity(result.backup_path, expected_sha256=result.backup_sha256)
    assert verified["ok"] is True
    restored = restore_workspace_from_backup(
        root,
        result.backup_path,
        confirmed=True,
        expected_sha256=result.backup_sha256,
    )
    assert restored["status"] == "restored"
    assert restored["upgrade_still_required"] is True
                                                    
    with pytest.raises(Exception, match="upgrade=True"):
        compose_runtime(root)


def test_interactive_yes_confirms_upgrade(tmp_path: Path, monkeypatch, capsys) -> None:
    root = _seed_outdated(tmp_path / "ws")
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "YES")
    assert main(["workspaces", "upgrade", str(root)]) == 0
    out = capsys.readouterr().out
    assert "Upgraded store" in out
    assert "backup:" in out


def test_compose_still_refuses_outdated_store_without_cli_upgrade(tmp_path: Path) -> None:
    root = _seed_outdated(tmp_path / "ws")
    with pytest.raises(Exception, match="upgrade=True"):
        compose_runtime(root)


def test_ui_command_does_not_accept_upgrade_flags(monkeypatch, capsys) -> None:
    """``arc ui`` remains a launcher; upgrade is a separate workspaces subcommand."""
    seen: dict[str, object] = {}

    class Process:
        stdout = iter(["arc api listening on http://127.0.0.1:9\n", "ARC_LAUNCH_TOKEN=token\n"])

        def wait(self) -> int:
            return 0

        def terminate(self) -> None:
            return None

    def popen(argv, **kwargs):
        seen["argv"] = argv
        return Process()

    monkeypatch.setattr("cli.__main__.subprocess.Popen", popen)
    monkeypatch.setattr("cli.__main__.webbrowser.open", lambda url: None)
    monkeypatch.setenv("ARC_LAUNCH_TOKEN", "token")
    assert main(["ui", "arc-projects", "9"]) == 0
    argv = seen["argv"]
    assert isinstance(argv, list)
    assert "upgrade" not in argv
    assert "--yes" not in argv
