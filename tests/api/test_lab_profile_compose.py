from __future__ import annotations

from pathlib import Path

from api.application import LocalApplication
from config.lab_profile import invent_lab_profile_config, lab_profile_config, seed_invent_lab_workspace
from config.workspace import init_workspace, validate_config


def test_lab_profile_lists_runs_without_preloaded_scripts(tmp_path: Path) -> None:
    app = LocalApplication(tmp_path)
    init_workspace(tmp_path / "demo", validate_config(lab_profile_config()))
    body = app.list_runs("demo")
    assert body["project"] == "demo"
    assert body["runs"] == []


def test_invent_lab_capabilities_without_preloaded_scripts(tmp_path: Path) -> None:
    app = LocalApplication(tmp_path)
    init_workspace(tmp_path / "invent", validate_config(invent_lab_profile_config()))
    seed_invent_lab_workspace(tmp_path / "invent")
    body = app.capabilities("invent")
    assert body["project"] == "invent"
    assert "registered_operations:physics" in body["enabled"]
