"""Packaged UI resolution for the RL-01 wheel layout."""

from __future__ import annotations

from pathlib import Path

from api.http import _ui_root


def test_packaged_ui_dist_is_preferred_when_present(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ARC_UI_ROOT", raising=False)
    packaged = Path(__file__).resolve().parents[2] / "src" / "api" / "ui_dist"
    assert (packaged / "index.html").is_file()
    root = _ui_root(None)
    assert root is not None
    assert root.resolve() == packaged.resolve()


def test_explicit_ui_root_override(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ARC_UI_ROOT", raising=False)
    index = tmp_path / "index.html"
    index.write_text("<html></html>", encoding="utf-8")
    assert _ui_root(tmp_path) == tmp_path


def test_env_ui_root_override(tmp_path, monkeypatch) -> None:
    index = tmp_path / "index.html"
    index.write_text("<html></html>", encoding="utf-8")
    monkeypatch.setenv("ARC_UI_ROOT", str(tmp_path))
    assert _ui_root(None) == tmp_path
