""": dual projects-root diagnostics for arc doctor."""

from __future__ import annotations

from pathlib import Path

from cli.projects_roots import diagnose_projects_roots


def _workspace(root: Path, name: str) -> None:
    ws = root / name
    ws.mkdir(parents=True)
    (ws / "arc-workspace.json").write_text("{}", encoding="utf-8")


def test_neither_root_exists(tmp_path: Path) -> None:
    assert diagnose_projects_roots(checkout=tmp_path) is None


def test_only_primary_root_exists(tmp_path: Path) -> None:
    primary = tmp_path / "arc-projects"
    primary.mkdir()
    _workspace(primary, "alpha")
    assert diagnose_projects_roots(checkout=tmp_path) is None


def test_only_nested_root_exists(tmp_path: Path) -> None:
    nested = tmp_path / "ui" / "arc-projects"
    nested.mkdir(parents=True)
    _workspace(nested, "beta")
    assert diagnose_projects_roots(checkout=tmp_path) is None


def test_both_roots_exist_and_differ(tmp_path: Path) -> None:
    primary = tmp_path / "arc-projects"
    nested = tmp_path / "ui" / "arc-projects"
    primary.mkdir()
    nested.mkdir(parents=True)
    _workspace(primary, "lab")
    _workspace(nested, "test")
    _workspace(nested, "other")
    warning = diagnose_projects_roots(checkout=tmp_path, active_root=nested)
    assert warning is not None
    assert warning.active_workspace_count == 2
    assert warning.alternate_workspace_count == 1
    text = "\n".join(warning.lines)
    assert "two ARC projects roots" in text
    assert "active (this command)" in text
    assert "alternate (not used" in text
    assert "remediation" in text
                                           
    assert "{" not in text


def test_both_paths_resolve_to_same_directory(tmp_path: Path) -> None:
    primary = tmp_path / "arc-projects"
    primary.mkdir()
    _workspace(primary, "shared")
    ui = tmp_path / "ui"
    ui.mkdir()
                                                                               
                                                                      
    nested = ui / "arc-projects"
    try:
        nested.symlink_to(primary, target_is_directory=True)
    except OSError:
                                                                           
                                                                             
                                                                           
        import pytest

        pytest.skip("symlink privilege unavailable for same-directory case")
    assert diagnose_projects_roots(checkout=tmp_path, active_root=primary) is None


def test_unreadable_alternate_does_not_crash(tmp_path: Path, monkeypatch) -> None:
    primary = tmp_path / "arc-projects"
    nested = tmp_path / "ui" / "arc-projects"
    primary.mkdir()
    nested.mkdir(parents=True)
    _workspace(primary, "ok")

    real_iterdir = Path.iterdir

    def boom(self):  # type: ignore[no-untyped-def]
        if self.resolve() == nested.resolve():
            raise OSError("permission denied")
        return real_iterdir(self)

    monkeypatch.setattr(Path, "iterdir", boom)
                                                             
    assert diagnose_projects_roots(checkout=tmp_path, active_root=primary) is None
