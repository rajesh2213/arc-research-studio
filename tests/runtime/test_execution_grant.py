"""UE.10+: ExecutionGrant persistence and ExperimentSession (not DomainDispatcher)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.experiment_session import start_session_from_grant
from agents.exp_lifecycle import run_experiment_lifecycle
from config.lab_profile import lab_profile_config
from config.workspace import init_workspace, validate_config
from runtime.execution_grant import (
    ExecutionGrantError,
    create_execution_grant,
    load_execution_grant,
    resolve_active_grant,
    save_execution_grant,
)


def test_execution_grant_round_trip(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws", validate_config(lab_profile_config()))
    grant = create_execution_grant(
        run_id="run-grant0001",
        approved_by="operator.local",
        domains=["physics", "molecular"],
        experiment_budget=2,
    )
    path = save_execution_grant(workspace.root, grant)
    assert path.is_file()
    loaded = load_execution_grant(workspace.root, "run-grant0001")
    assert loaded is not None
    assert loaded.as_dict() == grant.as_dict()
    assert loaded.is_active()
    assert resolve_active_grant(workspace.root, "run-grant0001") is not None


def test_invalid_domain_is_refused() -> None:
    with pytest.raises(ExecutionGrantError):
        create_execution_grant(
            run_id="run-grant0002",
            approved_by="operator.local",
            domains=["biology"],
        )


def test_experiment_session_runs_physics_and_molecular(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "lab", validate_config(lab_profile_config()))
    grant = create_execution_grant(
        run_id="run-disp0001",
        approved_by="operator.local",
        domains=["physics", "molecular"],
        experiment_budget=2,
    )
    save_execution_grant(workspace.root, grant)
    result = start_session_from_grant(
        workspace_root=workspace.root,
        run_id="run-disp0001",
        question="Profile A kinematics and water fixture",
    )
    assert result["ok"] is True
    session = result["session"]
    assert session is not None
    assert session["discovery_claim"] is False
    assert session["status"] in {"completed", "paused", "awaiting_human", "running"}
    statuses = {item["domain"]: item["runtime_status"] for item in session["steps"]}
    assert statuses.get("physics") == "completed"
    assert statuses.get("molecular") in {"completed", "failed"} or "molecular" in statuses
    assert any(frame.get("view_kind") for frame in session.get("live_frames") or [])
    assert any(
        "not empirical" in line.lower() or "synthetic" in line.lower() or "discovery" in line.lower()
        for line in (session.get("honesty") or [])
    )


def test_lifecycle_without_grant_stays_design_only() -> None:
    bundle = run_experiment_lifecycle(question="Design only path")
    assert bundle["executed"] is False
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["allows_execution"] is False
    assert "domain_dispatch" not in bundle


def test_lifecycle_with_grant_stays_design_only(tmp_path: Path) -> None:
    """Grant no longer auto-dispatches inside exp_lifecycle — session owns exec."""
    workspace = init_workspace(tmp_path / "exp", validate_config(lab_profile_config()))
    grant = create_execution_grant(
        run_id="run-life0001",
        approved_by="operator.local",
        domains=["physics"],
        experiment_budget=1,
    )
    save_execution_grant(workspace.root, grant)
    bundle = run_experiment_lifecycle(
        question="Does constant acceleration match the closed form?",
        run_id="run-life0001",
        workspace_root=str(workspace.root),
        execution_grant=grant.as_dict(),
        enabled_domains={"physics"},
    )
    assert bundle["executed"] is False
    assert bundle["execution_dispatcher_invoked"] is False
    assert bundle["allows_execution"] is False
    assert "domain_dispatch" not in bundle
