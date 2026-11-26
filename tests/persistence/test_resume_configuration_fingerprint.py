"""Regression: resume must use the frozen begin_run configuration fingerprint."""

from __future__ import annotations

from pathlib import Path

from config.workspace import init_workspace, validate_config
from persistence.workspace_store import open_workspace_store

_POLICY = {
    "max_iterations": 1,
    "max_candidates": 2,
    "experiment_execution_budget": 0,
}


def test_record_boundary_manifest_matches_begin_run_configuration(tmp_path: Path) -> None:
    workspace = init_workspace(
        tmp_path / "ws",
        validate_config({"schema_version": 1, "budgets": {"max_model_calls": 4}}),
    )
    run_id = "run-fpfixaaaaaaaaaa"
    formalisation = {
        "objective": "synthetic",
        "scope": ["fixture"],
        "assumptions": [],
        "constraints": [],
        "success_criteria": ["none"],
    }
    with open_workspace_store(workspace.root) as store:
        service = store.persistence()
        begin_configuration = service.run_configuration(_POLICY, formalisation=formalisation)
        service.begin_run(
            run_id=run_id,
            question="synthetic fingerprint question",
            configuration=begin_configuration,
            stage="gate",
        )
        run = store.repository.get_run(run_id)
        assert "formalisation" in run["configuration"]
                                                                                
        frozen = service._frozen_run_configuration(run_id, _POLICY)
        assert frozen == run["configuration"]
        assert frozen != service.run_configuration(_POLICY)
        from persistence.repository import canonical_fingerprint

        assert canonical_fingerprint(frozen) == run["configuration_fingerprint"]
        assert canonical_fingerprint(service.run_configuration(_POLICY)) != run[
            "configuration_fingerprint"
        ]
