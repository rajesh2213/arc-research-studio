"""FU-04: one in-process water fixture. Rendering it is not empirical validity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from agents.research_refinement import RefinementPolicy
from config.workspace import init_workspace
from persistence.workspace_store import open_workspace_store
from science.evaluation import EvaluationResult
from science.molecular_fixture import (
    CAPABILITY_ID,
    EXPECTED_MASS,
    FIXTURE_ID,
    FixtureInputError,
    accept_fixture,
    molecular_manifest,
    molecular_runner,
)
from science.registry import COMPUTATION_OPERATIONS
from tests.agents.execution_authorization import execution_grant

_POLICY = RefinementPolicy().model_dump()
_RUN = "run-molfix0001"
_QUESTION = "Compare LoRA and QLoRA"


def test_the_water_fixture_is_deterministic_and_keeps_atoms_bonds_and_units() -> None:
    first = accept_fixture({"fixture": FIXTURE_ID})
    second = accept_fixture({"fixture": FIXTURE_ID})
    assert first == second
    assert first["evidence_class"] == "synthetic_fixture"
    assert first["coordinate_system"] == "right_handed_cartesian"
    assert first["units"]["length"] == "angstrom"
    atoms = {atom["index"]: atom for atom in first["payload"]["atoms"]}
    bonds = first["payload"]["bonds"]
    assert set(atoms) == {0, 1, 2}
    assert {atom["element"] for atom in atoms.values()} == {"O", "H"}
    assert bonds == [{"a": 0, "b": 1, "order": 1}, {"a": 0, "b": 2, "order": 1}]
    oxygen, hydrogen = atoms[0], atoms[1]
    distance = math.dist(
        (oxygen["x"], oxygen["y"], oxygen["z"]),
        (hydrogen["x"], hydrogen["y"], hydrogen["z"]),
    )
    assert abs(distance - 0.9572) < 1e-4
    check = first["payload"]["checks"][0]
    assert check["passed"] is True and check["expected"] == str(EXPECTED_MASS) and check["unit"] == "dalton"
    assert "not empirical validity" in " ".join(first["limitations"])
    assert first["provenance"]["capability_id"] == CAPABILITY_ID
    assert first["content_fingerprint"]


def test_malformed_fixture_input_is_refused() -> None:
    with pytest.raises(FixtureInputError) as invalid:
        accept_fixture({"fixture": "methane"})
    assert invalid.value.code == "invalid_fixture"
    with pytest.raises(FixtureInputError) as oversized:
        accept_fixture({"fixture": "water", "padding": "x" * 5000})
    assert oversized.value.code == "too_large"


def test_the_fixture_does_not_join_the_nine_operations_or_spend_the_experiment_budget() -> None:
    assert CAPABILITY_ID not in COMPUTATION_OPERATIONS
    assert len(COMPUTATION_OPERATIONS) == 9
    assert EvaluationResult.model_fields["experiment_execution_budget"].default == 0
    graph = (Path(__file__).resolve().parents[2] / "src" / "agents" / "research_graph.py").read_text(encoding="utf-8")
    assert "molecular_fixture" not in graph
    manifest = molecular_manifest()
    assert manifest.execution.execution_class == "in_process_registered"
    assert manifest.cost.max_model_calls == 0
    assert any("not empirical validity" in item for item in manifest.known_limitations)


def test_a_missing_decision_refuses_and_an_approved_decision_stores_the_artifact(tmp_path: Path) -> None:
    workspace = init_workspace(tmp_path / "ws")
    opened = open_workspace_store(workspace.root)
    service = opened.persistence()
    service.begin_run(run_id=_RUN, question=_QUESTION, configuration=service.run_configuration(_POLICY), stage="plan")
    runner = molecular_runner(opened)
    refused: dict[str, Any] = {}
    runner(refused, run_id=_RUN, question=_QUESTION, authorizer=None, journal=None, explicit=None)
    assert refused["domain_fixtures"][0]["status"] == "refused"
    assert opened.artifacts.list_run(_RUN) == []
    grant = execution_grant(_QUESTION, _RUN, "computation")
    stored: dict[str, Any] = {}
    runner(
        stored,
        run_id=_RUN,
        question=_QUESTION,
        authorizer=grant["execution_authorizer"],
        journal=grant["authorization_journal"],
        explicit=grant["explicit_authorization"],
    )
    record = stored["domain_fixtures"][0]
    assert record["status"] == "stored" and record["evidence_class"] == "synthetic_fixture"
    assert record["artifact_id"].startswith("artifact-")
    opened.close()
