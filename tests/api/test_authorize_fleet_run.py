"""Regression: fleet authorize imports and per-Attempt grant→start path.

Does not invoke real providers. Mocked starts must not be treated as W9 success.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from api.application import LocalApplication
from api.architect import _authorize_fleet_run
from programs.architect import ArchitectStore
from programs.attempts import AttemptStore
from programs.seats import SeatStore
from runtime.adapter import RuntimeAdapterError

ROOT = Path(__file__).resolve().parents[2]
ARCHITECT_API = ROOT / "src" / "api" / "architect.py"


def _fleet_import_nodes(tree: ast.AST) -> list[ast.AST]:
    """Collect import nodes that appear inside ``_authorize_fleet_run``."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_authorize_fleet_run":
            return [
                child
                for child in ast.walk(node)
                if isinstance(child, (ast.Import, ast.ImportFrom))
            ]
    raise AssertionError("_authorize_fleet_run not found")


def test_authorize_fleet_run_does_not_import_runtime_errors() -> None:
    source = ARCHITECT_API.read_text(encoding="utf-8")
    tree = ast.parse(source)
    imports = _fleet_import_nodes(tree)

    modules = []
    for node in imports:
        if isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
            if node.module == "runtime.errors":
                pytest.fail(
                    "_authorize_fleet_run must not import runtime.errors "
                    f"(names={[a.name for a in node.names]})"
                )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                modules.append(alias.name)
                if alias.name == "runtime.errors" or alias.name.startswith(
                    "runtime.errors."
                ):
                    pytest.fail(
                        "_authorize_fleet_run must not import runtime.errors"
                    )

    adapter_runtime = [
        node
        for node in imports
        if isinstance(node, ast.ImportFrom)
        and node.module == "runtime.adapter"
        and any(alias.name == "RuntimeAdapterError" for alias in node.names)
    ]
    package_runtime = [
        node
        for node in imports
        if isinstance(node, ast.ImportFrom)
        and node.module == "runtime"
        and any(alias.name == "RuntimeAdapterError" for alias in node.names)
    ]
    assert adapter_runtime or package_runtime, (
        "_authorize_fleet_run must import RuntimeAdapterError from "
        f"runtime.adapter (or runtime); found modules={modules}"
    )


def _armed_two_seat_app(tmp_path: Path) -> tuple[Any, ArchitectStore, str, str]:
    app = LocalApplication(tmp_path)
    app.create_project({"name": "demo"})
    programs = app.program_store("demo")
    attempts = AttemptStore(programs, workspace="demo")
    seats = SeatStore(programs, workspace="demo", attempts=attempts)
    attempts.bind_seats(seats)
    architect = ArchitectStore(
        programs, workspace="demo", seats=seats, attempts=attempts
    )
    architect.bind_attempts_bidirectional(attempts)

    program = programs.create_program(
        title="Authorize fleet regression",
        objective="Two seats without real provider",
        status="active",
        coordination_mode="independent_exploration",
        budgets={
            "max_seats": 6,
            "max_concurrent_attempts": 2,
            "max_rounds": 3,
        },
    )
    pid = program["program_id"]
    architect.enable(pid, mandate="Coordinate explorers.")
    plan = architect.propose_plan(
        pid,
        summary="Two-angle exploration",
        seat_intents=[
            {
                "role": "researcher",
                "title": "Explorer A",
                "mandate": "Investigate A.",
                "task_title": "Explore A",
                "task_instructions": "Short exploration A.",
            },
            {
                "role": "researcher",
                "title": "Explorer B",
                "mandate": "Investigate B.",
                "task_title": "Explore B",
                "task_instructions": "Short exploration B.",
            },
        ],
        coordination_pattern="independent_exploration",
    )
    plan_id = plan["plan_id"]
    architect.approve_plan(pid, plan_id)
    architect.arm(pid, plan_id=plan_id)
    return app, architect, pid, plan_id


def test_authorize_fleet_run_per_attempt_grants_and_starts(tmp_path: Path) -> None:
    app, architect, program_id, plan_id = _armed_two_seat_app(tmp_path)
    start_calls: list[dict[str, Any]] = []

    def fake_start(
        _application: Any,
        _name: str,
        _attempts: Any,
        _adapter: Any,
        program_id_arg: str,
        task_id: str,
        attempt_id: str,
        *,
        grant_id: str,
        problem: dict[str, Any] | None = None,
        execution: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        start_calls.append(
            {
                "program_id": program_id_arg,
                "task_id": task_id,
                "attempt_id": attempt_id,
                "grant_id": grant_id,
                "idempotency_key": idempotency_key,
            }
        )
        return {
            "attempt": {
                "attempt_id": attempt_id,
                "task_id": task_id,
                "program_id": program_id_arg,
                "status": "starting",
                "grant_id": grant_id,
            }
        }

    with patch("api.attempts._start_existing", side_effect=fake_start):
        result = _authorize_fleet_run(
            app,
            "demo",
            architect,
            program_id=program_id,
            plan_id=plan_id,
            fleet_idempotency_key="fleet-reg-ok",
            actor="operator.test",
            problem={"question": "regression only", "cost_mode": "economical"},
            execution=None,
        )

    assert result["started_count"] == 2
    assert result["failed_count"] == 0
    assert result["authorization_granted"] is True
    assert result["execution_started"] is True
    assert result["note"]
    assert "per-Attempt" in result["note"] or "per-Attempt" in result["note"].replace(
        " ", ""
    ) or "per-Attempt grants" in result["note"]

    grant_ids = {row["grant_id"] for row in result["started"]}
    attempt_ids = {row["attempt_id"] for row in result["started"]}
    assert len(grant_ids) == 2
    assert len(attempt_ids) == 2
    assert all(str(gid).startswith("xga-") for gid in grant_ids)
    assert len(start_calls) == 2
    assert {c["grant_id"] for c in start_calls} == grant_ids
    assert {c["attempt_id"] for c in start_calls} == attempt_ids
                                                           
    assert len({c["grant_id"] for c in start_calls}) == len(start_calls)


def test_authorize_fleet_run_maps_runtime_adapter_error(tmp_path: Path) -> None:
    app, architect, program_id, plan_id = _armed_two_seat_app(tmp_path)

    def boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeAdapterError("start_failed", "adapter refused start")

    with patch("api.attempts._start_existing", side_effect=boom):
        result = _authorize_fleet_run(
            app,
            "demo",
            architect,
            program_id=program_id,
            plan_id=plan_id,
            fleet_idempotency_key="fleet-reg-adapter-err",
            actor="operator.test",
            problem={"question": "regression only"},
            execution=None,
        )

    assert result["started_count"] == 0
    assert result["failed_count"] == 2
    assert result["authorization_granted"] is False
    assert result["execution_started"] is False
    for row in result["failed"]:
        assert row["phase"] == "start"
        assert row["code"] == "start_failed"
        assert "adapter refused start" in row["message"]
        assert str(row["grant_id"]).startswith("xga-")
    assert len({row["grant_id"] for row in result["failed"]}) == 2
    assert len({row["attempt_id"] for row in result["failed"]}) == 2
