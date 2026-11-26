"""Independent-exploration isolation + Attempt input manifests (F3a / Agent B).

Shared immutable program inputs are allowed. Peer conversation, reasoning,
claims, attempt outputs, events, and artifacts must not be injected at start.

This module does **not** invent a scheduler or a second budget system.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from programs.store import ProgramError

_SEAT = re.compile(r"^seat-[a-z0-9]{8,32}\Z")
_ATTEMPT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_RUN = re.compile(r"^run-[a-z0-9]{8,32}\Z")
_PROG = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")

# Keys that must never appear in a start-time problem override for independent exploration.
_PEER_LEAK_KEYS = frozenset(
    {
        "peer_attempt_outputs",
        "peer_events",
        "peer_artifacts",
        "peer_claims",
        "peer_outputs",
        "sibling_attempt",
        "sibling_attempts",
        "fleet_claims",
        "claim_ledger",
        "other_seat",
        "other_seats",
    }
)

_PEER_ID_HINT_KEYS = frozenset(
    {
        "peer_attempt_id",
        "peer_attempt_ids",
        "peer_run_id",
        "peer_run_ids",
        "peer_seat_id",
        "peer_artifact_id",
        "peer_artifact_ids",
        "sibling_attempt_id",
        "sibling_run_id",
    }
)


def build_input_manifest(
    *,
    program_id: str,
    task_id: str,
    seat_id: str | None = None,
    coordination_mode: str = "independent_exploration",
    problem_source: str = "task_instructions",
) -> dict[str, Any]:
    """Build the deterministic isolation record stored on Attempt metadata.

    Shared flags document what *may* be reused from the program/workspace.
    Isolated flags document what must *not* be injected from peer seats.
    """
    if _PROG.fullmatch(program_id) is None:
        raise ProgramError(
            "invalid_program_id", "program id is invalid", fields=["program_id"]
        )
    if _TASK.fullmatch(task_id) is None:
        raise ProgramError("invalid_task_id", "task id is invalid", fields=["task_id"])
    if seat_id is not None and _SEAT.fullmatch(seat_id) is None:
        raise ProgramError("invalid_seat_id", "seat id is invalid", fields=["seat_id"])
    if not isinstance(coordination_mode, str) or not coordination_mode.strip():
        raise ProgramError(
            "invalid_request",
            "coordination_mode is required",
            fields=["coordination_mode"],
        )
    mode = coordination_mode.strip()
    source = (
        problem_source.strip()
        if isinstance(problem_source, str) and problem_source.strip()
        else "task_instructions"
    )
    if source not in {"task_instructions", "operator_problem_override"}:
        raise ProgramError(
            "invalid_request",
            "problem_source is not recognised",
            fields=["problem_source"],
        )

    return {
        "coordination_mode": mode,
        "shared": {
            "program_id": program_id,
            "program_objective": True,
            "workspace_providers": True,
            "workspace_permissions": True,
        },
        "isolated": {
            "seat_id": seat_id,
            "task_id": task_id,
            "peer_attempt_outputs": False,
            "peer_events": False,
            "peer_artifacts": False,
            "peer_claims": False,
        },
        "problem_source": source,
    }


def validate_input_manifest(raw: object) -> dict[str, Any]:
    """Validate a stored or caller-supplied manifest; returns a normalised copy."""
    if not isinstance(raw, dict):
        raise ProgramError(
            "isolation_violation",
            "input_manifest must be an object",
            fields=["input_manifest"],
        )
    mode = raw.get("coordination_mode")
    if not isinstance(mode, str) or not mode.strip():
        raise ProgramError(
            "isolation_violation",
            "input_manifest.coordination_mode is required",
            fields=["input_manifest"],
        )
    shared = raw.get("shared")
    isolated = raw.get("isolated")
    if not isinstance(shared, dict) or not isinstance(isolated, dict):
        raise ProgramError(
            "isolation_violation",
            "input_manifest.shared and isolated must be objects",
            fields=["input_manifest"],
        )
    for key in (
        "peer_attempt_outputs",
        "peer_events",
        "peer_artifacts",
        "peer_claims",
    ):
        if isolated.get(key) is not False:
            raise ProgramError(
                "isolation_violation",
                f"input_manifest.isolated.{key} must be false",
                fields=["input_manifest"],
            )
    program_id = shared.get("program_id")
    task_id = isolated.get("task_id")
    seat_id = isolated.get("seat_id")
    if not isinstance(program_id, str) or _PROG.fullmatch(program_id) is None:
        raise ProgramError(
            "isolation_violation",
            "input_manifest.shared.program_id is invalid",
            fields=["input_manifest"],
        )
    if not isinstance(task_id, str) or _TASK.fullmatch(task_id) is None:
        raise ProgramError(
            "isolation_violation",
            "input_manifest.isolated.task_id is invalid",
            fields=["input_manifest"],
        )
    if seat_id is not None and (
        not isinstance(seat_id, str) or _SEAT.fullmatch(seat_id) is None
    ):
        raise ProgramError(
            "isolation_violation",
            "input_manifest.isolated.seat_id is invalid",
            fields=["input_manifest"],
        )
    source = raw.get("problem_source", "task_instructions")
    if source not in {"task_instructions", "operator_problem_override"}:
        raise ProgramError(
            "isolation_violation",
            "input_manifest.problem_source is invalid",
            fields=["input_manifest"],
        )
    return {
        "coordination_mode": mode.strip(),
        "shared": {
            "program_id": program_id,
            "program_objective": bool(shared.get("program_objective", True)),
            "workspace_providers": bool(shared.get("workspace_providers", True)),
            "workspace_permissions": bool(shared.get("workspace_permissions", True)),
        },
        "isolated": {
            "seat_id": seat_id,
            "task_id": task_id,
            "peer_attempt_outputs": False,
            "peer_events": False,
            "peer_artifacts": False,
            "peer_claims": False,
        },
        "problem_source": source,
    }


def assert_independent_problem(
    problem: Mapping[str, Any],
    *,
    own_attempt_id: str | None = None,
    own_run_id: str | None = None,
    own_seat_id: str | None = None,
    forbidden_attempt_ids: frozenset[str] | set[str] | None = None,
    forbidden_run_ids: frozenset[str] | set[str] | None = None,
) -> None:
    """Refuse a start-time problem that injects peer attempt/run/claim context.

    Operator overrides for *this* Attempt are allowed as long as they do not
    embed peer ids or peer-leak keys. Shared program objective text is fine.
    """
    if not isinstance(problem, Mapping):
        raise ProgramError(
            "isolation_violation", "problem must be an object", fields=["problem"]
        )
    banned_attempts = set(forbidden_attempt_ids or ())
    banned_runs = set(forbidden_run_ids or ())
    if own_attempt_id:
        banned_attempts.discard(own_attempt_id)
    if own_run_id:
        banned_runs.discard(own_run_id)

    _walk_problem(
        problem,
        banned_attempts=banned_attempts,
        banned_runs=banned_runs,
        own_seat_id=own_seat_id,
        path="problem",
    )


def peer_attempt_ids_for_start(
    *,
    program_attempts: list[Mapping[str, Any]],
    own_attempt_id: str,
    own_task_id: str,
    own_seat_id: str | None,
) -> set[str]:
    """Deterministic peer set used at start (no store I/O)."""
    peers: set[str] = set()
    for row in program_attempts:
        aid = row.get("attempt_id")
        if not isinstance(aid, str) or aid == own_attempt_id:
            continue
        if own_seat_id is not None:
            if row.get("seat_id") != own_seat_id:
                peers.add(aid)
            continue
        # No seat: isolate across tasks (same task history is own retries).
        if row.get("task_id") != own_task_id:
            peers.add(aid)
    return peers


def _walk_problem(
    value: object,
    *,
    banned_attempts: set[str],
    banned_runs: set[str],
    own_seat_id: str | None,
    path: str,
) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_s = str(key)
            lower = key_s.lower()
            if lower in _PEER_LEAK_KEYS or lower in _PEER_ID_HINT_KEYS:
                raise ProgramError(
                    "isolation_violation",
                    f"problem must not inject peer context via {key_s}",
                    fields=["problem"],
                )
            if lower.endswith("_attempt_id") or lower == "attempt_id":
                if isinstance(child, str) and _ATTEMPT.fullmatch(child) and child in banned_attempts:
                    raise ProgramError(
                        "isolation_violation",
                        "problem references a peer attempt_id",
                        fields=["problem"],
                    )
            if lower.endswith("_run_id") or lower == "run_id":
                if isinstance(child, str) and _RUN.fullmatch(child) and child in banned_runs:
                    raise ProgramError(
                        "isolation_violation",
                        "problem references a peer run_id",
                        fields=["problem"],
                    )
            if "seat" in lower and isinstance(child, str) and _SEAT.fullmatch(child):
                if own_seat_id is not None and child != own_seat_id:
                    raise ProgramError(
                        "isolation_violation",
                        "problem references a peer seat_id",
                        fields=["problem"],
                    )
            _walk_problem(
                child,
                banned_attempts=banned_attempts,
                banned_runs=banned_runs,
                own_seat_id=own_seat_id,
                path=f"{path}.{key_s}",
            )
        return
    if isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            _walk_problem(
                child,
                banned_attempts=banned_attempts,
                banned_runs=banned_runs,
                own_seat_id=own_seat_id,
                path=f"{path}[{index}]",
            )
        return
    if isinstance(value, str):
        # Exact-token scan for peer attempt/run ids embedded in free text.
        for aid in banned_attempts:
            if aid and aid in value:
                raise ProgramError(
                    "isolation_violation",
                    "problem text embeds a peer attempt_id",
                    fields=["problem"],
                )
        for rid in banned_runs:
            if rid and rid in value:
                raise ProgramError(
                    "isolation_violation",
                    "problem text embeds a peer run_id",
                    fields=["problem"],
                )
