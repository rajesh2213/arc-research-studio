"""Sandbox job control plane. Persist jobs; do not host-exec code.

Jobs live under ``.arc/sandbox_jobs/``. Creating a job does not run invented
code on the host. A worker (fake default, optional Docker) advances status.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contracts.sandbox_job import (
    InventedArtifact,
    SandboxJobError,
    SandboxJobSpec,
    SandboxJobStatus,
    validate_invented_artifact,
    validate_sandbox_job_spec,
    validate_sandbox_job_status,
)

_JOB_DIR = Path(".arc") / "sandbox_jobs"
_JOB_ID = re.compile(r"^job-[a-z0-9]{8,32}$")
_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_TERMINAL = frozenset({"succeeded", "failed", "killed"})


class SandboxJobStoreError(ValueError):
    """Job document missing, malformed, or illegal transition."""


def job_directory(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / _JOB_DIR


def new_job_id() -> str:
    return f"job-{uuid.uuid4().hex[:16]}"


def create_sandbox_job(
    workspace_root: Path | str,
    *,
    run_id: str,
    step_id: str,
    artifact: InventedArtifact | dict[str, Any],
    max_wall_s: int = 60,
    max_cpus: float = 1.0,
    max_memory_mb: int = 512,
    max_egress: str = "none",
    max_spend_usd: float = 0.0,
    session_id: str | None = None,
    outcome_hint: str | None = None,
    job_id: str | None = None,
) -> dict[str, Any]:
    """Create a queued job document. Does not execute code."""
    if _RUN_ID.fullmatch(run_id) is None:
        raise SandboxJobStoreError("run_id is invalid")
    jid = job_id or new_job_id()
    if _JOB_ID.fullmatch(jid) is None:
        raise SandboxJobStoreError("job_id is invalid")
    art = artifact if isinstance(artifact, InventedArtifact) else validate_invented_artifact(artifact)
    try:
        spec = validate_sandbox_job_spec(
            {
                "job_id": jid,
                "run_id": run_id,
                "step_id": step_id,
                "artifact": art.record(),
                "max_wall_s": max_wall_s,
                "max_cpus": max_cpus,
                "max_memory_mb": max_memory_mb,
                "max_egress": max_egress,
                "max_spend_usd": max_spend_usd,
            }
        )
    except SandboxJobError as exc:
        raise SandboxJobStoreError(str(exc)) from exc

    now = datetime.now(timezone.utc).isoformat()
    status = validate_sandbox_job_status(
        {"job_id": jid, "status": "queued", "progress_pct": 0.0, "message": "queued"}
    )
    record = {
        "schema_version": 1,
        "kind": "sandbox_job",
        "job_id": jid,
        "run_id": run_id,
        "step_id": step_id,
        "session_id": session_id,
        "spec": spec.record(),
        "status": status.record(),
        "created_at": now,
        "updated_at": now,
        "worker": "fake",
        "outcome_hint": outcome_hint or "succeed",
        "host_exec": False,
        "honesty": [
            "Sandbox job control plane only.",
            "Workers (fake or Docker) do not host-exec invented code.",
            "Missing Docker fails closed; no host fallback.",
        ],
    }
    save_sandbox_job(workspace_root, record)
    return record


def save_sandbox_job(workspace_root: Path | str, record: dict[str, Any]) -> Path:
    root = Path(workspace_root)
    directory = job_directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    job_id = str(record.get("job_id") or "")
    if _JOB_ID.fullmatch(job_id) is None:
        raise SandboxJobStoreError("job_id is invalid")
    record = dict(record)
    record["updated_at"] = datetime.now(timezone.utc).isoformat()
    target = directory / f"{job_id}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(json.dumps(record, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    temporary.replace(target)
    return target


def load_sandbox_job(workspace_root: Path | str, job_id: str) -> dict[str, Any] | None:
    if _JOB_ID.fullmatch(job_id) is None:
        raise SandboxJobStoreError("job_id is invalid")
    target = job_directory(workspace_root) / f"{job_id}.json"
    if not target.is_file() or target.is_symlink():
        return None
    try:
        body = json.loads(target.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise SandboxJobStoreError("job unreadable") from None
    if not isinstance(body, dict):
        raise SandboxJobStoreError("job malformed")
    return body


def list_sandbox_jobs(
    workspace_root: Path | str,
    *,
    run_id: str | None = None,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    directory = job_directory(workspace_root)
    if not directory.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for path in sorted(directory.glob("job-*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            body = json.loads(path.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if not isinstance(body, dict):
            continue
        if run_id and body.get("run_id") != run_id:
            continue
        if session_id and body.get("session_id") != session_id:
            continue
        found.append(body)
    return found


def cancel_sandbox_job(workspace_root: Path | str, job_id: str, *, reason: str = "killed") -> dict[str, Any]:
    """Mark a non-terminal job killed. Does not host-exec anything."""
    record = load_sandbox_job(workspace_root, job_id)
    if record is None:
        raise SandboxJobStoreError("job not found")
    status = record.get("status") if isinstance(record.get("status"), dict) else {}
    current = str(status.get("status") or "")
    if current in _TERMINAL:
        return record
    record["status"] = validate_sandbox_job_status(
        {
            "job_id": job_id,
            "status": "killed",
            "progress_pct": float(status.get("progress_pct") or 0.0),
            "message": reason[:400],
        }
    ).record()
    record["kill_reason"] = reason
    save_sandbox_job(workspace_root, record)
    return record


def set_sandbox_job_status(
    workspace_root: Path | str,
    job_id: str,
    *,
    status: str,
    progress_pct: float,
    message: str = "",
) -> dict[str, Any]:
    record = load_sandbox_job(workspace_root, job_id)
    if record is None:
        raise SandboxJobStoreError("job not found")
    current = str((record.get("status") or {}).get("status") or "")
    if current in _TERMINAL and status != current:
        raise SandboxJobStoreError(f"job already terminal: {current}")
    record["status"] = validate_sandbox_job_status(
        {
            "job_id": job_id,
            "status": status,
            "progress_pct": progress_pct,
            "message": message[:400],
        }
    ).record()
    save_sandbox_job(workspace_root, record)
    return record


def job_is_terminal(record: dict[str, Any]) -> bool:
    status = record.get("status") if isinstance(record.get("status"), dict) else {}
    return str(status.get("status") or "") in _TERMINAL
