"""Deterministic fake sandbox worker for CI and offline demos.

Advances job progress without importing or executing invented file blobs.
Outcome is scripted via ``outcome_hint`` on the job record:
``succeed`` (default), ``fail``, ``timeout``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from execution.sandbox_jobs import (
    SandboxJobStoreError,
    job_is_terminal,
    load_sandbox_job,
    set_sandbox_job_status,
)

_PROGRESS_STEP = 50.0


def tick_fake_sandbox_job(workspace_root: Path | str, job_id: str) -> dict[str, Any]:
    """Advance one fake-worker tick. Never host-execs invented code."""
    root = Path(workspace_root)
    record = load_sandbox_job(root, job_id)
    if record is None:
        raise SandboxJobStoreError("job not found")
    if job_is_terminal(record):
        return record

    status = record.get("status") if isinstance(record.get("status"), dict) else {}
    progress = float(status.get("progress_pct") or 0.0)
    hint = str(record.get("outcome_hint") or "succeed").lower()
    current = str(status.get("status") or "queued")

    if current == "queued":
        return set_sandbox_job_status(
            root,
            job_id,
            status="running",
            progress_pct=min(progress + _PROGRESS_STEP, 99.0),
            message="fake worker started (no host exec)",
        )

    next_progress = min(progress + _PROGRESS_STEP, 100.0)
    if next_progress < 100.0:
        return set_sandbox_job_status(
            root,
            job_id,
            status="running",
            progress_pct=next_progress,
            message="fake worker heartbeat (no host exec)",
        )

    if hint in {"fail", "failed"}:
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message="fake worker scripted failure (no host exec)",
        )
    if hint in {"timeout", "timed_out"}:
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message="fake worker scripted timeout (no host exec)",
        )
    return set_sandbox_job_status(
        root,
        job_id,
        status="succeeded",
        progress_pct=100.0,
        message="fake worker succeeded (simulated; no host exec)",
    )


def run_fake_sandbox_job_to_terminal(
    workspace_root: Path | str,
    job_id: str,
    *,
    max_ticks: int = 8,
) -> dict[str, Any]:
    """Tick until terminal or max_ticks. For tests; still no host exec."""
    record: dict[str, Any] | None = None
    for _ in range(max_ticks):
        record = tick_fake_sandbox_job(workspace_root, job_id)
        if job_is_terminal(record):
            return record
    if record is None:
        raise SandboxJobStoreError("job not found")
    return record
