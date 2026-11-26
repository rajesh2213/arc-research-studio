"""Docker sandbox worker. Fail closed when Docker is unavailable.

Never falls back to host-process exec of invented code. CI defaults to the fake
worker; this module runs only when preferred_sandbox_worker=docker and a daemon
is present.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from execution.sandbox_jobs import (
    SandboxJobStoreError,
    job_is_terminal,
    load_sandbox_job,
    save_sandbox_job,
    set_sandbox_job_status,
)

_DOCKER_BIN = shutil.which("docker")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


def docker_available() -> bool:
    if not _DOCKER_BIN:
        return False
    try:
        completed = subprocess.run(
            [_DOCKER_BIN, "info"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return completed.returncode == 0


def tick_docker_sandbox_job(workspace_root: Path | str, job_id: str) -> dict[str, Any]:
    """Advance a Docker-backed job. First tick launches; later ticks poll/wait."""
    root = Path(workspace_root)
    record = load_sandbox_job(root, job_id)
    if record is None:
        raise SandboxJobStoreError("job not found")
    if job_is_terminal(record):
        return record
    if not docker_available():
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message="sandbox_unavailable: docker daemon not available (fail closed; no host fallback)",
        )

    status = record.get("status") if isinstance(record.get("status"), dict) else {}
    current = str(status.get("status") or "queued")
    container_id = record.get("container_id")

    if current == "queued" or not container_id:
        return _launch_container(root, record)

    assert _DOCKER_BIN is not None
    try:
        inspect = subprocess.run(
            [_DOCKER_BIN, "inspect", "-f", "{{.State.Status}} {{.State.ExitCode}}", str(container_id)],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message=f"docker inspect failed: {exc}",
        )
    if inspect.returncode != 0:
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message=f"docker inspect error: {inspect.stderr.strip()[:200]}",
        )
    parts = (inspect.stdout or "").strip().split()
    state = parts[0] if parts else "unknown"
    exit_code = parts[1] if len(parts) > 1 else "1"
    if state in {"running", "created"}:
                                                              
        spec = record.get("spec") if isinstance(record.get("spec"), dict) else {}
        max_wall = int(spec.get("max_wall_s") or 60)
        started = float(record.get("container_started_monotonic") or 0.0)
        if started and (time.monotonic() - started) > max_wall:
            container_id_local = str(container_id)
            _cleanup_container(container_id_local)
            return set_sandbox_job_status(
                root,
                job_id,
                status="failed",
                progress_pct=100.0,
                message=f"docker sandbox wall timeout ({max_wall}s)",
            )
        progress = min(float(status.get("progress_pct") or 10.0) + 20.0, 90.0)
        return set_sandbox_job_status(
            root,
            job_id,
            status="running",
            progress_pct=progress,
            message=f"docker container {str(container_id)[:12]} {state}",
        )

    logs = _container_logs(str(container_id))
    record["container_logs"] = logs[-4000:]
    record["container_exit_code"] = exit_code
    save_sandbox_job(root, record)
    _cleanup_container(str(container_id))
    if exit_code == "0":
        return set_sandbox_job_status(
            root,
            job_id,
            status="succeeded",
            progress_pct=100.0,
            message="docker sandbox succeeded (isolated; not discovery)",
        )
    return set_sandbox_job_status(
        root,
        job_id,
        status="failed",
        progress_pct=100.0,
        message=f"docker sandbox exit {exit_code}",
    )


def run_docker_sandbox_job_to_terminal(
    workspace_root: Path | str,
    job_id: str,
    *,
    max_ticks: int = 40,
) -> dict[str, Any]:
    record: dict[str, Any] | None = None
    for _ in range(max_ticks):
        record = tick_docker_sandbox_job(workspace_root, job_id)
        if job_is_terminal(record):
            return record
                                                                 
        time.sleep(0.25)
    if record is None:
        raise SandboxJobStoreError("job not found")
    return record


def kill_docker_sandbox_job(workspace_root: Path | str, job_id: str, *, reason: str = "operator_kill") -> dict[str, Any]:
    root = Path(workspace_root)
    record = load_sandbox_job(root, job_id)
    if record is None:
        raise SandboxJobStoreError("job not found")
    container_id = record.get("container_id")
    if container_id:
        _cleanup_container(str(container_id))
    from execution.sandbox_jobs import cancel_sandbox_job

    return cancel_sandbox_job(root, job_id, reason=reason)


def _launch_container(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    assert _DOCKER_BIN is not None
    job_id = str(record["job_id"])
    spec = record.get("spec") if isinstance(record.get("spec"), dict) else {}
    artifact = spec.get("artifact") if isinstance(spec.get("artifact"), dict) else {}
    work = root / ".arc" / "sandbox_workspaces" / job_id
    work.mkdir(parents=True, exist_ok=True)
    entrypoint = str(artifact.get("entrypoint") or "main.py")
    if not _SAFE_NAME.fullmatch(entrypoint):
        entrypoint = "main.py"
    _materialize_workspace(work, record, entrypoint=entrypoint)

    max_wall = int(spec.get("max_wall_s") or 60)
    max_cpus = str(spec.get("max_cpus") or 1.0)
    max_memory = f"{int(spec.get('max_memory_mb') or 512)}m"
    # Default fail-closed: no host network. allowlist still maps to none until wired.
    network = "none"
    cmd = [
        _DOCKER_BIN,
        "run",
        "-d",
        "--network",
        network,
        "--cpus",
        max_cpus,
        "--memory",
        max_memory,
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=64m",
        "--stop-timeout",
        str(min(max_wall, 30)),
        "--workdir",
        "/sandbox",
        "-v",
        f"{work.resolve()}:/sandbox:ro",
        "python:3.11-slim",
        "python",
        f"/sandbox/{entrypoint}",
    ]
    try:
        launched = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message=f"docker run failed: {exc}",
        )
    if launched.returncode != 0:
        return set_sandbox_job_status(
            root,
            job_id,
            status="failed",
            progress_pct=100.0,
            message=f"docker run error: {(launched.stderr or launched.stdout)[:300]}",
        )
    container_id = (launched.stdout or "").strip()
    record["container_id"] = container_id
    record["container_started_monotonic"] = time.monotonic()
    record["worker"] = "docker"
    record["host_exec"] = False
    record["docker_cmd_fingerprint"] = "docker-run-python-slim-no-network-cap-drop"
    record["honesty"] = [
        "Docker sandbox worker only.",
        "No host-process exec of invented code.",
        "Default network=none; fail closed if daemon missing.",
        "Sandbox success ≠ scientific discovery.",
    ]
    save_sandbox_job(root, record)
    return set_sandbox_job_status(
        root,
        job_id,
        status="running",
        progress_pct=15.0,
        message=f"docker container started {container_id[:12]} (no host network)",
    )


def _materialize_workspace(work: Path, record: dict[str, Any], *, entrypoint: str) -> None:
    """Write admitted artifact files into the mount dir. Never exec on host."""
    files = record.get("artifact_files") if isinstance(record.get("artifact_files"), dict) else {}
    written = False
    for name, body in files.items():
        if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name):
            continue
        if not isinstance(body, str):
            continue
        target = work / name
        target.write_text(body[:64_000], encoding="utf-8")
        written = True
    script = work / entrypoint
    if not script.is_file():
        script.write_text("print('arc-sandbox-ok')\n", encoding="utf-8")
        written = True
    spec = record.get("spec") if isinstance(record.get("spec"), dict) else {}
    artifact = spec.get("artifact") if isinstance(spec.get("artifact"), dict) else {}
    meta = {
        "job_id": record.get("job_id"),
        "artifact_id": artifact.get("artifact_id"),
        "files_fingerprint": artifact.get("files_fingerprint"),
        "host_exec": False,
        "materialized_from_job": bool(files),
        "wrote_entrypoint": written,
    }
    (work / "job_meta.json").write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")


def _cleanup_container(container_id: str) -> None:
    if not _DOCKER_BIN or not container_id:
        return
    try:
        subprocess.run(
            [_DOCKER_BIN, "rm", "-f", container_id],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _container_logs(container_id: str) -> str:
    if not _DOCKER_BIN:
        return ""
    try:
        logs = subprocess.run(
            [_DOCKER_BIN, "logs", "--tail", "100", container_id],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return (logs.stdout or "") + (logs.stderr or "")
