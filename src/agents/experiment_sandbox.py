"""Supervised experiment runner.

The parent validates a request and starts ``agents.experiment_worker`` in a
child process assigned to a Windows job object. A timeout or cancellation
calls ``TerminateJobObject``, which ends that process and its children.
The worker receives JSON only. Callables are not serialized or called.

This is not a security sandbox. The child runs as the same user. The job
object enforces a process-count limit, a commit-memory cap, a CPU hard cap,
and kill-on-close. Network isolation, a separate account, and a filesystem
jail are not enforced. Path checks reject traversal and symlinks; they do
not confine a process that ignores them. Requesting operating-system or
network isolation without an explicit container backend fails closed.
Detecting a container engine does not enable those guarantees. A supplied
container backend never falls back to this host worker. On any other
platform the host worker is not started: the call reports that the Windows
job object is unavailable and does not substitute another execution mechanism.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ctypes
from pydantic import ValidationError

from agents.corpus_identity import CORPUS_POLICIES, DEFAULT_CORPUS_POLICY
from agents.experiment_container import container_capability_report, select_execution_backend
from agents.experiment_registry import DATASETS, METHODS
from agents.experiment_worker import WorkerOutput
from agents.research_schemas import ExperimentSpec, MethodConfig
from safe_logging import log_handled_failure

logger = logging.getLogger(__name__)

_RETAINED = "result.json"
_REQUEST = "request.json"
_CHILD_PID = "child.pid"
_STDERR = "worker.stderr"
_MAX_RESULT_BYTES = 1_048_576
_POLL_SECONDS = 0.05
_SHUTDOWN_SECONDS = 2.0
_CREATE_SUSPENDED = 0x00000004
_CREATE_NO_WINDOW = 0x08000000
_JOB_ACTIVE_PROCESS = 0x00000008
_JOB_PROCESS_MEMORY = 0x00000100
_JOB_JOB_MEMORY = 0x00000200
_JOB_KILL_ON_CLOSE = 0x00002000
_CPU_ENABLE = 0x1
_CPU_HARD_CAP = 0x4
_STILL_ACTIVE = 259
ACTIVE_PROCESS_LIMIT = 4
JOB_MEMORY_BYTES = 4 * 1024 * 1024 * 1024
CPU_RATE = 5000
_ENV_ALLOW = (
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "PATH",
    "PATHEXT",
    "TEMP",
    "TMP",
    "PYTHONUTF8",
    "PYTHONIOENCODING",
    "PYTHONHASHSEED",
    "PYTHONNOUSERSITE",
)
_CONTROLS = {"run", "sleep", "crash", "malformed", "spawn", "escape", "environment", "modes"}

ISOLATION = {
    "process_isolation": True,
    "network_isolation": False,
    "cpu_limit": True,
    "memory_limit": True,
    "wall_clock_timeout": True,
    "workspace_containment": True,
    "active_process_limit": True,
    "kill_on_job_close": True,
}
HOST_WORKER_UNAVAILABLE = (
    "The host experiment worker requires a Windows job object and is not available on this platform"
)


class ExperimentPlatformUnavailable(OSError):
    """The Windows job object this worker uses is not available on this platform."""


def host_worker_available() -> bool:
    """Return whether this process can create a Windows job object."""
    return sys.platform == "win32"


def container_backend_status() -> dict[str, Any]:
    """Report the container engine without treating it as isolation.

    A reachable engine and a worker Dockerfile still leave
    ``container_isolation_available`` false. Control labels distinguish a
    configured contract from a property verified by a container run. This
    probe does not pull an image or start a container. ``docker version``
    only checks whether the daemon answers.
    """
    cli_present = shutil.which("docker") is not None
    engine_reachable = False
    if cli_present:
        try:
            completed = subprocess.run(
                ["docker", "version", "--format", "{{.Server.Version}}"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
                check=False,
            )
            engine_reachable = completed.returncode == 0 and bool(completed.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            engine_reachable = False
    root = Path(__file__).resolve().parents[2]
    dockerfile = root / "Dockerfile"
    worker_dockerfile = root / "docker" / "experiment-worker" / "Dockerfile"
    try:
        dockerfile_present = dockerfile.is_file() and not dockerfile.is_symlink()
        worker_definition_present = worker_dockerfile.is_file() and not worker_dockerfile.is_symlink()
    except OSError:
        dockerfile_present = False
        worker_definition_present = False
    report = container_capability_report(
        cli_present=cli_present,
        engine_reachable=engine_reachable,
        worker_definition_present=worker_definition_present,
    )
    available = host_worker_available()
    return {
        "backend": "windows_job_object" if available else "unavailable",
        "host_worker_available": available,
        "docker_cli_present": cli_present,
        "docker_engine_reachable": engine_reachable,
        "dockerfile_present": dockerfile_present,
        "container_isolation_available": False,
        "network_denial_enforced": False,
        "filesystem_jail_enforced": False,
        "separate_identity_enforced": False,
        "secure_execution": report["secure_execution"],
        "worker_image_definition": report["worker_image_definition"],
        "controls": report,
    }


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _IoCounters(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _CpuRate(ctypes.Structure):
    _fields_ = [
        ("ControlFlags", wintypes.DWORD),
        ("CpuRate", wintypes.DWORD),
    ]


class _ThreadEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ThreadID", wintypes.DWORD),
        ("th32OwnerProcessID", wintypes.DWORD),
        ("tpBasePri", ctypes.c_long),
        ("tpDeltaPri", ctypes.c_long),
        ("dwFlags", wintypes.DWORD),
    ]


_KERNEL: Any = None
_KERNEL_LOCK = threading.Lock()


def _kernel() -> Any:
    """Bind kernel32 on Windows, the first time a job object is used.

    Importing this module does not open a handle. Another platform raises
    ``ExperimentPlatformUnavailable`` and does not call ``ctypes.WinDLL``.
    """
    global _KERNEL
    if not host_worker_available():
        raise ExperimentPlatformUnavailable(HOST_WORKER_UNAVAILABLE)
    with _KERNEL_LOCK:
        if _KERNEL is None:
            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.CreateJobObjectW.restype = wintypes.HANDLE
            kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel.SetInformationJobObject.restype = wintypes.BOOL
            kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel.TerminateJobObject.restype = wintypes.BOOL
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel.ResumeThread.argtypes = [wintypes.HANDLE]
            kernel.ResumeThread.restype = wintypes.DWORD
            kernel.OpenThread.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenThread.restype = wintypes.HANDLE
            kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            kernel.Thread32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
            kernel.Thread32First.restype = wintypes.BOOL
            kernel.Thread32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ThreadEntry)]
            kernel.Thread32Next.restype = wintypes.BOOL
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
            kernel.GetExitCodeProcess.restype = wintypes.BOOL
            kernel.QueryInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
                ctypes.POINTER(wintypes.DWORD),
            ]
            kernel.QueryInformationJobObject.restype = wintypes.BOOL
            kernel.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
            kernel.SetHandleInformation.restype = wintypes.BOOL
            _KERNEL = kernel
        return _KERNEL


def contained_output(root: Path, relative: str) -> Path:
    """Resolve one file name inside ``root`` or reject the path."""
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError("Invalid output path")
    parts = Path(relative).parts
    if Path(relative).is_absolute() or ".." in parts or relative.startswith(("/", "\\")):
        raise ValueError("Invalid output path")
    base = Path(root).resolve()
    if base.is_symlink():
        raise ValueError("Invalid output path")
    candidate = base.joinpath(*parts)
    if candidate.is_symlink():
        raise ValueError("Invalid output path")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(base):
        raise ValueError("Invalid output path")
    return resolved


def process_alive(pid: int | None) -> bool:
    """Return whether ``pid`` is still running. The check does not signal it.

    Off Windows this is only a process-existence probe. It does not confine
    the process and it is not a substitute for the job object.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if not host_worker_available():
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    handle = _kernel().OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    code = wintypes.DWORD()
    ok = _kernel().GetExitCodeProcess(handle, ctypes.byref(code))
    _kernel().CloseHandle(handle)
    return bool(ok) and code.value == _STILL_ACTIVE


def bind_facade_retriever(facade: Any, method: MethodConfig) -> Any:
    """Call ``facade.retrieve`` for one registered method.

    The supervisor does not accept the returned callable. A worker that should
    search an index has to construct that index from registered configuration.
    """
    if method.name not in METHODS:
        raise ValueError("Unsupported method")
    parameters = method.parameters
    final_k = int(parameters["final_k"])

    def retrieve(query: str, top_k: int) -> list[dict[str, Any]]:
        limit = min(final_k, top_k)
        if method.name == "bm25":
            return facade.retrieve(query, top_k=limit, mode="bm25")
        if method.name == "vector":
            return facade.retrieve(query, top_k=limit, mode="vector")
        shared = {
            "k0": int(parameters["k0"]),
            "bm25_weight": float(parameters["bm25_weight"]),
            "vector_weight": float(parameters["vector_weight"]),
            "expand": bool(parameters["expand"]),
            "pre_fusion_k": int(parameters["pre_fusion_k"]),
        }
        if method.name == "hybrid_rrf":
            return facade.retrieve(query, top_k=limit, mode="hybrid_rrf", **shared)
        return facade.retrieve(
            query,
            top_k=limit,
            mode="hybrid_rrf_rerank",
            candidate_k=int(parameters["rerank_pool"]),
            **shared,
        )

    return retrieve


def run_experiment(
    spec: ExperimentSpec | dict[str, Any],
    *,
    workspace: Path,
    dataset: list[dict[str, Any]] | None = None,
    timeout_seconds: float = 30.0,
    require_os_isolation: bool = False,
    require_network_isolation: bool = False,
    max_result_bytes: int = _MAX_RESULT_BYTES,
    control: str = "run",
    corpus_policy: str = DEFAULT_CORPUS_POLICY,
    delay_seconds: float = 0,
    spawn_attempts: int = 0,
    escape_path: str | None = None,
    cancel: threading.Event | None = None,
    retrievers: Any = None,
    container_backend: Any = None,
    authorizer: Any = None,
    authorization_journal: Any = None,
    explicit_authorization: Any = None,
) -> dict[str, Any]:
    """Validate ``spec`` and run it in a supervised child process.

    The child loads the registered catalog and retrieves. ``retrievers`` is
    rejected and never called. ``control`` selects a fixed worker behavior.
    ``corpus_policy`` selects the one chunk set every method in the run searches.
    The execution class (``container`` when a backend is supplied, otherwise
    ``supervised_worker``) is checked against the live policy and a recorded
    authorization before any process or container starts. A missing journal,
    a missing explicit authorization, or an unmet prerequisite returns
    ``permission_denied`` and starts nothing. A stored approval is not a grant.
    """
    started = time.perf_counter()
    started_at = _now()
    try:
        validated = (
            spec if isinstance(spec, ExperimentSpec) else ExperimentSpec.model_validate(spec)
        )
    except (ValidationError, TypeError, ValueError):
        log_handled_failure(logger, "Experiment specification is invalid")
        return _finish(
            status="validation_failed",
            failure_category="validation",
            error="Experiment specification is invalid",
            started_at=started_at,
            started=started,
        )

    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or timeout_seconds <= 0
        or isinstance(max_result_bytes, bool)
        or not isinstance(max_result_bytes, int)
        or max_result_bytes < 1
        or control not in _CONTROLS
        or isinstance(delay_seconds, bool)
        or not isinstance(delay_seconds, (int, float))
        or not 0 <= float(delay_seconds) <= 60
        or isinstance(spawn_attempts, bool)
        or not isinstance(spawn_attempts, int)
        or not 0 <= spawn_attempts <= 8
    ):
        log_handled_failure(logger, "Experiment limit is invalid")
        return _finish(
            status="validation_failed",
            failure_category="validation",
            error="Experiment limit is invalid",
            started_at=started_at,
            started=started,
            spec=validated,
        )
    if corpus_policy not in CORPUS_POLICIES:
        log_handled_failure(logger, "Corpus policy is invalid")
        return _finish(
            status="validation_failed",
            failure_category="validation",
            error="Corpus policy is invalid",
            started_at=started_at,
            started=started,
            spec=validated,
        )
    if retrievers is not None:
        log_handled_failure(logger, "Callable retrievers are not accepted")
        return _finish(
            status="validation_failed",
            failure_category="validation",
            error="Callable retrievers are not accepted",
            started_at=started_at,
            started=started,
            spec=validated,
        )
    refused = _authorization_refusal(
        authorizer=authorizer,
        journal=authorization_journal,
        explicit=explicit_authorization,
        workspace=workspace,
        spec=validated,
        execution_class="container" if container_backend is not None else "supervised_worker",
        started_at=started_at,
        started=started,
    )
    if refused is not None:
        return refused
    if cancel is not None and cancel.is_set():
        return _finish(
            status="cancelled",
            failure_category="cancelled",
            error="Experiment cancelled",
            started_at=started_at,
            started=started,
            spec=validated,
        )
    backend_choice = select_execution_backend(
        container_backend,
        require_os_isolation=require_os_isolation,
        require_network_isolation=require_network_isolation,
    )
    if backend_choice == "refused":
        log_handled_failure(logger, "Requested isolation is not available")
        return _finish(
            status="validation_failed",
            failure_category="validation",
            error="Requested isolation is not available",
            started_at=started_at,
            started=started,
            spec=validated,
        )
    if backend_choice == "container":
        return _run_container(
            validated,
            workspace=workspace,
            dataset=dataset,
            timeout_seconds=timeout_seconds,
            max_result_bytes=max_result_bytes,
            control=control,
            corpus_policy=corpus_policy,
            delay_seconds=float(delay_seconds),
            spawn_attempts=spawn_attempts,
            escape_path=escape_path,
            cancel=cancel,
            container_backend=container_backend,
            started_at=started_at,
            started=started,
        )
    if not host_worker_available():
        log_handled_failure(logger, HOST_WORKER_UNAVAILABLE)
        return _finish(
            status="unavailable",
            failure_category="platform",
            error=HOST_WORKER_UNAVAILABLE,
            started_at=started_at,
            started=started,
            spec=validated,
            isolation={key: False for key in ISOLATION},
        )

    run_dir: Path | None = None
    job: _Job | None = None
    proc: subprocess.Popen[Any] | None = None
    stderr_handle: Any = None
    try:
        run_dir = _open_run_dir(workspace)
        questions = _questions(validated, dataset)
        request = {
            "protocol": "arc.experiment.worker",
            "version": "1",
            "spec": validated.model_dump(mode="json"),
            "dataset": questions,
            "control": control,
            "corpus_policy": corpus_policy,
            "delay_seconds": float(delay_seconds),
            "spawn_attempts": spawn_attempts,
            "escape_path": escape_path,
        }
        contained_output(run_dir, _REQUEST).write_text(
            json.dumps(request, sort_keys=True),
            encoding="utf-8",
        )
        stderr_handle = contained_output(run_dir, _STDERR).open("w", encoding="utf-8")
        job = _Job()
        applied = _require_limits(job)
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agents.experiment_worker",
                str(run_dir),
                _REQUEST,
                _RETAINED,
            ],
            cwd=str(run_dir),
            env=_child_env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=stderr_handle,
            creationflags=_CREATE_SUSPENDED | _CREATE_NO_WINDOW,
        )
        job.assign(int(proc._handle))
        _resume(proc.pid)
        killed = _wait(proc, timeout_seconds, cancel)
        if killed is not None:
            _stop(job, proc)
            log_handled_failure(
                logger,
                "Experiment timed out" if killed == "timeout" else "Experiment cancelled",
            )
            body = _report(
                validated,
                status="timed_out" if killed == "timeout" else "cancelled",
                failure_category="timeout" if killed == "timeout" else "cancelled",
                error="Experiment timed out" if killed == "timeout" else "Experiment cancelled",
                metrics=None,
                retrieved=None,
                started_at=started_at,
                started=started,
                worker_pid=proc.pid,
                child_pids=_child_pids(run_dir),
                job_limits=applied,
            )
            _write_result(run_dir, body, max_result_bytes)
            return body
        return _collect(
            validated,
            proc,
            run_dir,
            started_at,
            started,
            max_result_bytes,
            job_limits=applied,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        log_handled_failure(logger, "Experiment execution failed")
        if proc is not None and job is not None:
            _stop(job, proc)
        body = _report(
            validated,
            status="execution_failed",
            failure_category="execution",
            error="Experiment execution failed",
            metrics=None,
            retrieved=None,
            started_at=started_at,
            started=started,
            worker_pid=proc.pid if proc is not None else None,
            child_pids=_child_pids(run_dir) if run_dir is not None else [],
            job_limits=_limits_or_none(job),
        )
        if run_dir is not None:
            _write_result(run_dir, body, max_result_bytes)
        return body
    finally:
        if job is not None:
            job.terminate()
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=_SHUTDOWN_SECONDS)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(timeout=_SHUTDOWN_SECONDS)
                except subprocess.TimeoutExpired:
                    pass
        if stderr_handle is not None:
            stderr_handle.close()
        if job is not None:
            job.close()
        if run_dir is not None:
            try:
                _cleanup(run_dir)
            except OSError:
                log_handled_failure(logger, "Experiment execution failed")


def _run_container(
    spec: ExperimentSpec,
    *,
    workspace: Path,
    dataset: list[dict[str, Any]] | None,
    timeout_seconds: float,
    max_result_bytes: int,
    control: str,
    corpus_policy: str,
    delay_seconds: float,
    spawn_attempts: int,
    escape_path: str | None,
    cancel: threading.Event | None,
    container_backend: Any,
    started_at: str,
    started: float,
) -> dict[str, Any]:
    """Run only the container backend. This function does not start the host worker."""
    run_dir: Path | None = None
    try:
        run_dir = _open_run_dir(workspace)
        questions = _questions(spec, dataset)
        request = {
            "protocol": "arc.experiment.worker",
            "version": "1",
            "spec": spec.model_dump(mode="json"),
            "dataset": questions,
            "control": control,
            "corpus_policy": corpus_policy,
            "delay_seconds": delay_seconds,
            "spawn_attempts": spawn_attempts,
            "escape_path": escape_path,
        }
        contained_output(run_dir, _REQUEST).write_text(
            json.dumps(request, sort_keys=True),
            encoding="utf-8",
        )
        outcome = container_backend.execute(
            run_dir=run_dir,
            source_dir=Path(__file__).resolve().parents[1],
            timeout_seconds=timeout_seconds,
            cancel=cancel,
            output_limit=max_result_bytes,
        )
        if not isinstance(outcome, dict):
            raise OSError("Container execution failed")
        kind = outcome.get("outcome")
        output = _read_output(run_dir) if kind == "finished" else None
        if kind == "finished" and output is not None:
            status = output.status
            category = output.failure_category
            error = output.error if output.status != "completed" else None
            metrics = output.metrics if output.status == "completed" else None
            retrieved = output.retrieved_ids if output.status == "completed" else None
            environment_names = output.environment_names
        else:
            status, category, error = _container_failure(outcome)
            metrics = None
            retrieved = None
            environment_names = None
            output = None
        if status == "completed" and not _usable_ids(retrieved):
            status, category, error = "execution_failed", "execution", "Experiment execution failed"
            metrics, retrieved = None, None
        body = _report(
            spec,
            status=status,
            failure_category=category,
            error=error,
            metrics=metrics,
            retrieved=retrieved,
            started_at=started_at,
            started=started,
            worker_pid=None,
            child_pids=[],
            environment_names=environment_names,
            retrieval_configuration=None if output is None else output.retrieval_configuration,
        )
        body["isolation"] = {key: False for key in ISOLATION}
        body["container"] = {
            "secure_execution": outcome.get("secure_execution", "unavailable"),
            "launched": outcome.get("launched") is True,
            "controls": outcome.get("controls") if isinstance(outcome.get("controls"), dict) else {},
        }
        if body["container"]["secure_execution"] != "unavailable":
            body["container"]["secure_execution"] = "unavailable"
        _write_result(run_dir, body, max_result_bytes)
        return body
    except (OSError, ValueError, subprocess.SubprocessError):
        log_handled_failure(logger, "Container execution failed")
        body = _report(
            spec,
            status="execution_failed",
            failure_category="execution",
            error="Container execution failed",
            metrics=None,
            retrieved=None,
            started_at=started_at,
            started=started,
            worker_pid=None,
            child_pids=[],
        )
        body["isolation"] = {key: False for key in ISOLATION}
        body["container"] = {"secure_execution": "unavailable", "launched": False, "controls": {}}
        if run_dir is not None:
            _write_result(run_dir, body, max_result_bytes)
        return body
    finally:
        if run_dir is not None:
            try:
                _cleanup(run_dir)
            except OSError:
                log_handled_failure(logger, "Container execution failed")


def _container_failure(outcome: dict[str, Any]) -> tuple[str, str, str]:
    kind = outcome.get("outcome")
    error = outcome.get("error")
    if not isinstance(error, str) or not error.strip():
        error = "Container execution failed"
    if kind == "timed_out":
        return "timed_out", "timeout", "Experiment timed out"
    if kind == "cancelled":
        return "cancelled", "cancelled", "Experiment cancelled"
    if kind == "rejected":
        return "validation_failed", "validation", error
    return "execution_failed", "execution", error


def _limits_or_none(job: _Job | None) -> dict[str, int] | None:
    if job is None:
        return None
    try:
        return job.snapshot()
    except OSError:
        return None


def _require_limits(job: _Job) -> dict[str, int]:
    """Fail closed when the job object did not keep the configured caps."""
    applied = job.snapshot()
    expected_flags = _JOB_ACTIVE_PROCESS | _JOB_KILL_ON_CLOSE | _JOB_PROCESS_MEMORY | _JOB_JOB_MEMORY
    if (
        applied["job_memory_bytes"] != JOB_MEMORY_BYTES
        or applied["process_memory_bytes"] != JOB_MEMORY_BYTES
        or applied["cpu_rate"] != CPU_RATE
        or applied["active_process_limit"] != ACTIVE_PROCESS_LIMIT
        or (applied["limit_flags"] & expected_flags) != expected_flags
    ):
        raise OSError("Experiment execution failed")
    return applied


def _collect(
    spec: ExperimentSpec,
    proc: subprocess.Popen[Any],
    run_dir: Path,
    started_at: str,
    started: float,
    limit: int,
    *,
    job_limits: dict[str, int],
) -> dict[str, Any]:
    try:
        proc.wait(timeout=_SHUTDOWN_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
    output = _read_output(run_dir)
    failed = proc.returncode not in (0, None) or output is None
    if failed or output is None:
        log_handled_failure(logger, "Experiment execution failed")
        body = _report(
            spec,
            status="execution_failed",
            failure_category="execution",
            error="Experiment execution failed",
            metrics=None,
            retrieved=None,
            started_at=started_at,
            started=started,
            worker_pid=proc.pid,
            child_pids=_child_pids(run_dir),
            environment_names=None if output is None else output.environment_names,
            spawn_accepted=None if output is None else output.spawn_accepted,
            job_limits=job_limits,
        )
        _write_result(run_dir, body, limit)
        return body
    if output.status == "completed" and not _usable_ids(output.retrieved_ids):
        output_status = "execution_failed"
        category = "execution"
        error = "Experiment execution failed"
        metrics = None
        retrieved = None
    else:
        output_status = output.status
        category = output.failure_category
        error = output.error if output.status != "completed" else None
        metrics = output.metrics if output.status == "completed" else None
        retrieved = output.retrieved_ids if output.status == "completed" else None
    if output_status not in {"completed", "validation_failed", "execution_failed", "incomplete"}:
        output_status, category, error = "execution_failed", "execution", "Experiment execution failed"
        metrics, retrieved = None, None
    body = _report(
        spec,
        status=output_status,
        failure_category=category,
        error=error,
        metrics=metrics,
        retrieved=retrieved,
        started_at=started_at,
        started=started,
        worker_pid=proc.pid,
        child_pids=list(output.child_pids) or _child_pids(run_dir),
        environment_names=output.environment_names,
        spawn_accepted=output.spawn_accepted,
        retrieval_configuration=output.retrieval_configuration,
        job_limits=job_limits,
    )
    _write_result(run_dir, body, limit)
    return body


def _wait(
    proc: subprocess.Popen[Any],
    timeout_seconds: float,
    cancel: threading.Event | None,
) -> str | None:
    deadline = time.monotonic() + timeout_seconds
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            return "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timeout"
        try:
            proc.wait(timeout=min(_POLL_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            continue
    return None


def _stop(job: "_Job", proc: subprocess.Popen[Any]) -> None:
    job.terminate()
    try:
        proc.wait(timeout=_SHUTDOWN_SECONDS)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=_SHUTDOWN_SECONDS)
        except subprocess.TimeoutExpired:
            pass


class _Job:
    """A Windows job object that can terminate the worker and its children."""

    def __init__(
        self,
        *,
        memory_bytes: int = JOB_MEMORY_BYTES,
        cpu_rate: int = CPU_RATE,
    ) -> None:
        if memory_bytes < 64 * 1024 * 1024 or cpu_rate < 1 or cpu_rate > 10000:
            raise OSError("Experiment execution failed")
        handle = _kernel().CreateJobObjectW(None, None)
        if not handle:
            raise OSError("Experiment execution failed")
        info = _ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = (
            _JOB_ACTIVE_PROCESS | _JOB_KILL_ON_CLOSE | _JOB_PROCESS_MEMORY | _JOB_JOB_MEMORY
        )
        info.BasicLimitInformation.ActiveProcessLimit = ACTIVE_PROCESS_LIMIT
        info.ProcessMemoryLimit = memory_bytes
        info.JobMemoryLimit = memory_bytes
        if not _kernel().SetInformationJobObject(
            handle,
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
        ):
            _kernel().CloseHandle(handle)
            raise OSError("Experiment execution failed")
        rate = _CpuRate()
        rate.ControlFlags = _CPU_ENABLE | _CPU_HARD_CAP
        rate.CpuRate = cpu_rate
        if not _kernel().SetInformationJobObject(
            handle,
            15,
            ctypes.byref(rate),
            ctypes.sizeof(rate),
        ):
            _kernel().CloseHandle(handle)
            raise OSError("Experiment execution failed")
        if not _kernel().SetHandleInformation(handle, 1, 0):
            _kernel().CloseHandle(handle)
            raise OSError("Experiment execution failed")
        self.handle = handle

    def snapshot(self) -> dict[str, int]:
        """Read back the limits the operating system stored on this job."""
        info = _ExtendedLimits()
        rate = _CpuRate()
        returned = wintypes.DWORD()
        if not _kernel().QueryInformationJobObject(
            self.handle,
            9,
            ctypes.byref(info),
            ctypes.sizeof(info),
            ctypes.byref(returned),
        ):
            raise OSError("Experiment execution failed")
        if not _kernel().QueryInformationJobObject(
            self.handle,
            15,
            ctypes.byref(rate),
            ctypes.sizeof(rate),
            ctypes.byref(returned),
        ):
            raise OSError("Experiment execution failed")
        return {
            "job_memory_bytes": int(info.JobMemoryLimit),
            "process_memory_bytes": int(info.ProcessMemoryLimit),
            "cpu_rate": int(rate.CpuRate),
            "active_process_limit": int(info.BasicLimitInformation.ActiveProcessLimit),
            "limit_flags": int(info.BasicLimitInformation.LimitFlags),
        }

    def assign(self, process_handle: int) -> None:
        if not _kernel().AssignProcessToJobObject(self.handle, wintypes.HANDLE(process_handle)):
            raise OSError("Experiment execution failed")

    def terminate(self) -> None:
        _kernel().TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        if self.handle:
            _kernel().CloseHandle(self.handle)
            self.handle = None


def _resume(pid: int) -> None:
    snapshot = _kernel().CreateToolhelp32Snapshot(0x00000004, 0)
    if not snapshot:
        raise OSError("Experiment execution failed")
    entry = _ThreadEntry()
    entry.dwSize = ctypes.sizeof(_ThreadEntry)
    resumed = 0
    try:
        found = _kernel().Thread32First(snapshot, ctypes.byref(entry))
        while found:
            if entry.th32OwnerProcessID == pid:
                thread = _kernel().OpenThread(0x0002, False, entry.th32ThreadID)
                if thread:
                    _kernel().ResumeThread(thread)
                    _kernel().CloseHandle(thread)
                    resumed += 1
            found = _kernel().Thread32Next(snapshot, ctypes.byref(entry))
    finally:
        _kernel().CloseHandle(snapshot)
    if resumed == 0:
        raise OSError("Experiment execution failed")


def _child_env() -> dict[str, str]:
    env = {key: os.environ[key] for key in _ENV_ALLOW if key in os.environ}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["PYTHONUTF8"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env.update(_model_cache_env())
    return env


def _model_cache_env() -> dict[str, str]:
    """Point the child at the default local Hugging Face cache when it exists.

    The request never carries this path. Tokens and other parent environment
    variables are not copied. A missing cache leaves dense modes unable to
    start, and the worker reports that as an initialization failure.
    """
    root = Path.home() / ".cache" / "huggingface"
    hub = root / "hub"
    try:
        available = (
            root.is_dir()
            and not root.is_symlink()
            and hub.is_dir()
            and not hub.is_symlink()
        )
    except OSError:
        return {}
    if not available:
        return {}
    hub_path = str(hub)
    return {
        "HF_HOME": str(root),
        "HF_HUB_CACHE": hub_path,
        "HUGGINGFACE_HUB_CACHE": hub_path,
    }


def _child_pids(run_dir: Path | None) -> list[int]:
    if run_dir is None:
        return []
    try:
        path = contained_output(run_dir, _CHILD_PID)
    except ValueError:
        return []
    if not path.exists() or path.is_symlink():
        return []
    text = path.read_text(encoding="utf-8")[:200]
    pids = []
    for item in text.split():
        if item.isdigit():
            pids.append(int(item))
    return pids


def _read_output(run_dir: Path) -> WorkerOutput | None:
    try:
        path = contained_output(run_dir, _RETAINED)
        if not path.exists() or path.is_symlink():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        return WorkerOutput.model_validate(payload)
    except (OSError, UnicodeError, json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


def _usable_ids(retrieved: Any) -> bool:
    if _complete_ids(retrieved):
        return True
    if not isinstance(retrieved, dict):
        return False
    required = {"bm25", "vector", "hybrid_rrf", "hybrid_rrf_rerank"}
    if not required <= set(retrieved):
        return False
    return all(_id_rows(retrieved.get(name)) for name in required)


def _id_rows(rows: Any) -> bool:
    if not isinstance(rows, list) or not rows:
        return False
    for row in rows:
        if not isinstance(row, dict):
            return False
        if not isinstance(row.get("query_id"), str) or not isinstance(row.get("chunk_ids"), list):
            return False
    return True


def _complete_ids(retrieved: Any) -> bool:
    if not isinstance(retrieved, dict):
        return False
    for role in ("baseline", "candidate"):
        rows = retrieved.get(role)
        if not isinstance(rows, list) or not rows:
            return False
        for row in rows:
            if not isinstance(row, dict):
                return False
            if not isinstance(row.get("query_id"), str) or not isinstance(row.get("chunk_ids"), list):
                return False
    return True


def _questions(spec: ExperimentSpec, dataset: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    rows = dataset if dataset is not None else _load_registered_dataset(spec.dataset_id)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Dataset is empty")
    selected = rows[: spec.constraints.max_queries]
    for item in selected:
        if not isinstance(item, dict) or "query_id" not in item or "question" not in item:
            raise ValueError("Dataset row is invalid")
    return selected


def _load_registered_dataset(dataset_id: str) -> list[dict[str, Any]]:
    record = DATASETS.get(dataset_id)
    if record is None:
        raise ValueError("Unknown dataset")
    relative = record.get("path")
    if not isinstance(relative, str):
        raise ValueError("Unknown dataset")
    path = Path(__file__).resolve().parents[2] / relative
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        raise ValueError("Dataset is empty")
    return loaded


def _open_run_dir(workspace: Path) -> Path:
    root = Path(workspace).resolve()
    if root.is_symlink():
        raise ValueError("Invalid workspace")
    root.mkdir(parents=True, exist_ok=True)
    run_dir = root / uuid.uuid4().hex
    run_dir.mkdir()
    if run_dir.is_symlink() or not run_dir.resolve().is_relative_to(root):
        raise ValueError("Invalid workspace")
    scratch = run_dir / "scratch"
    scratch.mkdir()
    (scratch / "note.txt").write_text("temporary", encoding="utf-8")
    return run_dir


def _write_result(run_dir: Path, body: dict[str, Any], limit: int) -> None:
    path = contained_output(run_dir, _RETAINED)
    encoded = json.dumps(body, indent=2) + "\n"
    if len(encoded.encode("utf-8")) > limit:
        encoded = json.dumps(
            {
                "status": "incomplete",
                "failure_category": "incomplete",
                "error": "Experiment result exceeded the disk limit",
                "isolation": body.get("isolation") if isinstance(body.get("isolation"), dict) else dict(ISOLATION),
                "held_out": False,
                "generalization": False,
                "metrics": None,
                "retrieved_ids": None,
                "worker_pid": body.get("worker_pid"),
            }
        ) + "\n"
        body.clear()
        body.update(json.loads(encoded))
    path.write_text(encoded, encoding="utf-8")


def _cleanup(run_dir: Path) -> None:
    root = run_dir.resolve()
    for child in list(run_dir.iterdir()):
        if child.name == _RETAINED:
            continue
        _remove_workspace_entry(root, child)


def _remove_workspace_entry(root: Path, child: Path) -> None:
    for _ in range(10):
        try:
            if child.is_symlink() or not child.resolve().is_relative_to(root):
                if child.is_symlink():
                    child.unlink()
                return
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            return
        except PermissionError:
            time.sleep(0.05)
        except OSError:
            return


def _report(
    spec: ExperimentSpec,
    *,
    status: str,
    failure_category: str | None,
    error: str | None,
    metrics: dict[str, Any] | None,
    retrieved: dict[str, list[dict[str, str]]] | None,
    started_at: str,
    started: float,
    worker_pid: int | None = None,
    child_pids: list[int] | None = None,
    environment_names: list[str] | None = None,
    spawn_accepted: int | None = None,
    retrieval_configuration: dict[str, Any] | None = None,
    job_limits: dict[str, int] | None = None,
) -> dict[str, Any]:
    outputs = set(spec.expected_outputs)
    body = {
        "status": status,
        "failure_category": failure_category,
        "error": error,
        "started_at": started_at,
        "finished_at": _now(),
        "duration_seconds": round(time.perf_counter() - started, 6),
        "dataset_id": spec.dataset_id,
        "split": spec.split,
        "held_out": False,
        "generalization": False,
        "seed": spec.seed,
        "methods": {"baseline": spec.baseline.name, "candidate": spec.candidate.name},
        "metrics": metrics if "metric_summary" in outputs and status == "completed" else None,
        "retrieved_ids": retrieved if "retrieved_ids" in outputs and status == "completed" else None,
        "artifacts": [_RETAINED],
        "spec": spec.model_dump(),
        "isolation": dict(ISOLATION) if host_worker_available() else {key: False for key in ISOLATION},
        "worker_pid": worker_pid,
        "child_pids": list(child_pids or []),
    }
    if retrieval_configuration is not None:
        body["retrieval_configuration"] = retrieval_configuration
    if environment_names is not None:
        body["environment_names"] = list(environment_names)
    if spawn_accepted is not None:
        body["spawn_accepted"] = spawn_accepted
    if job_limits is not None:
        body["job_limits"] = {
            "job_memory_bytes": job_limits["job_memory_bytes"],
            "process_memory_bytes": job_limits["process_memory_bytes"],
            "cpu_rate": job_limits["cpu_rate"],
            "active_process_limit": job_limits["active_process_limit"],
        }
    return body


def _authorization_refusal(
    *,
    authorizer: Any,
    journal: Any,
    explicit: Any,
    workspace: Path,
    spec: ExperimentSpec,
    execution_class: str,
    started_at: str,
    started: float,
) -> dict[str, Any] | None:
    """Record the live decision. A journal does not grant a class this function starts."""
    from permissions.authorization import (
        AuthorizationError,
        AuthorizationJournal,
        ExplicitAuthorization,
        ExecutionScope,
        authorize_execution,
        fingerprint_inputs,
        workspace_label,
    )
    from permissions.policy import EXECUTION_PREREQUISITES, PermissionAuthorizer

    def denied(reason: str, record_id: str | None = None) -> dict[str, Any]:
        body = _finish(
            status="permission_denied",
            failure_category="permission",
            error="Experiment execution is not authorised",
            started_at=started_at,
            started=started,
            spec=spec,
        )
        permission = {"action": "execution", "target": execution_class, "allowed": False, "reason": reason}
        if record_id is not None:
            permission["authorization_record_id"] = record_id
        return {**body, "permission": permission}

    if not isinstance(authorizer, PermissionAuthorizer) or not isinstance(journal, AuthorizationJournal):
        return denied("authorization_missing")
    if explicit is not None and not isinstance(explicit, ExplicitAuthorization):
        return denied("authorization_missing")
    scope = ExecutionScope(
        workspace_id=workspace_label(workspace),
        execution_class=execution_class,
        input_fingerprint=fingerprint_inputs(spec.model_dump(mode="json")),
    )
    try:
        record = authorize_execution(
            authorizer,
            journal=journal,
            requester="experiment_runner",
            scope=scope,
            explicit=explicit,
        )
    except AuthorizationError:
        return denied("persistence_failed")
    if record.decision != "approved" or EXECUTION_PREREQUISITES.get(execution_class) is not None:
        return denied(record.reason_code, record.record_id)
    return None


def _finish(
    *,
    status: str,
    failure_category: str,
    error: str,
    started_at: str,
    started: float,
    spec: ExperimentSpec | None = None,
    isolation: dict[str, bool] | None = None,
) -> dict[str, Any]:
    if isolation is None:
        reported = dict(ISOLATION) if host_worker_available() else {key: False for key in ISOLATION}
    else:
        reported = dict(isolation)
    return {
        "status": status,
        "failure_category": failure_category,
        "error": error,
        "started_at": started_at,
        "finished_at": _now(),
        "duration_seconds": round(time.perf_counter() - started, 6),
        "dataset_id": spec.dataset_id if spec is not None else None,
        "split": spec.split if spec is not None else None,
        "held_out": False,
        "generalization": False,
        "metrics": None,
        "retrieved_ids": None,
        "artifacts": [],
        "isolation": reported,
        "worker_pid": None,
        "child_pids": [],
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
