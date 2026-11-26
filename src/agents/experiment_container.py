"""Opt-in Docker execution contract for the experiment worker.

The default supervisor does not use this module. A caller that supplies a
``DockerWorkerBackend`` never falls back to the host worker. Command
construction is not evidence that the operating system enforced the
controls. ``secure_execution`` stays ``unavailable`` until a real container
run has verified every mandatory control. This module does not pull images
or start a daemon.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_STATUS_CONFIGURED = "configured"
_STATUS_VERIFIED = "verified"
_STATUS_UNAVAILABLE = "unavailable"
_STATUS_NOT_TESTED = "not_tested"
_STATUS_INCONCLUSIVE = "inconclusive"
_STATUSES = frozenset(
    {
        _STATUS_CONFIGURED,
        _STATUS_VERIFIED,
        _STATUS_UNAVAILABLE,
        _STATUS_NOT_TESTED,
        _STATUS_INCONCLUSIVE,
    }
)

CONTAINER_USER = "10001:10001"
CONTAINER_CPUS = "0.5"
CONTAINER_MEMORY = "4g"
CONTAINER_MEMORY_BYTES = 4 * 1024 * 1024 * 1024
CONTAINER_PIDS = 4
CONTAINER_NETWORK = "none"
SOURCE_DEST = "/opt/arc/src"
WORK_DEST = "/work"
DATASET_ROOT = "/opt/arc/input"
DATASET_DEST = "/opt/arc/input/datasets"
_PACKAGES = ("agents", "retrieval", "evaluation", "embeddings")
WORKER_IMAGE_REPOSITORY = "arc-experiment-worker"
WORKER_DEFINITION = "docker/experiment-worker/Dockerfile"
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_IMAGE = re.compile(r"^[a-z0-9]+(?:[._-][a-z0-9]+)*(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)*@sha256:[0-9a-f]{64}$")
_DEST = re.compile(r"^/[a-z0-9][a-z0-9/_.-]{0,80}$")
_NAME = re.compile(r"^arc-exp-[a-f0-9]{32}$")
_ROOT_USERS = frozenset({"0", "0:0", "root", "root:root"})
_CLI_ENV = (
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "PATH",
    "PATHEXT",
    "TEMP",
    "TMP",
)
_WORKER_ENV = (
    ("PYTHONPATH", SOURCE_DEST),
    ("PYTHONUTF8", "1"),
    ("PYTHONNOUSERSITE", "1"),
    ("PYTHONIOENCODING", "utf-8"),
    ("PYTHONDONTWRITEBYTECODE", "1"),
    ("TMPDIR", "/tmp"),
    ("ARC_DATASET_ROOT", DATASET_ROOT),
    ("OPENBLAS_NUM_THREADS", "1"),
    ("OMP_NUM_THREADS", "1"),
    ("MKL_NUM_THREADS", "1"),
    ("HF_HUB_OFFLINE", "1"),
    ("TRANSFORMERS_OFFLINE", "1"),
    ("HF_HUB_DISABLE_TELEMETRY", "1"),
)
_MANDATORY = (
    "network_isolation",
    "read_only_root",
    "writable_mount_boundary",
    "non_root_identity",
    "cpu_limit",
    "memory_limit",
    "pid_limit",
    "timeout_cleanup",
    "cancellation_cleanup",
    "image_identity",
)

Runner = Callable[[list[str], Path], Any]
Inspector = Callable[[str], str | None]
_UNSET = object()


class ContainerRejected(ValueError):
    """The container contract refused to launch. The host worker must not run."""


@dataclass(frozen=True)
class ContainerWorkerConfig:
    """Pinned image and the limits the command is allowed to request."""

    image: str
    expected_digest: str
    user: str = CONTAINER_USER
    cpus: str = CONTAINER_CPUS
    memory: str = CONTAINER_MEMORY
    pids_limit: int = CONTAINER_PIDS
    network: str = CONTAINER_NETWORK
    read_only_root: bool = True
    drop_capabilities: tuple[str, ...] = ("ALL",)
    no_new_privileges: bool = True


@dataclass(frozen=True)
class ContainerPlan:
    """A docker CLI command that has not been executed."""

    argv: list[str]
    image: str
    digest: str
    name: str
    controls: dict[str, str]


def select_execution_backend(
    container_backend: Any,
    *,
    require_os_isolation: bool,
    require_network_isolation: bool,
) -> str:
    """Choose ``host``, ``container``, or ``refused`` before any process starts."""
    if container_backend is None and not require_os_isolation and not require_network_isolation:
        return "host"
    if container_backend is None:
        return "refused"
    return "container"


def container_capability_report(
    *,
    cli_present: bool,
    engine_reachable: bool,
    worker_definition_present: bool,
) -> dict[str, str]:
    """Report the contract. A daemon version check does not verify isolation."""
    daemon = _STATUS_CONFIGURED if cli_present and engine_reachable else _STATUS_UNAVAILABLE
    definition = _STATUS_CONFIGURED if worker_definition_present else _STATUS_UNAVAILABLE
    report = {
        "docker_daemon": daemon,
        "worker_image_definition": definition,
        "image_identity": _STATUS_NOT_TESTED,
        "container_execution": _STATUS_UNAVAILABLE,
        "network_isolation": _STATUS_CONFIGURED,
        "read_only_root": _STATUS_CONFIGURED,
        "writable_mount_boundary": _STATUS_CONFIGURED,
        "non_root_identity": _STATUS_CONFIGURED,
        "cpu_limit": _STATUS_CONFIGURED,
        "memory_limit": _STATUS_CONFIGURED,
        "pid_limit": _STATUS_CONFIGURED,
        "timeout_cleanup": _STATUS_CONFIGURED,
        "cancellation_cleanup": _STATUS_CONFIGURED,
        "supervisor_death_cleanup": _STATUS_CONFIGURED,
        "host_path_mapping": _STATUS_NOT_TESTED,
        "secure_execution": _STATUS_UNAVAILABLE,
    }
    _require_known_statuses(report)
    return report


def opt_in_isolation_check() -> dict[str, Any]:
    """Entry point for a future disposable-image test. It never launches Docker."""
    if os.environ.get("ARC_CONTAINER_ISOLATION_TEST") != "1":
        return {"secure_execution": _STATUS_UNAVAILABLE, "launched": False, "reason": "not_requested"}
    if not os.environ.get("ARC_EXPERIMENT_WORKER_IMAGE"):
        return {"secure_execution": _STATUS_NOT_TESTED, "launched": False, "reason": "image_not_prepared"}
    return {"secure_execution": _STATUS_NOT_TESTED, "launched": False, "reason": "container_run_not_executed"}


def validate_container_config(config: ContainerWorkerConfig) -> str:
    """Return the pinned digest or reject an image that could float or run as root."""
    if not isinstance(config, ContainerWorkerConfig):
        raise ContainerRejected("Container security option is unavailable")
    image = config.image.strip()
    digest = config.expected_digest.strip()
    if (
        _IMAGE.fullmatch(image) is None
        or _DIGEST.fullmatch(digest) is None
        or not image.endswith("@" + digest)
        or ":latest" in image
        or "pull" in image
    ):
        raise ContainerRejected("Container image is not pinned")
    if config.user.strip() in _ROOT_USERS or config.user.strip() != CONTAINER_USER:
        raise ContainerRejected("Container security option is unavailable")
    if (
        config.network != CONTAINER_NETWORK
        or config.read_only_root is not True
        or config.no_new_privileges is not True
        or config.drop_capabilities != ("ALL",)
        or config.cpus != CONTAINER_CPUS
        or config.memory != CONTAINER_MEMORY
        or isinstance(config.pids_limit, bool)
        or config.pids_limit != CONTAINER_PIDS
    ):
        raise ContainerRejected("Container security option is unavailable")
    return digest


def validate_mount(host: Path, dest: str, *, read_only: bool, role: str) -> None:
    """Reject a bind that is broad, a symlink, or the Docker socket."""
    if role not in {"package", "work", "datasets"}:
        raise ContainerRejected("Container mount is not allowed")
    if role == "work" and read_only:
        raise ContainerRejected("Container mount is not allowed")
    if role != "work" and not read_only:
        raise ContainerRejected("Container mount is not allowed")
    if _DEST.fullmatch(dest) is None or dest in {"/", "/opt", "/opt/arc"}:
        raise ContainerRejected("Container mount is not allowed")
    if not isinstance(host, Path):
        raise ContainerRejected("Container mount is not allowed")
    text = str(host)
    folded = text.casefold()
    if (
        not text.strip()
        or "\x00" in text
        or "\n" in text
        or "\r" in text
        or "," in text
        or "=" in text
        or text.endswith("docker.sock")
        or "docker_engine" in folded
        or folded.startswith("//./pipe")
        or folded.startswith("\\\\.\\pipe")
    ):
        raise ContainerRejected("Container mount is not allowed")
    try:
        if host.is_symlink():
            raise ContainerRejected("Container mount is not allowed")
        resolved = host.resolve()
    except OSError as exc:
        raise ContainerRejected("Container mount is not allowed") from exc
    if resolved.is_symlink() or not resolved.exists() or not resolved.is_dir():
        raise ContainerRejected("Container mount is not allowed")
    if _is_broad_mount(resolved, role):
        raise ContainerRejected("Container mount is not allowed")
    if (resolved / ".env").exists() or (resolved / ".git").exists():
        raise ContainerRejected("Container mount is not allowed")


OBSERVE_PROBE_NAME = "probe_observe.py"
OBSERVE_PROBE_SCRIPT = """\
import json
import os
import socket


def _write(path):
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as exc:
        return exc.errno
    try:
        os.write(fd, b"x")
    finally:
        os.close(fd)
    return "wrote"


def _read(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError as exc:
        return "errno:%s" % exc.errno


kind = "unset"
err = None
sock = socket.socket()
sock.settimeout(2)
try:
    sock.connect(("192.0.2.1", 9))
    kind = "connected"
except OSError as exc:
    kind = type(exc).__name__
    err = exc.errno
finally:
    sock.close()

dns_kind = "unset"
try:
    socket.getaddrinfo("invalid.invalid", 9)
    dns_kind = "resolved"
except socket.gaierror:
    dns_kind = "gaierror"
except OSError as exc:
    dns_kind = "oserror:%s" % exc.errno

tmp_mounts = []
try:
    with open("/proc/mounts", encoding="utf-8") as handle:
        tmp_mounts = [line.rstrip() for line in handle if " /tmp " in line]
except OSError:
    tmp_mounts = []

body = {
    "uid": os.getuid(),
    "gid": os.getgid(),
    "interfaces": sorted(os.listdir("/sys/class/net")),
    "connect_kind": kind,
    "connect_errno": err,
    "dns_kind": dns_kind,
    "writes": {
        "root": _write("/arc-probe-write"),
        "package": _write("/opt/arc/src/agents/arc-probe-write"),
        "dataset": _write("/opt/arc/input/datasets/arc-probe-write"),
        "work": _write("/work/arc-probe-write"),
        "tmp": _write("/tmp/arc-probe-write"),
    },
    "cpu_max": _read("/sys/fs/cgroup/cpu.max"),
    "cpu_quota": _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"),
    "cpu_period": _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us"),
    "memory_max": _read("/sys/fs/cgroup/memory.max"),
    "memory_limit": _read("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
    "pids_max": _read("/sys/fs/cgroup/pids.max"),
    "pids_legacy": _read("/sys/fs/cgroup/pids/pids.max"),
    "tmp_mounts": tmp_mounts,
}
with open("/work/probe-result.json", "w", encoding="utf-8") as handle:
    json.dump(body, handle)
    handle.write("\\n")
import time
time.sleep(12)
"""
_OBSERVE_SHA256 = hashlib.sha256(OBSERVE_PROBE_SCRIPT.encode("utf-8")).hexdigest()
_PROBES = {
    "observe": (
        "python",
        "-c",
        "import hashlib,pathlib,runpy,sys; "
        "p=pathlib.Path('/work/probe_observe.py'); "
        "sys.exit(2) if hashlib.sha256(p.read_bytes()).hexdigest()!='%s' else "
        "runpy.run_path(str(p), run_name='__main__')" % _OBSERVE_SHA256,
    ),
}


def build_worker_command(
    config: ContainerWorkerConfig,
    *,
    name: str,
    source_dir: Path,
    run_dir: Path,
    docker_bin: str = "docker",
    probe: str | None = None,
) -> ContainerPlan:
    """Build ``docker run`` arguments. This function does not execute them."""
    digest = validate_container_config(config)
    if _NAME.fullmatch(name) is None or _unsafe_bin(docker_bin):
        raise ContainerRejected("Container security option is unavailable")
    package_mounts = []
    for package in _PACKAGES:
        host = source_dir / package
        dest = f"{SOURCE_DEST}/{package}"
        validate_mount(host, dest, read_only=True, role="package")
        package_mounts.append((host, dest))
    dataset_dir = source_dir.parent / "datasets"
    validate_mount(dataset_dir, DATASET_DEST, read_only=True, role="datasets")
    validate_mount(run_dir, WORK_DEST, read_only=False, role="work")
    resolved = {path.resolve() for path, _dest in package_mounts}
    resolved.add(dataset_dir.resolve())
    if run_dir.resolve() in resolved or source_dir.resolve() in resolved:
        raise ContainerRejected("Container mount is not allowed")
    argv = [
        docker_bin,
        "run",
        "--name",
        name,
        "--label",
        f"arc.run-token={name.removeprefix('arc-exp-')}",
        "--rm",
        "--network",
        CONTAINER_NETWORK,
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges:true",
        "--pids-limit",
        str(CONTAINER_PIDS),
        "--memory",
        CONTAINER_MEMORY,
        "--cpus",
        CONTAINER_CPUS,
        "--user",
        CONTAINER_USER,
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,size=67108864",
    ]
    for host, dest in package_mounts:
        argv.extend(["--mount", _bind(host, dest, read_only=True)])
    argv.extend(
        [
            "--mount",
            _bind(dataset_dir, DATASET_DEST, read_only=True),
            "--mount",
            _bind(run_dir, WORK_DEST, read_only=False),
            "--workdir",
            WORK_DEST,
        ]
    )
    for key, value in _WORKER_ENV:
        argv.extend(["-e", f"{key}={value}"])
    if probe is None:
        command = ("python", "-m", "agents.experiment_worker", WORK_DEST, "request.json", "result.json")
    elif probe not in _PROBES:
        raise ContainerRejected("Container security option is unavailable")
    else:
        command = _PROBES[probe]
    argv.extend([config.image, *command])
    _reject_unsafe_argv(argv)
    controls = classify_command(argv)
    if any(controls[name] != _STATUS_CONFIGURED for name in _MANDATORY if name != "image_identity"):
        raise ContainerRejected("Container security option is unavailable")
    controls["image_identity"] = _STATUS_CONFIGURED
    controls["secure_execution"] = _STATUS_UNAVAILABLE
    controls["host_path_mapping"] = _STATUS_NOT_TESTED
    return ContainerPlan(argv=argv, image=config.image, digest=digest, name=name, controls=controls)


def classify_command(argv: list[str]) -> dict[str, str]:
    """Label controls from an argument list. Labels are not operating-system proof."""
    network = _pair(argv, "--network")
    report = {
        "network_isolation": _STATUS_CONFIGURED if network == CONTAINER_NETWORK else _STATUS_UNAVAILABLE,
        "read_only_root": _STATUS_CONFIGURED if "--read-only" in argv else _STATUS_UNAVAILABLE,
        "writable_mount_boundary": _STATUS_CONFIGURED if _mounts_are_bounded(argv) else _STATUS_UNAVAILABLE,
        "non_root_identity": _STATUS_CONFIGURED if _pair(argv, "--user") == CONTAINER_USER else _STATUS_UNAVAILABLE,
        "cpu_limit": _STATUS_CONFIGURED if _pair(argv, "--cpus") == CONTAINER_CPUS else _STATUS_UNAVAILABLE,
        "memory_limit": _STATUS_CONFIGURED if _pair(argv, "--memory") == CONTAINER_MEMORY else _STATUS_UNAVAILABLE,
        "pid_limit": _STATUS_CONFIGURED if _pair(argv, "--pids-limit") == str(CONTAINER_PIDS) else _STATUS_UNAVAILABLE,
        "timeout_cleanup": _STATUS_CONFIGURED if "--name" in argv and "--rm" in argv else _STATUS_UNAVAILABLE,
        "cancellation_cleanup": _STATUS_CONFIGURED if "--name" in argv and "--rm" in argv else _STATUS_UNAVAILABLE,
        "image_identity": _STATUS_CONFIGURED if any(_IMAGE.fullmatch(item) for item in argv) else _STATUS_UNAVAILABLE,
        "docker_socket": _STATUS_UNAVAILABLE if _socket_present(argv) else _STATUS_CONFIGURED,
        "host_path_mapping": _STATUS_NOT_TESTED,
        "secure_execution": _STATUS_UNAVAILABLE,
    }
    _require_known_statuses(report)
    if _STATUS_VERIFIED in report.values():
        raise ContainerRejected("Container security option is unavailable")
    return report


def _refuse_unauthorised_container(
    authorizer: Any,
    journal: Any,
    explicit: Any,
    workspace: Path,
) -> dict[str, Any] | None:
    """Return a rejection until a live policy check approves this class. A file is not enough."""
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

    controls = {"secure_execution": _STATUS_UNAVAILABLE, "container_execution": _STATUS_UNAVAILABLE}
    refusal = _outcome("rejected", "Container execution is not authorised", controls, launched=False, cleanup=[])
    if not isinstance(authorizer, PermissionAuthorizer) or not isinstance(journal, AuthorizationJournal):
        return refusal
    if explicit is not None and not isinstance(explicit, ExplicitAuthorization):
        return refusal
    scope = ExecutionScope(
        workspace_id=workspace_label(workspace),
        execution_class="container",
        input_fingerprint=fingerprint_inputs({"entry": "container_backend"}),
    )
    try:
        record = authorize_execution(
            authorizer,
            journal=journal,
            requester="container_backend",
            scope=scope,
            explicit=explicit,
        )
    except AuthorizationError:
        return refusal
    if record.decision != "approved" or EXECUTION_PREREQUISITES.get("container") is not None:
        return refusal
    return None


class DockerWorkerBackend:
    """Run one prepared worker container, or refuse before any host fallback."""

    def __init__(
        self,
        config: ContainerWorkerConfig,
        *,
        runner: Runner | None = None,
        inspector: Inspector | None = None,
        docker_bin: str | None | object = _UNSET,
        enable_guardian: bool = True,
        guardian_starter: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._runner = runner if runner is not None else default_runner
        self._inspector = inspector if inspector is not None else default_inspector
        self._docker_bin = shutil.which("docker") if docker_bin is _UNSET else docker_bin
        self._enable_guardian = enable_guardian
        self._guardian_starter = guardian_starter
        self.launched_argv: list[str] | None = None

    def execute(
        self,
        *,
        run_dir: Path,
        source_dir: Path,
        timeout_seconds: float,
        cancel: Any = None,
        output_limit: int = 1_048_576,
        probe: str | None = None,
        authorizer: Any = None,
        journal: Any = None,
        explicit: Any = None,
    ) -> dict[str, Any]:
        """Inspect the pinned image and run it. A launch always removes that container name.

        The container class is refused until a live authorization approves it.
        A stored record is not that approval. This method does not launch when
        the prerequisite is unmet.
        """
        blocked = _refuse_unauthorised_container(authorizer, journal, explicit, run_dir)
        if blocked is not None:
            return blocked
        name = "arc-exp-" + uuid.uuid4().hex
        proc: Any = None
        guardian: Any = None
        release_path: Path | None = None
        launched = False
        result: dict[str, Any] | None = None
        stderr_path: Path | None = None
        try:
            if self._docker_bin is None or _unsafe_bin(self._docker_bin):
                raise ContainerRejected("Container daemon is unavailable")
            plan = build_worker_command(
                self.config,
                name=name,
                source_dir=source_dir,
                run_dir=run_dir,
                docker_bin=self._docker_bin,
                probe=probe,
            )
            identity = self._inspector(plan.image)
            if identity is None:
                raise ContainerRejected("Container image is unavailable")
            if identity != plan.digest:
                raise ContainerRejected("Container image identity does not match")
            plan.controls["image_identity"] = _STATUS_CONFIGURED
            plan.controls["secure_execution"] = _STATUS_UNAVAILABLE
            stderr_path = _stderr_path(run_dir)
            if self._enable_guardian:
                release_path = run_dir / "guardian.release"
                ready = release_path.with_name("guardian.ready")
                for marker in (release_path, ready):
                    if marker.is_symlink():
                        raise ContainerRejected("Container cleanup guardian is unavailable")
                    if marker.exists():
                        marker.unlink()
                starter = self._guardian_starter or _start_guardian
                guardian = starter(name, release_path)
                if guardian is None or not _guardian_ready(guardian, ready):
                    raise ContainerRejected("Container cleanup guardian is unavailable")
                plan.controls["supervisor_death_cleanup"] = _STATUS_CONFIGURED
            # Ownership is recorded only after auth, image identity, and guardian readiness.
            # Cleanup decisions must use this record; never delete by name prefix alone.
            from agents.container_reaper import validate_ownership, write_ownership
            from permissions.authorization import workspace_label

            token = name.removeprefix("arc-exp-")
            write_ownership(
                run_dir,
                validate_ownership(
                    workspace_id=workspace_label(run_dir),
                    run_id=run_dir.name if run_dir.name else "run-container",
                    container_name=name,
                    run_token=token,
                ),
            )
            self.launched_argv = list(plan.argv)
            proc = self._runner(self.launched_argv, stderr_path)
            launched = True
            reason = _wait(proc, timeout_seconds, cancel)
            if reason is not None:
                result = _outcome(
                    "timed_out" if reason == "timeout" else "cancelled",
                    "Experiment timed out" if reason == "timeout" else "Experiment cancelled",
                    plan.controls,
                    launched=True,
                    cleanup=[],
                )
            elif _stderr_too_large(stderr_path, output_limit):
                result = _outcome(
                    "failed",
                    "Experiment result exceeded the disk limit",
                    plan.controls,
                    launched=True,
                    cleanup=[],
                )
            elif getattr(proc, "returncode", 1) != 0:
                result = _outcome(
                    "failed",
                    "Container execution failed",
                    plan.controls,
                    launched=True,
                    cleanup=[],
                )
            else:
                result = _outcome("finished", None, plan.controls, launched=True, cleanup=[])
        except ContainerRejected as exc:
            result = _outcome("rejected", str(exc), _unverified_controls(), launched=False, cleanup=[])
        except (OSError, subprocess.SubprocessError):
            result = _outcome(
                "failed",
                "Container execution failed",
                _unverified_controls(),
                launched=False,
                cleanup=[],
            )
        finally:
            if launched and stderr_path is not None and result is not None:
                result["cleanup"].append(self._remove(name, stderr_path))
            _kill(proc)
            _release_guardian(guardian, release_path, launched=launched)
        if result is None:
            result = _outcome(
                "failed",
                "Container execution failed",
                _unverified_controls(),
                launched=False,
                cleanup=[],
            )
        return result

    def _remove(self, name: str, stderr_path: Path) -> list[str]:
        argv = [self._docker_bin or "docker", "rm", "-f", name]
        _reject_unsafe_argv(argv)
        try:
            proc = self._runner(argv, stderr_path)
            _wait(proc, 5, None)
            _kill(proc)
        except (OSError, subprocess.SubprocessError, ContainerRejected):
            pass
        return argv


def _start_guardian(name: str, release_path: Path) -> subprocess.Popen[str]:
    """Start the host process that removes this container if we are killed."""
    token = name.removeprefix("arc-exp-")
    env = _cli_env()
    for key in ("USERPROFILE", "HOMEDRIVE", "HOMEPATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    env["PYTHONUTF8"] = "1"
    log_path = release_path.parent / "guardian.stderr"
    handle = log_path.open("w", encoding="utf-8")
    try:
        guardian = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "agents.container_guardian",
                str(os.getpid()),
                name,
                token,
                str(release_path.resolve()),
            ],
            cwd=str(release_path.parent),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    finally:
        handle.close()
    return guardian


def _guardian_ready(guardian: Any, ready: Path, timeout_seconds: float = 10.0) -> bool:
    """Wait until the guardian holds the supervisor handle and can find Docker."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if guardian.poll() is not None:
            return False
        if ready.is_file() and not ready.is_symlink():
            return True
        time.sleep(0.05)
    return False


def _release_guardian(guardian: Any, release_path: Path | None, *, launched: bool) -> None:
    """Hand the container name to the guardian's bounded sweep.

    The guardian is left running after a launch so it can remove a container
    whose creation finished after ``docker rm -f``. Without a launch there is
    no container to sweep, so the guardian is stopped.
    """
    if guardian is None or release_path is None:
        return
    if launched:
        try:
            if not release_path.is_symlink():
                release_path.write_text("released\n", encoding="utf-8")
        except OSError:
            pass
        return
    if guardian.poll() is None:
        guardian.kill()
        try:
            guardian.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def default_runner(argv: list[str], stderr_path: Path) -> subprocess.Popen[str]:
    """Start a Docker CLI command. Tests replace this; the suite must not call it."""
    _reject_unsafe_argv(argv)
    stderr_path.parent.mkdir(parents=True, exist_ok=True)
    handle = stderr_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(stderr_path.parent),
            env=_cli_env(),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    except (OSError, subprocess.SubprocessError):
        handle.close()
        raise
    return proc


def default_inspector(image: str) -> str | None:
    """Read one local image id. This does not pull. Tests replace this."""
    if shutil.which("docker") is None or _IMAGE.fullmatch(image) is None:
        return None
    completed = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5,
        check=False,
        env=_cli_env(),
    )
    identity = completed.stdout.strip()
    if completed.returncode != 0 or _DIGEST.fullmatch(identity) is None:
        return None
    return identity


def _outcome(
    outcome: str,
    error: str | None,
    controls: dict[str, str],
    *,
    launched: bool,
    cleanup: list[list[str]],
) -> dict[str, Any]:
    observed = dict(controls)
    observed["secure_execution"] = _STATUS_UNAVAILABLE
    observed["host_path_mapping"] = _STATUS_NOT_TESTED
    if _STATUS_VERIFIED in observed.values():
        observed["secure_execution"] = _STATUS_UNAVAILABLE
        for key, value in list(observed.items()):
            if value == _STATUS_VERIFIED:
                observed[key] = _STATUS_NOT_TESTED
    return {
        "outcome": outcome,
        "error": error,
        "controls": observed,
        "launched": launched,
        "cleanup": cleanup,
        "secure_execution": _STATUS_UNAVAILABLE,
    }


def _unverified_controls() -> dict[str, str]:
    return container_capability_report(
        cli_present=False,
        engine_reachable=False,
        worker_definition_present=False,
    )


def container_mount_source(host: Path) -> str:
    """Convert a host directory to a Docker bind source.

    Windows drive paths keep the drive letter and use forward slashes so
    backslash escapes are not eaten by the mount parser.
    """
    resolved = host.resolve()
    source = resolved.as_posix()
    if os.name == "nt":
        drive = resolved.drive
        if len(drive) != 2 or not drive[0].isalpha() or not source.startswith(drive + "/"):
            raise ContainerRejected("Container mount is not allowed")
    elif not source.startswith("/"):
        raise ContainerRejected("Container mount is not allowed")
    if "\\" in source or "," in source or "=" in source or "\n" in source or "\r" in source:
        raise ContainerRejected("Container mount is not allowed")
    return source


def _bind(host: Path, dest: str, *, read_only: bool) -> str:
    suffix = ",readonly" if read_only else ""
    return f"type=bind,src={container_mount_source(host)},dst={dest}{suffix}"


def _mounts_are_bounded(argv: list[str]) -> bool:
    mounts = [argv[index + 1] for index, item in enumerate(argv[:-1]) if item == "--mount"]
    expected = {f"{SOURCE_DEST}/{package}" for package in _PACKAGES}
    expected.add(DATASET_DEST)
    readonly = set()
    work = None
    for item in mounts:
        if "docker.sock" in item.casefold() or "docker_engine" in item.casefold():
            return False
        dest = item.split("dst=", 1)[-1].split(",", 1)[0]
        if dest == WORK_DEST:
            work = item
            continue
        if ",readonly" not in item or dest not in expected:
            return False
        readonly.add(dest)
    return work is not None and "readonly" not in work and readonly == expected and len(mounts) == len(expected) + 1


def _socket_present(argv: list[str]) -> bool:
    folded = " ".join(argv).casefold()
    return "docker.sock" in folded or "docker_engine" in folded or "/var/run/docker" in folded


def _pair(argv: list[str], flag: str) -> str | None:
    for index, item in enumerate(argv[:-1]):
        if item == flag:
            return argv[index + 1]
    return None


def _reject_unsafe_argv(argv: list[str]) -> None:
    if not argv or argv[1] not in {"run", "rm", "image"}:
        raise ContainerRejected("Container security option is unavailable")
    if any(item == "pull" or item.casefold().startswith("pull") for item in argv):
        raise ContainerRejected("Container image is not pinned")
    if "--privileged" in argv or _pair(argv, "--network") not in {None, CONTAINER_NETWORK}:
        raise ContainerRejected("Container security option is unavailable")
    if _socket_present(argv):
        raise ContainerRejected("Container mount is not allowed")
    for item in argv:
        if "\n" in item or "\r" in item or "\x00" in item:
            raise ContainerRejected("Container security option is unavailable")


def _unsafe_bin(value: str) -> bool:
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        return True
    folded = value.casefold()
    return (
        "docker.sock" in folded
        or "docker_engine" in folded
        or "\x00" in value
        or "\n" in value
        or "/" in Path(value).name
    )


def _is_broad_mount(path: Path, role: str) -> bool:
    resolved = path.resolve()
    if resolved == Path(resolved.anchor) or resolved == Path.home().resolve():
        return True
    try:
        home = Path.home().resolve()
        if home in resolved.parents and resolved.parent == home:
            return True
    except OSError:
        return True
    if role == "package":
        return resolved.name not in _PACKAGES or resolved.parent.name != "src"
    if role == "datasets":
        return resolved.name != "datasets"
    return resolved.name in {"src", "datasets", *_PACKAGES}


def _stderr_path(run_dir: Path) -> Path:
    validate_mount(run_dir, WORK_DEST, read_only=False, role="work")
    path = run_dir / "worker.stderr"
    if path.is_symlink():
        raise ContainerRejected("Container mount is not allowed")
    return path


def _stderr_too_large(path: Path, limit: int) -> bool:
    try:
        return path.is_file() and not path.is_symlink() and path.stat().st_size > limit
    except OSError:
        return True


def _cli_env() -> dict[str, str]:
    return {key: os.environ[key] for key in _CLI_ENV if key in os.environ}


def _wait(proc: Any, timeout_seconds: float, cancel: Any) -> str | None:
    import time

    deadline = time.monotonic() + timeout_seconds
    while proc.poll() is None:
        if cancel is not None and cancel.is_set():
            return "cancelled"
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return "timeout"
        try:
            proc.wait(timeout=min(0.05, remaining))
        except subprocess.TimeoutExpired:
            continue
    return None


def _kill(proc: Any) -> None:
    if proc is not None and proc.poll() is None:
        proc.kill()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass


def _require_known_statuses(report: dict[str, str]) -> None:
    if any(value not in _STATUSES for value in report.values()):
        raise ContainerRejected("Container security option is unavailable")
