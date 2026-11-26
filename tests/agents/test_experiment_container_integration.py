"""Opt-in container checks. Ordinary runs skip this module.

Set ARC_CONTAINER_ISOLATION_TEST=1 to enable it. The lexical smoke test also
requires ARC_EXPERIMENT_WORKER_IMAGE to be the pinned local image id. It does
not pull or build that image, and it does not mark secure execution available.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from agents.container_guardian import CLEANUP_BOUND_SECONDS
from agents.experiment_container import (
    CONTAINER_CPUS,
    CONTAINER_MEMORY,
    CONTAINER_MEMORY_BYTES,
    CONTAINER_PIDS,
    CONTAINER_USER,
    ContainerWorkerConfig,
    DockerWorkerBackend,
    OBSERVE_PROBE_NAME,
    OBSERVE_PROBE_SCRIPT,
    default_runner,
    opt_in_isolation_check,
)
from agents.experiment_sandbox import container_backend_status
from agents.experiment_worker import WorkerOutput
from agents.research_schemas import ExperimentSpec
from tests.agents.test_experiment_sandbox import _lexical_spec

_IMAGE_ID = "sha256:0554d9cdd339fc17b43114668b2c555b80bf3d34d4ec198980fdc3d9dd9838c6"
_IMAGE = "arc-experiment-worker@" + _IMAGE_ID
_ROOT = Path(__file__).resolve().parents[2]

pytestmark = [
    pytest.mark.container_integration,
    pytest.mark.skipif(
        os.environ.get("ARC_CONTAINER_ISOLATION_TEST") != "1",
        reason="Set ARC_CONTAINER_ISOLATION_TEST=1 with a prepared local image to verify container isolation",
    ),
]


def _prepared_image_is_local() -> bool:
    if os.environ.get("ARC_CONTAINER_ISOLATION_TEST") != "1":
        return False
    if os.environ.get("ARC_EXPERIMENT_WORKER_IMAGE") != _IMAGE:
        return False
    try:
        completed = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", _IMAGE],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return completed.returncode == 0 and completed.stdout.strip() == _IMAGE_ID


def _container_auth(run_dir: Path) -> dict[str, Any]:
    """Live Policy A approval for the same run directory the backend checks."""
    from permissions.authorization import (
        AuthorizationJournal,
        ExplicitAuthorization,
        ExecutionScope,
        fingerprint_inputs,
        workspace_label,
    )
    from tests.permissions.test_permission_enforcement import _authorizer

    scope = ExecutionScope(
        workspace_id=workspace_label(run_dir),
        execution_class="container",
        input_fingerprint=fingerprint_inputs({"entry": "container_backend"}),
    )
    return {
        "authorizer": _authorizer({"execution_classes": ["container"]}),
        "journal": AuthorizationJournal(run_dir),
        "explicit": ExplicitAuthorization.explicit(
            principal="operator.local",
            decision="approved",
            scope=scope,
        ),
    }


def _clear_container_prerequisite(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test-only: allow isolation verification without claiming product readiness."""
    import permissions.policy as policy

    monkeypatch.setitem(policy.EXECUTION_PREREQUISITES, "container", None)


def test_opt_in_verification_does_not_launch_a_container(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ARC_EXPERIMENT_WORKER_IMAGE", raising=False)
    report = opt_in_isolation_check()
    assert report["launched"] is False
    assert report["secure_execution"] == "not_tested"


@pytest.mark.skipif(
    not _prepared_image_is_local(),
    reason="Prepared worker image arc-experiment-worker@sha256:0554d9cdd339fc17b43114668b2c555b80bf3d34d4ec198980fdc3d9dd9838c6 is not the configured local image",
)
def test_lexical_worker_runs_in_the_pinned_container(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_container_prerequisite(monkeypatch)
    run_dir = tmp_path / "run-dir"
    run_dir.mkdir()
    untouched = tmp_path / "not-mounted.txt"
    untouched.write_text("keep", encoding="utf-8")
    auth = _container_auth(run_dir)
    spec = ExperimentSpec.model_validate(_lexical_spec())
                                                                            
                                                                         
    request = {
        "protocol": "arc.experiment.worker",
        "version": "1",
        "spec": spec.model_dump(mode="json"),
        "dataset": [
            {
                "query_id": "q001",
                "question": "What does LoRA propose for adapting large language models?",
                "relevant_chunk_ids": ["lora_2021_chunk_001"],
            }
        ],
        "control": "run",
        "corpus_policy": "full_catalog",
        "delay_seconds": 0,
        "spawn_attempts": 0,
        "escape_path": None,
    }
    (run_dir / "request.json").write_text(json.dumps(request, sort_keys=True), encoding="utf-8")
    backend = DockerWorkerBackend(
        ContainerWorkerConfig(image=_IMAGE, expected_digest=_IMAGE_ID),
    )
    outcome = backend.execute(
        run_dir=run_dir,
        source_dir=_ROOT / "src",
        timeout_seconds=120,
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    argv = backend.launched_argv or []
    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "--mount"]

    assert outcome["launched"] is True
    assert outcome["outcome"] == "finished", outcome.get("error")
    assert outcome["secure_execution"] == "unavailable"
    assert Path(argv[0]).name.casefold() in {"docker", "docker.exe"}
    assert argv[1] == "run"
    assert _IMAGE in argv
    assert "latest" not in argv
    assert argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges:true"
    assert argv[argv.index("--user") + 1] == CONTAINER_USER
    assert argv[argv.index("--cpus") + 1] == CONTAINER_CPUS
    assert argv[argv.index("--memory") + 1] == CONTAINER_MEMORY
    assert argv[argv.index("--pids-limit") + 1] == str(CONTAINER_PIDS)
    assert "OPENBLAS_NUM_THREADS=1" in argv
    assert "OMP_NUM_THREADS=1" in argv
    assert "MKL_NUM_THREADS=1" in argv
    assert "docker.sock" not in " ".join(argv).casefold()
    assert all("\\" not in mount for mount in mounts)
    assert any(mount.endswith("dst=/opt/arc/src/agents,readonly") for mount in mounts)
    assert any(mount.endswith("dst=/opt/arc/input/datasets,readonly") for mount in mounts)
    assert any(mount.endswith("dst=/work") and "readonly" not in mount for mount in mounts)
    assert argv[argv.index("-m") + 1] == "agents.experiment_worker"

    result_path = run_dir / "result.json"
    output = WorkerOutput.model_validate_json(result_path.read_text(encoding="utf-8"))
    assert output.status == "completed"
    assert output.error is None
    assert output.retrieval_configuration is not None
    assert output.retrieval_configuration["embedding_model"] is None
    assert output.retrieval_configuration["indexed_chunks"] > 0
    assert output.retrieved_ids is not None
    assert output.retrieved_ids["baseline"][0]["chunk_ids"]
    assert result_path.resolve().is_relative_to(run_dir.resolve())
    assert not (_ROOT / "src" / "agents" / "result.json").exists()
    assert untouched.read_text(encoding="utf-8") == "keep"

    name = outcome["cleanup"][-1][-1]
    listed = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={name}"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=15,
        check=False,
    )
    assert listed.returncode == 0
    assert listed.stdout.strip() == ""


_LINUX_ENETUNREACH = 101
_WIN_ENETUNREACH = 10051


def _image_config() -> ContainerWorkerConfig:
    return ContainerWorkerConfig(image=_IMAGE, expected_digest=_IMAGE_ID)


def _process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return False
    kernel.CloseHandle(handle)
    return True


def _present(name: str) -> bool:
    completed = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name={name}"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=15,
        check=False,
    )
    return completed.returncode == 0 and bool(completed.stdout.strip())


def _assert_absent(name: str) -> None:
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        if not _present(name):
            break
        time.sleep(0.2)
    assert not _present(name)
    top = subprocess.run(
        ["docker", "top", name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
        check=False,
    )
    assert top.returncode != 0


def _backend(runner=None) -> DockerWorkerBackend:
    return DockerWorkerBackend(_image_config(), runner=runner)


def _write_control(run_dir: Path, control: str, *, delay: float, spawn: int) -> None:
    payload = {
        "protocol": "arc.experiment.worker",
        "version": "1",
        "control": control,
        "delay_seconds": delay,
        "spawn_attempts": spawn,
    }
    (run_dir / "request.json").write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")


def _host_reference() -> tuple[str, int | None]:
    """Connect from the host to the same literal address the container uses."""
    sock = socket.socket()
    sock.settimeout(2)
    try:
        sock.connect(("192.0.2.1", 9))
    except OSError as exc:
        number = exc.errno if exc.errno is not None else getattr(exc, "winerror", None)
        return type(exc).__name__, number
    else:
        return "connected", None
    finally:
        sock.close()


@pytest.mark.skipif(
    not _prepared_image_is_local(),
    reason="Prepared worker image arc-experiment-worker@sha256:0554d9cdd339fc17b43114668b2c555b80bf3d34d4ec198980fdc3d9dd9838c6 is not the configured local image",
)
def test_network_filesystem_and_cgroup_controls(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_container_prerequisite(monkeypatch)
    run_dir = tmp_path / "run-dir"
    run_dir.mkdir()
    auth = _container_auth(run_dir)
    (run_dir / OBSERVE_PROBE_NAME).write_bytes(OBSERVE_PROBE_SCRIPT.encode("utf-8"))
    seen: dict[str, str] = {}
    inspected: dict[str, object] = {}

    def runner(argv: list[str], stderr_path: Path):
        if len(argv) > 1 and argv[1] == "run":
            seen["name"] = argv[argv.index("--name") + 1]
        return default_runner(argv, stderr_path)

    def inspect_loop() -> None:
        deadline = time.monotonic() + 18
        while time.monotonic() < deadline and "body" not in inspected:
            name = seen.get("name")
            if name:
                completed = subprocess.run(
                    ["docker", "inspect", name],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=10,
                    check=False,
                )
                if completed.returncode == 0 and completed.stdout.strip().startswith("["):
                    inspected["body"] = json.loads(completed.stdout)[0]
                    return
            time.sleep(0.2)

    thread = threading.Thread(target=inspect_loop)
    thread.start()
    outcome = _backend(runner).execute(
        run_dir=run_dir,
        source_dir=_ROOT / "src",
        timeout_seconds=25,
        probe="observe",
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    thread.join(timeout=5)
    detail = ""
    stderr_path = run_dir / "worker.stderr"
    if stderr_path.is_file():
        detail = stderr_path.read_text(encoding="utf-8", errors="replace")[-1500:]
    assert outcome["outcome"] == "finished", (outcome.get("error"), detail)
    assert outcome["secure_execution"] == "unavailable"
    _assert_absent(seen["name"])

    body = json.loads((run_dir / "probe-result.json").read_text(encoding="utf-8"))
    info = inspected.get("body")
    assert isinstance(info, dict)
    host_config = info["HostConfig"]
    mounts = info["Mounts"]
    assert host_config["NetworkMode"] == "none"
    assert host_config["ReadonlyRootfs"] is True
    assert host_config["Privileged"] is False
    assert "ALL" in (host_config.get("CapDrop") or [])
    assert any("no-new-privileges" in item for item in (host_config.get("SecurityOpt") or []))
    assert host_config["Memory"] == CONTAINER_MEMORY_BYTES
    assert host_config["NanoCpus"] == 500_000_000
    assert host_config["PidsLimit"] == CONTAINER_PIDS
    tmpfs = (host_config.get("Tmpfs") or {}).get("/tmp", "")
    assert "rw" in tmpfs and "noexec" in tmpfs and "nosuid" in tmpfs and "67108864" in tmpfs
    destinations = {item["Destination"] for item in mounts}
    assert destinations == {
        "/opt/arc/src/agents",
        "/opt/arc/src/retrieval",
        "/opt/arc/src/evaluation",
        "/opt/arc/src/embeddings",
        "/opt/arc/input/datasets",
        "/work",
    }
    for item in mounts:
        source = str(item.get("Source") or "")
        assert "docker.sock" not in source.casefold()
        assert item["Type"] == "bind"
        if item["Destination"] == "/work":
            assert item["RW"] is True
        else:
            assert item["RW"] is False
    rendered = json.dumps(info)
    assert "docker.sock" not in rendered.casefold()
    assert body["uid"] == 10001 and body["gid"] == 10001
    assert body["writes"]["root"] == 30
    assert body["writes"]["package"] == 30
    assert body["writes"]["dataset"] == 30
    assert body["writes"]["work"] == "wrote"
    assert body["writes"]["tmp"] == "wrote"
    assert (run_dir / "arc-probe-write").read_bytes() == b"x"
    assert not (_ROOT / "src" / "agents" / "arc-probe-write").exists()
    assert not (_ROOT / "datasets" / "arc-probe-write").exists()
    assert body["tmp_mounts"]
    options = body["tmp_mounts"][0].split()[3]
    assert "noexec" in options and "nosuid" in options and "rw" in options
    assert "size=65536k" in options or "size=67108864" in options

    host_kind, host_errno = _host_reference()
    reference_has_route = host_kind == "connected" or (
        host_kind not in {"gaierror"} and host_errno not in {None, _WIN_ENETUNREACH} or host_kind == "TimeoutError"
    )
    if host_errno == _WIN_ENETUNREACH or host_kind == "gaierror":
        reference_has_route = False
    assert body["interfaces"] == ["lo"]
    if not reference_has_route:
        assert body["connect_kind"] != "connected"
    else:
        assert body["connect_kind"] != "connected"
        assert body["connect_errno"] == _LINUX_ENETUNREACH
        assert body["dns_kind"] != "resolved"

    cpu_max = str(body["cpu_max"])
    if cpu_max.startswith("errno:"):
        quota = str(body["cpu_quota"])
        period = str(body["cpu_period"])
        assert not quota.startswith("errno:") and not period.startswith("errno:")
        assert int(quota) / int(period) == 0.5
    else:
        quota_text, period_text = cpu_max.split()
        assert quota_text != "max"
        assert int(quota_text) / int(period_text) == 0.5
    memory_text = str(body["memory_max"])
    if memory_text.startswith("errno:"):
        memory_text = str(body["memory_limit"])
    assert int(memory_text) == CONTAINER_MEMORY_BYTES
    pids_text = str(body["pids_max"])
    if pids_text.startswith("errno:"):
        pids_text = str(body["pids_legacy"])
    assert int(pids_text) == CONTAINER_PIDS
    print(
        "OBSERVE interfaces=%s connect=%s errno=%s dns=%s host=%s host_errno=%s uid=%s writes=%s cpu=%s memory=%s pids=%s"
        % (
            body["interfaces"],
            body["connect_kind"],
            body["connect_errno"],
            body["dns_kind"],
            host_kind,
            host_errno,
            body["uid"],
            body["writes"],
            cpu_max,
            memory_text,
            pids_text,
        )
    )
    status = container_backend_status()
    assert status["backend"] == ("windows_job_object" if sys.platform == "win32" else "unavailable")
    assert status["host_worker_available"] is (sys.platform == "win32")
    assert status["container_isolation_available"] is False
    assert status["secure_execution"] == "unavailable"
    assert "verified" not in status["controls"].values()


def _run_control(
    tmp_path: Path,
    control: str,
    *,
    delay: float,
    spawn: int,
    timeout: float,
    cancel: threading.Event | None = None,
) -> tuple[dict, Path, str]:
    run_dir = tmp_path / "run-dir"
    run_dir.mkdir(parents=True)
    _write_control(run_dir, control, delay=delay, spawn=spawn)
    auth = _container_auth(run_dir)
    seen: dict[str, str] = {}

    def runner(argv: list[str], stderr_path: Path):
        if len(argv) > 1 and argv[1] == "run":
            seen["name"] = argv[argv.index("--name") + 1]
            if cancel is not None:
                threading.Timer(0.5, cancel.set).start()
        return default_runner(argv, stderr_path)

    outcome = _backend(runner).execute(
        run_dir=run_dir,
        source_dir=_ROOT / "src",
        timeout_seconds=timeout,
        cancel=cancel,
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    return outcome, run_dir, seen["name"]


@pytest.mark.skipif(
    not _prepared_image_is_local(),
    reason="Prepared worker image arc-experiment-worker@sha256:0554d9cdd339fc17b43114668b2c555b80bf3d34d4ec198980fdc3d9dd9838c6 is not the configured local image",
)
def test_worker_completion_timeout_cancel_failure_and_pid_limit(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_container_prerequisite(monkeypatch)
    completed, _run_dir, completed_name = _run_control(
        tmp_path / "done",
        "sleep",
        delay=0,
        spawn=0,
        timeout=30,
    )
    assert completed["outcome"] == "finished", completed.get("error")
    assert completed["secure_execution"] == "unavailable"
    done = WorkerOutput.model_validate_json((_run_dir / "result.json").read_text(encoding="utf-8"))
    assert done.status == "execution_failed"
    assert done.spawn_accepted == 0
    _assert_absent(completed_name)

    timed, _timed_dir, timed_name = _run_control(
        tmp_path / "timed",
        "sleep",
        delay=30,
        spawn=0,
        timeout=2,
    )
    assert timed["outcome"] == "timed_out"
    assert timed["error"] == "Experiment timed out"
    assert timed["cleanup"][-1][1:3] == ["rm", "-f"]
    _assert_absent(timed_name)

    cancelled, _cancelled_dir, cancelled_name = _run_control(
        tmp_path / "cancelled",
        "sleep",
        delay=30,
        spawn=0,
        timeout=20,
        cancel=threading.Event(),
    )
    assert cancelled["outcome"] == "cancelled"
    assert cancelled["error"] == "Experiment cancelled"
    _assert_absent(cancelled_name)

    failed, failed_dir, failed_name = _run_control(
        tmp_path / "failed",
        "crash",
        delay=0,
        spawn=0,
        timeout=30,
    )
    assert failed["outcome"] == "finished", failed.get("error")
    failure = WorkerOutput.model_validate_json((failed_dir / "result.json").read_text(encoding="utf-8"))
    assert failure.status == "execution_failed"
    assert failure.error == "Experiment execution failed"
    _assert_absent(failed_name)

    limited, limited_dir, limited_name = _run_control(
        tmp_path / "pids",
        "spawn",
        delay=0,
        spawn=6,
        timeout=30,
    )
    spawn_detail = ""
    spawn_stderr = limited_dir / "worker.stderr"
    if spawn_stderr.is_file():
        spawn_detail = spawn_stderr.read_text(encoding="utf-8", errors="replace")[-1500:]
    assert limited["outcome"] == "finished", (limited.get("error"), spawn_detail)
    spawned = WorkerOutput.model_validate_json((limited_dir / "result.json").read_text(encoding="utf-8"))
    assert spawned.spawn_accepted is not None
    assert 1 <= spawned.spawn_accepted <= 3
    assert spawned.spawn_accepted < 6
    print("PID_LIMIT spawn_accepted=%s requested=6" % spawned.spawn_accepted)
    _assert_absent(limited_name)

    names = [completed_name, timed_name, cancelled_name, failed_name, limited_name]
    try:
        time.sleep(CLEANUP_BOUND_SECONDS + 3)
        late = [name for name in names if _present(name)]
        assert late == [], ("container appeared after its run ended", late)
    finally:
        for name in names:
            _force_remove(name)


@pytest.mark.skipif(
    not _prepared_image_is_local(),
    reason="Prepared worker image arc-experiment-worker@sha256:0554d9cdd339fc17b43114668b2c555b80bf3d34d4ec198980fdc3d9dd9838c6 is not the configured local image",
)
def test_guardian_removes_the_container_after_supervisor_kill(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _clear_container_prerequisite(monkeypatch)
    unrelated = "arc-unrelated-" + uuid.uuid4().hex
    unrelated_token = uuid.uuid4().hex
    started = subprocess.run(
        [
            "docker",
            "run",
            "-d",
            "--name",
            unrelated,
            "--label",
            f"arc.run-token={unrelated_token}",
            "--network",
            "none",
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
            _IMAGE,
            "python",
            "-c",
            "import time; time.sleep(300)",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
        check=False,
    )
    try:
        assert started.returncode == 0, started.stderr[-500:]
        timings: list[float] = []
        for attempt in range(3):
            timings.append(_kill_supervisor_once(tmp_path / f"attempt-{attempt}"))
            assert _present(unrelated), "unrelated test container was removed"
            assert _running(unrelated)
        print("SUPERVISOR_DEATH_CLEANUP seconds=%s bound=%s" % ([round(t, 2) for t in timings], CLEANUP_BOUND_SECONDS))
    finally:
        _force_remove(unrelated)
    assert not _present(unrelated)


def _running(name: str) -> bool:
    completed = subprocess.run(
        ["docker", "inspect", "--format", "{{.State.Running}}", name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=15,
        check=False,
    )
    return completed.returncode == 0 and completed.stdout.strip() == "true"


def _force_remove(name: str) -> None:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and _present(name):
        subprocess.run(
            ["docker", "rm", "-f", name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=20,
            check=False,
        )
        time.sleep(0.2)


def _kill_supervisor_once(tmp_path: Path) -> float:
    tmp_path.mkdir(parents=True)
    run_dir = tmp_path / "run-dir"
    run_dir.mkdir()
    name_file = tmp_path / "container-name.txt"
    child = r"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["ARC_SRC"])
sys.path.insert(0, os.environ["ARC_ROOT"])
import permissions.policy as policy
from agents import experiment_container as container
from agents.experiment_container import ContainerWorkerConfig, DockerWorkerBackend, default_runner
from permissions.authorization import AuthorizationJournal, ExplicitAuthorization, ExecutionScope, fingerprint_inputs, workspace_label
from tests.permissions.test_permission_enforcement import _authorizer
policy.EXECUTION_PREREQUISITES["container"] = None
name_path = Path(os.environ["ARC_NAME_FILE"])
run_dir = Path(os.environ["ARC_RUN_DIR"])
payload = {"protocol": "arc.experiment.worker", "version": "1", "control": "sleep", "delay_seconds": 30, "spawn_attempts": 0}
(run_dir / "request.json").write_text(json.dumps(payload), encoding="utf-8")
scope = ExecutionScope(
    workspace_id=workspace_label(run_dir),
    execution_class="container",
    input_fingerprint=fingerprint_inputs({"entry": "container_backend"}),
)
auth = {
    "authorizer": _authorizer({"execution_classes": ["container"]}),
    "journal": AuthorizationJournal(run_dir),
    "explicit": ExplicitAuthorization.explicit(principal="operator.local", decision="approved", scope=scope),
}
guardian_pid = []

def starter(name, release):
    guardian = container._start_guardian(name, release)
    guardian_pid.append(guardian.pid)
    return guardian

def runner(argv, stderr):
    proc = default_runner(argv, stderr)
    if len(argv) > 1 and argv[1] == "run":
        name_path.write_text(
            argv[argv.index("--name") + 1] + chr(10) + str(proc.pid) + chr(10) + str(guardian_pid[0]),
            encoding="utf-8",
        )
    return proc

DockerWorkerBackend(
    ContainerWorkerConfig(image=os.environ["ARC_IMAGE"], expected_digest=os.environ["ARC_DIGEST"]),
    runner=runner,
    guardian_starter=starter,
).execute(
    run_dir=run_dir,
    source_dir=Path(os.environ["ARC_SOURCE"]),
    timeout_seconds=40,
    authorizer=auth["authorizer"],
    journal=auth["journal"],
    explicit=auth["explicit"],
)
"""
    env = {
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
        "WINDIR": os.environ.get("WINDIR", ""),
        "SYSTEMDRIVE": os.environ.get("SYSTEMDRIVE", ""),
        "PATH": os.environ.get("PATH", ""),
        "PATHEXT": os.environ.get("PATHEXT", ""),
        "TEMP": os.environ.get("TEMP", ""),
        "TMP": os.environ.get("TMP", ""),
        "USERPROFILE": os.environ.get("USERPROFILE", ""),
        "HOMEDRIVE": os.environ.get("HOMEDRIVE", ""),
        "HOMEPATH": os.environ.get("HOMEPATH", ""),
        "PYTHONPATH": str(_ROOT / "src") + os.pathsep + str(_ROOT),
        "PYTHONUTF8": "1",
        "ARC_SRC": str(_ROOT / "src"),
        "ARC_ROOT": str(_ROOT),
        "ARC_SOURCE": str(_ROOT / "src"),
        "ARC_RUN_DIR": str(run_dir),
        "ARC_NAME_FILE": str(name_file),
        "ARC_IMAGE": _IMAGE,
        "ARC_DIGEST": _IMAGE_ID,
    }
    child_log = tmp_path / "child.stderr"
    child_handle = child_log.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", child],
        cwd=str(tmp_path),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=child_handle,
        stderr=subprocess.STDOUT,
    )
    name = ""
    cli_pid = 0
    guardian_pid = 0
    elapsed = -1.0
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and proc.poll() is None:
            if name_file.is_file():
                recorded = name_file.read_text(encoding="utf-8").splitlines()
                if len(recorded) >= 3 and recorded[0].strip():
                    name = recorded[0].strip()
                    cli_pid = int(recorded[1].strip())
                    guardian_pid = int(recorded[2].strip())
                    break
            time.sleep(0.1)
        child_handle.flush()
        assert name.startswith("arc-exp-"), (
            proc.poll(),
            child_log.read_text(encoding="utf-8", errors="replace")[-2000:],
        )
        visible = time.monotonic() + 15
        while time.monotonic() < visible and not _present(name):
            if proc.poll() is not None:
                break
            time.sleep(0.2)
        worker_log = run_dir / "worker.stderr"
        worker_detail = ""
        if worker_log.is_file():
            worker_detail = worker_log.read_text(encoding="utf-8", errors="replace")[-1500:]
        assert _present(name), (proc.poll(), worker_detail)
        assert _running(name)
        assert _process_alive(guardian_pid)
        proc.kill()
        proc.wait(timeout=10)
        killed_at = time.monotonic()
        limit = killed_at + CLEANUP_BOUND_SECONDS + 5
        while time.monotonic() < limit and _present(name):
            time.sleep(0.2)
        elapsed = time.monotonic() - killed_at
        guardian_log = run_dir / "guardian.stderr"
        guardian_detail = ""
        if guardian_log.is_file():
            guardian_detail = guardian_log.read_text(encoding="utf-8", errors="replace")[-1500:]
        assert not _present(name), ("container survived supervisor kill", elapsed, guardian_detail)
        top = subprocess.run(
            ["docker", "top", name],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        assert top.returncode != 0
        exits = time.monotonic() + 10
        while time.monotonic() < exits and (_process_alive(cli_pid) or _process_alive(guardian_pid)):
            time.sleep(0.2)
        assert not _process_alive(cli_pid), "docker run CLI still alive"
        assert not _process_alive(guardian_pid), "guardian still alive"
    finally:
        child_handle.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        if name:
            _force_remove(name)
    assert not _present(name)
    return elapsed
