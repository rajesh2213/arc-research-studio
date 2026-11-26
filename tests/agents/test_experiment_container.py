"""Opt-in container contract. These tests do not start Docker or a container."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from agents.container_guardian import decide
from agents.experiment_container import (
    CONTAINER_CPUS,
    CONTAINER_MEMORY,
    CONTAINER_MEMORY_BYTES,
    CONTAINER_PIDS,
    CONTAINER_USER,
    ContainerRejected,
    ContainerWorkerConfig,
    DockerWorkerBackend,
    build_worker_command,
    classify_command,
    container_capability_report,
    default_inspector,
    opt_in_isolation_check,
    select_execution_backend,
    validate_container_config,
    validate_mount,
)
from agents.experiment_sandbox import (
    ACTIVE_PROCESS_LIMIT,
    ISOLATION,
    JOB_MEMORY_BYTES,
    container_backend_status,
    run_experiment,
)
from agents.experiment_worker import _dataset_root
from tests.agents.test_experiment_sandbox import _dataset, _lexical_spec

_DIGEST = "a" * 64
_IMAGE = "arc-experiment-worker@sha256:" + _DIGEST


class _Proc:
    def __init__(self, *, hang: bool = False, code: int = 0) -> None:
        self.pid = 4321
        self.returncode: int | None = None if hang else code
        self.killed = False

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is None:
            raise subprocess.TimeoutExpired("docker", timeout or 0)
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9


def _config(**kwargs: Any) -> ContainerWorkerConfig:
    values: dict[str, Any] = {"image": _IMAGE, "expected_digest": "sha256:" + _DIGEST}
    values.update(kwargs)
    return ContainerWorkerConfig(**values)


def _tree(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "src"
    for name in ("agents", "retrieval", "evaluation", "embeddings"):
        (source / name).mkdir(parents=True)
    (tmp_path / "datasets").mkdir()
    run_dir = tmp_path / "run-dir"
    run_dir.mkdir()
    return source, run_dir


def _runner(calls: list[list[str]], *, hang: bool = False, code: int = 0, fail_run: bool = False):
    def run(argv: list[str], stderr_path: Path) -> _Proc:
        calls.append(list(argv))
        if fail_run and argv[1] == "run":
            raise OSError("docker client failed")
        return _Proc(hang=hang and argv[1] == "run", code=code)

    return run


def test_backend_selection_stays_on_the_host_by_default() -> None:
    assert select_execution_backend(None, require_os_isolation=False, require_network_isolation=False) == "host"
    assert select_execution_backend(None, require_os_isolation=True, require_network_isolation=False) == "refused"
    assert select_execution_backend(object(), require_os_isolation=True, require_network_isolation=True) == "container"


def test_image_pin_and_security_options_fail_closed() -> None:
    assert validate_container_config(_config()) == "sha256:" + _DIGEST
    with pytest.raises(ContainerRejected, match="not pinned"):
        validate_container_config(_config(image="arc-experiment-worker:latest", expected_digest="sha256:" + _DIGEST))
    with pytest.raises(ContainerRejected, match="not pinned"):
        validate_container_config(_config(expected_digest="sha256:" + ("b" * 64)))
    with pytest.raises(ContainerRejected, match="security option"):
        validate_container_config(_config(user="0:0"))
    with pytest.raises(ContainerRejected, match="security option"):
        validate_container_config(_config(network="host"))
    with pytest.raises(ContainerRejected, match="security option"):
        validate_container_config(_config(read_only_root=False))
    with pytest.raises(ContainerRejected, match="security option"):
        validate_container_config(_config(no_new_privileges=False))
    with pytest.raises(ContainerRejected, match="security option"):
        validate_container_config(_config(drop_capabilities=("ALL", "NET_ADMIN")))
    with pytest.raises(ContainerRejected, match="security option"):
        validate_container_config(_config(pids_limit=0))


def test_observe_probe_is_a_fixed_command(tmp_path: Path) -> None:
    source, run_dir = _tree(tmp_path)
    name = "arc-exp-" + ("d" * 32)
    plan = build_worker_command(
        _config(),
        name=name,
        source_dir=source,
        run_dir=run_dir,
        probe="observe",
    )
    assert plan.argv[plan.argv.index("--network") + 1] == "none"
    assert plan.argv[plan.argv.index("--label") + 1] == "arc.run-token=" + ("d" * 32)
    assert "--read-only" in plan.argv
    assert "agents.experiment_worker" not in plan.argv
    assert plan.argv[-3] == "python"
    assert plan.argv[-2] == "-c"
    assert "\n" not in plan.argv[-1]
    assert plan.controls["secure_execution"] == "unavailable"
    assert "verified" not in plan.controls.values()
    with pytest.raises(ContainerRejected):
        build_worker_command(_config(), name=name, source_dir=source, run_dir=run_dir, probe="shell")
    worker = build_worker_command(_config(), name=name, source_dir=source, run_dir=run_dir)
    assert worker.argv[worker.argv.index("-m") + 1] == "agents.experiment_worker"


def test_guardian_removes_only_the_labeled_container_after_parent_death() -> None:
    token = "a" * 32
    assert decide(parent_alive=True, released=False, observed_token=None, expected_token=token, bound_expired=False) == "wait"
    assert decide(parent_alive=True, released=True, observed_token=token, expected_token=token, bound_expired=False) == "remove"
    assert decide(parent_alive=True, released=True, observed_token=None, expected_token=token, bound_expired=False) == "wait"
    assert decide(parent_alive=True, released=True, observed_token=None, expected_token=token, bound_expired=True) == "stop"
    assert decide(parent_alive=True, released=True, observed_token="b" * 32, expected_token=token, bound_expired=False) == "refuse"
    assert decide(parent_alive=False, released=False, observed_token=token, expected_token=token, bound_expired=False) == "remove"
    assert decide(parent_alive=False, released=False, observed_token=None, expected_token=token, bound_expired=False) == "wait"
    assert decide(parent_alive=False, released=False, observed_token=None, expected_token=token, bound_expired=True) == "stop"
    assert decide(parent_alive=False, released=False, observed_token="b" * 32, expected_token=token, bound_expired=True) == "refuse"


def test_dead_guardian_refuses_the_launch(tmp_path: Path) -> None:
    source, run_dir = _tree(tmp_path)
    calls: list[list[str]] = []

    def dead_guardian(name: str, release_path: Path) -> _Proc:
        return _Proc(code=1)

    refused = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=True,
        guardian_starter=dead_guardian,
    ).execute(run_dir=run_dir, source_dir=source, timeout_seconds=1)
    assert refused["outcome"] == "rejected"
    assert refused["launched"] is False
    assert refused["error"] == "Container execution is not authorised"
    assert calls == []
    assert refused["secure_execution"] == "unavailable"


def test_mounts_reject_the_socket_and_broad_paths(tmp_path: Path) -> None:
    source, run_dir = _tree(tmp_path)
    validate_mount(source / "agents", "/opt/arc/src/agents", read_only=True, role="package")
    validate_mount(run_dir, "/work", read_only=False, role="work")
    with pytest.raises(ContainerRejected, match="not allowed"):
        validate_mount(tmp_path / "docker.sock", "/work", read_only=False, role="work")
    with pytest.raises(ContainerRejected, match="not allowed"):
        validate_mount(Path(tmp_path.anchor), "/work", read_only=False, role="work")
    with pytest.raises(ContainerRejected, match="not allowed"):
        validate_mount(source, "/opt/arc/src", read_only=True, role="package")
    with pytest.raises(ContainerRejected, match="not allowed"):
        validate_mount(tmp_path / "datasets", "/opt/arc/input/datasets", read_only=False, role="datasets")
    socket = tmp_path / "nested,sock"
    socket.mkdir()
    with pytest.raises(ContainerRejected, match="not allowed"):
        validate_mount(socket, "/work", read_only=False, role="work")


def test_command_carries_the_required_controls_and_no_secrets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql+psycopg://user:pass@localhost/arc")
    source, run_dir = _tree(tmp_path)
    plan = build_worker_command(_config(), name="arc-exp-" + ("c" * 32), source_dir=source, run_dir=run_dir)
    argv = plan.argv

    assert argv[:2] == ["docker", "run"]
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv
    assert argv[argv.index("--cap-drop") + 1] == "ALL"
    assert argv[argv.index("--security-opt") + 1] == "no-new-privileges:true"
    assert argv[argv.index("--user") + 1] == CONTAINER_USER
    assert argv[argv.index("--cpus") + 1] == CONTAINER_CPUS
    assert argv[argv.index("--memory") + 1] == CONTAINER_MEMORY
    assert argv[argv.index("--pids-limit") + 1] == str(CONTAINER_PIDS)
    assert CONTAINER_MEMORY_BYTES == JOB_MEMORY_BYTES
    assert CONTAINER_PIDS == ACTIVE_PROCESS_LIMIT
    assert "pull" not in argv
    assert "--privileged" not in argv
    assert "docker.sock" not in " ".join(argv).casefold()
    assert "sk-test-secret" not in " ".join(argv)
    assert "postgresql+psycopg://" not in " ".join(argv)
    assert "OPENBLAS_NUM_THREADS=1" in argv
    assert "OMP_NUM_THREADS=1" in argv
    assert "MKL_NUM_THREADS=1" in argv
    mounts = [argv[index + 1] for index, item in enumerate(argv) if item == "--mount"]
    assert mounts
    assert all("\\" not in item and "docker.sock" not in item.casefold() for item in mounts)
    assert plan.controls["secure_execution"] == "unavailable"
    assert plan.controls["host_path_mapping"] == "not_tested"
    assert "verified" not in plan.controls.values()
    rendered = classify_command(argv)
    assert rendered["network_isolation"] == "configured"
    assert rendered["writable_mount_boundary"] == "configured"
    assert rendered["secure_execution"] == "unavailable"


def test_missing_daemon_or_image_does_not_launch_or_fall_back(tmp_path: Path) -> None:
    source, run_dir = _tree(tmp_path)
    calls: list[list[str]] = []
    missing = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: None,
        docker_bin="docker",
        enable_guardian=False,
    )
    rejected = missing.execute(run_dir=run_dir, source_dir=source, timeout_seconds=1)
    assert rejected["outcome"] == "rejected"
    assert rejected["error"] == "Container execution is not authorised"
    assert rejected["launched"] is False
    assert calls == []

    mismatch = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + ("b" * 64),
        docker_bin="docker",
        enable_guardian=False,
    )
    mismatched = mismatch.execute(run_dir=run_dir, source_dir=source, timeout_seconds=1)
    assert mismatched["error"] == "Container execution is not authorised"
    assert mismatched["launched"] is False
    assert calls == []

    offline = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin=None,
        enable_guardian=False,
    )
    unavailable = offline.execute(run_dir=run_dir, source_dir=source, timeout_seconds=1)
    assert unavailable["error"] == "Container execution is not authorised"
    assert unavailable["launched"] is False
    assert calls == []


def test_launch_timeout_cancel_and_output_limit_use_the_mock_boundary(tmp_path: Path) -> None:
    source, run_dir = _tree(tmp_path)
    calls: list[list[str]] = []
    backend = DockerWorkerBackend(
        _config(),
        runner=_runner(calls, hang=True),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=False,
    )
    timed = backend.execute(run_dir=run_dir, source_dir=source, timeout_seconds=0.05)
    assert timed["outcome"] == "rejected"
    assert timed["error"] == "Container execution is not authorised"
    assert timed["launched"] is False
    assert timed["secure_execution"] == "unavailable"
    assert calls == []

    cancelled = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=False,
    ).execute(run_dir=run_dir, source_dir=source, timeout_seconds=5, cancel=threading.Event())
    assert cancelled["outcome"] == "rejected"
    assert cancelled["launched"] is False
    assert calls == []

    bounded = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=False,
    ).execute(run_dir=run_dir, source_dir=source, timeout_seconds=1, output_limit=8)
    assert bounded["outcome"] == "rejected"
    assert bounded["launched"] is False
    assert "secret-stderr" not in json.dumps(bounded)
    assert calls == []


def test_probe_distinguishes_configured_controls_from_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    report = container_capability_report(cli_present=True, engine_reachable=True, worker_definition_present=True)
    assert report["docker_daemon"] == "configured"
    assert report["worker_image_definition"] == "configured"
    assert report["image_identity"] == "not_tested"
    assert report["network_isolation"] == "configured"
    assert report["secure_execution"] == "unavailable"
    assert "verified" not in report.values()

    class _Completed:
        returncode = 0
        stdout = "28.5.1\n"

    monkeypatch.setattr("agents.experiment_sandbox.subprocess.run", lambda *args, **kwargs: _Completed())
    status = container_backend_status()
    encoded = json.dumps(status)
    assert status["backend"] == ("windows_job_object" if sys.platform == "win32" else "unavailable")
    assert status["host_worker_available"] is (sys.platform == "win32")
    assert status["container_isolation_available"] is False
    assert status["network_denial_enforced"] is False
    assert status["filesystem_jail_enforced"] is False
    assert status["separate_identity_enforced"] is False
    assert status["secure_execution"] == "unavailable"
    assert status["worker_image_definition"] == "configured"
    assert status["controls"]["host_path_mapping"] == "not_tested"
    assert "verified" not in status["controls"].values()
    assert "pipe" not in encoded.casefold()
    assert ":\\" not in encoded
    assert opt_in_isolation_check() == {
        "secure_execution": "unavailable",
        "launched": False,
        "reason": "not_requested",
    }


def test_default_inspector_reads_a_local_id_without_pulling(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    class _Completed:
        returncode = 0
        stdout = "sha256:" + _DIGEST + "\n"

    def fake_run(argv: list[str], **kwargs: Any) -> _Completed:
        calls.append(list(argv))
        return _Completed()

    monkeypatch.setattr("agents.experiment_container.shutil.which", lambda name: "docker")
    monkeypatch.setattr("agents.experiment_container.subprocess.run", fake_run)
    assert default_inspector(_IMAGE) == "sha256:" + _DIGEST
    assert calls[0][:3] == ["docker", "image", "inspect"]
    assert "pull" not in calls[0]


def test_requested_container_execution_never_starts_the_host_worker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fail_host(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("host worker started")

    monkeypatch.setattr("agents.experiment_sandbox.subprocess.Popen", fail_host)
    refused = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "refused",
        dataset=_dataset(),
        require_os_isolation=True,
        require_network_isolation=True,
    )
    assert refused["status"] == "permission_denied"
    assert refused["error"] == "Experiment execution is not authorised"
    assert refused["permission"]["reason"] == "authorization_missing"
    assert refused["worker_pid"] is None
    assert refused["isolation"]["network_isolation"] is False

    calls: list[list[str]] = []

    def finish(argv: list[str], stderr_path: Path) -> _Proc:
        calls.append(list(argv))
        if argv[1] == "run":
            payload = {
                "status": "execution_failed",
                "failure_category": "execution",
                "error": "Experiment execution failed",
                "child_pids": [],
            }
            (stderr_path.parent / "result.json").write_text(json.dumps(payload), encoding="utf-8")
        return _Proc()

    backend = DockerWorkerBackend(
        _config(),
        runner=finish,
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=False,
    )
    result = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "container",
        dataset=_dataset(),
        require_os_isolation=True,
        container_backend=backend,
    )
    assert result["status"] == "permission_denied"
    assert result["error"] == "Experiment execution is not authorised"
    assert result["worker_pid"] is None
    assert result["permission"]["reason"] == "authorization_missing"
    assert calls == []


def test_dataset_root_override_is_explicit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ARC_DATASET_ROOT", raising=False)
    assert (_dataset_root() / "datasets").is_dir()
    monkeypatch.setenv("ARC_DATASET_ROOT", "relative/datasets")
    with pytest.raises(ValueError, match="Retrieval index is unavailable"):
        _dataset_root()
    monkeypatch.setenv("ARC_DATASET_ROOT", str(tmp_path / "missing"))
    with pytest.raises(ValueError, match="Retrieval index is unavailable"):
        _dataset_root()


def _container_auth(run_dir: Path) -> dict[str, Any]:
    """Live Policy A approval scoped to the same run directory the backend checks."""
    from permissions.authorization import AuthorizationJournal, ExplicitAuthorization, ExecutionScope, fingerprint_inputs, workspace_label
    from tests.permissions.test_permission_enforcement import _authorizer

    scope = ExecutionScope(
        workspace_id=workspace_label(run_dir),
        execution_class="container",
        input_fingerprint=fingerprint_inputs({"entry": "container_backend"}),
    )
    return {
        "authorizer": _authorizer({"execution_classes": ["container"]}),
        "journal": AuthorizationJournal(run_dir),
        "explicit": ExplicitAuthorization.explicit(principal="operator.local", decision="approved", scope=scope),
    }


def test_approved_authorization_still_refuses_while_container_prerequisite_unmet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: False)
    source, run_dir = _tree(tmp_path)
    auth = _container_auth(run_dir)
    calls: list[list[str]] = []
    result = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=False,
    ).execute(
        run_dir=run_dir,
        source_dir=source,
        timeout_seconds=1,
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    assert result["outcome"] == "rejected"
    assert result["error"] == "Container execution is not authorised"
    assert result["launched"] is False
    assert result["secure_execution"] == "unavailable"
    assert calls == []
    assert not (run_dir / "container.ownership.json").exists()


def test_missing_daemon_image_and_guardian_fail_closed_after_auth(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """After a temporary prerequisite clear (test-only), isolation gaps still refuse launch."""
    import permissions.policy as policy

    monkeypatch.setitem(policy.EXECUTION_PREREQUISITES, "container", None)
    source, run_dir = _tree(tmp_path)
    auth = _container_auth(run_dir)
    calls: list[list[str]] = []

    offline = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin=None,
        enable_guardian=False,
    ).execute(
        run_dir=run_dir,
        source_dir=source,
        timeout_seconds=1,
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    assert offline["outcome"] == "rejected"
    assert offline["error"] == "Container daemon is unavailable"
    assert offline["launched"] is False
    assert calls == []

    missing_image = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: None,
        docker_bin="docker",
        enable_guardian=False,
    ).execute(
        run_dir=run_dir,
        source_dir=source,
        timeout_seconds=1,
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    assert missing_image["error"] == "Container image is unavailable"
    assert missing_image["launched"] is False
    assert calls == []

    dead = DockerWorkerBackend(
        _config(),
        runner=_runner(calls),
        inspector=lambda image: "sha256:" + _DIGEST,
        docker_bin="docker",
        enable_guardian=True,
        guardian_starter=lambda name, release_path: _Proc(code=1),
    ).execute(
        run_dir=run_dir,
        source_dir=source,
        timeout_seconds=1,
        authorizer=auth["authorizer"],
        journal=auth["journal"],
        explicit=auth["explicit"],
    )
    assert dead["error"] == "Container cleanup guardian is unavailable"
    assert dead["launched"] is False
    assert calls == []
    assert not (run_dir / "container.ownership.json").exists()
