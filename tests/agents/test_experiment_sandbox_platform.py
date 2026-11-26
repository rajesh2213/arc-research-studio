"""Import and refusal behavior for the Windows host worker.

Setting ``sys.platform`` here checks the guard. It does not mean the Windows
job-object tests ran on another operating system.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from agents.experiment_sandbox import (
    HOST_WORKER_UNAVAILABLE,
    ISOLATION,
    ExperimentPlatformUnavailable,
    _Job,
    host_worker_available,
    run_experiment,
)
from config.workspace import validate_config
from permissions import PermissionAuthorizer, PermissionPolicy
from tests.agents.test_experiment_sandbox import _dataset, _lexical_spec

_ROOT = Path(__file__).resolve().parents[2]


def _child_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("OPENAI_API_KEY", None)
    env["PYTHONPATH"] = str(_ROOT / "src")
    env["PYTHONUTF8"] = "1"
    return env


def _run_child(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=_ROOT,
        env=_child_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_importing_the_sandbox_does_not_call_windll_off_windows() -> None:
    completed = _run_child(
        "import sys\n"
        "sys.platform = 'linux'\n"
        "import ctypes\n"
        "calls = []\n"
        "def refuse(name, *args, **kwargs):\n"
        "    calls.append(name)\n"
        "    raise AssertionError('WinDLL called: ' + str(name))\n"
        "ctypes.WinDLL = refuse\n"
        "import agents.experiment_sandbox as sandbox\n"
        "import agents.container_guardian\n"
        "import agents.experiment_container\n"
        "assert calls == [], calls\n"
        "assert sandbox._KERNEL is None\n"
        "assert sandbox.host_worker_available() is False\n"
        "try:\n"
        "    sandbox._Job()\n"
        "except sandbox.ExperimentPlatformUnavailable as caught:\n"
        "    assert 'Windows job object' in str(caught)\n"
        "else:\n"
        "    raise SystemExit('job object was constructed')\n"
        "assert calls == []\n"
    )
    assert completed.returncode == 0, completed.stderr


def test_import_leaves_the_kernel_unbound_until_a_windows_job_is_used() -> None:
    completed = _run_child(
        "import sys\n"
        "import ctypes\n"
        "calls = []\n"
        "if not hasattr(ctypes, 'WinDLL'):\n"
        "    # Linux/macOS: import must stay unbound and never require WinDLL.\n"
        "    import agents.experiment_sandbox as sandbox\n"
        "    import agents.container_guardian\n"
        "    import agents.experiment_container\n"
        "    assert sandbox._KERNEL is None\n"
        "    assert sandbox.host_worker_available() is False\n"
        "    raise SystemExit(0)\n"
        "real = ctypes.WinDLL\n"
        "def track(name, *args, **kwargs):\n"
        "    calls.append(name)\n"
        "    return real(name, *args, **kwargs)\n"
        "ctypes.WinDLL = track\n"
        "import agents.experiment_sandbox as sandbox\n"
        "import agents.container_guardian\n"
        "import agents.experiment_container\n"
        "assert calls == [], calls\n"
        "assert sandbox._KERNEL is None\n"
        "if sys.platform != 'win32':\n"
        "    raise SystemExit(0)\n"
        "kernel = sandbox._kernel()\n"
        "assert calls == ['kernel32'], calls\n"
        "assert kernel is sandbox._kernel()\n"
        "assert calls == ['kernel32']\n"
        "job = sandbox._Job()\n"
        "try:\n"
        "    limits = job.snapshot()\n"
        "finally:\n"
        "    job.close()\n"
        "assert limits['active_process_limit'] == sandbox.ACTIVE_PROCESS_LIMIT\n"
        "assert limits['cpu_rate'] == sandbox.CPU_RATE\n"
    )
    assert completed.returncode == 0, completed.stderr


def test_host_execution_is_refused_when_the_job_object_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    def started(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("a process was started")

    monkeypatch.setattr("agents.experiment_sandbox.subprocess.Popen", started)
    # ctypes.WinDLL is absent on non-Windows; do not require the attribute to exist.
    monkeypatch.setattr("agents.experiment_sandbox.ctypes.WinDLL", started, raising=False)
    result = run_experiment(_lexical_spec(), workspace=tmp_path / "runs", dataset=_dataset())

    assert host_worker_available() is False
    assert result["status"] == "permission_denied"
    assert result["failure_category"] == "permission"
    assert result["error"] == "Experiment execution is not authorised"
    assert result["permission"]["reason"] == "authorization_missing"
    assert result["worker_pid"] is None
    assert result["metrics"] is None
    assert result["retrieved_ids"] is None
    assert result["isolation"] == {key: False for key in ISOLATION}
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ExperimentPlatformUnavailable):
        _Job()


def test_permission_denial_still_precedes_the_platform_refusal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    authorizer = PermissionAuthorizer(
        PermissionPolicy(
            validate_config(
                {
                    "schema_version": 1,
                    "providers": {
                        "scripted": {"kind": "scripted", "locality": "local"},
                    },
                    "permissions": {"execution_classes": ["supervised_worker"]},
                }
            )
        )
    )

    def started(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise AssertionError("a process was started")

    monkeypatch.setattr("agents.experiment_sandbox.subprocess.Popen", started)
    result = run_experiment(
        _lexical_spec(),
        workspace=tmp_path / "runs",
        dataset=_dataset(),
        authorizer=authorizer,
    )

    assert (result["status"], result["failure_category"]) == ("permission_denied", "permission")
    assert result["permission"]["reason"] == "authorization_missing"
    assert result["worker_pid"] is None
    assert not (tmp_path / "runs").exists()
