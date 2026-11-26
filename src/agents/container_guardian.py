"""Remove one ARC container if its supervisor process dies.

This process is started by the supervisor and is not part of the worker
container. Windows process termination does not run the supervisor's finally
block and does not stop the supervisor's other children, so this process can
still call Docker. It removes only the container whose exact name and
``arc.run-token`` label were supplied at start. It does not mount the Docker
socket into the worker and it does not receive the supervisor's full environment.

A release from a living supervisor starts the same bounded sweep. After a
timeout or cancellation, the supervisor's ``docker rm -f`` can run while the
daemon is still creating the container; the daemon then finishes creating a
container that never starts and that ``--rm`` never removes.

If this process is killed as well, or Docker cannot remove the labeled
container before the bound, the container can remain.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

RUN_TOKEN_LABEL = "arc.run-token"
CLEANUP_BOUND_SECONDS = 15.0
_POLL_SECONDS = 0.2
_SWEEP_POLL_SECONDS = 1.0
_NAME = re.compile(r"^arc-exp-[a-f0-9]{32}$")
_TOKEN = re.compile(r"^[a-f0-9]{32}$")
_STILL_ACTIVE = 259
_CLI_ENV = (
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "PATH",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
)


def decide(
    *,
    parent_alive: bool,
    released: bool,
    observed_token: str | None,
    expected_token: str,
    bound_expired: bool,
) -> str:
    """Choose ``wait``, ``stop``, ``remove``, or ``refuse`` for one poll.

    A release and a dead supervisor both start the sweep.
    """
    if parent_alive and not released:
        return "wait"
    if observed_token == expected_token:
        return "remove"
    if observed_token is None and not bound_expired:
        return "wait"
    if observed_token is None:
        return "stop"
    return "refuse"


def parent_alive(pid: int) -> bool:
    """Return whether ``pid`` is still running."""
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except OSError:
            return False
        return True
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return ctypes.get_last_error() == 5
    code = wintypes.DWORD()
    ok = kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    if not ok:
        return True
    return int(code.value) == _STILL_ACTIVE


class ParentWatch:
    """Track one supervisor process.

    On Windows the handle is opened once at start, so a later process that
    reuses the same PID is not mistaken for the supervisor.
    """

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._handle = None
        if os.name == "nt" and pid > 0:
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.OpenProcess.restype = wintypes.HANDLE
            self._handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)

    @property
    def opened(self) -> bool:
        return os.name != "nt" or bool(self._handle)

    def alive(self) -> bool:
        if os.name != "nt":
            return parent_alive(self.pid)
        if not self._handle:
            return False
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        return kernel.WaitForSingleObject(self._handle, 0) == 0x102


def read_run_token(name: str) -> str | None:
    """Return the container label, or None when that exact container is absent."""
    if _NAME.fullmatch(name) is None or shutil_which() is None:
        return None
    completed = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            '{{index .Config.Labels "arc.run-token"}}',
            name,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=10,
        check=False,
        env=_docker_env(),
    )
    if completed.returncode != 0:
        return None
    token = completed.stdout.strip()
    if token in {"", "<no value>"}:
        return ""
    return token


def remove_labeled_container(name: str, token: str) -> bool:
    """Remove the container only when its label matches ``token``."""
    if read_run_token(name) != token:
        return False
    completed = subprocess.run(
        ["docker", "rm", "-f", name],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=20,
        check=False,
        env=_docker_env(),
    )
    return completed.returncode == 0


def serve(pid: int, name: str, token: str, release_path: Path) -> int:
    """Watch the supervisor and remove its container after an unexpected exit."""
    if _NAME.fullmatch(name) is None or _TOKEN.fullmatch(token) is None or not name.endswith(token):
        return 2
    if not release_path.is_absolute():
        return 2
    watch = ParentWatch(pid)
    if not watch.opened or not watch.alive() or shutil_which() is None:
        return 2
    try:
        ready_path(release_path).write_text("ready\n", encoding="utf-8")
    except OSError:
        return 2
    sweep_at: float | None = None
    while True:
        released = release_path.is_file()
        alive = watch.alive()
        sweeping = released or not alive
        if sweeping and sweep_at is None:
            sweep_at = time.monotonic()
        bound_expired = sweep_at is not None and (time.monotonic() - sweep_at) >= CLEANUP_BOUND_SECONDS
        observed = read_run_token(name) if sweeping else None
        action = decide(
            parent_alive=alive,
            released=released,
            observed_token=observed,
            expected_token=token,
            bound_expired=bound_expired,
        )
        if action == "stop":
            return 0
        if action == "refuse":
            return 3
        if action == "remove" and remove_labeled_container(name, token) and read_run_token(name) is None:
            return 0
        time.sleep(_SWEEP_POLL_SECONDS if sweeping else _POLL_SECONDS)


def ready_path(release_path: Path) -> Path:
    return release_path.with_name("guardian.ready")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 4 or not args[0].isdigit():
        return 2
    return serve(int(args[0]), args[1], args[2], Path(args[3]))


def shutil_which() -> str | None:
    import shutil

    return shutil.which("docker")


def _docker_env() -> dict[str, str]:
    return {key: os.environ[key] for key in _CLI_ENV if key in os.environ}


if __name__ == "__main__":
    raise SystemExit(main())
