"""Static refuse gate for LLM-invented experiment code.

Generate ≠ run: this module only inspects text. It never imports, execs, or
spawns processes. ExperimentSession and sandbox workers remain responsible for
any later isolated execution.
"""

from __future__ import annotations

from typing import Any

STATIC_REFUSE_MARKERS = (
    "eval(",
    "exec(",
    "compile(",
    "__import__",
    "importlib",
    "subprocess",
    "os.system",
    "os.popen",
    "os.remove",
    "os.unlink",
    "shutil.rmtree",
    "socket",
    "asyncio.create_subprocess",
    "ctypes",
    "multiprocessing",
    "pathlib.Path('/'",
    'Path("/"',
    "open('/",
    'open("/',
    "open(",
    "while True",
    "requests.",
    "urllib.",
    "http.client",
    "ftplib",
    "paramiko",
    "pickle.loads",
    "marshal.loads",
    "yaml.load(",
)


class StaticInventRefuse(ValueError):
    """Invented artifact text failed the static refuse gate."""

    def __init__(self, marker: str, *, artifact_id: str | None = None) -> None:
        self.marker = marker
        self.artifact_id = artifact_id
        where = f" in {artifact_id}" if artifact_id else ""
        super().__init__(f"static invent refuse{where}: {marker}")


def static_refuse_scan(text: str, *, artifact_id: str | None = None) -> None:
    """Raise StaticInventRefuse if ``text`` contains a denied marker."""
    lowered = (text or "").lower()
    if not lowered.strip():
        return
    for marker in STATIC_REFUSE_MARKERS:
        if marker.lower() in lowered:
            raise StaticInventRefuse(marker, artifact_id=artifact_id)


def static_refuse_files(files: dict[str, str], *, artifact_id: str | None = None) -> list[str]:
    """Scan invented file blobs. Returns empty list when clean; raises on first hit."""
    if not isinstance(files, dict):
        raise StaticInventRefuse("files_must_be_mapping", artifact_id=artifact_id)
    scanned: list[str] = []
    for name, body in files.items():
        if not isinstance(name, str) or not name.strip():
            raise StaticInventRefuse("invalid_filename", artifact_id=artifact_id)
        if ".." in name or name.startswith("/") or "\\" in name:
            raise StaticInventRefuse("path_escape", artifact_id=artifact_id)
        if not isinstance(body, str):
            raise StaticInventRefuse("file_body_not_text", artifact_id=artifact_id)
        static_refuse_scan(body, artifact_id=artifact_id or name)
        scanned.append(name)
    return scanned


def static_gate_report(files: dict[str, str]) -> dict[str, Any]:
    """Non-raising report for UI/API summaries."""
    try:
        names = static_refuse_files(files)
        return {"ok": True, "files": names, "refused": False}
    except StaticInventRefuse as exc:
        return {
            "ok": False,
            "refused": True,
            "marker": exc.marker,
            "artifact_id": exc.artifact_id,
            "message": str(exc),
        }
