"""Container isolation acceptance loader."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDIT = REPO_ROOT / "configs" / "container_isolation_status.json"


def load_container_isolation_status(path: Path | None = None) -> dict[str, Any]:
    target = path or DEFAULT_AUDIT
    if not target.is_file():
        return {"kind": "container_isolation_status", "accepted": False, "residuals": ["audit_missing"]}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"kind": "container_isolation_status", "accepted": False, "residuals": ["audit_unreadable"]}
    return raw if isinstance(raw, dict) else {"accepted": False, "residuals": ["audit_invalid"]}


@lru_cache(maxsize=1)
def container_isolation_accepted(*, force_reload: bool = False) -> bool:
    if force_reload:
        container_isolation_accepted.cache_clear()
    return bool(load_container_isolation_status().get("accepted"))
