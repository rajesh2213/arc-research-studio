"""Ownership-grounded container cleanup decisions (EX-03).

The live guardian in ``container_guardian`` removes one labeled container when
its supervisor dies. This module records ownership and decides cleanup for
restart recovery, stale detection, and idempotent reaping. It never deletes
every container whose name looks ARC-related.

Calling these helpers does not start Docker, enable the ``container`` class, or
raise the experiment execution budget. Live removal still goes through
``container_guardian.remove_labeled_container`` with a matching run token.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

OWNERSHIP_FORMAT = "arc.container_ownership"
OWNERSHIP_VERSION = 1
OWNERSHIP_FILENAME = "container.ownership.json"
STALE_AFTER_SECONDS = 900.0
_NAME = re.compile(r"^arc-exp-[a-f0-9]{32}$")
_TOKEN = re.compile(r"^[a-f0-9]{32}$")
_RUN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

CleanupAction = Literal["wait", "remove", "already_gone", "refuse", "noop"]
TerminationReason = Literal[
    "supervisor_death",
    "cancelled",
    "timeout",
    "restart_recovery",
    "guardian_release",
    "stale",
]


@dataclass(frozen=True)
class OwnedContainer:
    """One container owned by a workspace run. The token is not a secret value."""

    workspace_id: str
    run_id: str
    container_name: str
    run_token: str
    created_monotonic: float
    termination_reason: str | None = None
    cleanup_result: str | None = None

    def token_matches(self, token: str | None) -> bool:
        return isinstance(token, str) and token == self.run_token and _TOKEN.fullmatch(token) is not None


@dataclass(frozen=True)
class CleanupDecision:
    action: CleanupAction
    reason: str
    ownership: OwnedContainer | None = None
    observed_token: str | None = None


def validate_ownership(
    *,
    workspace_id: str,
    run_id: str,
    container_name: str,
    run_token: str,
    created_monotonic: float | None = None,
) -> OwnedContainer:
    """Build an ownership record or refuse malformed identity fields."""
    if not isinstance(workspace_id, str) or not workspace_id.strip() or len(workspace_id) > 200:
        raise ValueError("workspace_id is invalid")
    if not isinstance(run_id, str) or _RUN.fullmatch(run_id) is None:
        raise ValueError("run_id is invalid")
    if _NAME.fullmatch(container_name) is None:
        raise ValueError("container_name is invalid")
    if _TOKEN.fullmatch(run_token) is None or not container_name.endswith(run_token):
        raise ValueError("run_token does not own this container name")
    return OwnedContainer(
        workspace_id=workspace_id.strip(),
        run_id=run_id,
        container_name=container_name,
        run_token=run_token,
        created_monotonic=time.monotonic() if created_monotonic is None else float(created_monotonic),
    )


def write_ownership(run_dir: Path, ownership: OwnedContainer) -> Path:
    """Persist ownership beside the run. Idempotent overwrite of the same path."""
    path = run_dir / OWNERSHIP_FILENAME
    if path.is_symlink():
        raise ValueError("ownership path must not be a symlink")
    body = {
        "format": OWNERSHIP_FORMAT,
        "format_version": OWNERSHIP_VERSION,
        "ownership": asdict(ownership),
    }
    path.write_text(json.dumps(body, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return path


def read_ownership(run_dir: Path) -> OwnedContainer | None:
    """Load ownership from a run directory. Missing or malformed files are ignored."""
    path = run_dir / OWNERSHIP_FILENAME
    if not path.is_file() or path.is_symlink():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, dict) or parsed.get("format") != OWNERSHIP_FORMAT:
        return None
    raw = parsed.get("ownership")
    if not isinstance(raw, dict):
        return None
    try:
        return validate_ownership(
            workspace_id=str(raw["workspace_id"]),
            run_id=str(raw["run_id"]),
            container_name=str(raw["container_name"]),
            run_token=str(raw["run_token"]),
            created_monotonic=float(raw["created_monotonic"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def decide_cleanup(
    ownership: OwnedContainer,
    *,
    expected_workspace_id: str,
    expected_run_id: str,
    observed_token: str | None,
    supervisor_alive: bool,
    guardian_alive: bool,
    released: bool,
    now_monotonic: float | None = None,
    stale_after_seconds: float = STALE_AFTER_SECONDS,
) -> CleanupDecision:
    """Decide whether this owned container may be removed.

    Wrong workspace or run ownership is always refused. A matching label is
    required before ``remove``. Absence after a sweep is ``already_gone``.
    """
    if ownership.workspace_id != expected_workspace_id or ownership.run_id != expected_run_id:
        return CleanupDecision("refuse", "ownership_mismatch", ownership, observed_token)
    if observed_token is not None and not ownership.token_matches(observed_token):
        return CleanupDecision("refuse", "token_mismatch", ownership, observed_token)
    if observed_token is None:
        if released or not supervisor_alive:
            return CleanupDecision("already_gone", "container_absent", ownership, None)
        return CleanupDecision("wait", "container_not_yet_visible", ownership, None)
    if supervisor_alive and guardian_alive and not released:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        if (now - ownership.created_monotonic) < stale_after_seconds:
            return CleanupDecision("wait", "run_still_active", ownership, observed_token)
        return CleanupDecision("remove", "stale", ownership, observed_token)
    if released or not supervisor_alive or not guardian_alive:
        reason = "guardian_release" if released else ("supervisor_death" if not supervisor_alive else "stale")
        return CleanupDecision("remove", reason, ownership, observed_token)
    return CleanupDecision("noop", "no_cleanup_required", ownership, observed_token)


def apply_cleanup(
    decision: CleanupDecision,
    *,
    remover: Any,
) -> dict[str, Any]:
    """Apply one decision. ``remover(name, token)`` must return True on success.

    Safe to call repeatedly: ``already_gone`` and ``refuse`` do not invoke the
    remover. A second ``remove`` after success should observe absence.
    """
    record: dict[str, Any] = {
        "action": decision.action,
        "reason": decision.reason,
        "removed": False,
        "invoked_remover": False,
    }
    if decision.ownership is not None:
        record["container_name"] = decision.ownership.container_name
        record["run_id"] = decision.ownership.run_id
        record["workspace_id"] = decision.ownership.workspace_id
    if decision.action in {"wait", "noop", "refuse", "already_gone"}:
        return record
    if decision.action != "remove" or decision.ownership is None:
        record["action"] = "refuse"
        record["reason"] = "invalid_decision"
        return record
    record["invoked_remover"] = True
    ok = bool(remover(decision.ownership.container_name, decision.ownership.run_token))
    record["removed"] = ok
    if not ok:
        record["reason"] = "remove_failed"
    return record


def mark_termination(ownership: OwnedContainer, reason: TerminationReason, cleanup_result: str) -> OwnedContainer:
    """Return a copy with the termination reason and cleanup result recorded."""
    return OwnedContainer(
        workspace_id=ownership.workspace_id,
        run_id=ownership.run_id,
        container_name=ownership.container_name,
        run_token=ownership.run_token,
        created_monotonic=ownership.created_monotonic,
        termination_reason=reason,
        cleanup_result=cleanup_result,
    )
