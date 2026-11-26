"""ExecutionGrant: one operator Approve that funds an ExperimentSession.

A grant is not a Policy A authorization record and not a stored approval
checkpoint decision. ExperimentSession loads it live from the workspace; a
missing or expired grant leaves the fail-closed design-only research path.
Do not confuse with ``tests.agents.execution_authorization.execution_grant``,
which is a Policy A auth helper for L1/L2 tests.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config.workspace import COMPUTATION_DOMAINS
from contracts.sandbox_job import (
    BLAST_RADIUS_CPUS,
    BLAST_RADIUS_EGRESS,
    BLAST_RADIUS_MEMORY_MB,
    BLAST_RADIUS_SPEND_USD,
    BLAST_RADIUS_WALL_S,
)

_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_GRANT_DIR = Path(".arc") / "execution_grants"
_PROFILE_A_CLASSES = frozenset({"in_process_registered"})
# Optional L3 classes may accompany Profile A; never replace in_process_registered.
_OPTIONAL_L3_CLASSES = frozenset({"generated_code", "container"})
_ALLOWED_GRANT_CLASSES = _PROFILE_A_CLASSES | _OPTIONAL_L3_CLASSES
_MAX_BUDGET = 100
_MAX_DOMAINS = 16


class ExecutionGrantError(ValueError):
    """The grant document is missing, malformed, or not usable."""


@dataclass(frozen=True)
class ExecutionGrant:
    """One funded Approve for registered in-process science on a single run."""

    run_id: str
    approved_by: str
    domains: tuple[str, ...]
    experiment_budget: int
    execution_classes: tuple[str, ...]
    max_spend_usd: float | None
    created_at: str
    expires_at: str | None = None
    allow_invented_code: bool = False
    require_step_approval_for_generated: bool = True
    max_wall_s: int | None = None
    max_cpus: float | None = None
    max_memory_mb: int | None = None
    max_egress: str | None = None

    def as_dict(self) -> dict[str, Any]:
        body: dict[str, Any] = {
            "schema_version": 1,
            "run_id": self.run_id,
            "approved_by": self.approved_by,
            "domains": list(self.domains),
            "experiment_budget": self.experiment_budget,
            "execution_classes": list(self.execution_classes),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "max_spend_usd": self.max_spend_usd,
            "allow_invented_code": self.allow_invented_code,
            "require_step_approval_for_generated": self.require_step_approval_for_generated,
            "max_wall_s": self.max_wall_s,
            "max_cpus": self.max_cpus,
            "max_memory_mb": self.max_memory_mb,
            "max_egress": self.max_egress,
        }
        return body

    def is_active(self, *, now: datetime | None = None) -> bool:
        if self.experiment_budget <= 0:
            return False
        if "in_process_registered" not in self.execution_classes:
            return False
        if not self.domains:
            return False
        if self.expires_at is None:
            return True
        try:
            expiry = datetime.fromisoformat(self.expires_at)
        except ValueError:
            return False
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=timezone.utc)
        clock = now or datetime.now(timezone.utc)
        if clock.tzinfo is None:
            clock = clock.replace(tzinfo=timezone.utc)
        return clock <= expiry


def grant_directory(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / _GRANT_DIR


def grant_path(workspace_root: Path | str, run_id: str) -> Path:
    if _RUN_ID.fullmatch(run_id) is None:
        raise ExecutionGrantError("run_id is invalid")
    return grant_directory(workspace_root) / f"{run_id}.json"


def create_execution_grant(
    *,
    run_id: str,
    approved_by: str,
    domains: list[str] | tuple[str, ...],
    experiment_budget: int = 1,
    execution_classes: list[str] | tuple[str, ...] | None = None,
    max_spend_usd: float | None = None,
    expires_at: str | None = None,
    created_at: str | None = None,
    allow_invented_code: bool = False,
    require_step_approval_for_generated: bool = True,
    max_wall_s: int | None = None,
    max_cpus: float | None = None,
    max_memory_mb: int | None = None,
    max_egress: str | None = None,
) -> ExecutionGrant:
    """Validate and return a grant. Does not write or execute invented code."""
    if _RUN_ID.fullmatch(run_id) is None:
        raise ExecutionGrantError("run_id is invalid")
    principal = approved_by.strip() if isinstance(approved_by, str) else ""
    if not principal or len(principal) > 128:
        raise ExecutionGrantError("approved_by is invalid")
    if not isinstance(experiment_budget, int) or isinstance(experiment_budget, bool):
        raise ExecutionGrantError("experiment_budget is invalid")
    if experiment_budget < 1 or experiment_budget > _MAX_BUDGET:
        raise ExecutionGrantError("experiment_budget is out of range")
    cleaned_domains = _domains(domains)
    classes = _classes(execution_classes if execution_classes is not None else ("in_process_registered",))
    invented = _require_bool(allow_invented_code, "allow_invented_code")
    require_approval = _require_bool(
        require_step_approval_for_generated, "require_step_approval_for_generated"
    )
    spend = _optional_spend(max_spend_usd, invented=invented)
    wall = _optional_int(max_wall_s, "max_wall_s", bounds=BLAST_RADIUS_WALL_S)
    cpus = _optional_cpus(max_cpus)
    memory = _optional_int(max_memory_mb, "max_memory_mb", bounds=BLAST_RADIUS_MEMORY_MB)
    egress = _optional_egress(max_egress)
    _require_invented_consistency(
        allow_invented_code=invented,
        require_step_approval_for_generated=require_approval,
        classes=classes,
        max_wall_s=wall,
        max_cpus=cpus,
        max_memory_mb=memory,
        max_egress=egress,
        max_spend_usd=spend,
    )
    stamp = created_at or datetime.now(timezone.utc).isoformat()
    return ExecutionGrant(
        run_id=run_id,
        approved_by=principal,
        domains=cleaned_domains,
        experiment_budget=experiment_budget,
        execution_classes=classes,
        max_spend_usd=spend,
        created_at=stamp,
        expires_at=expires_at,
        allow_invented_code=invented,
        require_step_approval_for_generated=require_approval,
        max_wall_s=wall,
        max_cpus=cpus,
        max_memory_mb=memory,
        max_egress=egress,
    )


def assert_invented_sandbox_admitted(
    grant: ExecutionGrant,
    *,
    invent_and_run_enabled: bool,
) -> None:
    """Refuse the invented path unless the feature flag, grant bit, and caps agree.

    Does not enqueue a job or execute code. A catalog grant stays valid when
    this raises.
    """
    if invent_and_run_enabled is not True:
        raise ExecutionGrantError("invented sandbox refused: invent_and_run_enabled is off")
    if grant.allow_invented_code is not True:
        raise ExecutionGrantError("invented sandbox refused: allow_invented_code is false")
    _require_invented_consistency(
        allow_invented_code=True,
        require_step_approval_for_generated=grant.require_step_approval_for_generated,
        classes=grant.execution_classes,
        max_wall_s=grant.max_wall_s,
        max_cpus=grant.max_cpus,
        max_memory_mb=grant.max_memory_mb,
        max_egress=grant.max_egress,
        max_spend_usd=grant.max_spend_usd,
    )
    _optional_int(grant.max_wall_s, "max_wall_s", bounds=BLAST_RADIUS_WALL_S)
    _optional_cpus(grant.max_cpus)
    _optional_int(grant.max_memory_mb, "max_memory_mb", bounds=BLAST_RADIUS_MEMORY_MB)
    _optional_egress(grant.max_egress)
    _optional_spend(grant.max_spend_usd, invented=True)


def save_execution_grant(workspace_root: Path | str, grant: ExecutionGrant) -> Path:
    """Atomically write the grant under ``.arc/execution_grants/{run_id}.json``."""
    root = Path(workspace_root)
    if root.is_symlink() or not root.is_dir():
        raise ExecutionGrantError("workspace root is not a directory")
    target = grant_path(root, grant.run_id)
    directory = target.parent
    for path in (root / ".arc", directory):
        if path.exists() and (path.is_symlink() or not path.is_dir()):
            raise ExecutionGrantError("grant directory is not usable")
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(grant.as_dict(), separators=(",", ":"), sort_keys=True).encode("utf-8")
    temporary = target.with_suffix(".tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(target)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ExecutionGrantError("grant could not be written") from exc
    return target


def load_execution_grant(workspace_root: Path | str, run_id: str) -> ExecutionGrant | None:
    """Return the stored grant for ``run_id``, or None when absent."""
    try:
        target = grant_path(workspace_root, run_id)
    except ExecutionGrantError:
        return None
    if not target.is_file() or target.is_symlink():
        return None
    try:
        raw = target.read_bytes()
        body = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ExecutionGrantError("grant file is unreadable") from None
    if not isinstance(body, dict):
        raise ExecutionGrantError("grant file is malformed")
    return create_execution_grant(
        run_id=str(body.get("run_id") or run_id),
        approved_by=str(body.get("approved_by") or ""),
        domains=list(body.get("domains") or []),
        experiment_budget=int(body["experiment_budget"]) if isinstance(body.get("experiment_budget"), int) else 0,
        execution_classes=list(body.get("execution_classes") or []),
        max_spend_usd=_mapping_value(body, "max_spend_usd", None),
        expires_at=body.get("expires_at") if isinstance(body.get("expires_at"), str) else None,
        created_at=str(body.get("created_at") or datetime.now(timezone.utc).isoformat()),
        allow_invented_code=_mapping_value(body, "allow_invented_code", False),
        require_step_approval_for_generated=_mapping_value(body, "require_step_approval_for_generated", True),
        max_wall_s=_mapping_value(body, "max_wall_s", None),
        max_cpus=_mapping_value(body, "max_cpus", None),
        max_memory_mb=_mapping_value(body, "max_memory_mb", None),
        max_egress=_mapping_value(body, "max_egress", None),
    )


def resolve_active_grant(
    workspace_root: Path | str | None,
    run_id: str | None,
    *,
    embedded: dict[str, Any] | ExecutionGrant | None = None,
) -> ExecutionGrant | None:
    """Prefer an embedded grant, else load from disk. Inactive grants are ignored."""
    if isinstance(embedded, ExecutionGrant):
        return embedded if embedded.is_active() else None
    if isinstance(embedded, dict):
        try:
            grant = create_execution_grant(
                run_id=str(embedded.get("run_id") or run_id or ""),
                approved_by=str(embedded.get("approved_by") or ""),
                domains=list(embedded.get("domains") or []),
                experiment_budget=int(embedded["experiment_budget"])
                if isinstance(embedded.get("experiment_budget"), int)
                else 0,
                execution_classes=list(embedded.get("execution_classes") or ["in_process_registered"]),
                max_spend_usd=_mapping_value(embedded, "max_spend_usd", None),
                expires_at=embedded.get("expires_at") if isinstance(embedded.get("expires_at"), str) else None,
                created_at=str(embedded.get("created_at") or datetime.now(timezone.utc).isoformat()),
                allow_invented_code=_mapping_value(embedded, "allow_invented_code", False),
                require_step_approval_for_generated=_mapping_value(
                    embedded, "require_step_approval_for_generated", True
                ),
                max_wall_s=_mapping_value(embedded, "max_wall_s", None),
                max_cpus=_mapping_value(embedded, "max_cpus", None),
                max_memory_mb=_mapping_value(embedded, "max_memory_mb", None),
                max_egress=_mapping_value(embedded, "max_egress", None),
            )
        except (ExecutionGrantError, TypeError, ValueError):
            grant = None
        if grant is not None and grant.is_active():
            return grant
    if workspace_root is None or run_id is None:
        return None
    try:
        loaded = load_execution_grant(workspace_root, run_id)
    except ExecutionGrantError:
        return None
    if loaded is None or not loaded.is_active():
        return None
    return loaded


def grant_graph_options(grant: ExecutionGrant) -> dict[str, Any]:
    """Legacy helper retained for callers; research graph no longer merges this.

    Prefer ExperimentSession + approve-execution as the grant consumer.
    """
    return {
        "execution_grant": grant.as_dict(),
        "experiment_budget": grant.experiment_budget,
        "execution_authorized": True,
    }


def _mapping_value(body: dict[str, Any], key: str, default: Any) -> Any:
    if key not in body:
        return default
    return body[key]


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ExecutionGrantError(f"{name} is invalid")
    return value


def _optional_int(value: Any, name: str, *, bounds: tuple[int, int]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ExecutionGrantError(f"{name} is invalid")
    lo, hi = bounds
    if value < lo or value > hi:
        raise ExecutionGrantError(f"{name} is out of range")
    return value


def _optional_cpus(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExecutionGrantError("max_cpus is invalid")
    number = float(value)
    if not math.isfinite(number):
        raise ExecutionGrantError("max_cpus is invalid")
    lo, hi = BLAST_RADIUS_CPUS
    if number < lo or number > hi:
        raise ExecutionGrantError("max_cpus is out of range")
    return number


def _optional_egress(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in BLAST_RADIUS_EGRESS:
        raise ExecutionGrantError("max_egress is invalid")
    return value


def _optional_spend(value: Any, *, invented: bool) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExecutionGrantError("max_spend_usd is invalid")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ExecutionGrantError("max_spend_usd is invalid")
    if invented and number > BLAST_RADIUS_SPEND_USD[1]:
        raise ExecutionGrantError("max_spend_usd is out of range")
    return number


def _require_invented_consistency(
    *,
    allow_invented_code: bool,
    require_step_approval_for_generated: bool,
    classes: tuple[str, ...],
    max_wall_s: int | None,
    max_cpus: float | None,
    max_memory_mb: int | None,
    max_egress: str | None,
    max_spend_usd: float | None,
) -> None:
    """Invented grants must carry a full blast radius and must not be host-only."""
    if not allow_invented_code:
        return
    if require_step_approval_for_generated is not True:
        raise ExecutionGrantError(
            "allow_invented_code requires require_step_approval_for_generated"
        )
    if "generated_code" not in classes and "container" not in classes:
        raise ExecutionGrantError(
            "allow_invented_code requires generated_code or container; host exec is refused"
        )
    missing = [
        name
        for name, present in (
            ("max_wall_s", max_wall_s is not None),
            ("max_cpus", max_cpus is not None),
            ("max_memory_mb", max_memory_mb is not None),
            ("max_egress", max_egress is not None),
            ("max_spend_usd", max_spend_usd is not None),
        )
        if not present
    ]
    if missing:
        raise ExecutionGrantError(
            "allow_invented_code requires blast-radius caps: " + ", ".join(missing)
        )


def _domains(raw: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ExecutionGrantError("domains must list at least one Profile A domain")
    if len(raw) > _MAX_DOMAINS:
        raise ExecutionGrantError("too many domains")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or item not in COMPUTATION_DOMAINS:
            raise ExecutionGrantError(f"domain {item!r} is not a registered computation domain")
        if item in seen:
            continue
        seen.add(item)
        cleaned.append(item)
    return tuple(cleaned)


def _classes(raw: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ExecutionGrantError("execution_classes must be non-empty")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or item not in _ALLOWED_GRANT_CLASSES:
            raise ExecutionGrantError(
                "execution_classes may only include in_process_registered "
                "plus optional generated_code/container"
            )
        if item in seen:
            continue
        seen.add(item)
        cleaned.append(item)
    if "in_process_registered" not in cleaned:
        raise ExecutionGrantError("in_process_registered is required on Profile A grants")
    return tuple(cleaned)
