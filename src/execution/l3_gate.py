"""L3 isolated execution gate  — default deny until D85 approved + container isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from contracts.feature_flags import UniversalEngineFlags, load_flags_sidecar
from execution.gate import load_owner_acceptance


@dataclass(frozen=True)
class L3GateResult:
    allowed: bool
    blockers: list[dict[str, str]]
    decision_id: str = "D85-01"

    def record(self) -> dict[str, Any]:
        return asdict(self)


def d85_accepted(owner_record: dict[str, Any] | None) -> bool:
    if not isinstance(owner_record, dict):
        return False
    direct = owner_record.get("D85-01")
    if isinstance(direct, dict) and str(direct.get("status") or "").lower() in {"accepted", "approved"}:
        return True
    if isinstance(direct, str) and direct.lower() in {"accepted", "approved"}:
        return True
    nested = owner_record.get("decisions")
    if isinstance(nested, list):
        for item in nested:
            if isinstance(item, dict) and item.get("decision_id") == "D85-01":
                if str(item.get("status") or "").lower() in {"accepted", "approved"}:
                    return True
    if isinstance(nested, dict):
        item = nested.get("D85-01")
        if isinstance(item, dict) and str(item.get("status") or "").lower() in {"accepted", "approved"}:
            return True
    return False


def _ex02_from_owner(owner_record: dict[str, Any] | None) -> bool:
    if not isinstance(owner_record, dict):
        return False
    direct = owner_record.get("EX02")
    if isinstance(direct, dict) and str(direct.get("status") or "").lower() in {"accepted", "approved"}:
        return True
    if isinstance(direct, str) and direct.lower() in {"accepted", "approved"}:
        return True
    return False


def evaluate_l3_gate(
    flags: UniversalEngineFlags | None = None,
    owner_record: dict[str, Any] | None = None,
    *,
    container_isolation_accepted: bool | None = None,
) -> L3GateResult:
    from contracts.container_isolation import container_isolation_accepted as load_container_isolation
    from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

    checked = flags if flags is not None else DEFAULT_UNIVERSAL_ENGINE_FLAGS
    resolved = load_owner_acceptance(None) if owner_record is None else owner_record
    ex02_ok = (
        bool(container_isolation_accepted)
        if container_isolation_accepted is not None
        else (_ex02_from_owner(resolved) or load_container_isolation())
    )
    blockers: list[dict[str, str]] = []
    if not checked.l3_isolated_execution_enabled:
        blockers.append({"code": "l3_flag_disabled", "message": "l3_isolated_execution_enabled is false"})
    if not ex02_ok:
        blockers.append({"code": "container_isolation_not_accepted", "message": "container isolation evidence not accepted"})
    if not d85_accepted(resolved):
        blockers.append({"code": "d85_not_accepted", "message": "Owner decision D85-01 not approved"})
    if blockers:
        return L3GateResult(allowed=False, blockers=blockers)
    return L3GateResult(allowed=True, blockers=[])


def resolve_l3_gate(workspace_root: str | Path | None, *, container_isolation_accepted: bool | None = None) -> L3GateResult:
    flags = load_flags_sidecar(workspace_root) if workspace_root is not None else None
    owner = load_owner_acceptance(workspace_root)
    return evaluate_l3_gate(flags, owner, container_isolation_accepted=container_isolation_accepted)


def deny_generated_code_outside_l3(execution_class: str, execution_level: str) -> dict[str, str] | None:
    normalized = (execution_class or "").strip().lower()
    level = (execution_level or "").strip().upper()
    if normalized == "generated_code" and level not in {"L3"}:
        return {
            "code": "generated_code_requires_l3",
            "message": "generated_code execution is refused outside L3 isolated runners ",
        }
    return None
