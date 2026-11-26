"""L2 local scientific enablement gate ( / D81-02)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from contracts.feature_flags import UniversalEngineFlags, load_flags_sidecar
from execution.gate import load_owner_acceptance

DENIED_NON_L2_CLASSES = frozenset(
    {
        "generated_code",
        "container",
        "secure_execution",
        "supervised_worker",
        "remote",
        "l3_isolated",
        "l4_remote",
    }
)


@dataclass(frozen=True)
class L2GateResult:
    allowed: bool
    budget: int
    blockers: list[dict[str, str]]
    decision_id: str = "D81-02"

    def record(self) -> dict[str, Any]:
        return asdict(self)


def d81_02_accepted(owner_record: dict[str, Any] | None) -> bool:
    if not isinstance(owner_record, dict):
        return False
    direct = owner_record.get("D81-02")
    if isinstance(direct, dict) and str(direct.get("status") or "").lower() in {"accepted", "approved"}:
        return True
    if isinstance(direct, str) and direct.lower() in {"accepted", "approved"}:
        return True
    nested = owner_record.get("decisions")
    if isinstance(nested, dict):
        item = nested.get("D81-02")
        if isinstance(item, dict) and str(item.get("status") or "").lower() in {"accepted", "approved"}:
            return True
        if isinstance(item, str) and item.lower() in {"accepted", "approved"}:
            return True
    if isinstance(nested, list):
        for item in nested:
            if not isinstance(item, dict):
                continue
            if item.get("decision_id") == "D81-02" and str(item.get("status") or "").lower() in {
                "accepted",
                "approved",
            }:
                return True
    return False


def evaluate_l2_gate(
    flags: UniversalEngineFlags | None = None,
    owner_record: dict[str, Any] | None = None,
) -> L2GateResult:
    from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

    checked = flags if flags is not None else DEFAULT_UNIVERSAL_ENGINE_FLAGS
    resolved_owner = load_owner_acceptance(None) if owner_record is None else owner_record
    blockers: list[dict[str, str]] = []
    if not checked.l2_local_scientific_execution_enabled:
        blockers.append(
            {
                "code": "l2_flag_disabled",
                "message": "l2_local_scientific_execution_enabled is false",
            }
        )
    if checked.max_experiment_budget <= 0:
        blockers.append(
            {
                "code": "budget_zero",
                "message": "max_experiment_budget is 0; L2 requires a positive budget",
            }
        )
    if not d81_02_accepted(resolved_owner):
        blockers.append(
            {
                "code": "d81_02_not_accepted",
                "message": "Owner decision D81-02 is not recorded as accepted/approved",
            }
        )
    if blockers:
        return L2GateResult(allowed=False, budget=0, blockers=blockers)
    return L2GateResult(allowed=True, budget=int(checked.max_experiment_budget), blockers=[])


def resolve_l2_gate(workspace_root: str | Path | None) -> L2GateResult:
    flags = load_flags_sidecar(workspace_root) if workspace_root is not None else None
    owner = load_owner_acceptance(workspace_root)
    return evaluate_l2_gate(flags, owner)


def deny_non_l2_class(execution_class: str) -> dict[str, str] | None:
    normalized = (execution_class or "").strip().lower()
    if normalized in DENIED_NON_L2_CLASSES:
        return {
            "code": "execution_class_denied",
            "message": f"{execution_class} is not authorized by prior gated work L2 (local scientific registered only)",
        }
    if normalized not in {"l2_local", "in_process_registered", "l2", ""}:
        return {
            "code": "execution_class_unsupported",
            "message": f"unsupported execution_class={execution_class!r}; only l2_local / in_process_registered allowed",
        }
    return None
