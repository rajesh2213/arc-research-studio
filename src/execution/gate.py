"""L1 experiment enablement gate (D57-02).

Product defaults follow D57-02 approval (L1 flag on, budget ≥ 1) plus
the recorded owner register. Workspace sidecars may still override. L2+/secure
remain denied. Pass ``owner_record={}`` to simulate a missing acceptance.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from contracts.feature_flags import UniversalEngineFlags, load_flags_sidecar

OWNER_ACCEPTANCE_FILENAME = "arc-owner-decisions.json"
DENIED_EXECUTION_CLASSES = frozenset(
    {
        "generated_code",
        "container",
        "secure_execution",
        "supervised_worker",
        "remote",
        "l2_local",
        "l3_isolated",
        "l4_remote",
    }
)


@dataclass(frozen=True)
class L1GateResult:
    allowed: bool
    budget: int
    blockers: list[dict[str, str]]
    decision_id: str = "D57-02"

    def record(self) -> dict[str, Any]:
        return asdict(self)


def load_owner_acceptance(workspace_root: str | Path | None) -> dict[str, Any]:
    """Load ``arc-owner-decisions.json``, else the code register map."""
    if workspace_root is not None:
        path = Path(workspace_root) / OWNER_ACCEPTANCE_FILENAME
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raw = None
            if isinstance(raw, dict):
                return raw
    from contracts.owner_decisions import acceptance_map_for_gate

    return acceptance_map_for_gate()


def d57_02_accepted(owner_record: dict[str, Any] | None) -> bool:
    if not isinstance(owner_record, dict):
        return False
    # Shapes: {"D57-02": {"status": "accepted"|"approved"}} or nested decisions map/list
    direct = owner_record.get("D57-02")
    if isinstance(direct, dict) and str(direct.get("status") or "").lower() in {"accepted", "approved"}:
        return True
    if isinstance(direct, str) and direct.lower() in {"accepted", "approved"}:
        return True
    nested = owner_record.get("decisions")
    if isinstance(nested, dict):
        item = nested.get("D57-02")
        if isinstance(item, dict) and str(item.get("status") or "").lower() in {"accepted", "approved"}:
            return True
        if isinstance(item, str) and item.lower() in {"accepted", "approved"}:
            return True
    if isinstance(nested, list):
        for item in nested:
            if not isinstance(item, dict):
                continue
            if item.get("decision_id") == "D57-02" and str(item.get("status") or "").lower() in {
                "accepted",
                "approved",
            }:
                return True
    return False


def evaluate_l1_gate(
    flags: UniversalEngineFlags | None = None,
    owner_record: dict[str, Any] | None = None,
) -> L1GateResult:
    checked = flags
    blockers: list[dict[str, str]] = []
    if checked is None:
        from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

        checked = DEFAULT_UNIVERSAL_ENGINE_FLAGS
                                                                                      
    resolved_owner = load_owner_acceptance(None) if owner_record is None else owner_record
    if not checked.l1_experiment_execution_enabled:
        blockers.append(
            {
                "code": "l1_flag_disabled",
                "message": "l1_experiment_execution_enabled is false",
            }
        )
    if checked.max_experiment_budget <= 0:
        blockers.append(
            {
                "code": "budget_zero",
                "message": "max_experiment_budget is 0; D57-02 requires a positive L1 budget",
            }
        )
    if not d57_02_accepted(resolved_owner):
        blockers.append(
            {
                "code": "d57_02_not_accepted",
                "message": "Owner decision D57-02 is not recorded as accepted/approved",
            }
        )
    if blockers:
        return L1GateResult(allowed=False, budget=0, blockers=blockers)
    return L1GateResult(allowed=True, budget=int(checked.max_experiment_budget), blockers=[])


def resolve_l1_gate(workspace_root: str | Path | None) -> L1GateResult:
    flags = load_flags_sidecar(workspace_root) if workspace_root is not None else None
    owner = load_owner_acceptance(workspace_root)
    return evaluate_l1_gate(flags, owner)


def deny_non_l1_class(execution_class: str) -> dict[str, str] | None:
    normalized = (execution_class or "").strip().lower()
    if normalized in DENIED_EXECUTION_CLASSES:
        return {
            "code": "execution_class_denied",
            "message": f"{execution_class} is not authorized by prior gated work (L1 in_process_registered only)",
        }
    if normalized not in {"in_process_registered", "l1", ""}:
        return {
            "code": "execution_class_unsupported",
            "message": f"unsupported execution_class={execution_class!r}; only in_process_registered is allowed",
        }
    return None
