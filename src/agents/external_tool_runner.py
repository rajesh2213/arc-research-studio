"""EX-06 — External scientific software runner contract (disabled by default).

Installing a tool on the host does not enable it. Invocation without an
EX-04 execution authorization record returns ``refused`` and starts nothing.
Shell invocation is never used. Workspace confinement and time limits are
declared in the contract even while the class remains disabled.
"""

from __future__ import annotations

from typing import Any

EXTERNAL_TOOL_CLASS = "external_scientific_software"
CONTRACT_VERSION = 1


def tool_contract(*, tool_id: str, argv: list[str], workspace_root: str, timeout_seconds: int = 30) -> dict[str, Any]:
    """Declare a non-shell tool invocation contract. Does not execute."""
    if not isinstance(tool_id, str) or not tool_id.strip():
        raise ValueError("tool_id is required")
    if not isinstance(argv, list) or not argv or any(not isinstance(item, str) or not item for item in argv):
        raise ValueError("argv must be a non-empty list of strings")
    if any("|" in item or ";" in item or "&" in item or "`" in item for item in argv):
        raise ValueError("shell metacharacters are not permitted in argv")
    if not isinstance(workspace_root, str) or not workspace_root.strip():
        raise ValueError("workspace_root is required")
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds < 1:
        raise ValueError("timeout_seconds must be a positive integer")
    return {
        "kind": "arc.external_tool_contract",
        "version": CONTRACT_VERSION,
        "execution_class": EXTERNAL_TOOL_CLASS,
        "tool_id": tool_id.strip(),
        "argv": list(argv),
        "shell": False,
        "workspace_root": workspace_root,
        "timeout_seconds": timeout_seconds,
        "enabled": False,
    }


def run_external_tool(
    contract: dict[str, Any],
    *,
    execution_authorized: bool = False,
    authorization_record: dict[str, Any] | None = None,
    tool_present: bool = True,
) -> dict[str, Any]:
    """Refuse unless EX-04 has authorized this execution class. Never starts a process here."""
    if not isinstance(contract, dict) or contract.get("kind") != "arc.external_tool_contract":
        return _refused("invalid_contract", "External tool contract is invalid.")
    if contract.get("shell") is not False:
        return _refused("shell_forbidden", "Shell invocation is forbidden.")
    if tool_present and not execution_authorized:
        return _refused(
            "not_authorized",
            "Tool is present but the external_scientific_software class is not authorized (EX-04).",
            tool_id=contract.get("tool_id"),
        )
    if not execution_authorized:
        return _refused(
            "not_authorized",
            "external_scientific_software remains disabled until EX-04 authorization exists.",
            tool_id=contract.get("tool_id"),
        )
    record = authorization_record if isinstance(authorization_record, dict) else {}
    if record.get("grants_execution") is True:
        return _refused(
            "journal_is_not_a_grant",
            "A stored journal or report must not grant execution; live authorization is required.",
            tool_id=contract.get("tool_id"),
        )
    # Even with a flag, this module does not spawn processes in Release 1.
    return _refused(
        "class_disabled",
        "EX-06 runner contract is implemented for refusal tests; live tool execution stays disabled.",
        tool_id=contract.get("tool_id"),
    )


def _refused(code: str, message: str, **extra: Any) -> dict[str, Any]:
    body = {
        "status": "refused",
        "code": code,
        "message": message,
        "started": False,
        "execution_dispatcher_invoked": False,
        "grants_execution": False,
        "execution_class": EXTERNAL_TOOL_CLASS,
    }
    body.update(extra)
    return body
