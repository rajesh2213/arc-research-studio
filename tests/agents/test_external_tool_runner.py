"""isolation acceptance — external tool runner refusal contract."""

from __future__ import annotations

import pytest

from agents.external_tool_runner import run_external_tool, tool_contract


def test_present_unauthorized_tool_is_refused() -> None:
    contract = tool_contract(
        tool_id="fixture-solver",
        argv=["fixture-solver", "--input", "in.json"],
        workspace_root="/tmp/arc-workspace",
    )
    result = run_external_tool(contract, execution_authorized=False, tool_present=True)
    assert result["status"] == "refused"
    assert result["code"] == "not_authorized"
    assert result["started"] is False
    assert result["execution_dispatcher_invoked"] is False
    assert result["grants_execution"] is False


def test_shell_metacharacters_rejected() -> None:
    with pytest.raises(ValueError, match="shell"):
        tool_contract(
            tool_id="bad",
            argv=["echo", "a;b"],
            workspace_root="/tmp/ws",
        )


def test_authorization_journal_is_not_a_grant() -> None:
    contract = tool_contract(
        tool_id="fixture-solver",
        argv=["fixture-solver"],
        workspace_root="/tmp/ws",
    )
    result = run_external_tool(
        contract,
        execution_authorized=True,
        authorization_record={"grants_execution": True},
    )
    assert result["status"] == "refused"
    assert result["code"] == "journal_is_not_a_grant"
    assert result["started"] is False
