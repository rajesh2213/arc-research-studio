"""isolation acceptance ownership-grounded cleanup decisions. These tests never start Docker."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.container_guardian import decide
from agents.container_reaper import (
    apply_cleanup,
    decide_cleanup,
    mark_termination,
    read_ownership,
    validate_ownership,
    write_ownership,
)

_TOKEN = "a" * 32
_OTHER = "b" * 32
_NAME = "arc-exp-" + _TOKEN


def _owned(**overrides: object):
    values = {
        "workspace_id": "ws-" + ("1" * 16),
        "run_id": "run-ex03000001",
        "container_name": _NAME,
        "run_token": _TOKEN,
        "created_monotonic": 100.0,
    }
    values.update(overrides)
    return validate_ownership(**values)  # type: ignore[arg-type]


def test_ownership_rejects_mismatched_token_and_foreign_names() -> None:
    with pytest.raises(ValueError):
        validate_ownership(
            workspace_id="ws",
            run_id="run-1",
            container_name="arc-exp-" + _OTHER,
            run_token=_TOKEN,
        )
    with pytest.raises(ValueError):
        validate_ownership(
            workspace_id="ws",
            run_id="run-1",
            container_name="not-an-arc-container",
            run_token=_TOKEN,
        )


def test_decide_cleanup_refuses_wrong_workspace_or_token() -> None:
    owned = _owned()
    wrong_ws = decide_cleanup(
        owned,
        expected_workspace_id="other",
        expected_run_id=owned.run_id,
        observed_token=_TOKEN,
        supervisor_alive=False,
        guardian_alive=False,
        released=False,
    )
    assert wrong_ws.action == "refuse" and wrong_ws.reason == "ownership_mismatch"
    wrong_token = decide_cleanup(
        owned,
        expected_workspace_id=owned.workspace_id,
        expected_run_id=owned.run_id,
        observed_token=_OTHER,
        supervisor_alive=False,
        guardian_alive=False,
        released=True,
    )
    assert wrong_token.action == "refuse" and wrong_token.reason == "token_mismatch"


def test_supervisor_death_and_release_remove_only_owned_container() -> None:
    owned = _owned()
    death = decide_cleanup(
        owned,
        expected_workspace_id=owned.workspace_id,
        expected_run_id=owned.run_id,
        observed_token=_TOKEN,
        supervisor_alive=False,
        guardian_alive=True,
        released=False,
    )
    assert death.action == "remove" and death.reason == "supervisor_death"
    released = decide_cleanup(
        owned,
        expected_workspace_id=owned.workspace_id,
        expected_run_id=owned.run_id,
        observed_token=_TOKEN,
        supervisor_alive=True,
        guardian_alive=True,
        released=True,
    )
    assert released.action == "remove" and released.reason == "guardian_release"
    gone = decide_cleanup(
        owned,
        expected_workspace_id=owned.workspace_id,
        expected_run_id=owned.run_id,
        observed_token=None,
        supervisor_alive=False,
        guardian_alive=False,
        released=True,
    )
    assert gone.action == "already_gone"


def test_stale_detection_and_active_wait() -> None:
    owned = _owned(created_monotonic=10.0)
    active = decide_cleanup(
        owned,
        expected_workspace_id=owned.workspace_id,
        expected_run_id=owned.run_id,
        observed_token=_TOKEN,
        supervisor_alive=True,
        guardian_alive=True,
        released=False,
        now_monotonic=20.0,
        stale_after_seconds=100.0,
    )
    assert active.action == "wait" and active.reason == "run_still_active"
    stale = decide_cleanup(
        owned,
        expected_workspace_id=owned.workspace_id,
        expected_run_id=owned.run_id,
        observed_token=_TOKEN,
        supervisor_alive=True,
        guardian_alive=True,
        released=False,
        now_monotonic=200.0,
        stale_after_seconds=100.0,
    )
    assert stale.action == "remove" and stale.reason == "stale"


def test_apply_cleanup_is_idempotent_and_skips_refuse(tmp_path: Path) -> None:
    owned = _owned()
    write_ownership(tmp_path, owned)
    assert read_ownership(tmp_path) == owned
    calls: list[tuple[str, str]] = []

    def remover(name: str, token: str) -> bool:
        calls.append((name, token))
        return True

    first = apply_cleanup(
        decide_cleanup(
            owned,
            expected_workspace_id=owned.workspace_id,
            expected_run_id=owned.run_id,
            observed_token=_TOKEN,
            supervisor_alive=False,
            guardian_alive=False,
            released=False,
        ),
        remover=remover,
    )
    assert first["removed"] is True and first["invoked_remover"] is True
    assert calls == [(_NAME, _TOKEN)]
    second = apply_cleanup(
        decide_cleanup(
            owned,
            expected_workspace_id=owned.workspace_id,
            expected_run_id=owned.run_id,
            observed_token=None,
            supervisor_alive=False,
            guardian_alive=False,
            released=True,
        ),
        remover=remover,
    )
    assert second["action"] == "already_gone" and second["invoked_remover"] is False
    assert calls == [(_NAME, _TOKEN)]
    refused = apply_cleanup(
        decide_cleanup(
            owned,
            expected_workspace_id="foreign",
            expected_run_id=owned.run_id,
            observed_token=_TOKEN,
            supervisor_alive=False,
            guardian_alive=False,
            released=True,
        ),
        remover=remover,
    )
    assert refused["action"] == "refuse" and refused["invoked_remover"] is False
    marked = mark_termination(owned, "supervisor_death", "removed")
    assert marked.termination_reason == "supervisor_death" and marked.cleanup_result == "removed"


def test_guardian_decide_and_reaper_agree_on_token_refusal() -> None:
    assert decide(
        parent_alive=False,
        released=False,
        observed_token=_OTHER,
        expected_token=_TOKEN,
        bound_expired=True,
    ) == "refuse"
    owned = _owned()
    assert (
        decide_cleanup(
            owned,
            expected_workspace_id=owned.workspace_id,
            expected_run_id=owned.run_id,
            observed_token=_OTHER,
            supervisor_alive=False,
            guardian_alive=False,
            released=False,
        ).action
        == "refuse"
    )
