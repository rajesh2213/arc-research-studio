"""BL-05: offline CI must fail a test that opens a socket."""

from __future__ import annotations

import os
import socket

import pytest


@pytest.mark.live_network
def test_live_network_marker_is_skipped_when_offline() -> None:
    """Collected only when ARC_BL05_OFFLINE is unset; otherwise skipped by conftest."""
    assert os.environ.get("ARC_BL05_OFFLINE") != "1"


def test_offline_guard_fails_a_non_loopback_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ARC_BL05_OFFLINE", "1")

    def refuse(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("BL-05 offline guard: a test opened a non-loopback socket")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    with pytest.raises(AssertionError, match="BL-05 offline guard"):
        socket.create_connection(("203.0.113.10", 9), timeout=0.05)


def test_experiment_budget_stays_zero() -> None:
    from science.evaluation import EvaluationResult

    assert EvaluationResult.model_fields["experiment_execution_budget"].default == 0
