"""secure_execution maps only to L3/container isolation evidence."""

from __future__ import annotations

from execution.secure_execution import map_secure_execution_claim


def test_host_worker_never_inherits_secure() -> None:
    result = map_secure_execution_claim(
        container_isolation_accepted=True,
        d85_approved=True,
        d86_approved=True,
        evidence_class="host_worker",
    )
    assert result["allowed"] is False
    assert result["code"] == "secure_not_inherited_from_host_worker"


def test_secure_denied_without_owner() -> None:
    result = map_secure_execution_claim(
        container_isolation_accepted=True,
        d85_approved=True,
        d86_approved=False,
        evidence_class="container",
    )
    assert result["allowed"] is False
    assert "D86-01" in result["missing"]


def test_secure_allowed_when_all_ready() -> None:
    result = map_secure_execution_claim(
        container_isolation_accepted=True,
        d85_approved=True,
        d86_approved=True,
        evidence_class="container",
    )
    assert result["allowed"] is True
    assert result["mapped_to"] == "L3_container_isolation"
