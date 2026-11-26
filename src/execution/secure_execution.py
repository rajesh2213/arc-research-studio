"""Secure execution product class mapping .

``secure_execution`` may only be advertised when it maps to accepted L3/container isolation
evidence. Host-worker results must never inherit the secure label.
"""

from __future__ import annotations

from typing import Any


SECURE_REQUIRES = ("container_isolation_accepted", "D85-01", "D86-01")


def map_secure_execution_claim(
    *,
    container_isolation_accepted: bool,
    d85_approved: bool,
    d86_approved: bool,
    evidence_class: str | None = None,
) -> dict[str, Any]:
    """Return whether secure_execution product claims are allowed."""
    evidence = (evidence_class or "").strip().lower()
    if evidence in {"host_worker", "job_object", "windows_job"}:
        return {
            "ok": True,
            "allowed": False,
            "code": "secure_not_inherited_from_host_worker",
            "message": "Host-worker / job-object evidence must not be labelled secure_execution.",
            "requires": list(SECURE_REQUIRES),
        }
    missing = []
    if not container_isolation_accepted:
        missing.append("container_isolation_accepted")
    if not d85_approved:
        missing.append("D85-01")
    if not d86_approved:
        missing.append("D86-01")
    if missing:
        return {
            "ok": True,
            "allowed": False,
            "code": "secure_execution_preconditions_missing",
            "missing": missing,
            "message": "secure_execution remains denied until container isolation + D85 + D86.",
        }
    return {
        "ok": True,
        "allowed": True,
        "code": "secure_maps_to_l3_container_isolation",
        "mapped_to": "L3_container_isolation",
        "message": "secure_execution may be advertised only as L3/container isolation-backed isolation.",
    }
