"""Invent-and-run admission policy.

Checks domain/language allowlists, denied imports, egress, and artifact size
before a sandbox job is enqueued. Does not execute invented code.
"""

from __future__ import annotations

from typing import Any

from agents.static_invent_gate import STATIC_REFUSE_MARKERS, StaticInventRefuse, static_refuse_scan
from runtime.execution_grant import ExecutionGrant, ExecutionGrantError, assert_invented_sandbox_admitted

ALLOWED_INVENT_DOMAINS = frozenset(
    {
        "physics",
        "computer_science",
        "mathematics",
        "statistics",
        "tabular",
        "molecular",
        "aiml",
        "chemistry_soft",
        "general",
    }
)

ALLOWED_LANGUAGES = frozenset({"python", "py"})

DENIED_IMPORT_MARKERS = frozenset(
    {
        "import subprocess",
        "from subprocess",
        "import socket",
        "from socket",
        "import ctypes",
        "from ctypes",
        "import multiprocessing",
        "from multiprocessing",
        "import requests",
        "from requests",
        "import urllib",
        "from urllib",
        "import http.client",
        "from http",
        "import pickle",
        "from pickle",
        "import os",
        "from os",
        "import shutil",
        "from shutil",
        "import pathlib",
        "from pathlib",
    }
)

MAX_ARTIFACT_BYTES = 64_000
MAX_TOTAL_ARTIFACT_BYTES = 256_000


class InventPolicyError(ValueError):
    """Invented step refused by policy before sandbox enqueue."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


def admit_invented_step(
    *,
    grant: ExecutionGrant | dict[str, Any],
    step: dict[str, Any],
    invent_and_run_enabled: bool,
    artifact_files: dict[str, str] | None = None,
    artifact_language: str | None = None,
    artifact_bytes: int | None = None,
) -> dict[str, Any]:
    """Fail-closed admission for enqueue. Returns an honesty/admission record."""
    if isinstance(grant, dict):
        allow = bool(grant.get("allow_invented_code"))
        try:
            assert_invented_sandbox_admitted(
                _GrantView(grant),
                invent_and_run_enabled=invent_and_run_enabled,
            )
        except ExecutionGrantError as exc:
            raise InventPolicyError("grant_refused", str(exc)) from exc
        domains = list(grant.get("domains") or [])
        require_approval = grant.get("require_step_approval_for_generated", True) is not False
        max_egress = grant.get("max_egress") or "none"
    else:
        try:
            assert_invented_sandbox_admitted(grant, invent_and_run_enabled=invent_and_run_enabled)
        except ExecutionGrantError as exc:
            raise InventPolicyError("grant_refused", str(exc)) from exc
        allow = grant.allow_invented_code
        domains = list(grant.domains)
        require_approval = grant.require_step_approval_for_generated is not False
        max_egress = grant.max_egress or "none"

    if not allow:
        raise InventPolicyError("allow_invented_code", "invented sandbox refused: allow_invented_code is false")

    domain = str(step.get("domain") or "")
    if domain not in ALLOWED_INVENT_DOMAINS and domain not in domains:
        raise InventPolicyError("domain_refused", f"invent domain refused: {domain}")
    if domain not in ALLOWED_INVENT_DOMAINS:
                                                                         
        if domain in {"medicine", "wet_lab", "clinical"}:
            raise InventPolicyError("domain_refused", f"invent domain refused: {domain}")

    language = (artifact_language or str((step.get("inputs") or {}).get("language") or "python")).lower()
    if language not in ALLOWED_LANGUAGES:
        raise InventPolicyError("language_refused", f"invent language refused: {language}")

    if max_egress not in {"none", "allowlist"}:
        raise InventPolicyError("egress_refused", f"invent egress refused: {max_egress}")
                                                                               
    if max_egress == "allowlist":
                                                                              
        egress_note = "egress_allowlist_pending_docker"
    else:
        egress_note = "egress_none"

    files = artifact_files or {}
    total = artifact_bytes if artifact_bytes is not None else sum(len(v.encode("utf-8")) for v in files.values())
    if total > MAX_TOTAL_ARTIFACT_BYTES:
        raise InventPolicyError("artifact_too_large", f"invent artifacts exceed {MAX_TOTAL_ARTIFACT_BYTES} bytes")
    for name, body in files.items():
        raw = body.encode("utf-8") if isinstance(body, str) else b""
        if len(raw) > MAX_ARTIFACT_BYTES:
            raise InventPolicyError("artifact_too_large", f"file {name} exceeds {MAX_ARTIFACT_BYTES} bytes")
        try:
            static_refuse_scan(body, artifact_id=name)
        except StaticInventRefuse as exc:
            raise InventPolicyError("static_refuse", str(exc)) from exc
        lowered = body.lower()
        for marker in DENIED_IMPORT_MARKERS:
            if marker in lowered:
                raise InventPolicyError("import_denied", f"denied import pattern: {marker}")
        for marker in STATIC_REFUSE_MARKERS:
            if marker.lower() in lowered:
                raise InventPolicyError("static_refuse", f"static invent refuse: {marker}")

                                                               
    source = str((step.get("inputs") or {}).get("generated_code") or (step.get("inputs") or {}).get("source") or "")
    if source:
        try:
            static_refuse_scan(source, artifact_id=str(step.get("code_ref") or step.get("step_id")))
        except StaticInventRefuse as exc:
            raise InventPolicyError("static_refuse", str(exc)) from exc
        lowered = source.lower()
        for marker in DENIED_IMPORT_MARKERS:
            if marker in lowered:
                raise InventPolicyError("import_denied", f"denied import pattern: {marker}")

    if require_approval and step.get("runtime_status") not in {"approved", "running", "running_async"}:
        raise InventPolicyError("human_approval_required", "generated steps require human approval before enqueue")

    return {
        "admitted": True,
        "domain": domain,
        "language": language,
        "egress": egress_note,
        "artifact_bytes": total,
        "require_step_approval_for_generated": require_approval,
        "honesty_badge": "generated_sandbox_proposed",
        "discovery_claim": False,
    }


class _GrantView:
    """Minimal grant surface for assert_invented_sandbox_admitted."""

    def __init__(self, body: dict[str, Any]) -> None:
        self.allow_invented_code = bool(body.get("allow_invented_code"))
        self.require_step_approval_for_generated = body.get("require_step_approval_for_generated", True) is not False
        self.execution_classes = tuple(body.get("execution_classes") or ())
        self.max_wall_s = body.get("max_wall_s")
        self.max_cpus = body.get("max_cpus")
        self.max_memory_mb = body.get("max_memory_mb")
        self.max_egress = body.get("max_egress")
        self.max_spend_usd = body.get("max_spend_usd")
