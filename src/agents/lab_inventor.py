"""LLM invent → validated LabPlan + artifact blobs.

Generate ≠ run. This module proposes structured plans and fingerprints file
blobs after a static refuse gate. It never executes invented code, starts a
sandbox job, or bypasses ExecutionGrant.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from agents.static_invent_gate import StaticInventRefuse, static_gate_report, static_refuse_files
from contracts.lab_plan import LabPlan, LabPlanError, validate_lab_plan
from contracts.sandbox_job import InventedArtifact, SandboxJobError, validate_invented_artifact
from persistence.repository import canonical_fingerprint

_PROPOSAL_DIR = Path(".arc") / "lab_proposals"
_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_PROVIDER = Callable[[str], dict[str, Any]]


class LabInventError(ValueError):
    """Invent proposal missing, malformed, or statically refused."""


def proposal_directory(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / _PROPOSAL_DIR


def invent_lab_plan(
    *,
    workspace_root: Path | str,
    run_id: str,
    prompt: str,
    domains: list[str] | None = None,
    provider: _PROVIDER | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Invent a LabPlan + artifacts. Does not execute code or start a session.

    When ``provider`` is None, builds a deterministic multi-domain proposal for
    tests and offline demos. Provider output must be JSON with ``lab_plan`` and
    optional ``artifacts`` (list of {artifact_id, language, entrypoint, files}).
    """
    if _RUN_ID.fullmatch(run_id) is None:
        raise LabInventError("run_id is invalid")
    text = (prompt or "").strip()
    if not text:
        raise LabInventError("prompt is required")
    domain_list = [item.strip() for item in (domains or ["physics", "computer_science"]) if item and item.strip()]
    if not domain_list:
        raise LabInventError("domains are required")

    if provider is None:
        raw = _deterministic_proposal(run_id=run_id, prompt=text, domains=domain_list)
    else:
        try:
            raw = provider(text)
        except Exception as exc:  # noqa: BLE001 — normalize provider failures
            raise LabInventError(f"provider invent failed: {exc}") from exc
        if not isinstance(raw, dict):
            raise LabInventError("provider must return a mapping")

    return finalize_invent_proposal(
        workspace_root=workspace_root,
        run_id=run_id,
        prompt=text,
        raw=raw,
        domains=domain_list,
        persist=persist,
    )


def finalize_invent_proposal(
    *,
    workspace_root: Path | str,
    run_id: str,
    prompt: str,
    raw: dict[str, Any],
    domains: list[str],
    persist: bool = True,
) -> dict[str, Any]:
    """Validate plan + artifacts, run static gate, fingerprint, optionally persist."""
    plan_body = raw.get("lab_plan") if isinstance(raw.get("lab_plan"), dict) else raw
    if not isinstance(plan_body, dict):
        raise LabInventError("lab_plan is required")

    artifacts_in = raw.get("artifacts") if isinstance(raw.get("artifacts"), list) else []
    artifact_records: list[dict[str, Any]] = []
    code_summaries: list[dict[str, Any]] = []
    refusals: list[dict[str, Any]] = []

    for index, item in enumerate(artifacts_in):
        if not isinstance(item, dict):
            refusals.append({"index": index, "reason": "artifact_not_object"})
            continue
        artifact_id = str(item.get("artifact_id") or f"art-{index + 1}")
        files = item.get("files") if isinstance(item.get("files"), dict) else {}
        try:
            static_refuse_files({str(k): str(v) for k, v in files.items()}, artifact_id=artifact_id)
        except StaticInventRefuse as exc:
            refusals.append(
                {
                    "artifact_id": artifact_id,
                    "reason": "static_refuse",
                    "marker": exc.marker,
                    "message": str(exc),
                }
            )
            continue
        fingerprint = canonical_fingerprint({"files": files, "entrypoint": item.get("entrypoint")})
        try:
            artifact = validate_invented_artifact(
                {
                    "artifact_id": artifact_id,
                    "language": item.get("language") or "python",
                    "entrypoint": item.get("entrypoint") or "main.py",
                    "files_fingerprint": fingerprint,
                }
            )
        except (SandboxJobError, Exception) as exc:  # noqa: BLE001
            refusals.append({"artifact_id": artifact_id, "reason": str(exc)})
            continue
        record = artifact.record()
        record["files"] = {str(k): str(v) for k, v in files.items()}
        record["line_count"] = sum(str(v).count("\n") + 1 for v in files.values()) if files else 0
        record["char_count"] = sum(len(str(v)) for v in files.values())
        artifact_records.append(record)
        code_summaries.append(
            {
                "artifact_id": artifact_id,
                "language": record["language"],
                "entrypoint": record["entrypoint"],
                "files_fingerprint": record["files_fingerprint"],
                "files": sorted(files.keys()),
                "line_count": record["line_count"],
                "preview": _preview(files.get(record["entrypoint"]) or next(iter(files.values()), "")),
            }
        )

    if artifacts_in and not artifact_records and refusals:
        raise LabInventError(f"all invented artifacts refused: {[r.get('marker') or r.get('reason') for r in refusals]}")

    # Ensure llm_invented steps carry refs to accepted artifacts when present.
    plan_body = dict(plan_body)
    plan_body.setdefault("plan_id", f"plan-invent-{uuid.uuid4().hex[:10]}")
    plan_body.setdefault("hypothesis", prompt[:500])
    plan_body.setdefault("domains", domains)
    plan_body.setdefault(
        "honesty",
        [
            "Invent proposes a LabPlan only.",
            "Invented code is not executed on the host.",
            "Sandbox job dispatch requires a separate execution grant.",
        ],
    )
    plan_body["discovery_claim"] = False
    steps = plan_body.get("steps")
    if isinstance(steps, list) and artifact_records:
        primary = artifact_records[0]["artifact_id"]
        rewritten: list[Any] = []
        for step in steps:
            if not isinstance(step, dict):
                rewritten.append(step)
                continue
            item = dict(step)
            if item.get("source") == "llm_invented" or item.get("risk_tier") == "generated_sandbox":
                item["source"] = "llm_invented"
                item["risk_tier"] = "generated_sandbox"
                item.setdefault("code_ref", primary)
                item.setdefault("kind", "l3_program")
                inputs = dict(item.get("inputs") or {})
                inputs.setdefault("program_hash", artifact_records[0]["files_fingerprint"][:32])
                inputs.setdefault("source_ref", primary)
                item["inputs"] = inputs
            rewritten.append(item)
        plan_body["steps"] = rewritten

    try:
        plan = validate_lab_plan(plan_body)
    except LabPlanError as exc:
        raise LabInventError(str(exc)) from exc

    proposal_id = f"prop-{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()
    proposal: dict[str, Any] = {
        "schema_version": 1,
        "kind": "lab_plan_proposal",
        "proposal_id": proposal_id,
        "run_id": run_id,
        "created_at": created_at,
        "prompt": prompt,
        "domains": list(domains),
        "lab_plan": plan.record(),
        "artifacts": artifact_records,
        "code_summaries": code_summaries,
        "static_gate": {"refusals": refusals, "accepted": len(artifact_records)},
        "executed": False,
        "honesty": [
            "Generate ≠ run: proposal only.",
            "Approve-execution without invent admission stays catalog-only.",
            "No host exec of invented code.",
        ],
        "fingerprint": canonical_fingerprint(
            {
                "lab_plan": plan.record(),
                "artifacts": [
                    {
                        "artifact_id": item["artifact_id"],
                        "files_fingerprint": item["files_fingerprint"],
                    }
                    for item in artifact_records
                ],
            }
        ),
    }

    if persist:
        path = save_lab_proposal(workspace_root, proposal)
        proposal["path"] = str(path)
    return proposal


def save_lab_proposal(workspace_root: Path | str, proposal: dict[str, Any]) -> Path:
    root = Path(workspace_root)
    directory = proposal_directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    proposal_id = str(proposal.get("proposal_id") or "")
    if not proposal_id.startswith("prop-"):
        raise LabInventError("proposal_id is invalid")
    target = directory / f"{proposal_id}.json"
    temporary = target.with_suffix(".tmp")
    payload = json.dumps(proposal, separators=(",", ":"), sort_keys=True).encode("utf-8")
    temporary.write_bytes(payload)
    temporary.replace(target)
    return target


def load_lab_proposal(workspace_root: Path | str, proposal_id: str) -> dict[str, Any] | None:
    target = proposal_directory(workspace_root) / f"{proposal_id}.json"
    if not target.is_file() or target.is_symlink():
        return None
    try:
        body = json.loads(target.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise LabInventError("proposal unreadable") from None
    if not isinstance(body, dict):
        raise LabInventError("proposal malformed")
    return body


def proposal_summary(proposal: dict[str, Any]) -> dict[str, Any]:
    """UI-facing summary: plan steps + code previews, never claims execution."""
    plan = proposal.get("lab_plan") if isinstance(proposal.get("lab_plan"), dict) else {}
    steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
    return {
        "proposal_id": proposal.get("proposal_id"),
        "run_id": proposal.get("run_id"),
        "plan_id": plan.get("plan_id"),
        "hypothesis": plan.get("hypothesis"),
        "domains": proposal.get("domains") or plan.get("domains") or [],
        "step_count": len(steps),
        "steps": [
            {
                "step_id": item.get("step_id"),
                "kind": item.get("kind"),
                "domain": item.get("domain"),
                "title": item.get("title"),
                "source": item.get("source"),
                "risk_tier": item.get("risk_tier"),
                "code_ref": item.get("code_ref"),
            }
            for item in steps
            if isinstance(item, dict)
        ],
        "code_summaries": proposal.get("code_summaries") or [],
        "static_gate": proposal.get("static_gate") or {},
        "executed": False,
        "honesty": proposal.get("honesty") or [],
        "fingerprint": proposal.get("fingerprint"),
    }


def _deterministic_proposal(*, run_id: str, prompt: str, domains: list[str]) -> dict[str, Any]:
    """Offline invent path used when no provider is wired."""
    plan_id = f"plan-invent-{run_id[-8:]}"
    artifact_id = f"art-{run_id[-8:]}"
    files = {
        "main.py": (
            "# ARC invented stub — not executed on the host.\n"
            "def run(x: float = 1.0) -> dict:\n"
            "    \"\"\"Deterministic kinematics-style fixture for invent demos.\"\"\"\n"
            "    return {\"ok\": True, \"x\": float(x) * 2.0, \"note\": \"proposal_only\"}\n"
        )
    }
    fingerprint = canonical_fingerprint({"files": files, "entrypoint": "main.py"})
    steps: list[dict[str, Any]] = [
        {
            "step_id": "step-invent-sandbox",
            "kind": "l3_program",
            "domain": domains[0],
            "title": "Invented sandbox program (gated)",
            "source": "llm_invented",
            "risk_tier": "generated_sandbox",
            "code_ref": artifact_id,
            "inputs": {
                "program_hash": fingerprint[:32],
                "source_ref": artifact_id,
                "generated_code": files["main.py"],
            },
            "expected_outputs": ["metrics"],
            "max_seconds": 30,
        }
    ]
    if "physics" in domains or domains[0] == "physics":
        steps.append(
            {
                "step_id": "step-catalog-physics",
                "kind": "registered_op",
                "domain": "physics",
                "title": "Catalog kinematics companion",
                "source": "catalog",
                "risk_tier": "catalog",
                "operation": "simulate_constant_acceleration",
                "inputs": {
                    "request_id": "sim-invent01",
                    "x0": 0.0,
                    "v0": 0.0,
                    "acceleration": 1.0,
                    "duration": 1.0,
                    "sample_count": 2,
                    "assumptions": ["Catalog companion beside invented proposal."],
                    "task_id": "step-catalog-physics",
                },
            }
        )
    return {
        "lab_plan": {
            "schema_version": 1,
            "plan_id": plan_id,
            "hypothesis": prompt[:500],
            "domains": domains,
            "success_criteria": ["proposal_validated", "static_gate_clean"],
            "steps": steps,
            "honesty": [
                "Deterministic invent proposal (no live provider).",
                "Invented code is not executed.",
            ],
            "discovery_claim": False,
        },
        "artifacts": [
            {
                "artifact_id": artifact_id,
                "language": "python",
                "entrypoint": "main.py",
                "files": files,
            }
        ],
    }


def revise_remaining_plan(
    *,
    workspace_root: Path | str,
    run_id: str,
    prompt: str,
    domains: list[str] | None = None,
    round_index: int = 1,
    persist: bool = False,
) -> dict[str, Any]:
    """Invent a bounded replacement tail for adaptive revise.

    Returns validated step dicts + artifacts. Does not mutate the session and
    does not execute invented code. Caller must re-admit via invent_policy.
    """
    domain_list = [item.strip() for item in (domains or ["physics"]) if item and item.strip()]
    if not domain_list:
        raise LabInventError("domains are required")
    domain = domain_list[0]
    suffix = f"r{max(1, int(round_index))}"
    artifact_id = f"art-revise-{run_id[-8:]}-{suffix}"
    files = {
        "main.py": (
            "# ARC revise_tail stub — not executed on the host.\n"
            f"# round={suffix}\n"
            "def run(x: float = 1.0) -> dict:\n"
            "    return {\"ok\": True, \"revised\": True, \"x\": float(x), \"discovery_claim\": False}\n"
        )
    }
    fingerprint = canonical_fingerprint({"files": files, "entrypoint": "main.py", "round": suffix})
    raw = {
        "lab_plan": {
            "schema_version": 1,
            "plan_id": f"plan-revise-{run_id[-8:]}-{suffix}",
            "hypothesis": (prompt or "adaptive revise_tail")[:500],
            "domains": domain_list,
            "success_criteria": ["revise_tail_validated", "static_gate_clean"],
            "steps": [
                {
                    "step_id": f"step-revise-sandbox-{suffix}",
                    "kind": "l3_program",
                    "domain": domain,
                    "title": f"Revised invented sandbox ({suffix})",
                    "source": "llm_invented",
                    "risk_tier": "generated_sandbox",
                    "code_ref": artifact_id,
                    "inputs": {
                        "program_hash": fingerprint[:32],
                        "source_ref": artifact_id,
                        "generated_code": files["main.py"],
                        "language": "python",
                        "entrypoint": "main.py",
                        "_adaptive_round": round_index,
                    },
                    "expected_outputs": ["metrics"],
                    "max_seconds": 30,
                },
                {
                    "step_id": f"step-revise-analyze-{suffix}",
                    "kind": "analyze_results",
                    "domain": domain,
                    "title": "Post-sandbox analyze (software)",
                    "source": "catalog",
                    "risk_tier": "catalog",
                    "inputs": {"note": "pack analyze helper after sandbox; not wet-lab"},
                    "expected_outputs": ["metrics"],
                },
            ],
            "honesty": [
                "Adaptive revise_tail proposal only.",
                "Invented code is not executed here.",
                "Sandbox success ≠ discovery.",
            ],
            "discovery_claim": False,
        },
        "artifacts": [
            {
                "artifact_id": artifact_id,
                "language": "python",
                "entrypoint": "main.py",
                "files": files,
            }
        ],
    }
    return finalize_invent_proposal(
        workspace_root=workspace_root,
        run_id=run_id,
        prompt=prompt or "revise_tail",
        raw=raw,
        domains=domain_list,
        persist=persist,
    )


def _preview(text: object, *, limit: int = 240) -> str:
    body = str(text or "")
    if len(body) <= limit:
        return body
    return body[: limit - 1] + "…"


# Re-export for callers that only need a report helper.
__all__ = [
    "LabInventError",
    "InventedArtifact",
    "finalize_invent_proposal",
    "invent_lab_plan",
    "load_lab_proposal",
    "proposal_directory",
    "proposal_summary",
    "revise_remaining_plan",
    "save_lab_proposal",
    "static_gate_report",
]
