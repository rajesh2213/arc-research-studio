"""Preserve invention-loop lineage across revise/reject/continue."""

from __future__ import annotations

from typing import Any
from pathlib import Path

from science.independent_validation import canonical_fingerprint

INVENTION_STAGES = (
    "bold_idea",
    "formalize",
    "prior_art",
    "competing_hypotheses",
    "falsifiers",
    "authorized_tests",
    "decide",
)


def new_invention_lineage(
    *,
    idea: str,
    project_id: str = "invention-demo",
    run_id: str | None = None,
) -> dict[str, Any]:
    """In-memory lineage document (optionally mirrored to LineageStore when workspace given)."""
    import uuid

    run = run_id or f"run-{uuid.uuid4().hex[:12]}"
    branch_id = f"branch-{uuid.uuid4().hex[:16]}"
    return {
        "kind": "invention_lineage",
        "project_id": project_id,
        "run_id": run,
        "branch_id": branch_id,
        "idea_fingerprint": canonical_fingerprint({"idea": idea}),
        "nodes": [],
        "decision_history": [],
        "supersedes": None,
    }


def append_stage(
    lineage: dict[str, Any],
    *,
    stage: str,
    summary: str,
    artifacts: list[dict[str, Any]] | None = None,
    status: str = "valid",
) -> dict[str, Any]:
    import uuid

    node = {
        "node_id": f"node-{uuid.uuid4().hex[:16]}",
        "branch_id": lineage.get("branch_id"),
        "stage": stage,
        "summary": summary[:500],
        "artifacts": list(artifacts or []),
        "status": status,
        "fingerprint": canonical_fingerprint(
            {"stage": stage, "summary": summary, "artifacts": artifacts or []}
        ),
    }
    lineage.setdefault("nodes", []).append(node)
    return node


def record_decision(
    lineage: dict[str, Any],
    *,
    decision: str,
    reason: str,
    spawn_revision_branch: bool = False,
) -> dict[str, Any]:
    """Record revise/reject/continue; optionally spawn a child branch id for revise."""
    import uuid

    entry = {
        "decision": decision,
        "reason": reason[:500],
        "from_branch_id": lineage.get("branch_id"),
        "child_branch_id": None,
    }
    if spawn_revision_branch and decision == "revise":
        child = f"branch-{uuid.uuid4().hex[:16]}"
        entry["child_branch_id"] = child
        lineage["supersedes"] = lineage.get("branch_id")
        lineage["branch_id"] = child
    lineage.setdefault("decision_history", []).append(entry)
    append_stage(
        lineage,
        stage="decide",
        summary=f"{decision}: {reason}",
        artifacts=[{"decision": decision}],
    )
    return entry


def mirror_to_workspace(lineage: dict[str, Any], workspace_root: str | Path) -> dict[str, Any]:
    """Best-effort persist via LineageStore without requiring SQLite."""
    try:
        from lineage.store import LineageStore

        store = LineageStore(Path(workspace_root))
        branch = store.ensure_run_branch(
            run_id=str(lineage.get("run_id") or "run-invention"),
            stages=["intake", "evidence", "method", "critique"],
            label="invention-workflow",
        )
        return {"ok": True, "branch_id": branch.get("branch_id"), "path": str(store.path)}
    except Exception as exc:  # pragma: no cover - defensive
        return {"ok": False, "error": str(exc)}
