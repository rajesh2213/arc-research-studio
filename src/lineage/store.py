"""Project-scoped research lineage graph.

Persists branch/artifact nodes under ``<workspace>/lineage/`` as JSON without a
SQLite schema bump. Each node carries ``parent_id``, ``branch_id``,
``supersedes``, and ``invalidated_by``.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from contracts.interventions import LINEAGE_STAGES, stages_invalidated_by, stages_preserved_by

_BRANCH = re.compile(r"^branch-[a-z0-9]{8,32}\Z")
_NODE = re.compile(r"^node-[a-z0-9]{8,32}\Z")
_INTERVENTION = re.compile(r"^iv-[a-z0-9]{8,32}\Z")


class LineageError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


class LineageStore:
    """One lineage document per project workspace."""

    def __init__(self, workspace_root: Path) -> None:
        self.root = Path(workspace_root) / "lineage"
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "project_lineage.json"
        self._lock = threading.Lock()
        if not self.path.is_file():
            self._write(_empty_doc())

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._read())

    def ensure_run_branch(
        self,
        *,
        run_id: str,
        stages: list[str] | None = None,
        parent_branch_id: str | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        """Attach a trunk or child branch for ``run_id`` and seed stage nodes."""
        with self._lock:
            doc = self._read()
            existing = self._branch_for_run(doc, run_id)
            if existing is not None:
                return dict(existing)
            branch_id = f"branch-{uuid.uuid4().hex[:16]}"
            now = _now()
            branch = {
                "branch_id": branch_id,
                "parent_id": parent_branch_id,
                "run_id": run_id,
                "label": (label or f"run {run_id}").strip()[:200],
                "created_at": now,
                "status": "active",
                "supersedes": None,
            }
            doc["branches"].append(branch)
            seeded = stages or list(LINEAGE_STAGES[:4])  # intake→evidence by default
            for stage in seeded:
                if stage not in LINEAGE_STAGES:
                    continue
                doc["nodes"].append(
                    {
                        "node_id": f"node-{uuid.uuid4().hex[:16]}",
                        "branch_id": branch_id,
                        "parent_id": parent_branch_id,
                        "stage": stage,
                        "run_id": run_id,
                        "status": "valid",
                        "supersedes": None,
                        "invalidated_by": None,
                        "artifact_ref": None,
                        "created_at": now,
                        "summary": f"{stage} for {run_id}",
                    }
                )
            doc["updated_at"] = now
            self._write(doc)
            return dict(branch)

    def seed_mid_run(
        self,
        *,
        run_id: str,
        completed_stages: list[str],
        label: str | None = None,
    ) -> dict[str, Any]:
        """Scenario helper: mark listed stages valid for a run branch."""
        with self._lock:
            doc = self._read()
            branch = self._branch_for_run(doc, run_id)
            now = _now()
            if branch is None:
                branch_id = f"branch-{uuid.uuid4().hex[:16]}"
                branch = {
                    "branch_id": branch_id,
                    "parent_id": None,
                    "run_id": run_id,
                    "label": (label or f"run {run_id}").strip()[:200],
                    "created_at": now,
                    "status": "active",
                    "supersedes": None,
                }
                doc["branches"].append(branch)
            else:
                branch_id = str(branch["branch_id"])
            known = {
                (n.get("branch_id"), n.get("stage"))
                for n in doc["nodes"]
                if isinstance(n, dict)
            }
            for stage in completed_stages:
                if stage not in LINEAGE_STAGES:
                    continue
                if (branch_id, stage) in known:
                    continue
                doc["nodes"].append(
                    {
                        "node_id": f"node-{uuid.uuid4().hex[:16]}",
                        "branch_id": branch_id,
                        "parent_id": branch.get("parent_id"),
                        "stage": stage,
                        "run_id": run_id,
                        "status": "valid",
                        "supersedes": None,
                        "invalidated_by": None,
                        "artifact_ref": None,
                        "created_at": now,
                        "summary": f"{stage} for {run_id}",
                    }
                )
            doc["updated_at"] = now
            self._write(doc)
            return dict(branch)

    def apply_intervention(
        self,
        *,
        intent: str,
        run_id: str,
        note: str | None = None,
        payload: dict[str, Any] | None = None,
        conversation_id: str | None = None,
    ) -> dict[str, Any]:
        """Pause-safe lineage mutation: invalidate dependents, optionally spawn a branch."""
        from contracts.interventions import INTERVENTION_INTENTS

        if intent not in INTERVENTION_INTENTS:
            raise LineageError("invalid_intent", f"unsupported intervention intent: {intent}")

        with self._lock:
            doc = self._read()
            parent = self._branch_for_run(doc, run_id)
            if parent is None:
                parent = {
                    "branch_id": f"branch-{uuid.uuid4().hex[:16]}",
                    "parent_id": None,
                    "run_id": run_id,
                    "label": f"run {run_id}",
                    "created_at": _now(),
                    "status": "active",
                    "supersedes": None,
                }
                doc["branches"].append(parent)
                for stage in ("intake", "plan", "gather", "evidence"):
                    doc["nodes"].append(_node(parent["branch_id"], stage, run_id, parent_id=None))

            intervention_id = f"iv-{uuid.uuid4().hex[:16]}"
            now = _now()
            parent_branch_id = str(parent["branch_id"])
            invalidated: list[str] = []
            preserved: list[str] = []
            child_branch: dict[str, Any] | None = None
            explanation_parts: list[str] = []

            if intent == "cancel_subtree":
                for node in doc["nodes"]:
                    if node.get("branch_id") == parent_branch_id and node.get("status") == "valid":
                        node["status"] = "invalidated"
                        node["invalidated_by"] = intervention_id
                        invalidated.append(str(node["stage"]))
                parent["status"] = "cancelled"
                explanation_parts.append(
                    f"Cancelled subtree on branch {parent_branch_id}. "
                    f"Invalidated stages: {', '.join(sorted(set(invalidated))) or 'none'}."
                )
            elif intent == "spawn_branch":
                child_branch = self._spawn_child(
                    doc,
                    parent=parent,
                    intervention_id=intervention_id,
                    intent=intent,
                    note=note,
                    payload=payload or {},
                    now=now,
                )
                preserved = [str(n["stage"]) for n in doc["nodes"] if n.get("branch_id") == parent_branch_id and n.get("status") == "valid"]
                explanation_parts.append(
                    f"Spawned branch {child_branch['branch_id']} from {parent_branch_id} without invalidating parent artifacts."
                )
            elif intent == "answer_clarification":
                preserved = stages_preserved_by("answer_clarification")
                explanation_parts.append("Recorded clarification; no artifacts were invalidated.")
            elif intent == "request_experiment":
                preserved = [str(n["stage"]) for n in doc["nodes"] if n.get("branch_id") == parent_branch_id and n.get("status") == "valid"]
                explanation_parts.append(
                    "Recorded an experiment request. Prior evidence stays valid; execution still requires grants/budget."
                )
            elif intent == "raise_budget":
                preserved = stages_preserved_by("raise_budget")
                explanation_parts.append("Raised session experiment budget; upstream lineage preserved.")
            else:
                doomed = set(stages_invalidated_by(intent))
                for node in doc["nodes"]:
                    if node.get("branch_id") != parent_branch_id:
                        continue
                    stage = node.get("stage")
                    if stage in doomed and node.get("status") == "valid":
                        node["status"] = "invalidated"
                        node["invalidated_by"] = intervention_id
                        invalidated.append(str(stage))
                    elif node.get("status") == "valid":
                        preserved.append(str(stage))
                child_branch = self._spawn_child(
                    doc,
                    parent=parent,
                    intervention_id=intervention_id,
                    intent=intent,
                    note=note,
                    payload=payload or {},
                    now=now,
                    copy_valid_upstream=True,
                )
                parent["supersedes"] = None
                if child_branch is not None:
                    child_branch["supersedes"] = parent_branch_id
                explanation_parts.append(
                    f"Applied {intent}: preserved upstream {sorted(set(preserved)) or ['(none)']}; "
                    f"invalidated dependent {sorted(set(invalidated)) or ['(none)']}; "
                    f"continuing on branch {child_branch['branch_id']}."
                )
                if note:
                    explanation_parts.append(f"Operator note: {note.strip()[:500]}")
                if intent == "revise_hypothesis" and (payload or {}).get("hypothesis"):
                    explanation_parts.append(
                        f"Revised hypothesis text recorded for the new branch: {str(payload['hypothesis'])[:300]}"
                    )

            record = {
                "intervention_id": intervention_id,
                "intent": intent,
                "run_id": run_id,
                "conversation_id": conversation_id,
                "parent_branch_id": parent_branch_id,
                "branch_id": None if child_branch is None else child_branch["branch_id"],
                "note": (note or "").strip()[:2000] or None,
                "payload": dict(payload or {}),
                "invalidated_stages": sorted(set(invalidated)),
                "preserved_stages": sorted(set(preserved)),
                "explanation": " ".join(explanation_parts),
                "created_at": now,
                "kind": "intervention_applied",
            }
            doc["interventions"].append(record)
            doc["updated_at"] = now
            self._write(doc)
            return {
                "intervention": record,
                "parent_branch": dict(parent),
                "branch": None if child_branch is None else dict(child_branch),
                "lineage": {
                    "branches": list(doc["branches"]),
                    "nodes": list(doc["nodes"]),
                    "interventions": list(doc["interventions"]),
                },
            }

    def list_branches(self) -> list[dict[str, Any]]:
        doc = self.snapshot()
        rows = [dict(item) for item in doc.get("branches") or []]
        rows.sort(key=lambda item: str(item.get("created_at") or ""))
        return rows

    def list_interventions(self) -> list[dict[str, Any]]:
        doc = self.snapshot()
        rows = [dict(item) for item in doc.get("interventions") or []]
        rows.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return rows

    def _spawn_child(
        self,
        doc: dict[str, Any],
        *,
        parent: dict[str, Any],
        intervention_id: str,
        intent: str,
        note: str | None,
        payload: dict[str, Any],
        now: str,
        copy_valid_upstream: bool = False,
    ) -> dict[str, Any]:
        child_id = f"branch-{uuid.uuid4().hex[:16]}"
        parent_branch_id = str(parent["branch_id"])
        child = {
            "branch_id": child_id,
            "parent_id": parent_branch_id,
            "run_id": parent.get("run_id"),
            "label": (note or intent).strip()[:200] or intent,
            "created_at": now,
            "status": "active",
            "supersedes": parent_branch_id if copy_valid_upstream else None,
            "spawned_by": intervention_id,
            "intent": intent,
            "payload": dict(payload),
        }
        doc["branches"].append(child)
        if copy_valid_upstream:
            for node in list(doc["nodes"]):
                if node.get("branch_id") != parent_branch_id:
                    continue
                if node.get("status") != "valid":
                    continue
                doc["nodes"].append(
                    {
                        "node_id": f"node-{uuid.uuid4().hex[:16]}",
                        "branch_id": child_id,
                        "parent_id": node.get("node_id"),
                        "stage": node.get("stage"),
                        "run_id": node.get("run_id"),
                        "status": "valid",
                        "supersedes": node.get("node_id"),
                        "invalidated_by": None,
                        "artifact_ref": node.get("artifact_ref"),
                        "created_at": now,
                        "summary": f"reused {node.get('stage')} from parent",
                    }
                )
        return child

    def _branch_for_run(self, doc: dict[str, Any], run_id: str) -> dict[str, Any] | None:
        matches = [b for b in doc.get("branches") or [] if b.get("run_id") == run_id and b.get("status") == "active"]
        if not matches:
            matches = [b for b in doc.get("branches") or [] if b.get("run_id") == run_id]
        if not matches:
            return None
        matches.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
        return matches[0]

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise LineageError("corrupt_lineage", "lineage could not be read") from exc
        if not isinstance(data, dict) or data.get("kind") != "project_lineage":
            raise LineageError("corrupt_lineage", "lineage payload is invalid")
        data.setdefault("branches", [])
        data.setdefault("nodes", [])
        data.setdefault("interventions", [])
        return data

    def _write(self, body: dict[str, Any]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(self.path)


def _empty_doc() -> dict[str, Any]:
    return {
        "kind": "project_lineage",
        "schema_version": 1,
        "created_at": _now(),
        "updated_at": _now(),
        "branches": [],
        "nodes": [],
        "interventions": [],
    }


def _node(branch_id: str, stage: str, run_id: str, *, parent_id: str | None) -> dict[str, Any]:
    return {
        "node_id": f"node-{uuid.uuid4().hex[:16]}",
        "branch_id": branch_id,
        "parent_id": parent_id,
        "stage": stage,
        "run_id": run_id,
        "status": "valid",
        "supersedes": None,
        "invalidated_by": None,
        "artifact_ref": None,
        "created_at": _now(),
        "summary": f"{stage} for {run_id}",
    }


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
