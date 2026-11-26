"""ExperimentSession: stepped LabPlan runner with LiveFrames and human gates.

Owns the loop: queued → running → observing → completed|failed|paused|abandoned.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agents.lab_coverage import default_view_kind, honesty_for_domain
from agents.lab_plan_compiler import LabCompileError, compile_lab_plan
from contracts.lab_plan import LabPlan, LabPlanError, default_lab_plan, validate_lab_plan
from contracts.live_frame import make_heartbeat_frame, make_live_frame
from runtime.execution_grant import ExecutionGrant, resolve_active_grant

_SESSION_DIR = Path(".arc") / "lab_sessions"
_PLAN_DIR = Path(".arc") / "lab_plans"
_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_SESSION_ID = re.compile(r"^sess-[a-z0-9]{8,32}$")

SESSION_STATUSES = frozenset(
    {"queued", "running", "paused", "awaiting_human", "completed", "failed", "abandoned"}
)
STEP_STATUSES = frozenset(
    {
        "queued",
        "running",
        "running_async",
        "observing",
        "completed",
        "failed",
        "paused",
        "skipped",
        "abandoned",
        "approved",
    }
)


class ExperimentSessionError(ValueError):
    """Session document missing, malformed, or illegal transition."""


def session_directory(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / _SESSION_DIR


def plan_directory(workspace_root: Path | str) -> Path:
    return Path(workspace_root) / _PLAN_DIR


def save_lab_plan(workspace_root: Path | str, plan: LabPlan | dict[str, Any]) -> Path:
    validated = plan if isinstance(plan, LabPlan) else validate_lab_plan(plan)
    root = Path(workspace_root)
    directory = plan_directory(root)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{validated.plan_id}.json"
    temporary = target.with_suffix(".tmp")
    payload = json.dumps(validated.record(), separators=(",", ":"), sort_keys=True).encode("utf-8")
    temporary.write_bytes(payload)
    temporary.replace(target)
    return target


def load_lab_plan(workspace_root: Path | str, plan_id: str) -> LabPlan | None:
    target = plan_directory(workspace_root) / f"{plan_id}.json"
    if not target.is_file() or target.is_symlink():
        return None
    try:
        body = json.loads(target.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise ExperimentSessionError("lab plan unreadable") from None
    return validate_lab_plan(body)


class ExperimentSession:
    """In-memory + disk-backed session for one funded LabPlan run."""

    def __init__(self, record: dict[str, Any]) -> None:
        self._record = record

    @property
    def session_id(self) -> str:
        return str(self._record["session_id"])

    @property
    def run_id(self) -> str:
        return str(self._record["run_id"])

    @property
    def status(self) -> str:
        return str(self._record.get("status") or "queued")

    def as_dict(self) -> dict[str, Any]:
        return dict(self._record)

    @classmethod
    def create(
        cls,
        *,
        workspace_root: Path | str,
        run_id: str,
        grant: ExecutionGrant,
        plan: LabPlan | dict[str, Any] | None = None,
        require_step_approval: bool = False,
        auto_redesign: bool = False,
        allow_adaptive_revise: bool = False,
        allow_l3: bool = False,
        shadow_mode: bool = False,
        question: str | None = None,
        invent_and_run_enabled: bool | None = None,
        preferred_sandbox_worker: str = "fake",
    ) -> ExperimentSession:
        if _RUN_ID.fullmatch(run_id) is None:
            raise ExperimentSessionError("run_id is invalid")
        if not grant.is_active():
            raise ExperimentSessionError("grant is inactive")

        if invent_and_run_enabled is None:
            try:
                from contracts.feature_flags import load_flags_sidecar

                invent_flag = bool(load_flags_sidecar(workspace_root).invent_and_run_enabled)
            except Exception:  # noqa: BLE001 — fail closed to invent off
                invent_flag = False
        else:
            invent_flag = bool(invent_and_run_enabled)
        worker = preferred_sandbox_worker if preferred_sandbox_worker in {"fake", "docker"} else "fake"

        if plan is None:
            plan = default_lab_plan(
                plan_id=f"plan-{uuid.uuid4().hex[:12]}",
                hypothesis=question or "Grant-funded multi-domain lab session",
                domains=list(grant.domains),
            )
        elif not isinstance(plan, LabPlan):
            plan = validate_lab_plan(plan)

        save_lab_plan(workspace_root, plan)
        try:
            compiled = compile_lab_plan(
                plan,
                granted_domains=set(grant.domains),
                execution_classes=set(grant.execution_classes),
                allow_l3=allow_l3,
            )
        except LabCompileError as exc:
            raise ExperimentSessionError(str(exc)) from exc

        session_id = f"sess-{uuid.uuid4().hex[:16]}"
        now = datetime.now(timezone.utc).isoformat()
        steps = []
        for item in compiled.get("steps") or []:
            steps.append(
                {
                    **item,
                    "runtime_status": "queued",
                    "result": None,
                    "live_frames": [],
                    "budget_charged": 0,
                }
            )
        record = {
            "schema_version": 1,
            "kind": "experiment_session",
            "session_id": session_id,
            "run_id": run_id,
            "plan_id": plan.plan_id,
            "status": "queued",
            "cursor": 0,
            "require_step_approval": bool(require_step_approval),
            "auto_redesign": bool(auto_redesign),
            "allow_adaptive_revise": bool(allow_adaptive_revise),
            "allow_l3": bool(allow_l3),
            "shadow_mode": bool(shadow_mode),
            "invent_and_run_enabled": invent_flag,
            "preferred_sandbox_worker": worker,
            "adaptive_revises": 0,
            "max_adaptive_revises": int((compiled.get("budget_caps") or {}).get("max_adaptive_revises") or 0),
            "budget_remaining": int(grant.experiment_budget),
            "budget_initial": int(grant.experiment_budget),
            "grant": grant.as_dict(),
            "compiled": compiled,
            "steps": steps,
            "events": [{"event": "lab_plan_ready", "ts": now, "plan_id": plan.plan_id}],
            "live_frames": [],
            "created_at": now,
            "updated_at": now,
            "discovery_claim": False,
            "async_jobs": [],
            "honesty": [
                "Session runs one step at a time under ExecutionGrant.",
                "LiveFrames stream status/reasoning/domain views; not discovery claims.",
                "Invented steps enqueue sandbox jobs after approve; no host exec.",
                "Sandbox execution ≠ scientific discovery.",
            ],
        }
        session = cls(record)
        session.save(workspace_root)
        return session

    @classmethod
    def load(cls, workspace_root: Path | str, session_id: str) -> ExperimentSession | None:
        if _SESSION_ID.fullmatch(session_id) is None:
            raise ExperimentSessionError("session_id is invalid")
        target = session_directory(workspace_root) / f"{session_id}.json"
        if not target.is_file() or target.is_symlink():
            return None
        try:
            body = json.loads(target.read_bytes().decode("utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            raise ExperimentSessionError("session unreadable") from None
        if not isinstance(body, dict):
            raise ExperimentSessionError("session malformed")
        return cls(body)

    @classmethod
    def load_for_run(cls, workspace_root: Path | str, run_id: str) -> ExperimentSession | None:
        directory = session_directory(workspace_root)
        if not directory.is_dir():
            return None
        latest: ExperimentSession | None = None
        latest_ts = ""
        for path in directory.glob("sess-*.json"):
            try:
                body = json.loads(path.read_bytes().decode("utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(body, dict) or body.get("run_id") != run_id:
                continue
            stamp = str(body.get("updated_at") or body.get("created_at") or "")
            if stamp >= latest_ts:
                latest_ts = stamp
                latest = cls(body)
        return latest

    def save(self, workspace_root: Path | str) -> Path:
        root = Path(workspace_root)
        directory = session_directory(root)
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / f"{self.session_id}.json"
        temporary = target.with_suffix(".tmp")
        self._record["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary.write_bytes(
            json.dumps(self._record, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        temporary.replace(target)
        return target

    def _emit(self, event: str, **payload: Any) -> dict[str, Any]:
        item = {"event": event, "ts": datetime.now(timezone.utc).isoformat(), **payload}
        self._record.setdefault("events", []).append(item)
        return item

    def _frame(
        self,
        *,
        step_id: str,
        domain: str,
        view_kind: str,
        honesty_badge: str,
        payload: dict[str, Any],
        progress_pct: float,
        event: str,
        partial: bool = False,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        if event == "job_heartbeat" and job_id:
            frame = make_heartbeat_frame(
                session_id=self.session_id,
                step_id=step_id,
                domain=domain,
                job_id=job_id,
                honesty_badge=honesty_badge,  # type: ignore[arg-type]
                progress_pct=progress_pct,
                payload=payload,
                view_kind=view_kind,  # type: ignore[arg-type]
            ).record()
        else:
            frame = make_live_frame(
                session_id=self.session_id,
                step_id=step_id,
                domain=domain,
                view_kind=view_kind,  # type: ignore[arg-type]
                honesty_badge=honesty_badge,  # type: ignore[arg-type]
                payload=payload,
                progress_pct=progress_pct,
                partial=partial,
                event=event,
                job_id=job_id,
            ).record()
        self._record.setdefault("live_frames", []).append(frame)
        return frame

    def pause(self) -> dict[str, Any]:
        if self.status in {"completed", "failed", "abandoned"}:
            raise ExperimentSessionError(f"cannot pause from {self.status}")
        self._record["status"] = "paused"
        self._emit("session_stopped", reason="paused")
        return self.as_dict()

    def resume(self) -> dict[str, Any]:
        if self.status not in {"paused", "awaiting_human", "queued"}:
            raise ExperimentSessionError(f"cannot resume from {self.status}")
        self._record["status"] = "running"
        self._emit("session_resumed")
        return self.as_dict()

    def abandon(self) -> dict[str, Any]:
        self._record["status"] = "abandoned"
        self._emit("session_stopped", reason="abandoned")
        return self.as_dict()

    def apply_tweak(
        self,
        intent: str,
        payload: dict[str, Any] | None = None,
        *,
        workspace_root: Path | str | None = None,
    ) -> dict[str, Any]:
        """Live intervention against remaining plan steps."""
        body = payload or {}
        cursor = int(self._record.get("cursor") or 0)
        steps: list[dict[str, Any]] = list(self._record.get("steps") or [])

        if intent == "skip_step":
            target_id = body.get("step_id")
            index = self._index_for(steps, target_id, default=cursor)
            if index is None or index < cursor:
                raise ExperimentSessionError("skip_step target unavailable")
            if steps[index].get("runtime_status") in {"completed", "failed"}:
                raise ExperimentSessionError("cannot skip a finished step")
            job_id = steps[index].get("job_id")
            if isinstance(job_id, str) and job_id:
                # Cancel is applied by callers that pass workspace_root via kill helper.
                steps[index]["cancel_job_id"] = job_id
            steps[index]["runtime_status"] = "skipped"
            steps[index]["result"] = {
                "status": "skipped",
                "honesty_badge": "human_gate",
                "view_kind": "status",
                "job_id": job_id,
            }
            # Advance past the skipped step so approve/run never re-open it.
            if index == cursor:
                self._record["cursor"] = cursor + 1
            self._emit("tweaked", intent=intent, step_id=steps[index]["step_id"], job_id=job_id)
        elif intent == "replace_step":
            target_id = body.get("step_id")
            replacement = body.get("step")
            if not isinstance(replacement, dict):
                raise ExperimentSessionError("replace_step requires step object")
            index = self._index_for(steps, target_id, default=cursor)
            if index is None or index < cursor:
                raise ExperimentSessionError("replace_step target unavailable")
            replacement = {
                **replacement,
                "runtime_status": "queued",
                "result": None,
                "live_frames": [],
                "budget_charged": 0,
            }
            steps[index] = replacement
            self._emit("tweaked", intent=intent, step_id=replacement.get("step_id"))
        elif intent == "insert_step":
            insertion = body.get("step")
            if not isinstance(insertion, dict):
                raise ExperimentSessionError("insert_step requires step object")
            at = int(body.get("at", cursor))
            at = max(cursor, min(at, len(steps)))
            insertion = {
                **insertion,
                "runtime_status": "queued",
                "result": None,
                "live_frames": [],
                "budget_charged": 0,
            }
            steps.insert(at, insertion)
            self._emit("tweaked", intent=intent, step_id=insertion.get("step_id"), at=at)
        elif intent == "change_parameter":
            # Live param patch on next / named step inputs.
            target_id = body.get("step_id")
            index = self._index_for(steps, target_id, default=cursor)
            if index is None:
                raise ExperimentSessionError("change_parameter target unavailable")
            parameter = body.get("parameter")
            if not isinstance(parameter, str) or not parameter:
                raise ExperimentSessionError("change_parameter requires parameter")
            inputs = dict(steps[index].get("inputs") or {})
            inputs[parameter] = body.get("value")
            steps[index]["inputs"] = inputs
            self._emit(
                "tweaked",
                intent=intent,
                step_id=steps[index]["step_id"],
                parameter=parameter,
            )
        elif intent == "reroute_to_registered_op":
            target_id = body.get("step_id")
            index = self._index_for(steps, target_id, default=cursor)
            if index is None or index < cursor:
                raise ExperimentSessionError("reroute target unavailable")
            operation = body.get("operation")
            if not isinstance(operation, str) or not operation:
                raise ExperimentSessionError("reroute requires operation")
            steps[index]["kind"] = "registered_op"
            steps[index]["executor"] = "registered_computation"
            steps[index]["operation"] = operation
            steps[index]["l3_gated"] = False
            self._emit("tweaked", intent=intent, step_id=steps[index]["step_id"], operation=operation)
        elif intent == "downgrade_to_l1":
            target_id = body.get("step_id")
            index = self._index_for(steps, target_id, default=cursor)
            if index is None or index < cursor:
                raise ExperimentSessionError("downgrade target unavailable")
            steps[index]["kind"] = "registered_op"
            steps[index]["executor"] = "registered_computation"
            steps[index]["l3_gated"] = False
            steps[index]["honesty_badge"] = "registered_formula"
            self._emit("tweaked", intent=intent, step_id=steps[index]["step_id"])
        elif intent == "raise_budget":
            amount = int(body.get("amount") or 0)
            if amount < 1:
                raise ExperimentSessionError("raise_budget requires positive amount")
            self._record["budget_remaining"] = int(self._record.get("budget_remaining") or 0) + amount
            self._emit("tweaked", intent=intent, amount=amount)
        elif intent == "revise_tail":
            if workspace_root is None:
                raise ExperimentSessionError("revise_tail requires workspace_root")
            self._revise_tail_steps(steps, cursor, workspace_root=workspace_root, prompt=str(body.get("prompt") or ""))
            self._emit("tweaked", intent=intent, remaining=len(steps) - cursor)
        else:
            raise ExperimentSessionError(f"unsupported session tweak: {intent}")

        self._record["steps"] = steps
        return self.as_dict()

    @staticmethod
    def _index_for(steps: list[dict[str, Any]], step_id: Any, *, default: int) -> int | None:
        if isinstance(step_id, str) and step_id:
            for index, step in enumerate(steps):
                if step.get("step_id") == step_id:
                    return index
            return None
        if 0 <= default < len(steps):
            return default
        return None

    def run(
        self,
        *,
        workspace_root: Path | str,
        question: Any = None,
        authorizer: Any = None,
        journal: Any = None,
        explicit: Any = None,
        store: Any = None,
        max_steps: int | None = None,
        events: Any = None,
        budget: Any = None,
    ) -> dict[str, Any]:
        """Advance the session step-by-step until pause, gate, budget, or done."""
        if self.status in {"completed", "failed", "abandoned"}:
            return self.as_dict()

        self._budget = budget
        grant = resolve_active_grant(
            workspace_root,
            self.run_id,
            embedded=self._record.get("grant"),
        )
        if grant is None:
            self._record["status"] = "failed"
            self._emit("step_failed", reason="grant_missing_or_inactive")
            self.save(workspace_root)
            return self.as_dict()

        self._record["status"] = "running"
        steps: list[dict[str, Any]] = list(self._record.get("steps") or [])
        cursor = int(self._record.get("cursor") or 0)
        executed = 0
        limit = max_steps if max_steps is not None else len(steps)

        while cursor < len(steps) and executed < limit:
            step = steps[cursor]
            if step.get("runtime_status") == "skipped":
                cursor += 1
                self._record["cursor"] = cursor
                continue

            invented_async = _is_invented_async_step(step)
            # Invented steps may still pause for HITL or reach enqueue so a
            # zero budget records honesty_badge=policy_refused (not a silent stop).
            budget_left = int(self._record.get("budget_remaining") or 0)
            if budget_left <= 0 and not (invented_async and not step.get("job_id")):
                self._emit("session_stopped", reason="budget_exhausted")
                break

            # Reconcile in-flight async invented jobs before starting new work.
            if step.get("runtime_status") == "running_async" and isinstance(step.get("job_id"), str):
                finished = self._reconcile_invented_job(
                    workspace_root=workspace_root,
                    step=step,
                    steps=steps,
                    cursor=cursor,
                )
                self._record["steps"] = steps
                if not finished:
                    self._record["status"] = "running"
                    self._record["cursor"] = cursor
                    self.save(workspace_root)
                    return self.as_dict()
                cursor = int(self._record.get("cursor") or 0)
                executed += 1
                continue

            # Catalog L3 compile-gated stubs still auto-complete (no invent async).
            # Invented steps require approve then enqueue a fake sandbox job.
            is_l3_compile_gated = (
                not invented_async
                and step.get("kind") == "l3_program"
                and (step.get("status") == "gated" or step.get("l3_gated"))
            )

            needs_gate = (
                invented_async
                or self._record.get("require_step_approval")
                or step.get("kind") == "human_checkpoint"
                or self._record.get("shadow_mode")
            ) and not is_l3_compile_gated

            if needs_gate:
                if step.get("runtime_status") not in {"approved", "running", "running_async"}:
                    step["runtime_status"] = "paused"
                    self._record["status"] = "awaiting_human"
                    self._emit(
                        "human_gate",
                        step_id=step.get("step_id"),
                        reason="invented_step_approval" if invented_async else "step_approval",
                    )
                    frame = self._frame(
                        step_id=str(step.get("step_id")),
                        domain=str(step.get("domain") or "general"),
                        view_kind="status",
                        honesty_badge="human_gate",
                        payload={
                            "phase": "awaiting_human",
                            "title": step.get("title"),
                            "invented_async": invented_async,
                        },
                        progress_pct=0.0,
                        event="human_gate",
                    )
                    step.setdefault("live_frames", []).append(frame)
                    break

            if step.get("runtime_status") == "skipped":
                cursor += 1
                self._record["cursor"] = cursor
                continue

            if invented_async:
                self._enqueue_invented_job(
                    workspace_root=workspace_root,
                    step=step,
                )
                self._record["steps"] = steps
                self._record["cursor"] = cursor
                self._record["status"] = "running"
                self.save(workspace_root)
                return self.as_dict()

            step["runtime_status"] = "running"
            self._emit("step_started", step_id=step.get("step_id"), domain=step.get("domain"))
            domain = str(step.get("domain") or "general")
            view = default_view_kind(domain)
            honesty = str(step.get("honesty_badge") or honesty_for_domain(domain, kind=str(step.get("kind"))))
            start_frame = self._frame(
                step_id=str(step.get("step_id")),
                domain=domain,
                view_kind=view if view in {"plot_2d", "scene_3d", "metrics"} else "status",
                honesty_badge=honesty,  # type: ignore[arg-type]
                payload={"phase": "started", "title": step.get("title"), "reasoning": f"Running {step.get('kind')}"},
                progress_pct=5.0,
                event="step_started",
                partial=True,
            )
            step.setdefault("live_frames", []).append(start_frame)
            # Reasoning pane always visible alongside domain view.
            reason_frame = self._frame(
                step_id=str(step.get("step_id")),
                domain=domain,
                view_kind="reasoning",
                honesty_badge=honesty,  # type: ignore[arg-type]
                payload={
                    "text": f"Why this step: {step.get('title') or step.get('step_id')} ({step.get('kind')})",
                    "hypothesis": (self._record.get("compiled") or {}).get("hypothesis"),
                },
                progress_pct=10.0,
                event="step_progress",
                partial=True,
            )
            step.setdefault("live_frames", []).append(reason_frame)
            status_frame = self._frame(
                step_id=str(step.get("step_id")),
                domain=domain,
                view_kind="status",
                honesty_badge=honesty,  # type: ignore[arg-type]
                payload={
                    "phase": "running",
                    "title": step.get("title"),
                    "kind": step.get("kind"),
                    "executor": step.get("executor"),
                },
                progress_pct=15.0,
                event="step_progress",
                partial=True,
            )
            step.setdefault("live_frames", []).append(status_frame)
            self._record_event(events, "experiment_progress", "started", step)

            try:
                result = _execute_bound_step(
                    step,
                    question=question,
                    run_id=self.run_id,
                    workspace_root=workspace_root,
                    authorizer=authorizer,
                    journal=journal,
                    explicit=explicit,
                    store=store,
                    approved_by=str((self._record.get("grant") or {}).get("approved_by") or "operator.local"),
                    allow_l3=bool(self._record.get("allow_l3")),
                    budget_remaining=int(self._record.get("budget_remaining") or 0),
                )
            except Exception as exc:  # noqa: BLE001 — surface as step failure
                step["runtime_status"] = "failed"
                step["result"] = {"status": "failed", "reason": type(exc).__name__}
                self._emit("step_failed", step_id=step.get("step_id"), reason=type(exc).__name__)
                self._frame(
                    step_id=str(step.get("step_id")),
                    domain=domain,
                    view_kind="status",
                    honesty_badge="refused",
                    payload={"phase": "failed", "reason": type(exc).__name__},
                    progress_pct=100.0,
                    event="step_failed",
                )
                self._record["status"] = "failed"
                self._record["cursor"] = cursor
                self._record["steps"] = steps
                self.save(workspace_root)
                return self.as_dict()

            step["result"] = result
            ok = result.get("status") in {"executed", "stored", "completed", "awaiting_human"}
            if result.get("status") == "awaiting_human":
                step["runtime_status"] = "paused"
                self._record["status"] = "awaiting_human"
                self._emit("human_gate", step_id=step.get("step_id"))
                break
            if not ok:
                step["runtime_status"] = "failed"
                self._emit("step_failed", step_id=step.get("step_id"), reason=result.get("reason"))
                self._record["status"] = "failed"
                break

            step["runtime_status"] = "completed"
            # Gated L3 stubs do not consume experiment budget.
            charged = 0 if result.get("l3_gated") else 1
            step["budget_charged"] = charged
            if charged:
                self._record["budget_remaining"] = int(self._record.get("budget_remaining") or 0) - charged
            out_frame = self._frame(
                step_id=str(step.get("step_id")),
                domain=domain,
                view_kind=str(result.get("view_kind") or view),
                honesty_badge=str(result.get("honesty_badge") or honesty),  # type: ignore[arg-type]
                payload=result.get("live_payload") or {"result": _public_result(result)},
                progress_pct=100.0,
                event="step_output",
            )
            step.setdefault("live_frames", []).append(out_frame)
            self._emit("step_output", step_id=step.get("step_id"), status=result.get("status"))
            self._record_event(events, "experiment_progress", "completed", step)
            cursor += 1
            self._record["cursor"] = cursor
            executed += 1

            # Bounded adaptive revise of remaining plan (may invent under same gates).
            if self._record.get("allow_adaptive_revise"):
                self._maybe_adaptive_revise(steps, cursor, workspace_root=workspace_root)

        self._record["steps"] = steps
        self._record["cursor"] = cursor
        if self.status == "running":
            if cursor >= len(steps):
                self._record["status"] = "completed"
                self._emit("session_stopped", reason="completed")
            elif int(self._record.get("budget_remaining") or 0) <= 0:
                self._record["status"] = "paused"
        self.save(workspace_root)
        return self.as_dict()

    def approve_current_step(self) -> dict[str, Any]:
        cursor = int(self._record.get("cursor") or 0)
        steps = list(self._record.get("steps") or [])
        while cursor < len(steps) and steps[cursor].get("runtime_status") == "skipped":
            cursor += 1
        if cursor >= len(steps):
            raise ExperimentSessionError("no current step")
        steps[cursor]["runtime_status"] = "approved"
        self._record["cursor"] = cursor
        self._record["steps"] = steps
        self._record["status"] = "running"
        self._emit("human_gate", step_id=steps[cursor].get("step_id"), decision="approved")
        return self.as_dict()

    def kill_sandbox_job(
        self,
        workspace_root: Path | str,
        job_id: str | None = None,
        *,
        reason: str = "operator_kill",
    ) -> dict[str, Any]:
        """Cancel a sandbox job and mark the owning step failed/skipped-safe."""
        from execution.sandbox_jobs import SandboxJobStoreError, cancel_sandbox_job

        steps = list(self._record.get("steps") or [])
        target = job_id
        if not target:
            for step in steps:
                if step.get("runtime_status") == "running_async" and isinstance(step.get("job_id"), str):
                    target = str(step["job_id"])
                    break
        if not isinstance(target, str) or not target:
            raise ExperimentSessionError("no sandbox job to kill")
        try:
            from execution.sandbox_jobs import load_sandbox_job

            existing = load_sandbox_job(workspace_root, target)
            if existing and str(existing.get("worker") or "") == "docker":
                from execution.sandbox_docker_worker import kill_docker_sandbox_job

                record = kill_docker_sandbox_job(workspace_root, target, reason=reason)
            else:
                record = cancel_sandbox_job(workspace_root, target, reason=reason)
        except SandboxJobStoreError as exc:
            raise ExperimentSessionError(str(exc)) from exc
        for step in steps:
            if step.get("job_id") == target and step.get("runtime_status") == "running_async":
                step["runtime_status"] = "failed"
                step["result"] = {
                    "status": "killed",
                    "honesty_badge": "generated_sandbox_proposed",
                    "view_kind": "log",
                    "job_id": target,
                    "live_payload": {
                        "phase": "job_killed",
                        "job_id": target,
                        "reason": reason,
                        "note": "Sandbox job killed; no host exec.",
                    },
                }
                self._frame(
                    step_id=str(step.get("step_id")),
                    domain=str(step.get("domain") or "general"),
                    view_kind="status",
                    honesty_badge="generated_sandbox_proposed",
                    payload={"phase": "job_killed", "job_id": target, "reason": reason},
                    progress_pct=float((record.get("status") or {}).get("progress_pct") or 0.0),
                    event="job_killed",
                    job_id=target,
                )
                self._emit("job_killed", step_id=step.get("step_id"), job_id=target, reason=reason)
        self._record["steps"] = steps
        self._record["status"] = "paused"
        self.save(workspace_root)
        return {"session": self.as_dict(), "job": record}

    def reconcile_sandbox_jobs(
        self,
        workspace_root: Path | str,
        *,
        drain: bool = False,
    ) -> dict[str, Any]:
        """Tick fake workers for running_async steps. Non-blocking unless drain=True."""
        steps = list(self._record.get("steps") or [])
        cursor = int(self._record.get("cursor") or 0)
        if cursor < len(steps) and steps[cursor].get("runtime_status") == "running_async":
            finished = self._reconcile_invented_job(
                workspace_root=workspace_root,
                step=steps[cursor],
                steps=steps,
                cursor=cursor,
                drain=drain,
            )
            self._record["steps"] = steps
            if finished and self.status == "running":
                # Allow caller to continue the session after job completion.
                pass
            self.save(workspace_root)
        return self.as_dict()

    def list_sandbox_jobs(self, workspace_root: Path | str) -> list[dict[str, Any]]:
        from execution.sandbox_jobs import list_sandbox_jobs

        return list_sandbox_jobs(workspace_root, run_id=self.run_id, session_id=self.session_id)

    def cancel_pending_skip_jobs(self, workspace_root: Path | str) -> None:
        """Cancel jobs marked by skip_step (cancel_job_id)."""
        from execution.sandbox_jobs import SandboxJobStoreError, cancel_sandbox_job

        steps = list(self._record.get("steps") or [])
        changed = False
        for step in steps:
            job_id = step.pop("cancel_job_id", None)
            if isinstance(job_id, str) and job_id:
                try:
                    cancel_sandbox_job(workspace_root, job_id, reason="skipped")
                except SandboxJobStoreError:
                    pass
                changed = True
                self._emit("job_cancelled", step_id=step.get("step_id"), job_id=job_id, reason="skipped")
        if changed:
            self._record["steps"] = steps

    def _enqueue_invented_job(self, *, workspace_root: Path | str, step: dict[str, Any]) -> None:
        from execution.invent_policy import InventPolicyError, admit_invented_step
        from execution.sandbox_jobs import create_sandbox_job

        grant = self._record.get("grant") if isinstance(self._record.get("grant"), dict) else {}
        invent_enabled = bool(self._record.get("invent_and_run_enabled"))
        artifact = _artifact_for_invented_step(step)
        files = {}
        generated = (step.get("inputs") or {}).get("generated_code")
        if isinstance(generated, str) and generated.strip():
            files[str((step.get("inputs") or {}).get("entrypoint") or "main.py")] = generated

        try:
            admission = admit_invented_step(
                grant=grant,
                step=step,
                invent_and_run_enabled=invent_enabled,
                artifact_files=files,
                artifact_language=str((step.get("inputs") or {}).get("language") or artifact.get("language") or "python"),
            )
        except InventPolicyError as exc:
            step["runtime_status"] = "failed"
            step["result"] = {
                "status": "refused",
                "reason": exc.code,
                "honesty_badge": "policy_refused",
                "view_kind": "status",
                "live_payload": {
                    "phase": "policy_refused",
                    "code": exc.code,
                    "message": str(exc),
                    "discovery_claim": False,
                },
                "discovery_claim": False,
            }
            self._frame(
                step_id=str(step.get("step_id")),
                domain=str(step.get("domain") or "general"),
                view_kind="status",
                honesty_badge="policy_refused",
                payload={"phase": "policy_refused", "code": exc.code, "message": str(exc)},
                progress_pct=100.0,
                event="step_failed",
            )
            self._record["status"] = "failed"
            self._emit("policy_refused", step_id=step.get("step_id"), code=exc.code)
            return

        budget = getattr(self, "_budget", None)
        if budget is not None:
            try:
                reservation = budget.admit_capability_call("sandbox_invent_job", "computation", stage="lab_session")
                reservation.settle()
            except Exception as exc:  # noqa: BLE001 — budget refusal becomes policy_refused
                step["runtime_status"] = "failed"
                step["result"] = {
                    "status": "refused",
                    "reason": "budget_refused",
                    "honesty_badge": "policy_refused",
                    "view_kind": "status",
                    "live_payload": {"phase": "budget_refused", "message": str(exc), "discovery_claim": False},
                    "discovery_claim": False,
                }
                self._frame(
                    step_id=str(step.get("step_id")),
                    domain=str(step.get("domain") or "general"),
                    view_kind="status",
                    honesty_badge="policy_refused",
                    payload={"phase": "budget_refused", "message": str(exc)},
                    progress_pct=100.0,
                    event="step_failed",
                )
                self._record["status"] = "failed"
                self._emit("budget_refused", step_id=step.get("step_id"))
                return
        elif int(self._record.get("budget_remaining") or 0) <= 0:
            step["runtime_status"] = "failed"
            step["result"] = {
                "status": "refused",
                "reason": "budget_exhausted",
                "honesty_badge": "policy_refused",
                "view_kind": "status",
                "discovery_claim": False,
            }
            self._record["status"] = "failed"
            self._emit("budget_refused", step_id=step.get("step_id"), reason="budget_exhausted")
            return

        preferred = str(self._record.get("preferred_sandbox_worker") or "fake")
        job = create_sandbox_job(
            workspace_root,
            run_id=self.run_id,
            step_id=str(step.get("step_id")),
            artifact=artifact,
            max_wall_s=int(grant.get("max_wall_s") or step.get("max_seconds") or 60),
            max_cpus=float(grant.get("max_cpus") or 1.0),
            max_memory_mb=int(grant.get("max_memory_mb") or 512),
            max_egress=str(grant.get("max_egress") or "none"),
            max_spend_usd=float(grant.get("max_spend_usd") or 0.0),
            session_id=self.session_id,
            outcome_hint=str((step.get("inputs") or {}).get("outcome_hint") or "succeed"),
        )
        job["worker"] = preferred
        job["admission"] = admission
        # Materialize only admitted file blobs for Docker; never host-exec here.
        if files:
            job["artifact_files"] = {str(name)[:128]: str(body)[:64_000] for name, body in files.items()}
        from execution.sandbox_jobs import save_sandbox_job

        save_sandbox_job(workspace_root, job)
        job_id = str(job["job_id"])
        step["job_id"] = job_id
        step["sandbox_worker"] = preferred
        step["runtime_status"] = "running_async"
        step["budget_charged"] = 1
        self._record["budget_remaining"] = max(0, int(self._record.get("budget_remaining") or 0) - 1)
        step["result"] = {
            "status": "running_async",
            "honesty_badge": "generated_sandbox_proposed",
            "view_kind": "status",
            "job_id": job_id,
            "live_payload": {
                "phase": "job_queued",
                "job_id": job_id,
                "worker": preferred,
                "admission": admission,
                "note": "Sandbox job enqueued after policy admission; no host exec.",
                "discovery_claim": False,
            },
        }
        jobs = list(self._record.get("async_jobs") or [])
        jobs.append(job_id)
        self._record["async_jobs"] = jobs
        frame = self._frame(
            step_id=str(step.get("step_id")),
            domain=str(step.get("domain") or "general"),
            view_kind="status",
            honesty_badge="generated_sandbox_proposed",
            payload={"phase": "job_queued", "job_id": job_id, "worker": preferred},
            progress_pct=0.0,
            event="job_heartbeat",
            job_id=job_id,
        )
        step.setdefault("live_frames", []).append(frame)
        self._emit("job_enqueued", step_id=step.get("step_id"), job_id=job_id, worker=preferred)

    def _reconcile_invented_job(
        self,
        *,
        workspace_root: Path | str,
        step: dict[str, Any],
        steps: list[dict[str, Any]],
        cursor: int,
        drain: bool = False,
    ) -> bool:
        """Return True when the async step finished and cursor advanced."""
        from execution.sandbox_fake_worker import run_fake_sandbox_job_to_terminal, tick_fake_sandbox_job
        from execution.sandbox_jobs import job_is_terminal, load_sandbox_job

        job_id = str(step.get("job_id") or "")
        if not job_id:
            return False
        job_record = load_sandbox_job(workspace_root, job_id) or {}
        worker = str(step.get("sandbox_worker") or job_record.get("worker") or "fake")
        if worker == "docker":
            from execution.sandbox_docker_worker import (
                docker_available,
                run_docker_sandbox_job_to_terminal,
                tick_docker_sandbox_job,
            )

            if not docker_available():
                from execution.sandbox_jobs import set_sandbox_job_status

                record = set_sandbox_job_status(
                    workspace_root,
                    job_id,
                    status="failed",
                    progress_pct=100.0,
                    message="sandbox_unavailable: docker daemon not available (fail closed; no host fallback)",
                )
            elif drain:
                record = run_docker_sandbox_job_to_terminal(workspace_root, job_id)
            else:
                record = tick_docker_sandbox_job(workspace_root, job_id)
        elif drain:
            record = run_fake_sandbox_job_to_terminal(workspace_root, job_id)
        else:
            record = tick_fake_sandbox_job(workspace_root, job_id)
        status = record.get("status") if isinstance(record.get("status"), dict) else {}
        progress = float(status.get("progress_pct") or 0.0)
        phase = str(status.get("status") or "running")
        heartbeat = self._frame(
            step_id=str(step.get("step_id")),
            domain=str(step.get("domain") or "general"),
            view_kind="status",
            honesty_badge="generated_sandbox_proposed",
            payload={
                "phase": phase,
                "job_id": job_id,
                "message": status.get("message"),
                "worker": worker,
                "host_exec": False,
            },
            progress_pct=progress,
            event="job_heartbeat",
            job_id=job_id,
        )
        step.setdefault("live_frames", []).append(heartbeat)
        if not job_is_terminal(record):
            self._record["status"] = "running"
            return False

        terminal = str(status.get("status") or "")
        ok = terminal == "succeeded"
        step["runtime_status"] = "completed" if ok else "failed"
        step["result"] = {
            "status": "completed" if ok else "failed",
            "honesty_badge": "generated_sandbox_run" if ok else "generated_sandbox_proposed",
            "view_kind": "log",
            "job_id": job_id,
            "l3_gated": True,
            "invented_gated": True,
            "live_payload": {
                "phase": "job_" + terminal,
                "job_id": job_id,
                "message": status.get("message"),
                "note": "Sandbox job finished; not host exec; sandbox execution ≠ discovery.",
                "worker": worker,
                "discovery_claim": False,
            },
            "discovery_claim": False,
        }
        out = self._frame(
            step_id=str(step.get("step_id")),
            domain=str(step.get("domain") or "general"),
            view_kind="log",
            honesty_badge=str(step["result"]["honesty_badge"]),
            payload=step["result"]["live_payload"],
            progress_pct=100.0,
            event="step_output",
            job_id=job_id,
        )
        step.setdefault("live_frames", []).append(out)
        if ok:
            analyze = self._frame(
                step_id=str(step.get("step_id")),
                domain=str(step.get("domain") or "general"),
                view_kind="metrics",
                honesty_badge="software_lab",
                payload={
                    "phase": "post_sandbox_analyze",
                    "job_id": job_id,
                    "note": "Software analyze helper after sandbox; not wet-lab; not discovery.",
                    "discovery_claim": False,
                },
                progress_pct=100.0,
                event="step_output",
                job_id=job_id,
            )
            step.setdefault("live_frames", []).append(analyze)
            step["result"]["post_analyze"] = {
                "honesty_badge": "software_lab",
                "discovery_claim": False,
            }
        self._emit("job_finished", step_id=step.get("step_id"), job_id=job_id, status=terminal, worker=worker)
        if ok:
            self._record["cursor"] = cursor + 1
            self._record["status"] = "running"
            return True
        self._record["status"] = "failed"
        self._record["cursor"] = cursor
        return True

    def session_report(self) -> dict[str, Any]:
        """Assemble per-step honesty for the operator report surface."""
        steps_out: list[dict[str, Any]] = []
        human_gated = 0
        auto_steps = 0
        l3_gated = 0
        sandbox_runs = 0
        policy_refused = 0
        catalog_registered = 0
        for step in self._record.get("steps") or []:
            if not isinstance(step, dict):
                continue
            result = step.get("result") if isinstance(step.get("result"), dict) else {}
            badge = str(
                result.get("honesty_badge")
                or step.get("honesty_badge")
                or honesty_for_domain(str(step.get("domain") or "general"), kind=str(step.get("kind")))
            )
            runtime = str(step.get("runtime_status") or "queued")
            source = str(step.get("source") or "catalog")
            if source == "catalog" and runtime == "completed" and badge not in {"l3_generated", "generated_sandbox_run"}:
                badge = (
                    badge
                    if badge in {"synthetic_fixture", "software_lab", "literature", "registered_formula"}
                    else "catalog_registered"
                )
                catalog_registered += 1
            if badge == "policy_refused":
                policy_refused += 1
            if badge == "generated_sandbox_run":
                sandbox_runs += 1
            if badge == "human_gate" or runtime in {"paused", "skipped"} and step.get("kind") == "human_checkpoint":
                human_gated += 1
            elif result.get("l3_gated") or step.get("l3_gated"):
                l3_gated += 1
            elif runtime == "completed":
                auto_steps += 1
            steps_out.append(
                {
                    "step_id": step.get("step_id"),
                    "domain": step.get("domain"),
                    "kind": step.get("kind"),
                    "title": step.get("title"),
                    "source": source,
                    "runtime_status": runtime,
                    "honesty_badge": badge,
                    "kill_switch": bool(result.get("kill_switch") or step.get("kill_switch")),
                    "l3_gated": bool(result.get("l3_gated") or step.get("l3_gated")),
                    "job_id": step.get("job_id") or result.get("job_id"),
                    "view_kind": result.get("view_kind") or default_view_kind(str(step.get("domain") or "general")),
                    "reason": result.get("reason"),
                }
            )
        honesty = list(self._record.get("honesty") or [])
        honesty = honesty + [
            f"Human-gated or skipped checkpoint steps: {human_gated}.",
            f"Catalog/registered completions: {catalog_registered}.",
            f"Auto-completed registered/pack steps: {auto_steps}.",
            f"L3 gated (no in-process generated code): {l3_gated}.",
            f"Sandbox job completions (≠ discovery): {sandbox_runs}.",
            f"Policy refusals: {policy_refused}.",
            "Sandbox execution ≠ scientific discovery / wet-lab truth.",
            "Session report never claims discovery.",
        ]
        return {
            "kind": "experiment_session_report",
            "schema_version": 1,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "plan_id": self._record.get("plan_id"),
            "status": self.status,
            "cursor": self._record.get("cursor"),
            "budget_remaining": self._record.get("budget_remaining"),
            "sandbox_execution_is_not_discovery": True,
            "budget_initial": self._record.get("budget_initial"),
            "steps": steps_out,
            "live_frame_count": len(self._record.get("live_frames") or []),
            "event_count": len(self._record.get("events") or []),
            "human_gated_steps": human_gated,
            "auto_completed_steps": auto_steps,
            "l3_gated_steps": l3_gated,
            "discovery_claim": False,
            "honesty": honesty,
        }

    def _maybe_adaptive_revise(
        self,
        steps: list[dict[str, Any]],
        cursor: int,
        *,
        workspace_root: Path | str | None = None,
    ) -> None:
        used = int(self._record.get("adaptive_revises") or 0)
        cap = int(self._record.get("max_adaptive_revises") or 0)
        if used >= cap:
            return
        remaining = steps[cursor:]
        if not remaining:
            return
        invent_on = bool(self._record.get("invent_and_run_enabled"))
        if invent_on and workspace_root is not None:
            try:
                self._revise_tail_steps(
                    steps,
                    cursor,
                    workspace_root=workspace_root,
                    prompt=str((self._record.get("compiled") or {}).get("hypothesis") or "adaptive revise"),
                )
                self._record["adaptive_revises"] = used + 1
                self._emit(
                    "adaptive_revise",
                    round=used + 1,
                    remaining_steps=[s.get("step_id") for s in steps[cursor:]],
                    note="Bounded revise_tail invent under same gates; no history rewrite; no host exec.",
                )
                return
            except ExperimentSessionError:
                pass
        self._record["adaptive_revises"] = used + 1
        self._emit(
            "adaptive_revise",
            round=used + 1,
            remaining_steps=[s.get("step_id") for s in remaining],
            note="Bounded revise: remaining plan retained; no history rewrite.",
        )
        for step in remaining:
            inputs = dict(step.get("inputs") or {})
            inputs["_adaptive_round"] = used + 1
            step["inputs"] = inputs

    def _revise_tail_steps(
        self,
        steps: list[dict[str, Any]],
        cursor: int,
        *,
        workspace_root: Path | str,
        prompt: str = "",
    ) -> None:
        """Replace remaining steps with a freshly invented gated tail."""
        from agents.lab_inventor import LabInventError, revise_remaining_plan
        from agents.lab_plan_compiler import LabCompileError, compile_lab_plan

        used = int(self._record.get("adaptive_revises") or 0)
        grant = self._record.get("grant") if isinstance(self._record.get("grant"), dict) else {}
        domains = list(grant.get("domains") or ["physics"])
        try:
            proposal = revise_remaining_plan(
                workspace_root=workspace_root,
                run_id=self.run_id,
                prompt=prompt or "revise_tail",
                domains=domains,
                round_index=used + 1,
                persist=False,
            )
        except LabInventError as exc:
            raise ExperimentSessionError(str(exc)) from exc
        plan_body = proposal.get("lab_plan")
        if not isinstance(plan_body, dict):
            raise ExperimentSessionError("revise_tail missing lab_plan")
        try:
            compiled = compile_lab_plan(
                plan_body,
                granted_domains=set(domains),
                execution_classes=set(grant.get("execution_classes") or ["in_process_registered", "generated_code"]),
                allow_l3=bool(self._record.get("allow_l3")),
            )
        except LabCompileError as exc:
            raise ExperimentSessionError(str(exc)) from exc
        new_steps: list[dict[str, Any]] = []
        for item in compiled.get("steps") or []:
            if not isinstance(item, dict):
                continue
            new_steps.append(
                {
                    **item,
                    "runtime_status": "queued",
                    "result": None,
                    "live_frames": [],
                    "budget_charged": 0,
                }
            )
        if not new_steps:
            raise ExperimentSessionError("revise_tail produced no steps")
        del steps[cursor:]
        steps.extend(new_steps)

    @staticmethod
    def _record_event(events: Any, kind: str, outcome: str, step: dict[str, Any]) -> None:
        if events is None:
            return
        try:
            if hasattr(events, "experiment_progress"):
                events.experiment_progress(
                    outcome,
                    experiment_id=step.get("step_id"),
                    domain=step.get("domain"),
                )
        except Exception:
            return


def start_session_from_grant(
    *,
    workspace_root: Path | str,
    run_id: str,
    grant: ExecutionGrant | dict[str, Any] | None = None,
    lab_plan: dict[str, Any] | None = None,
    lab_plan_id: str | None = None,
    require_step_approval: bool = False,
    auto_redesign: bool = False,
    allow_adaptive_revise: bool = False,
    allow_l3: bool = False,
    shadow_mode: bool = False,
    question: str | None = None,
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    store: Any = None,
    run_immediately: bool = True,
    events: Any = None,
    invent_and_run_enabled: bool | None = None,
    preferred_sandbox_worker: str = "fake",
) -> dict[str, Any]:
    """Create (and optionally run) a session funded by an active ExecutionGrant."""
    resolved = resolve_active_grant(workspace_root, run_id, embedded=grant)
    if resolved is None:
        return {
            "kind": "experiment_session_result",
            "ok": False,
            "reason": "grant_missing_or_inactive",
            "session": None,
        }
    plan: LabPlan | dict[str, Any] | None = lab_plan
    if plan is None and lab_plan_id:
        plan = load_lab_plan(workspace_root, lab_plan_id)
        if plan is None:
            raise ExperimentSessionError(f"lab_plan_id not found: {lab_plan_id}")
    session = ExperimentSession.create(
        workspace_root=workspace_root,
        run_id=run_id,
        grant=resolved,
        plan=plan,
        require_step_approval=require_step_approval,
        auto_redesign=auto_redesign,
        invent_and_run_enabled=invent_and_run_enabled,
        preferred_sandbox_worker=preferred_sandbox_worker,
        allow_adaptive_revise=allow_adaptive_revise,
        allow_l3=allow_l3,
        shadow_mode=shadow_mode,
        question=question,
    )
    if run_immediately and not require_step_approval and not shadow_mode:
        session.run(
            workspace_root=workspace_root,
            question=question,
            authorizer=authorizer,
            journal=journal,
            explicit=explicit,
            store=store,
            events=events,
        )
    else:
        session.save(workspace_root)
    return {
        "kind": "experiment_session_result",
        "ok": True,
        "session": session.as_dict(),
        "discovery_claim": False,
    }


def _is_invented_async_step(step: dict[str, Any]) -> bool:
    """Invented / generated_sandbox steps use the async sandbox job path."""
    if step.get("source") == "llm_invented":
        return True
    if step.get("risk_tier") == "generated_sandbox":
        return True
    if step.get("invented_gated"):
        return True
    if step.get("executor") == "invented_sandbox_gated":
        return True
    return False


def _artifact_for_invented_step(step: dict[str, Any]) -> dict[str, Any]:
    inputs = step.get("inputs") if isinstance(step.get("inputs"), dict) else {}
    code_ref = str(step.get("code_ref") or inputs.get("source_ref") or step.get("step_id") or "art-step")
    fingerprint = str(inputs.get("program_hash") or "")
    if len(fingerprint) != 64:
        # program_hash may be truncated; fingerprint the binding identity instead.
        from persistence.repository import canonical_fingerprint

        fingerprint = canonical_fingerprint(
            {
                "code_ref": code_ref,
                "program_hash": inputs.get("program_hash"),
                "step_id": step.get("step_id"),
            }
        )
    return {
        "artifact_id": re.sub(r"[^A-Za-z0-9_.:-]", "-", code_ref)[:64],
        "language": str(inputs.get("language") or "python"),
        "entrypoint": str(inputs.get("entrypoint") or "main.py"),
        "files_fingerprint": fingerprint,
    }


def _execute_bound_step(
    step: dict[str, Any],
    *,
    question: Any,
    run_id: str,
    workspace_root: Path | str,
    authorizer: Any,
    journal: Any,
    explicit: Any,
    store: Any,
    approved_by: str,
    allow_l3: bool = False,
    budget_remaining: int = 0,
) -> dict[str, Any]:
    executor = step.get("executor")
    domain = str(step.get("domain") or "general")
    if executor == "human_gate":
        return {
            "status": "awaiting_human",
            "honesty_badge": "human_gate",
            "view_kind": "status",
            "live_payload": {"phase": "human_checkpoint"},
        }
    if executor == "analyze_local":
        return {
            "status": "completed",
            "honesty_badge": "evaluated_design_only",
            "view_kind": "status",
            "live_payload": {"phase": "analyze_results", "note": "Local analysis stub; no discovery claim."},
        }
    if executor == "literature_stub":
        return {
            "status": "completed",
            "honesty_badge": "literature",
            "view_kind": "reasoning",
            "live_payload": {
                "phase": "literature_query",
                "query": (step.get("inputs") or {}).get("query"),
                "note": "Literature adapter stub — process evidence only.",
            },
        }
    if executor == "pack_adapter":
        refuse = (step.get("inputs") or {}).get("action")
        row_refuse = {"wet_synthesis", "clinical_actuation", "device_control", "prescription", "physical_reagent_dispense"}
        if refuse in row_refuse:
            return {
                "status": "refused",
                "reason": f"refused_action:{refuse}",
                "honesty_badge": "refused",
                "view_kind": "status",
            }
        return {
            "status": "completed",
            "honesty_badge": step.get("honesty_badge") or "software_lab",
            "view_kind": default_view_kind(domain),
            "live_payload": {
                "phase": "pack_invoke",
                "pack_id": step.get("pack_id"),
                "capability_id": step.get("capability_id"),
                "note": "Pack adapter invoked without wet/clinical actuation.",
            },
        }
    if executor == "invented_sandbox_gated":
        # Sync fallback if async enqueue was bypassed. Still no host exec.
        reason = str(step.get("reason") or "invented_awaiting_async_approve")
        return {
            "status": "awaiting_human",
            "reason": reason,
            "honesty_badge": "generated_sandbox_proposed",
            "view_kind": "status",
            "kill_switch": True,
            "l3_gated": True,
            "invented_gated": True,
            "live_payload": {
                "phase": "invented_needs_approve",
                "kill_switch": True,
                "reason": reason,
                "code_ref": step.get("code_ref"),
                "note": "Invented step must be approved then enqueued as a fake sandbox job.",
            },
            "discovery_claim": False,
        }
    if executor == "l3_container":
        return _run_l3_step(
            step,
            workspace_root=workspace_root,
            run_id=run_id,
            allow_l3=allow_l3,
            budget_remaining=budget_remaining,
        )
    if executor == "molecular_fixture":
        return _run_molecular(question=question, run_id=run_id, auth=_authorization(
            workspace_root=workspace_root,
            run_id=run_id,
            question=question,
            approved_by=approved_by,
            authorizer=authorizer,
            journal=journal,
            explicit=explicit,
        ), store=store)
    if executor == "registered_computation":
        return _run_registered(
            operation=str(step.get("operation") or ""),
            inputs=dict(step.get("inputs") or {}),
            domain=domain,
            question=question,
            run_id=run_id,
            auth=_authorization(
                workspace_root=workspace_root,
                run_id=run_id,
                question=question,
                approved_by=approved_by,
                authorizer=authorizer,
                journal=journal,
                explicit=explicit,
            ),
        )
    return {
        "status": "refused",
        "reason": f"unknown_executor:{executor}",
        "honesty_badge": "refused",
        "view_kind": "status",
    }


def _run_l3_step(
    step: dict[str, Any],
    *,
    workspace_root: Path | str,
    run_id: str,
    allow_l3: bool,
    budget_remaining: int,
) -> dict[str, Any]:
    """L3 path under container isolation posture: kill switch always on; never in-process exec.

    When compile-gated (no grant flag / classes), complete the step with honesty
    so the session can finish. When allow_l3, call AuthorizedL3ExperimentRunner
    which still refuses host generated-code and records container-dispatch need.
    """
    if step.get("status") == "gated" or step.get("l3_gated") or not allow_l3:
        reason = str(step.get("reason") or "l3_requires_grant_flag")
        return {
            "status": "completed",
            "reason": reason,
            "honesty_badge": "l3_generated",
            "view_kind": "log",
            "kill_switch": True,
            "l3_gated": True,
            "live_payload": {
                "phase": "l3_gated",
                "kill_switch": True,
                "reason": reason,
                "note": "L3 generated_code gated; kill switch armed; session continues without discovery claim.",
            },
            "discovery_claim": False,
        }

    from contracts.experiment_runner import ExperimentExecutionRequest
    from execution.l3_gate import resolve_l3_gate
    from execution.l3_runner import AuthorizedL3ExperimentRunner

    gate = resolve_l3_gate(workspace_root)
    runner = AuthorizedL3ExperimentRunner(gate=gate, require_gate=True)
    request = ExperimentExecutionRequest(
        specification={
            "step_id": step.get("step_id"),
            "program_hash": step.get("program_hash") or (step.get("inputs") or {}).get("program_hash"),
            "source_ref": (step.get("inputs") or {}).get("source_ref"),
            "resource_limits": step.get("resource_limits") or {"network": False, "generated_code": True},
            "kill_switch": True,
        },
        execution_class="generated_code",
        execution_level="L3",
        experiment_budget=max(1, int(budget_remaining or 0)),
        execution_authorized=True,
        run_id=run_id,
    )
    outcome = runner.execute(request)
    blockers = list(getattr(outcome, "blockers", None) or [])
    record = getattr(outcome, "execution_record", None)
    # container isolation: runner never executes generated code in-process; treat as completed
    # observation of the gate/isolation record (not a discovery claim).
    executed = bool(getattr(outcome, "executed", False))
    return {
        "status": "completed",
        "reason": getattr(outcome, "message", None) or getattr(outcome, "status", None) or "l3_runner",
        "honesty_badge": "l3_generated",
        "view_kind": "log",
        "kill_switch": True,
        "l3_gated": not executed,
        "executed": executed,
        "live_payload": {
            "phase": "l3_runner",
            "kill_switch": True,
            "runner_status": getattr(outcome, "status", None),
            "blocked": bool(getattr(outcome, "blocked", True)),
            "blockers": blockers,
            "execution_record": record if isinstance(record, dict) else None,
            "note": "AuthorizedL3ExperimentRunner consulted; no in-process generated code; kill switch armed.",
        },
        "discovery_claim": False,
    }


def _run_registered(
    *,
    operation: str,
    inputs: dict[str, Any],
    domain: str,
    question: Any,
    run_id: str,
    auth: dict[str, Any],
) -> dict[str, Any]:
    from science.registry import run_registered_computation

    payload = {**inputs, "question": question}
    payload.pop("operation", None)
    result = run_registered_computation(
        operation,
        payload,
        authorizer=auth.get("authorizer"),
        journal=auth.get("journal"),
        explicit=auth.get("explicit"),
        question=question,
        run_id=run_id,
        requester=f"experiment_session.{domain}",
    )
    ok = bool(getattr(result, "executed", False) or getattr(result, "status", None) in {"ok", "executed", "verified"})
    body = result.model_dump(mode="json") if hasattr(result, "model_dump") else {}
    view = default_view_kind(domain)
    live_payload: dict[str, Any] = {"operation": operation, "status": getattr(result, "status", None)}
    if domain == "physics" and hasattr(result, "samples"):
        samples = getattr(result, "samples", []) or []
        live_payload = {
            "series": [
                {"t": getattr(sample, "t", None), "x": getattr(sample, "x", None), "v": getattr(sample, "v", None)}
                if not isinstance(sample, dict)
                else sample
                for sample in samples
            ],
            "operation": operation,
        }
        view = "plot_2d"
    elif domain == "computer_science":
        counts = getattr(result, "counts", None)
        live_payload = {
            "counts": counts.model_dump(mode="json") if counts is not None and hasattr(counts, "model_dump") else counts,
            "operation": operation,
        }
        view = "metrics"
    return {
        "status": "executed" if ok else "refused",
        "honesty_badge": "registered_formula",
        "view_kind": view,
        "operation": operation,
        "result": body if isinstance(body, dict) else {"raw": str(body)[:500]},
        "live_payload": live_payload,
        "errors": body.get("errors") if isinstance(body, dict) else None,
    }


def _run_molecular(*, question: Any, run_id: str, auth: dict[str, Any], store: Any) -> dict[str, Any]:
    from science.molecular_fixture import FIXTURE_ID, accept_fixture, store_document
    from science.registry import ComputationUnauthorized, registered_computation_authorization

    record: dict[str, Any] = {
        "status": "refused",
        "honesty_badge": "synthetic_fixture",
        "view_kind": "scene_3d",
        "operation": "water_fixture",
    }
    try:
        with registered_computation_authorization(
            auth.get("authorizer"),
            auth.get("journal"),
            auth.get("explicit"),
            question=question,
            run_id=run_id,
            requester="experiment_session.molecular",
        ):
            document = accept_fixture({"fixture": FIXTURE_ID})
        record["status"] = "executed"
        payload = document.get("payload") if isinstance(document.get("payload"), dict) else {}
        record["live_payload"] = {
            "formula": payload.get("formula"),
            "content_fingerprint": document.get("content_fingerprint"),
            "evidence_class": document.get("evidence_class"),
            "structure": payload,
            "atoms": payload.get("atoms") or [],
            "bonds": payload.get("bonds") or [],
        }
        record["view_kind"] = "scene_3d"
        record["result"] = {
            "formula": document.get("payload", {}).get("formula"),
            "content_fingerprint": document.get("content_fingerprint"),
            "evidence_class": document.get("evidence_class"),
        }
        if store is not None and hasattr(store, "artifacts"):
            stored = store_document(store.artifacts, run_id, document)
            record["status"] = "stored"
            record["artifact_id"] = stored.artifact_id
            record["digest"] = stored.digest
    except ComputationUnauthorized as exc:
        record["reason"] = exc.reason
    except Exception as exc:  # noqa: BLE001
        record["reason"] = type(exc).__name__
    return record


def _authorization(
    *,
    workspace_root: Path | str | None,
    run_id: str,
    question: Any,
    approved_by: str,
    authorizer: Any,
    journal: Any,
    explicit: Any,
) -> dict[str, Any]:
    from permissions import PermissionAuthorizer, PermissionPolicy
    from permissions.authorization import AuthorizationJournal, ExplicitAuthorization, in_process_scope
    from config.workspace import validate_config

    root = Path(workspace_root) if workspace_root is not None else Path(".")
    if authorizer is None:
        policy = PermissionPolicy(
            validate_config(
                {
                    "schema_version": 1,
                    "permissions": {
                        "capability_classes": ["computation"],
                        "execution_classes": ["in_process_registered"],
                    },
                }
            )
        )
        authorizer = PermissionAuthorizer(policy)
    if journal is None:
        journal = AuthorizationJournal(root)
    if explicit is None:
        scope = in_process_scope(workspace=root, activity="computation", question=question, run_id=run_id)
        chosen: Any = ExplicitAuthorization.explicit(
            principal=approved_by,
            decision="approved",
            scope=scope,
        )
    elif isinstance(explicit, dict):
        chosen = explicit.get("computation")
    else:
        chosen = explicit
    return {"authorizer": authorizer, "journal": journal, "explicit": chosen}


def _public_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        key: result.get(key)
        for key in ("status", "operation", "honesty_badge", "reason", "artifact_id")
        if key in result
    }
