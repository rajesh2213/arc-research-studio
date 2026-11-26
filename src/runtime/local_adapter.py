"""LocalRuntimeAdapter — F2 Attempt execution via existing ``RunManager``.

Does not invent a second research engine. Heartbeat is honest (worker_alive /
store-derived); Lab ``lab_session`` execution is fail-closed. Attempt rows are
updated only through Agent A's ``AttemptStore`` when one is supplied.
"""

from __future__ import annotations

import uuid
from typing import Any, Mapping, Sequence

from persistence.errors import PersistenceError, RecordNotFound
from persistence.models import TERMINAL_LIFECYCLES
from programs.attempts import (
    AttemptStore,
    map_run_observation_to_attempt_status,
)
from programs.store import ProgramError
from runtime.adapter import (
    SUPPORTED_EXECUTION_KINDS,
    SUPPORTED_SIGNALS,
    EventBatch,
    ExecutionId,
    Health,
    OutputRef,
    PlacementHandle,
    RunObservation,
    RuntimeAdapterError,
    RuntimeSignal,
    StartSpec,
    _ExecutionBinding,
    events_after_cursor,
    public_runtime_event,
    validate_attempt_id,
    validate_run_id,
)
from runtime.manager import RunManager, RunManagerError, RunStatus


class LocalRuntimeAdapter:
    """Wrap one workspace-scoped ``RunManager`` for Attempt place/start/signal/fetch."""

    def __init__(
        self,
        manager: RunManager,
        *,
        workspace: str,
        attempt_store: AttemptStore | None = None,
    ) -> None:
        if not isinstance(workspace, str) or not workspace.strip():
            raise ValueError("workspace must be a non-empty string")
        self.manager = manager
        self.workspace = workspace.strip()
        self.attempts = attempt_store
        self._placements: dict[str, PlacementHandle] = {}
        self._bindings: dict[str, _ExecutionBinding] = {}


    def place(self, attempt: Mapping[str, Any]) -> PlacementHandle:
        """Validate Attempt for local placement. Does not start a run."""
        if not isinstance(attempt, Mapping):
            raise RuntimeAdapterError("invalid_attempt", "attempt must be an object")

        attempt_id = validate_attempt_id(attempt.get("attempt_id"))
        program_id = attempt.get("program_id")
        task_id = attempt.get("task_id")
        if not isinstance(program_id, str) or not program_id.startswith("prog-"):
            raise RuntimeAdapterError(
                "invalid_attempt", "program_id is required", fields=["program_id"]
            )
        if not isinstance(task_id, str) or not task_id.startswith("task-"):
            raise RuntimeAdapterError(
                "invalid_attempt", "task_id is required", fields=["task_id"]
            )

        workspace = attempt.get("workspace")
        if workspace is not None and workspace != self.workspace:
            raise RuntimeAdapterError(
                "workspace_mismatch",
                "attempt workspace does not match this adapter",
                fields=["workspace"],
            )

        kind = attempt.get("execution_kind", "research_run")
        if kind not in {"research_run", "lab_session"}:
            raise RuntimeAdapterError(
                "unsupported_execution_kind",
                f"execution_kind {kind!r} is not recognised",
                fields=["execution_kind"],
            )
        if kind not in SUPPORTED_EXECUTION_KINDS:
            raise RuntimeAdapterError(
                "unsupported_execution_kind",
                "lab_session attempts are not supported in F2",
                fields=["execution_kind"],
            )

        placement = attempt.get("placement", "local")
        if placement != "local":
            raise RuntimeAdapterError(
                "invalid_attempt",
                "F2 LocalRuntimeAdapter only supports placement=local",
                fields=["placement"],
            )

        if self.attempts is not None:
            try:
                stored = self.attempts.get_attempt(
                    attempt_id, program_id=program_id, task_id=task_id
                )
            except ProgramError as exc:
                raise _from_program(exc) from exc
            if stored.get("workspace") != self.workspace:
                raise RuntimeAdapterError(
                    "workspace_mismatch",
                    "attempt workspace does not match this adapter",
                    fields=["workspace"],
                )
            if stored.get("execution_kind") not in SUPPORTED_EXECUTION_KINDS:
                raise RuntimeAdapterError(
                    "unsupported_execution_kind",
                    "lab_session attempts are not supported in F2",
                    fields=["execution_kind"],
                )

        handle = PlacementHandle(
            placement="local",
            workspace=self.workspace,
            attempt_id=attempt_id,
            program_id=program_id,
            task_id=task_id,
            execution_kind="research_run",
        )
        self._placements[attempt_id] = handle
        return handle

    def start(
        self, handle: PlacementHandle, spec: StartSpec | Mapping[str, Any]
    ) -> ExecutionId:
        """Start a Research Run. Returns execution id (== run_id). Never marks completed."""
        if not isinstance(handle, PlacementHandle):
            raise RuntimeAdapterError("placement_required", "a placement handle is required")
        if handle.workspace != self.workspace:
            raise RuntimeAdapterError(
                "workspace_mismatch",
                "placement workspace does not match this adapter",
                fields=["workspace"],
            )
        known = self._placements.get(handle.attempt_id)
        if known is None or known != handle:
            # Allow restart with an equivalent handle after process-local place.
            if (
                known is not None
                and known.attempt_id == handle.attempt_id
                and known.workspace == handle.workspace
            ):
                pass
            elif known is None:
                # Re-accept structural handle (Agent C may rebuild after place).
                self._placements[handle.attempt_id] = handle
            else:
                raise RuntimeAdapterError(
                    "placement_required",
                    "placement handle does not match a prior place() for this adapter",
                )

        parsed = spec if isinstance(spec, StartSpec) else StartSpec.from_mapping(spec)
        if parsed.execution_kind not in SUPPORTED_EXECUTION_KINDS:
            raise RuntimeAdapterError(
                "unsupported_execution_kind",
                "lab_session attempts are not supported in F2",
                fields=["execution_kind"],
            )
        run_id = validate_run_id(parsed.run_id)
        if run_id == handle.attempt_id:
            raise RuntimeAdapterError(
                "invalid_spec",
                "run_id must be distinct from attempt_id",
                fields=["run_id"],
            )
        if not isinstance(parsed.problem.get("question"), str) or not str(
            parsed.problem.get("question")
        ).strip():
            raise RuntimeAdapterError(
                "invalid_spec",
                "problem.question is required",
                fields=["problem"],
            )

        # Bind run ids while still non-terminal / starting — not completed.
        if self.attempts is not None:
            try:
                current = self.attempts.get_attempt(
                    handle.attempt_id,
                    program_id=handle.program_id,
                    task_id=handle.task_id,
                )
                status = str(current.get("status") or "queued")
                if status == "queued":
                    self.attempts.transition(
                        handle.attempt_id,
                        "starting",
                        program_id=handle.program_id,
                        task_id=handle.task_id,
                    )
                self.attempts.bind_run(
                    handle.attempt_id,
                    run_id,
                    program_id=handle.program_id,
                    task_id=handle.task_id,
                    runtime_execution_id=run_id,
                )
            except ProgramError as exc:
                raise _from_program(exc) from exc

        journal = parsed.authorization_journal
        explicit = parsed.explicit_authorization
        if parsed.execution is not None and journal is None and explicit is None:
            # Grants must be pre-built by the API layer (same path as start_run).
            # Passing ``execution`` alone without authorization objects is refused.
            raise RuntimeAdapterError(
                "invalid_spec",
                "execution grants must be supplied as authorization_journal/"
                "explicit_authorization (reuse LocalApplication start_run path)",
                fields=["execution"],
            )

        try:
            status = self.manager.start(
                dict(parsed.problem),
                run_id=run_id,
                authorization_journal=journal,
                explicit_authorization=explicit,
            )
        except RunManagerError as exc:
            self._fail_attempt_start(handle, exc)
            raise _from_manager(exc) from exc
        except Exception as exc:
            self._fail_attempt_start(
                handle,
                RunManagerError("start_failed", str(exc) or "run start failed"),
            )
            raise RuntimeAdapterError("start_failed", "run start failed") from exc

        binding = _ExecutionBinding(
            execution_id=status.run_id,
            run_id=status.run_id,
            attempt_id=handle.attempt_id,
            workspace=self.workspace,
            program_id=handle.program_id,
            task_id=handle.task_id,
            execution_kind="research_run",
        )
        self._bindings[status.run_id] = binding

        # Reconcile from real Run observation — start success ≠ completed.
        self.reconcile_attempt(status.run_id)
        return status.run_id

    def signal(self, execution_id: ExecutionId, signal: RuntimeSignal) -> None:
        binding = self._require_binding(execution_id)
        if signal not in SUPPORTED_SIGNALS:
            raise RuntimeAdapterError(
                "unsupported_signal",
                f"signal {signal!r} is not supported",
                fields=["signal"],
            )
        try:
            if signal == "cancel":
                if self.attempts is not None:
                    try:
                        current = self.attempts.get_attempt(
                            binding.attempt_id,
                            program_id=binding.program_id,
                            task_id=binding.task_id,
                        )
                        status = str(current.get("status") or "")
                        if status in {"starting", "running"}:
                            self.attempts.transition(
                                binding.attempt_id,
                                "cancel_requested",
                                program_id=binding.program_id,
                                task_id=binding.task_id,
                            )
                        elif status == "queued":
                            self.attempts.transition(
                                binding.attempt_id,
                                "cancelled",
                                program_id=binding.program_id,
                                task_id=binding.task_id,
                                error={
                                    "code": "cancelled",
                                    "message": "attempt was cancelled before start settled",
                                },
                            )
                    except ProgramError as exc:
                        if getattr(exc, "code", None) != "invalid_status_transition":
                            raise _from_program(exc) from exc
                self.manager.cancel(binding.run_id)
            elif signal == "pause":
                self.manager.pause(binding.run_id)
            else:
                self.manager.resume(binding.run_id)
        except RunManagerError as exc:
            raise _from_manager(exc) from exc

        self.reconcile_attempt(binding.run_id)

    def heartbeat(self, execution_id: ExecutionId) -> Health:
        """Honest local health: worker_alive or terminal store state. Not fabricated."""
        binding = self._require_binding(execution_id)
        try:
            status = self.manager.status(binding.run_id)
        except RunManagerError as exc:
            raise _from_manager(exc) from exc
        alive = self.manager.worker_alive(binding.run_id)
        terminal = status.lifecycle in TERMINAL_LIFECYCLES if status.lifecycle else (
            status.state in {"completed", "failed", "cancelled", "interrupted", "limited", "rejected"}
        )
        if alive:
            return Health(
                ok=True,
                source="worker_alive",
                fabricated=False,
                execution_id=binding.execution_id,
                state=status.state,
                lifecycle=status.lifecycle,
            )
        if terminal or status.state in {"prepared", "cancellation_requested", "paused", "interrupted"}:
            return Health(
                ok=True,
                source="store",
                fabricated=False,
                execution_id=binding.execution_id,
                state=status.state,
                lifecycle=status.lifecycle,
                detail="derived from RunManager.status / store; no durable heartbeat lease",
            )
        return Health(
            ok=False,
            source="store",
            fabricated=False,
            execution_id=binding.execution_id,
            state=status.state,
            lifecycle=status.lifecycle,
            detail="worker not alive and run is not terminal",
        )

    def fetch_events(
        self, execution_id: ExecutionId, cursor: str | None = None
    ) -> EventBatch:
        binding = self._require_binding(execution_id)
        self._assert_known_run(binding.run_id)
        try:
            recorded = list(
                self.manager.runtime.store.repository.list_events(binding.run_id)
            )
        except RecordNotFound as exc:
            raise RuntimeAdapterError(
                "unknown_execution", "no such execution", fields=["execution_id"]
            ) from exc
        except PersistenceError as exc:
            raise RuntimeAdapterError("start_failed", "events could not be read") from exc

        selected = events_after_cursor(recorded, cursor)
        public = [public_runtime_event(item) for item in selected]
        next_cursor = None
        if public:
            last = public[-1].get("event_id")
            if isinstance(last, str):
                next_cursor = last
        return EventBatch(
            execution_id=binding.execution_id,
            events=public,
            next_cursor=next_cursor,
            exhausted=True,
        )

    def fetch_outputs(self, execution_id: ExecutionId) -> Sequence[OutputRef]:
        binding = self._require_binding(execution_id)
        self._assert_known_run(binding.run_id)
        refs: list[OutputRef] = [
            OutputRef(
                kind="run_report",
                ref=f"runs/{binding.run_id}/report",
                run_id=binding.run_id,
            )
        ]
        repository = self.manager.runtime.store.repository
        try:
            artifacts = repository.list_artifacts(binding.run_id)
        except RecordNotFound:
            artifacts = {}
        except PersistenceError:
            artifacts = {}

        if isinstance(artifacts, dict):
            for hypothesis in artifacts.get("hypotheses") or []:
                if isinstance(hypothesis, dict) and hypothesis.get("hypothesis_id"):
                    refs.append(
                        OutputRef(
                            kind="run_artifact",
                            ref=f"hypothesis/{hypothesis['hypothesis_id']}",
                            run_id=binding.run_id,
                        )
                    )
            for spec in artifacts.get("specifications") or []:
                if isinstance(spec, dict) and spec.get("specification_id"):
                    refs.append(
                        OutputRef(
                            kind="run_artifact",
                            ref=f"specification/{spec['specification_id']}",
                            run_id=binding.run_id,
                        )
                    )
            for checkpoint_id in artifacts.get("checkpoints") or []:
                if isinstance(checkpoint_id, str) and checkpoint_id:
                    refs.append(
                        OutputRef(
                            kind="run_artifact",
                            ref=f"checkpoint/{checkpoint_id}",
                            run_id=binding.run_id,
                        )
                    )

        try:
            stored = self.manager.runtime.store.artifacts.list_run(binding.run_id)
        except (RecordNotFound, PersistenceError, AttributeError):
            stored = []
        for item in stored:
            artifact_id = getattr(item, "artifact_id", None)
            if isinstance(artifact_id, str) and artifact_id:
                refs.append(
                    OutputRef(
                        kind="stored_artifact",
                        ref=artifact_id,
                        run_id=binding.run_id,
                    )
                )

        try:
            events = list(repository.list_events(binding.run_id))
        except (RecordNotFound, PersistenceError):
            events = []
        if events:
            last = events[-1].get("event_id")
            if isinstance(last, str):
                refs.append(
                    OutputRef(
                        kind="event_cursor",
                        ref=last,
                        run_id=binding.run_id,
                    )
                )

        if self.attempts is not None:
            try:
                self.attempts.set_output_refs(
                    binding.attempt_id,
                    [ref.as_dict() for ref in refs],
                    program_id=binding.program_id,
                    task_id=binding.task_id,
                )
            except ProgramError:
                pass
        return refs


    def observe(self, execution_id: ExecutionId) -> RunObservation:
        """Read RunManager status and map to Attempt status (does not persist)."""
        binding = self._require_binding(execution_id)
        try:
            status = self.manager.status(binding.run_id)
        except RunManagerError as exc:
            raise _from_manager(exc) from exc
        mapped = map_run_observation_to_attempt_status(
            run_lifecycle=status.lifecycle,
            run_state=status.state,
            stop_reason=status.stop_reason,
        )
        return RunObservation(
            execution_id=binding.execution_id,
            run_id=binding.run_id,
            state=status.state,
            lifecycle=status.lifecycle,
            stop_reason=status.stop_reason,
            stage=status.stage,
            attempt_status=mapped,
            worker_alive=self.manager.worker_alive(binding.run_id),
            recoverable=status.recoverable,
        )

    def reconcile_attempt(self, execution_id: ExecutionId) -> dict[str, Any] | None:
        """Persist Attempt status from the linked Run via AttemptStore (if configured).

        Fast scripted runs may become terminal while the Attempt is still
        ``starting``. The F2 machine has no ``starting → completed`` edge, so
        this method bridges ``starting → running`` before applying the mapped
        terminal (honest; never invents completed without Run ``completed``).
        """
        if self.attempts is None:
            return None
        binding = self._require_binding(execution_id)
        try:
            status = self.manager.status(binding.run_id)
        except RunManagerError as exc:
            raise _from_manager(exc) from exc

        mapped = map_run_observation_to_attempt_status(
            run_lifecycle=status.lifecycle,
            run_state=status.state,
            stop_reason=status.stop_reason,
        )
        if mapped is None:
            return self.attempts.get_attempt(
                binding.attempt_id,
                program_id=binding.program_id,
                task_id=binding.task_id,
            )

        try:
            current = self.attempts.get_attempt(
                binding.attempt_id,
                program_id=binding.program_id,
                task_id=binding.task_id,
            )
            current_status = str(current.get("status") or "queued")
            # Bridge gaps the single-step reconcile cannot cross.
            if current_status == "queued" and mapped in {
                "running",
                "completed",
                "failed",
                "cancelled",
                "interrupted",
                "cancel_requested",
            }:
                self.attempts.transition(
                    binding.attempt_id,
                    "starting",
                    program_id=binding.program_id,
                    task_id=binding.task_id,
                )
                current_status = "starting"
            if current_status == "starting" and mapped in {
                "completed",
                "running",
                "cancel_requested",
            }:
                # ``starting → completed`` is illegal; enter ``running`` first.
                if mapped != "failed" and mapped != "cancelled" and mapped != "interrupted":
                    self.attempts.transition(
                        binding.attempt_id,
                        "running",
                        program_id=binding.program_id,
                        task_id=binding.task_id,
                        metadata_patch={
                            "runtime_lifecycle": status.lifecycle,
                            "runtime_state": status.state,
                        },
                    )
                    current_status = "running"
                    if mapped == "running":
                        return self.attempts.get_attempt(
                            binding.attempt_id,
                            program_id=binding.program_id,
                            task_id=binding.task_id,
                        )

            return self.attempts.reconcile_from_run(
                binding.attempt_id,
                run_lifecycle=status.lifecycle,
                run_state=status.state,
                stop_reason=status.stop_reason,
                program_id=binding.program_id,
                task_id=binding.task_id,
            )
        except ProgramError as exc:
            # Illegal transitions during races are non-fatal for the adapter call.
            if getattr(exc, "code", None) == "invalid_status_transition":
                return self.attempts.get_attempt(
                    binding.attempt_id,
                    program_id=binding.program_id,
                    task_id=binding.task_id,
                )
            raise _from_program(exc) from exc

    def register_existing(
        self,
        *,
        execution_id: str,
        attempt_id: str,
        program_id: str,
        task_id: str,
        run_id: str | None = None,
    ) -> ExecutionId:
        """Register a previously bound run (process restart / Agent C recovery).

        Fail-closed if the run is unknown to ``RunManager``.
        """
        run_id = validate_run_id(run_id or execution_id)
        validate_attempt_id(attempt_id)
        if run_id != execution_id:
            raise RuntimeAdapterError(
                "invalid_spec",
                "for research_run, execution_id must equal run_id",
                fields=["execution_id"],
            )
        self._assert_known_run(run_id)
        binding = _ExecutionBinding(
            execution_id=run_id,
            run_id=run_id,
            attempt_id=attempt_id,
            workspace=self.workspace,
            program_id=program_id,
            task_id=task_id,
        )
        self._bindings[run_id] = binding
        return run_id

    def allocate_run_id(self) -> str:
        """Allocate a ``run-…`` id for Attempt bind-before-start."""
        return f"run-{uuid.uuid4().hex[:16]}"


    def _require_binding(self, execution_id: ExecutionId) -> _ExecutionBinding:
        if not isinstance(execution_id, str) or not execution_id:
            raise RuntimeAdapterError(
                "unknown_execution", "no such execution", fields=["execution_id"]
            )
        binding = self._bindings.get(execution_id)
        if binding is None:
            raise RuntimeAdapterError(
                "unknown_execution", "no such execution", fields=["execution_id"]
            )
        if binding.workspace != self.workspace:
            raise RuntimeAdapterError(
                "workspace_mismatch",
                "execution belongs to another workspace",
                fields=["execution_id"],
            )
        return binding

    def _assert_known_run(self, run_id: str) -> RunStatus:
        try:
            return self.manager.status(run_id)
        except RunManagerError as exc:
            if exc.code == "unknown_run":
                raise RuntimeAdapterError(
                    "unknown_execution", "no such execution", fields=["execution_id"]
                ) from exc
            raise _from_manager(exc) from exc

    def _fail_attempt_start(
        self, handle: PlacementHandle, exc: RunManagerError
    ) -> None:
        if self.attempts is None:
            return
        code = exc.code if isinstance(exc, RunManagerError) else "start_failed"
        message = str(exc) or "run start failed"
        try:
            current = self.attempts.get_attempt(
                handle.attempt_id,
                program_id=handle.program_id,
                task_id=handle.task_id,
            )
            status = str(current.get("status") or "queued")
            if status in {"queued", "starting"}:
                self.attempts.transition(
                    handle.attempt_id,
                    "failed",
                    program_id=handle.program_id,
                    task_id=handle.task_id,
                    error={
                        "code": code,
                        "message": message[:2_000],
                    },
                )
        except ProgramError:
            return


def _from_manager(exc: RunManagerError) -> RuntimeAdapterError:
    code = exc.code if exc.code in {
        "capacity",
        "already_running",
        "shutting_down",
        "unknown_run",
        "not_recoverable",
        "not_pausable",
    } else "start_failed"
    if code == "unknown_run":
        code = "unknown_execution"
    return RuntimeAdapterError(code, str(exc) or code)


def _from_program(exc: ProgramError) -> RuntimeAdapterError:
    code = getattr(exc, "code", None) or "invalid_attempt"
    fields = list(getattr(exc, "fields", None) or [])
    mapping = {
        "unknown_attempt": "unknown_attempt",
        "unsupported_execution_kind": "unsupported_execution_kind",
        "invalid_execution_kind": "unsupported_execution_kind",
        "invalid_run_id": "invalid_spec",
        "run_already_bound": "already_running",
        "attempt_terminal": "invalid_attempt",
        "unknown_program": "unknown_attempt",
        "unknown_task": "unknown_attempt",
    }
    return RuntimeAdapterError(
        mapping.get(code, code if isinstance(code, str) else "invalid_attempt"),
        str(exc) or code,
        fields=fields,
    )
