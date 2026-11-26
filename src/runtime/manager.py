"""Background runs for one local process (RT-03).

The manager starts work that ``ResearchRuntime`` already knows how to prepare
and resume. Status is read from the workspace store. Cancellation is a flag the
graph checks at the next node boundary; a model or tool call that has already
started is not killed. Concurrency is a process-local counter, not a queue
service. On construction, runs left ``running`` by a dead process are marked
``interrupted`` and stay resumable only when a checkpoint the existing resume
path accepts is still stored.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from permissions import PermissionAuthorizer
from persistence.models import TERMINAL_LIFECYCLES
from runtime.compose import ResearchRuntime

logger = logging.getLogger(__name__)

# Stages resume_research accepts. A checkpoint in any other shape is not treated as recoverable.
_RESUMABLE = {"refine": "interrupted", "gate": "paused", "assess": "interrupted"}
_ACTIVE = ("running", "paused", "interrupted")


class RunManagerError(RuntimeError):
    """A start, resume, cancel or status request the manager will not perform.

    ``code`` is ``capacity``, ``already_running``, ``shutting_down``,
    ``unknown_run`` or ``not_recoverable``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class Cancellation:
    """A cooperative cancel flag shared by the manager and one graph.

    ``request`` is idempotent. ``consume_notice`` is true once, so the graph
    records a single cancellation event.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requested = False
        self._noticed = False

    @property
    def requested(self) -> bool:
        with self._lock:
            return self._requested

    def request(self) -> bool:
        """Return true the first time the flag is set."""
        with self._lock:
            first = not self._requested
            self._requested = True
            return first

    def consume_notice(self) -> bool:
        with self._lock:
            if not self._requested or self._noticed:
                return False
            self._noticed = True
            return True


@dataclass(frozen=True)
class RunStatus:
    """One run as the store and the in-process cancel flag describe it."""

    run_id: str
    state: str
    lifecycle: str | None
    stage: str | None
    stop_reason: str | None
    checkpoint_id: str | None
    recoverable: bool
    recovery_error: str | None = None


@dataclass
class _Owned:
    cancellation: Cancellation
    thread: threading.Thread | None = None
    held: bool = True


class RunManager:
    """Start, observe, cancel and resume runs against one ``ResearchRuntime``."""

    def __init__(self, runtime: ResearchRuntime, *, max_concurrent_runs: int | None = None, recover: bool = True) -> None:
        limit = runtime.workspace.config.budgets.max_concurrent_runs if max_concurrent_runs is None else max_concurrent_runs
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("max_concurrent_runs must be a positive integer")
        self.runtime = runtime
        self._limit = limit
        self._lock = threading.Lock()
        self._owned: dict[str, _Owned] = {}
        self._finished: dict[str, RunStatus] = {}
        self._held = 0
        self._accepting = True
        self._on_run_terminal: Callable[[str], None] | None = None
        if recover:
            self.recover()

    def set_on_run_terminal(self, callback: Callable[[str], None] | None) -> None:
        """Register a post-terminal observer (Attempt reconcile / settlement).

        Invoked after the Run row is terminal and the manager slot is released.
        Must not raise into the worker; failures are logged. Does not create a
        second Attempt status writer — callers should use the canonical adapter
        reconcile path. Replacing the callback is allowed; ``None`` clears it.
        """
        with self._lock:
            self._on_run_terminal = callback

    @property
    def capacity(self) -> int:
        return self._limit

    @property
    def in_use(self) -> int:
        with self._lock:
            return self._held

    def start(
        self,
        raw: object,
        *,
        run_id: str | None = None,
        authorization_journal: Any = None,
        explicit_authorization: Any = None,
    ) -> RunStatus:
        """Start ``raw`` on a background thread and return its id before the graph finishes."""
        run_id = run_id or f"run-{uuid.uuid4().hex[:16]}"
        self._acquire(run_id)
        thread = threading.Thread(
            target=self._execute,
            args=(run_id, raw, authorization_journal, explicit_authorization),
            name=f"arc-{run_id}",
            daemon=False,
        )
        with self._lock:
            self._owned[run_id].thread = thread
        try:
            thread.start()
        except Exception:
            self._release(run_id)
            raise
        return self.status(run_id)

    def status(self, run_id: str) -> RunStatus:
        stored = self._stored(run_id)
        with self._lock:
            owned = self._owned.get(run_id)
            finished = self._finished.get(run_id)
        if stored is None and owned is None:
            if finished is not None:
                return finished
            raise RunManagerError("unknown_run", "no such run is stored or in progress")
        if stored is None:
            assert owned is not None
            state = "cancellation_requested" if owned.cancellation.requested else "prepared"
            return RunStatus(run_id, state, None, None, None, None, False, None)
        return self._view(stored, owned.cancellation if owned is not None else None)

    def list_runs(self) -> list[RunStatus]:
        """Running, paused and interrupted runs, plus any prepared run not yet stored."""
        rows = self.runtime.store.repository.list_runs(lifecycles=_ACTIVE)
        seen = {row["run_id"] for row in rows}
        with self._lock:
            pending = [run_id for run_id in self._owned if run_id not in seen]
        return [self.status(row["run_id"]) for row in rows] + [self.status(run_id) for run_id in pending]

    def cancel(self, run_id: str) -> RunStatus:
        """Request cancellation. A second request does not record another event or terminal state."""
        with self._lock:
            owned = self._owned.get(run_id)
        stored = self._stored(run_id)
        if owned is None and stored is None:
            raise RunManagerError("unknown_run", "no such run is stored or in progress")
        if stored is not None and stored["lifecycle"] in TERMINAL_LIFECYCLES:
            return self.status(run_id)
        if owned is not None:
            owned.cancellation.request()
            return self.status(run_id)
        assert stored is not None
        if stored["lifecycle"] in {"paused", "interrupted"} and stored.get("stop_reason") != "cancelled":
            self.runtime.store.events(run_id).cancellation(stage=stored.get("stage"), reason="cancelled")
            self.runtime.store.repository.transition_run(run_id, "limited", stage="finish", stop_reason="cancelled")
            self._emit_run_terminal(run_id)
        return self.status(run_id)

    def pause(self, run_id: str) -> RunStatus:
        """Pause at the next safe boundary.

        Already ``paused`` / ``interrupted`` runs are left alone (idempotent).
        A live worker is asked to stop at the next node boundary via the same
        cooperative flag as cancel — lineage interventions then branch from
        preserved upstream artifacts rather than mutating the cancelled row.
        """
        with self._lock:
            owned = self._owned.get(run_id)
        stored = self._stored(run_id)
        if owned is None and stored is None:
            raise RunManagerError("unknown_run", "no such run is stored or in progress")
        if stored is not None and stored["lifecycle"] in {"paused", "interrupted"}:
            return self.status(run_id)
        if stored is not None and stored["lifecycle"] in TERMINAL_LIFECYCLES:
            raise RunManagerError("not_pausable", "this run has already finished")
        return self.cancel(run_id)

    def resume(self, run_id: str, decision: dict[str, object] | None = None) -> RunStatus:
        """Continue a recoverable run on a background thread. The budget is the stored ledger."""
        current = self.status(run_id)
        if not current.recoverable or current.checkpoint_id is None:
            raise RunManagerError("not_recoverable", current.recovery_error or "this run has no resumable checkpoint")
        self._acquire(run_id, resume=True)
        try:
            fingerprint = self.runtime.store.repository.get_manifest(run_id)["fingerprint"]
        except Exception:
            self._release(run_id)
            raise
        thread = threading.Thread(
            target=self._resume,
            args=(run_id, current.checkpoint_id, fingerprint, decision),
            name=f"arc-resume-{run_id}",
            daemon=False,
        )
        with self._lock:
            self._owned[run_id].thread = thread
        try:
            thread.start()
        except Exception:
            self._release(run_id)
            raise
        return self.status(run_id)

    def worker_alive(self, run_id: str) -> bool:
        """True while this process still has a thread executing ``run_id``."""
        with self._lock:
            owned = self._owned.get(run_id)
            thread = None if owned is None else owned.thread
        return thread is not None and thread.is_alive()

    def wait(self, run_id: str, timeout: float | None = 30) -> RunStatus:
        """Block until the in-process worker for ``run_id`` finishes, then return its status."""
        with self._lock:
            owned = self._owned.get(run_id)
            thread = None if owned is None else owned.thread
        if thread is not None:
            thread.join(timeout)
        return self.status(run_id)

    def recover(self) -> list[RunStatus]:
        """Mark runs still ``running`` with no live worker as interrupted. Idempotent."""
        found: list[RunStatus] = []
        for run in self.runtime.store.repository.list_runs(lifecycles=("running",)):
            with self._lock:
                if run["run_id"] in self._owned:
                    continue
            stage = run.get("stage") if isinstance(run.get("stage"), str) else None
            self.runtime.store.repository.transition_run(run["run_id"], "interrupted", stage=stage, stop_reason="process_exit")
            self.runtime.store.events(run["run_id"]).error("process_exit", stage=stage, category="workflow")
            found.append(self.status(run["run_id"]))
        return found

    def shutdown(self, timeout: float = 30) -> None:
        """Stop accepting work and request cancellation of in-process runs.

        Joining waits up to ``timeout`` per run. A call already inside a provider
        returns on its own; this method does not kill it, and it does not make an
        abrupt process exit recoverable. ``recover`` does that on the next start.
        """
        with self._lock:
            self._accepting = False
            owned = list(self._owned.values())
        for slot in owned:
            slot.cancellation.request()
        for slot in owned:
            if slot.thread is not None:
                slot.thread.join(timeout)

    def _acquire(self, run_id: str, *, resume: bool = False) -> None:
        with self._lock:
            if not self._accepting:
                raise RunManagerError("shutting_down", "the run manager is not accepting work")
            if run_id in self._owned:
                raise RunManagerError("already_running", "this run is already executing")
            if self._held >= self._limit:
                raise RunManagerError("capacity", "the run manager is already at its concurrency limit")
            stored = self._stored(run_id)
            if resume:
                if stored is None or stored.get("lifecycle") in TERMINAL_LIFECYCLES or stored.get("lifecycle") == "running":
                    raise RunManagerError("already_running", "this run is not waiting to be resumed")
            elif stored is not None:
                raise RunManagerError("already_running", "this run id already exists")
            self._held += 1
            self._owned[run_id] = _Owned(Cancellation())

    def _execute(
        self,
        run_id: str,
        raw: object,
        authorization_journal: Any = None,
        explicit_authorization: Any = None,
    ) -> None:
        with self._lock:
            owned = self._owned.get(run_id)
            token = None if owned is None else owned.cancellation
        early_stop: str | None = None
        try:
            authorizer = PermissionAuthorizer(self.runtime.policy)
            prepared = self.runtime.prepare_run(
                run_id,
                authorizer=authorizer,
                cancellation=token,
                authorization_journal=authorization_journal,
                explicit_authorization=explicit_authorization,
            )
            result = prepared.submit(raw)
            # Honesty: never release a slot while the store still says ``running``.
            # Concurrent SQLite races can return an in-memory failure envelope
            # without persisting a terminal lifecycle (fleet concurrency).
            self._settle_abandoned_running(run_id)
            # Intake can finish without creating a research_runs row (e.g. unsupported
            # routing). Do not mislabel that as not_started.
            if self._stored(run_id) is None and isinstance(result, dict):
                status = result.get("status")
                if isinstance(status, str) and status and status != "investigated":
                    early_stop = status
        except Exception:
            self._fail(run_id)
        finally:
            self._release(run_id, early_stop=early_stop)
            self._emit_run_terminal(run_id)

    def _resume(
        self,
        run_id: str,
        checkpoint_id: str,
        fingerprint: str,
        decision: dict[str, object] | None,
    ) -> None:
        with self._lock:
            owned = self._owned.get(run_id)
            token = None if owned is None else owned.cancellation
        try:
            if token is not None and token.requested:
                self.cancel(run_id)
                return
            authorizer = PermissionAuthorizer(self.runtime.policy)
            self.runtime.resume_run(run_id, checkpoint_id, fingerprint, decision, authorizer=authorizer)
            self._settle_abandoned_running(run_id)
        except Exception:
            self._fail(run_id)
        finally:
            self._release(run_id)
            self._emit_run_terminal(run_id)

    def _fail(self, run_id: str, *, stop_reason: str = "run_failed") -> None:
        stored = self._stored(run_id)
        if stored is None or stored["lifecycle"] in TERMINAL_LIFECYCLES:
            return
        try:
            self.runtime.store.events(run_id).error(stop_reason, stage=stored.get("stage"), category="workflow")
            self.runtime.store.repository.transition_run(run_id, "failed", stop_reason=stop_reason)
        except Exception:
            return

    def _settle_abandoned_running(self, run_id: str) -> None:
        """If the worker finished but the row is still ``running``, fail closed."""
        stored = self._stored(run_id)
        if stored is None or stored.get("lifecycle") != "running":
            return
        stage = stored.get("stage") if isinstance(stored.get("stage"), str) else None
        try:
            self.runtime.store.events(run_id).error(
                "worker_exit_without_terminal",
                stage=stage,
                category="workflow",
            )
            self.runtime.store.repository.transition_run(
                run_id,
                "failed",
                stage=stage,
                stop_reason="worker_exit_without_terminal",
            )
        except Exception:
            self._fail(run_id)

    def _emit_run_terminal(self, run_id: str) -> None:
        """Notify observers after terminal persistence + slot release. Never raises."""
        stored = self._stored(run_id)
        lifecycle = stored.get("lifecycle") if isinstance(stored, dict) else None
        if lifecycle not in TERMINAL_LIFECYCLES:
            return
        with self._lock:
            callback = self._on_run_terminal
        if callback is None:
            return
        try:
            callback(run_id)
        except Exception:
            logger.exception("on_run_terminal failed for %s", run_id)

    def _release(self, run_id: str, *, early_stop: str | None = None) -> None:
        stored = self._stored(run_id)
        with self._lock:
            owned = self._owned.pop(run_id, None)
            if owned is not None and owned.held:
                owned.held = False
                self._held -= 1
            if stored is None:
                reason = early_stop or "not_started"
                self._finished[run_id] = RunStatus(run_id, "failed", None, None, reason, None, False, reason)

    def _stored(self, run_id: str) -> dict[str, object] | None:
        from persistence.errors import RecordNotFound

        try:
            return self.runtime.store.repository.get_run(run_id)
        except RecordNotFound:
            return None

    def _view(self, stored: dict[str, object], cancellation: Cancellation | None) -> RunStatus:
        lifecycle = stored.get("lifecycle") if isinstance(stored.get("lifecycle"), str) else None
        stop = stored.get("stop_reason") if isinstance(stored.get("stop_reason"), str) else None
        stage = stored.get("stage") if isinstance(stored.get("stage"), str) else None
        checkpoint_id = stored.get("checkpoint_id") if isinstance(stored.get("checkpoint_id"), str) else None
        recoverable, recovery_error = self._recoverable(stored)
        if cancellation is not None and cancellation.requested and lifecycle == "running":
            state = "cancellation_requested"
        elif lifecycle == "limited" and stop == "cancelled":
            state = "cancelled"
        else:
            state = lifecycle or "failed"
        return RunStatus(
            str(stored["run_id"]),
            state,
            lifecycle,
            stage,
            stop,
            checkpoint_id,
            recoverable,
            recovery_error,
        )

    def _recoverable(self, stored: dict[str, object]) -> tuple[bool, str | None]:
        lifecycle = stored.get("lifecycle")
        if lifecycle in TERMINAL_LIFECYCLES or lifecycle == "running":
            return False, None
        checkpoint_id = stored.get("checkpoint_id")
        run_id = stored.get("run_id")
        if not isinstance(checkpoint_id, str) or not isinstance(run_id, str):
            return False, "no_resumable_checkpoint"
        try:
            payload = self.runtime.store.repository.load_checkpoint(run_id, checkpoint_id)
        except Exception:
            return False, "checkpoint_unreadable"
        if _RESUMABLE.get(payload.get("stage")) == payload.get("lifecycle"):
            return True, None
        return False, "no_resumable_checkpoint"
