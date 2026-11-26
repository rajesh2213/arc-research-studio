"""Repository for research runs, artifacts, and provenance links.

Writes use one ``session.begin()`` transaction. A raised error rolls the
transaction back. PostgreSQL is not opened here.

SQLite fleet concurrency
------------------------
One workspace store is shared by concurrent ``RunManager`` workers. SQLite
allows one writer at a time; overlapping commits can raise ``DatabaseWriteError``
and leave graph envelopes failed while the run row stays ``running``. This
repository serializes session entry with a process-local ``RLock`` so parallel
model/tool work can overlap while durable writes queue honestly.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from credentials.redaction import contains_known_secret
from persistence.errors import (
    DatabaseWriteError,
    FingerprintConflict,
    LifecycleError,
    PayloadInvalid,
    PersistenceError,
    RecordNotFound,
)
from persistence.models import (
    ARTIFACT_TYPES,
    LIFECYCLES,
    RESEARCH_RUN_SCHEMA_VERSION,
    RESEARCH_WORKFLOW_VERSION,
    STORED_ARTIFACT_KINDS,
    STORED_ARTIFACT_SCHEMA_VERSION,
    STORED_MEDIA_TYPES,
    TERMINAL_LIFECYCLES,
    ResearchCheckpointDecisionRow,
    ResearchCheckpointRow,
    ResearchComputationRow,
    ResearchEvaluationRow,
    ResearchHypothesisRow,
    ResearchProvenanceLinkRow,
    ResearchRunEventRow,
    ResearchRunRow,
    ResearchSpecificationRow,
    ResearchStoredArtifactRow,
)
from science.operation_contract import (
    EVALUATION_RESULT_PREFIX,
    RESULT_PREFIX_BY_OPERATION,
    computation_identity_problem,
    result_prefix,
)

_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}$")
_HYPOTHESIS_ID = re.compile(r"^hypothesis-[a-z0-9]+(?:-[a-z0-9]+)*$")
_SPEC_ID = re.compile(r"^spec-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_RESULT_ID = re.compile(
    rf"^({'|'.join([*RESULT_PREFIX_BY_OPERATION.values(), EVALUATION_RESULT_PREFIX])})-[a-z0-9-]{{4,40}}$"
)
_FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
_CHECKPOINT_ID = re.compile(r"^ckpt-[a-z0-9]{8,32}$")
_DECISION_ID = re.compile(r"^decision-[a-z0-9]+(?:-[a-z0-9]+)*$")
_EVENT_ID = re.compile(r"^event-[a-f0-9]{32}$")
OBSERVABILITY_EVENT_TYPES = frozenset(
    {
        "stage",
        "model_call",
        "tool_call",
        "budget",
        "check",
        "decision",
        "approval",
        "refusal",
        "error",
        "cancellation",
        "terminal",
        "artifact",
        "routing",
                                                   
        "search",
        "source_retrieve",
        "evidence_extract",
        "hypothesis",
        "experiment_queue",
        "experiment_progress",
        "token_burn",
    }
)
_EVENT_TYPES = frozenset({"resume", "computation_intent", "computation_result", "reproduction_rerun", "lifecycle"}) | OBSERVABILITY_EVENT_TYPES
MAX_OBSERVABILITY_PAYLOAD_BYTES = 16_384
_STORED_ARTIFACT_ID = re.compile(r"^artifact-[a-f0-9]{32}$")
_ARTIFACT_STAGE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_PRODUCER = re.compile(r"^[a-z][a-z0-9_.:-]{0,79}$")
_PRODUCER_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,31}$")
_PROVENANCE_TYPE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_PROVENANCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")
_MAX_PROVENANCE = 32
_SECRET_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "token",
        "password",
        "secret",
        "authorization",
        "database_url",
        "openai_api_key",
        "pdf_path",
        "file_path",
        "local_path",
    }
)
_SECRET_MARKERS = ("sk-", "postgresql://", "postgresql+", "postgres://")
_COMPUTATION_OPERATIONS = frozenset(RESULT_PREFIX_BY_OPERATION)
_COMPUTATION_STATUS = frozenset({"completed", "failed", "unsupported"})
_EVALUATION_STATUS = frozenset({"completed", "failed", "rejected"})
_TRANSITIONS = {
    "running": {"paused", "interrupted", "completed", "limited", "failed", "rejected"},
    "paused": {"running", "limited", "failed", "rejected"},
    "interrupted": {"running", "limited", "failed", "rejected"},
    "completed": set(),
    "limited": set(),
    "failed": set(),
    "rejected": set(),
}
_STAGES = frozenset(
    {
        "plan",
        "gather",
        "assess",
        "synthesize",
        "claims",
        "gaps",
        "hypothesize",
        "critique",
        "task_plan",
        "refine",
        "gate",
        "finish",
    }
)


def canonical_fingerprint(payload: object) -> str:
    """SHA-256 of canonical JSON."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def computation_content_fingerprint(result: dict[str, Any]) -> str:
    """Fingerprint the stored computation output. The request id stays in the body.

    Count outputs (the sorting operations) are covered only when present, so fingerprints
    of results without counts are unchanged.
    """
    body = {
        "result_id": result.get("result_id"),
        "request_id": result.get("request_id"),
        "operation": result.get("operation"),
        "executed": result.get("executed"),
        "status": result.get("status"),
        "errors": result.get("errors"),
        "samples": result.get("samples"),
        "numeric": result.get("numeric"),
        "symbolic": result.get("symbolic"),
    }
    if "counts" in result:
        body["counts"] = result.get("counts")
    return canonical_fingerprint(body)


class _SerializingSessionFactory:
    """Hold a process-local lock for the lifetime of each session context."""

    def __init__(self, factory: sessionmaker[Session], lock: threading.RLock) -> None:
        self._factory = factory
        self._lock = lock

    @property
    def kw(self) -> dict[str, Any]:
        """Expose the underlying sessionmaker bind kwargs (SQLAlchemy ``sessionmaker.kw``)."""
        return self._factory.kw

    def begin(self) -> "_LockedSessionContext":
        return _LockedSessionContext(self._factory.begin(), self._lock)

    def __call__(self, *args: Any, **kwargs: Any) -> "_LockedSessionContext":
        return _LockedSessionContext(self._factory(*args, **kwargs), self._lock)


class _LockedSessionContext:
    def __init__(self, session_cm: Any, lock: threading.RLock) -> None:
        self._session_cm = session_cm
        self._lock = lock
        self._entered = False

    def __enter__(self) -> Any:
        self._lock.acquire()
        self._entered = True
        return self._session_cm.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        try:
            return self._session_cm.__exit__(exc_type, exc, tb)
        finally:
            if self._entered:
                self._entered = False
                self._lock.release()


class ResearchRunRepository:
    """Persist research runs through an injected SQLAlchemy session factory."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        *,
        backend_label: str,
        lock: threading.RLock | None = None,
    ) -> None:
        self._lock = lock if lock is not None else threading.RLock()
        # Serialize SQLite session entry across concurrent RunManager workers.
        self.session_factory = _SerializingSessionFactory(session_factory, self._lock)
        self.backend_label = backend_label

    def create_run(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Insert a running research run, or return the same run on an exact retry."""
        record = _validate_new_run(raw)
        try:
            with self.session_factory.begin() as session:
                existing = session.get(ResearchRunRow, record["run_id"])
                if existing is not None:
                    if not _same_run(existing, record):
                        raise FingerprintConflict("Research run fingerprint does not match the stored run")
                    return _run_dump(existing, replayed=True)
                now = _now()
                row = ResearchRunRow(
                    run_id=record["run_id"],
                    question=record["question"],
                    configuration=record["configuration"],
                    configuration_fingerprint=record["configuration_fingerprint"],
                    lifecycle="running",
                    stage=record["stage"],
                    schema_version=RESEARCH_RUN_SCHEMA_VERSION,
                    workflow_version=record["workflow_version"],
                    checkpoint_id=None,
                    checkpoint_schema_version=None,
                    stop_reason=None,
                    failure_reason=None,
                    provenance=record["provenance"],
                    created_at=now,
                    updated_at=now,
                    completed_at=None,
                )
                session.add(row)
                session.flush()
                return _run_dump(row, replayed=False)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def list_runs(self, *, lifecycles: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
        """Return runs, optionally limited to lifecycles. Read-only; no row is created or changed."""
        if lifecycles is not None:
            unknown = [name for name in lifecycles if name not in LIFECYCLES]
            if unknown:
                raise LifecycleError("Lifecycle is not recognized")
        try:
            with self.session_factory() as session:
                statement = select(ResearchRunRow).order_by(ResearchRunRow.created_at, ResearchRunRow.run_id)
                if lifecycles is not None:
                    statement = statement.where(ResearchRunRow.lifecycle.in_(lifecycles))
                return [_run_dump(row, replayed=False) for row in session.scalars(statement)]
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Return one run. A missing id is an error."""
        _require_run_id(run_id)
        try:
            with self.session_factory() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                return _run_dump(row, replayed=False)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def transition_run(
        self,
        run_id: str,
        lifecycle: str,
        *,
        stage: str | None = None,
        stop_reason: str | None = None,
    ) -> dict[str, Any]:
        """Move a run through an allowed lifecycle edge."""
        _require_run_id(run_id)
        if lifecycle not in LIFECYCLES:
            raise LifecycleError("Lifecycle is not recognized")
        if stage is not None and stage not in _STAGES:
            raise PayloadInvalid("Workflow stage is not recognized")
        if stop_reason is not None:
            _require_text(stop_reason, "stop reason")
        try:
            with self.session_factory.begin() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                replayed = _apply_lifecycle(row, lifecycle, stage, stop_reason)
                session.flush()
                return _run_dump(row, replayed=replayed)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def upsert_hypothesis(self, run_id: str, hypothesis: dict[str, Any], *, task_id: str | None = None) -> dict[str, Any]:
        """Store a hypothesis without changing its established flag."""
        parsed = _validate_hypothesis(run_id, hypothesis, task_id)
        return self._upsert(run_id, lambda session: _write_hypothesis(session, parsed))

    def replace_hypotheses(self, run_id: str, hypotheses: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Replace the run's hypothesis rows with the active set (superseded revisions are dropped)."""
        _require_run_id(run_id)
        parsed_rows = [_validate_hypothesis(run_id, item, None) for item in hypotheses]
        keep = {row["hypothesis_id"] for row in parsed_rows}

        def _write(session: Session) -> list[dict[str, Any]]:
            existing = session.scalars(select(ResearchHypothesisRow).where(ResearchHypothesisRow.run_id == run_id)).all()
            for row in existing:
                if row.hypothesis_id not in keep:
                    links = session.scalars(
                        select(ResearchProvenanceLinkRow).where(
                            ResearchProvenanceLinkRow.run_id == run_id,
                            ResearchProvenanceLinkRow.artifact_type == "hypothesis",
                            ResearchProvenanceLinkRow.artifact_id == row.hypothesis_id,
                        )
                    ).all()
                    for link in links:
                        session.delete(link)
                    session.delete(row)
            session.flush()
            stored: list[dict[str, Any]] = []
            for parsed in parsed_rows:
                stored.append(_write_hypothesis(session, parsed))
            return stored

        return self._upsert(run_id, _write)

    def upsert_specification(
        self,
        run_id: str,
        specification: dict[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a specification. A different fingerprint for the same id is a conflict."""
        parsed = _validate_specification(run_id, specification, task_id)
        return self._upsert(run_id, lambda session: _write_specification(session, parsed))

    def upsert_computation(self, run_id: str, result: dict[str, Any], *, task_id: str | None = None) -> dict[str, Any]:
        """Store a C1 or C2 result, including a failed result."""
        parsed = _validate_computation(run_id, result, task_id)
        return self._upsert(run_id, lambda session: _write_computation(session, parsed))

    def upsert_evaluation(self, run_id: str, result: dict[str, Any], *, task_id: str | None = None) -> dict[str, Any]:
        """Store a C4 result and require its specification to belong to the same run."""
        parsed = _validate_evaluation(run_id, result, task_id)
        return self._upsert(run_id, lambda session: _write_evaluation(session, parsed))

    def record_hypothesis_and_specification(
        self,
        run_id: str,
        hypothesis: dict[str, Any],
        specification: dict[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Write a hypothesis and a specification in one transaction."""
        parsed_hypothesis = _validate_hypothesis(run_id, hypothesis, task_id)
        parsed_specification = _validate_specification(run_id, specification, task_id)

        def write(session: Session) -> dict[str, Any]:
            stored_hypothesis = _write_hypothesis(session, parsed_hypothesis)
            stored_specification = _write_specification(session, parsed_specification)
            return {"hypothesis": stored_hypothesis, "specification": stored_specification}

        return self._upsert(run_id, write)

    def record_computation_with_provenance(
        self,
        run_id: str,
        result: dict[str, Any],
        *,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Write a computation and its provenance link in one transaction."""
        parsed = _validate_computation(run_id, result, task_id)
        link = {
            "run_id": run_id,
            "artifact_type": "computation",
            "artifact_id": parsed["result_id"],
            "relation": "produced",
            "source_type": "run",
            "source_id": run_id,
            "fingerprint": parsed["content_fingerprint"],
        }

        def write(session: Session) -> dict[str, Any]:
            stored = _write_computation(session, parsed)
            _write_link(session, link)
            stored["provenance_recorded"] = True
            return stored

        return self._upsert(run_id, write)

    def list_artifacts(self, run_id: str) -> dict[str, Any]:
        """Return the artifacts stored for one run."""
        _require_run_id(run_id)
        try:
            with self.session_factory() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                return _artifact_dump(session, run_id)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def get_artifact(self, run_id: str, artifact_type: str, artifact_id: str) -> dict[str, Any]:
        """Return one artifact. The type selects the table."""
        _require_run_id(run_id)
        if artifact_type not in ARTIFACT_TYPES:
            raise PayloadInvalid("Artifact type is not supported")
        try:
            with self.session_factory() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                found = _find_artifact(session, run_id, artifact_type, artifact_id)
                if found is None:
                    raise RecordNotFound("Artifact was not found")
                return found
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def save_checkpoint(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Store a checkpoint that has already been validated by the caller."""
        parsed = _validate_checkpoint_row(payload)
        try:
            with self.session_factory.begin() as session:
                run = session.get(ResearchRunRow, parsed["run_id"])
                if run is None:
                    raise RecordNotFound("Research run was not found")
                replayed = _store_checkpoint_in_session(session, run, parsed)
                session.flush()
                return {"run_id": parsed["run_id"], "checkpoint_id": parsed["checkpoint_id"], "replayed": replayed}
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def load_checkpoint(self, run_id: str, checkpoint_id: str) -> dict[str, Any]:
        """Return a stored checkpoint payload."""
        _require_run_id(run_id)
        if _CHECKPOINT_ID.fullmatch(checkpoint_id) is None:
            raise PayloadInvalid("Checkpoint id is invalid")
        try:
            with self.session_factory() as session:
                row = session.get(ResearchCheckpointRow, (run_id, checkpoint_id))
                if row is None:
                    raise RecordNotFound("Checkpoint was not found")
                return dict(row.payload)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def has_decision(self, run_id: str, decision_id: str) -> bool:
        try:
            with self.session_factory() as session:
                return session.get(ResearchCheckpointDecisionRow, (run_id, decision_id)) is not None
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def note_decision(self, run_id: str, decision_id: str, *, action_id: str | None = None, action_type: str | None = None) -> None:
        if _DECISION_ID.fullmatch(decision_id) is None:
            raise PayloadInvalid("Decision id is invalid")
        _require_run_id(run_id)
        try:
            with self.session_factory.begin() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                _write_decision(
                    session,
                    run_id,
                    {"decision_id": decision_id, "action_id": action_id, "action_type": action_type},
                )
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def save_manifest(self, run_id: str, manifest: dict[str, Any]) -> dict[str, Any]:
        """Store one manifest. The same fingerprint replays; a different one conflicts."""
        _require_run_id(run_id)
        body, fingerprint = _validated_manifest_parts(run_id, manifest)
        try:
            with self.session_factory.begin() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                replayed = _apply_manifest(row, body, fingerprint)
                session.flush()
                return {"run_id": run_id, "fingerprint": fingerprint, "manifest": body, "replayed": replayed}
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def get_manifest(self, run_id: str) -> dict[str, Any]:
        """Return the stored manifest. A missing manifest is an error."""
        _require_run_id(run_id)
        try:
            with self.session_factory() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                if row.manifest is None or row.manifest_fingerprint is None:
                    raise RecordNotFound("Manifest is missing")
                return {
                    "run_id": run_id,
                    "schema_version": row.manifest.get("schema_version"),
                    "fingerprint": row.manifest_fingerprint,
                    "manifest": dict(row.manifest),
                }
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def save_resumable_boundary(
        self,
        run_id: str,
        manifest: dict[str, Any],
        checkpoint: dict[str, Any],
        lifecycle: str,
        stage: str,
        stop_reason: str | None,
        hypotheses: list[dict[str, Any]] | None = None,
        event: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Write the manifest, hypotheses, checkpoint, and lifecycle in one transaction."""
        _require_run_id(run_id)
        body, fingerprint = _validated_manifest_parts(run_id, manifest)
        parsed_checkpoint = _validate_checkpoint_row(checkpoint)
        if parsed_checkpoint["run_id"] != run_id:
            raise PayloadInvalid("Checkpoint run id does not match")
        parsed_hypotheses = [
            _validate_hypothesis(run_id, hypothesis_for_storage(item, index), None)
            for index, item in enumerate(hypotheses or [])
            if isinstance(item, dict)
        ]
        try:
            with self.session_factory.begin() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                for parsed in parsed_hypotheses:
                    _write_hypothesis(session, parsed)
                manifest_replayed = _apply_manifest(row, body, fingerprint)
                checkpoint_replayed = _store_checkpoint_in_session(session, row, parsed_checkpoint)
                lifecycle_replayed = _apply_lifecycle(row, lifecycle, stage, stop_reason)
                if event is not None:
                    _insert_event(session, run_id, event)
                session.flush()
                return {
                    "run_id": run_id,
                    "fingerprint": fingerprint,
                    "manifest_replayed": manifest_replayed,
                    "checkpoint_replayed": checkpoint_replayed,
                    "lifecycle_replayed": lifecycle_replayed,
                }
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def settle_resumed_lifecycle(
        self,
        run_id: str,
        lifecycle: str,
        *,
        stage: str | None,
        stop_reason: str | None,
        fingerprint: str | None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a resumed terminal lifecycle and keep the prior interruption."""
        _require_run_id(run_id)
        if lifecycle not in LIFECYCLES:
            raise LifecycleError("Lifecycle is not recognized")
        if stage is not None and stage not in _STAGES:
            raise PayloadInvalid("Workflow stage is not recognized")
        if fingerprint is not None and _FINGERPRINT.fullmatch(fingerprint) is None:
            raise PayloadInvalid("Event fingerprint is invalid")
        body = dict(payload or {})
        _reject_secrets(body)
        try:
            with self.session_factory.begin() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                prior = {"lifecycle": row.lifecycle, "stage": row.stage, "stop_reason": row.stop_reason}
                if lifecycle != row.lifecycle and lifecycle not in _TRANSITIONS[row.lifecycle]:
                    if row.lifecycle not in {"interrupted", "paused"} or lifecycle not in _TRANSITIONS["running"]:
                        raise LifecycleError("Lifecycle transition is not allowed")
                    _remember_lifecycle(row, prior)
                    _apply_lifecycle(row, "running", stage=row.stage, stop_reason=prior["stop_reason"])
                elif row.lifecycle in {"interrupted", "paused"} and lifecycle != row.lifecycle:
                    _remember_lifecycle(row, prior)
                _apply_lifecycle(row, lifecycle, stage, stop_reason)
                event_payload = dict(body)
                event_payload.update(
                    {
                        "prior_lifecycle": prior["lifecycle"],
                        "prior_stage": prior["stage"],
                        "prior_stop_reason": prior["stop_reason"],
                    }
                )
                event = _insert_event(
                    session,
                    run_id,
                    {
                        "event_type": "resume",
                        "status": "resumed",
                        "fingerprint": fingerprint,
                        "payload": event_payload,
                    },
                )
                session.flush()
                stored = _run_dump(row, replayed=False)
                stored["event_id"] = event.event_id
                return stored
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def record_terminal_run(
        self,
        run_id: str,
        manifest: dict[str, Any],
        lifecycle: str,
        stage: str,
        stop_reason: str | None,
        event: dict[str, Any],
    ) -> dict[str, Any]:
        """Store a terminal lifecycle and its manifest when no checkpoint is available."""
        _require_run_id(run_id)
        body, fingerprint = _validated_manifest_parts(run_id, manifest)
        try:
            with self.session_factory.begin() as session:
                row = session.get(ResearchRunRow, run_id)
                if row is None:
                    raise RecordNotFound("Research run was not found")
                _apply_manifest(row, body, fingerprint)
                _apply_lifecycle(row, lifecycle, stage, stop_reason)
                _insert_event(session, run_id, event)
                session.flush()
                return _run_dump(row, replayed=False)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def record_event(
        self,
        run_id: str,
        event_type: str,
        status: str,
        *,
        fingerprint: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one event. The same computation intent fingerprint replays."""
        _require_run_id(run_id)
        if event_type not in _EVENT_TYPES:
            raise PayloadInvalid("Event type is invalid")
        if not isinstance(status, str) or not status.strip() or len(status) > 40:
            raise PayloadInvalid("Event status is invalid")
        if fingerprint is not None and _FINGERPRINT.fullmatch(fingerprint) is None:
            raise PayloadInvalid("Event fingerprint is invalid")
        body = payload if isinstance(payload, dict) else {}
        _reject_secrets(body)
        try:
            with self.session_factory.begin() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                if event_type == "computation_intent" and fingerprint is not None:
                    existing = session.scalar(
                        select(ResearchRunEventRow).where(
                            ResearchRunEventRow.run_id == run_id,
                            ResearchRunEventRow.event_type == event_type,
                            ResearchRunEventRow.fingerprint == fingerprint,
                        )
                    )
                    if existing is not None:
                        return _event_dump(existing, replayed=True)
                row = _insert_event(
                    session,
                    run_id,
                    {"event_type": event_type, "status": status, "fingerprint": fingerprint, "payload": body},
                )
                session.flush()
                return _event_dump(row, replayed=False)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def list_events(self, run_id: str) -> list[dict[str, Any]]:
        """Return events for one run in insertion order."""
        _require_run_id(run_id)
        try:
            with self.session_factory() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                rows = session.scalars(
                    select(ResearchRunEventRow)
                    .where(ResearchRunEventRow.run_id == run_id)
                    .order_by(ResearchRunEventRow.sequence, ResearchRunEventRow.created_at, ResearchRunEventRow.event_id)
                ).all()
                return [_event_dump(row, replayed=False) for row in rows]
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def store_computation_result(
        self,
        run_id: str,
        result: dict[str, Any],
        *,
        intent_fingerprint: str,
        task_id: str | None = None,
    ) -> dict[str, Any]:
        """Store a finished computation and its result event in one transaction."""
        parsed = _validate_computation(run_id, result, task_id)
        if _FINGERPRINT.fullmatch(intent_fingerprint) is None:
            raise PayloadInvalid("Event fingerprint is invalid")
        link = {
            "run_id": run_id,
            "artifact_type": "computation",
            "artifact_id": parsed["result_id"],
            "relation": "produced",
            "source_type": "run",
            "source_id": run_id,
            "fingerprint": parsed["content_fingerprint"],
        }

        def write(session: Session) -> dict[str, Any]:
            stored = _write_computation(session, parsed)
            _write_link(session, link)
            existing_event = session.scalar(
                select(ResearchRunEventRow).where(
                    ResearchRunEventRow.run_id == run_id,
                    ResearchRunEventRow.event_type == "computation_result",
                    ResearchRunEventRow.fingerprint == parsed["content_fingerprint"],
                )
            )
            if existing_event is None:
                count = _event_count(session, run_id)
                event_id = "event-" + hashlib.sha256(
                    f"{run_id}|computation_result|completed|{parsed['content_fingerprint']}|{count}".encode("utf-8")
                ).hexdigest()[:32]
                session.add(
                    ResearchRunEventRow(
                        event_id=event_id,
                        run_id=run_id,
                        event_type="computation_result",
                        status="completed",
                        fingerprint=parsed["content_fingerprint"],
                        payload={"intent_fingerprint": intent_fingerprint, "result_id": parsed["result_id"]},
                        created_at=_now(),
                        sequence=count,
                    )
                )
            stored["provenance_recorded"] = True
            return stored

        return self._upsert(run_id, write)

    def register_stored_artifact(self, record: dict[str, Any], *, event: dict[str, Any] | None = None) -> dict[str, Any]:
        """Store the metadata of artifact bytes already written, and an optional event, in one transaction.

        The same metadata replays. A different declaration for the same id conflicts.
        """
        parsed = validate_stored_artifact(record)
        try:
            with self.session_factory.begin() as session:
                if session.get(ResearchRunRow, parsed["run_id"]) is None:
                    raise RecordNotFound("Research run was not found")
                existing = session.get(ResearchStoredArtifactRow, parsed["artifact_id"])
                if existing is not None:
                    if _declaration(_stored_artifact_dump(existing, replayed=True)) != _declaration(parsed):
                        raise FingerprintConflict("Artifact metadata does not match the stored declaration")
                    return _stored_artifact_dump(existing, replayed=True)
                row = ResearchStoredArtifactRow(**parsed, schema_version=STORED_ARTIFACT_SCHEMA_VERSION, created_at=_now())
                session.add(row)
                if event is not None:
                    _insert_event(session, parsed["run_id"], event)
                session.flush()
                return _stored_artifact_dump(row, replayed=False)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def get_stored_artifact(self, artifact_id: str) -> dict[str, Any]:
        if not isinstance(artifact_id, str) or _STORED_ARTIFACT_ID.fullmatch(artifact_id) is None:
            raise PayloadInvalid("Artifact id is invalid")
        try:
            with self.session_factory() as session:
                row = session.get(ResearchStoredArtifactRow, artifact_id)
                if row is None:
                    raise RecordNotFound("Artifact was not found")
                return _stored_artifact_dump(row, replayed=False)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def list_stored_artifacts(self, run_id: str) -> list[dict[str, Any]]:
        _require_run_id(run_id)
        try:
            with self.session_factory() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                rows = session.scalars(
                    select(ResearchStoredArtifactRow)
                    .where(ResearchStoredArtifactRow.run_id == run_id)
                    .order_by(ResearchStoredArtifactRow.created_at, ResearchStoredArtifactRow.artifact_id)
                ).all()
                return [_stored_artifact_dump(row, replayed=False) for row in rows]
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def stored_artifact_digests(self) -> dict[str, int]:
        """Every registered digest with the number of metadata rows that reference it."""
        try:
            with self.session_factory() as session:
                rows = session.execute(
                    select(ResearchStoredArtifactRow.digest, func.count()).group_by(ResearchStoredArtifactRow.digest)
                ).all()
                return {digest: int(count) for digest, count in rows}
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database read failed") from exc

    def _upsert(self, run_id: str, write) -> dict[str, Any]:
        try:
            with self.session_factory.begin() as session:
                if session.get(ResearchRunRow, run_id) is None:
                    raise RecordNotFound("Research run was not found")
                return write(session)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc


def hypothesis_for_storage(item: dict[str, Any], index: int) -> dict[str, Any]:
    """Copy a graph hypothesis and assign a stable id when the graph omitted one."""
    copied = dict(item)
    if not isinstance(copied.get("hypothesis_id"), str):
        copied["hypothesis_id"] = f"hypothesis-{index + 1:03d}"
    buckets = ("supporting_references", "contradicting_references", "unresolved_references")
    if all(key not in copied for key in buckets):
        record = copied.get("record")
        references = record.get("evidence_references") if isinstance(record, dict) else None
        if isinstance(references, list):
            copied["unresolved_references"] = list(references)
    return copied


def _validated_manifest_parts(run_id: str, manifest: dict[str, Any]) -> tuple[dict[str, Any], str]:
    if not isinstance(manifest, dict):
        raise PayloadInvalid("Manifest is invalid")
    _reject_secrets(manifest)
    body = manifest.get("manifest")
    fingerprint = manifest.get("fingerprint")
    if not isinstance(body, dict) or not isinstance(fingerprint, str) or _FINGERPRINT.fullmatch(fingerprint) is None:
        raise PayloadInvalid("Manifest is invalid")
    if body.get("run_id") != run_id:
        raise PayloadInvalid("Manifest run id does not match")
    if body.get("experiment_execution_budget") != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    if canonical_fingerprint(body) != fingerprint:
        raise PayloadInvalid("Manifest fingerprint does not match its body")
    return body, fingerprint


def _apply_manifest(row: ResearchRunRow, body: dict[str, Any], fingerprint: str) -> bool:
    if row.manifest_fingerprint is None:
        row.manifest = body
        row.manifest_fingerprint = fingerprint
        provenance = dict(row.provenance)
        provenance["manifest_fingerprint"] = fingerprint
        row.provenance = provenance
        row.updated_at = _now()
        return False
    if row.manifest_fingerprint != fingerprint:
        raise FingerprintConflict("Manifest fingerprint does not match the stored manifest")
    return True


def _remember_lifecycle(row: ResearchRunRow, prior: dict[str, Any]) -> None:
    provenance = dict(row.provenance)
    history = list(provenance.get("lifecycle_history") or [])
    history.append(prior)
    provenance["lifecycle_history"] = history
    row.provenance = provenance


def _insert_event(session: Session, run_id: str, event: dict[str, Any]) -> ResearchRunEventRow:
    event_type = event.get("event_type")
    status = event.get("status")
    fingerprint = event.get("fingerprint")
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    if event_type not in _EVENT_TYPES:
        raise PayloadInvalid("Event type is invalid")
    if not isinstance(status, str) or not status.strip() or len(status) > 40:
        raise PayloadInvalid("Event status is invalid")
    if fingerprint is not None and _FINGERPRINT.fullmatch(fingerprint) is None:
        raise PayloadInvalid("Event fingerprint is invalid")
    _reject_secrets(payload)
    _check_event_size(event_type, payload)
    count = _event_count(session, run_id)
    event_id = "event-" + hashlib.sha256(
        f"{run_id}|{event_type}|{status}|{fingerprint}|{count}".encode("utf-8")
    ).hexdigest()[:32]
    if _EVENT_ID.fullmatch(event_id) is None:
        raise PayloadInvalid("Event id is invalid")
    row = ResearchRunEventRow(
        event_id=event_id,
        run_id=run_id,
        event_type=event_type,
        status=status.strip(),
        fingerprint=fingerprint,
        payload=payload,
        created_at=_now(),
        sequence=count,
    )
    session.add(row)
    return row


def _event_count(session: Session, run_id: str) -> int:
    return int(
        session.scalar(select(func.count()).select_from(ResearchRunEventRow).where(ResearchRunEventRow.run_id == run_id))
        or 0
    )


def _check_event_size(event_type: str, payload: dict[str, Any]) -> None:
    if event_type not in OBSERVABILITY_EVENT_TYPES:
        return
    try:
        size = len(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError):
        raise PayloadInvalid("Event payload is not JSON") from None
    if size > MAX_OBSERVABILITY_PAYLOAD_BYTES:
        raise PayloadInvalid("Event payload is too large; reference an artifact by id or digest instead")


def _apply_lifecycle(row: ResearchRunRow, lifecycle: str, stage: str | None, stop_reason: str | None) -> bool:
    if lifecycle not in LIFECYCLES:
        raise LifecycleError("Lifecycle is not recognized")
    if stage is not None and stage not in _STAGES:
        raise PayloadInvalid("Workflow stage is not recognized")
    if lifecycle == row.lifecycle:
        if stop_reason is not None and stop_reason != row.stop_reason:
            raise LifecycleError("A stored lifecycle reason cannot be replaced")
        if stage is not None and row.lifecycle in TERMINAL_LIFECYCLES and stage != row.stage:
            raise LifecycleError("A terminal research run cannot change stage")
        if stage is not None and row.lifecycle not in TERMINAL_LIFECYCLES:
            row.stage = stage
            row.updated_at = _now()
        return True
    if lifecycle not in _TRANSITIONS[row.lifecycle]:
        raise LifecycleError("Lifecycle transition is not allowed")
    row.lifecycle = lifecycle
    if stage is not None:
        row.stage = stage
    row.stop_reason = stop_reason
    row.failure_reason = stop_reason if lifecycle == "failed" else None
    row.updated_at = _now()
    row.completed_at = row.updated_at if lifecycle in TERMINAL_LIFECYCLES else None
    return False


def _store_checkpoint_in_session(session: Session, run: ResearchRunRow, parsed: dict[str, Any]) -> bool:
    if run.lifecycle in TERMINAL_LIFECYCLES:
        raise LifecycleError("A terminal research run cannot take a new checkpoint")
    existing = session.get(ResearchCheckpointRow, (parsed["run_id"], parsed["checkpoint_id"]))
    if existing is not None and existing.fingerprint != parsed["fingerprint"]:
        raise FingerprintConflict("Checkpoint fingerprint does not match the stored checkpoint")
    if existing is None:
        session.add(ResearchCheckpointRow(**parsed))
    run.checkpoint_id = parsed["checkpoint_id"]
    run.checkpoint_schema_version = parsed["schema_version"]
    run.updated_at = _now()
    for decision in parsed["payload"].get("decisions") or []:
        _write_decision(session, parsed["run_id"], decision)
    return existing is not None


def _event_dump(row: ResearchRunEventRow, *, replayed: bool) -> dict[str, Any]:
    return {
        "event_id": row.event_id,
        "run_id": row.run_id,
        "event_type": row.event_type,
        "status": row.status,
        "fingerprint": row.fingerprint,
        "payload": dict(row.payload),
        "created_at": _iso(row.created_at),
        "sequence": row.sequence,
        "replayed": replayed,
    }


def _write_hypothesis(session: Session, parsed: dict[str, Any]) -> dict[str, Any]:
    existing = session.get(ResearchHypothesisRow, (parsed["run_id"], parsed["hypothesis_id"]))
    if existing is not None:
        if existing.content_fingerprint != parsed["content_fingerprint"] or existing.established != parsed["established"]:
            raise FingerprintConflict("Hypothesis fingerprint does not match the stored hypothesis")
        return _hypothesis_dump(existing, replayed=True)
    row = ResearchHypothesisRow(**parsed)
    session.add(row)
    session.flush()
    _write_link(
        session,
        {
            "run_id": parsed["run_id"],
            "artifact_type": "hypothesis",
            "artifact_id": parsed["hypothesis_id"],
            "relation": "part_of",
            "source_type": "run",
            "source_id": parsed["run_id"],
            "fingerprint": parsed["content_fingerprint"],
        },
    )
    return _hypothesis_dump(row, replayed=False)


def _write_specification(session: Session, parsed: dict[str, Any]) -> dict[str, Any]:
    existing = session.get(ResearchSpecificationRow, (parsed["run_id"], parsed["specification_id"]))
    if existing is not None:
        if existing.fingerprint != parsed["fingerprint"]:
            raise FingerprintConflict("Specification fingerprint does not match the stored specification")
        return _specification_dump(existing, replayed=True)
    row = ResearchSpecificationRow(**parsed)
    session.add(row)
    session.flush()
    _write_link(
        session,
        {
            "run_id": parsed["run_id"],
            "artifact_type": "specification",
            "artifact_id": parsed["specification_id"],
            "relation": "part_of",
            "source_type": "run",
            "source_id": parsed["run_id"],
            "fingerprint": parsed["fingerprint"],
        },
    )
    return _specification_dump(row, replayed=False)


def _write_computation(session: Session, parsed: dict[str, Any]) -> dict[str, Any]:
    existing = session.get(ResearchComputationRow, (parsed["run_id"], parsed["result_id"]))
    if existing is not None:
        if existing.content_fingerprint != parsed["content_fingerprint"]:
            raise FingerprintConflict("Computation fingerprint does not match the stored computation")
        return _computation_dump(existing, replayed=True)
    row = ResearchComputationRow(**parsed)
    session.add(row)
    session.flush()
    return _computation_dump(row, replayed=False)


def _write_evaluation(session: Session, parsed: dict[str, Any]) -> dict[str, Any]:
    specification_id = parsed["specification_id"]
    if specification_id is not None:
        spec = session.get(ResearchSpecificationRow, (parsed["run_id"], specification_id))
        if spec is None:
            raise PayloadInvalid("Specification is not part of this research run")
        if parsed["specification_fingerprint"] != spec.fingerprint:
            raise FingerprintConflict("Evaluation specification fingerprint does not match the stored specification")
    existing = session.get(ResearchEvaluationRow, (parsed["run_id"], parsed["result_id"]))
    if existing is not None:
        if existing.result_fingerprint != parsed["result_fingerprint"]:
            raise FingerprintConflict("Evaluation result fingerprint does not match the stored evaluation")
        return _evaluation_dump(existing, replayed=True)
    row = ResearchEvaluationRow(**parsed)
    session.add(row)
    session.flush()
    _write_link(
        session,
        {
            "run_id": parsed["run_id"],
            "artifact_type": "evaluation",
            "artifact_id": parsed["result_id"],
            "relation": "evaluated",
            "source_type": "specification",
            "source_id": specification_id or parsed["run_id"],
            "fingerprint": parsed["result_fingerprint"],
        },
    )
    return _evaluation_dump(row, replayed=False)


def _write_link(session: Session, link: dict[str, Any]) -> None:
    link_id = "prov-" + canonical_fingerprint(link)[:32]
    if session.get(ResearchProvenanceLinkRow, link_id) is not None:
        return
    session.add(ResearchProvenanceLinkRow(link_id=link_id, **link))


def _write_decision(session: Session, run_id: str, decision: dict[str, Any]) -> None:
    decision_id = decision.get("decision_id")
    if not isinstance(decision_id, str):
        return
    if session.get(ResearchCheckpointDecisionRow, (run_id, decision_id)) is not None:
        return
    session.add(
        ResearchCheckpointDecisionRow(
            run_id=run_id,
            decision_id=decision_id,
            action_id=decision.get("action_id"),
            action_type=decision.get("action_type"),
        )
    )


def _validate_new_run(raw: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise PayloadInvalid("Research run is invalid")
    _reject_secrets(raw)
    if raw.get("schema_version", RESEARCH_RUN_SCHEMA_VERSION) != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Research run schema version is not supported")
    run_id = raw.get("run_id")
    _require_run_id(run_id)
    question = raw.get("question")
    _require_text(question, "question")
    configuration = raw.get("configuration")
    if not isinstance(configuration, dict):
        raise PayloadInvalid("Run configuration is invalid")
    _reject_secrets(configuration)
    if configuration.get("experiment_execution_budget", 0) != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    fingerprint = canonical_fingerprint(configuration)
    supplied = raw.get("configuration_fingerprint")
    if supplied is not None and supplied != fingerprint:
        raise FingerprintConflict("Configuration fingerprint does not match the configuration")
    stage = raw.get("stage")
    if stage is not None and stage not in _STAGES:
        raise PayloadInvalid("Workflow stage is not recognized")
    if raw.get("lifecycle", "running") != "running":
        raise LifecycleError("A new research run starts in the running lifecycle")
    provenance = raw.get("provenance") or {
        "store": "research-run",
        "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "workflow_version": RESEARCH_WORKFLOW_VERSION,
    }
    if not isinstance(provenance, dict):
        raise PayloadInvalid("Run provenance is invalid")
    _reject_secrets(provenance)
    workflow_version = raw.get("workflow_version", RESEARCH_WORKFLOW_VERSION)
    if not isinstance(workflow_version, str) or not workflow_version.strip():
        raise PayloadInvalid("Workflow version is invalid")
    return {
        "run_id": run_id,
        "question": question.strip(),
        "configuration": configuration,
        "configuration_fingerprint": fingerprint,
        "stage": stage,
        "workflow_version": workflow_version.strip(),
        "provenance": provenance,
    }


def _validate_hypothesis(run_id: str, hypothesis: dict[str, Any], task_id: str | None) -> dict[str, Any]:
    _require_run_id(run_id)
    if not isinstance(hypothesis, dict):
        raise PayloadInvalid("Hypothesis is invalid")
    _reject_secrets(hypothesis)
    if hypothesis.get("schema_version", RESEARCH_RUN_SCHEMA_VERSION) != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Hypothesis schema version is not supported")
    hypothesis_id = hypothesis.get("hypothesis_id")
    if not isinstance(hypothesis_id, str) or _HYPOTHESIS_ID.fullmatch(hypothesis_id) is None:
        raise PayloadInvalid("Hypothesis id is invalid")
    kind = hypothesis.get("kind")
    if kind not in {"proposed", "established"}:
        raise PayloadInvalid("Hypothesis kind is invalid")
    established = hypothesis.get("established")
    if not isinstance(established, bool) or (kind == "proposed" and established) or (kind == "established" and not established):
        raise PayloadInvalid("Hypothesis status is inconsistent")
    record = hypothesis.get("record")
    if not isinstance(record, dict):
        raise PayloadInvalid("Hypothesis record is invalid")
    _reject_secrets(record)
    return {
        "run_id": run_id,
        "hypothesis_id": hypothesis_id,
        "task_id": _optional_task(task_id or hypothesis.get("task_id")),
        "kind": kind,
        "established": established,
        "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "supporting_references": _references(hypothesis.get("supporting_references")),
        "contradicting_references": _references(hypothesis.get("contradicting_references")),
        "unresolved_references": _references(hypothesis.get("unresolved_references")),
        "content_fingerprint": canonical_fingerprint(
            {
                "hypothesis_id": hypothesis_id,
                "kind": kind,
                "established": established,
                "record": record,
            }
        ),
        "payload": hypothesis,
    }


def _validate_specification(run_id: str, specification: dict[str, Any], task_id: str | None) -> dict[str, Any]:
    _require_run_id(run_id)
    if not isinstance(specification, dict):
        raise PayloadInvalid("Specification is invalid")
    _reject_secrets(specification)
    if specification.get("schema_version") != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Specification schema version is not supported")
    specification_id = specification.get("specification_id")
    if not isinstance(specification_id, str) or _SPEC_ID.fullmatch(specification_id) is None:
        raise PayloadInvalid("Specification id is invalid")
    reproducibility = specification.get("reproducibility")
    if not isinstance(reproducibility, dict):
        raise PayloadInvalid("Specification fingerprint is missing")
    fingerprint = reproducibility.get("fingerprint")
    if not isinstance(fingerprint, str) or _FINGERPRINT.fullmatch(fingerprint) is None:
        raise PayloadInvalid("Specification fingerprint is invalid")
    if specification.get("executed") is not False:
        raise PayloadInvalid("A specification does not record execution")
    for key in ("template_id", "template_version", "operation", "operation_version"):
        if not isinstance(specification.get(key), str) or not specification[key].strip():
            raise PayloadInvalid("Specification version field is invalid")
    return {
        "run_id": run_id,
        "specification_id": specification_id,
        "task_id": _optional_task(task_id or specification.get("task_id")),
        "fingerprint": fingerprint,
        "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "template_id": specification["template_id"],
        "template_version": specification["template_version"],
        "operation": specification["operation"],
        "operation_version": specification["operation_version"],
        "executed": False,
        "payload": specification,
    }


def _validate_computation(run_id: str, result: dict[str, Any], task_id: str | None) -> dict[str, Any]:
    _require_run_id(run_id)
    if not isinstance(result, dict):
        raise PayloadInvalid("Computation result is invalid")
    _reject_secrets(result)
    if result.get("schema_version") != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Computation schema version is not supported")
    result_id = result.get("result_id")
    request_id = result.get("request_id")
    if not isinstance(result_id, str) or _RESULT_ID.fullmatch(result_id) is None:
        raise PayloadInvalid("Computation result id is invalid")
    if not isinstance(request_id, str) or not request_id.strip():
        raise PayloadInvalid("Computation request id is invalid")
    operation = result.get("operation")
    if operation not in _COMPUTATION_OPERATIONS:
        raise PayloadInvalid("Computation operation is not supported")
    if computation_identity_problem(result) is not None:
        raise PayloadInvalid("Computation identity does not match its operation")
    executed = result.get("executed")
    status = result.get("status")
    if not isinstance(executed, bool) or status not in _COMPUTATION_STATUS:
        raise PayloadInvalid("Computation status is invalid")
    if status == "completed" and executed is not True:
        raise PayloadInvalid("A completed computation must have executed")
    errors = result.get("errors")
    if not isinstance(errors, list):
        raise PayloadInvalid("Computation errors are invalid")
    version = None
    provenance = result.get("provenance")
    if isinstance(provenance, dict):
        candidate = provenance.get("simulator_version")
        if isinstance(candidate, str):
            version = candidate
    return {
        "run_id": run_id,
        "result_id": result_id,
        "task_id": _optional_task(task_id or result.get("task_id")),
        "request_id": request_id,
        "operation": operation,
        "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "simulator_version": version,
        "executed": executed,
        "status": status,
        "content_fingerprint": computation_content_fingerprint(result),
        "errors": errors,
        "payload": result,
    }


def _validate_evaluation(run_id: str, result: dict[str, Any], task_id: str | None) -> dict[str, Any]:
    _require_run_id(run_id)
    if not isinstance(result, dict):
        raise PayloadInvalid("Evaluation result is invalid")
    _reject_secrets(result)
    if result.get("schema_version") != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Evaluation schema version is not supported")
    result_id = result.get("result_id")
    if (
        not isinstance(result_id, str)
        or _RESULT_ID.fullmatch(result_id) is None
        or result_prefix(result_id) != EVALUATION_RESULT_PREFIX
    ):
        raise PayloadInvalid("Evaluation result id is invalid")
    executed = result.get("executed")
    status = result.get("status")
    if not isinstance(executed, bool) or status not in _EVALUATION_STATUS:
        raise PayloadInvalid("Evaluation status is invalid")
    if status == "completed" and executed is not True:
        raise PayloadInvalid("A completed evaluation must have executed")
    if result.get("hypothesis_confirmation") not in (None, False) or result.get("hypothesis_established") not in (None, False):
        raise PayloadInvalid("An evaluation cannot establish a hypothesis")
    if result.get("experiment_execution_budget") not in (None, 0) or result.get("baseline_is_ground_truth") not in (None, False):
        raise PayloadInvalid("Evaluation flags are overstated")
    fingerprints = (
        result.get("specification_fingerprint"),
        result.get("request_fingerprint"),
        result.get("result_fingerprint"),
    )
    if status == "completed":
        if any(not isinstance(item, str) or _FINGERPRINT.fullmatch(item) is None for item in fingerprints):
            raise PayloadInvalid("Evaluation fingerprint is invalid")
        if len(set(fingerprints)) != 3:
            raise PayloadInvalid("Evaluation fingerprints must stay distinct")
    elif any(item is not None for item in fingerprints):
        if any(item is not None and (not isinstance(item, str) or _FINGERPRINT.fullmatch(item) is None) for item in fingerprints):
            raise PayloadInvalid("Evaluation fingerprint is invalid")
    specification_id = result.get("specification_id")
    if specification_id is not None and (not isinstance(specification_id, str) or _SPEC_ID.fullmatch(specification_id) is None):
        raise PayloadInvalid("Specification id is invalid")
    errors = result.get("errors") if isinstance(result.get("errors"), list) else []
    return {
        "run_id": run_id,
        "result_id": result_id,
        "task_id": _optional_task(task_id or result.get("task_id")),
        "specification_id": specification_id,
        "specification_fingerprint": fingerprints[0],
        "request_fingerprint": fingerprints[1],
        "result_fingerprint": fingerprints[2],
        "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "executed": executed,
        "status": status,
        "errors": errors,
        "payload": result,
    }


def _validate_checkpoint_row(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise PayloadInvalid("Checkpoint is invalid")
    _reject_secrets(payload)
    run_id = payload.get("run_id")
    checkpoint_id = payload.get("checkpoint_id")
    _require_run_id(run_id)
    if not isinstance(checkpoint_id, str) or _CHECKPOINT_ID.fullmatch(checkpoint_id) is None:
        raise PayloadInvalid("Checkpoint id is invalid")
    if payload.get("schema_version") != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Checkpoint schema version is not supported")
    fingerprint = payload.get("fingerprint")
    if not isinstance(fingerprint, str) or _FINGERPRINT.fullmatch(fingerprint) is None:
        raise PayloadInvalid("Checkpoint fingerprint is invalid")
    policy = payload.get("policy")
    if isinstance(policy, dict) and policy.get("experiment_execution_budget", 0) != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    return {
        "run_id": run_id,
        "checkpoint_id": checkpoint_id,
        "schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "stage": payload["stage"],
        "lifecycle": payload["lifecycle"],
        "fingerprint": fingerprint,
        "payload": payload,
    }


def _artifact_dump(session: Session, run_id: str) -> dict[str, Any]:
    hypotheses = session.scalars(select(ResearchHypothesisRow).where(ResearchHypothesisRow.run_id == run_id)).all()
    specifications = session.scalars(
        select(ResearchSpecificationRow).where(ResearchSpecificationRow.run_id == run_id)
    ).all()
    computations = session.scalars(select(ResearchComputationRow).where(ResearchComputationRow.run_id == run_id)).all()
    evaluations = session.scalars(select(ResearchEvaluationRow).where(ResearchEvaluationRow.run_id == run_id)).all()
    links = session.scalars(select(ResearchProvenanceLinkRow).where(ResearchProvenanceLinkRow.run_id == run_id)).all()
    checkpoints = session.scalars(select(ResearchCheckpointRow).where(ResearchCheckpointRow.run_id == run_id)).all()
    return {
        "run_id": run_id,
        "hypotheses": [_hypothesis_dump(row, replayed=False) for row in sorted(hypotheses, key=lambda item: item.hypothesis_id)],
        "specifications": [
            _specification_dump(row, replayed=False) for row in sorted(specifications, key=lambda item: item.specification_id)
        ],
        "computations": [_computation_dump(row, replayed=False) for row in sorted(computations, key=lambda item: item.result_id)],
        "evaluations": [_evaluation_dump(row, replayed=False) for row in sorted(evaluations, key=lambda item: item.result_id)],
        "provenance": [
            {
                "link_id": row.link_id,
                "artifact_type": row.artifact_type,
                "artifact_id": row.artifact_id,
                "relation": row.relation,
                "source_type": row.source_type,
                "source_id": row.source_id,
                "fingerprint": row.fingerprint,
            }
            for row in sorted(links, key=lambda item: item.link_id)
        ],
        "checkpoints": [row.checkpoint_id for row in sorted(checkpoints, key=lambda item: item.checkpoint_id)],
    }


def _find_artifact(session: Session, run_id: str, artifact_type: str, artifact_id: str) -> dict[str, Any] | None:
    if artifact_type == "hypothesis":
        row = session.get(ResearchHypothesisRow, (run_id, artifact_id))
        return None if row is None else _hypothesis_dump(row, replayed=False)
    if artifact_type == "specification":
        row = session.get(ResearchSpecificationRow, (run_id, artifact_id))
        return None if row is None else _specification_dump(row, replayed=False)
    if artifact_type == "computation":
        row = session.get(ResearchComputationRow, (run_id, artifact_id))
        return None if row is None else _computation_dump(row, replayed=False)
    if artifact_type == "evaluation":
        row = session.get(ResearchEvaluationRow, (run_id, artifact_id))
        return None if row is None else _evaluation_dump(row, replayed=False)
    row = session.get(ResearchCheckpointRow, (run_id, artifact_id))
    if row is None:
        return None
    return {"run_id": run_id, "checkpoint_id": row.checkpoint_id, "fingerprint": row.fingerprint, "payload": dict(row.payload)}


def _run_dump(row: ResearchRunRow, *, replayed: bool) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "question": row.question,
        "configuration": dict(row.configuration),
        "configuration_fingerprint": row.configuration_fingerprint,
        "lifecycle": row.lifecycle,
        "stage": row.stage,
        "schema_version": row.schema_version,
        "workflow_version": row.workflow_version,
        "checkpoint_id": row.checkpoint_id,
        "checkpoint_schema_version": row.checkpoint_schema_version,
        "stop_reason": row.stop_reason,
        "failure_reason": row.failure_reason,
        "provenance": dict(row.provenance),
        "manifest_fingerprint": row.manifest_fingerprint,
        "manifest": None if row.manifest is None else dict(row.manifest),
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
        "completed_at": _iso(row.completed_at),
        "replayed": replayed,
        "persisted_result_is_scientific_validation": False,
    }


def _hypothesis_dump(row: ResearchHypothesisRow, *, replayed: bool) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "hypothesis_id": row.hypothesis_id,
        "task_id": row.task_id,
        "kind": row.kind,
        "established": bool(row.established),
        "supporting_references": list(row.supporting_references),
        "contradicting_references": list(row.contradicting_references),
        "unresolved_references": list(row.unresolved_references),
        "content_fingerprint": row.content_fingerprint,
        "payload": dict(row.payload),
        "replayed": replayed,
    }


def _specification_dump(row: ResearchSpecificationRow, *, replayed: bool) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "specification_id": row.specification_id,
        "task_id": row.task_id,
        "fingerprint": row.fingerprint,
        "template_id": row.template_id,
        "template_version": row.template_version,
        "operation": row.operation,
        "operation_version": row.operation_version,
        "executed": bool(row.executed),
        "payload": dict(row.payload),
        "replayed": replayed,
    }


def _computation_dump(row: ResearchComputationRow, *, replayed: bool) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "result_id": row.result_id,
        "task_id": row.task_id,
        "request_id": row.request_id,
        "operation": row.operation,
        "simulator_version": row.simulator_version,
        "executed": bool(row.executed),
        "status": row.status,
        "content_fingerprint": row.content_fingerprint,
        "errors": list(row.errors),
        "payload": dict(row.payload),
        "replayed": replayed,
    }


def _evaluation_dump(row: ResearchEvaluationRow, *, replayed: bool) -> dict[str, Any]:
    return {
        "run_id": row.run_id,
        "result_id": row.result_id,
        "task_id": row.task_id,
        "specification_id": row.specification_id,
        "specification_fingerprint": row.specification_fingerprint,
        "request_fingerprint": row.request_fingerprint,
        "result_fingerprint": row.result_fingerprint,
        "executed": bool(row.executed),
        "status": row.status,
        "errors": list(row.errors),
        "payload": dict(row.payload),
        "replayed": replayed,
    }


def _same_run(existing: ResearchRunRow, record: dict[str, Any]) -> bool:
    return (
        existing.question == record["question"]
        and existing.configuration_fingerprint == record["configuration_fingerprint"]
        and existing.workflow_version == record["workflow_version"]
    )


def _require_run_id(run_id: object) -> None:
    if not isinstance(run_id, str) or _RUN_ID.fullmatch(run_id) is None:
        raise PayloadInvalid("Run id is invalid")


def _require_text(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 2000:
        raise PayloadInvalid(f"{label} is invalid")
    _reject_secrets(value)


def _optional_task(task_id: object) -> str | None:
    if task_id is None:
        return None
    if not isinstance(task_id, str) or _TASK_ID.fullmatch(task_id) is None:
        raise PayloadInvalid("Task id is invalid")
    return task_id


def _references(value: object) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise PayloadInvalid("Evidence references are invalid")
    return list(value)


_DECLARED_FIELDS = (
    "run_id",
    "digest",
    "size_bytes",
    "media_type",
    "kind",
    "stage",
    "producer",
    "producer_version",
    "fingerprint",
    "manifest_fingerprint",
    "provenance",
)


def stored_artifact_id(run_id: str, digest: str) -> str:
    """The metadata id of one content digest within one run."""
    return "artifact-" + hashlib.sha256(f"{run_id}|{digest}".encode("utf-8")).hexdigest()[:32]


def validate_stored_artifact(record: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(record, dict):
        raise PayloadInvalid("Artifact metadata is invalid")
    unknown = set(record) - {"artifact_id", *_DECLARED_FIELDS}
    if unknown:
        raise PayloadInvalid("Artifact metadata has an unknown field")
    _reject_secrets(record)
    run_id = record.get("run_id")
    _require_run_id(run_id)
    digest = record.get("digest")
    if not isinstance(digest, str) or _FINGERPRINT.fullmatch(digest) is None:
        raise PayloadInvalid("Artifact digest is invalid")
    if record.get("artifact_id") != stored_artifact_id(run_id, digest):
        raise PayloadInvalid("Artifact id does not match its run and digest")
    size = record.get("size_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise PayloadInvalid("Artifact size is invalid")
    if record.get("media_type") not in STORED_MEDIA_TYPES:
        raise PayloadInvalid("Artifact media type is not supported")
    if record.get("kind") not in STORED_ARTIFACT_KINDS:
        raise PayloadInvalid("Artifact kind is not supported")
    stage = record.get("stage")
    if stage is not None and (not isinstance(stage, str) or _ARTIFACT_STAGE.fullmatch(stage) is None):
        raise PayloadInvalid("Artifact stage is invalid")
    producer = record.get("producer")
    if not isinstance(producer, str) or _PRODUCER.fullmatch(producer) is None:
        raise PayloadInvalid("Artifact producer is invalid")
    version = record.get("producer_version")
    if version is not None and (not isinstance(version, str) or _PRODUCER_VERSION.fullmatch(version) is None):
        raise PayloadInvalid("Artifact producer version is invalid")
    for key in ("fingerprint", "manifest_fingerprint"):
        value = record.get(key)
        if value is not None and (not isinstance(value, str) or _FINGERPRINT.fullmatch(value) is None):
            raise PayloadInvalid("Artifact fingerprint is invalid")
    return {
        "artifact_id": record["artifact_id"],
        "run_id": run_id,
        "digest": digest,
        "size_bytes": size,
        "media_type": record["media_type"],
        "kind": record["kind"],
        "stage": stage,
        "producer": producer,
        "producer_version": version,
        "fingerprint": record.get("fingerprint"),
        "manifest_fingerprint": record.get("manifest_fingerprint"),
        "provenance": _provenance_references(record.get("provenance")),
    }


def _provenance_references(value: object) -> list[dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or len(value) > _MAX_PROVENANCE:
        raise PayloadInvalid("Artifact provenance is invalid")
    references = []
    for item in value:
        if not isinstance(item, dict) or not set(item) <= {"type", "id", "fingerprint"}:
            raise PayloadInvalid("Artifact provenance is invalid")
        kind, identifier, fingerprint = item.get("type"), item.get("id"), item.get("fingerprint")
        if not isinstance(kind, str) or _PROVENANCE_TYPE.fullmatch(kind) is None:
            raise PayloadInvalid("Artifact provenance is invalid")
        if not isinstance(identifier, str) or _PROVENANCE_ID.fullmatch(identifier) is None:
            raise PayloadInvalid("Artifact provenance is invalid")
        if fingerprint is not None and (not isinstance(fingerprint, str) or _FINGERPRINT.fullmatch(fingerprint) is None):
            raise PayloadInvalid("Artifact provenance is invalid")
        references.append({"type": kind, "id": identifier, "fingerprint": fingerprint})
    return references


def _declaration(parsed: dict[str, Any]) -> dict[str, Any]:
    return {key: parsed[key] for key in _DECLARED_FIELDS}


def _stored_artifact_dump(row: ResearchStoredArtifactRow, *, replayed: bool) -> dict[str, Any]:
    declaration = {key: getattr(row, key) for key in _DECLARED_FIELDS}
    declaration["provenance"] = [dict(item) for item in row.provenance]
    return {
        "artifact_id": row.artifact_id,
        **declaration,
        "schema_version": row.schema_version,
        "created_at": _iso(row.created_at),
        "replayed": replayed,
    }


def _reject_secrets(value: object) -> None:
    if contains_known_secret(value):
        raise PayloadInvalid("Persisted record contains a forbidden value")
    _reject_secret_shapes(value)


def _reject_secret_shapes(value: object) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str) or key.lower() in _SECRET_KEYS or key.lower().endswith("_path"):
                raise PayloadInvalid("Persisted record contains a forbidden field")
            _reject_secret_shapes(item)
        return
    if isinstance(value, list):
        for item in value:
            _reject_secret_shapes(item)
        return
    if isinstance(value, str):
        lowered = value.lower()
        if any(marker in lowered for marker in _SECRET_MARKERS):
            raise PayloadInvalid("Persisted record contains a forbidden value")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()
