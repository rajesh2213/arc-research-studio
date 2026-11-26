"""ST-02 first-class research record persistence (schema v3).

Decisions, method-development records, reports and protocol records are stored
as queryable rows with fingerprints verified on load. Checkpoint JSON may still
carry copies until producers stop writing them; the store rows are authoritative
once written.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from persistence.errors import DatabaseWriteError, FingerprintConflict, PayloadInvalid, PersistenceError, RecordNotFound
from persistence.models import (
    FIRST_CLASS_RECORD_SCHEMA_VERSION,
    ResearchDecisionRow,
    ResearchMethodRecordRow,
    ResearchProtocolRecordRow,
    ResearchReportRow,
)
from persistence.repository import _FINGERPRINT, _reject_secrets, _require_run_id, canonical_fingerprint

_ID = __import__("re").compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _require_id(value: object, label: str) -> str:
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise PayloadInvalid(f"{label} is invalid")
    return value


def _validated_payload(payload: dict[str, Any], fingerprint: str | None) -> tuple[dict[str, Any], str]:
    if not isinstance(payload, dict):
        raise PayloadInvalid("Record payload is invalid")
    _reject_secrets(payload)
    computed = canonical_fingerprint(payload)
    if fingerprint is not None:
        if not isinstance(fingerprint, str) or _FINGERPRINT.fullmatch(fingerprint) is None:
            raise PayloadInvalid("Record fingerprint is invalid")
        if fingerprint != computed:
            raise FingerprintConflict("Record fingerprint does not match its payload")
        return dict(payload), fingerprint
    return dict(payload), computed


class FirstClassRecordStore:
    """CRUD for ST-02 tables on an existing SQLAlchemy session factory."""

    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self.session_factory = session_factory

    def upsert_decision(
        self,
        run_id: str,
        *,
        decision_id: str,
        kind: str,
        payload: dict[str, Any],
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        _require_run_id(run_id)
        decision_id = _require_id(decision_id, "decision_id")
        kind = _require_id(kind, "kind")
        body, fp = _validated_payload(payload, fingerprint)
        return self._upsert_run_row(
            ResearchDecisionRow,
            run_id=run_id,
            key_name="decision_id",
            key_value=decision_id,
            fields={"kind": kind, "fingerprint": fp, "payload": body},
            dump=self._decision_dump,
        )

    def upsert_method_record(
        self,
        run_id: str,
        *,
        record_id: str,
        stage: str,
        payload: dict[str, Any],
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        _require_run_id(run_id)
        record_id = _require_id(record_id, "record_id")
        stage = _require_id(stage, "stage")
        body, fp = _validated_payload(payload, fingerprint)
        return self._upsert_run_row(
            ResearchMethodRecordRow,
            run_id=run_id,
            key_name="record_id",
            key_value=record_id,
            fields={"stage": stage, "fingerprint": fp, "payload": body},
            dump=self._method_dump,
        )

    def upsert_report(
        self,
        run_id: str,
        *,
        report_id: str,
        format: str,
        payload: dict[str, Any],
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        _require_run_id(run_id)
        report_id = _require_id(report_id, "report_id")
        format = _require_id(format, "format")
        body, fp = _validated_payload(payload, fingerprint)
        return self._upsert_run_row(
            ResearchReportRow,
            run_id=run_id,
            key_name="report_id",
            key_value=report_id,
            fields={"format": format, "fingerprint": fp, "payload": body},
            dump=self._report_dump,
        )

    def upsert_protocol_record(
        self,
        *,
        protocol_id: str,
        version: str,
        payload: dict[str, Any],
        fingerprint: str | None = None,
    ) -> dict[str, Any]:
        protocol_id = _require_id(protocol_id, "protocol_id")
        version = _require_id(version, "version")
        body, fp = _validated_payload(payload, fingerprint)
        try:
            with self.session_factory.begin() as session:
                row = session.get(ResearchProtocolRecordRow, (protocol_id, version))
                now = _now()
                if row is None:
                    row = ResearchProtocolRecordRow(
                        protocol_id=protocol_id,
                        version=version,
                        fingerprint=fp,
                        payload=body,
                        schema_version=FIRST_CLASS_RECORD_SCHEMA_VERSION,
                        created_at=now,
                        updated_at=now,
                    )
                    session.add(row)
                else:
                    row.fingerprint = fp
                    row.payload = body
                    row.updated_at = now
                session.flush()
                return self._protocol_dump(row)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def list_decisions(self, run_id: str) -> list[dict[str, Any]]:
        return self._list_run_rows(ResearchDecisionRow, run_id, self._decision_dump)

    def list_method_records(self, run_id: str) -> list[dict[str, Any]]:
        return self._list_run_rows(ResearchMethodRecordRow, run_id, self._method_dump)

    def list_reports(self, run_id: str) -> list[dict[str, Any]]:
        return self._list_run_rows(ResearchReportRow, run_id, self._report_dump)

    def get_protocol_record(self, protocol_id: str, version: str) -> dict[str, Any]:
        protocol_id = _require_id(protocol_id, "protocol_id")
        version = _require_id(version, "version")
        with self.session_factory() as session:
            row = session.get(ResearchProtocolRecordRow, (protocol_id, version))
            if row is None:
                raise RecordNotFound("Protocol record was not found")
            stored = self._protocol_dump(row)
        self._verify_payload(stored["payload"], stored["fingerprint"])
        return stored

    def _upsert_run_row(
        self,
        model: type,
        *,
        run_id: str,
        key_name: str,
        key_value: str,
        fields: dict[str, Any],
        dump,
    ) -> dict[str, Any]:
        try:
            with self.session_factory.begin() as session:
                row = session.get(model, (run_id, key_value))
                now = _now()
                if row is None:
                    kwargs = {
                        "run_id": run_id,
                        key_name: key_value,
                        "schema_version": FIRST_CLASS_RECORD_SCHEMA_VERSION,
                        "created_at": now,
                        "updated_at": now,
                        **fields,
                    }
                    row = model(**kwargs)
                    session.add(row)
                else:
                    # Content-addressed identity: newer payloads replace the row and fingerprint.
                    for name, value in fields.items():
                        setattr(row, name, value)
                    row.updated_at = now
                session.flush()
                return dump(row)
        except PersistenceError:
            raise
        except SQLAlchemyError as exc:
            raise DatabaseWriteError("Database write failed") from exc

    def _list_run_rows(self, model: type, run_id: str, dump) -> list[dict[str, Any]]:
        _require_run_id(run_id)
        with self.session_factory() as session:
            rows = list(session.scalars(select(model).where(model.run_id == run_id)))
            items = [dump(row) for row in rows]
        for item in items:
            self._verify_payload(item["payload"], item["fingerprint"])
        return items

    @staticmethod
    def _verify_payload(payload: dict[str, Any], fingerprint: str) -> None:
        if canonical_fingerprint(payload) != fingerprint:
            raise FingerprintConflict("Stored record fingerprint does not match its payload")

    @staticmethod
    def _decision_dump(row: ResearchDecisionRow) -> dict[str, Any]:
        return {
            "run_id": row.run_id,
            "decision_id": row.decision_id,
            "kind": row.kind,
            "fingerprint": row.fingerprint,
            "payload": dict(row.payload),
            "schema_version": row.schema_version,
            "created_at": row.created_at.isoformat(),
            "updated_at": row.updated_at.isoformat(),
        }

    @staticmethod
    def _method_dump(row: ResearchMethodRecordRow) -> dict[str, Any]:
        return {
            "run_id": row.run_id,
            "record_id": row.record_id,
            "stage": row.stage,
            "fingerprint": row.fingerprint,
            "payload": dict(row.payload),
            "schema_version": row.schema_version,
            "created_at": row.created_at.isoformat(),
            "updated_at": row.updated_at.isoformat(),
        }

    @staticmethod
    def _report_dump(row: ResearchReportRow) -> dict[str, Any]:
        return {
            "run_id": row.run_id,
            "report_id": row.report_id,
            "format": row.format,
            "fingerprint": row.fingerprint,
            "payload": dict(row.payload),
            "schema_version": row.schema_version,
            "created_at": row.created_at.isoformat(),
            "updated_at": row.updated_at.isoformat(),
        }

    @staticmethod
    def _protocol_dump(row: ResearchProtocolRecordRow) -> dict[str, Any]:
        return {
            "protocol_id": row.protocol_id,
            "version": row.version,
            "fingerprint": row.fingerprint,
            "payload": dict(row.payload),
            "schema_version": row.schema_version,
            "created_at": row.created_at.isoformat(),
            "updated_at": row.updated_at.isoformat(),
        }


def extract_first_class_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Pull ST-02 candidate records from a checkpoint payload without mutating it."""
    decisions: list[dict[str, Any]] = []
    methods: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    if not isinstance(checkpoint, dict):
        return {"decisions": decisions, "methods": methods, "reports": reports}
    payload = checkpoint.get("payload") if isinstance(checkpoint.get("payload"), dict) else checkpoint
    evidence = payload.get("decision_evidence") if isinstance(payload.get("decision_evidence"), dict) else None
    if evidence is not None:
        decisions.append(
            {
                "decision_id": "decision-evidence",
                "kind": "decision_evidence",
                "payload": dict(evidence),
            }
        )
    for index, item in enumerate(payload.get("decisions") or []):
        if isinstance(item, dict):
            decision_id = item.get("decision_id") or f"decision-{index + 1}"
            decisions.append({"decision_id": str(decision_id), "kind": "approval", "payload": dict(item)})
    method = payload.get("method_development")
    if isinstance(method, dict):
        methods.append(
            {
                "record_id": str(method.get("record_id") or "method-development"),
                "stage": str(method.get("stage") or checkpoint.get("stage") or "method"),
                "payload": dict(method),
            }
        )
    report = payload.get("decision_report")
    if isinstance(report, dict):
        reports.append(
            {
                "report_id": str(report.get("report_id") or "decision-report"),
                "format": str(report.get("format") or "structured"),
                "payload": dict(report),
            }
        )
    return {"decisions": decisions, "methods": methods, "reports": reports}
