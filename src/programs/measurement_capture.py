"""E3.2 — Authoritative runtime measurement capture.

Post-execution only. Reuses E3.1 observation persistence and EvaluationStore.
Does not invent instruments, start Attempts, or alter grants/F4/O3.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.events import ProgramEventStore
from programs.experiments import ExperimentStore, deterministic_event_id
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = "e3.2.runtime_measurement_output.v1"
CAPTURE_KIND = "measurement_capture_operation"
CAPTURE_SCHEMA_VERSION = 1

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_MCOP = re.compile(r"^mcop-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

AUTHORITATIVE_PRODUCER_KINDS = frozenset(
    {
        "runtime_instrument",
        "runtime_tool",
        "authenticated_partner_ingest",
        "attempt_metadata.measurements",
    }
)
NON_AUTHORITATIVE_PRODUCER_KINDS = frozenset(
    {
        "model_generated",
        "llm",
        "estimated",
        "inferred",
        "summarized",
        "simulation_fixture",
        "mock_instrument",
    }
)

CAPTURE_OUTCOMES = frozenset(
    {
        "complete",
        "partial",
        "measurement_unavailable",
        "invalid_output",
        "capture_failed",
        "already_captured",
        "ineligible_execution",
        "unresolved_provenance",
        "producer_unsupported",
    }
)

SUPPORTED_PRODUCERS: list[dict[str, Any]] = [
    {
        "producer_id": "attempt_metadata.runtime_measurement_output",
        "status": "supported",
        "authority": "authoritative_when_provenance_valid",
        "detail": (
            "Reads Attempt.metadata.runtime_measurement_output envelopes "
            f"({CONTRACT_VERSION}) after terminal Attempt status."
        ),
    },
    {
        "producer_id": "attempt_metadata.measurements",
        "status": "supported",
        "authority": "authoritative_when_provenance_valid",
        "detail": (
            "Reads Attempt.metadata.measurements rows that declare an "
            "authoritative producer_kind and sample/artifact identity."
        ),
    },
    {
        "producer_id": "operator_observation",
        "status": "supported_separate_path",
        "authority": "operator_entered",
        "detail": "Operator observations use ExperimentStore.record_observation; not runtime capture.",
    },
    {
        "producer_id": "attempt.metadata.structured_evidence",
        "status": "unsupported_as_measurement",
        "authority": "non_authoritative",
        "detail": "Structured evidence is M6 harvest material, not instrument measurements.",
    },
    {
        "producer_id": "providers.llm / research_graph",
        "status": "unsupported",
        "authority": "model_generated",
        "detail": "LLM prose, citations, and model JSON are not authoritative measurements.",
    },
    {
        "producer_id": "instruments.mock_plate_reader",
        "status": "unsupported_as_attempt_producer",
        "authority": "simulation_fixture_by_default",
        "detail": (
            "Software fixture exists but is not wired into Attempt lifecycle; "
            "default physical_experiment=false. Not integrated as a capture producer."
        ),
    },
    {
        "producer_id": "science.* simulation metrics",
        "status": "unsupported",
        "authority": "model_derived",
        "detail": "Science pack metrics are model/simulation outputs, not measurements.",
    },
    {
        "producer_id": "lab_session / l1_record",
        "status": "unsupported",
        "authority": "reference_only",
        "detail": "M7 reference-only associations; no structured measurement projection.",
    },
]


def new_capture_operation_id() -> str:
    return f"mcop-{uuid.uuid4().hex[:16]}"


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def list_measurement_capture_capabilities() -> dict[str, Any]:
    return {
        "contract_version": CONTRACT_VERSION,
        "producers": list(SUPPORTED_PRODUCERS),
        "authoritative_producer_kinds": sorted(AUTHORITATIVE_PRODUCER_KINDS),
        "non_authoritative_producer_kinds": sorted(NON_AUTHORITATIVE_PRODUCER_KINDS),
        "note": (
            "E3.2 captures only durable Attempt-linked envelopes with authoritative "
            "producer provenance. Missing output yields measurement_unavailable."
        ),
    }


def classify_producer_kind(kind: Any) -> str:
    if not isinstance(kind, str) or not kind.strip():
        return "missing"
    text = kind.strip()
    if text in AUTHORITATIVE_PRODUCER_KINDS:
        return "authoritative"
    if text in NON_AUTHORITATIVE_PRODUCER_KINDS:
        return "non_authoritative"
    return "unknown"


def validate_runtime_measurement_envelope(
    raw: Any,
    *,
    program_id: str,
    experiment_id: str,
    design_version_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    """Validate a producer envelope. Does not persist observations."""
    if raw is None:
        return {
            "status": "measurement_unavailable",
            "observations": [],
            "rejected": [],
            "detail": "No runtime_measurement_output envelope present.",
        }
    if not isinstance(raw, Mapping):
        raise ProgramError(
            "invalid_measurement_output",
            "runtime_measurement_output must be an object",
            fields=["runtime_measurement_output"],
        )
    schema = raw.get("schema_version") or raw.get("contract_version")
    if schema not in {CONTRACT_VERSION, 1, "1"}:
        raise ProgramError(
            "invalid_measurement_output",
            f"unsupported measurement output schema: {schema!r}",
            fields=["schema_version"],
        )
    for field, expected in (
        ("program_id", program_id),
        ("experiment_id", experiment_id),
        ("design_version_id", design_version_id),
        ("attempt_id", attempt_id),
    ):
        got = raw.get(field)
        if got is not None and got != expected:
            raise ProgramError(
                "measurement_provenance_mismatch",
                f"envelope {field} does not match resolved execution context",
                fields=[field],
            )
    producer_id = str(raw.get("producer_id") or raw.get("collector") or "").strip()
    producer_kind = raw.get("producer_kind")
    authority = classify_producer_kind(producer_kind)
    if authority == "non_authoritative":
        return {
            "status": "invalid_output",
            "observations": [],
            "rejected": [
                {
                    "code": "model_or_non_authoritative_producer",
                    "producer_kind": producer_kind,
                    "detail": "Non-authoritative producer values are not captured as runtime measurements.",
                }
            ],
            "detail": "Envelope producer_kind is not authoritative.",
            "producer_id": producer_id or None,
            "producer_kind": producer_kind,
        }
    if authority in {"missing", "unknown"}:
        return {
            "status": "unresolved_provenance",
            "observations": [],
            "rejected": [
                {
                    "code": "missing_or_unknown_producer_kind",
                    "producer_kind": producer_kind,
                    "detail": "Authoritative capture requires a recognised producer_kind.",
                }
            ],
            "detail": "Envelope lacks authoritative producer provenance.",
            "producer_id": producer_id or None,
            "producer_kind": producer_kind,
        }

    rows = raw.get("observations")
    if rows is None:
        rows = raw.get("measurements")
    if rows is None:
        return {
            "status": "measurement_unavailable",
            "observations": [],
            "rejected": [],
            "detail": "Envelope present but contains no observations list.",
            "producer_id": producer_id or None,
            "producer_kind": producer_kind,
        }
    if not isinstance(rows, list):
        raise ProgramError(
            "invalid_measurement_output",
            "observations must be a list",
            fields=["observations"],
        )
    if not rows:
        return {
            "status": "measurement_unavailable",
            "observations": [],
            "rejected": [],
            "detail": "Envelope observations list is empty.",
            "producer_id": producer_id or None,
            "producer_kind": producer_kind,
        }

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_samples: set[tuple[str, str]] = set()
    for index, item in enumerate(rows):
        if not isinstance(item, Mapping):
            rejected.append(
                {
                    "index": index,
                    "code": "malformed_observation",
                    "detail": "observation entry must be an object",
                }
            )
            continue
        row_kind = item.get("producer_kind") or producer_kind
        row_authority = classify_producer_kind(row_kind)
        if row_authority != "authoritative":
            rejected.append(
                {
                    "index": index,
                    "code": "non_authoritative_observation",
                    "producer_kind": row_kind,
                    "detail": "Observation producer_kind is not authoritative.",
                }
            )
            continue
        mid = item.get("measurement_definition_id")
        if not isinstance(mid, str) or not mid.startswith("mdef-"):
            rejected.append(
                {
                    "index": index,
                    "code": "invalid_measurement_definition",
                    "detail": "measurement_definition_id is required",
                }
            )
            continue
        sample_id = item.get("sample_id") or item.get("source_artifact_ref")
        if not isinstance(sample_id, str) or not sample_id.strip():
            rejected.append(
                {
                    "index": index,
                    "code": "missing_sample_identity",
                    "detail": "sample_id or source_artifact_ref is required",
                    "measurement_definition_id": mid,
                }
            )
            continue
        sample_key = (mid, sample_id.strip())
        if sample_key in seen_samples:
            rejected.append(
                {
                    "index": index,
                    "code": "duplicate_sample_id",
                    "detail": "duplicate sample identity within envelope",
                    "measurement_definition_id": mid,
                    "sample_id": sample_id.strip(),
                }
            )
            continue
        seen_samples.add(sample_key)
        if "unit" not in item or item.get("unit") in (None, ""):
            # Numeric unit inference is forbidden; leave for E3.1 validation to reject
            # if the definition requires a unit. Still accept the row for typed validation.
            pass
        accepted.append(
            {
                "measurement_definition_id": mid,
                "value": item.get("value"),
                "unit": item.get("unit"),
                "sample_id": sample_id.strip(),
                "sample_index": int(item.get("sample_index") or index),
                "source_artifact_ref": str(
                    item.get("source_artifact_ref") or sample_id
                ).strip(),
                "observed_at": item.get("observed_at"),
                "producer_id": item.get("producer_id") or producer_id or None,
                "producer_kind": row_kind,
                "measurement_method": item.get("measurement_method")
                or item.get("instrument_id")
                or raw.get("measurement_method"),
                "capture_method": str(
                    item.get("capture_method")
                    or f"e3.2:{producer_id or 'runtime'}"
                )[:200],
                "provider": item.get("provider"),
                "model": item.get("model"),
            }
        )

    if accepted and rejected:
        status = "partial"
    elif accepted:
        status = "complete"
    elif rejected:
        status = "invalid_output"
    else:
        status = "measurement_unavailable"
    return {
        "status": status,
        "observations": accepted,
        "rejected": rejected,
        "detail": None,
        "producer_id": producer_id or None,
        "producer_kind": producer_kind,
        "collector": raw.get("collector") or producer_id or None,
    }


def extract_candidate_rows_from_attempt_metadata(
    meta: Mapping[str, Any],
    *,
    program_id: str,
    experiment_id: str,
    design_version_id: str,
    attempt_id: str,
) -> dict[str, Any]:
    """Locate authoritative measurement rows from Attempt metadata."""
    if "runtime_measurement_output" in meta:
        return validate_runtime_measurement_envelope(
            meta.get("runtime_measurement_output"),
            program_id=program_id,
            experiment_id=experiment_id,
            design_version_id=design_version_id,
            attempt_id=attempt_id,
        )

    # Legacy list form: only rows with authoritative producer_kind + sample identity.
    raw_rows = meta.get("measurements")
    if raw_rows is None:
        # Explicitly do not treat structured_evidence as measurements.
        if meta.get("structured_evidence"):
            return {
                "status": "producer_unsupported",
                "observations": [],
                "rejected": [
                    {
                        "code": "structured_evidence_not_measurement",
                        "detail": "structured_evidence is not an authoritative measurement producer.",
                    }
                ],
                "detail": "No runtime measurement envelope; structured_evidence present but unsupported.",
                "producer_id": "attempt.metadata.structured_evidence",
                "producer_kind": None,
            }
        return {
            "status": "measurement_unavailable",
            "observations": [],
            "rejected": [],
            "detail": "Attempt metadata has no runtime_measurement_output or measurements list.",
            "producer_id": None,
            "producer_kind": None,
        }

    envelope = {
        "schema_version": CONTRACT_VERSION,
        "program_id": program_id,
        "experiment_id": experiment_id,
        "design_version_id": design_version_id,
        "attempt_id": attempt_id,
        "producer_id": "attempt_metadata.measurements",
        "producer_kind": "attempt_metadata.measurements",
        "observations": raw_rows if isinstance(raw_rows, list) else raw_rows,
    }
    # Rows must each declare producer_kind; wrap so missing kinds fail closed.
    if isinstance(raw_rows, list):
        normalized = []
        for item in raw_rows:
            if not isinstance(item, Mapping):
                normalized.append(item)
                continue
            row = dict(item)
            if not row.get("producer_kind"):
                # Fail closed: unmarked legacy rows are not auto-promoted by E3.2.
                row["producer_kind"] = "inferred"
            normalized.append(row)
        envelope["observations"] = normalized
        # If every row was unmarked, treat producer_kind at envelope level as unresolved
        # unless rows supply authoritative kinds after normalization above.
    return validate_runtime_measurement_envelope(
        envelope,
        program_id=program_id,
        experiment_id=experiment_id,
        design_version_id=design_version_id,
        attempt_id=attempt_id,
    )


class MeasurementCaptureService:
    """Durable capture operations over ExperimentStore observations."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        experiments: ExperimentStore,
        evaluations: Any | None = None,
    ) -> None:
        self.programs = programs
        self.experiments = experiments
        self.evaluations = evaluations
        self.events = ProgramEventStore(programs)
        self.root = programs.root / "measurement_captures"
        self.root.mkdir(parents=True, exist_ok=True)

    def bind_evaluations(self, evaluations: Any) -> None:
        self.evaluations = evaluations

    def capabilities(self) -> dict[str, Any]:
        return list_measurement_capture_capabilities()

    def capture_execution(
        self,
        program_id: str,
        experiment_id: str,
        *,
        execution_link_id: str,
        actor: str = "system.e3.2",
        idempotency_key: str | None = None,
        evaluate: bool = False,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        key = self._validate_idem(idempotency_key) if idempotency_key else None
        if key:
            existing = self._idem_lookup(program_id, key)
            if existing is not None:
                return self.get_capture(program_id, existing)

        outcome = self.experiments.get_execution_outcome(
            program_id, experiment_id, execution_link_id
        )
        design_version_id = outcome.get("design_version_id")
        if not design_version_id:
            raise ProgramError(
                "unresolved_provenance",
                "execution link has no design version",
                fields=["design_version_id"],
            )
        if outcome.get("execution_kind") != "attempt":
            op = self._publish_terminal(
                program_id,
                experiment_id=experiment_id,
                execution_link_id=execution_link_id,
                design_version_id=str(design_version_id),
                attempt_id=outcome.get("execution_id"),
                actor=actor,
                idempotency_key=key,
                capture_outcome="producer_unsupported",
                producer_id=str(outcome.get("execution_kind")),
                accepted=[],
                rejected=[
                    {
                        "code": "unsupported_execution_kind",
                        "detail": "Only Attempt-linked executions support E3.2 capture.",
                    }
                ],
                detail=f"execution_kind={outcome.get('execution_kind')} is unsupported",
            )
            return op

        status = outcome.get("status")
        if status not in {"completed", "failed", "cancelled"}:
            op = self._publish_terminal(
                program_id,
                experiment_id=experiment_id,
                execution_link_id=execution_link_id,
                design_version_id=str(design_version_id),
                attempt_id=outcome.get("execution_id"),
                actor=actor,
                idempotency_key=key,
                capture_outcome="ineligible_execution",
                producer_id="attempt",
                accepted=[],
                rejected=[
                    {
                        "code": "ineligible_attempt_state",
                        "status": status,
                        "detail": "Running/prepared Attempts cannot be captured.",
                    }
                ],
                detail=f"attempt status '{status}' is not capture-eligible",
            )
            return op

        attempt_id = str(outcome.get("execution_id"))
        design = self.experiments.get_design_version(
            program_id, experiment_id, str(design_version_id)
        )
        definitions = {
            d["measurement_definition_id"]: d
            for d in (design.get("measurement_definitions") or [])
        }
        if not definitions:
            op = self._publish_terminal(
                program_id,
                experiment_id=experiment_id,
                execution_link_id=execution_link_id,
                design_version_id=str(design_version_id),
                attempt_id=attempt_id,
                actor=actor,
                idempotency_key=key,
                capture_outcome="measurement_unavailable",
                producer_id=None,
                accepted=[],
                rejected=[],
                detail="Design version has no measurement definitions.",
            )
            return op

        meta: dict[str, Any] = {}
        if self.experiments.attempts is not None:
            att = self.experiments.attempts.get_attempt(
                attempt_id, program_id=program_id
            )
            if att.get("program_id") not in (None, program_id) and att.get(
                "program_id"
            ) != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "attempt does not belong to this program",
                    fields=["attempt_id"],
                )
            raw_meta = att.get("metadata")
            if isinstance(raw_meta, dict):
                meta = raw_meta

        parsed = extract_candidate_rows_from_attempt_metadata(
            meta,
            program_id=program_id,
            experiment_id=experiment_id,
            design_version_id=str(design_version_id),
            attempt_id=attempt_id,
        )

        accepted_obs: list[dict[str, Any]] = []
        rejected = list(parsed.get("rejected") or [])
        duplicates: list[dict[str, Any]] = []
        for row in parsed.get("observations") or []:
            mid = row["measurement_definition_id"]
            if mid not in definitions:
                rejected.append(
                    {
                        "code": "unknown_measurement_definition",
                        "measurement_definition_id": mid,
                        "detail": "definition not on pinned design version",
                    }
                )
                continue
            try:
                before = self.experiments.list_observations(
                    program_id,
                    experiment_id,
                    design_version_id=str(design_version_id),
                    measurement_definition_id=mid,
                    execution_link_id=execution_link_id,
                )
                prior_ids = {
                    o["observation_id"]
                    for o in (before.get("observations") or [])
                    if o.get("source_artifact_ref") == row["source_artifact_ref"]
                }
                obs = self.experiments.record_observation(
                    program_id,
                    experiment_id,
                    measurement_definition_id=mid,
                    design_version_id=str(design_version_id),
                    execution_link_id=execution_link_id,
                    raw_value=row.get("value"),
                    unit=row.get("unit"),
                    source_type="attempt_runtime",
                    source_artifact_ref=row["source_artifact_ref"],
                    sample_index=int(row.get("sample_index") or 0),
                    capture_method=row.get("capture_method"),
                    actor=actor,
                    observed_at=row.get("observed_at"),
                    provider=row.get("provider"),
                    model=row.get("model"),
                    allow_runtime_source=True,
                )
                if obs["observation_id"] in prior_ids:
                    duplicates.append(
                        {
                            "observation_id": obs["observation_id"],
                            "measurement_definition_id": mid,
                            "source_artifact_ref": row["source_artifact_ref"],
                        }
                    )
                accepted_obs.append(obs)
            except ProgramError as exc:
                rejected.append(
                    {
                        "code": exc.code,
                        "measurement_definition_id": mid,
                        "detail": str(exc),
                        "fields": list(exc.fields or []),
                        "source_artifact_ref": row.get("source_artifact_ref"),
                    }
                )

        capture_outcome = self._derive_outcome(
            parsed_status=str(parsed.get("status") or "measurement_unavailable"),
            accepted=accepted_obs,
            rejected=rejected,
            duplicates=duplicates,
        )
        evaluation_result = None
        if evaluate and accepted_obs and self.evaluations is not None:
            evaluation_result = self.evaluations.evaluate_experiment_execution(
                program_id,
                experiment_id=experiment_id,
                execution_link_id=execution_link_id,
                design_version_id=str(design_version_id),
                actor=actor,
                idempotency_key=(
                    f"e32-eval:{execution_link_id}:{self._obs_fp(accepted_obs)}"
                    if accepted_obs
                    else None
                ),
            )

        return self._publish_terminal(
            program_id,
            experiment_id=experiment_id,
            execution_link_id=execution_link_id,
            design_version_id=str(design_version_id),
            attempt_id=attempt_id,
            actor=actor,
            idempotency_key=key,
            capture_outcome=capture_outcome,
            producer_id=parsed.get("producer_id"),
            producer_kind=parsed.get("producer_kind"),
            accepted=accepted_obs,
            rejected=rejected,
            duplicates=duplicates,
            detail=parsed.get("detail"),
            evaluation=evaluation_result,
        )

    def get_capture(self, program_id: str, capture_operation_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_op_unlocked(program_id, capture_operation_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_capture_operation",
                    "measurement capture operation was not found",
                    fields=["capture_operation_id"],
                )
            return _public_capture(body)

    def list_captures(
        self,
        program_id: str,
        *,
        experiment_id: str | None = None,
        execution_link_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        limit = max(1, min(int(limit), 500))
        with self.programs._lock:
            rows = []
            root = self._prog_dir(program_id)
            if root.is_dir():
                for path in sorted(root.glob("mcop-*.json"), reverse=True):
                    try:
                        body = read_json_object(path, corrupt_code="corrupt_capture")
                    except ProgramError:
                        continue
                    if experiment_id and body.get("experiment_id") != experiment_id:
                        continue
                    if (
                        execution_link_id
                        and body.get("execution_link_id") != execution_link_id
                    ):
                        continue
                    rows.append(_public_capture(body))
                    if len(rows) >= limit:
                        break
        return {"captures": rows, "count": len(rows)}

    def evaluation_currency(
        self,
        program_id: str,
        experiment_id: str,
        *,
        execution_link_id: str,
    ) -> dict[str, Any]:
        """Whether latest evaluation includes all current observations for the link."""
        self._require_program(program_id)
        listed = self.experiments.list_observations(
            program_id, experiment_id, execution_link_id=execution_link_id
        )
        obs_ids = sorted(
            o["observation_id"]
            for o in (listed.get("observations") or [])
            if o.get("observation_id")
        )
        if self.evaluations is None:
            return {
                "execution_link_id": execution_link_id,
                "observation_ids": obs_ids,
                "current": False,
                "detail": "EvaluationStore unavailable",
            }
        rows = self.evaluations.list_for_synthesis_manifest(
            program_id, experiment_ids=[experiment_id]
        )
        matching = [
            r
            for r in rows
            if r.get("evaluation_type") == "experiment_execution"
            and (r.get("experiment_id") == experiment_id)
        ]
        # Prefer evaluations whose subject matches this execution via manifest.
        best = None
        for item in matching:
            got = self.evaluations.get_evaluation(program_id, item["evaluation_id"])
            version = got["version"]
            manifest = version.get("input_manifest") or {}
            if manifest.get("execution_link_id") != execution_link_id:
                continue
            best = version
            break
        if best is None:
            return {
                "execution_link_id": execution_link_id,
                "observation_ids": obs_ids,
                "current": False if obs_ids else True,
                "detail": "No evaluation version for this execution link",
                "evaluation_version_id": None,
            }
        used = sorted(
            o.get("observation_id")
            for o in (best.get("input_manifest") or {}).get("measurement_observations")
            or []
            if o.get("observation_id")
        )
        current = used == obs_ids
        return {
            "execution_link_id": execution_link_id,
            "observation_ids": obs_ids,
            "evaluation_observation_ids": used,
            "evaluation_version_id": best.get("evaluation_version_id"),
            "input_fingerprint": best.get("input_fingerprint"),
            "current": current,
            "detail": None if current else "Evaluation does not include latest observations",
        }


    def _derive_outcome(
        self,
        *,
        parsed_status: str,
        accepted: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        duplicates: list[dict[str, Any]],
    ) -> str:
        if accepted and not rejected and duplicates and len(duplicates) == len(accepted):
            return "already_captured"
        if accepted and rejected:
            return "partial"
        if accepted and not rejected:
            return "complete"
        if parsed_status in CAPTURE_OUTCOMES:
            return parsed_status
        if rejected:
            return "invalid_output"
        return "measurement_unavailable"

    def _obs_fp(self, observations: list[dict[str, Any]]) -> str:
        ids = sorted(o.get("observation_id") or "" for o in observations)
        return hashlib.sha256(
            json.dumps(ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]

    def _publish_terminal(
        self,
        program_id: str,
        *,
        experiment_id: str,
        execution_link_id: str,
        design_version_id: str,
        attempt_id: str | None,
        actor: str,
        idempotency_key: str | None,
        capture_outcome: str,
        producer_id: str | None,
        accepted: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        detail: str | None = None,
        duplicates: list[dict[str, Any]] | None = None,
        producer_kind: Any = None,
        evaluation: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = _now()
        op_id = new_capture_operation_id()
        body = {
            "kind": CAPTURE_KIND,
            "schema_version": CAPTURE_SCHEMA_VERSION,
            "contract_version": CONTRACT_VERSION,
            "capture_operation_id": op_id,
            "program_id": program_id,
            "experiment_id": experiment_id,
            "execution_link_id": execution_link_id,
            "design_version_id": design_version_id,
            "attempt_id": attempt_id,
            "producer_id": producer_id,
            "producer_kind": producer_kind,
            "capture_outcome": capture_outcome,
            "status": "completed",
            "accepted_count": len(accepted),
            "rejected_count": len(rejected),
            "duplicate_count": len(duplicates or []),
            "observation_ids": [o.get("observation_id") for o in accepted],
            "accepted_observations": [
                {
                    "observation_id": o.get("observation_id"),
                    "measurement_definition_id": o.get("measurement_definition_id"),
                    "validation_status": o.get("validation_status"),
                    "source_artifact_ref": o.get("source_artifact_ref"),
                    "original_value": o.get("original_value"),
                    "original_unit": o.get("original_unit"),
                }
                for o in accepted
            ],
            "rejected": rejected,
            "duplicates": duplicates or [],
            "detail": detail,
            "evaluation_id": (
                (evaluation or {}).get("evaluation") or {}
            ).get("evaluation_id"),
            "evaluation_version_id": (
                (evaluation or {}).get("version") or {}
            ).get("evaluation_version_id"),
            "evaluation_fingerprint": (
                (evaluation or {}).get("version") or {}
            ).get("input_fingerprint"),
            "created_by": actor,
            "created_at": now,
            "completed_at": now,
            "idempotency_key": idempotency_key,
            "verified": False,
            "scientifically_successful": None,
        }
        with self.programs._lock:
            if idempotency_key:
                prior = self._idem_lookup_unlocked(program_id, idempotency_key)
                if prior is not None:
                    existing = self._read_op_unlocked(program_id, prior)
                    if existing is None:
                        raise ProgramError(
                            "idempotency_conflict",
                            "idempotency key maps to missing capture",
                            fields=["idempotency_key"],
                        )
                    return _public_capture(existing)
            atomic_write_json(self._op_path(program_id, op_id), body)
            loaded = self._read_op_unlocked(program_id, op_id)
            if loaded is None or loaded.get("capture_operation_id") != op_id:
                raise ProgramError(
                    "corrupt_capture",
                    "capture operation failed durable publish validation",
                    fields=["capture_operation_id"],
                )
            if idempotency_key:
                self._index_idem_unlocked(program_id, idempotency_key, op_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "measurement_capture_completed",
                event_id=deterministic_event_id(op_id, "measurement_capture_completed"),
                payload={
                    "capture_operation_id": op_id,
                    "experiment_id": experiment_id,
                    "execution_link_id": execution_link_id,
                    "capture_outcome": capture_outcome,
                    "accepted_count": body["accepted_count"],
                    "rejected_count": body["rejected_count"],
                    "observation_ids": body["observation_ids"],
                },
            )
            return _public_capture(body)

    def _prog_dir(self, program_id: str) -> Path:
        path = self.root / program_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _op_path(self, program_id: str, op_id: str) -> Path:
        return self._prog_dir(program_id) / f"{op_id}.json"

    def _idem_path(self, program_id: str) -> Path:
        return self._prog_dir(program_id) / "indexes" / "_idempotency.json"

    def _read_op_unlocked(
        self, program_id: str, op_id: str
    ) -> dict[str, Any] | None:
        if _MCOP.fullmatch(op_id) is None:
            return None
        path = self._op_path(program_id, op_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_capture")

    def _idem_lookup(self, program_id: str, key: str) -> str | None:
        with self.programs._lock:
            return self._idem_lookup_unlocked(program_id, key)

    def _idem_lookup_unlocked(self, program_id: str, key: str) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_capture")
        val = (data.get("capture") or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(self, program_id: str, key: str, op_id: str) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_capture")
            except ProgramError:
                data = {}
        data.setdefault("capture", {})[key] = op_id
        atomic_write_json(path, data)

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _validate_idem(self, key: str) -> str:
        if not isinstance(key, str) or _IDEM.fullmatch(key.strip()) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        return key.strip()


def _public_capture(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "contract_version": body.get("contract_version"),
        "capture_operation_id": body.get("capture_operation_id"),
        "program_id": body.get("program_id"),
        "experiment_id": body.get("experiment_id"),
        "execution_link_id": body.get("execution_link_id"),
        "design_version_id": body.get("design_version_id"),
        "attempt_id": body.get("attempt_id"),
        "producer_id": body.get("producer_id"),
        "producer_kind": body.get("producer_kind"),
        "capture_outcome": body.get("capture_outcome"),
        "status": body.get("status"),
        "accepted_count": body.get("accepted_count"),
        "rejected_count": body.get("rejected_count"),
        "duplicate_count": body.get("duplicate_count"),
        "observation_ids": list(body.get("observation_ids") or []),
        "accepted_observations": list(body.get("accepted_observations") or []),
        "rejected": list(body.get("rejected") or []),
        "duplicates": list(body.get("duplicates") or []),
        "detail": body.get("detail"),
        "evaluation_id": body.get("evaluation_id"),
        "evaluation_version_id": body.get("evaluation_version_id"),
        "evaluation_fingerprint": body.get("evaluation_fingerprint"),
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
        "completed_at": body.get("completed_at"),
        "idempotency_key": body.get("idempotency_key"),
        "verified": False,
        "scientifically_successful": None,
    }


__all__ = [
    "AUTHORITATIVE_PRODUCER_KINDS",
    "CAPTURE_OUTCOMES",
    "CONTRACT_VERSION",
    "MeasurementCaptureService",
    "NON_AUTHORITATIVE_PRODUCER_KINDS",
    "classify_producer_kind",
    "extract_candidate_rows_from_attempt_metadata",
    "list_measurement_capture_capabilities",
    "validate_runtime_measurement_envelope",
]
