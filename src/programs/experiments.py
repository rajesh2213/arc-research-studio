"""M7 — Program-scoped experiment registry.

Separates proposal, immutable design versions, execution associations, and
evidence links. Does not authorize or perform live experiment execution.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.events import ProgramEventStore
from programs.hypotheses import HypothesisStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore
from programs.workstreams import WorkstreamStore

CONTRACT_VERSION = 1
EXPERIMENT_KIND = "research_experiment"
DESIGN_KIND = "research_experiment_design_version"
EVIDENCE_LINK_KIND = "experiment_evidence_link"
EXECUTION_LINK_KIND = "experiment_execution_link"
CONVERT_JOURNAL_KIND = "experiment_m3_conversion_journal"

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_EXR = re.compile(r"^exr-[a-z0-9]{8,32}\Z")
_EXDV = re.compile(r"^exdv-[a-z0-9]{8,32}\Z")
_EXL = re.compile(r"^exel-[a-z0-9]{8,32}\Z")
_EXX = re.compile(r"^exxl-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_HVER = re.compile(r"^hver-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_RDEC = re.compile(r"^rdec-[a-z0-9]{8,32}\Z")
_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_EOCC = re.compile(r"^eocc-[a-z0-9]{8,32}\Z")
_ATT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

EXPERIMENT_STATUSES = frozenset(
    {"proposed", "designed", "ready_for_review", "closed", "abandoned"}
)
EVIDENCE_ROLES = frozenset({"design_reference", "execution_result"})
EXECUTION_KINDS = frozenset({"attempt", "lab_session", "l1_record"})


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def design_content_hash(design: Mapping[str, Any]) -> str:
    payload = {
        k: design.get(k)
        for k in (
            "research_question",
            "rationale",
            "hypothesis_version_ids",
            "independent_variables",
            "dependent_variables",
            "controlled_variables",
            "conditions",
            "control_condition",
            "procedure",
            "measurement_methods",
            "success_criteria",
            "failure_criteria",
            "expected_observations",
            "constraints",
            "resources",
            "execution_requirements",
            "risks",
            "evidence_requirements",
            "reproducibility",
            # E3.1 additive structured measurement contract
            "measurement_definitions",
            "structured_criteria",
        )
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return "sha256:" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class ExperimentStore:
    """Durable Program-scoped experiment registry (design ≠ execution)."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        hypotheses: HypothesisStore | None = None,
        workstreams: WorkstreamStore | None = None,
        evidence: Any | None = None,
        shared_evidence: Any | None = None,
        attempts: Any | None = None,
        reconciliation: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "experiments"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self.hypotheses = hypotheses
        self.workstreams = workstreams
        self.evidence = evidence
        self.shared_evidence = shared_evidence
        self.attempts = attempts
        self.reconciliation = reconciliation

    def bind_hypotheses(self, hypotheses: HypothesisStore) -> None:
        self.hypotheses = hypotheses

    def bind_workstreams(self, workstreams: WorkstreamStore) -> None:
        self.workstreams = workstreams

    def bind_evidence(self, evidence: Any) -> None:
        self.evidence = evidence

    def bind_shared_evidence(self, shared: Any) -> None:
        self.shared_evidence = shared

    def bind_attempts(self, attempts: Any) -> None:
        self.attempts = attempts

    def bind_reconciliation(self, reconciliation: Any) -> None:
        self.reconciliation = reconciliation


    def propose_experiment(
        self,
        program_id: str,
        *,
        title: str,
        research_question: str,
        rationale: str = "",
        hypothesis_ids: list[str] | None = None,
        hypothesis_version_ids: list[str] | None = None,
        workstream_ids: list[str] | None = None,
        provenance: dict[str, Any] | None = None,
        created_by: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        title_c = _require_text(title, "title", max_len=200)
        question = _require_text(research_question, "research_question", max_len=8000)
        rationale_c = (rationale or "").strip()[:8000]
        hyp_ids = self._validate_hypothesis_ids(program_id, hypothesis_ids or [])
        hver_ids = self._validate_hypothesis_versions(
            program_id, hypothesis_version_ids or [], hyp_ids
        )
        ws_ids = self._validate_workstream_ids(program_id, workstream_ids or [])
        key = idempotency_key
        if key:
            key = self._require_idem(key)
            with self.programs._lock:
                existing = self._lookup_idem_unlocked(program_id, "propose", key)
                if existing:
                    body = self._read_experiment_unlocked(program_id, existing)
                    if body is None:
                        raise ProgramError(
                            "corrupt_experiment",
                            "idempotency index references missing experiment",
                            fields=["idempotency_key"],
                        )
                    fp = self._propose_fingerprint(
                        title_c, question, rationale_c, hyp_ids, hver_ids, ws_ids
                    )
                    if body.get("request_fingerprint") != fp:
                        raise ProgramError(
                            "idempotency_conflict",
                            "idempotency key bound to different experiment proposal",
                            fields=["idempotency_key"],
                        )
                    return _public_experiment(body)

        fingerprint = self._propose_fingerprint(
            title_c, question, rationale_c, hyp_ids, hver_ids, ws_ids
        )
        experiment_id = f"exr-{uuid.uuid4().hex[:16]}"
        now = _now()
        body = {
            "kind": EXPERIMENT_KIND,
            "schema_version": CONTRACT_VERSION,
            "experiment_id": experiment_id,
            "program_id": program_id,
            "title": title_c,
            "research_question": question,
            "rationale": rationale_c,
            "status": "proposed",
            "hypothesis_ids": hyp_ids,
            "hypothesis_version_ids": hver_ids,
            "workstream_ids": ws_ids,
            "current_design_version_id": None,
            "design_version_ids": [],
            "reconciliation_decision_id": None,
            "strategy_proposal_id": None,
            "architect_plan_id": None,
            "provenance": dict(provenance or {"origin": "operator"}),
            "request_fingerprint": fingerprint,
            "idempotency_key": key,
            "created_by": created_by[:200],
            "created_at": now,
            "updated_at": now,
            "closed_at": None,
            "status_reason": None,
        }
        with self.programs._lock:
            self._write_experiment_unlocked(program_id, body)
            if key:
                self._index_idem_unlocked(program_id, "propose", key, experiment_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_proposed",
                event_id=deterministic_event_id(experiment_id, "experiment_proposed"),
                payload={
                    "experiment_id": experiment_id,
                    "status": "proposed",
                    "hypothesis_ids": hyp_ids,
                    "hypothesis_version_ids": hver_ids,
                    "workstream_ids": ws_ids,
                },
            )
        return _public_experiment(body)

    def get_experiment(self, program_id: str, experiment_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_experiment_unlocked(program_id, experiment_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            out = _public_experiment(body)
            cur = body.get("current_design_version_id")
            if cur:
                design = self._read_design_unlocked(program_id, str(cur))
                if design is None:
                    raise ProgramError(
                        "corrupt_experiment",
                        "current design version is missing",
                        fields=["current_design_version_id"],
                    )
                out["current_design"] = _public_design(design)
            return out

    def list_experiments(
        self,
        program_id: str,
        *,
        status: str | None = None,
        hypothesis_id: str | None = None,
        workstream_id: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            )
        with self.programs._lock:
            rows = self._list_experiments_unlocked(program_id)
        out = []
        for row in rows:
            if status and row.get("status") != status:
                continue
            if hypothesis_id and hypothesis_id not in (row.get("hypothesis_ids") or []):
                continue
            if workstream_id and workstream_id not in (row.get("workstream_ids") or []):
                continue
            out.append(_public_experiment_summary(row))
            if len(out) >= limit:
                break
        return {"program_id": program_id, "experiments": out, "count": len(out)}


    def create_design_version(
        self,
        program_id: str,
        experiment_id: str,
        *,
        design: dict[str, Any],
        created_by: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        cleaned = self._normalise_design(design)
        key = idempotency_key
        if key:
            key = self._require_idem(key)

        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            if exp.get("status") in {"closed", "abandoned"}:
                raise ProgramError(
                    "invalid_experiment_status",
                    "cannot revise a closed or abandoned experiment",
                    fields=["status"],
                )
            # Inherit proposal question/rationale when design omits them.
            if not cleaned.get("research_question"):
                cleaned["research_question"] = exp.get("research_question") or ""
            if not cleaned.get("rationale"):
                cleaned["rationale"] = exp.get("rationale") or ""
            findings = self.validate_design(cleaned)
            if findings["state"] == "invalid":
                raise ProgramError(
                    "invalid_experiment_design",
                    "experiment design is invalid",
                    fields=["design"],
                )
            content_hash = design_content_hash(cleaned)
            if key:
                existing = self._lookup_idem_unlocked(program_id, "design", key)
                if existing:
                    prior = self._read_design_unlocked(program_id, existing)
                    if prior is None:
                        raise ProgramError(
                            "corrupt_experiment",
                            "design idempotency index is corrupt",
                            fields=["idempotency_key"],
                        )
                    if prior.get("content_hash") != content_hash:
                        raise ProgramError(
                            "idempotency_conflict",
                            "design idempotency key bound to different content",
                            fields=["idempotency_key"],
                        )
                    return {
                        "experiment": _public_experiment(exp),
                        "design": _public_design(prior),
                        "readiness": findings,
                    }

            version_id = f"exdv-{uuid.uuid4().hex[:16]}"
            now = _now()
            revision = len(exp.get("design_version_ids") or []) + 1
            # Pin versions from experiment + design payload
            hver_ids = list(
                cleaned.get("hypothesis_version_ids")
                or exp.get("hypothesis_version_ids")
                or []
            )
            design_body = {
                "kind": DESIGN_KIND,
                "schema_version": CONTRACT_VERSION,
                "design_version_id": version_id,
                "experiment_id": experiment_id,
                "program_id": program_id,
                "revision": revision,
                "revision_of": exp.get("current_design_version_id"),
                "content_hash": content_hash,
                "research_question": cleaned.get("research_question")
                or exp.get("research_question"),
                "rationale": cleaned.get("rationale") or exp.get("rationale") or "",
                "hypothesis_ids": list(exp.get("hypothesis_ids") or []),
                "hypothesis_version_ids": hver_ids,
                "independent_variables": cleaned.get("independent_variables") or [],
                "dependent_variables": cleaned.get("dependent_variables") or [],
                "controlled_variables": cleaned.get("controlled_variables") or [],
                "conditions": cleaned.get("conditions") or [],
                "control_condition": cleaned.get("control_condition"),
                "procedure": cleaned.get("procedure") or "",
                "measurement_methods": cleaned.get("measurement_methods") or [],
                "success_criteria": cleaned.get("success_criteria") or [],
                "failure_criteria": cleaned.get("failure_criteria") or [],
                "expected_observations": cleaned.get("expected_observations") or [],
                "constraints": cleaned.get("constraints") or [],
                "resources": cleaned.get("resources") or [],
                "execution_requirements": cleaned.get("execution_requirements") or {},
                "risks": cleaned.get("risks") or [],
                "evidence_requirements": cleaned.get("evidence_requirements") or [],
                "reproducibility": cleaned.get("reproducibility") or {},
                "measurement_definitions": cleaned.get("measurement_definitions") or [],
                "structured_criteria": cleaned.get("structured_criteria") or [],
                "complete": bool(findings["state"] in {"ready", "incomplete"} and findings.get("complete")),
                "missing_information": list(findings.get("missing_fields") or []),
                "created_by": created_by[:200],
                "created_at": now,
            }
            # Write immutable design first, then publish pointer.
            self._write_design_unlocked(program_id, design_body)
            versions = list(exp.get("design_version_ids") or [])
            versions.append(version_id)
            exp["design_version_ids"] = versions
            exp["current_design_version_id"] = version_id
            exp["hypothesis_version_ids"] = _unique(
                list(exp.get("hypothesis_version_ids") or []) + hver_ids
            )
            prev_status = exp.get("status")
            if findings["state"] == "ready":
                exp["status"] = "ready_for_review"
            else:
                exp["status"] = "designed"
            exp["updated_at"] = now
            self._write_experiment_unlocked(program_id, exp)
            if key:
                self._index_idem_unlocked(program_id, "design", key, version_id)
            event_type = (
                "experiment_design_revised"
                if revision > 1
                else "experiment_design_created"
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                event_type,
                event_id=deterministic_event_id(version_id, event_type),
                payload={
                    "experiment_id": experiment_id,
                    "design_version_id": version_id,
                    "revision": revision,
                    "content_hash": content_hash,
                    "from_status": prev_status,
                    "to_status": exp["status"],
                },
            )
            if findings["state"] == "ready":
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "experiment_readiness_assessed",
                    event_id=deterministic_event_id(
                        version_id, "experiment_readiness_assessed", findings["state"]
                    ),
                    payload={
                        "experiment_id": experiment_id,
                        "design_version_id": version_id,
                        "state": findings["state"],
                        "authorization": "not_granted",
                    },
                )
            for mdef in design_body.get("measurement_definitions") or []:
                mid = mdef.get("measurement_definition_id")
                if not mid:
                    continue
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "measurement_definition_created",
                    event_id=deterministic_event_id(
                        version_id, str(mid), "measurement_definition_created"
                    ),
                    payload={
                        "experiment_id": experiment_id,
                        "design_version_id": version_id,
                        "measurement_definition_id": mid,
                        "data_type": mdef.get("data_type"),
                        "unit": mdef.get("unit"),
                    },
                )
            return {
                "experiment": _public_experiment(exp),
                "design": _public_design(design_body),
                "readiness": findings,
            }

    def list_design_versions(
        self, program_id: str, experiment_id: str
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            rows = []
            for vid in exp.get("design_version_ids") or []:
                design = self._read_design_unlocked(program_id, str(vid))
                if design is None:
                    raise ProgramError(
                        "corrupt_experiment",
                        "design version missing from history",
                        fields=["design_version_id"],
                    )
                rows.append(_public_design(design))
        return {
            "experiment_id": experiment_id,
            "design_versions": rows,
            "count": len(rows),
        }

    def get_design_version(
        self, program_id: str, experiment_id: str, design_version_id: str
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            design = self._read_design_unlocked(program_id, design_version_id)
            if design is None or design.get("experiment_id") != experiment_id:
                raise ProgramError(
                    "unknown_experiment_design",
                    "design version was not found",
                    fields=["design_version_id"],
                )
            return _public_design(design)

    def assess_readiness(
        self, program_id: str, experiment_id: str, *, design_version_id: str | None = None
    ) -> dict[str, Any]:
        exp = self.get_experiment(program_id, experiment_id)
        vid = design_version_id or exp.get("current_design_version_id")
        if not vid:
            return {
                "state": "incomplete",
                "complete": False,
                "findings": [
                    {
                        "field": "current_design_version_id",
                        "severity": "error",
                        "reason": "no design version exists",
                        "action": "create_design_version",
                    }
                ],
                "missing_fields": ["design"],
                "authorization": "not_granted",
                "ready_for_authorized_execution": False,
            }
        design = self.get_design_version(program_id, experiment_id, str(vid))
        findings = self.validate_design(design)
        with self.programs._lock:
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_readiness_assessed",
                event_id=deterministic_event_id(
                    str(vid), "experiment_readiness_assessed", findings["state"], "read"
                ),
                payload={
                    "experiment_id": experiment_id,
                    "design_version_id": vid,
                    "state": findings["state"],
                    "authorization": "not_granted",
                },
            )
        return findings

    def validate_design(self, design: Mapping[str, Any]) -> dict[str, Any]:
        """Deterministic design validation — never authorizes execution."""
        findings: list[dict[str, Any]] = []
        missing: list[str] = []

        def need(field: str, ok: bool, reason: str, action: str) -> None:
            if not ok:
                missing.append(field)
                findings.append(
                    {
                        "field": field,
                        "severity": "error",
                        "reason": reason,
                        "action": action,
                    }
                )

        question = design.get("research_question")
        need(
            "research_question",
            isinstance(question, str) and bool(question.strip()),
            "research question is required",
            "provide research_question",
        )
        has_vars = bool(design.get("independent_variables") or design.get("dependent_variables"))
        need(
            "variables",
            has_vars,
            "at least one independent or dependent variable is required",
            "declare variables",
        )
        procedure = design.get("procedure")
        measurements = design.get("measurement_methods") or []
        need(
            "methodology",
            (isinstance(procedure, str) and bool(procedure.strip())) or bool(measurements),
            "procedure or measurement methods required",
            "provide procedure or measurement_methods",
        )
        success = design.get("success_criteria") or []
        failure = design.get("failure_criteria") or []
        need(
            "criteria",
            bool(success) or bool(failure),
            "success or failure criteria required",
            "provide success_criteria or failure_criteria",
        )

        if any(f["severity"] == "error" and f["field"] == "research_question" for f in findings):
            state = "invalid"
        elif missing:
            state = "incomplete"
        else:
            state = "ready"

        return {
            "state": state,
            "complete": state == "ready",
            "findings": findings,
            "missing_fields": missing,
            "authorization": "not_granted",
            "ready_for_authorized_execution": False,
            "note": "Readiness is design completeness only; ExecutionGrant/L1 remain required for live runs.",
        }


    def link_hypothesis_versions(
        self,
        program_id: str,
        experiment_id: str,
        *,
        hypothesis_version_ids: list[str],
        actor: str = "operator.local",
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
        validated = self._validate_hypothesis_versions(
            program_id, hypothesis_version_ids, list(exp.get("hypothesis_ids") or [])
        )
        # Also collect hyp ids from versions
        hyp_ids = set(exp.get("hypothesis_ids") or [])
        for vid in validated:
            path = self.hypotheses.root / program_id / "versions" / f"{vid}.json"  # type: ignore[union-attr]
            body = read_json_object(path, corrupt_code="corrupt_hypothesis")
            hyp_ids.add(str(body["hypothesis_id"]))

        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            assert exp is not None
            before = list(exp.get("hypothesis_version_ids") or [])
            merged = _unique(before + validated)
            if merged == before:
                return _public_experiment(exp)
            exp["hypothesis_version_ids"] = merged
            exp["hypothesis_ids"] = _unique(list(hyp_ids))
            exp["updated_at"] = _now()
            self._write_experiment_unlocked(program_id, exp)
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_relationship_recorded",
                event_id=deterministic_event_id(
                    experiment_id, "hyp_versions", ",".join(merged)
                ),
                payload={
                    "experiment_id": experiment_id,
                    "relationship": "hypothesis_version",
                    "hypothesis_version_ids": validated,
                    "actor": actor,
                },
            )
            return _public_experiment(exp)

    def link_workstream(
        self,
        program_id: str,
        experiment_id: str,
        *,
        workstream_id: str,
        actor: str = "operator.local",
    ) -> dict[str, Any]:
        self._require_program(program_id)
        ws_ids = self._validate_workstream_ids(program_id, [workstream_id])
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            before = list(exp.get("workstream_ids") or [])
            merged = _unique(before + ws_ids)
            if merged == before:
                return _public_experiment(exp)
            exp["workstream_ids"] = merged
            exp["updated_at"] = _now()
            self._write_experiment_unlocked(program_id, exp)
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_relationship_recorded",
                event_id=deterministic_event_id(
                    experiment_id, "workstream", workstream_id
                ),
                payload={
                    "experiment_id": experiment_id,
                    "relationship": "workstream",
                    "workstream_id": workstream_id,
                    "actor": actor,
                },
            )
            return _public_experiment(exp)


    def convert_from_reconciliation(
        self,
        program_id: str,
        decision_id: str,
        *,
        idempotency_key: str,
        created_by: str = "operator.local",
    ) -> dict[str, Any]:
        """Materialise an accepted propose_shared_experiment decision as a proposal.

        Does not authorize execution. Incomplete design is expected.
        """
        self._require_program(program_id)
        key = self._require_idem(idempotency_key)
        if _RDEC.fullmatch(decision_id) is None:
            raise ProgramError(
                "invalid_reconciliation_decision",
                "decision id is invalid",
                fields=["decision_id"],
            )
        if self.reconciliation is None:
            raise ProgramError(
                "invalid_reconciliation_decision",
                "ReconciliationService is required",
                fields=["decision_id"],
            )
        decision = self.reconciliation.get_decision(program_id, decision_id)
        if decision.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "decision does not belong to this program",
                fields=["decision_id"],
            )
        if decision.get("decision_type") != "propose_shared_experiment":
            raise ProgramError(
                "unsupported_reconciliation_decision",
                "only accepted propose_shared_experiment decisions can be converted",
                fields=["decision_type"],
            )
        if decision.get("status") != "accepted":
            raise ProgramError(
                "unsupported_reconciliation_decision",
                "decision must be accepted before conversion",
                fields=["status"],
            )

        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "program_id": program_id,
                    "decision_id": decision_id,
                    "input_hypothesis_ids": decision.get("input_hypothesis_ids"),
                    "input_version_ids": decision.get("input_version_ids"),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        op_id = f"exconv-{hashlib.sha256(f'{program_id}:{key}'.encode()).hexdigest()[:16]}"

        with self.programs._lock:
            journal = self._read_convert_unlocked(program_id, op_id)
            if journal is not None:
                if journal.get("request_fingerprint") != fingerprint:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to different conversion input",
                        fields=["idempotency_key"],
                    )
                if journal.get("status") == "completed" and journal.get("experiment_id"):
                    exp = self._read_experiment_unlocked(
                        program_id, str(journal["experiment_id"])
                    )
                    if exp is None:
                        raise ProgramError(
                            "corrupt_experiment",
                            "conversion journal references missing experiment",
                            fields=["experiment_id"],
                        )
                    return {
                        "converted": True,
                        "recovered": True,
                        "experiment": _public_experiment(exp),
                        "design_complete": False,
                        "note": "proposal only; design fields not invented from M3 summary",
                    }
            else:
                journal = {
                    "kind": CONVERT_JOURNAL_KIND,
                    "schema_version": CONTRACT_VERSION,
                    "conversion_operation_id": op_id,
                    "idempotency_key": key,
                    "request_fingerprint": fingerprint,
                    "program_id": program_id,
                    "decision_id": decision_id,
                    "experiment_id": None,
                    "status": "prepared",
                    "created_at": _now(),
                    "updated_at": _now(),
                }
                self._write_convert_unlocked(program_id, journal)

        summary = str(decision.get("shared_experiment_summary") or "").strip()
        rationale = str(decision.get("rationale") or summary or "Shared experiment proposal")
        title = (summary[:120] or "Shared experiment from reconciliation").strip()
        hyp_ids = [h for h in (decision.get("input_hypothesis_ids") or []) if isinstance(h, str)]
        hver_ids = [h for h in (decision.get("input_version_ids") or []) if isinstance(h, str)]

        # Reuse propose with deterministic idempotency derived from conversion key
        exp = self.propose_experiment(
            program_id,
            title=title or "Shared experiment",
            research_question=summary or rationale,
            rationale=rationale,
            hypothesis_ids=hyp_ids,
            hypothesis_version_ids=hver_ids,
            provenance={
                "origin": "m3_propose_shared_experiment",
                "reconciliation_decision_id": decision_id,
                "portfolio_id": decision.get("portfolio_id"),
                "portfolio_version": decision.get("portfolio_version"),
                "analysis_id": decision.get("analysis_id"),
            },
            created_by=created_by,
            idempotency_key=f"m3conv:{key}",
        )
        with self.programs._lock:
            body = self._read_experiment_unlocked(program_id, exp["experiment_id"])
            assert body is not None
            body["reconciliation_decision_id"] = decision_id
            body["updated_at"] = _now()
            self._write_experiment_unlocked(program_id, body)
            journal = self._read_convert_unlocked(program_id, op_id) or journal
            journal["experiment_id"] = body["experiment_id"]
            journal["status"] = "completed"
            journal["updated_at"] = _now()
            self._write_convert_unlocked(program_id, journal)
            return {
                "converted": True,
                "recovered": False,
                "experiment": _public_experiment(body),
                "design_complete": False,
                "note": "proposal only; design fields not invented from M3 summary",
            }


    def link_execution(
        self,
        program_id: str,
        experiment_id: str,
        *,
        design_version_id: str,
        execution_kind: str,
        execution_id: str,
        workstream_id: str | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if execution_kind not in EXECUTION_KINDS:
            raise ProgramError(
                "unsupported_execution_source",
                f"execution_kind {execution_kind!r} is not supported",
                fields=["execution_kind"],
            )
        design = self.get_design_version(program_id, experiment_id, design_version_id)
        self._validate_execution_ref(program_id, execution_kind, execution_id)
        if workstream_id:
            self._validate_workstream_ids(program_id, [workstream_id])

        if idempotency_key:
            key = self._require_idem(idempotency_key)
        else:
            key = self._require_idem(
                "exx-"
                + hashlib.sha256(
                    f"{program_id}:{experiment_id}:{design_version_id}:{execution_kind}:{execution_id}".encode()
                ).hexdigest()[:48]
            )

        with self.programs._lock:
            existing = self._lookup_idem_unlocked(program_id, "execution", key)
            if existing:
                link = self._read_execution_link_unlocked(program_id, existing)
                if link is None:
                    raise ProgramError(
                        "corrupt_experiment",
                        "execution link idempotency corrupt",
                        fields=["idempotency_key"],
                    )
                if (
                    link.get("execution_kind") != execution_kind
                    or link.get("execution_id") != execution_id
                    or link.get("design_version_id") != design_version_id
                ):
                    raise ProgramError(
                        "idempotency_conflict",
                        "execution link idempotency key conflict",
                        fields=["idempotency_key"],
                    )
                return dict(link)

            # Natural duplicate
            for row in self._list_execution_links_unlocked(program_id, experiment_id):
                if (
                    row.get("design_version_id") == design_version_id
                    and row.get("execution_kind") == execution_kind
                    and row.get("execution_id") == execution_id
                ):
                    self._index_idem_unlocked(
                        program_id, "execution", key, row["execution_link_id"]
                    )
                    return dict(row)

            link_id = f"exxl-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "kind": EXECUTION_LINK_KIND,
                "schema_version": CONTRACT_VERSION,
                "execution_link_id": link_id,
                "program_id": program_id,
                "experiment_id": experiment_id,
                "design_version_id": design_version_id,
                "design_content_hash": design.get("content_hash"),
                "execution_kind": execution_kind,
                "execution_id": execution_id,
                "workstream_id": workstream_id,
                "idempotency_key": key,
                "created_by": actor[:200],
                "created_at": now,
            }
            atomic_write_json(self._execution_link_path(program_id, link_id), body)
            self._index_idem_unlocked(program_id, "execution", key, link_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_execution_linked",
                event_id=deterministic_event_id(link_id, "experiment_execution_linked"),
                payload={
                    "experiment_id": experiment_id,
                    "design_version_id": design_version_id,
                    "execution_kind": execution_kind,
                    "execution_id": execution_id,
                    "execution_link_id": link_id,
                },
            )
            return body

    def list_executions(
        self, program_id: str, experiment_id: str
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            rows = self._list_execution_links_unlocked(program_id, experiment_id)
        return {
            "experiment_id": experiment_id,
            "executions": rows,
            "count": len(rows),
        }

    def get_execution_outcome(
        self, program_id: str, experiment_id: str, execution_link_id: str
    ) -> dict[str, Any]:
        """Normalized read model from authoritative source — no invented success."""
        self._require_program(program_id)
        with self.programs._lock:
            link = self._read_execution_link_unlocked(program_id, execution_link_id)
            if link is None or link.get("experiment_id") != experiment_id:
                raise ProgramError(
                    "unknown_execution_link",
                    "execution link was not found",
                    fields=["execution_link_id"],
                )
        kind = link["execution_kind"]
        eid = link["execution_id"]
        outcome: dict[str, Any] = {
            "execution_link_id": execution_link_id,
            "experiment_id": experiment_id,
            "design_version_id": link.get("design_version_id"),
            "execution_kind": kind,
            "execution_id": eid,
            "authoritative": True,
            "scientifically_successful": None,
            "note": "Completion status is not scientific success.",
        }
        if kind == "attempt":
            if self.attempts is None:
                raise ProgramError(
                    "missing_execution_record",
                    "AttemptStore unavailable",
                    fields=["execution_id"],
                )
            att = self.attempts.get_attempt(eid, program_id=program_id)
            meta = att.get("metadata") if isinstance(att.get("metadata"), dict) else {}
            outcome.update(
                {
                    "status": att.get("status"),
                    "started_at": att.get("started_at"),
                    "finished_at": att.get("finished_at"),
                    "run_id": att.get("run_id"),
                    "error": att.get("error"),
                    "output_refs": att.get("output_refs") or [],
                    "structured_evidence": list(meta.get("structured_evidence") or []),
                    "attempt_measurements": list(meta.get("measurements") or []),
                    "provider": meta.get("provider"),
                    "model": meta.get("model"),
                }
            )
            return outcome
        if kind in {"lab_session", "l1_record"}:
            outcome.update(
                {
                    "status": "registered_reference_only",
                    "limitation": (
                        f"{kind} association is registered; structured outcome "
                        "projection from .arc artifacts is not fully implemented in M7"
                    ),
                }
            )
            return outcome
        raise ProgramError(
            "unsupported_execution_source",
            "unsupported execution kind",
            fields=["execution_kind"],
        )


    def link_evidence(
        self,
        program_id: str,
        experiment_id: str,
        *,
        evidence_id: str,
        role: str,
        design_version_id: str | None = None,
        execution_link_id: str | None = None,
        occurrence_id: str | None = None,
        note: str | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if role not in EVIDENCE_ROLES:
            raise ProgramError(
                "invalid_request",
                "evidence role must be design_reference or execution_result",
                fields=["role"],
            )
        if role == "execution_result" and not execution_link_id:
            raise ProgramError(
                "invalid_request",
                "execution_result evidence requires execution_link_id",
                fields=["execution_link_id"],
            )
        if self.evidence is None:
            raise ProgramError(
                "invalid_evidence_reference",
                "EvidenceStore is required",
                fields=["evidence_id"],
            )
        evid = self.evidence.get_evidence(program_id, evidence_id)
        if evid.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "evidence does not belong to this program",
                fields=["evidence_id"],
            )
        if occurrence_id:
            if _EOCC.fullmatch(occurrence_id) is None:
                raise ProgramError(
                    "invalid_evidence_reference",
                    "occurrence id is invalid",
                    fields=["occurrence_id"],
                )
            if self.shared_evidence is not None:
                occs = self.shared_evidence.list_occurrences(
                    program_id, evidence_id=evidence_id
                )
                ids = {o["occurrence_id"] for o in occs.get("occurrences") or []}
                if occurrence_id not in ids:
                    raise ProgramError(
                        "invalid_evidence_reference",
                        "occurrence does not belong to evidence",
                        fields=["occurrence_id"],
                    )

        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            if design_version_id:
                design = self._read_design_unlocked(program_id, design_version_id)
                if design is None or design.get("experiment_id") != experiment_id:
                    raise ProgramError(
                        "unknown_experiment_design",
                        "design version was not found",
                        fields=["design_version_id"],
                    )
            if execution_link_id:
                link = self._read_execution_link_unlocked(program_id, execution_link_id)
                if link is None or link.get("experiment_id") != experiment_id:
                    raise ProgramError(
                        "unknown_execution_link",
                        "execution link was not found",
                        fields=["execution_link_id"],
                    )
                if design_version_id and link.get("design_version_id") != design_version_id:
                    raise ProgramError(
                        "stale_experiment_binding",
                        "execution link design version mismatch",
                        fields=["design_version_id"],
                    )

            if idempotency_key:
                key = self._require_idem(idempotency_key)
            else:
                key = self._require_idem(
                    "exe-"
                    + hashlib.sha256(
                        f"{program_id}:{experiment_id}:{evidence_id}:{role}:"
                        f"{design_version_id or '-'}:{execution_link_id or '-'}:"
                        f"{occurrence_id or '-'}".encode()
                    ).hexdigest()[:48]
                )
            existing = self._lookup_idem_unlocked(program_id, "evidence", key)
            if existing:
                row = self._read_evidence_link_unlocked(program_id, existing)
                if row is None:
                    raise ProgramError(
                        "corrupt_experiment",
                        "evidence link idempotency corrupt",
                        fields=["idempotency_key"],
                    )
                return dict(row)

            for row in self._list_evidence_links_unlocked(program_id, experiment_id):
                if (
                    row.get("evidence_id") == evidence_id
                    and row.get("role") == role
                    and row.get("design_version_id") == design_version_id
                    and row.get("execution_link_id") == execution_link_id
                    and row.get("occurrence_id") == occurrence_id
                ):
                    self._index_idem_unlocked(
                        program_id, "evidence", key, row["evidence_link_id"]
                    )
                    return dict(row)

            link_id = f"exel-{uuid.uuid4().hex[:16]}"
            now = _now()
            body = {
                "kind": EVIDENCE_LINK_KIND,
                "schema_version": CONTRACT_VERSION,
                "evidence_link_id": link_id,
                "program_id": program_id,
                "experiment_id": experiment_id,
                "evidence_id": evidence_id,
                "occurrence_id": occurrence_id,
                "role": role,
                "design_version_id": design_version_id,
                "execution_link_id": execution_link_id,
                "note": (note or "")[:4000] or None,
                "idempotency_key": key,
                "created_by": actor[:200],
                "created_at": now,
            }
            atomic_write_json(self._evidence_link_path(program_id, link_id), body)
            self._index_idem_unlocked(program_id, "evidence", key, link_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_evidence_linked",
                event_id=deterministic_event_id(link_id, "experiment_evidence_linked"),
                payload={
                    "experiment_id": experiment_id,
                    "evidence_id": evidence_id,
                    "occurrence_id": occurrence_id,
                    "role": role,
                    "design_version_id": design_version_id,
                    "execution_link_id": execution_link_id,
                },
            )
            return body

    def list_evidence_links(
        self,
        program_id: str,
        experiment_id: str,
        *,
        role: str | None = None,
        execution_link_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            rows = self._list_evidence_links_unlocked(program_id, experiment_id)
        filtered = []
        for row in rows:
            if role and row.get("role") != role:
                continue
            if execution_link_id and row.get("execution_link_id") != execution_link_id:
                continue
            filtered.append(row)
        return {
            "experiment_id": experiment_id,
            "evidence_links": filtered,
            "count": len(filtered),
        }


    def record_observation(
        self,
        program_id: str,
        experiment_id: str,
        *,
        measurement_definition_id: str,
        design_version_id: str,
        execution_link_id: str,
        raw_value: Any,
        unit: str | None = None,
        source_type: str = "operator_observation",
        source_artifact_ref: str | None = None,
        sample_index: int = 0,
        capture_method: str | None = None,
        actor: str = "operator.local",
        observed_at: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        idempotency_key: str | None = None,
        allow_runtime_source: bool = False,
    ) -> dict[str, Any]:
        """Persist a typed measurement observation with execution provenance.

        Runtime-extracted observations must set source_type=attempt_runtime and
        allow_runtime_source=True (internal extract path). Client calls default to
        operator_observation and never masquerade as runtime-produced values.
        """
        from programs.measurements import (
            new_observation_id,
            observation_idempotency_key,
            validate_observation_value,
        )

        self._require_program(program_id)
        if source_type not in {"operator_observation", "attempt_runtime"}:
            raise ProgramError(
                "invalid_source_provenance",
                "unsupported observation source_type",
                fields=["source_type"],
            )
        if source_type == "attempt_runtime" and not allow_runtime_source:
            raise ProgramError(
                "invalid_source_provenance",
                "client requests cannot claim attempt_runtime source",
                fields=["source_type"],
            )

        design = self.get_design_version(program_id, experiment_id, design_version_id)
        definitions = {
            d["measurement_definition_id"]: d
            for d in (design.get("measurement_definitions") or [])
        }
        definition = definitions.get(measurement_definition_id)
        if definition is None:
            raise ProgramError(
                "invalid_measurement_definition",
                "measurement_definition_id not on this design version",
                fields=["measurement_definition_id"],
            )

        outcome = self.get_execution_outcome(
            program_id, experiment_id, execution_link_id
        )
        if outcome.get("design_version_id") != design_version_id:
            raise ProgramError(
                "design_version_mismatch",
                "execution link design version does not match observation design",
                fields=["design_version_id"],
            )
        if outcome.get("execution_kind") not in {"attempt"}:
            raise ProgramError(
                "unsupported_execution_source",
                "structured measurements require an Attempt execution link",
                fields=["execution_kind"],
            )
        status = outcome.get("status")
        if status not in {"completed", "failed", "cancelled"}:
            raise ProgramError(
                "ineligible_attempt_state",
                f"attempt status '{status}' cannot yield measurement observations",
                fields=["status"],
            )
        if status != "completed" and source_type == "attempt_runtime":
            # Partial/failed may still carry partial observations only when
            # authoritative output_refs or measurements exist.
            if not (outcome.get("output_refs") or outcome.get("attempt_measurements")):
                raise ProgramError(
                    "ineligible_attempt_state",
                    "non-completed attempt has no authoritative measurement source",
                    fields=["status"],
                )

        artifact = source_artifact_ref or (
            f"{outcome.get('execution_id')}:{measurement_definition_id}:s{sample_index}"
        )
        key = idempotency_key or observation_idempotency_key(
            execution_link_id=execution_link_id,
            measurement_definition_id=measurement_definition_id,
            source_artifact_ref=artifact,
            sample_index=int(sample_index),
        )
        key = self._require_idem(key)

        validation = validate_observation_value(
            definition, raw_value=raw_value, unit=unit
        )
        now = observed_at or _now()

        with self.programs._lock:
            existing_id = self._lookup_idem_unlocked(program_id, "observation", key)
            if existing_id:
                existing = self._read_observation_unlocked(program_id, existing_id)
                if existing is None:
                    raise ProgramError(
                        "corrupt_experiment",
                        "idempotent observation missing",
                        fields=["observation_id"],
                    )
                # Conflict if same key maps to different logical content
                if (
                    existing.get("measurement_definition_id") != measurement_definition_id
                    or existing.get("execution_link_id") != execution_link_id
                    or existing.get("source_artifact_ref") != artifact
                    or int(existing.get("sample_index") or 0) != int(sample_index)
                ):
                    raise ProgramError(
                        "conflicting_idempotency_key",
                        "idempotency key already bound to a different observation",
                        fields=["idempotency_key"],
                    )
                if (
                    existing.get("original_value") != validation["original_value"]
                    or existing.get("original_unit") != validation["original_unit"]
                ):
                    raise ProgramError(
                        "conflicting_idempotency_key",
                        "idempotent observation value conflict",
                        fields=["idempotency_key"],
                    )
                return _public_observation(existing)

            obs_id = new_observation_id()
            body = {
                "kind": "measurement_observation",
                "schema_version": 1,
                "observation_id": obs_id,
                "program_id": program_id,
                "experiment_id": experiment_id,
                "design_version_id": design_version_id,
                "measurement_definition_id": measurement_definition_id,
                "execution_link_id": execution_link_id,
                "execution_kind": outcome.get("execution_kind"),
                "execution_id": outcome.get("execution_id"),
                "attempt_id": outcome.get("execution_id"),
                "sample_index": int(sample_index),
                "source_type": source_type,
                "source_artifact_ref": artifact,
                "capture_method": (capture_method or source_type)[:200],
                "original_value": validation["original_value"],
                "original_unit": validation["original_unit"],
                "normalized_value": validation["normalized_value"],
                "normalized_unit": validation["normalized_unit"],
                "conversion_rule_version": validation.get("conversion_rule_version"),
                "validation_status": validation["validation_status"],
                "validation_findings": validation["findings"],
                "provider": provider or outcome.get("provider"),
                "model": model or outcome.get("model"),
                "actor": actor[:200] if source_type == "operator_observation" else None,
                "observed_at": now,
                "created_at": now,
                "idempotency_key": key,
            }
            atomic_write_json(self._observation_path(program_id, obs_id), body)
            loaded = self._read_observation_unlocked(program_id, obs_id)
            if loaded is None or loaded.get("observation_id") != obs_id:
                raise ProgramError(
                    "corrupt_experiment",
                    "observation failed durable publish validation",
                    fields=["observation_id"],
                )
            self._index_idem_unlocked(program_id, "observation", key, obs_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "measurement_observation_recorded",
                event_id=deterministic_event_id(
                    obs_id, "measurement_observation_recorded"
                ),
                payload={
                    "observation_id": obs_id,
                    "experiment_id": experiment_id,
                    "design_version_id": design_version_id,
                    "measurement_definition_id": measurement_definition_id,
                    "execution_link_id": execution_link_id,
                    "validation_status": body["validation_status"],
                    "source_type": source_type,
                    "actor": actor,
                },
            )
            if body["validation_status"] != "valid":
                self.events.append_with_event_id_unlocked(
                    program_id,
                    "measurement_observation_validated",
                    event_id=deterministic_event_id(
                        obs_id, "measurement_observation_validated"
                    ),
                    payload={
                        "observation_id": obs_id,
                        "validation_status": body["validation_status"],
                        "findings": body["validation_findings"],
                    },
                )
            return _public_observation(body)

    def extract_attempt_measurements(
        self,
        program_id: str,
        experiment_id: str,
        *,
        execution_link_id: str,
        actor: str = "system.e3.1",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Extract typed observations from persisted Attempt metadata.measurements."""
        outcome = self.get_execution_outcome(
            program_id, experiment_id, execution_link_id
        )
        design_version_id = outcome.get("design_version_id")
        if not design_version_id:
            raise ProgramError(
                "invalid_experiment_design",
                "execution link has no design version",
                fields=["design_version_id"],
            )
        design = self.get_design_version(
            program_id, experiment_id, str(design_version_id)
        )
        definitions = {
            d["measurement_definition_id"]: d
            for d in (design.get("measurement_definitions") or [])
        }
        if not definitions:
            raise ProgramError(
                "invalid_measurement_definition",
                "design version has no measurement definitions",
                fields=["measurement_definitions"],
            )
        if outcome.get("status") not in {"completed", "failed", "cancelled"}:
            raise ProgramError(
                "ineligible_attempt_state",
                "attempt is not in a terminal measurement-eligible state",
                fields=["status"],
            )
        raw_rows = list(outcome.get("attempt_measurements") or [])
        if not raw_rows:
            raise ProgramError(
                "missing_execution_record",
                "attempt metadata has no authoritative measurements list",
                fields=["measurements"],
            )
        recorded: list[dict[str, Any]] = []
        for index, row in enumerate(raw_rows):
            if not isinstance(row, dict):
                continue
            mid = row.get("measurement_definition_id")
            if mid not in definitions:
                raise ProgramError(
                    "invalid_measurement_definition",
                    "attempt measurement references unknown definition",
                    fields=["measurement_definition_id"],
                )
            sample_index = int(row.get("sample_index") or index)
            artifact = str(
                row.get("source_artifact_ref")
                or f"{outcome.get('execution_id')}:meta.measurements:{sample_index}:{mid}"
            )
            obs = self.record_observation(
                program_id,
                experiment_id,
                measurement_definition_id=str(mid),
                design_version_id=str(design_version_id),
                execution_link_id=execution_link_id,
                raw_value=row.get("value"),
                unit=row.get("unit"),
                source_type="attempt_runtime",
                source_artifact_ref=artifact,
                sample_index=sample_index,
                capture_method=str(row.get("capture_method") or "attempt_metadata.measurements"),
                actor=actor,
                observed_at=row.get("observed_at"),
                provider=row.get("provider"),
                model=row.get("model"),
                idempotency_key=(
                    f"{idempotency_key}:{mid}:{sample_index}"
                    if idempotency_key
                    else None
                ),
                allow_runtime_source=True,
            )
            recorded.append(obs)
        return {
            "experiment_id": experiment_id,
            "execution_link_id": execution_link_id,
            "design_version_id": design_version_id,
            "observations": recorded,
            "count": len(recorded),
        }

    def list_observations(
        self,
        program_id: str,
        experiment_id: str,
        *,
        design_version_id: str | None = None,
        measurement_definition_id: str | None = None,
        execution_link_id: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            rows = self._list_observations_unlocked(program_id, experiment_id)
        filtered = []
        for row in rows:
            if design_version_id and row.get("design_version_id") != design_version_id:
                continue
            if (
                measurement_definition_id
                and row.get("measurement_definition_id") != measurement_definition_id
            ):
                continue
            if execution_link_id and row.get("execution_link_id") != execution_link_id:
                continue
            filtered.append(_public_observation(row))
        return {
            "experiment_id": experiment_id,
            "observations": filtered,
            "count": len(filtered),
        }

    def get_observation(
        self, program_id: str, experiment_id: str, observation_id: str
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            body = self._read_observation_unlocked(program_id, observation_id)
            if body is None or body.get("experiment_id") != experiment_id:
                raise ProgramError(
                    "unknown_observation",
                    "measurement observation was not found",
                    fields=["observation_id"],
                )
            return _public_observation(body)

    def close_experiment(
        self,
        program_id: str,
        experiment_id: str,
        *,
        actor: str = "operator.local",
        rationale: str | None = None,
        abandon: bool = False,
    ) -> dict[str, Any]:
        target = "abandoned" if abandon else "closed"
        if abandon and (not isinstance(rationale, str) or not rationale.strip()):
            raise ProgramError(
                "invalid_request",
                "abandon requires an explicit rationale",
                fields=["rationale"],
            )
        with self.programs._lock:
            exp = self._read_experiment_unlocked(program_id, experiment_id)
            if exp is None or exp.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_experiment",
                    "experiment was not found",
                    fields=["experiment_id"],
                )
            if exp.get("status") == target:
                return _public_experiment(exp)
            if exp.get("status") in {"closed", "abandoned"}:
                raise ProgramError(
                    "invalid_experiment_status",
                    f"cannot transition from {exp.get('status')} to {target}",
                    fields=["status"],
                )
            exp["status"] = target
            exp["status_reason"] = (rationale or target)[:4000]
            exp["closed_at"] = _now()
            exp["updated_at"] = exp["closed_at"]
            self._write_experiment_unlocked(program_id, exp)
            self.events.append_with_event_id_unlocked(
                program_id,
                "experiment_closed",
                event_id=deterministic_event_id(experiment_id, "experiment_closed", target),
                payload={
                    "experiment_id": experiment_id,
                    "status": target,
                    "actor": actor,
                    "rationale": rationale,
                },
            )
            return _public_experiment(exp)


    def _validate_execution_ref(
        self, program_id: str, kind: str, execution_id: str
    ) -> None:
        if kind == "attempt":
            if _ATT.fullmatch(execution_id) is None:
                raise ProgramError(
                    "missing_execution_record",
                    "attempt id is invalid",
                    fields=["execution_id"],
                )
            if self.attempts is None:
                raise ProgramError(
                    "missing_execution_record",
                    "AttemptStore unavailable",
                    fields=["execution_id"],
                )
            att = self.attempts.get_attempt(execution_id, program_id=program_id)
            if att.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "attempt does not belong to this program",
                    fields=["execution_id"],
                )
            return
        if kind == "lab_session":
            # Honest limitation: require sess- prefix; do not invent session file.
            if not isinstance(execution_id, str) or not execution_id.startswith("sess-"):
                raise ProgramError(
                    "unsupported_execution_source",
                    "lab_session id must start with sess-",
                    fields=["execution_id"],
                )
            path = self.programs.workspace_root / ".arc" / "lab_sessions" / f"{execution_id}.json"
            if not path.is_file():
                raise ProgramError(
                    "missing_execution_record",
                    "lab session record was not found",
                    fields=["execution_id"],
                )
            return
        if kind == "l1_record":
            # L1 records are typically embedded in run artifacts — require opaque id string.
            if not isinstance(execution_id, str) or len(execution_id.strip()) < 8:
                raise ProgramError(
                    "missing_execution_record",
                    "l1_record id is invalid",
                    fields=["execution_id"],
                )
            # Fail closed: without a durable program-scoped L1 index, refuse fabrication.
            raise ProgramError(
                "unsupported_execution_source",
                "l1_record linking requires a persisted program-scoped L1 index (deferred)",
                fields=["execution_kind"],
            )
        raise ProgramError(
            "unsupported_execution_source",
            "unsupported execution kind",
            fields=["execution_kind"],
        )

    def _validate_hypothesis_ids(
        self, program_id: str, hypothesis_ids: list[str]
    ) -> list[str]:
        out = []
        for hid in hypothesis_ids:
            if not isinstance(hid, str) or _HYP.fullmatch(hid) is None:
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "hypothesis id is invalid",
                    fields=["hypothesis_ids"],
                )
            if self.hypotheses is None:
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "HypothesisStore is required",
                    fields=["hypothesis_ids"],
                )
            hyp = self.hypotheses.get_hypothesis(hid)
            if hyp.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "hypothesis does not belong to this program",
                    fields=["hypothesis_ids"],
                )
            out.append(hid)
        return _unique(out)

    def _validate_hypothesis_versions(
        self,
        program_id: str,
        version_ids: list[str],
        known_hyp_ids: list[str],
    ) -> list[str]:
        out = []
        for vid in version_ids:
            if not isinstance(vid, str) or _HVER.fullmatch(vid) is None:
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "hypothesis version id is invalid",
                    fields=["hypothesis_version_ids"],
                )
            if self.hypotheses is None:
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "HypothesisStore is required",
                    fields=["hypothesis_version_ids"],
                )
            path = self.hypotheses.root / program_id / "versions" / f"{vid}.json"
            if not path.is_file():
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "hypothesis version was not found",
                    fields=["hypothesis_version_ids"],
                )
            body = read_json_object(path, corrupt_code="corrupt_hypothesis")
            if body.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "hypothesis version program mismatch",
                    fields=["hypothesis_version_ids"],
                )
            hid = str(body.get("hypothesis_id") or "")
            if known_hyp_ids and hid not in known_hyp_ids:
                # Allow adding version that expands hyp set — caller merges
                pass
            out.append(vid)
        return _unique(out)

    def _validate_workstream_ids(
        self, program_id: str, workstream_ids: list[str]
    ) -> list[str]:
        out = []
        for wid in workstream_ids:
            if not isinstance(wid, str) or _WS.fullmatch(wid) is None:
                raise ProgramError(
                    "invalid_workstream",
                    "workstream id is invalid",
                    fields=["workstream_ids"],
                )
            if self.workstreams is None:
                raise ProgramError(
                    "invalid_workstream",
                    "WorkstreamStore is required",
                    fields=["workstream_ids"],
                )
            ws = self.workstreams.get_workstream(program_id, wid, refresh=False)
            if ws.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "workstream does not belong to this program",
                    fields=["workstream_ids"],
                )
            out.append(wid)
        return _unique(out)

    def _normalise_design(self, design: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(design, Mapping):
            raise ProgramError(
                "invalid_experiment_design", "design must be an object", fields=["design"]
            )
        out: dict[str, Any] = {}
        for key in (
            "research_question",
            "rationale",
            "control_condition",
            "procedure",
        ):
            val = design.get(key)
            if val is None:
                continue
            if not isinstance(val, str):
                raise ProgramError(
                    "invalid_experiment_design",
                    f"{key} must be a string",
                    fields=[key],
                )
            out[key] = val.strip()[:20_000]
        for key in (
            "hypothesis_version_ids",
            "independent_variables",
            "dependent_variables",
            "controlled_variables",
            "conditions",
            "measurement_methods",
            "success_criteria",
            "failure_criteria",
            "expected_observations",
            "constraints",
            "resources",
            "risks",
            "evidence_requirements",
        ):
            val = design.get(key)
            if val is None:
                out[key] = []
                continue
            if not isinstance(val, list):
                raise ProgramError(
                    "invalid_experiment_design",
                    f"{key} must be a list",
                    fields=[key],
                )
            out[key] = [str(item)[:2000] for item in val if item is not None][:64]
        for key in ("execution_requirements", "reproducibility"):
            val = design.get(key)
            if val is None:
                out[key] = {}
            elif isinstance(val, dict):
                out[key] = dict(val)
            else:
                raise ProgramError(
                    "invalid_experiment_design",
                    f"{key} must be an object",
                    fields=[key],
                )
        from programs.measurements import (
            normalize_measurement_definitions,
            normalize_structured_criteria,
        )

        definitions = normalize_measurement_definitions(design.get("measurement_definitions"))
        out["measurement_definitions"] = definitions
        out["structured_criteria"] = normalize_structured_criteria(
            design.get("structured_criteria"), definitions
        )
        return out

    def _propose_fingerprint(
        self,
        title: str,
        question: str,
        rationale: str,
        hyp_ids: list[str],
        hver_ids: list[str],
        ws_ids: list[str],
    ) -> str:
        payload = {
            "title": title,
            "research_question": question,
            "rationale": rationale,
            "hypothesis_ids": hyp_ids,
            "hypothesis_version_ids": hver_ids,
            "workstream_ids": ws_ids,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


    def _program_root(self, program_id: str) -> Path:
        path = self.root / program_id
        (path / "designs").mkdir(parents=True, exist_ok=True)
        (path / "evidence_links").mkdir(parents=True, exist_ok=True)
        (path / "execution_links").mkdir(parents=True, exist_ok=True)
        (path / "observations").mkdir(parents=True, exist_ok=True)
        (path / "conversions").mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _experiment_path(self, program_id: str, experiment_id: str) -> Path:
        return self._program_root(program_id) / f"{experiment_id}.json"

    def _design_path(self, program_id: str, design_version_id: str) -> Path:
        return self._program_root(program_id) / "designs" / f"{design_version_id}.json"

    def _evidence_link_path(self, program_id: str, link_id: str) -> Path:
        return self._program_root(program_id) / "evidence_links" / f"{link_id}.json"

    def _execution_link_path(self, program_id: str, link_id: str) -> Path:
        return self._program_root(program_id) / "execution_links" / f"{link_id}.json"

    def _observation_path(self, program_id: str, observation_id: str) -> Path:
        return self._program_root(program_id) / "observations" / f"{observation_id}.json"

    def _convert_path(self, program_id: str, op_id: str) -> Path:
        return self._program_root(program_id) / "conversions" / f"{op_id}.json"

    def _idem_path(self, program_id: str) -> Path:
        return self._program_root(program_id) / "indexes" / "_idempotency.json"

    def _read_experiment_unlocked(
        self, program_id: str, experiment_id: str
    ) -> dict[str, Any] | None:
        if _EXR.fullmatch(experiment_id) is None:
            return None
        path = self._experiment_path(program_id, experiment_id)
        if not path.is_file():
            return None
        body = read_json_object(path, corrupt_code="corrupt_experiment")
        if body.get("kind") != EXPERIMENT_KIND:
            raise ProgramError(
                "corrupt_experiment", "invalid experiment kind", fields=["kind"]
            )
        return body

    def _write_experiment_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._experiment_path(program_id, str(body["experiment_id"])), dict(body)
        )

    def _read_design_unlocked(
        self, program_id: str, design_version_id: str
    ) -> dict[str, Any] | None:
        if _EXDV.fullmatch(design_version_id) is None:
            return None
        path = self._design_path(program_id, design_version_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_experiment")

    def _write_design_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._design_path(program_id, str(body["design_version_id"])), dict(body)
        )

    def _list_experiments_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id)
        rows = []
        for path in sorted(root.glob("exr-*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_experiment"))
            except ProgramError:
                continue
        return rows

    def _read_evidence_link_unlocked(
        self, program_id: str, link_id: str
    ) -> dict[str, Any] | None:
        path = self._evidence_link_path(program_id, link_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_experiment")

    def _list_evidence_links_unlocked(
        self, program_id: str, experiment_id: str
    ) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "evidence_links"
        rows = []
        for path in sorted(root.glob("exel-*.json")):
            try:
                row = read_json_object(path, corrupt_code="corrupt_experiment")
            except ProgramError:
                continue
            if row.get("experiment_id") == experiment_id:
                rows.append(row)
        return rows

    def _read_execution_link_unlocked(
        self, program_id: str, link_id: str
    ) -> dict[str, Any] | None:
        path = self._execution_link_path(program_id, link_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_experiment")

    def _list_execution_links_unlocked(
        self, program_id: str, experiment_id: str
    ) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "execution_links"
        rows = []
        for path in sorted(root.glob("exxl-*.json")):
            try:
                row = read_json_object(path, corrupt_code="corrupt_experiment")
            except ProgramError:
                continue
            if row.get("experiment_id") == experiment_id:
                rows.append(row)
        return rows

    def _read_observation_unlocked(
        self, program_id: str, observation_id: str
    ) -> dict[str, Any] | None:
        path = self._observation_path(program_id, observation_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_experiment")

    def _list_observations_unlocked(
        self, program_id: str, experiment_id: str
    ) -> list[dict[str, Any]]:
        root = self._program_root(program_id) / "observations"
        rows = []
        for path in sorted(root.glob("mobs-*.json")):
            try:
                row = read_json_object(path, corrupt_code="corrupt_experiment")
            except ProgramError:
                continue
            if row.get("experiment_id") == experiment_id:
                rows.append(row)
        return rows

    def _read_convert_unlocked(
        self, program_id: str, op_id: str
    ) -> dict[str, Any] | None:
        path = self._convert_path(program_id, op_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_experiment")

    def _write_convert_unlocked(
        self, program_id: str, body: Mapping[str, Any]
    ) -> None:
        atomic_write_json(
            self._convert_path(program_id, str(body["conversion_operation_id"])),
            dict(body),
        )

    def _lookup_idem_unlocked(
        self, program_id: str, bucket: str, key: str
    ) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_experiment")
        val = (data.get(bucket) or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(
        self, program_id: str, bucket: str, key: str, entity_id: str
    ) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_experiment")
            except ProgramError:
                data = {}
        data.setdefault(bucket, {})[key] = entity_id
        atomic_write_json(path, data)

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id", "program id is invalid", fields=["program_id"]
            )
        self.programs.get_program(program_id)

    def _require_idem(self, key: str) -> str:
        if not isinstance(key, str) or not key.strip() or _IDEM.fullmatch(key.strip()) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency_key is invalid",
                fields=["idempotency_key"],
            )
        return key.strip()


def _require_text(value: object, field: str, *, max_len: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    clean = value.strip()
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _public_experiment(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "experiment_id": body.get("experiment_id"),
        "program_id": body.get("program_id"),
        "title": body.get("title"),
        "research_question": body.get("research_question"),
        "rationale": body.get("rationale"),
        "status": body.get("status"),
        "hypothesis_ids": list(body.get("hypothesis_ids") or []),
        "hypothesis_version_ids": list(body.get("hypothesis_version_ids") or []),
        "workstream_ids": list(body.get("workstream_ids") or []),
        "current_design_version_id": body.get("current_design_version_id"),
        "design_version_ids": list(body.get("design_version_ids") or []),
        "reconciliation_decision_id": body.get("reconciliation_decision_id"),
        "strategy_proposal_id": body.get("strategy_proposal_id"),
        "architect_plan_id": body.get("architect_plan_id"),
        "provenance": dict(body.get("provenance") or {}),
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "closed_at": body.get("closed_at"),
        "status_reason": body.get("status_reason"),
    }


def _public_experiment_summary(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "experiment_id": body.get("experiment_id"),
        "program_id": body.get("program_id"),
        "title": body.get("title"),
        "status": body.get("status"),
        "hypothesis_ids": list(body.get("hypothesis_ids") or []),
        "hypothesis_version_ids": list(body.get("hypothesis_version_ids") or []),
        "workstream_ids": list(body.get("workstream_ids") or []),
        "current_design_version_id": body.get("current_design_version_id"),
        "updated_at": body.get("updated_at"),
    }


def _public_design(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "design_version_id": body.get("design_version_id"),
        "experiment_id": body.get("experiment_id"),
        "program_id": body.get("program_id"),
        "revision": body.get("revision"),
        "revision_of": body.get("revision_of"),
        "content_hash": body.get("content_hash"),
        "research_question": body.get("research_question"),
        "rationale": body.get("rationale"),
        "hypothesis_ids": list(body.get("hypothesis_ids") or []),
        "hypothesis_version_ids": list(body.get("hypothesis_version_ids") or []),
        "independent_variables": list(body.get("independent_variables") or []),
        "dependent_variables": list(body.get("dependent_variables") or []),
        "controlled_variables": list(body.get("controlled_variables") or []),
        "conditions": list(body.get("conditions") or []),
        "control_condition": body.get("control_condition"),
        "procedure": body.get("procedure"),
        "measurement_methods": list(body.get("measurement_methods") or []),
        "success_criteria": list(body.get("success_criteria") or []),
        "failure_criteria": list(body.get("failure_criteria") or []),
        "expected_observations": list(body.get("expected_observations") or []),
        "constraints": list(body.get("constraints") or []),
        "resources": list(body.get("resources") or []),
        "execution_requirements": dict(body.get("execution_requirements") or {}),
        "risks": list(body.get("risks") or []),
        "evidence_requirements": list(body.get("evidence_requirements") or []),
        "reproducibility": dict(body.get("reproducibility") or {}),
        "measurement_definitions": list(body.get("measurement_definitions") or []),
        "structured_criteria": list(body.get("structured_criteria") or []),
        "complete": body.get("complete"),
        "missing_information": list(body.get("missing_information") or []),
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
    }


def _public_observation(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "observation_id": body.get("observation_id"),
        "program_id": body.get("program_id"),
        "experiment_id": body.get("experiment_id"),
        "design_version_id": body.get("design_version_id"),
        "measurement_definition_id": body.get("measurement_definition_id"),
        "execution_link_id": body.get("execution_link_id"),
        "execution_kind": body.get("execution_kind"),
        "execution_id": body.get("execution_id"),
        "attempt_id": body.get("attempt_id"),
        "sample_index": body.get("sample_index"),
        "source_type": body.get("source_type"),
        "source_artifact_ref": body.get("source_artifact_ref"),
        "capture_method": body.get("capture_method"),
        "original_value": body.get("original_value"),
        "original_unit": body.get("original_unit"),
        "normalized_value": body.get("normalized_value"),
        "normalized_unit": body.get("normalized_unit"),
        "conversion_rule_version": body.get("conversion_rule_version"),
        "validation_status": body.get("validation_status"),
        "validation_findings": list(body.get("validation_findings") or []),
        "provider": body.get("provider"),
        "model": body.get("model"),
        "actor": body.get("actor"),
        "observed_at": body.get("observed_at"),
        "created_at": body.get("created_at"),
        "idempotency_key": body.get("idempotency_key"),
    }


CLOSED_LOOP_STEP_ORDER = (
    "hypothesis",
    "experiment",
    "execution",
    "measurement",
    "evaluation",
    "revision_proposal",
    "next_experiment",
)
CLOSED_LOOP_CONTRACT_VERSION = 1


def _step(
    step_id: str,
    *,
    status: str,
    label: str,
    detail: str | None = None,
    refs: dict[str, Any] | None = None,
    blocking: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "label": label,
        "status": status,
        "detail": detail,
        "refs": dict(refs or {}),
        "blocking_reasons": list(blocking or []),
    }


class ClosedLoopCycleProjector:
    """Read-only closed-loop projection for operator UI (no auto-loop)."""

    def __init__(
        self,
        experiments: ExperimentStore,
        *,
        evaluations: Any | None = None,
        replan: Any | None = None,
        hypotheses: HypothesisStore | None = None,
    ) -> None:
        self.experiments = experiments
        self.evaluations = evaluations
        self.replan = replan
        self.hypotheses = hypotheses or experiments.hypotheses

    def project_program(
        self,
        program_id: str,
        *,
        experiment_id: str | None = None,
        limit: int = 12,
    ) -> dict[str, Any]:
        self.experiments._require_program(program_id)
        listed = self.experiments.list_experiments(program_id, limit=max(1, min(limit, 50)))
        rows = list(listed.get("experiments") or [])
        if experiment_id:
            target = experiment_id
        elif rows:
            open_rows = [
                r
                for r in rows
                if r.get("status") not in {"closed", "abandoned"}
            ]
            pick = open_rows[0] if open_rows else rows[0]
            target = str(pick.get("experiment_id") or "")
        else:
            target = None
        cycles = []
        if target:
            cycles.append(self.project_experiment(program_id, target))
        return {
            "kind": "research_closed_loop_cycle",
            "schema_version": CLOSED_LOOP_CONTRACT_VERSION,
            "program_id": program_id,
            "primary_experiment_id": target,
            "experiments_considered": len(rows),
            "cycles": cycles,
            "operator_gates": _operator_gates(),
            "auto_loop_execution": False,
        }

    def project_experiment(self, program_id: str, experiment_id: str) -> dict[str, Any]:
        exp = self.experiments.get_experiment(program_id, experiment_id)
        design = exp.get("current_design") or {}
        hver_ids = list(
            design.get("hypothesis_version_ids")
            or exp.get("hypothesis_version_ids")
            or []
        )
        hyp_ids = list(design.get("hypothesis_ids") or exp.get("hypothesis_ids") or [])
        design_version_id = exp.get("current_design_version_id")
        executions = self.experiments.list_executions(program_id, experiment_id)
        exec_rows = list(executions.get("executions") or [])
        observations = self.experiments.list_observations(
            program_id,
            experiment_id,
            design_version_id=str(design_version_id) if design_version_id else None,
        )
        obs_rows = list(observations.get("observations") or [])
        eval_rows: list[dict[str, Any]] = []
        latest_eval: dict[str, Any] | None = None
        latest_version: dict[str, Any] | None = None
        proposed_actions: list[dict[str, Any]] = []
        if self.evaluations is not None:
            from programs.evaluations import proposed_next_actions_from_version

            listed = self.evaluations.list_evaluations(
                program_id, evaluation_type="experiment_execution", limit=100
            )
            for item in listed.get("evaluations") or []:
                subject = item.get("subject") or {}
                if subject.get("experiment_id") != experiment_id:
                    continue
                got = self.evaluations.get_evaluation(program_id, item["evaluation_id"])
                eval_rows.append(got)
            if eval_rows:
                latest_eval = eval_rows[-1]
                latest_version = latest_eval.get("version")
                if isinstance(latest_version, dict):
                    proposed_actions = proposed_next_actions_from_version(
                        latest_version,
                        evaluation_id=str(
                            (latest_eval.get("evaluation") or {}).get("evaluation_id") or ""
                        ),
                    )

        replan_pending: list[dict[str, Any]] = []
        if self.replan is not None:
            chains = self.replan.list_chains(program_id, limit=20)
            for chain in chains.get("chains") or []:
                rnd_id = chain.get("latest_round_id")
                if not rnd_id:
                    continue
                try:
                    rnd = self.replan.get_round(program_id, str(rnd_id))
                except ProgramError:
                    continue
                if rnd.get("status") == "awaiting_operator_review":
                    replan_pending.append(
                        {
                            "chain_id": chain.get("chain_id"),
                            "round_id": rnd.get("round_id"),
                            "round_number": rnd.get("round_number"),
                            "proposal_summary": (rnd.get("proposal") or {}).get(
                                "change_summary"
                            ),
                        }
                    )
                    for rec in rnd.get("recommendations") or []:
                        if rec.get("classification") != "actionable" or not rec.get(
                            "selected"
                        ):
                            continue
                        proposed_actions.append(
                            {
                                "kind": "replan_recommendation",
                                "action_id": rec.get("recommendation_id"),
                                "label": str(rec.get("action") or "")[:240],
                                "rationale": rec.get("classification_reason"),
                                "round_id": rnd.get("round_id"),
                                "verified": False,
                                "auto_execute_forbidden": True,
                                "suggested_operator_steps": [
                                    "replan_round_accept",
                                    "replan_round_materialize",
                                ],
                            }
                        )

        steps = self._build_steps(
            exp=exp,
            design=design,
            hver_ids=hver_ids,
            hyp_ids=hyp_ids,
            design_version_id=design_version_id,
            exec_rows=exec_rows,
            obs_rows=obs_rows,
            latest_version=latest_version,
            proposed_actions=proposed_actions,
            replan_pending=replan_pending,
        )
        active_index = 0
        for index, step in enumerate(steps):
            if step["status"] in {"active", "pending"}:
                active_index = index
                break
            active_index = index

        return {
            "kind": "research_closed_loop_cycle_experiment",
            "schema_version": CLOSED_LOOP_CONTRACT_VERSION,
            "program_id": program_id,
            "experiment_id": experiment_id,
            "experiment_status": exp.get("status"),
            "hypothesis_version_ids": hver_ids,
            "hypothesis_ids": hyp_ids,
            "design_version_id": design_version_id,
            "design_content_hash": design.get("content_hash"),
            "steps": steps,
            "active_step_index": active_index,
            "proposed_next_actions": proposed_actions,
            "replan_pending_review": replan_pending,
            "evaluations_count": len(eval_rows),
            "latest_evaluation": {
                "evaluation_id": (latest_eval or {}).get("evaluation", {}).get(
                    "evaluation_id"
                ),
                "evaluation_version_id": (latest_version or {}).get(
                    "evaluation_version_id"
                ),
                "outcome": (latest_version or {}).get("outcome"),
                "verified": False,
            }
            if latest_eval
            else None,
            "operator_gates": _operator_gates(),
            "auto_loop_execution": False,
        }

    def _build_steps(
        self,
        *,
        exp: Mapping[str, Any],
        design: Mapping[str, Any],
        hver_ids: list[str],
        hyp_ids: list[str],
        design_version_id: str | None,
        exec_rows: list[dict[str, Any]],
        obs_rows: list[dict[str, Any]],
        latest_version: dict[str, Any] | None,
        proposed_actions: list[dict[str, Any]],
        replan_pending: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = []

        if hver_ids:
            hyp_status = "complete"
            detail = f"{len(hver_ids)} pinned hypothesis version(s)"
        elif hyp_ids:
            hyp_status = "active"
            detail = "Hypothesis heads linked; pin exact versions on design"
        else:
            hyp_status = "pending"
            detail = "Link hypotheses and pin hypothesis_version_ids on design"
        steps.append(
            _step(
                "hypothesis",
                status=hyp_status,
                label="Hypothesis",
                detail=detail,
                refs={
                    "hypothesis_ids": hyp_ids,
                    "hypothesis_version_ids": hver_ids,
                },
            )
        )

        if design_version_id:
            exp_status = "complete" if design.get("complete") else "active"
            exp_detail = f"Design {design_version_id} revision {design.get('revision')}"
        elif exp.get("status") == "proposed":
            exp_status = "active"
            exp_detail = "Proposal recorded; create immutable design version"
        else:
            exp_status = "pending"
            exp_detail = "No design version published"
        steps.append(
            _step(
                "experiment",
                status=exp_status,
                label="Experiment design",
                detail=exp_detail,
                refs={
                    "experiment_id": exp.get("experiment_id"),
                    "design_version_id": design_version_id,
                    "content_hash": design.get("content_hash"),
                    "hypothesis_version_ids": list(
                        design.get("hypothesis_version_ids") or hver_ids
                    ),
                },
            )
        )

        if exec_rows:
            ex_status = "complete"
            ex_detail = f"{len(exec_rows)} execution association(s)"
        else:
            ex_status = "pending"
            ex_detail = "Link Attempt or lab session after operator authorization"
        steps.append(
            _step(
                "execution",
                status=ex_status,
                label="Execution",
                detail=ex_detail,
                refs={
                    "execution_link_ids": [
                        r.get("execution_link_id") for r in exec_rows
                    ],
                    "design_version_id": design_version_id,
                },
                blocking=["no_auto_execution"] if not exec_rows else None,
            )
        )

        if obs_rows:
            meas_status = "complete"
            meas_detail = f"{len(obs_rows)} persisted observation(s)"
        elif exec_rows:
            meas_status = "active"
            meas_detail = "Execution linked; extract or record measurements"
        else:
            meas_status = "blocked"
            meas_detail = "Measurements require completed execution linkage"
        steps.append(
            _step(
                "measurement",
                status=meas_status,
                label="Measurement",
                detail=meas_detail,
                refs={
                    "observation_ids": [o.get("observation_id") for o in obs_rows],
                    "count": len(obs_rows),
                },
            )
        )

        if latest_version:
            eval_status = "complete"
            eval_detail = f"Outcome {latest_version.get('outcome')!r} (unverified)"
        elif obs_rows or exec_rows:
            eval_status = "active"
            eval_detail = "Run experiment execution evaluation against pinned design"
        else:
            eval_status = "blocked"
            eval_detail = "Evaluation requires execution and/or observations"
        steps.append(
            _step(
                "evaluation",
                status=eval_status,
                label="Evaluation",
                detail=eval_detail,
                refs={
                    "evaluation_version_id": (latest_version or {}).get(
                        "evaluation_version_id"
                    ),
                    "outcome": (latest_version or {}).get("outcome"),
                    "verified": False,
                },
            )
        )

        if proposed_actions or replan_pending:
            rev_status = "active" if replan_pending else "complete"
            rev_detail = (
                f"{len(proposed_actions)} advisory proposal(s); "
                f"{len(replan_pending)} replan round(s) awaiting review"
            )
        elif latest_version:
            rev_status = "active"
            rev_detail = "No proposals yet — derive from evaluation or M8 synthesis"
        else:
            rev_status = "blocked"
            rev_detail = "Revision proposals follow evaluation"
        steps.append(
            _step(
                "revision_proposal",
                status=rev_status,
                label="Revision proposal",
                detail=rev_detail,
                refs={
                    "proposed_action_ids": [
                        a.get("action_id") for a in proposed_actions if a.get("action_id")
                    ],
                    "replan_round_ids": [r.get("round_id") for r in replan_pending],
                },
            )
        )

        next_blocked = []
        if not proposed_actions:
            next_blocked.append("no_proposal_without_evaluation")
        if replan_pending:
            next_blocked.append("replan_awaiting_operator_review")
        next_status = "active" if proposed_actions and not replan_pending else "pending"
        if replan_pending:
            next_status = "blocked"
        steps.append(
            _step(
                "next_experiment",
                status=next_status,
                label="Next experiment",
                detail=(
                    "Operator must acknowledge proposal before proposing a follow-up experiment"
                ),
                refs={"proposed_next_actions": proposed_actions[:8]},
                blocking=next_blocked or ["operator_gate_required"],
            )
        )
        return steps


def _operator_gates() -> dict[str, Any]:
    return {
        "next_experiment": {
            "required": True,
            "auto_execute_forbidden": True,
            "description": "Explicit operator acknowledgment before propose_experiment / design revision",
        },
        "replan_accept": {
            "required": True,
            "auto_execute_forbidden": True,
            "description": "M9 accept/materialize requires operator decision; never auto-accept",
        },
    }


__all__ = [
    "CLOSED_LOOP_CONTRACT_VERSION",
    "CLOSED_LOOP_STEP_ORDER",
    "CONTRACT_VERSION",
    "ClosedLoopCycleProjector",
    "EXPERIMENT_STATUSES",
    "ExperimentStore",
    "design_content_hash",
    "deterministic_event_id",
]
