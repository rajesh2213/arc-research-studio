"""E3 — Program-scoped research evaluation and replication assessment.

Durable evaluations pinned to exact ExperimentDesignVersions and HypothesisVersions.
Operational Attempt completion is never scientific success. F4 remains sole verification.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any, Mapping

from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

CONTRACT_VERSION = 1
METHODOLOGY_VERSION = "e3.research_evaluation.v1"
MEASUREMENT_METHODOLOGY_VERSION = "e3.1.structured_measurements.v1"
EVALUATION_KIND = "research_evaluation"
VERSION_KIND = "research_evaluation_version"
OP_KIND = "research_evaluation_operation"

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_EVAL = re.compile(r"^eval-[a-z0-9]{8,32}\Z")
_EVALV = re.compile(r"^evalv-[a-z0-9]{8,32}\Z")
_EVOP = re.compile(r"^evop-[a-z0-9]{8,32}\Z")
_EXR = re.compile(r"^exr-[a-z0-9]{8,32}\Z")
_EXDV = re.compile(r"^exdv-[a-z0-9]{8,32}\Z")
_EXX = re.compile(r"^exxl-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_HVER = re.compile(r"^hver-[a-z0-9]{8,32}\Z")
_ATT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_EOCC = re.compile(r"^eocc-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

EVALUATION_TYPES = frozenset(
    {
        "experiment_execution",
        "multi_execution_comparison",
        "hypothesis_version_assessment",
        "replication_assessment",
    }
)
EXPERIMENT_OUTCOMES = frozenset(
    {
        "supports_success_criteria",
        "supports_failure_criteria",
        "mixed_observations",
        "inconclusive",
        "insufficient_data",
        "execution_invalid",
        "not_evaluable",
    }
)
HYPOTHESIS_ASSESSMENTS = frozenset(
    {
        "supported_by_available_evidence",
        "contradicted_by_available_evidence",
        "mixed_evidence",
        "insufficient_evidence",
        "not_assessed",
    }
)
REPLICATION_CLASSES = frozenset(
    {
        "reused_evidence",
        "separate_observations",
        "distinct_executions",
        "repeatability_candidate",
        "reproducibility_candidate",
        "replication_candidate",
        "independence_supported",
        "independence_unestablished",
        "not_comparable",
    }
)
ELIGIBILITY = frozenset(
    {
        "eligible",
        "limited_incomplete",
        "partial",
        "not_eligible",
        "reference_only",
        "unsupported",
    }
)


def deterministic_event_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"pevt-{digest}"


def _now() -> str:
    import time

    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _stable_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint_payload(payload: Mapping[str, Any]) -> str:
    return "sha256:" + hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


class EvaluationStore:
    """Durable Program-scoped research evaluation ledger."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        experiments: Any | None = None,
        hypotheses: Any | None = None,
        evidence: Any | None = None,
        shared_evidence: Any | None = None,
        attempts: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "evaluations"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self.experiments = experiments
        self.hypotheses = hypotheses
        self.evidence = evidence
        self.shared_evidence = shared_evidence
        self.attempts = attempts


    def evaluate_experiment_execution(
        self,
        program_id: str,
        *,
        experiment_id: str,
        execution_link_id: str,
        design_version_id: str | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Evaluate one eligible Attempt-linked execution against its exact design."""
        self._require_program(program_id)
        if self.experiments is None:
            raise ProgramError(
                "missing_experiment_store",
                "ExperimentStore is required",
                fields=["experiment_id"],
            )
        key = self._validate_idem(idempotency_key)
        if key:
            existing = self._idem_lookup(program_id, "experiment_execution", key)
            if existing is not None:
                return self.get_evaluation(program_id, existing)

        experiment = self.experiments.get_experiment(program_id, experiment_id)
        if experiment.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "experiment does not belong to this program",
                fields=["experiment_id"],
            )
        outcome = self.experiments.get_execution_outcome(
            program_id, experiment_id, execution_link_id
        )
        link_design = outcome.get("design_version_id")
        pinned_design = design_version_id or link_design
        if not pinned_design:
            raise ProgramError(
                "invalid_experiment_design",
                "execution link has no design version",
                fields=["design_version_id"],
            )
        if design_version_id and link_design and design_version_id != link_design:
            raise ProgramError(
                "design_version_mismatch",
                "requested design version does not match the execution link",
                fields=["design_version_id"],
            )
        design = self.experiments.get_design_version(
            program_id, experiment_id, str(pinned_design)
        )
        eligibility = self._classify_execution_eligibility(outcome)
        observations = self._collect_observations(
            program_id, experiment_id, execution_link_id, outcome
        )
        measurement_obs = self._collect_measurement_observations(
            program_id, experiment_id, execution_link_id, str(pinned_design)
        )
        criterion_results = self._assess_design_criteria(
            design, observations, eligibility, measurement_observations=measurement_obs
        )
        stats = self._measurement_statistics(design, measurement_obs)
        scientific = self._aggregate_experiment_outcome(criterion_results, eligibility)
        manifest = {
            "evaluation_type": "experiment_execution",
            "program_id": program_id,
            "experiment_id": experiment_id,
            "design_version_id": pinned_design,
            "design_content_hash": design.get("content_hash"),
            "execution_link_id": execution_link_id,
            "execution": {
                "kind": outcome.get("execution_kind"),
                "execution_id": outcome.get("execution_id"),
                "status": outcome.get("status"),
                "eligibility": eligibility,
                "scientifically_successful": None,
                "note": outcome.get("note") or outcome.get("limitation"),
                "output_refs": list(outcome.get("output_refs") or []),
            },
            "hypothesis_version_ids": list(design.get("hypothesis_version_ids") or []),
            "success_criteria": list(design.get("success_criteria") or []),
            "failure_criteria": list(design.get("failure_criteria") or []),
            "measurement_definitions": list(design.get("measurement_definitions") or []),
            "structured_criteria": list(design.get("structured_criteria") or []),
            "observations": observations,
            "measurement_observations": [
                {
                    "observation_id": o.get("observation_id"),
                    "measurement_definition_id": o.get("measurement_definition_id"),
                    "normalized_value": o.get("normalized_value"),
                    "normalized_unit": o.get("normalized_unit"),
                    "original_value": o.get("original_value"),
                    "original_unit": o.get("original_unit"),
                    "validation_status": o.get("validation_status"),
                    "source_type": o.get("source_type"),
                    "source_artifact_ref": o.get("source_artifact_ref"),
                    "sample_index": o.get("sample_index"),
                    "conversion_rule_version": o.get("conversion_rule_version"),
                }
                for o in measurement_obs
            ],
            "measurement_methodology_version": MEASUREMENT_METHODOLOGY_VERSION,
            "evidence_ids": sorted(
                {o["evidence_id"] for o in observations if o.get("evidence_id")}
            ),
            "occurrence_ids": sorted(
                {o["occurrence_id"] for o in observations if o.get("occurrence_id")}
            ),
        }
        input_fp = fingerprint_payload(manifest)
        version_body = {
            "evaluation_type": "experiment_execution",
            "outcome": scientific,
            "operational_status": outcome.get("status"),
            "eligibility": eligibility,
            "criterion_results": criterion_results,
            "measurement_statistics": stats,
            "hypothesis_assessment": "not_assessed",
            "replication": None,
            "verified": False,
            "limitations": self._limitations_for(eligibility, criterion_results),
            "uncertainty": (
                "Evaluation is provisional and unverified. "
                "Runtime completion is not scientific success."
            ),
            "methodology_version": METHODOLOGY_VERSION,
            "measurement_methodology_version": MEASUREMENT_METHODOLOGY_VERSION
            if measurement_obs or design.get("structured_criteria")
            else None,
            "input_manifest": manifest,
            "input_fingerprint": input_fp,
        }
        published = self._publish(
            program_id,
            evaluation_type="experiment_execution",
            subject={
                "experiment_id": experiment_id,
                "design_version_id": pinned_design,
                "execution_link_id": execution_link_id,
                "hypothesis_version_ids": list(design.get("hypothesis_version_ids") or []),
            },
            version_body=version_body,
            actor=actor,
            idempotency_scope="experiment_execution",
            idempotency_key=key,
            event_type="experiment_evaluated",
        )
        if design.get("structured_criteria") or measurement_obs:
            # Secondary typed event after durable publish (outside nested lock via _publish).
            version = published.get("version") or {}
            self.events.append(
                program_id,
                "measurement_evaluated",
                payload={
                    "evaluation_id": (published.get("evaluation") or {}).get(
                        "evaluation_id"
                    ),
                    "evaluation_version_id": version.get("evaluation_version_id"),
                    "experiment_id": experiment_id,
                    "observation_count": len(measurement_obs),
                    "outcome": scientific,
                },
            )
            self.events.append(
                program_id,
                "measurement_evaluation_version_created",
                payload={
                    "evaluation_id": (published.get("evaluation") or {}).get(
                        "evaluation_id"
                    ),
                    "evaluation_version_id": version.get("evaluation_version_id"),
                    "input_fingerprint": input_fp,
                },
            )
        return published

    def evaluate_hypothesis_version(
        self,
        program_id: str,
        *,
        hypothesis_id: str,
        hypothesis_version_id: str,
        experiment_ids: list[str] | None = None,
        evidence_ids: list[str] | None = None,
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Assess an exact HypothesisVersion against a bounded evidence/experiment scope."""
        self._require_program(program_id)
        if self.hypotheses is None:
            raise ProgramError(
                "missing_hypothesis_store",
                "HypothesisStore is required",
                fields=["hypothesis_id"],
            )
        key = self._validate_idem(idempotency_key)
        if key:
            existing = self._idem_lookup(program_id, "hypothesis_version_assessment", key)
            if existing is not None:
                return self.get_evaluation(program_id, existing)

        hyp = self.hypotheses.get_hypothesis(hypothesis_id)
        if hyp.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "hypothesis does not belong to this program",
                fields=["hypothesis_id"],
            )
        version = self._read_hypothesis_version(program_id, hypothesis_version_id)
        if version.get("hypothesis_id") != hypothesis_id:
            raise ProgramError(
                "invalid_hypothesis_version",
                "version does not belong to hypothesis",
                fields=["hypothesis_version_id"],
            )

        scoped_experiments = list(experiment_ids or [])
        scoped_evidence = list(evidence_ids or [])
        if not scoped_evidence and self.shared_evidence is not None:
            att = self.shared_evidence.list_attachments(
                program_id, hypothesis_version_id=hypothesis_version_id
            )
            scoped_evidence = sorted(
                {
                    str(row.get("evidence_id"))
                    for row in att.get("attachments") or []
                    if row.get("evidence_id")
                }
            )
        evidence_rows = []
        for eid in scoped_evidence:
            if _EVID.fullmatch(eid) is None:
                raise ProgramError(
                    "invalid_evidence_reference",
                    "evidence id is invalid",
                    fields=["evidence_ids"],
                )
            if self.evidence is None:
                raise ProgramError(
                    "missing_evidence_store",
                    "EvidenceStore is required",
                    fields=["evidence_ids"],
                )
            evid = self.evidence.get_evidence(program_id, eid)
            if evid.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "evidence does not belong to this program",
                    fields=["evidence_ids"],
                )
            evidence_rows.append(
                {
                    "evidence_id": eid,
                    "content_digest": evid.get("content_digest"),
                    "kind": evid.get("kind"),
                    "text": _evidence_text(evid),
                }
            )

        success = list(version.get("success_criteria") or [])
        failure = list(version.get("failure_criteria") or [])
        criterion_results = []
        for index, text in enumerate(success):
            criterion_results.append(
                self._match_textual_criterion(
                    kind="success",
                    index=index,
                    text=str(text),
                    evidence_rows=evidence_rows,
                )
            )
        for index, text in enumerate(failure):
            criterion_results.append(
                self._match_textual_criterion(
                    kind="failure",
                    index=index,
                    text=str(text),
                    evidence_rows=evidence_rows,
                )
            )
        assessment = self._aggregate_hypothesis_assessment(criterion_results, evidence_rows)
        manifest = {
            "evaluation_type": "hypothesis_version_assessment",
            "program_id": program_id,
            "hypothesis_id": hypothesis_id,
            "hypothesis_version_id": hypothesis_version_id,
            "content_hash": version.get("content_hash"),
            "success_criteria": success,
            "failure_criteria": failure,
            "experiment_ids": sorted(scoped_experiments),
            "evidence_ids": sorted(scoped_evidence),
            "evidence": evidence_rows,
        }
        input_fp = fingerprint_payload(manifest)
        version_body = {
            "evaluation_type": "hypothesis_version_assessment",
            "outcome": None,
            "operational_status": None,
            "eligibility": "eligible" if evidence_rows else "limited_incomplete",
            "criterion_results": criterion_results,
            "hypothesis_assessment": assessment,
            "replication": None,
            "verified": False,
            "limitations": (
                ["no_evidence_in_scope"]
                if not evidence_rows
                else ["provisional_textual_match_only"]
            ),
            "uncertainty": (
                "Hypothesis assessment is provisional and unverified. "
                "E3 does not apply F4 VerificationDecisions."
            ),
            "methodology_version": METHODOLOGY_VERSION,
            "input_manifest": manifest,
            "input_fingerprint": input_fp,
        }
        return self._publish(
            program_id,
            evaluation_type="hypothesis_version_assessment",
            subject={
                "hypothesis_id": hypothesis_id,
                "hypothesis_version_id": hypothesis_version_id,
                "content_hash": version.get("content_hash"),
                "experiment_ids": sorted(scoped_experiments),
            },
            version_body=version_body,
            actor=actor,
            idempotency_scope="hypothesis_version_assessment",
            idempotency_key=key,
            event_type="hypothesis_version_assessed",
        )

    def compare_executions(
        self,
        program_id: str,
        *,
        execution_link_ids: list[str],
        actor: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Compare multiple execution links for repeatability / replication."""
        self._require_program(program_id)
        if self.experiments is None:
            raise ProgramError(
                "missing_experiment_store",
                "ExperimentStore is required",
                fields=["execution_link_ids"],
            )
        if len(execution_link_ids) < 2:
            raise ProgramError(
                "invalid_request",
                "at least two execution links are required",
                fields=["execution_link_ids"],
            )
        key = self._validate_idem(idempotency_key)
        if key:
            existing = self._idem_lookup(program_id, "replication_assessment", key)
            if existing is not None:
                return self.get_evaluation(program_id, existing)

        rows = []
        for link_id in execution_link_ids:
            if _EXX.fullmatch(link_id) is None:
                raise ProgramError(
                    "invalid_execution_link",
                    "execution link id is invalid",
                    fields=["execution_link_ids"],
                )
            found = None
            for exp in (self.experiments.list_experiments(program_id, limit=500).get("experiments") or []):
                executions = self.experiments.list_executions(
                    program_id, exp["experiment_id"]
                )
                for link in executions.get("executions") or []:
                    if link.get("execution_link_id") == link_id:
                        found = (exp["experiment_id"], link)
                        break
                if found:
                    break
            if found is None:
                raise ProgramError(
                    "unknown_execution_link",
                    "execution link was not found",
                    fields=["execution_link_ids"],
                )
            experiment_id, link = found
            if link.get("program_id") not in (None, program_id) and link.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "execution link program mismatch",
                    fields=["execution_link_ids"],
                )
            outcome = self.experiments.get_execution_outcome(
                program_id, experiment_id, link_id
            )
            design_version_id = link.get("design_version_id")
            measurement_defs: list[dict[str, Any]] = []
            measurement_obs: list[dict[str, Any]] = []
            if design_version_id:
                try:
                    design = self.experiments.get_design_version(
                        program_id, experiment_id, str(design_version_id)
                    )
                    measurement_defs = [
                        {
                            "measurement_definition_id": d.get("measurement_definition_id"),
                            "data_type": d.get("data_type"),
                            "unit": d.get("unit"),
                            "measurement_method": d.get("measurement_method"),
                        }
                        for d in (design.get("measurement_definitions") or [])
                    ]
                except ProgramError:
                    measurement_defs = []
                measurement_obs = self._collect_measurement_observations(
                    program_id,
                    experiment_id,
                    link_id,
                    str(design_version_id),
                )
            rows.append(
                {
                    "execution_link_id": link_id,
                    "experiment_id": experiment_id,
                    "design_version_id": design_version_id,
                    "execution_kind": link.get("execution_kind"),
                    "execution_id": link.get("execution_id"),
                    "status": outcome.get("status"),
                    "eligibility": self._classify_execution_eligibility(outcome),
                    "output_refs": list(outcome.get("output_refs") or []),
                    "measurement_definitions": measurement_defs,
                    "measurement_observation_ids": [
                        o.get("observation_id") for o in measurement_obs
                    ],
                    "measurement_sample_count": len(measurement_obs),
                }
            )

        replication = self._classify_replication(rows)
        measurement_compat = self._compare_measurement_contracts(rows)
        replication["measurement_compatibility"] = measurement_compat
        if measurement_compat.get("status") == "incompatible":
            replication["classification"] = "not_comparable"
            replication["rationale"] = (
                "Measurement definitions are not comparable across executions."
            )
            replication.setdefault("missing", []).append("comparable_measurement_definitions")
        # Matching numeric values never establish independence.
        if replication.get("classification") in {
            "replication_candidate",
            "independence_supported",
        }:
            replication["independence"] = "independence_unestablished"
            replication["note"] = (
                "Matching structured measurements do not prove independent replication."
            )
        manifest = {
            "evaluation_type": "replication_assessment",
            "program_id": program_id,
            "executions": rows,
            "measurement_compatibility": measurement_compat,
        }
        input_fp = fingerprint_payload(manifest)
        version_body = {
            "evaluation_type": "replication_assessment",
            "outcome": None,
            "operational_status": None,
            "eligibility": "eligible",
            "criterion_results": [],
            "hypothesis_assessment": "not_assessed",
            "replication": replication,
            "verified": False,
            "limitations": list(replication.get("missing") or []),
            "uncertainty": replication.get("rationale"),
            "methodology_version": METHODOLOGY_VERSION,
            "input_manifest": manifest,
            "input_fingerprint": input_fp,
        }
        return self._publish(
            program_id,
            evaluation_type="replication_assessment",
            subject={"execution_link_ids": list(execution_link_ids)},
            version_body=version_body,
            actor=actor,
            idempotency_scope="replication_assessment",
            idempotency_key=key,
            event_type="replication_assessed",
        )

    def get_evaluation(self, program_id: str, evaluation_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            head = self._read_eval_unlocked(program_id, evaluation_id)
            if head is None or head.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_evaluation",
                    "evaluation was not found",
                    fields=["evaluation_id"],
                )
            current = head.get("current_version_id")
            if not current:
                raise ProgramError(
                    "corrupt_evaluation",
                    "evaluation current version pointer is missing",
                    fields=["evaluation_id"],
                )
            version = self._read_version_unlocked(program_id, str(current))
            if version is None or version.get("evaluation_id") != evaluation_id:
                raise ProgramError(
                    "corrupt_evaluation",
                    "evaluation current version is missing or mismatched",
                    fields=["evaluation_id"],
                )
            return {
                "evaluation": _public_eval(head),
                "version": _public_version(version),
            }

    def list_evaluations(
        self,
        program_id: str,
        *,
        evaluation_type: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        limit = max(1, min(int(limit), 500))
        with self.programs._lock:
            rows = []
            root = self._prog_dir(program_id)
            if root.is_dir():
                for path in sorted(root.glob("eval-*.json")):
                    body = read_json_object(path, corrupt_code="corrupt_evaluation")
                    if body.get("program_id") != program_id:
                        continue
                    if evaluation_type and body.get("evaluation_type") != evaluation_type:
                        continue
                    rows.append(_public_eval(body))
                    if len(rows) >= limit:
                        break
        return {"evaluations": rows, "count": len(rows)}

    def list_versions(self, program_id: str, evaluation_id: str) -> dict[str, Any]:
        head = self.get_evaluation(program_id, evaluation_id)["evaluation"]
        with self.programs._lock:
            rows = []
            for vid in head.get("version_ids") or []:
                version = self._read_version_unlocked(program_id, str(vid))
                if version is None:
                    raise ProgramError(
                        "corrupt_evaluation",
                        "evaluation version missing from history",
                        fields=["version_id"],
                    )
                rows.append(_public_version(version))
        return {
            "evaluation_id": evaluation_id,
            "versions": rows,
            "count": len(rows),
        }

    def get_version(
        self, program_id: str, evaluation_id: str, version_id: str
    ) -> dict[str, Any]:
        self.get_evaluation(program_id, evaluation_id)
        with self.programs._lock:
            version = self._read_version_unlocked(program_id, version_id)
            if version is None or version.get("evaluation_id") != evaluation_id:
                raise ProgramError(
                    "unknown_evaluation_version",
                    "evaluation version was not found",
                    fields=["version_id"],
                )
            return _public_version(version)

    def list_for_synthesis_manifest(
        self, program_id: str, *, experiment_ids: list[str] | None = None
    ) -> list[dict[str, Any]]:
        """Bounded read model for M8 input manifests (exact version refs)."""
        listed = self.list_evaluations(program_id, limit=500)
        rows = []
        wanted = set(experiment_ids or [])
        for item in listed.get("evaluations") or []:
            subject = item.get("subject") or {}
            if wanted and subject.get("experiment_id") not in wanted:
                # include hypothesis/replication assessments without experiment filter
                if item.get("evaluation_type") == "experiment_execution":
                    continue
            got = self.get_evaluation(program_id, item["evaluation_id"])
            version = got["version"]
            manifest = version.get("input_manifest") or {}
            criterion_results = version.get("criterion_results") or []
            measurement_summary = []
            for row in criterion_results:
                if row.get("method") != "deterministic_structured_comparison":
                    continue
                structured = row.get("structured_result")
                measurement_summary.append(
                    {
                        "criterion_id": row.get("criterion_id"),
                        "criterion_kind": row.get("criterion_kind"),
                        "structured_result": structured,
                        "e3_result": row.get("result"),
                        "observation_ids": list(row.get("observation_ids") or []),
                        "observed_value": row.get("observed_value"),
                        "unit": row.get("unit"),
                        "missing": structured == "insufficient_data",
                        "invalid": structured == "invalid_measurement",
                        "unit_mismatch": structured == "unit_mismatch",
                    }
                )
            rows.append(
                {
                    "evaluation_id": item["evaluation_id"],
                    "evaluation_version_id": version["evaluation_version_id"],
                    "evaluation_type": item.get("evaluation_type"),
                    "input_fingerprint": version.get("input_fingerprint"),
                    "outcome": version.get("outcome"),
                    "hypothesis_assessment": version.get("hypothesis_assessment"),
                    "replication_classification": (version.get("replication") or {}).get(
                        "classification"
                    ),
                    "experiment_id": subject.get("experiment_id"),
                    "design_version_id": subject.get("design_version_id"),
                    "measurement_methodology_version": version.get(
                        "measurement_methodology_version"
                    )
                    or manifest.get("measurement_methodology_version"),
                    "measurement_observation_ids": [
                        o.get("observation_id")
                        for o in (manifest.get("measurement_observations") or [])
                        if o.get("observation_id")
                    ],
                    "measurement_criterion_results": measurement_summary,
                    "measurement_statistics": version.get("measurement_statistics") or [],
                    "verified": False,
                    "eligibility": "e3_evaluation_version",
                }
            )
        rows.sort(key=lambda r: r["evaluation_version_id"])
        return rows


    def _publish(
        self,
        program_id: str,
        *,
        evaluation_type: str,
        subject: dict[str, Any],
        version_body: dict[str, Any],
        actor: str,
        idempotency_scope: str,
        idempotency_key: str | None,
        event_type: str,
    ) -> dict[str, Any]:
        if evaluation_type not in EVALUATION_TYPES:
            raise ProgramError(
                "invalid_request",
                "unsupported evaluation type",
                fields=["evaluation_type"],
            )
        if version_body.get("verified") is not False:
            raise ProgramError(
                "invalid_evaluation",
                "E3 evaluations must remain unverified",
                fields=["verified"],
            )
        now = _now()
        evaluation_id = _new_id("eval")
        version_id = _new_id("evalv")
        with self.programs._lock:
            if idempotency_key:
                prior = self._idem_lookup_unlocked(
                    program_id, idempotency_scope, idempotency_key
                )
                if prior is not None:
                    # Conflict if a different payload was prepared under the key —
                    # same key must return the existing logical evaluation.
                    head = self._read_eval_unlocked(program_id, prior)
                    if head is None:
                        raise ProgramError(
                            "idempotency_conflict",
                            "idempotency key maps to a missing evaluation",
                            fields=["idempotency_key"],
                        )
                    version = self._read_version_unlocked(
                        program_id, str(head.get("current_version_id"))
                    )
                    if version is None:
                        raise ProgramError(
                            "corrupt_evaluation",
                            "idempotent evaluation version missing",
                            fields=["idempotency_key"],
                        )
                    if version.get("input_fingerprint") != version_body.get(
                        "input_fingerprint"
                    ):
                        raise ProgramError(
                            "idempotency_conflict",
                            "idempotency key reused with conflicting inputs",
                            fields=["idempotency_key"],
                        )
                    return {
                        "evaluation": _public_eval(head),
                        "version": _public_version(version),
                    }

            version_doc = {
                "kind": VERSION_KIND,
                "schema_version": CONTRACT_VERSION,
                "evaluation_version_id": version_id,
                "evaluation_id": evaluation_id,
                "program_id": program_id,
                "revision": 1,
                "created_at": now,
                "created_by": actor,
                **version_body,
            }
            head = {
                "kind": EVALUATION_KIND,
                "schema_version": CONTRACT_VERSION,
                "evaluation_id": evaluation_id,
                "program_id": program_id,
                "evaluation_type": evaluation_type,
                "subject": subject,
                "current_version_id": version_id,
                "version_ids": [version_id],
                "created_at": now,
                "updated_at": now,
                "created_by": actor,
                "verified": False,
            }
            self._write_version_unlocked(program_id, version_doc)
            loaded = self._read_version_unlocked(program_id, version_id)
            if loaded is None or loaded.get("input_fingerprint") != version_body.get(
                "input_fingerprint"
            ):
                raise ProgramError(
                    "corrupt_evaluation",
                    "persisted evaluation version failed validation",
                    fields=["evaluation_version_id"],
                )
            self._write_eval_unlocked(program_id, head)
            if idempotency_key:
                self._index_idem_unlocked(
                    program_id, idempotency_scope, idempotency_key, evaluation_id
                )
            self.events.append_with_event_id_unlocked(
                program_id,
                "research_evaluation_created",
                event_id=deterministic_event_id(evaluation_id, "research_evaluation_created"),
                payload={
                    "evaluation_id": evaluation_id,
                    "evaluation_type": evaluation_type,
                    "evaluation_version_id": version_id,
                    "input_fingerprint": version_body.get("input_fingerprint"),
                },
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "research_evaluation_version_created",
                event_id=deterministic_event_id(
                    version_id, "research_evaluation_version_created"
                ),
                payload={
                    "evaluation_id": evaluation_id,
                    "evaluation_version_id": version_id,
                    "input_fingerprint": version_body.get("input_fingerprint"),
                },
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                event_type,
                event_id=deterministic_event_id(version_id, event_type),
                payload={
                    "evaluation_id": evaluation_id,
                    "evaluation_version_id": version_id,
                    "evaluation_type": evaluation_type,
                    "outcome": version_body.get("outcome"),
                    "hypothesis_assessment": version_body.get("hypothesis_assessment"),
                    "replication": (version_body.get("replication") or {}).get(
                        "classification"
                    ),
                    "verified": False,
                },
            )
            return {
                "evaluation": _public_eval(head),
                "version": _public_version(version_doc),
            }

    def _classify_execution_eligibility(self, outcome: Mapping[str, Any]) -> str:
        kind = outcome.get("execution_kind")
        if kind in {"lab_session"}:
            return "reference_only"
        if kind == "l1_record":
            return "unsupported"
        if kind != "attempt":
            return "unsupported"
        status = outcome.get("status")
        if status in {"queued", "prepared", "running", "paused", "interrupted"}:
            return "not_eligible"
        if status == "cancelled":
            return "partial" if outcome.get("output_refs") else "limited_incomplete"
        if status == "failed":
            return "partial" if outcome.get("output_refs") else "not_eligible"
        if status == "completed":
            if (
                outcome.get("output_refs")
                or outcome.get("structured_evidence")
                or outcome.get("attempt_measurements")
            ):
                return "eligible"
            return "limited_incomplete"
        return "not_eligible"

    def _collect_observations(
        self,
        program_id: str,
        experiment_id: str,
        execution_link_id: str,
        outcome: Mapping[str, Any],
    ) -> list[dict[str, Any]]:
        observations: list[dict[str, Any]] = []
        if self.experiments is not None:
            links = self.experiments.list_evidence_links(program_id, experiment_id)
            for link in links.get("evidence_links") or []:
                if link.get("role") != "execution_result":
                    continue
                if link.get("execution_link_id") not in (None, execution_link_id):
                    continue
                row: dict[str, Any] = {
                    "evidence_id": link.get("evidence_id"),
                    "occurrence_id": link.get("occurrence_id"),
                    "role": "execution_result",
                    "source": "m7_exel",
                }
                if self.evidence is not None and link.get("evidence_id"):
                    try:
                        evid = self.evidence.get_evidence(
                            program_id, str(link["evidence_id"])
                        )
                        row["content_digest"] = evid.get("content_digest")
                        row["text"] = _evidence_text(evid)
                    except ProgramError:
                        row["unavailable"] = True
                observations.append(row)
        # Attempt structured_evidence (harvested separately; read-only here)
        if (
            outcome.get("execution_kind") == "attempt"
            and self.attempts is not None
            and outcome.get("execution_id")
        ):
            try:
                att = self.attempts.get_attempt(
                    str(outcome["execution_id"]), program_id=program_id
                )
            except ProgramError:
                att = None
            if isinstance(att, dict):
                meta = att.get("metadata") if isinstance(att.get("metadata"), dict) else {}
                for item in meta.get("structured_evidence") or []:
                    if not isinstance(item, dict):
                        continue
                    observations.append(
                        {
                            "kind": item.get("kind"),
                            "text": item.get("text") or item.get("quote"),
                            "source": "attempt_structured_evidence",
                            "evidence_id": item.get("evidence_id"),
                            "occurrence_id": item.get("occurrence_id"),
                        }
                    )
        return observations

    def _collect_measurement_observations(
        self,
        program_id: str,
        experiment_id: str,
        execution_link_id: str,
        design_version_id: str,
    ) -> list[dict[str, Any]]:
        if self.experiments is None:
            return []
        listed = self.experiments.list_observations(
            program_id,
            experiment_id,
            design_version_id=design_version_id,
            execution_link_id=execution_link_id,
        )
        return list(listed.get("observations") or [])

    def _measurement_statistics(
        self, design: Mapping[str, Any], measurement_obs: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        from programs.measurements import aggregate_observations

        rows: list[dict[str, Any]] = []
        for definition in design.get("measurement_definitions") or []:
            mid = definition.get("measurement_definition_id")
            related = [
                o
                for o in measurement_obs
                if o.get("measurement_definition_id") == mid
            ]
            if not related:
                continue
            aggregation = definition.get("aggregation") or "mean"
            if aggregation == "none":
                aggregation = "mean"
            try:
                summary = aggregate_observations(
                    related, aggregation=str(aggregation), definition=definition
                )
            except ProgramError as exc:
                summary = {
                    "result": "not_evaluable",
                    "detail": str(exc),
                    "sample_count": len(related),
                }
            rows.append(
                {
                    "measurement_definition_id": mid,
                    "aggregation": aggregation,
                    "summary": summary,
                }
            )
        return rows

    def _assess_design_criteria(
        self,
        design: Mapping[str, Any],
        observations: list[dict[str, Any]],
        eligibility: str,
        *,
        measurement_observations: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        from programs.measurements import (
            evaluate_structured_criterion,
            map_structured_result_to_e3,
        )

        results: list[dict[str, Any]] = []
        if eligibility in {"not_eligible", "unsupported", "reference_only"}:
            return [
                {
                    "criterion_kind": "execution",
                    "criterion_id": "execution_eligibility",
                    "criterion_text": eligibility,
                    "result": "execution_invalid"
                    if eligibility == "not_eligible"
                    else "not_evaluable",
                    "observed_value": None,
                    "evidence_ids": [],
                    "method": "deterministic_eligibility",
                    "uncertainty": "Execution record is not eligible as a completed scientific result.",
                }
            ]
        measurement_obs = measurement_observations or []
        definitions = {
            d["measurement_definition_id"]: d
            for d in (design.get("measurement_definitions") or [])
            if d.get("measurement_definition_id")
        }
        for criterion in design.get("structured_criteria") or []:
            mid = criterion.get("measurement_definition_id")
            definition = definitions.get(mid) or {}
            structured = evaluate_structured_criterion(
                criterion, definition, measurement_obs
            )
            e3_result = map_structured_result_to_e3(
                str(structured.get("result")), kind=str(criterion.get("kind") or "success")
            )
            results.append(
                {
                    "criterion_kind": criterion.get("kind"),
                    "criterion_id": criterion.get("criterion_id"),
                    "criterion_text": None,
                    "result": e3_result,
                    "structured_result": structured.get("result"),
                    "observed_value": structured.get("aggregate_value"),
                    "observation_ids": list(structured.get("observation_ids") or []),
                    "excluded_observation_ids": list(
                        structured.get("excluded_observation_ids") or []
                    ),
                    "unit": structured.get("unit"),
                    "operator": structured.get("operator"),
                    "threshold": structured.get("threshold"),
                    "threshold_high": structured.get("threshold_high"),
                    "tolerance": structured.get("tolerance"),
                    "statistics": structured.get("statistics"),
                    "comparison": structured.get("comparison"),
                    "evidence_ids": [],
                    "method": "deterministic_structured_comparison",
                    "uncertainty": structured.get("uncertainty"),
                }
            )
        texts = [
            str(o.get("text") or "").lower()
            for o in observations
            if o.get("text")
        ]
        evid_ids = sorted(
            {str(o["evidence_id"]) for o in observations if o.get("evidence_id")}
        )
        for kind, key in (("success", "success_criteria"), ("failure", "failure_criteria")):
            for index, raw in enumerate(design.get(key) or []):
                text = str(raw)
                needle = text.lower().strip()
                matched = bool(needle) and any(needle in blob for blob in texts)
                if not observations and not measurement_obs:
                    result = "insufficient_data"
                    uncertainty = "No structured observations available for this criterion."
                elif not texts:
                    result = "not_evaluable"
                    uncertainty = "Observations lack comparable text/measurement fields."
                elif matched:
                    result = (
                        "supports_success_criteria"
                        if kind == "success"
                        else "supports_failure_criteria"
                    )
                    uncertainty = "Textual presence match only; not statistical confirmation."
                else:
                    result = "inconclusive"
                    uncertainty = "Criterion text not observed in available records."
                results.append(
                    {
                        "criterion_kind": kind,
                        "criterion_id": f"{kind}:{index}",
                        "criterion_text": text,
                        "result": result,
                        "observed_value": None,
                        "evidence_ids": evid_ids,
                        "method": "deterministic_textual_presence",
                        "uncertainty": uncertainty,
                    }
                )
        if not results and eligibility == "limited_incomplete":
            results.append(
                {
                    "criterion_kind": "execution",
                    "criterion_id": "usable_outcome",
                    "criterion_text": "usable structured outcome",
                    "result": "insufficient_data",
                    "observed_value": None,
                    "evidence_ids": [],
                    "method": "deterministic_completeness",
                    "uncertainty": "Attempt completed without usable structured outcome.",
                }
            )
        return results

    def _aggregate_experiment_outcome(
        self, criterion_results: list[dict[str, Any]], eligibility: str
    ) -> str:
        if eligibility in {"not_eligible"}:
            return "execution_invalid"
        if eligibility in {"unsupported", "reference_only"}:
            return "not_evaluable"
        labels = [r.get("result") for r in criterion_results]
        if not labels or all(x == "insufficient_data" for x in labels):
            return "insufficient_data"
        structured_only = [
            r.get("structured_result")
            for r in criterion_results
            if r.get("method") == "deterministic_structured_comparison"
        ]
        if structured_only and all(
            x in {"insufficient_data", None} for x in structured_only
        ) and not any(
            x
            in {
                "supports_success_criteria",
                "supports_failure_criteria",
                "inconclusive",
                "mixed_observations",
            }
            for x in labels
        ):
            return "insufficient_data"
        if any(x == "not_evaluable" for x in labels) and not any(
            x
            in {
                "supports_success_criteria",
                "supports_failure_criteria",
                "inconclusive",
                "mixed_observations",
            }
            for x in labels
        ):
            return "not_evaluable"
        if any(x == "execution_invalid" for x in labels) and not any(
            x
            in {
                "supports_success_criteria",
                "supports_failure_criteria",
                "inconclusive",
                "mixed_observations",
            }
            for x in labels
        ):
            return "execution_invalid"
        success = any(x == "supports_success_criteria" for x in labels)
        failure = any(x == "supports_failure_criteria" for x in labels)
        if success and failure:
            return "mixed_observations"
        if success:
            return "supports_success_criteria"
        if failure:
            return "supports_failure_criteria"
        if any(x == "inconclusive" for x in labels):
            return "inconclusive"
        return "insufficient_data"

    def _match_textual_criterion(
        self,
        *,
        kind: str,
        index: int,
        text: str,
        evidence_rows: list[dict[str, Any]],
    ) -> dict[str, Any]:
        needle = text.lower().strip()
        blobs = [str(row.get("text") or "").lower() for row in evidence_rows]
        evid_ids = [row["evidence_id"] for row in evidence_rows if row.get("evidence_id")]
        if not evidence_rows:
            result = "insufficient_data"
        elif not any(blobs):
            result = "not_evaluable"
        elif needle and any(needle in blob for blob in blobs):
            result = (
                "supports_success_criteria"
                if kind == "success"
                else "supports_failure_criteria"
            )
        else:
            result = "inconclusive"
        return {
            "criterion_kind": kind,
            "criterion_id": f"{kind}:{index}",
            "criterion_text": text,
            "result": result,
            "observed_value": None,
            "evidence_ids": evid_ids,
            "method": "deterministic_textual_presence",
            "uncertainty": "Textual match only; not F4 verification.",
        }

    def _aggregate_hypothesis_assessment(
        self, criterion_results: list[dict[str, Any]], evidence_rows: list[dict[str, Any]]
    ) -> str:
        if not evidence_rows:
            return "insufficient_evidence"
        if not criterion_results:
            return "not_assessed"
        success_hits = [
            r
            for r in criterion_results
            if r.get("criterion_kind") == "success"
            and r.get("result") == "supports_success_criteria"
        ]
        failure_hits = [
            r
            for r in criterion_results
            if r.get("criterion_kind") == "failure"
            and r.get("result") == "supports_failure_criteria"
        ]
        if success_hits and failure_hits:
            return "mixed_evidence"
        if failure_hits:
            return "contradicted_by_available_evidence"
        if success_hits:
            return "supported_by_available_evidence"
        if all(r.get("result") == "insufficient_data" for r in criterion_results):
            return "insufficient_evidence"
        return "insufficient_evidence"

    def _compare_measurement_contracts(
        self, rows: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Compare measurement definition contracts across executions."""
        from programs.measurements import unit_info

        contracts = []
        for row in rows:
            defs = row.get("measurement_definitions") or []
            key = tuple(
                sorted(
                    (
                        str(d.get("measurement_definition_id")),
                        str(d.get("data_type")),
                        str(d.get("unit") or ""),
                        str(d.get("measurement_method") or ""),
                    )
                    for d in defs
                )
            )
            contracts.append(key)
        if not any(contracts):
            return {
                "status": "no_structured_measurements",
                "detail": "No measurement definitions present on compared designs.",
            }
        if len(set(contracts)) != 1:
            # Check dimension-level incompatibility for same IDs with different units
            by_id: dict[str, set[str]] = {}
            for row in rows:
                for d in row.get("measurement_definitions") or []:
                    mid = str(d.get("measurement_definition_id"))
                    unit = str(d.get("unit") or "")
                    by_id.setdefault(mid, set()).add(unit)
            dim_mismatch = False
            for mid, units in by_id.items():
                dims = set()
                for u in units:
                    if not u:
                        continue
                    try:
                        dims.add(unit_info(u)["dimension"])
                    except ProgramError:
                        dim_mismatch = True
                if len(dims) > 1:
                    dim_mismatch = True
            return {
                "status": "incompatible",
                "detail": (
                    "incompatible dimensions across executions"
                    if dim_mismatch
                    else "measurement definition contracts differ"
                ),
                "contracts": [list(c) for c in contracts],
            }
        # Same contract; still distinguish samples-within-execution vs separate executions
        obs_sets = [tuple(sorted(r.get("measurement_observation_ids") or [])) for r in rows]
        reused_obs = len(set(obs_sets)) < len(obs_sets) and any(obs_sets)
        return {
            "status": "compatible",
            "detail": "Measurement definitions share type/unit/method identity.",
            "reused_observations": reused_obs,
            "distinct_executions": len({r.get("execution_id") for r in rows}) == len(rows),
            "note": (
                "Comparable measurements permit value comparison only; "
                "independence remains unestablished without provenance."
            ),
        }

    def _classify_replication(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        missing: list[str] = []
        designs = {r.get("design_version_id") for r in rows}
        attempts = {r.get("execution_id") for r in rows}
        kinds = {r.get("execution_kind") for r in rows}
        if "attempt" not in kinds or any(k != "attempt" for k in kinds):
            return {
                "classification": "not_comparable",
                "rationale": "Non-Attempt or mixed unsupported sources cannot establish replication.",
                "missing": ["comparable_attempt_executions"],
                "shared_design": len(designs) == 1,
                "distinct_execution_ids": len(attempts) == len(rows),
            }
        if any(r.get("eligibility") != "eligible" for r in rows):
            missing.append("eligible_completed_outcomes")
        if len(designs) != 1:
            return {
                "classification": "not_comparable",
                "rationale": "Executions do not share one immutable experiment design version.",
                "missing": ["shared_design_version"],
                "shared_design": False,
                "distinct_execution_ids": len(attempts) == len(rows),
            }
        if len(attempts) != len(rows):
            return {
                "classification": "reused_evidence",
                "rationale": "Execution IDs are not distinct; independence is not established.",
                "missing": ["distinct_attempt_ids"],
                "shared_design": True,
                "distinct_execution_ids": False,
            }
        # Without independent dataset provenance, stop at candidate / unestablished.
        missing.extend(
            [
                "independent_input_provenance",
                "independent_environment_fingerprint",
                "independent_observation_occurrences",
            ]
        )
        return {
            "classification": "replication_candidate",
            "rationale": (
                "Distinct Attempt executions share a design version, but data and "
                "environment independence are unestablished from persisted provenance."
            ),
            "missing": missing,
            "shared_design": True,
            "distinct_execution_ids": True,
            "independence": "independence_unestablished",
            "repeatability": "repeatability_candidate",
            "reproducibility": "reproducibility_candidate",
        }

    def _limitations_for(
        self, eligibility: str, criterion_results: list[dict[str, Any]]
    ) -> list[str]:
        limits = [f"eligibility:{eligibility}", "verified:false"]
        if eligibility == "limited_incomplete":
            limits.append("completed_without_usable_outcome")
        if any(r.get("result") == "insufficient_data" for r in criterion_results):
            limits.append("missing_measurements")
        limits.append("no_inferential_statistics")
        return limits

    def _read_hypothesis_version(
        self, program_id: str, hypothesis_version_id: str
    ) -> dict[str, Any]:
        if _HVER.fullmatch(hypothesis_version_id) is None:
            raise ProgramError(
                "invalid_hypothesis_version",
                "hypothesis version id is invalid",
                fields=["hypothesis_version_id"],
            )
        assert self.hypotheses is not None
        path = self.hypotheses.root / program_id / "versions" / f"{hypothesis_version_id}.json"
        if not path.is_file():
            raise ProgramError(
                "invalid_hypothesis_version",
                "hypothesis version was not found",
                fields=["hypothesis_version_id"],
            )
        body = read_json_object(path, corrupt_code="corrupt_hypothesis")
        if body.get("program_id") != program_id:
            raise ProgramError(
                "program_ownership_mismatch",
                "hypothesis version program mismatch",
                fields=["hypothesis_version_id"],
            )
        return body

    def _require_program(self, program_id: str) -> None:
        if _PROGRAM.fullmatch(program_id) is None:
            raise ProgramError(
                "invalid_program_id",
                "program id is invalid",
                fields=["program_id"],
            )
        self.programs.get_program(program_id)

    def _validate_idem(self, key: str | None) -> str | None:
        if key is None:
            return None
        if _IDEM.fullmatch(key) is None:
            raise ProgramError(
                "invalid_request",
                "idempotency key is invalid",
                fields=["idempotency_key"],
            )
        return key

    def _prog_dir(self, program_id: str) -> Path:
        return self.root / program_id

    def _write_eval_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        path = self._prog_dir(program_id) / f"{body['evaluation_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, body)

    def _write_version_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        path = self._prog_dir(program_id) / "versions" / f"{body['evaluation_version_id']}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, body)

    def _read_eval_unlocked(
        self, program_id: str, evaluation_id: str
    ) -> dict[str, Any] | None:
        if _EVAL.fullmatch(evaluation_id) is None:
            return None
        path = self._prog_dir(program_id) / f"{evaluation_id}.json"
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_evaluation")

    def _read_version_unlocked(
        self, program_id: str, version_id: str
    ) -> dict[str, Any] | None:
        if _EVALV.fullmatch(version_id) is None:
            return None
        path = self._prog_dir(program_id) / "versions" / f"{version_id}.json"
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_evaluation")

    def _idem_path(self, program_id: str) -> Path:
        return self._prog_dir(program_id) / "indexes" / "_idempotency.json"

    def _idem_lookup(self, program_id: str, scope: str, key: str) -> str | None:
        with self.programs._lock:
            return self._idem_lookup_unlocked(program_id, scope, key)

    def _idem_lookup_unlocked(
        self, program_id: str, scope: str, key: str
    ) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        body = read_json_object(path, corrupt_code="corrupt_evaluation")
        bucket = body.get(scope) if isinstance(body, dict) else None
        if not isinstance(bucket, dict):
            return None
        value = bucket.get(key)
        return str(value) if isinstance(value, str) else None

    def _index_idem_unlocked(
        self, program_id: str, scope: str, key: str, evaluation_id: str
    ) -> None:
        path = self._idem_path(program_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        body: dict[str, Any] = {}
        if path.is_file():
            body = read_json_object(path, corrupt_code="corrupt_evaluation")
        bucket = body.setdefault(scope, {})
        if not isinstance(bucket, dict):
            bucket = {}
            body[scope] = bucket
        bucket[key] = evaluation_id
        atomic_write_json(path, body)


def _evidence_text(evid: Mapping[str, Any]) -> str | None:
    cref = evid.get("content_ref") if isinstance(evid.get("content_ref"), dict) else {}
    inline = cref.get("inline_text")
    if isinstance(inline, str) and inline.strip():
        return inline
    content = evid.get("content") if isinstance(evid.get("content"), dict) else {}
    text = content.get("text") or evid.get("text")
    return str(text) if isinstance(text, str) and text.strip() else None


def _public_eval(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_id": body.get("evaluation_id"),
        "program_id": body.get("program_id"),
        "evaluation_type": body.get("evaluation_type"),
        "subject": dict(body.get("subject") or {}),
        "current_version_id": body.get("current_version_id"),
        "version_ids": list(body.get("version_ids") or []),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "created_by": body.get("created_by"),
        "verified": False,
    }


def proposed_next_actions_from_version(
    version: Mapping[str, Any], *, evaluation_id: str | None = None
) -> list[dict[str, Any]]:
    """Derive advisory follow-ups from an immutable evaluation version.

    Proposals never authorize execution, replan acceptance, or synthesis verification.
    """
    actions: list[dict[str, Any]] = []
    eval_id = evaluation_id or str(version.get("evaluation_id") or "")
    evalv = str(version.get("evaluation_version_id") or "")
    outcome = version.get("outcome")
    eligibility = version.get("eligibility")
    manifest = version.get("input_manifest") if isinstance(version.get("input_manifest"), dict) else {}
    experiment_id = manifest.get("experiment_id")
    design_version_id = manifest.get("design_version_id")
    base = {
        "kind": "advisory_proposal",
        "evaluation_id": eval_id or None,
        "evaluation_version_id": evalv or None,
        "experiment_id": experiment_id,
        "design_version_id": design_version_id,
        "verified": False,
        "auto_execute_forbidden": True,
    }

    if outcome == "supports_failure_criteria":
        actions.append(
            {
                **base,
                "action_id": "revise_hypothesis_or_design",
                "label": "Revise hypothesis or experiment design",
                "rationale": "Evaluation supports failure criteria; consider a new design revision.",
                "suggested_operator_steps": ["add_hypothesis_revision", "create_design_version"],
            }
        )
    elif outcome in {"insufficient_data", "not_evaluable"}:
        actions.append(
            {
                **base,
                "action_id": "collect_measurements",
                "label": "Collect or extract authoritative measurements",
                "rationale": f"Outcome {outcome!r} with eligibility {eligibility!r}.",
                "suggested_operator_steps": [
                    "record_operator_observation",
                    "extract_attempt_measurements",
                ],
            }
        )
    elif outcome == "mixed_observations":
        actions.append(
            {
                **base,
                "action_id": "narrow_variables",
                "label": "Narrow variables and replicate under same design version",
                "rationale": "Mixed success/failure signals require bounded follow-up experiments.",
                "suggested_operator_steps": ["propose_experiment", "link_execution"],
            }
        )
    elif outcome == "supports_success_criteria":
        actions.append(
            {
                **base,
                "action_id": "document_and_verify",
                "label": "Document findings; pursue F4 verification if warranted",
                "rationale": "Success criteria met in E3 only — not Verified.",
                "suggested_operator_steps": ["hypothesis_version_assessment", "verification_task"],
            }
        )
    elif outcome == "inconclusive":
        actions.append(
            {
                **base,
                "action_id": "extend_evidence",
                "label": "Extend evidence scope or refine criteria",
                "rationale": "Inconclusive textual/structured match.",
                "suggested_operator_steps": ["link_evidence", "create_design_version"],
            }
        )
    elif outcome == "execution_invalid":
        actions.append(
            {
                **base,
                "action_id": "repeat_eligible_execution",
                "label": "Repeat with eligible execution after grant",
                "rationale": "Execution was not eligible for scientific evaluation.",
                "suggested_operator_steps": ["authorize_execution", "link_execution"],
            }
        )

    for lim in list(version.get("limitations") or [])[:4]:
        if lim.startswith("missing_measurements"):
            actions.append(
                {
                    **base,
                    "action_id": "missing_measurements",
                    "label": "Address missing measurements",
                    "rationale": lim,
                    "suggested_operator_steps": ["record_operator_observation"],
                }
            )
            break
    return actions


def _public_version(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "evaluation_version_id": body.get("evaluation_version_id"),
        "evaluation_id": body.get("evaluation_id"),
        "program_id": body.get("program_id"),
        "evaluation_type": body.get("evaluation_type"),
        "revision": body.get("revision"),
        "outcome": body.get("outcome"),
        "operational_status": body.get("operational_status"),
        "eligibility": body.get("eligibility"),
        "criterion_results": list(body.get("criterion_results") or []),
        "measurement_statistics": list(body.get("measurement_statistics") or []),
        "hypothesis_assessment": body.get("hypothesis_assessment"),
        "replication": body.get("replication"),
        "verified": False,
        "limitations": list(body.get("limitations") or []),
        "uncertainty": body.get("uncertainty"),
        "methodology_version": body.get("methodology_version"),
        "measurement_methodology_version": body.get("measurement_methodology_version"),
        "input_manifest": body.get("input_manifest"),
        "input_fingerprint": body.get("input_fingerprint"),
        "created_at": body.get("created_at"),
        "created_by": body.get("created_by"),
    }


__all__ = [
    "CONTRACT_VERSION",
    "EVALUATION_TYPES",
    "EXPERIMENT_OUTCOMES",
    "HYPOTHESIS_ASSESSMENTS",
    "REPLICATION_CLASSES",
    "EvaluationStore",
    "fingerprint_payload",
    "proposed_next_actions_from_version",
]
