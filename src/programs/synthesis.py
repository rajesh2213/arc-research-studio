"""M8 — Cross-Workstream synthesis and evidence-based HypothesisVersion assessment.

Produces durable, provenance-backed synthesis drafts. Always ``verified: false``.
Does not mutate F4 verification state or invent independent replications.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore
from providers.base import ProviderError

CONTRACT_VERSION = 1
PROMPT_TEMPLATE_VERSION = "m8.cross_workstream.v1"
SYNTHESIS_KIND = "research_synthesis"
VERSION_KIND = "research_synthesis_version"
OP_KIND = "research_synthesis_operation"

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_SYN = re.compile(r"^syn-[a-z0-9]{8,32}\Z")
_SYNV = re.compile(r"^synv-[a-z0-9]{8,32}\Z")
_SYNOP = re.compile(r"^synop-[a-z0-9]{8,32}\Z")
_WS = re.compile(r"^ws-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_HVER = re.compile(r"^hver-[a-z0-9]{8,32}\Z")
_EXR = re.compile(r"^exr-[a-z0-9]{8,32}\Z")
_EVID = re.compile(r"^evid-[a-z0-9]{8,32}\Z")
_EOCC = re.compile(r"^eocc-[a-z0-9]{8,32}\Z")
_IDEM = re.compile(r"^[A-Za-z0-9._:~-]{1,128}\Z")

SYNTHESIS_STATUSES = frozenset({"draft", "generated", "archived"})
ASSESSMENT_CATEGORIES = frozenset(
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
        "replication_candidate",
        "independence_unestablished",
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




class FindingRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    statement: str = Field(min_length=1, max_length=4000)
    workstream_ids: list[str] = Field(default_factory=list, max_length=32)
    evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    occurrence_ids: list[str] = Field(default_factory=list, max_length=64)
    experiment_ids: list[str] = Field(default_factory=list, max_length=32)
    notes: str = Field(default="", max_length=4000)


class AgreementItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: str = Field(min_length=1, max_length=4000)
    workstream_ids: list[str] = Field(min_length=1, max_length=32)
    evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    evidence_reuse: Literal["reused", "distinct", "mixed", "unknown"] = "unknown"
    independence: Literal[
        "reused_evidence",
        "separate_observations",
        "distinct_executions",
        "replication_candidate",
        "independence_unestablished",
    ] = "independence_unestablished"
    notes: str = Field(default="", max_length=4000)


class ContradictionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding_a: str = Field(min_length=1, max_length=4000)
    finding_b: str = Field(min_length=1, max_length=4000)
    workstream_ids: list[str] = Field(min_length=1, max_length=32)
    evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    notes: str = Field(default="", max_length=4000)


class ComplementaryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    finding: str = Field(min_length=1, max_length=4000)
    workstream_ids: list[str] = Field(default_factory=list, max_length=32)
    evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    notes: str = Field(default="", max_length=4000)


class HypothesisAssessmentOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str
    hypothesis_version_id: str
    category: Literal[
        "supported_by_available_evidence",
        "contradicted_by_available_evidence",
        "mixed_evidence",
        "insufficient_evidence",
        "not_assessed",
    ]
    supporting_evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    contradictory_evidence_ids: list[str] = Field(default_factory=list, max_length=64)
    rationale: str = Field(default="", max_length=8000)
    uncertainty: str = Field(default="", max_length=4000)
    missing_evidence: list[str] = Field(default_factory=list, max_length=32)
    recommended_next: str = Field(default="", max_length=4000)
    verified: Literal[False] = False


class SuggestedAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(min_length=1, max_length=2000)
    rationale: str = Field(default="", max_length=4000)
    related_workstream_ids: list[str] = Field(default_factory=list, max_length=32)
    related_hypothesis_version_ids: list[str] = Field(default_factory=list, max_length=32)


class CrossWorkstreamSynthesisOutput(BaseModel):
    """Strict structured output for comparative synthesis interpretation."""

    model_config = ConfigDict(extra="forbid")

    objective_summary: str = Field(min_length=1, max_length=4000)
    workstream_findings: list[FindingRef] = Field(default_factory=list, max_length=64)
    agreements: list[AgreementItem] = Field(default_factory=list, max_length=64)
    contradictions: list[ContradictionItem] = Field(default_factory=list, max_length=64)
    complementary_findings: list[ComplementaryItem] = Field(
        default_factory=list, max_length=64
    )
    unresolved_questions: list[str] = Field(default_factory=list, max_length=64)
    hypothesis_assessments: list[HypothesisAssessmentOut] = Field(
        default_factory=list, max_length=64
    )
    suggested_actions: list[SuggestedAction] = Field(default_factory=list, max_length=32)
    limitations: list[str] = Field(default_factory=list, max_length=64)
    uncertainty: str = Field(default="", max_length=8000)
    verified: Literal[False] = False


class SynthesisStore:
    """Durable Program-scoped cross-Workstream synthesis registry."""

    def __init__(
        self,
        programs: ProgramStore,
        *,
        workstreams: Any | None = None,
        hypotheses: Any | None = None,
        experiments: Any | None = None,
        evidence: Any | None = None,
        shared_evidence: Any | None = None,
        claims: Any | None = None,
        evaluations: Any | None = None,
        provider: Any | None = None,
    ) -> None:
        self.programs = programs
        self.root = self.programs.root / "synthesis"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)
        self.workstreams = workstreams
        self.hypotheses = hypotheses
        self.experiments = experiments
        self.evidence = evidence
        self.shared_evidence = shared_evidence
        self.claims = claims
        self.evaluations = evaluations
        self.provider = provider


    def create_synthesis(
        self,
        program_id: str,
        *,
        title: str,
        research_objective: str,
        workstream_ids: list[str],
        hypothesis_ids: list[str] | None = None,
        hypothesis_version_ids: list[str] | None = None,
        experiment_ids: list[str] | None = None,
        created_by: str = "operator.local",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_program(program_id)
        title_c = _require_text(title, "title", max_len=200)
        objective = _require_text(research_objective, "research_objective", max_len=8000)
        ws_ids = self._validate_workstreams(program_id, workstream_ids)
        hyp_ids = self._validate_hypothesis_ids(program_id, hypothesis_ids or [])
        hver_ids = self._validate_hypothesis_versions(program_id, hypothesis_version_ids or [])
        exp_ids = self._validate_experiment_ids(program_id, experiment_ids or [])

        scope = {
            "workstream_ids": ws_ids,
            "hypothesis_ids": hyp_ids,
            "hypothesis_version_ids": hver_ids,
            "experiment_ids": exp_ids,
        }
        fp = fingerprint_payload(
            {
                "title": title_c,
                "research_objective": objective,
                "scope": scope,
            }
        )
        key = idempotency_key
        if key:
            key = self._require_idem(key)
            with self.programs._lock:
                existing = self._lookup_idem_unlocked(program_id, "create", key)
                if existing:
                    body = self._read_synthesis_unlocked(program_id, existing)
                    if body is None:
                        raise ProgramError(
                            "corrupt_synthesis",
                            "idempotency index references missing synthesis",
                            fields=["idempotency_key"],
                        )
                    if body.get("scope_fingerprint") != fp:
                        raise ProgramError(
                            "idempotency_conflict",
                            "idempotency key bound to different synthesis scope",
                            fields=["idempotency_key"],
                        )
                    return _public_synthesis(body)

        synthesis_id = f"syn-{uuid.uuid4().hex[:16]}"
        now = _now()
        body = {
            "kind": SYNTHESIS_KIND,
            "schema_version": CONTRACT_VERSION,
            "synthesis_id": synthesis_id,
            "program_id": program_id,
            "title": title_c,
            "research_objective": objective,
            "status": "draft",
            "scope": scope,
            "scope_fingerprint": fp,
            "current_version_id": None,
            "version_ids": [],
            "verified": False,
            "created_by": created_by[:200],
            "created_at": now,
            "updated_at": now,
            "idempotency_key": key,
        }
        with self.programs._lock:
            self._write_synthesis_unlocked(program_id, body)
            if key:
                self._index_idem_unlocked(program_id, "create", key, synthesis_id)
            self.events.append_with_event_id_unlocked(
                program_id,
                "synthesis_created",
                event_id=deterministic_event_id(synthesis_id, "synthesis_created"),
                payload={
                    "synthesis_id": synthesis_id,
                    "workstream_ids": ws_ids,
                    "verified": False,
                },
            )
        return _public_synthesis(body)

    def get_synthesis(self, program_id: str, synthesis_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_synthesis_unlocked(program_id, synthesis_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_synthesis",
                    "synthesis was not found",
                    fields=["synthesis_id"],
                )
            out = _public_synthesis(body)
            cur = body.get("current_version_id")
            if cur:
                version = self._read_version_unlocked(program_id, str(cur))
                if version is None:
                    raise ProgramError(
                        "corrupt_synthesis",
                        "current synthesis version is missing",
                        fields=["current_version_id"],
                    )
                out["current_version"] = _public_version(version)
            return out

    def list_syntheses(
        self, program_id: str, *, status: str | None = None, limit: int = 100
    ) -> dict[str, Any]:
        self._require_program(program_id)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 500:
            raise ProgramError(
                "invalid_request", "limit must be an integer 1..500", fields=["limit"]
            )
        with self.programs._lock:
            rows = self._list_syntheses_unlocked(program_id)
        out = []
        for row in rows:
            if status and row.get("status") != status:
                continue
            out.append(_public_synthesis_summary(row))
            if len(out) >= limit:
                break
        return {"program_id": program_id, "syntheses": out, "count": len(out)}

    def list_versions(self, program_id: str, synthesis_id: str) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_synthesis_unlocked(program_id, synthesis_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_synthesis",
                    "synthesis was not found",
                    fields=["synthesis_id"],
                )
            rows = []
            for vid in body.get("version_ids") or []:
                version = self._read_version_unlocked(program_id, str(vid))
                if version is None:
                    raise ProgramError(
                        "corrupt_synthesis",
                        "synthesis version missing from history",
                        fields=["version_id"],
                    )
                rows.append(_public_version_summary(version))
        return {
            "synthesis_id": synthesis_id,
            "versions": rows,
            "count": len(rows),
        }

    def get_version(
        self, program_id: str, synthesis_id: str, version_id: str
    ) -> dict[str, Any]:
        self._require_program(program_id)
        with self.programs._lock:
            body = self._read_synthesis_unlocked(program_id, synthesis_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_synthesis",
                    "synthesis was not found",
                    fields=["synthesis_id"],
                )
            version = self._read_version_unlocked(program_id, version_id)
            if version is None or version.get("synthesis_id") != synthesis_id:
                raise ProgramError(
                    "unknown_synthesis_version",
                    "synthesis version was not found",
                    fields=["version_id"],
                )
            return _public_version(version)

    def get_manifest(
        self, program_id: str, synthesis_id: str, *, version_id: str | None = None
    ) -> dict[str, Any]:
        syn = self.get_synthesis(program_id, synthesis_id)
        vid = version_id or syn.get("current_version_id")
        if not vid:
            # Build live inspectable scope without generation
            manifest = self.build_input_manifest(program_id, syn["scope"])
            return {
                "synthesis_id": synthesis_id,
                "version_id": None,
                "live_preview": True,
                "manifest": manifest,
                "input_fingerprint": fingerprint_payload(manifest),
                "verified": False,
            }
        version = self.get_version(program_id, synthesis_id, str(vid))
        return {
            "synthesis_id": synthesis_id,
            "version_id": vid,
            "live_preview": False,
            "manifest": version.get("input_manifest"),
            "input_fingerprint": version.get("input_fingerprint"),
            "verified": False,
        }


    def generate(
        self,
        program_id: str,
        synthesis_id: str,
        *,
        idempotency_key: str,
        created_by: str = "operator.local",
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Generate an immutable synthesis version.

        LLM calls happen outside ProgramStore locks. Always persists
        ``verified: false``.
        """
        self._require_program(program_id)
        key = self._require_idem(idempotency_key)

        # Load synthesis scope without holding lock across I/O
        syn = self.get_synthesis(program_id, synthesis_id)
        if syn.get("status") == "archived":
            raise ProgramError(
                "invalid_synthesis_status",
                "cannot generate for an archived synthesis",
                fields=["status"],
            )

        # Idempotent replay
        op_id = f"synop-{hashlib.sha256(f'{program_id}:{key}'.encode()).hexdigest()[:16]}"
        with self.programs._lock:
            op = self._read_op_unlocked(program_id, op_id)
            if op is not None:
                if op.get("synthesis_id") != synthesis_id:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to a different synthesis",
                        fields=["idempotency_key"],
                    )
                if op.get("status") == "completed" and op.get("version_id"):
                    version = self._read_version_unlocked(program_id, str(op["version_id"]))
                    if version is None:
                        raise ProgramError(
                            "corrupt_synthesis",
                            "operation references missing version",
                            fields=["version_id"],
                        )
                    body = self._read_synthesis_unlocked(program_id, synthesis_id)
                    return {
                        "synthesis": _public_synthesis(body or syn),
                        "version": _public_version(version),
                        "recovered": True,
                        "verified": False,
                    }

        # Resolve inputs (no program lock held during store calls that lock)
        manifest = self.build_input_manifest(program_id, syn["scope"])
        input_fp = fingerprint_payload(manifest)
        comparative = self._build_comparative_input(manifest)

        with self.programs._lock:
            op = {
                "kind": OP_KIND,
                "schema_version": CONTRACT_VERSION,
                "operation_id": op_id,
                "idempotency_key": key,
                "program_id": program_id,
                "synthesis_id": synthesis_id,
                "input_fingerprint": input_fp,
                "status": "prepared",
                "version_id": None,
                "created_at": _now(),
                "updated_at": _now(),
            }
            existing = self._read_op_unlocked(program_id, op_id)
            if existing is not None:
                if existing.get("input_fingerprint") != input_fp:
                    raise ProgramError(
                        "idempotency_conflict",
                        "idempotency key bound to different input fingerprint",
                        fields=["idempotency_key"],
                    )
                if existing.get("status") == "completed" and existing.get("version_id"):
                    version = self._read_version_unlocked(
                        program_id, str(existing["version_id"])
                    )
                    body = self._read_synthesis_unlocked(program_id, synthesis_id)
                    return {
                        "synthesis": _public_synthesis(body or syn),
                        "version": _public_version(version),
                        "recovered": True,
                        "verified": False,
                    }
                op = existing
            else:
                self._write_op_unlocked(program_id, op)
            # Persist manifest snapshot for recovery
            atomic_write_json(
                self._manifest_path(program_id, op_id),
                {
                    "operation_id": op_id,
                    "input_fingerprint": input_fp,
                    "manifest": manifest,
                    "comparative": comparative,
                },
            )

        # Provider outside lock
        llm_out: dict[str, Any] | None = None
        generation_mode = "deterministic_comparison"
        provider_meta: dict[str, Any] = {"provider": None, "model": None}
        if use_llm:
            if self.provider is None:
                raise ProgramError(
                    "provider_unavailable",
                    "no model provider configured for comparative synthesis",
                    fields=["provider"],
                )
            llm_model = self._invoke_llm(comparative)
            llm_out = llm_model.model_dump()
            generation_mode = "llm_comparative"
            identity = getattr(self.provider, "identity", None)
            provider_meta = {
                "provider": getattr(identity, "provider", None),
                "model": getattr(identity, "model", None),
                "prompt_template_version": PROMPT_TEMPLATE_VERSION,
            }

        # Staleness check — rebuild fingerprint and compare
        fresh_manifest = self.build_input_manifest(program_id, syn["scope"])
        fresh_fp = fingerprint_payload(fresh_manifest)
        if fresh_fp != input_fp:
            raise ProgramError(
                "stale_synthesis_scope",
                "synthesis inputs changed during generation",
                fields=["input_fingerprint"],
            )

        # Validate LLM citations against captured manifest
        if llm_out is not None:
            self._validate_llm_output(llm_out, manifest)

        version_payload = self._assemble_version(
            program_id=program_id,
            synthesis_id=synthesis_id,
            syn=syn,
            manifest=manifest,
            input_fp=input_fp,
            comparative=comparative,
            llm_out=llm_out,
            generation_mode=generation_mode,
            provider_meta=provider_meta,
            created_by=created_by,
        )

        with self.programs._lock:
            # Re-check op / idempotency under lock
            op = self._read_op_unlocked(program_id, op_id) or op
            if op.get("status") == "completed" and op.get("version_id"):
                version = self._read_version_unlocked(program_id, str(op["version_id"]))
                body = self._read_synthesis_unlocked(program_id, synthesis_id)
                return {
                    "synthesis": _public_synthesis(body or syn),
                    "version": _public_version(version),
                    "recovered": True,
                    "verified": False,
                }
            if op.get("input_fingerprint") != input_fp:
                raise ProgramError(
                    "idempotency_conflict",
                    "operation fingerprint mismatch",
                    fields=["input_fingerprint"],
                )

            body = self._read_synthesis_unlocked(program_id, synthesis_id)
            if body is None:
                raise ProgramError(
                    "unknown_synthesis",
                    "synthesis was not found",
                    fields=["synthesis_id"],
                )

            version_id = f"synv-{uuid.uuid4().hex[:16]}"
            revision = len(body.get("version_ids") or []) + 1
            now = _now()
            version_body = {
                **version_payload,
                "kind": VERSION_KIND,
                "schema_version": CONTRACT_VERSION,
                "version_id": version_id,
                "synthesis_id": synthesis_id,
                "program_id": program_id,
                "revision": revision,
                "revision_of": body.get("current_version_id"),
                "created_at": now,
                "created_by": created_by[:200],
                "verified": False,
            }
            # Immutable version first, then pointer
            self._write_version_unlocked(program_id, version_body)
            versions = list(body.get("version_ids") or [])
            versions.append(version_id)
            body["version_ids"] = versions
            body["current_version_id"] = version_id
            body["status"] = "generated"
            body["updated_at"] = now
            self._write_synthesis_unlocked(program_id, body)

            op["status"] = "completed"
            op["version_id"] = version_id
            op["updated_at"] = now
            self._write_op_unlocked(program_id, op)

            self.events.append_with_event_id_unlocked(
                program_id,
                "synthesis_version_created",
                event_id=deterministic_event_id(version_id, "synthesis_version_created"),
                payload={
                    "synthesis_id": synthesis_id,
                    "version_id": version_id,
                    "input_fingerprint": input_fp,
                    "generation_mode": generation_mode,
                    "verified": False,
                },
            )
            self.events.append_with_event_id_unlocked(
                program_id,
                "synthesis_generated",
                event_id=deterministic_event_id(version_id, "synthesis_generated"),
                payload={
                    "synthesis_id": synthesis_id,
                    "version_id": version_id,
                    "input_fingerprint": input_fp,
                    "verified": False,
                },
            )
            return {
                "synthesis": _public_synthesis(body),
                "version": _public_version(version_body),
                "recovered": False,
                "verified": False,
            }

    def archive(
        self,
        program_id: str,
        synthesis_id: str,
        *,
        actor: str = "operator.local",
        rationale: str | None = None,
    ) -> dict[str, Any]:
        with self.programs._lock:
            body = self._read_synthesis_unlocked(program_id, synthesis_id)
            if body is None or body.get("program_id") != program_id:
                raise ProgramError(
                    "unknown_synthesis",
                    "synthesis was not found",
                    fields=["synthesis_id"],
                )
            if body.get("status") == "archived":
                return _public_synthesis(body)
            body["status"] = "archived"
            body["updated_at"] = _now()
            body["archive_rationale"] = (rationale or "archived")[:4000]
            self._write_synthesis_unlocked(program_id, body)
            self.events.append_with_event_id_unlocked(
                program_id,
                "synthesis_archived",
                event_id=deterministic_event_id(synthesis_id, "synthesis_archived"),
                payload={
                    "synthesis_id": synthesis_id,
                    "actor": actor,
                    "verified": False,
                },
            )
            return _public_synthesis(body)


    def build_input_manifest(
        self, program_id: str, scope: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Deterministic scope resolution for M6/M7 relationships."""
        ws_ids = list(scope.get("workstream_ids") or [])
        hyp_ids = list(scope.get("hypothesis_ids") or [])
        hver_ids = list(scope.get("hypothesis_version_ids") or [])
        exp_ids = list(scope.get("experiment_ids") or [])

        workstreams = []
        for wid in ws_ids:
            ws = self.workstreams.get_workstream(program_id, wid, refresh=False)
            workstreams.append(
                {
                    "workstream_id": wid,
                    "status": ws.get("status"),
                    "strategy_role": ws.get("strategy_role"),
                    "hypothesis_ids": list(ws.get("hypothesis_ids") or []),
                    "execution_refs": list(ws.get("execution_refs") or []),
                    "plan_id": ws.get("plan_id"),
                }
            )

        # Derive hyp versions from workstreams when not explicit
        derived_hyp = set(hyp_ids)
        for ws in workstreams:
            derived_hyp.update(ws.get("hypothesis_ids") or [])

        hypotheses = []
        versions = []
        for hid in sorted(derived_hyp):
            if self.hypotheses is None:
                continue
            try:
                hyp = self.hypotheses.get_hypothesis(hid)
            except ProgramError:
                continue
            if hyp.get("program_id") != program_id:
                continue
            hypotheses.append(
                {
                    "hypothesis_id": hid,
                    "status": hyp.get("status"),
                    "head_version_id": hyp.get("head_version_id"),
                }
            )
        selected_versions = list(hver_ids)
        if not selected_versions:
            selected_versions = [
                h["head_version_id"]
                for h in hypotheses
                if h.get("head_version_id")
            ]
        for vid in selected_versions:
            if self.hypotheses is None:
                continue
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
            versions.append(
                {
                    "hypothesis_version_id": vid,
                    "hypothesis_id": body.get("hypothesis_id"),
                    "statement": body.get("statement"),
                    "revision": body.get("revision"),
                }
            )

        # Experiments: explicit or linked to selected workstreams
        experiments = []
        if self.experiments is not None:
            listed = self.experiments.list_experiments(program_id, limit=500)
            for row in listed.get("experiments") or []:
                eid = row["experiment_id"]
                ws_overlap = set(row.get("workstream_ids") or []) & set(ws_ids)
                if exp_ids:
                    if eid not in exp_ids:
                        continue
                elif not ws_overlap and not (
                    set(row.get("hypothesis_ids") or []) & derived_hyp
                ):
                    continue
                detail = self.experiments.get_experiment(program_id, eid)
                executions = self.experiments.list_executions(program_id, eid)
                evidence_links = self.experiments.list_evidence_links(program_id, eid)
                experiments.append(
                    {
                        "experiment_id": eid,
                        "status": detail.get("status"),
                        "current_design_version_id": detail.get(
                            "current_design_version_id"
                        ),
                        "hypothesis_version_ids": list(
                            detail.get("hypothesis_version_ids") or []
                        ),
                        "workstream_ids": list(detail.get("workstream_ids") or []),
                        "execution_links": list(executions.get("executions") or []),
                        "evidence_links": list(
                            evidence_links.get("evidence_links") or []
                        ),
                    }
                )

        # M6 attachments scoped to workstreams / versions
        attachments: list[dict[str, Any]] = []
        occurrences: list[dict[str, Any]] = []
        if self.shared_evidence is not None:
            for wid in ws_ids:
                att = self.shared_evidence.list_attachments(
                    program_id, workstream_id=wid
                )
                for row in att.get("attachments") or []:
                    attachments.append(
                        {
                            **row,
                            "eligibility": "m6_workstream_attachment",
                            "relationship_kind": "eatt",
                        }
                    )
            for vid in selected_versions:
                att = self.shared_evidence.list_attachments(
                    program_id, hypothesis_version_id=vid
                )
                for row in att.get("attachments") or []:
                    attachments.append(
                        {
                            **row,
                            "eligibility": "m6_hypothesis_version_attachment",
                            "relationship_kind": "eatt",
                        }
                    )
            occ = self.shared_evidence.list_occurrences(program_id)
            # Keep occurrences only for evidence already in scope
            scoped_evid = {a.get("evidence_id") for a in attachments}
            for exp in experiments:
                for link in exp.get("evidence_links") or []:
                    scoped_evid.add(link.get("evidence_id"))
            for row in occ.get("occurrences") or []:
                if row.get("evidence_id") in scoped_evid:
                    occurrences.append(row)

        # Canonical evidence records (once each)
        evidence_by_id: dict[str, dict[str, Any]] = {}
        for att in attachments:
            eid = att.get("evidence_id")
            if eid and eid not in evidence_by_id and self.evidence is not None:
                try:
                    evid = self.evidence.get_evidence(program_id, str(eid))
                except ProgramError as exc:
                    evidence_by_id[str(eid)] = {
                        "evidence_id": eid,
                        "unavailable": True,
                        "reason": exc.code,
                    }
                    continue
                evidence_by_id[str(eid)] = {
                    "evidence_id": eid,
                    "content_digest": evid.get("content_digest"),
                    "kind": evid.get("kind"),
                    "role_class": evid.get("role_class"),
                    "primary_source_id": evid.get("primary_source_id"),
                    "unavailable": False,
                }
        for exp in experiments:
            for link in exp.get("evidence_links") or []:
                eid = link.get("evidence_id")
                if eid and eid not in evidence_by_id and self.evidence is not None:
                    try:
                        evid = self.evidence.get_evidence(program_id, str(eid))
                    except ProgramError as exc:
                        evidence_by_id[str(eid)] = {
                            "evidence_id": eid,
                            "unavailable": True,
                            "reason": exc.code,
                        }
                        continue
                    evidence_by_id[str(eid)] = {
                        "evidence_id": eid,
                        "content_digest": evid.get("content_digest"),
                        "kind": evid.get("kind"),
                        "role_class": evid.get("role_class"),
                        "primary_source_id": evid.get("primary_source_id"),
                        "unavailable": False,
                    }

        # M7 experiment evidence links remain distinguishable
        exel_links = []
        for exp in experiments:
            for link in exp.get("evidence_links") or []:
                exel_links.append(
                    {
                        **link,
                        "eligibility": "m7_experiment_evidence_link",
                        "relationship_kind": "exel",
                    }
                )

        # Execution outcomes (Attempt supported; LabSession reference-only; L1 unsupported)
        execution_outcomes = []
        for exp in experiments:
            for link in exp.get("execution_links") or []:
                outcome = {
                    "execution_link_id": link.get("execution_link_id"),
                    "experiment_id": exp["experiment_id"],
                    "design_version_id": link.get("design_version_id"),
                    "execution_kind": link.get("execution_kind"),
                    "execution_id": link.get("execution_id"),
                    "outcome_status": "unknown",
                    "scientifically_successful": None,
                    "limitation": None,
                }
                kind = link.get("execution_kind")
                if kind == "attempt" and self.experiments is not None:
                    try:
                        got = self.experiments.get_execution_outcome(
                            program_id,
                            exp["experiment_id"],
                            str(link["execution_link_id"]),
                        )
                        outcome["outcome_status"] = got.get("status")
                        outcome["scientifically_successful"] = None
                    except ProgramError as exc:
                        outcome["outcome_status"] = "unavailable"
                        outcome["limitation"] = exc.code
                elif kind == "lab_session":
                    outcome["outcome_status"] = "reference_only"
                    outcome["limitation"] = (
                        "LabSession association is reference-only; "
                        "no structured scientific outcome in M7"
                    )
                elif kind == "l1_record":
                    outcome["outcome_status"] = "unsupported"
                    outcome["limitation"] = (
                        "l1_record linking is unsupported without a "
                        "program-scoped L1 index"
                    )
                else:
                    outcome["outcome_status"] = "unsupported"
                    outcome["limitation"] = f"unsupported execution kind: {kind}"
                execution_outcomes.append(outcome)

        # F4 claims (read-only context)
        claims_ctx = []
        if self.claims is not None:
            try:
                listed = self.claims.list_claims(program_id, limit=50)
                for claim in listed.get("claims") or []:
                    claims_ctx.append(
                        {
                            "claim_id": claim.get("claim_id"),
                            "status": claim.get("status"),
                            "head_version_id": claim.get("head_version_id"),
                        }
                    )
            except Exception:  # noqa: BLE001
                claims_ctx = []

        reuse = self._classify_reuse(
            evidence_by_id=evidence_by_id,
            attachments=attachments,
            exel_links=exel_links,
            occurrences=occurrences,
            execution_outcomes=execution_outcomes,
            experiments=experiments,
        )

        # E3 evaluations (derived assessments — not M6 evidence content).
        e3_evaluations: list[dict[str, Any]] = []
        if self.evaluations is not None:
            try:
                e3_evaluations = self.evaluations.list_for_synthesis_manifest(
                    program_id,
                    experiment_ids=[e["experiment_id"] for e in experiments] or None,
                )
            except Exception:  # noqa: BLE001
                e3_evaluations = []

        missing = []
        if not attachments and not exel_links:
            missing.append(
                {
                    "kind": "no_evidence_relationships",
                    "detail": "no M6 attachments or M7 evidence links in scope",
                }
            )
        for out in execution_outcomes:
            if out.get("outcome_status") in {"unavailable", "unsupported", "reference_only"}:
                missing.append(
                    {
                        "kind": "outcome_limitation",
                        "execution_link_id": out.get("execution_link_id"),
                        "detail": out.get("limitation"),
                    }
                )

        return {
            "program_id": program_id,
            "workstreams": workstreams,
            "hypotheses": hypotheses,
            "hypothesis_versions": versions,
            "experiments": experiments,
            "evidence": [evidence_by_id[k] for k in sorted(evidence_by_id.keys())],
            "attachments": attachments,
            "occurrences": occurrences,
            "experiment_evidence_links": exel_links,
            "execution_outcomes": execution_outcomes,
            "research_evaluations": e3_evaluations,
            "claims_context": claims_ctx,
            "reuse_classifications": reuse,
            "missing_or_unavailable": missing,
            "canonical_evidence_count": len(
                [e for e in evidence_by_id.values() if not e.get("unavailable")]
            ),
            "attachment_count": len(attachments),
            "exel_count": len(exel_links),
            "occurrence_count": len(occurrences),
            "verified": False,
            "note": (
                "Manifest is an input snapshot for an unverified synthesis draft. "
                "Attachment count is not evidence count."
            ),
        }

    def _classify_reuse(
        self,
        *,
        evidence_by_id: dict[str, dict[str, Any]],
        attachments: list[dict[str, Any]],
        exel_links: list[dict[str, Any]],
        occurrences: list[dict[str, Any]],
        execution_outcomes: list[dict[str, Any]],
        experiments: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        # Per canonical evidence: count distinct relationships
        for eid, evid in sorted(evidence_by_id.items()):
            att_n = sum(1 for a in attachments if a.get("evidence_id") == eid)
            exel_n = sum(1 for a in exel_links if a.get("evidence_id") == eid)
            occ_ids = [
                o.get("occurrence_id")
                for o in occurrences
                if o.get("evidence_id") == eid
            ]
            refs = att_n + exel_n
            classification = "independence_unestablished"
            if refs > 1:
                classification = "reused_evidence"
            if len(set(occ_ids)) > 1:
                classification = "separate_observations"
            rows.append(
                {
                    "evidence_id": eid,
                    "content_digest": evid.get("content_digest"),
                    "attachment_references": att_n,
                    "exel_references": exel_n,
                    "occurrence_ids": sorted({o for o in occ_ids if o}),
                    "classification": classification,
                    "note": (
                        "Multiple attachments/exel links do not increase "
                        "canonical evidence count."
                    ),
                }
            )

        # Execution-level classifications
        by_design: dict[str, list[dict[str, Any]]] = {}
        for out in execution_outcomes:
            if out.get("outcome_status") == "unsupported":
                continue
            key = f"{out.get('experiment_id')}:{out.get('design_version_id')}"
            by_design.setdefault(key, []).append(out)
        for key, group in sorted(by_design.items()):
            if len(group) < 2:
                continue
            kinds = {g.get("execution_kind") for g in group}
            ids = {g.get("execution_id") for g in group}
            if len(ids) < 2:
                continue
            classification = "distinct_executions"
            # replication_candidate only when same design + attempt outcomes available
            if (
                len(kinds) == 1
                and "attempt" in kinds
                and all(g.get("outcome_status") not in {None, "unknown", "unavailable"} for g in group)
            ):
                classification = "replication_candidate"
            else:
                # missing structured outcomes → cannot claim replication
                if any(
                    g.get("outcome_status") in {"reference_only", "unsupported", "unavailable"}
                    for g in group
                ):
                    classification = "independence_unestablished"
            rows.append(
                {
                    "kind": "execution_group",
                    "group_key": key,
                    "execution_link_ids": [g.get("execution_link_id") for g in group],
                    "classification": classification,
                    "note": (
                        "independent_replication is never asserted by M8; "
                        "replication_candidate requires compatible design + "
                        "distinct executions with usable provenance."
                    ),
                }
            )
        return rows

    def _build_comparative_input(self, manifest: Mapping[str, Any]) -> dict[str, Any]:
        per_ws = []
        for ws in manifest.get("workstreams") or []:
            wid = ws["workstream_id"]
            evid_ids = sorted(
                {
                    a.get("evidence_id")
                    for a in (manifest.get("attachments") or [])
                    if a.get("workstream_id") == wid
                }
            )
            # Experiments linked to this workstream
            exp_ids = [
                e["experiment_id"]
                for e in (manifest.get("experiments") or [])
                if wid in (e.get("workstream_ids") or [])
            ]
            for e in manifest.get("experiments") or []:
                if e["experiment_id"] in exp_ids:
                    for link in e.get("evidence_links") or []:
                        if link.get("evidence_id"):
                            evid_ids.append(link["evidence_id"])
            evid_ids = sorted(set(evid_ids))
            structured_findings = []
            # Only surface persisted evidence relationships — never invent findings
            for eid in evid_ids:
                structured_findings.append(
                    {
                        "kind": "evidence_reference",
                        "evidence_id": eid,
                        "source": "scoped_relationship",
                    }
                )
            per_ws.append(
                {
                    "workstream_id": wid,
                    "strategy_role": ws.get("strategy_role"),
                    "status": ws.get("status"),
                    "hypothesis_ids": ws.get("hypothesis_ids"),
                    "evidence_ids": evid_ids,
                    "experiment_ids": exp_ids,
                    "structured_findings": structured_findings,
                    "limitation": (
                        None
                        if structured_findings
                        else "no_structured_findings_in_scope"
                    ),
                }
            )

        # Deterministic agreement candidates: shared canonical evidence across WS
        evidence_to_ws: dict[str, set[str]] = {}
        for ws in per_ws:
            for eid in ws["evidence_ids"]:
                evidence_to_ws.setdefault(eid, set()).add(ws["workstream_id"])
        shared = [
            {
                "evidence_id": eid,
                "workstream_ids": sorted(wids),
                "interpretation": "shared_canonical_evidence",
                "independence": "reused_evidence",
            }
            for eid, wids in sorted(evidence_to_ws.items())
            if len(wids) > 1
        ]

        return {
            "workstreams": per_ws,
            "shared_canonical_evidence": shared,
            "reuse_classifications": manifest.get("reuse_classifications"),
            "hypothesis_versions": manifest.get("hypothesis_versions"),
            "execution_outcomes": manifest.get("execution_outcomes"),
            "missing_or_unavailable": manifest.get("missing_or_unavailable"),
            "canonical_evidence_count": manifest.get("canonical_evidence_count"),
            "verified": False,
            "instruction": (
                "Interpret only the provided comparative input. "
                "Do not invent evidence IDs. Do not claim independent "
                "replication. Always keep verified=false."
            ),
        }

    def _invoke_llm(
        self, comparative: Mapping[str, Any]
    ) -> CrossWorkstreamSynthesisOutput:
        assert self.provider is not None
        value = {
            "instructions": (
                f"{PROMPT_TEMPLATE_VERSION}\n"
                "Produce a cross-workstream research synthesis draft.\n"
                "verified must be false.\n"
                "Cite only evidence_ids present in the input.\n"
                "Never claim independent_replication.\n"
                f"INPUT={_stable_json(comparative)}"
            )
        }
        try:
            raw = self.provider.with_structured_output(
                CrossWorkstreamSynthesisOutput
            ).invoke(value)
        except ProviderError as exc:
            code = "provider_unavailable"
            if exc.code in {
                "malformed_response",
                "malformed_output",
                "schema_mismatch",
                "empty_output",
            }:
                code = "malformed_structured_output"
            raise ProgramError(code, str(exc)) from exc
        except ValidationError as exc:
            raise ProgramError(
                "malformed_structured_output",
                "synthesis output did not match schema",
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise ProgramError(
                "model_invocation_failed", "synthesis model failed"
            ) from exc

        if isinstance(raw, CrossWorkstreamSynthesisOutput):
            out = raw
        else:
            try:
                out = CrossWorkstreamSynthesisOutput.model_validate(raw)
            except ValidationError as exc:
                raise ProgramError(
                    "malformed_structured_output",
                    "synthesis output did not match schema",
                ) from exc
        if out.verified is not False:
            raise ProgramError(
                "invalid_synthesis_output",
                "synthesis output must set verified=false",
                fields=["verified"],
            )
        return out

    def _validate_llm_output(
        self, llm_out: Mapping[str, Any], manifest: Mapping[str, Any]
    ) -> None:
        allowed_evid = {
            e["evidence_id"]
            for e in (manifest.get("evidence") or [])
            if e.get("evidence_id") and not e.get("unavailable")
        }
        allowed_occ = {
            o.get("occurrence_id") for o in (manifest.get("occurrences") or [])
        }
        allowed_ws = {
            w["workstream_id"] for w in (manifest.get("workstreams") or [])
        }
        allowed_hver = {
            v["hypothesis_version_id"]
            for v in (manifest.get("hypothesis_versions") or [])
        }
        allowed_hyp = {
            v.get("hypothesis_id") for v in (manifest.get("hypothesis_versions") or [])
        }

        def check_evid(ids: list[Any], field: str) -> None:
            for eid in ids:
                if eid not in allowed_evid:
                    raise ProgramError(
                        "invalid_evidence_citation",
                        f"cited evidence not in synthesis manifest: {eid}",
                        fields=[field],
                    )

        for item in llm_out.get("agreements") or []:
            check_evid(item.get("evidence_ids") or [], "agreements")
            for wid in item.get("workstream_ids") or []:
                if wid not in allowed_ws:
                    raise ProgramError(
                        "invalid_evidence_citation",
                        "agreement cites out-of-scope workstream",
                        fields=["agreements"],
                    )
            indep = item.get("independence")
            if indep and indep not in REPLICATION_CLASSES:
                raise ProgramError(
                    "invalid_replication_classification",
                    f"unsupported independence label: {indep}",
                    fields=["independence"],
                )
            if indep == "reused_evidence":
                pass
            # Forbid claiming stronger independence than reuse data supports
            # when only one canonical evidence id is cited
            evids = item.get("evidence_ids") or []
            if indep in {"replication_candidate", "distinct_executions"} and len(set(evids)) <= 1:
                # Still allow if execution classifications support it globally —
                # but never upgrade reused single evidence to replication.
                reuse_rows = [
                    r
                    for r in (manifest.get("reuse_classifications") or [])
                    if r.get("evidence_id") in evids
                ]
                if reuse_rows and all(
                    r.get("classification") == "reused_evidence" for r in reuse_rows
                ):
                    raise ProgramError(
                        "invalid_replication_classification",
                        "reused canonical evidence cannot be labeled as replication",
                        fields=["independence"],
                    )

        for item in llm_out.get("contradictions") or []:
            check_evid(item.get("evidence_ids") or [], "contradictions")
        for item in llm_out.get("complementary_findings") or []:
            check_evid(item.get("evidence_ids") or [], "complementary_findings")
        for item in llm_out.get("workstream_findings") or []:
            check_evid(item.get("evidence_ids") or [], "workstream_findings")
            for oid in item.get("occurrence_ids") or []:
                if oid not in allowed_occ:
                    raise ProgramError(
                        "invalid_evidence_citation",
                        "occurrence not in synthesis manifest",
                        fields=["occurrence_ids"],
                    )

        for assessment in llm_out.get("hypothesis_assessments") or []:
            if assessment.get("verified") is not False:
                raise ProgramError(
                    "invalid_synthesis_output",
                    "hypothesis assessment must be verified=false",
                    fields=["verified"],
                )
            if assessment.get("hypothesis_version_id") not in allowed_hver:
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "assessment HypothesisVersion not in scope",
                    fields=["hypothesis_version_id"],
                )
            if assessment.get("hypothesis_id") not in allowed_hyp:
                raise ProgramError(
                    "invalid_hypothesis_version",
                    "assessment Hypothesis not in scope",
                    fields=["hypothesis_id"],
                )
            if assessment.get("category") not in ASSESSMENT_CATEGORIES:
                raise ProgramError(
                    "invalid_synthesis_output",
                    "unknown assessment category",
                    fields=["category"],
                )
            check_evid(
                assessment.get("supporting_evidence_ids") or [],
                "supporting_evidence_ids",
            )
            check_evid(
                assessment.get("contradictory_evidence_ids") or [],
                "contradictory_evidence_ids",
            )

    def _assemble_version(
        self,
        *,
        program_id: str,
        synthesis_id: str,
        syn: Mapping[str, Any],
        manifest: dict[str, Any],
        input_fp: str,
        comparative: dict[str, Any],
        llm_out: dict[str, Any] | None,
        generation_mode: str,
        provider_meta: dict[str, Any],
        created_by: str,
    ) -> dict[str, Any]:
        # Deterministic baseline
        agreements = []
        for shared in comparative.get("shared_canonical_evidence") or []:
            agreements.append(
                {
                    "finding": (
                        "Multiple workstreams reference the same canonical evidence"
                    ),
                    "workstream_ids": shared["workstream_ids"],
                    "evidence_ids": [shared["evidence_id"]],
                    "evidence_reuse": "reused",
                    "independence": "reused_evidence",
                    "notes": (
                        "Shared citation is evidence reuse, not independent "
                        "confirmation."
                    ),
                }
            )

        assessments = []
        for ver in manifest.get("hypothesis_versions") or []:
            related = []
            for e in manifest.get("evidence") or []:
                # Evidence related via HV attachment
                for att in manifest.get("attachments") or []:
                    if (
                        att.get("hypothesis_version_id") == ver["hypothesis_version_id"]
                        and att.get("evidence_id") == e.get("evidence_id")
                    ):
                        related.append(e["evidence_id"])
            related = sorted(set(related))
            category = (
                "insufficient_evidence" if not related else "mixed_evidence"
            )
            if not related:
                category = "insufficient_evidence"
            elif len(related) >= 1:
                # Presence of evidence is not automatic support
                category = "mixed_evidence"
            assessments.append(
                {
                    "hypothesis_id": ver.get("hypothesis_id"),
                    "hypothesis_version_id": ver.get("hypothesis_version_id"),
                    "category": category,
                    "supporting_findings": [],
                    "contradictory_findings": [],
                    "evidence_ids": related,
                    "distinct_evidence_count": len(set(related)),
                    "replication_notes": [
                        r
                        for r in (manifest.get("reuse_classifications") or [])
                        if r.get("evidence_id") in related
                        or r.get("kind") == "execution_group"
                    ],
                    "uncertainty": (
                        "Deterministic baseline does not infer scientific support "
                        "from evidence presence alone."
                    ),
                    "missing_evidence": [
                        m
                        for m in (manifest.get("missing_or_unavailable") or [])
                    ],
                    "recommended_next": (
                        "Collect distinct execution-backed observations before "
                        "claiming support or contradiction."
                    ),
                    "verified": False,
                }
            )

        contradictions: list[dict[str, Any]] = []
        complementary: list[dict[str, Any]] = []
        unresolved = [
            m.get("detail") or m.get("kind")
            for m in (manifest.get("missing_or_unavailable") or [])
        ]
        workstream_findings = comparative.get("workstreams") or []
        suggested = [
            {
                "action": "Investigate reused evidence that appears under multiple workstreams",
                "rationale": "Reuse is not independent confirmation",
                "related_workstream_ids": list(syn.get("scope", {}).get("workstream_ids") or []),
                "related_hypothesis_version_ids": [
                    v["hypothesis_version_id"]
                    for v in (manifest.get("hypothesis_versions") or [])
                ],
            }
        ]
        limitations = [
            "M8 synthesis is an unverified draft",
            "LabSession outcomes are reference-only",
            "L1 execution outcomes are unsupported",
            "Evidence attachment count ≠ independent evidence count",
        ]
        uncertainty = (
            "This synthesis does not establish verified scientific truth. "
            "F4 VerificationDecisionService.apply remains the only authority "
            "that can apply a Verified decision."
        )

        if llm_out is not None:
            agreements = [dict(x) for x in (llm_out.get("agreements") or [])] or agreements
            contradictions = [dict(x) for x in (llm_out.get("contradictions") or [])]
            complementary = [
                dict(x) for x in (llm_out.get("complementary_findings") or [])
            ]
            unresolved = list(llm_out.get("unresolved_questions") or unresolved)
            if llm_out.get("workstream_findings"):
                workstream_findings = [
                    dict(x) for x in llm_out["workstream_findings"]
                ]
            if llm_out.get("hypothesis_assessments"):
                assessments = []
                for a in llm_out["hypothesis_assessments"]:
                    row = dict(a)
                    row["verified"] = False
                    assessments.append(row)
            if llm_out.get("suggested_actions"):
                suggested = [dict(x) for x in llm_out["suggested_actions"]]
            if llm_out.get("limitations"):
                limitations = list(llm_out["limitations"]) + [
                    "M8 synthesis remains verified=false"
                ]
            if llm_out.get("uncertainty"):
                uncertainty = str(llm_out["uncertainty"])
            objective_summary = llm_out.get("objective_summary") or syn.get(
                "research_objective"
            )
        else:
            objective_summary = syn.get("research_objective")

        return {
            "input_manifest": manifest,
            "input_fingerprint": input_fp,
            "comparative_input": comparative,
            "generation_mode": generation_mode,
            "provider": provider_meta,
            "objective_summary": objective_summary,
            "workstream_findings": workstream_findings,
            "agreements": agreements,
            "contradictions": contradictions,
            "complementary_findings": complementary,
            "unresolved_questions": unresolved,
            "hypothesis_assessments": assessments,
            "suggested_actions": suggested,
            "limitations": limitations,
            "uncertainty": uncertainty,
            "reuse_classifications": manifest.get("reuse_classifications"),
            "canonical_evidence_count": manifest.get("canonical_evidence_count"),
            "verified": False,
            "designation": "unverified_synthesis_draft",
        }


    def _validate_workstreams(
        self, program_id: str, workstream_ids: list[str]
    ) -> list[str]:
        if not isinstance(workstream_ids, list):
            raise ProgramError(
                "invalid_request",
                "workstream_ids must be a list",
                fields=["workstream_ids"],
            )
        cleaned = []
        seen: set[str] = set()
        for wid in workstream_ids:
            if not isinstance(wid, str) or _WS.fullmatch(wid) is None:
                raise ProgramError(
                    "invalid_workstream",
                    "workstream id is invalid",
                    fields=["workstream_ids"],
                )
            if wid in seen:
                raise ProgramError(
                    "duplicate_workstream_selection",
                    "duplicate workstream ids are not allowed",
                    fields=["workstream_ids"],
                )
            seen.add(wid)
            cleaned.append(wid)
        if len(cleaned) < 2:
            raise ProgramError(
                "insufficient_workstream_count",
                "cross-workstream synthesis requires at least two distinct workstreams",
                fields=["workstream_ids"],
            )
        if self.workstreams is None:
            raise ProgramError(
                "invalid_workstream",
                "WorkstreamStore is required",
                fields=["workstream_ids"],
            )
        for wid in cleaned:
            ws = self.workstreams.get_workstream(program_id, wid, refresh=False)
            if ws.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "workstream does not belong to this program",
                    fields=["workstream_ids"],
                )
        return cleaned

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
        self, program_id: str, version_ids: list[str]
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
            out.append(vid)
        return _unique(out)

    def _validate_experiment_ids(
        self, program_id: str, experiment_ids: list[str]
    ) -> list[str]:
        out = []
        for eid in experiment_ids:
            if not isinstance(eid, str) or _EXR.fullmatch(eid) is None:
                raise ProgramError(
                    "invalid_experiment_reference",
                    "experiment id is invalid",
                    fields=["experiment_ids"],
                )
            if self.experiments is None:
                raise ProgramError(
                    "invalid_experiment_reference",
                    "ExperimentStore is required",
                    fields=["experiment_ids"],
                )
            exp = self.experiments.get_experiment(program_id, eid)
            if exp.get("program_id") != program_id:
                raise ProgramError(
                    "program_ownership_mismatch",
                    "experiment does not belong to this program",
                    fields=["experiment_ids"],
                )
            out.append(eid)
        return _unique(out)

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


    def _program_root(self, program_id: str):
        path = self.root / program_id
        (path / "versions").mkdir(parents=True, exist_ok=True)
        (path / "operations").mkdir(parents=True, exist_ok=True)
        (path / "manifests").mkdir(parents=True, exist_ok=True)
        (path / "indexes").mkdir(parents=True, exist_ok=True)
        return path

    def _synthesis_path(self, program_id: str, synthesis_id: str):
        return self._program_root(program_id) / f"{synthesis_id}.json"

    def _version_path(self, program_id: str, version_id: str):
        return self._program_root(program_id) / "versions" / f"{version_id}.json"

    def _op_path(self, program_id: str, op_id: str):
        return self._program_root(program_id) / "operations" / f"{op_id}.json"

    def _manifest_path(self, program_id: str, op_id: str):
        return self._program_root(program_id) / "manifests" / f"{op_id}.json"

    def _idem_path(self, program_id: str):
        return self._program_root(program_id) / "indexes" / "_idempotency.json"

    def _read_synthesis_unlocked(self, program_id: str, synthesis_id: str):
        if _SYN.fullmatch(synthesis_id) is None:
            return None
        path = self._synthesis_path(program_id, synthesis_id)
        if not path.is_file():
            return None
        body = read_json_object(path, corrupt_code="corrupt_synthesis")
        if body.get("kind") != SYNTHESIS_KIND:
            raise ProgramError(
                "corrupt_synthesis", "invalid synthesis kind", fields=["kind"]
            )
        return body

    def _write_synthesis_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._synthesis_path(program_id, str(body["synthesis_id"])), dict(body)
        )

    def _read_version_unlocked(self, program_id: str, version_id: str):
        if _SYNV.fullmatch(version_id) is None:
            return None
        path = self._version_path(program_id, version_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_synthesis")

    def _write_version_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._version_path(program_id, str(body["version_id"])), dict(body)
        )

    def _read_op_unlocked(self, program_id: str, op_id: str):
        path = self._op_path(program_id, op_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_synthesis")

    def _write_op_unlocked(self, program_id: str, body: Mapping[str, Any]) -> None:
        atomic_write_json(
            self._op_path(program_id, str(body["operation_id"])), dict(body)
        )

    def _list_syntheses_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        root = self._program_root(program_id)
        rows = []
        for path in sorted(root.glob("syn-*.json")):
            try:
                rows.append(read_json_object(path, corrupt_code="corrupt_synthesis"))
            except ProgramError:
                continue
        return rows

    def _lookup_idem_unlocked(
        self, program_id: str, bucket: str, key: str
    ) -> str | None:
        path = self._idem_path(program_id)
        if not path.is_file():
            return None
        data = read_json_object(path, corrupt_code="corrupt_synthesis")
        val = (data.get(bucket) or {}).get(key)
        return val if isinstance(val, str) else None

    def _index_idem_unlocked(
        self, program_id: str, bucket: str, key: str, entity_id: str
    ) -> None:
        path = self._idem_path(program_id)
        data: dict[str, Any] = {}
        if path.is_file():
            try:
                data = read_json_object(path, corrupt_code="corrupt_synthesis")
            except ProgramError:
                data = {}
        data.setdefault(bucket, {})[key] = entity_id
        atomic_write_json(path, data)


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


def _public_synthesis(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "synthesis_id": body.get("synthesis_id"),
        "program_id": body.get("program_id"),
        "title": body.get("title"),
        "research_objective": body.get("research_objective"),
        "status": body.get("status"),
        "scope": dict(body.get("scope") or {}),
        "scope_fingerprint": body.get("scope_fingerprint"),
        "current_version_id": body.get("current_version_id"),
        "version_ids": list(body.get("version_ids") or []),
        "verified": False,
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
    }


def _public_synthesis_summary(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "synthesis_id": body.get("synthesis_id"),
        "program_id": body.get("program_id"),
        "title": body.get("title"),
        "status": body.get("status"),
        "current_version_id": body.get("current_version_id"),
        "workstream_ids": list((body.get("scope") or {}).get("workstream_ids") or []),
        "verified": False,
        "updated_at": body.get("updated_at"),
    }


def _public_version(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "version_id": body.get("version_id"),
        "synthesis_id": body.get("synthesis_id"),
        "program_id": body.get("program_id"),
        "revision": body.get("revision"),
        "revision_of": body.get("revision_of"),
        "input_fingerprint": body.get("input_fingerprint"),
        "input_manifest": body.get("input_manifest"),
        "generation_mode": body.get("generation_mode"),
        "provider": body.get("provider"),
        "objective_summary": body.get("objective_summary"),
        "workstream_findings": body.get("workstream_findings"),
        "agreements": body.get("agreements"),
        "contradictions": body.get("contradictions"),
        "complementary_findings": body.get("complementary_findings"),
        "unresolved_questions": body.get("unresolved_questions"),
        "hypothesis_assessments": body.get("hypothesis_assessments"),
        "suggested_actions": body.get("suggested_actions"),
        "limitations": body.get("limitations"),
        "uncertainty": body.get("uncertainty"),
        "reuse_classifications": body.get("reuse_classifications"),
        "canonical_evidence_count": body.get("canonical_evidence_count"),
        "designation": body.get("designation") or "unverified_synthesis_draft",
        "verified": False,
        "created_by": body.get("created_by"),
        "created_at": body.get("created_at"),
    }


def _public_version_summary(body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "version_id": body.get("version_id"),
        "synthesis_id": body.get("synthesis_id"),
        "revision": body.get("revision"),
        "input_fingerprint": body.get("input_fingerprint"),
        "generation_mode": body.get("generation_mode"),
        "verified": False,
        "created_at": body.get("created_at"),
    }


__all__ = [
    "ASSESSMENT_CATEGORIES",
    "CONTRACT_VERSION",
    "CrossWorkstreamSynthesisOutput",
    "REPLICATION_CLASSES",
    "SynthesisStore",
    "fingerprint_payload",
]
