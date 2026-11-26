"""M1 — Hypothesis portfolio persistence (research domain, not execution).

All mutations hold ``ProgramStore._lock``. Uses atomic JSON writes and
``ProgramEventStore.append_unlocked`` while the lock is held.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from programs.events import ProgramEventStore
from programs.json_io import atomic_write_json, read_json_object
from programs.store import ProgramError, ProgramStore

_PROGRAM = re.compile(r"^prog-[a-z0-9]{8,32}\Z")
_HYP = re.compile(r"^hyp-[a-z0-9]{8,32}\Z")
_HVER = re.compile(r"^hver-[a-z0-9]{8,32}\Z")
_HREL = re.compile(r"^hrel-[a-z0-9]{8,32}\Z")
_HPORT = re.compile(r"^hport-[a-z0-9]{8,32}\Z")

HYPOTHESIS_KIND = "research_hypothesis"
HYPOTHESIS_VERSION_KIND = "research_hypothesis_version"
RELATIONSHIP_KIND = "research_hypothesis_relationship"
PORTFOLIO_KIND = "research_hypothesis_portfolio"
SCHEMA_VERSION = 1

HYPOTHESIS_STATUSES = frozenset(
    {"proposed", "accepted", "deferred", "superseded", "abandoned"}
)

_LEGAL_TRANSITIONS: dict[str, frozenset[str]] = {
    "proposed": frozenset({"accepted", "deferred", "abandoned", "superseded"}),
    "accepted": frozenset({"deferred", "abandoned", "superseded"}),
    "deferred": frozenset({"accepted", "abandoned", "superseded"}),
    "abandoned": frozenset(),
    "superseded": frozenset(),
}

RELATION_KINDS = frozenset(
    {
        "equivalent_to",
        "overlaps",
        "complementary_to",
        "contradicts",
        "depends_on",
        "refines",
    }
)
_SYMMETRIC_RELATIONS = frozenset(
    {"equivalent_to", "overlaps", "complementary_to", "contradicts"}
)
_DIRECTIONAL_RELATIONS = frozenset({"depends_on", "refines"})

_GAIN_BANDS = frozenset({"high", "medium", "low"})

_STATUS_EVENTS = {
    "accepted": "hypothesis_accepted",
    "deferred": "hypothesis_deferred",
    "superseded": "hypothesis_superseded",
    "abandoned": "hypothesis_abandoned",
}

_PORTFOLIO_MATERIAL_STATUSES = frozenset(
    {"accepted", "deferred", "abandoned", "superseded"}
)

_SECRET_KEY_FRAGMENTS = frozenset(
    {
        "token",
        "secret",
        "password",
        "api_key",
        "apikey",
        "authorization",
        "credential",
        "private_key",
        "grant",
        "bearer",
    }
)

_STATEMENT_MAX = 8_000
_RATIONALE_MAX = 8_000
_FIELD_LIST_ITEM_MAX = 2_000
_RELATION_RATIONALE_MAX = 4_000
_ACTOR_ID_MAX = 200


class HypothesisStore:
    """Durable hypotheses, versions, relationships, and portfolio per program."""

    def __init__(
        self,
        workspace_root: Path | ProgramStore,
        *,
        workspace: str | None = None,
    ) -> None:
        if isinstance(workspace_root, ProgramStore):
            self.programs = workspace_root
            self.workspace_root = self.programs.workspace_root
        else:
            self.workspace_root = Path(workspace_root)
            self.programs = ProgramStore(self.workspace_root)
        self.workspace = workspace or self.workspace_root.name
        self.root = self.programs.root / "hypotheses"
        self.root.mkdir(parents=True, exist_ok=True)
        self.events = ProgramEventStore(self.programs)


    def create_hypothesis(
        self,
        program_id: str,
        *,
        statement: str,
        rationale: str,
        assumptions: list[str] | None = None,
        success_criteria: list[str] | None = None,
        failure_criteria: list[str] | None = None,
        expected_information_gain_band: str | None = None,
        information_gain_rationale: str | None = None,
        uncertainty_notes: str | None = None,
        resource_estimate: dict[str, Any] | None = None,
        created_by: str = "operator.local",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create hypothesis head + revision 1 (status proposed) and portfolio membership."""
        _require_program_id(program_id)
        fields = _normalise_version_fields(
            statement=statement,
            rationale=rationale,
            assumptions=assumptions,
            success_criteria=success_criteria,
            failure_criteria=failure_criteria,
            expected_information_gain_band=expected_information_gain_band,
            information_gain_rationale=information_gain_rationale,
            uncertainty_notes=uncertainty_notes,
            resource_estimate=resource_estimate,
        )
        actor = _require_actor(created_by)
        meta = _normalise_metadata(metadata)

        with self.programs._lock:
            self.programs._read_program(program_id)
            hypothesis_id = f"hyp-{uuid.uuid4().hex[:16]}"
            version_id = f"hver-{uuid.uuid4().hex[:16]}"
            now = _now()
            content_hash = hypothesis_content_hash(fields)
            version = _version_doc(
                version_id=version_id,
                hypothesis_id=hypothesis_id,
                program_id=program_id,
                revision=1,
                fields=fields,
                content_hash=content_hash,
                created_at=now,
                created_by=actor,
                revision_of=None,
                successor_of=None,
                split_from=None,
            )
            hypothesis = {
                "kind": HYPOTHESIS_KIND,
                "schema_version": SCHEMA_VERSION,
                "hypothesis_id": hypothesis_id,
                "program_id": program_id,
                "status": "proposed",
                "head_version_id": version_id,
                "created_at": now,
                "updated_at": now,
                "created_by": actor,
                "metadata": meta,
            }
            self._write_version_unlocked(program_id, version_id, version)
            self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)

            portfolio, portfolio_created = self._ensure_portfolio_unlocked(
                program_id, actor, emit_created_event=False
            )
            bumped = self._portfolio_add_hypothesis_unlocked(
                program_id, portfolio, hypothesis_id, actor
            )

            self.events.append_unlocked(
                program_id,
                "hypothesis_proposed",
                payload={
                    "hypothesis_id": hypothesis_id,
                    "version_id": version_id,
                    "status": "proposed",
                    "revision": 1,
                },
            )
            if portfolio_created:
                self.events.append_unlocked(
                    program_id,
                    "portfolio_created",
                    payload={
                        "portfolio_id": portfolio.get("portfolio_id"),
                        "portfolio_version": portfolio.get("portfolio_version"),
                        "objective_fingerprint": portfolio.get("objective_fingerprint"),
                    },
                )
            if bumped:
                self._emit_portfolio_updated_unlocked(program_id, portfolio)

            return _public_hypothesis(hypothesis, head_version=version)

    def list_hypotheses(self, program_id: str) -> dict[str, Any]:
        _require_program_id(program_id)
        with self.programs._lock:
            self.programs._read_program(program_id)
            items = self._list_hypothesis_heads_unlocked(program_id)
        return {"program_id": program_id, "hypotheses": items}

    def get_hypothesis(
        self,
        hypothesis_id: str,
        *,
        include_versions: bool = False,
    ) -> dict[str, Any]:
        _require_hypothesis_id(hypothesis_id)
        with self.programs._lock:
            hypothesis = self._read_hypothesis_unlocked(hypothesis_id)
            program_id = str(hypothesis["program_id"])
            head = self._read_version_unlocked(program_id, str(hypothesis["head_version_id"]))
            out = _public_hypothesis(hypothesis, head_version=head)
            if include_versions:
                out["versions"] = self._list_versions_for_hypothesis_unlocked(
                    program_id, hypothesis_id
                )
            return out

    def add_revision(
        self,
        hypothesis_id: str,
        *,
        statement: str,
        rationale: str,
        assumptions: list[str] | None = None,
        success_criteria: list[str] | None = None,
        failure_criteria: list[str] | None = None,
        expected_information_gain_band: str | None = None,
        information_gain_rationale: str | None = None,
        uncertainty_notes: str | None = None,
        resource_estimate: dict[str, Any] | None = None,
        created_by: str = "operator.local",
    ) -> dict[str, Any]:
        _require_hypothesis_id(hypothesis_id)
        fields = _normalise_version_fields(
            statement=statement,
            rationale=rationale,
            assumptions=assumptions,
            success_criteria=success_criteria,
            failure_criteria=failure_criteria,
            expected_information_gain_band=expected_information_gain_band,
            information_gain_rationale=information_gain_rationale,
            uncertainty_notes=uncertainty_notes,
            resource_estimate=resource_estimate,
        )
        actor = _require_actor(created_by)

        with self.programs._lock:
            hypothesis = self._read_hypothesis_unlocked(hypothesis_id)
            program_id = str(hypothesis["program_id"])
            if hypothesis.get("status") in {"abandoned", "superseded"}:
                raise ProgramError(
                    "invalid_hypothesis_status",
                    "cannot revise a terminal hypothesis",
                    fields=["hypothesis_id", "status"],
                )
            prev_head_id = str(hypothesis["head_version_id"])
            prev_head = self._read_version_unlocked(program_id, prev_head_id)
            prev_revision = int(prev_head.get("revision") or 0)
            version_id = f"hver-{uuid.uuid4().hex[:16]}"
            now = _now()
            content_hash = hypothesis_content_hash(fields)
            version = _version_doc(
                version_id=version_id,
                hypothesis_id=hypothesis_id,
                program_id=program_id,
                revision=prev_revision + 1,
                fields=fields,
                content_hash=content_hash,
                created_at=now,
                created_by=actor,
                revision_of=prev_head_id,
                successor_of=None,
                split_from=None,
            )
            hypothesis["head_version_id"] = version_id
            hypothesis["updated_at"] = now
            self._write_version_unlocked(program_id, version_id, version)
            self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)

            portfolio = self._read_portfolio_unlocked(program_id, missing_ok=True)
            bumped = False
            if portfolio is not None:
                bumped = self._portfolio_member_head_changed_unlocked(
                    program_id, portfolio, hypothesis_id, actor
                )

            self.events.append_unlocked(
                program_id,
                "hypothesis_revised",
                payload={
                    "hypothesis_id": hypothesis_id,
                    "version_id": version_id,
                    "prev_version_id": prev_head_id,
                    "revision": version["revision"],
                },
            )
            if bumped and portfolio is not None:
                self._emit_portfolio_updated_unlocked(program_id, portfolio)

            return {
                "hypothesis": _public_hypothesis(hypothesis, head_version=version),
                "version": dict(version),
            }

    def transition_status(
        self,
        hypothesis_id: str,
        *,
        status: str,
        created_by: str = "operator.local",
    ) -> dict[str, Any]:
        _require_hypothesis_id(hypothesis_id)
        if status not in HYPOTHESIS_STATUSES:
            raise ProgramError(
                "invalid_hypothesis_status",
                "status is not recognised",
                fields=["status"],
            )
        if status == "superseded":
            raise ProgramError(
                "successor_required",
                "superseded requires a merge successor (not implemented in M1)",
                fields=["status"],
            )
        actor = _require_actor(created_by)

        with self.programs._lock:
            hypothesis = self._read_hypothesis_unlocked(hypothesis_id)
            program_id = str(hypothesis["program_id"])
            current = str(hypothesis.get("status") or "proposed")
            if status == current:
                head = self._read_version_unlocked(
                    program_id, str(hypothesis["head_version_id"])
                )
                return _public_hypothesis(hypothesis, head_version=head)

            allowed = _LEGAL_TRANSITIONS.get(current, frozenset())
            if status not in allowed:
                raise ProgramError(
                    "invalid_hypothesis_status",
                    f"cannot transition from {current} to {status}",
                    fields=["status", "hypothesis_id"],
                )

            hypothesis["status"] = status
            hypothesis["updated_at"] = _now()
            self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)

            portfolio = self._read_portfolio_unlocked(program_id, missing_ok=True)
            bumped = False
            if portfolio is not None and status in _PORTFOLIO_MATERIAL_STATUSES:
                bumped = self._portfolio_material_status_unlocked(
                    program_id, portfolio, actor
                )

            event_type = _STATUS_EVENTS.get(status)
            if event_type:
                self.events.append_unlocked(
                    program_id,
                    event_type,
                    payload={
                        "hypothesis_id": hypothesis_id,
                        "status": status,
                        "prev_status": current,
                    },
                )
            if bumped and portfolio is not None:
                self._emit_portfolio_updated_unlocked(program_id, portfolio)

            head = self._read_version_unlocked(program_id, str(hypothesis["head_version_id"]))
            return _public_hypothesis(hypothesis, head_version=head)

    def record_relationship(
        self,
        program_id: str,
        *,
        relation_kind: str,
        source_hypothesis_id: str,
        target_hypothesis_id: str,
        source_version_id: str | None = None,
        target_version_id: str | None = None,
        rationale: str,
        created_by: str = "operator.local",
        provenance: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _require_program_id(program_id)
        if relation_kind not in RELATION_KINDS:
            raise ProgramError(
                "hypothesis_relationship_invalid",
                "relation_kind is not recognised",
                fields=["relation_kind"],
            )
        _require_hypothesis_id(source_hypothesis_id)
        _require_hypothesis_id(target_hypothesis_id)
        if source_hypothesis_id == target_hypothesis_id:
            raise ProgramError(
                "hypothesis_relationship_invalid",
                "source and target must differ",
                fields=["source_hypothesis_id", "target_hypothesis_id"],
            )
        rationale_clean = _require_text(
            rationale, "rationale", max_len=_RELATION_RATIONALE_MAX
        )
        actor = _require_actor(created_by)
        prov = _normalise_provenance(provenance, actor)

        with self.programs._lock:
            self.programs._read_program(program_id)
            source = self._read_hypothesis_unlocked(source_hypothesis_id)
            target = self._read_hypothesis_unlocked(target_hypothesis_id)
            if source.get("program_id") != program_id or target.get("program_id") != program_id:
                raise ProgramError(
                    "program_mismatch",
                    "hypotheses must belong to the request program",
                    fields=["program_id"],
                )
            if source_version_id:
                sv = self._read_version_unlocked(program_id, source_version_id)
                if sv.get("hypothesis_id") != source_hypothesis_id:
                    raise ProgramError(
                        "unknown_hypothesis_version",
                        "source_version_id does not belong to source hypothesis",
                        fields=["source_version_id"],
                    )
            if target_version_id:
                tv = self._read_version_unlocked(program_id, target_version_id)
                if tv.get("hypothesis_id") != target_hypothesis_id:
                    raise ProgramError(
                        "unknown_hypothesis_version",
                        "target_version_id does not belong to target hypothesis",
                        fields=["target_version_id"],
                    )

            existing = self._find_matching_relationship_unlocked(
                program_id,
                relation_kind=relation_kind,
                source_hypothesis_id=source_hypothesis_id,
                target_hypothesis_id=target_hypothesis_id,
                source_version_id=source_version_id,
                target_version_id=target_version_id,
            )
            if existing is not None:
                if _relationship_semantic_equal(
                    existing,
                    rationale=rationale_clean,
                    source_version_id=source_version_id,
                    target_version_id=target_version_id,
                    provenance=prov,
                ):
                    return _public_relationship(existing)
                raise ProgramError(
                    "relationship_exists",
                    "an active relationship with different content already exists",
                    fields=["relation_kind", "source_hypothesis_id", "target_hypothesis_id"],
                )

            relation_id = f"hrel-{uuid.uuid4().hex[:16]}"
            now = _now()
            directional = relation_kind in _DIRECTIONAL_RELATIONS
            relationship = {
                "kind": RELATIONSHIP_KIND,
                "schema_version": SCHEMA_VERSION,
                "relationship_id": relation_id,
                "program_id": program_id,
                "relation_kind": relation_kind,
                "source_hypothesis_id": source_hypothesis_id,
                "target_hypothesis_id": target_hypothesis_id,
                "source_version_id": source_version_id,
                "target_version_id": target_version_id,
                "directional": directional,
                "rationale": rationale_clean,
                "created_at": now,
                "created_by": actor,
                "provenance": prov,
                "active": True,
            }
            self._write_relationship_unlocked(program_id, relation_id, relationship)

            portfolio, portfolio_created = self._ensure_portfolio_unlocked(
                program_id, actor, emit_created_event=False
            )
            bumped = self._portfolio_add_relationship_unlocked(
                program_id, portfolio, relation_id, actor
            )

            self.events.append_unlocked(
                program_id,
                "hypothesis_relationship_recorded",
                payload={
                    "relationship_id": relation_id,
                    "relation_kind": relation_kind,
                    "source_hypothesis_id": source_hypothesis_id,
                    "target_hypothesis_id": target_hypothesis_id,
                },
            )
            if portfolio_created:
                self.events.append_unlocked(
                    program_id,
                    "portfolio_created",
                    payload={
                        "portfolio_id": portfolio.get("portfolio_id"),
                        "portfolio_version": portfolio.get("portfolio_version"),
                        "objective_fingerprint": portfolio.get("objective_fingerprint"),
                    },
                )
            if bumped:
                self._emit_portfolio_updated_unlocked(program_id, portfolio)

            return _public_relationship(relationship)

    def list_relationships(self, program_id: str) -> dict[str, Any]:
        _require_program_id(program_id)
        with self.programs._lock:
            self.programs._read_program(program_id)
            items = self._list_relationships_unlocked(program_id)
        return {"program_id": program_id, "relationships": items}

    def get_portfolio(self, program_id: str) -> dict[str, Any]:
        _require_program_id(program_id)
        with self.programs._lock:
            self.programs._read_program(program_id)
            portfolio = self._read_portfolio_unlocked(program_id)
            return _public_portfolio(portfolio)

    def ensure_portfolio(
        self,
        program_id: str,
        *,
        created_by: str = "operator.local",
    ) -> dict[str, Any]:
        """Create portfolio if missing; return existing without refreshing objective."""
        _require_program_id(program_id)
        actor = _require_actor(created_by)
        with self.programs._lock:
            self.programs._read_program(program_id)
            existing = self._read_portfolio_unlocked(program_id, missing_ok=True)
            if existing is not None:
                return _public_portfolio(existing)
            portfolio, _ = self._ensure_portfolio_unlocked(
                program_id, actor, emit_created_event=True
            )
            return _public_portfolio(portfolio)


    def _program_dir(self, program_id: str) -> Path:
        path = self.root / program_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _hypothesis_path(self, program_id: str, hypothesis_id: str) -> Path:
        return self._program_dir(program_id) / f"{hypothesis_id}.json"

    def _version_path(self, program_id: str, version_id: str) -> Path:
        return self._program_dir(program_id) / "versions" / f"{version_id}.json"

    def _relationship_path(self, program_id: str, relationship_id: str) -> Path:
        return self._program_dir(program_id) / "relationships" / f"{relationship_id}.json"

    def _portfolio_path(self, program_id: str) -> Path:
        return self._program_dir(program_id) / "portfolio.json"

    def _portfolio_snapshot_path(self, program_id: str, version: int) -> Path:
        return self._program_dir(program_id) / "portfolio_versions" / f"{version}.json"

    def _read_hypothesis_unlocked(self, hypothesis_id: str) -> dict[str, Any]:
        _require_hypothesis_id(hypothesis_id)
        for path in self.root.glob(f"*/{hypothesis_id}.json"):
            return read_json_object(path, corrupt_code="corrupt_hypothesis")
        raise ProgramError(
            "unknown_hypothesis",
            "hypothesis was not found",
            fields=["hypothesis_id"],
        )

    def _write_hypothesis_unlocked(
        self, program_id: str, hypothesis_id: str, body: dict[str, Any]
    ) -> None:
        atomic_write_json(self._hypothesis_path(program_id, hypothesis_id), body)

    def _read_version_unlocked(self, program_id: str, version_id: str) -> dict[str, Any]:
        path = self._version_path(program_id, version_id)
        if not path.is_file():
            raise ProgramError(
                "unknown_hypothesis_version",
                "hypothesis version was not found",
                fields=["version_id"],
            )
        return read_json_object(path, corrupt_code="corrupt_hypothesis_version")

    def _write_version_unlocked(
        self, program_id: str, version_id: str, body: dict[str, Any]
    ) -> None:
        atomic_write_json(self._version_path(program_id, version_id), body)

    def _write_relationship_unlocked(
        self, program_id: str, relationship_id: str, body: dict[str, Any]
    ) -> None:
        atomic_write_json(self._relationship_path(program_id, relationship_id), body)

    def _read_portfolio_unlocked(
        self, program_id: str, *, missing_ok: bool = False
    ) -> dict[str, Any] | None:
        path = self._portfolio_path(program_id)
        if not path.is_file():
            if missing_ok:
                return None
            raise ProgramError(
                "unknown_portfolio",
                "portfolio was not found for this program",
                fields=["program_id"],
            )
        head = read_json_object(path, corrupt_code="corrupt_portfolio")
        self._assert_portfolio_head_integrity_unlocked(program_id, head)
        return head

    def _write_portfolio_unlocked(
        self, program_id: str, body: dict[str, Any]
    ) -> None:
        atomic_write_json(self._portfolio_path(program_id), body)

    def _write_portfolio_snapshot_unlocked(
        self, program_id: str, version: int, body: dict[str, Any]
    ) -> None:
        """Write snapshot for ``version`` without overwriting existing content.

        If ``portfolio_versions/{version}.json`` already exists:
        - reuse when semantically identical to ``body``;
        - raise ``portfolio_snapshot_conflict`` when materially different.
        """
        path = self._portfolio_snapshot_path(program_id, version)
        if path.is_file():
            existing = read_json_object(path, corrupt_code="corrupt_portfolio")
            if not _portfolio_semantically_equal(existing, body):
                raise ProgramError(
                    "portfolio_snapshot_conflict",
                    "an unreferenced portfolio snapshot exists with different content",
                    fields=["portfolio_version"],
                )
            return
        atomic_write_json(path, body)

    def _publish_portfolio_version_unlocked(
        self, program_id: str, body: dict[str, Any]
    ) -> None:
        """Snapshot-before-head publication for a committed portfolio version.

        Guarantees: a published ``portfolio.json`` never references a missing
        snapshot. Individual JSON writes remain single-file atomic only.
        """
        version = int(body.get("portfolio_version") or 0)
        if version < 1:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio_version must be a positive integer",
                fields=["portfolio_version"],
            )
        self._write_portfolio_snapshot_unlocked(program_id, version, dict(body))
        self._write_portfolio_unlocked(program_id, body)

    def _assert_portfolio_head_integrity_unlocked(
        self, program_id: str, head: dict[str, Any]
    ) -> None:
        """Fail closed when the published head and its immutable snapshot disagree."""
        if head.get("kind") != PORTFOLIO_KIND:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio kind is invalid",
                fields=["kind"],
            )
        if head.get("schema_version") != SCHEMA_VERSION:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio schema_version is invalid",
                fields=["schema_version"],
            )
        portfolio_id = head.get("portfolio_id")
        if not isinstance(portfolio_id, str) or _HPORT.fullmatch(portfolio_id) is None:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio_id is invalid",
                fields=["portfolio_id"],
            )
        if head.get("program_id") != program_id:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio program_id does not match",
                fields=["program_id"],
            )
        version_raw = head.get("portfolio_version")
        if not isinstance(version_raw, int) or isinstance(version_raw, bool) or version_raw < 1:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio_version must be a positive integer",
                fields=["portfolio_version"],
            )
        snap_path = self._portfolio_snapshot_path(program_id, version_raw)
        if not snap_path.is_file():
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot for the published head is missing",
                fields=["portfolio_version"],
            )
        try:
            snapshot = read_json_object(snap_path, corrupt_code="corrupt_portfolio")
        except ProgramError:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot for the published head is unreadable",
                fields=["portfolio_version"],
            ) from None
        if snapshot.get("kind") != PORTFOLIO_KIND:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot kind is invalid",
                fields=["kind"],
            )
        if snapshot.get("schema_version") != SCHEMA_VERSION:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot schema_version is invalid",
                fields=["schema_version"],
            )
        if snapshot.get("portfolio_id") != portfolio_id:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot portfolio_id does not match the head",
                fields=["portfolio_id"],
            )
        if snapshot.get("program_id") != program_id:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot program_id does not match the head",
                fields=["program_id"],
            )
        if snapshot.get("portfolio_version") != version_raw:
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot version does not match the head",
                fields=["portfolio_version"],
            )
        if snapshot.get("objective_snapshot") != head.get("objective_snapshot"):
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot objective_snapshot does not match the head",
                fields=["objective_snapshot"],
            )
        if snapshot.get("objective_fingerprint") != head.get("objective_fingerprint"):
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot objective_fingerprint does not match the head",
                fields=["objective_fingerprint"],
            )
        if list(snapshot.get("hypothesis_ids") or []) != list(
            head.get("hypothesis_ids") or []
        ):
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot hypothesis membership does not match the head",
                fields=["hypothesis_ids"],
            )
        if list(snapshot.get("relationship_ids") or []) != list(
            head.get("relationship_ids") or []
        ):
            raise ProgramError(
                "corrupt_portfolio",
                "portfolio snapshot relationship membership does not match the head",
                fields=["relationship_ids"],
            )

    def _ensure_portfolio_unlocked(
        self,
        program_id: str,
        actor: str,
        *,
        emit_created_event: bool,
    ) -> tuple[dict[str, Any], bool]:
        existing = self._read_portfolio_unlocked(program_id, missing_ok=True)
        if existing is not None:
            return existing, False
        program = self.programs._read_program(program_id)
        objective = str(program.get("objective") or "").strip()
        fingerprint = objective_fingerprint(objective)
        now = _now()
        portfolio_id = f"hport-{uuid.uuid4().hex[:16]}"
        portfolio = {
            "kind": PORTFOLIO_KIND,
            "schema_version": SCHEMA_VERSION,
            "portfolio_id": portfolio_id,
            "program_id": program_id,
            "objective_snapshot": objective,
            "objective_fingerprint": fingerprint,
            "portfolio_version": 1,
            "hypothesis_ids": [],
            "relationship_ids": [],
            "created_at": now,
            "updated_at": now,
            "created_by": actor,
            "metadata": {},
        }
        # Snapshot before head: never publish a head without its immutable snapshot.
        self._publish_portfolio_version_unlocked(program_id, portfolio)
        if emit_created_event:
            self.events.append_unlocked(
                program_id,
                "portfolio_created",
                payload={
                    "portfolio_id": portfolio_id,
                    "portfolio_version": 1,
                    "objective_fingerprint": fingerprint,
                },
            )
        return portfolio, True

    def _bump_portfolio_unlocked(
        self, program_id: str, portfolio: dict[str, Any], actor: str
    ) -> bool:
        next_ver = int(portfolio.get("portfolio_version") or 0) + 1
        now = _now()
        snapshot_body = dict(portfolio)
        snapshot_body["portfolio_version"] = next_ver
        snapshot_body["updated_at"] = now
        snapshot_body["hypothesis_ids"] = sorted(
            snapshot_body.get("hypothesis_ids") or []
        )
        snapshot_body["relationship_ids"] = sorted(
            snapshot_body.get("relationship_ids") or []
        )
        # Snapshot before head. On failure the previous published head remains.
        self._publish_portfolio_version_unlocked(program_id, snapshot_body)
        portfolio.clear()
        portfolio.update(snapshot_body)
        return True

    def _portfolio_add_hypothesis_unlocked(
        self,
        program_id: str,
        portfolio: dict[str, Any],
        hypothesis_id: str,
        actor: str,
    ) -> bool:
        ids = list(portfolio.get("hypothesis_ids") or [])
        if hypothesis_id in ids:
            return False
        ids.append(hypothesis_id)
        portfolio["hypothesis_ids"] = sorted(ids)
        return self._bump_portfolio_unlocked(program_id, portfolio, actor)

    def _portfolio_add_relationship_unlocked(
        self,
        program_id: str,
        portfolio: dict[str, Any],
        relationship_id: str,
        actor: str,
    ) -> bool:
        ids = list(portfolio.get("relationship_ids") or [])
        if relationship_id in ids:
            return False
        ids.append(relationship_id)
        portfolio["relationship_ids"] = sorted(ids)
        return self._bump_portfolio_unlocked(program_id, portfolio, actor)

    def _portfolio_member_head_changed_unlocked(
        self,
        program_id: str,
        portfolio: dict[str, Any],
        hypothesis_id: str,
        actor: str,
    ) -> bool:
        ids = portfolio.get("hypothesis_ids") or []
        if hypothesis_id not in ids:
            return False
        return self._bump_portfolio_unlocked(program_id, portfolio, actor)

    def _portfolio_material_status_unlocked(
        self, program_id: str, portfolio: dict[str, Any], actor: str
    ) -> bool:
        return self._bump_portfolio_unlocked(program_id, portfolio, actor)

    def _emit_portfolio_updated_unlocked(
        self,
        program_id: str,
        portfolio: dict[str, Any],
        *,
        event_id: str | None = None,
    ) -> None:
        payload = {
            "portfolio_id": portfolio.get("portfolio_id"),
            "portfolio_version": portfolio.get("portfolio_version"),
        }
        if event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "portfolio_updated",
                event_id=event_id,
                payload=payload,
            )
        else:
            self.events.append_unlocked(
                program_id,
                "portfolio_updated",
                payload=payload,
            )

    def persist_generated_hypothesis_unlocked(
        self,
        program_id: str,
        *,
        hypothesis_id: str,
        version_id: str,
        fields: dict[str, Any],
        created_by: str = "operator.local",
        metadata: dict[str, Any] | None = None,
        proposed_event_id: str | None = None,
        portfolio_created_event_id: str | None = None,
        portfolio_updated_event_id: str | None = None,
    ) -> dict[str, Any]:
        """Idempotent generation-aware create: reuse matching IDs, ensure membership.

        Caller must hold ``ProgramStore._lock``. Does not acquire the lock.
        """
        _require_program_id(program_id)
        _require_hypothesis_id(hypothesis_id)
        if _HVER.fullmatch(version_id) is None:
            raise ProgramError(
                "invalid_hypothesis_version_id",
                "version id is invalid",
                fields=["version_id"],
            )
        normalised = _normalise_version_fields(
            statement=str(fields.get("statement") or ""),
            rationale=str(fields.get("rationale") or ""),
            assumptions=fields.get("assumptions"),
            success_criteria=fields.get("success_criteria"),
            failure_criteria=fields.get("failure_criteria"),
            expected_information_gain_band=fields.get("expected_information_gain_band"),
            information_gain_rationale=fields.get("information_gain_rationale"),
            uncertainty_notes=fields.get("uncertainty_notes"),
            resource_estimate=fields.get("resource_estimate"),
        )
        actor = _require_actor(created_by)
        meta = _normalise_metadata(metadata)
        content_hash = hypothesis_content_hash(normalised)
        now = _now()

        existing_hyp = self._try_read_hypothesis_in_program_unlocked(
            program_id, hypothesis_id
        )
        version_path = self._version_path(program_id, version_id)
        if existing_hyp is not None:
            if existing_hyp.get("program_id") != program_id:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "hypothesis id belongs to a different program",
                    fields=["hypothesis_id"],
                )
            if existing_hyp.get("head_version_id") != version_id:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "existing hypothesis head does not match prepared version id",
                    fields=["hypothesis_id", "version_id"],
                )
            existing_ver = self._read_version_unlocked(program_id, version_id)
            if existing_ver.get("content_hash") != content_hash:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "existing hypothesis content conflicts with prepared batch",
                    fields=["hypothesis_id"],
                )
            hypothesis = existing_hyp
            version = existing_ver
        else:
            if version_path.is_file():
                orphan = self._read_version_unlocked(program_id, version_id)
                if orphan.get("content_hash") != content_hash:
                    raise ProgramError(
                        "hypothesis_persistence_conflict",
                        "orphan version conflicts with prepared batch",
                        fields=["version_id"],
                    )
                if orphan.get("hypothesis_id") != hypothesis_id:
                    raise ProgramError(
                        "hypothesis_persistence_conflict",
                        "orphan version hypothesis_id mismatch",
                        fields=["version_id"],
                    )
                version = orphan
            else:
                version = _version_doc(
                    version_id=version_id,
                    hypothesis_id=hypothesis_id,
                    program_id=program_id,
                    revision=1,
                    fields=normalised,
                    content_hash=content_hash,
                    created_at=now,
                    created_by=actor,
                    revision_of=None,
                    successor_of=None,
                    split_from=None,
                )
                self._write_version_unlocked(program_id, version_id, version)
            hypothesis = {
                "kind": HYPOTHESIS_KIND,
                "schema_version": SCHEMA_VERSION,
                "hypothesis_id": hypothesis_id,
                "program_id": program_id,
                "status": "proposed",
                "head_version_id": version_id,
                "created_at": now,
                "updated_at": now,
                "created_by": actor,
                "metadata": meta,
            }
            self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)

        portfolio, portfolio_created = self._ensure_portfolio_unlocked(
            program_id, actor, emit_created_event=False
        )
        if portfolio_created and portfolio_created_event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "portfolio_created",
                event_id=portfolio_created_event_id,
                payload={
                    "portfolio_id": portfolio.get("portfolio_id"),
                    "portfolio_version": portfolio.get("portfolio_version"),
                    "objective_fingerprint": portfolio.get("objective_fingerprint"),
                },
            )
        elif portfolio_created:
            self.events.append_unlocked(
                program_id,
                "portfolio_created",
                payload={
                    "portfolio_id": portfolio.get("portfolio_id"),
                    "portfolio_version": portfolio.get("portfolio_version"),
                    "objective_fingerprint": portfolio.get("objective_fingerprint"),
                },
            )

        bumped = self._portfolio_add_hypothesis_unlocked(
            program_id, portfolio, hypothesis_id, actor
        )
        # Membership may already exist from a prior partial attempt.
        if not bumped:
            ids = list(portfolio.get("hypothesis_ids") or [])
            if hypothesis_id not in ids:
                # Should not happen: add helper returned False only when already present.
                raise ProgramError(
                    "corrupt_portfolio",
                    "portfolio membership unexpectedly missing after ensure",
                    fields=["hypothesis_id"],
                )

        if proposed_event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "hypothesis_proposed",
                event_id=proposed_event_id,
                payload={
                    "hypothesis_id": hypothesis_id,
                    "version_id": version_id,
                    "status": "proposed",
                    "revision": 1,
                },
            )
        else:
            self.events.append_unlocked(
                program_id,
                "hypothesis_proposed",
                payload={
                    "hypothesis_id": hypothesis_id,
                    "version_id": version_id,
                    "status": "proposed",
                    "revision": 1,
                },
            )

        if bumped:
            self._emit_portfolio_updated_unlocked(
                program_id,
                portfolio,
                event_id=portfolio_updated_event_id,
            )

        return {
            "hypothesis": _public_hypothesis(hypothesis, head_version=version),
            "portfolio": dict(portfolio),
            "membership_added": bumped,
            "portfolio_created": portfolio_created,
        }

    def _try_read_hypothesis_in_program_unlocked(
        self, program_id: str, hypothesis_id: str
    ) -> dict[str, Any] | None:
        path = self._hypothesis_path(program_id, hypothesis_id)
        if not path.is_file():
            return None
        return read_json_object(path, corrupt_code="corrupt_hypothesis")

    def create_merge_successor_unlocked(
        self,
        program_id: str,
        *,
        hypothesis_id: str,
        version_id: str,
        fields: dict[str, Any],
        successor_of: list[str],
        created_by: str = "operator.local",
        metadata: dict[str, Any] | None = None,
        proposed_event_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or verify a merge successor hypothesis (revision 1, ``successor_of``).

        Does **not** bump portfolio membership — caller publishes membership.
        Caller holds ``ProgramStore._lock``.
        """
        _require_program_id(program_id)
        _require_hypothesis_id(hypothesis_id)
        if _HVER.fullmatch(version_id) is None:
            raise ProgramError(
                "invalid_hypothesis_version_id",
                "version id is invalid",
                fields=["version_id"],
            )
        if not successor_of or len(successor_of) < 2:
            raise ProgramError(
                "invalid_merge_successor",
                "merge successor_of requires at least two source hypotheses",
                fields=["successor_of"],
            )
        for sid in successor_of:
            _require_hypothesis_id(sid)
        normalised = _normalise_version_fields(
            statement=str(fields.get("statement") or ""),
            rationale=str(fields.get("rationale") or ""),
            assumptions=fields.get("assumptions"),
            success_criteria=fields.get("success_criteria"),
            failure_criteria=fields.get("failure_criteria"),
            expected_information_gain_band=fields.get("expected_information_gain_band"),
            information_gain_rationale=fields.get("information_gain_rationale"),
            uncertainty_notes=fields.get("uncertainty_notes"),
            resource_estimate=fields.get("resource_estimate"),
        )
        if not normalised["success_criteria"] or not normalised["failure_criteria"]:
            raise ProgramError(
                "invalid_merge_successor",
                "merge successor requires success and failure criteria",
                fields=["success_criteria", "failure_criteria"],
            )
        actor = _require_actor(created_by)
        meta = _normalise_metadata(metadata)
        content_hash = hypothesis_content_hash(normalised)
        now = _now()
        sources = sorted(set(successor_of))

        existing = self._try_read_hypothesis_in_program_unlocked(program_id, hypothesis_id)
        if existing is not None:
            if existing.get("head_version_id") != version_id:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "merge successor head version mismatch",
                    fields=["hypothesis_id"],
                )
            ver = self._read_version_unlocked(program_id, version_id)
            if ver.get("content_hash") != content_hash:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "merge successor content conflicts with prepared application",
                    fields=["hypothesis_id"],
                )
            if sorted(ver.get("successor_of") or []) != sources:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "merge successor_of mismatch",
                    fields=["successor_of"],
                )
            return _public_hypothesis(existing, head_version=ver)

        version = _version_doc(
            version_id=version_id,
            hypothesis_id=hypothesis_id,
            program_id=program_id,
            revision=1,
            fields=normalised,
            content_hash=content_hash,
            created_at=now,
            created_by=actor,
            revision_of=None,
            successor_of=sources,
            split_from=None,
        )
        hypothesis = {
            "kind": HYPOTHESIS_KIND,
            "schema_version": SCHEMA_VERSION,
            "hypothesis_id": hypothesis_id,
            "program_id": program_id,
            "status": "proposed",
            "head_version_id": version_id,
            "created_at": now,
            "updated_at": now,
            "created_by": actor,
            "metadata": meta,
        }
        self._write_version_unlocked(program_id, version_id, version)
        self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)
        if proposed_event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "hypothesis_proposed",
                event_id=proposed_event_id,
                payload={
                    "hypothesis_id": hypothesis_id,
                    "version_id": version_id,
                    "status": "proposed",
                    "revision": 1,
                    "successor_of": sources,
                },
            )
        return _public_hypothesis(hypothesis, head_version=version)

    def create_split_child_unlocked(
        self,
        program_id: str,
        *,
        hypothesis_id: str,
        version_id: str,
        fields: dict[str, Any],
        split_from: str,
        created_by: str = "operator.local",
        metadata: dict[str, Any] | None = None,
        proposed_event_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or verify a split child hypothesis. Caller holds lock; no portfolio bump."""
        _require_program_id(program_id)
        _require_hypothesis_id(hypothesis_id)
        _require_hypothesis_id(split_from)
        if _HVER.fullmatch(version_id) is None:
            raise ProgramError(
                "invalid_hypothesis_version_id",
                "version id is invalid",
                fields=["version_id"],
            )
        normalised = _normalise_version_fields(
            statement=str(fields.get("statement") or ""),
            rationale=str(fields.get("rationale") or ""),
            assumptions=fields.get("assumptions"),
            success_criteria=fields.get("success_criteria"),
            failure_criteria=fields.get("failure_criteria"),
            expected_information_gain_band=fields.get("expected_information_gain_band"),
            information_gain_rationale=fields.get("information_gain_rationale"),
            uncertainty_notes=fields.get("uncertainty_notes"),
            resource_estimate=fields.get("resource_estimate"),
        )
        if not normalised["success_criteria"] or not normalised["failure_criteria"]:
            raise ProgramError(
                "invalid_split_children",
                "split child requires success and failure criteria",
                fields=["success_criteria", "failure_criteria"],
            )
        actor = _require_actor(created_by)
        meta = _normalise_metadata(metadata)
        content_hash = hypothesis_content_hash(normalised)
        now = _now()

        existing = self._try_read_hypothesis_in_program_unlocked(program_id, hypothesis_id)
        if existing is not None:
            ver = self._read_version_unlocked(program_id, str(existing["head_version_id"]))
            if existing.get("head_version_id") != version_id:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "split child head version mismatch",
                    fields=["hypothesis_id"],
                )
            if ver.get("content_hash") != content_hash or ver.get("split_from") != split_from:
                raise ProgramError(
                    "hypothesis_persistence_conflict",
                    "split child content conflicts with prepared application",
                    fields=["hypothesis_id"],
                )
            return _public_hypothesis(existing, head_version=ver)

        version = _version_doc(
            version_id=version_id,
            hypothesis_id=hypothesis_id,
            program_id=program_id,
            revision=1,
            fields=normalised,
            content_hash=content_hash,
            created_at=now,
            created_by=actor,
            revision_of=None,
            successor_of=None,
            split_from=split_from,
        )
        hypothesis = {
            "kind": HYPOTHESIS_KIND,
            "schema_version": SCHEMA_VERSION,
            "hypothesis_id": hypothesis_id,
            "program_id": program_id,
            "status": "proposed",
            "head_version_id": version_id,
            "created_at": now,
            "updated_at": now,
            "created_by": actor,
            "metadata": meta,
        }
        self._write_version_unlocked(program_id, version_id, version)
        self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)
        if proposed_event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "hypothesis_proposed",
                event_id=proposed_event_id,
                payload={
                    "hypothesis_id": hypothesis_id,
                    "version_id": version_id,
                    "status": "proposed",
                    "revision": 1,
                    "split_from": split_from,
                },
            )
        return _public_hypothesis(hypothesis, head_version=version)

    def supersede_with_successors_unlocked(
        self,
        program_id: str,
        hypothesis_id: str,
        *,
        successor_hypothesis_ids: list[str],
        actor: str = "operator.local",
        event_id: str | None = None,
        bump_portfolio: bool = False,
    ) -> dict[str, Any]:
        """Transition a hypothesis to ``superseded`` after validating durable successors.

        Caller holds lock. Generic ``transition_status`` continues to refuse supersede.
        """
        _require_hypothesis_id(hypothesis_id)
        if not successor_hypothesis_ids:
            raise ProgramError(
                "successor_required",
                "superseded requires at least one durable successor hypothesis",
                fields=["successor_hypothesis_ids"],
            )
        for sid in successor_hypothesis_ids:
            _require_hypothesis_id(sid)
            succ = self._try_read_hypothesis_in_program_unlocked(program_id, sid)
            if succ is None:
                raise ProgramError(
                    "successor_required",
                    "successor hypothesis is missing",
                    fields=["successor_hypothesis_ids"],
                )
            if succ.get("program_id") != program_id:
                raise ProgramError(
                    "program_mismatch",
                    "successor belongs to a different program",
                    fields=["successor_hypothesis_ids"],
                )

        hypothesis = self._read_hypothesis_unlocked(hypothesis_id)
        if hypothesis.get("program_id") != program_id:
            raise ProgramError(
                "program_mismatch",
                "hypothesis program mismatch",
                fields=["hypothesis_id"],
            )
        current = str(hypothesis.get("status") or "proposed")
        if current == "superseded":
            head = self._read_version_unlocked(
                program_id, str(hypothesis["head_version_id"])
            )
            return _public_hypothesis(hypothesis, head_version=head)
        allowed = _LEGAL_TRANSITIONS.get(current, frozenset())
        if "superseded" not in allowed:
            raise ProgramError(
                "invalid_hypothesis_status",
                f"cannot transition from {current} to superseded",
                fields=["status", "hypothesis_id"],
            )
        hypothesis["status"] = "superseded"
        hypothesis["updated_at"] = _now()
        hypothesis["metadata"] = dict(hypothesis.get("metadata") or {})
        hypothesis["metadata"]["superseded_by"] = sorted(set(successor_hypothesis_ids))
        self._write_hypothesis_unlocked(program_id, hypothesis_id, hypothesis)

        if event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "hypothesis_superseded",
                event_id=event_id,
                payload={
                    "hypothesis_id": hypothesis_id,
                    "status": "superseded",
                    "prev_status": current,
                    "successor_hypothesis_ids": sorted(set(successor_hypothesis_ids)),
                },
            )
        else:
            self.events.append_unlocked(
                program_id,
                "hypothesis_superseded",
                payload={
                    "hypothesis_id": hypothesis_id,
                    "status": "superseded",
                    "prev_status": current,
                    "successor_hypothesis_ids": sorted(set(successor_hypothesis_ids)),
                },
            )

        if bump_portfolio:
            portfolio = self._read_portfolio_unlocked(program_id, missing_ok=True)
            if portfolio is not None:
                self._portfolio_material_status_unlocked(program_id, portfolio, actor)

        head = self._read_version_unlocked(program_id, str(hypothesis["head_version_id"]))
        return _public_hypothesis(hypothesis, head_version=head)

    def ensure_membership_unlocked(
        self,
        program_id: str,
        hypothesis_ids: list[str],
        *,
        actor: str,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Ensure hypothesis IDs are portfolio members; one bump if any missing."""
        portfolio, _ = self._ensure_portfolio_unlocked(
            program_id, actor, emit_created_event=False
        )
        ids = list(portfolio.get("hypothesis_ids") or [])
        changed = False
        for hid in hypothesis_ids:
            _require_hypothesis_id(hid)
            if hid not in ids:
                ids.append(hid)
                changed = True
        if not changed:
            return portfolio
        portfolio["hypothesis_ids"] = sorted(ids)
        self._bump_portfolio_unlocked(program_id, portfolio, actor)
        self._emit_portfolio_updated_unlocked(
            program_id, portfolio, event_id=event_id
        )
        return portfolio

    def record_relationship_unlocked(
        self,
        program_id: str,
        *,
        relation_kind: str,
        source_hypothesis_id: str,
        target_hypothesis_id: str,
        rationale: str,
        source_version_id: str | None = None,
        target_version_id: str | None = None,
        created_by: str = "operator.local",
        provenance: dict[str, Any] | None = None,
        relationship_id: str | None = None,
        event_id: str | None = None,
        ensure_membership: bool = True,
        bump_portfolio: bool = True,
    ) -> dict[str, Any]:
        """Unlocked relationship create/reuse. Caller holds lock."""
        if relation_kind not in RELATION_KINDS:
            raise ProgramError(
                "hypothesis_relationship_invalid",
                "relation_kind is not recognised",
                fields=["relation_kind"],
            )
        _require_hypothesis_id(source_hypothesis_id)
        _require_hypothesis_id(target_hypothesis_id)
        if source_hypothesis_id == target_hypothesis_id:
            raise ProgramError(
                "hypothesis_relationship_invalid",
                "source and target must differ",
                fields=["source_hypothesis_id", "target_hypothesis_id"],
            )
        rationale_clean = _require_text(
            rationale, "rationale", max_len=_RELATION_RATIONALE_MAX
        )
        actor = _require_actor(created_by)
        prov = _normalise_provenance(provenance, actor)

        existing = self._find_matching_relationship_unlocked(
            program_id,
            relation_kind=relation_kind,
            source_hypothesis_id=source_hypothesis_id,
            target_hypothesis_id=target_hypothesis_id,
            source_version_id=source_version_id,
            target_version_id=target_version_id,
        )
        if existing is not None:
            if not _relationship_semantic_equal(
                existing,
                rationale=rationale_clean,
                source_version_id=source_version_id,
                target_version_id=target_version_id,
                provenance=prov,
            ):
                raise ProgramError(
                    "relationship_exists",
                    "an active relationship with different content already exists",
                    fields=["relation_kind", "source_hypothesis_id", "target_hypothesis_id"],
                )
            rel = existing
        else:
            relation_id = relationship_id or f"hrel-{uuid.uuid4().hex[:16]}"
            if _HREL.fullmatch(relation_id) is None:
                raise ProgramError(
                    "invalid_request",
                    "relationship id is invalid",
                    fields=["relationship_id"],
                )
            directional = relation_kind in _DIRECTIONAL_RELATIONS
            now = _now()
            rel = {
                "kind": RELATIONSHIP_KIND,
                "schema_version": SCHEMA_VERSION,
                "relationship_id": relation_id,
                "program_id": program_id,
                "relation_kind": relation_kind,
                "source_hypothesis_id": source_hypothesis_id,
                "target_hypothesis_id": target_hypothesis_id,
                "source_version_id": source_version_id,
                "target_version_id": target_version_id,
                "directional": directional,
                "rationale": rationale_clean,
                "created_at": now,
                "created_by": actor,
                "provenance": prov,
                "active": True,
            }
            self._write_relationship_unlocked(program_id, relation_id, rel)

        if event_id is not None:
            self.events.append_with_event_id_unlocked(
                program_id,
                "hypothesis_relationship_recorded",
                event_id=event_id,
                payload={
                    "relationship_id": rel.get("relationship_id"),
                    "relation_kind": relation_kind,
                    "source_hypothesis_id": source_hypothesis_id,
                    "target_hypothesis_id": target_hypothesis_id,
                },
            )

        if bump_portfolio or ensure_membership:
            portfolio, _ = self._ensure_portfolio_unlocked(
                program_id, actor, emit_created_event=False
            )
            if bump_portfolio:
                self._portfolio_add_relationship_unlocked(
                    program_id, portfolio, str(rel["relationship_id"]), actor
                )
        return _public_relationship(rel)

    def _list_hypothesis_heads_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        program_dir = self._program_dir(program_id)
        out: list[dict[str, Any]] = []
        for path in sorted(program_dir.glob("hyp-*.json")):
            try:
                hypothesis = read_json_object(path, corrupt_code="corrupt_hypothesis")
            except ProgramError:
                continue
            if hypothesis.get("program_id") != program_id:
                continue
            head_id = hypothesis.get("head_version_id")
            head = None
            if isinstance(head_id, str):
                try:
                    head = self._read_version_unlocked(program_id, head_id)
                except ProgramError:
                    head = None
            out.append(_public_hypothesis(hypothesis, head_version=head))
        return out

    def _list_versions_for_hypothesis_unlocked(
        self, program_id: str, hypothesis_id: str
    ) -> list[dict[str, Any]]:
        versions_dir = self._program_dir(program_id) / "versions"
        if not versions_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for path in sorted(versions_dir.glob("hver-*.json")):
            try:
                ver = read_json_object(path, corrupt_code="corrupt_hypothesis_version")
            except ProgramError:
                continue
            if ver.get("hypothesis_id") == hypothesis_id:
                items.append(dict(ver))
        items.sort(key=lambda v: int(v.get("revision") or 0))
        return items

    def _list_relationships_unlocked(self, program_id: str) -> list[dict[str, Any]]:
        rel_dir = self._program_dir(program_id) / "relationships"
        if not rel_dir.is_dir():
            return []
        out: list[dict[str, Any]] = []
        for path in sorted(rel_dir.glob("hrel-*.json")):
            try:
                rel = read_json_object(path, corrupt_code="corrupt_hypothesis_relationship")
            except ProgramError:
                continue
            if rel.get("program_id") != program_id:
                continue
            if rel.get("active", True):
                out.append(_public_relationship(rel))
        return out

    def _find_matching_relationship_unlocked(
        self,
        program_id: str,
        *,
        relation_kind: str,
        source_hypothesis_id: str,
        target_hypothesis_id: str,
        source_version_id: str | None,
        target_version_id: str | None,
    ) -> dict[str, Any] | None:
        rel_dir = self._program_dir(program_id) / "relationships"
        if not rel_dir.is_dir():
            return None
        canon = _canonical_endpoints(
            relation_kind, source_hypothesis_id, target_hypothesis_id
        )
        for path in rel_dir.glob("hrel-*.json"):
            try:
                rel = read_json_object(path, corrupt_code="corrupt_hypothesis_relationship")
            except ProgramError:
                continue
            if not rel.get("active", True):
                continue
            if rel.get("relation_kind") != relation_kind:
                continue
            rel_canon = _canonical_endpoints(
                relation_kind,
                str(rel.get("source_hypothesis_id") or ""),
                str(rel.get("target_hypothesis_id") or ""),
            )
            if rel_canon != canon:
                continue
            if (rel.get("source_version_id") or None) != source_version_id:
                continue
            if (rel.get("target_version_id") or None) != target_version_id:
                continue
            return rel
        return None


def hypothesis_content_hash(fields: dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "statement": _normalise_whitespace(str(fields["statement"])),
            "rationale": _normalise_whitespace(str(fields["rationale"])),
            "assumptions": [_normalise_whitespace(str(x)) for x in fields["assumptions"]],
            "success_criteria": [
                _normalise_whitespace(str(x)) for x in fields["success_criteria"]
            ],
            "failure_criteria": [
                _normalise_whitespace(str(x)) for x in fields["failure_criteria"]
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def objective_fingerprint(objective: str) -> str:
    normalised = _normalise_whitespace(objective)
    canonical = json.dumps({"objective": normalised}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _portfolio_material_state(body: dict[str, Any]) -> dict[str, Any]:
    """Canonical portfolio fields used for snapshot equality (timestamps excluded)."""
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "portfolio_id": body.get("portfolio_id"),
        "program_id": body.get("program_id"),
        "objective_snapshot": body.get("objective_snapshot"),
        "objective_fingerprint": body.get("objective_fingerprint"),
        "portfolio_version": body.get("portfolio_version"),
        "hypothesis_ids": list(body.get("hypothesis_ids") or []),
        "relationship_ids": list(body.get("relationship_ids") or []),
        "created_by": body.get("created_by"),
        "metadata": dict(body.get("metadata") or {}),
    }


def _portfolio_semantically_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return _portfolio_material_state(left) == _portfolio_material_state(right)


def _canonical_endpoints(
    relation_kind: str, source_id: str, target_id: str
) -> tuple[str, str]:
    if relation_kind in _SYMMETRIC_RELATIONS:
        return (min(source_id, target_id), max(source_id, target_id))
    return (source_id, target_id)


def _relationship_semantic_equal(
    existing: dict[str, Any],
    *,
    rationale: str,
    source_version_id: str | None,
    target_version_id: str | None,
    provenance: dict[str, Any],
) -> bool:
    if existing.get("rationale") != rationale:
        return False
    if (existing.get("source_version_id") or None) != source_version_id:
        return False
    if (existing.get("target_version_id") or None) != target_version_id:
        return False
    return dict(existing.get("provenance") or {}) == provenance


def _version_doc(
    *,
    version_id: str,
    hypothesis_id: str,
    program_id: str,
    revision: int,
    fields: dict[str, Any],
    content_hash: str,
    created_at: str,
    created_by: str,
    revision_of: str | None,
    successor_of: list[str] | None,
    split_from: str | None,
) -> dict[str, Any]:
    return {
        "kind": HYPOTHESIS_VERSION_KIND,
        "schema_version": SCHEMA_VERSION,
        "version_id": version_id,
        "hypothesis_id": hypothesis_id,
        "program_id": program_id,
        "revision": revision,
        "statement": fields["statement"],
        "rationale": fields["rationale"],
        "assumptions": fields["assumptions"],
        "success_criteria": fields["success_criteria"],
        "failure_criteria": fields["failure_criteria"],
        "expected_information_gain_band": fields.get("expected_information_gain_band"),
        "information_gain_rationale": fields.get("information_gain_rationale"),
        "uncertainty_notes": fields.get("uncertainty_notes"),
        "resource_estimate": fields.get("resource_estimate"),
        "created_at": created_at,
        "created_by": created_by,
        "content_hash": content_hash,
        "revision_of": revision_of,
        "successor_of": successor_of,
        "split_from": split_from,
    }


def _public_hypothesis(
    body: dict[str, Any], *, head_version: dict[str, Any] | None
) -> dict[str, Any]:
    out = {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "hypothesis_id": body.get("hypothesis_id"),
        "program_id": body.get("program_id"),
        "status": body.get("status"),
        "head_version_id": body.get("head_version_id"),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "created_by": body.get("created_by"),
        "metadata": dict(body.get("metadata") or {}),
    }
    if head_version is not None:
        out["head_version"] = dict(head_version)
    return out


def _public_relationship(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "relationship_id": body.get("relationship_id"),
        "program_id": body.get("program_id"),
        "relation_kind": body.get("relation_kind"),
        "source_hypothesis_id": body.get("source_hypothesis_id"),
        "target_hypothesis_id": body.get("target_hypothesis_id"),
        "source_version_id": body.get("source_version_id"),
        "target_version_id": body.get("target_version_id"),
        "directional": body.get("directional"),
        "rationale": body.get("rationale"),
        "created_at": body.get("created_at"),
        "created_by": body.get("created_by"),
        "provenance": dict(body.get("provenance") or {}),
        "active": body.get("active", True),
    }


def _public_portfolio(body: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": body.get("kind"),
        "schema_version": body.get("schema_version"),
        "portfolio_id": body.get("portfolio_id"),
        "program_id": body.get("program_id"),
        "objective_snapshot": body.get("objective_snapshot"),
        "objective_fingerprint": body.get("objective_fingerprint"),
        "portfolio_version": body.get("portfolio_version"),
        "hypothesis_ids": list(body.get("hypothesis_ids") or []),
        "relationship_ids": list(body.get("relationship_ids") or []),
        "created_at": body.get("created_at"),
        "updated_at": body.get("updated_at"),
        "created_by": body.get("created_by"),
        "metadata": dict(body.get("metadata") or {}),
    }


def _normalise_version_fields(
    *,
    statement: str,
    rationale: str,
    assumptions: list[str] | None,
    success_criteria: list[str] | None,
    failure_criteria: list[str] | None,
    expected_information_gain_band: str | None,
    information_gain_rationale: str | None,
    uncertainty_notes: str | None,
    resource_estimate: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "statement": _require_text(statement, "statement", max_len=_STATEMENT_MAX),
        "rationale": _require_text(rationale, "rationale", max_len=_RATIONALE_MAX),
        "assumptions": _normalise_string_list(assumptions, "assumptions"),
        "success_criteria": _normalise_string_list(
            success_criteria, "success_criteria"
        ),
        "failure_criteria": _normalise_string_list(
            failure_criteria, "failure_criteria"
        ),
        "expected_information_gain_band": _normalise_gain_band(
            expected_information_gain_band
        ),
        "information_gain_rationale": _optional_text(
            information_gain_rationale,
            "information_gain_rationale",
            max_len=_RATIONALE_MAX,
        ),
        "uncertainty_notes": _optional_text(
            uncertainty_notes, "uncertainty_notes", max_len=_RATIONALE_MAX
        ),
        "resource_estimate": _normalise_resource_estimate(resource_estimate),
    }


def _normalise_gain_band(value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProgramError(
            "invalid_request",
            "expected_information_gain_band must be a string",
            fields=["expected_information_gain_band"],
        )
    clean = value.strip().lower()
    if clean not in _GAIN_BANDS:
        raise ProgramError(
            "invalid_request",
            "expected_information_gain_band is invalid",
            fields=["expected_information_gain_band"],
        )
    return clean


def _normalise_resource_estimate(raw: object) -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request",
            "resource_estimate must be an object",
            fields=["resource_estimate"],
        )
    try:
        json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise ProgramError(
            "invalid_request",
            "resource_estimate must be JSON-serialisable",
            fields=["resource_estimate"],
        ) from exc
    return dict(raw)


def _normalise_provenance(
    raw: object, actor: str
) -> dict[str, Any]:
    if raw is None:
        return {"actor_kind": "operator", "actor_id": actor}
    if not isinstance(raw, dict):
        raise ProgramError(
            "invalid_request", "provenance must be an object", fields=["provenance"]
        )
    kind = raw.get("actor_kind", "operator")
    if kind not in {"operator", "seat", "architect", "system", "llm_suggest"}:
        raise ProgramError(
            "invalid_request", "provenance.actor_kind is invalid", fields=["provenance"]
        )
    actor_id = _require_text(
        str(raw.get("actor_id", actor)), "provenance.actor_id", max_len=_ACTOR_ID_MAX
    )
    out: dict[str, Any] = {"actor_kind": kind, "actor_id": actor_id}
    for key in ("model", "provider", "decision_id"):
        if key in raw and raw[key] is not None:
            out[key] = str(raw[key])
    return out


def _normalise_metadata(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ProgramError("invalid_request", "metadata must be an object", fields=["metadata"])
    for key in raw:
        key_l = str(key).casefold()
        if any(fragment in key_l for fragment in _SECRET_KEY_FRAGMENTS):
            raise ProgramError(
                "secrets_forbidden",
                "metadata must not contain secret key names",
                fields=["metadata"],
            )
    try:
        encoded = json.dumps(raw)
    except (TypeError, ValueError) as exc:
        raise ProgramError(
            "invalid_request", "metadata must be JSON-serialisable", fields=["metadata"]
        ) from exc
    if len(encoded) > 16_384:
        raise ProgramError("invalid_request", "metadata is too large", fields=["metadata"])
    return dict(raw)


def _require_program_id(program_id: str) -> None:
    if _PROGRAM.fullmatch(program_id) is None:
        raise ProgramError("invalid_program_id", "program id is invalid", fields=["program_id"])


def _require_hypothesis_id(hypothesis_id: str) -> None:
    if _HYP.fullmatch(hypothesis_id) is None:
        raise ProgramError(
            "invalid_hypothesis_id",
            "hypothesis id is invalid",
            fields=["hypothesis_id"],
        )


def _require_actor(actor: str) -> str:
    return _require_text(actor, "created_by", max_len=_ACTOR_ID_MAX)


def _require_text(value: object, field: str, *, max_len: int) -> str:
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    clean = value.strip()
    if not clean:
        raise ProgramError("invalid_request", f"{field} is required", fields=[field])
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _optional_text(value: object, field: str, *, max_len: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ProgramError("invalid_request", f"{field} must be a string", fields=[field])
    clean = value.strip()
    if not clean:
        return None
    if len(clean) > max_len:
        raise ProgramError("invalid_request", f"{field} is too long", fields=[field])
    return clean


def _normalise_string_list(raw: object, field: str) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ProgramError("invalid_request", f"{field} must be a list", fields=[field])
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ProgramError(
                "invalid_request", f"{field} entries must be non-empty strings", fields=[field]
            )
        clean = item.strip()
        if len(clean) > _FIELD_LIST_ITEM_MAX:
            raise ProgramError("invalid_request", f"{field} entry is too long", fields=[field])
        out.append(clean)
    return out


def _normalise_whitespace(text: str) -> str:
    return " ".join(text.split())


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


__all__ = [
    "HypothesisStore",
    "HYPOTHESIS_STATUSES",
    "RELATION_KINDS",
    "hypothesis_content_hash",
    "objective_fingerprint",
]