"""VerificationTask helpers — F1 Task with metadata.purpose=verification (F4-3A)."""

from __future__ import annotations

import re
import uuid
from typing import Any

from programs.attempts import AttemptStore
from programs.claims import ClaimStore
from programs.store import ProgramError, ProgramStore

_CLAIM = re.compile(r"^claim-[a-z0-9]{8,32}\Z")
_CVER = re.compile(r"^cver-[a-z0-9]{8,32}\Z")
_VREQ = re.compile(r"^vreq-[a-z0-9]{8,32}\Z")
_TASK = re.compile(r"^task-[a-z0-9]{8,32}\Z")
_ATT = re.compile(r"^att-[a-z0-9]{8,32}\Z")
_VDEC = re.compile(r"^vdec-[a-z0-9]{8,32}\Z")

VERIFICATION_PURPOSE = "verification"

VERIFICATION_MODES = frozenset(
    {
        "support_check",
        "refute_check",
        "reproduce",
        "citation_check",
        "deterministic",
        "human_attestation",
        "re_verification",
    }
)

DEFAULT_MECHANISMS = ("citation_or_source_check", "mechanical_only")
_IDEM_MAX = 128
_REQUESTED_BY_KINDS = frozenset({"operator", "architect", "system"})


def is_verification_task(task: dict[str, Any] | Any) -> bool:
    if not isinstance(task, dict):
        return False
    meta = task.get("metadata")
    if not isinstance(meta, dict):
        return False
    return meta.get("purpose") == VERIFICATION_PURPOSE


def validate_verification_metadata(metadata: dict[str, Any] | Any) -> dict[str, Any]:
    """Validate and normalise VerificationTask metadata (contract §1.2)."""
    if not isinstance(metadata, dict):
        raise ProgramError(
            "invalid_request",
            "verification metadata must be an object",
            fields=["metadata"],
        )
    if metadata.get("purpose") != VERIFICATION_PURPOSE:
        raise ProgramError(
            "invalid_request",
            'metadata.purpose must be "verification"',
            fields=["metadata.purpose"],
        )
    if "kind" in metadata:
        raise ProgramError(
            "invalid_request",
            "metadata.kind must not be used as verification discriminator",
            fields=["metadata.kind"],
        )

    claim_id = metadata.get("claim_id")
    claim_version_id = metadata.get("claim_version_id")
    if not isinstance(claim_id, str) or _CLAIM.fullmatch(claim_id) is None:
        raise ProgramError("invalid_claim_id", "claim_id is invalid", fields=["claim_id"])
    if not isinstance(claim_version_id, str) or _CVER.fullmatch(claim_version_id) is None:
        raise ProgramError(
            "invalid_claim_version_id",
            "claim_version_id is invalid",
            fields=["claim_version_id"],
        )

    mode = metadata.get("verification_mode", "support_check")
    if mode not in VERIFICATION_MODES:
        raise ProgramError(
            "invalid_request",
            "verification_mode is not recognised",
            fields=["verification_mode"],
        )

    vreq = metadata.get("verification_request_id")
    if not isinstance(vreq, str) or _VREQ.fullmatch(vreq) is None:
        raise ProgramError(
            "invalid_request",
            "verification_request_id is invalid",
            fields=["verification_request_id"],
        )

    allowed_sources = metadata.get("allowed_evidence_source_ids", [])
    if not isinstance(allowed_sources, list) or any(
        not isinstance(x, str) for x in allowed_sources
    ):
        raise ProgramError(
            "invalid_request",
            "allowed_evidence_source_ids must be a string list",
            fields=["allowed_evidence_source_ids"],
        )

    mechanisms = metadata.get("allowed_mechanism_ids")
    if not isinstance(mechanisms, list) or not mechanisms or any(
        not isinstance(x, str) or not x.strip() for x in mechanisms
    ):
        raise ProgramError(
            "invalid_request",
            "allowed_mechanism_ids must be a non-empty string list",
            fields=["allowed_mechanism_ids"],
        )

    policy_id = metadata.get("independence_policy_id")
    policy_version = metadata.get("independence_policy_version")
    if not isinstance(policy_id, str) or not policy_id.strip():
        raise ProgramError(
            "invalid_request",
            "independence_policy_id is required",
            fields=["independence_policy_id"],
        )
    if not isinstance(policy_version, str) or not policy_version.strip():
        raise ProgramError(
            "invalid_request",
            "independence_policy_version is required",
            fields=["independence_policy_version"],
        )

    requested_by = metadata.get("requested_by")
    if not isinstance(requested_by, dict):
        raise ProgramError(
            "invalid_request",
            "requested_by is required",
            fields=["requested_by"],
        )
    rb_kind = requested_by.get("kind")
    rb_id = requested_by.get("id")
    if rb_kind not in _REQUESTED_BY_KINDS:
        raise ProgramError(
            "invalid_request",
            "requested_by.kind is invalid",
            fields=["requested_by"],
        )
    if not isinstance(rb_id, str) or not rb_id.strip():
        raise ProgramError(
            "invalid_request",
            "requested_by.id is required",
            fields=["requested_by"],
        )

    idem = metadata.get("idempotency_key")
    if not isinstance(idem, str) or not (1 <= len(idem) <= _IDEM_MAX):
        raise ProgramError(
            "invalid_request",
            "idempotency_key must be 1..128 chars",
            fields=["idempotency_key"],
        )

    parent = metadata.get("parent_verification_task_id")
    if parent is not None and (
        not isinstance(parent, str) or _TASK.fullmatch(parent) is None
    ):
        raise ProgramError(
            "invalid_request",
            "parent_verification_task_id is invalid",
            fields=["parent_verification_task_id"],
        )
    prior = metadata.get("prior_decision_id")
    if prior is not None and (not isinstance(prior, str) or _VDEC.fullmatch(prior) is None):
        raise ProgramError(
            "invalid_request",
            "prior_decision_id is invalid",
            fields=["prior_decision_id"],
        )
    producer = metadata.get("producer_attempt_id")
    if producer is not None and (
        not isinstance(producer, str) or _ATT.fullmatch(producer) is None
    ):
        raise ProgramError(
            "invalid_request",
            "producer_attempt_id is invalid",
            fields=["producer_attempt_id"],
        )

    allow_prior = bool(metadata.get("allow_prior_results", False))
    exclude_orig = metadata.get("exclude_original_attempt_outputs", True)
    if exclude_orig is not True and exclude_orig is not False:
        exclude_orig = True

    return {
        "purpose": VERIFICATION_PURPOSE,
        "claim_id": claim_id,
        "claim_version_id": claim_version_id,
        "verification_mode": mode,
        "verification_request_id": vreq,
        "allowed_evidence_source_ids": list(allowed_sources),
        "allowed_mechanism_ids": [str(x).strip() for x in mechanisms],
        "independence_policy_id": policy_id.strip(),
        "independence_policy_version": policy_version.strip(),
        "requested_by": {"kind": rb_kind, "id": rb_id.strip()},
        "idempotency_key": idem,
        "parent_verification_task_id": parent,
        "prior_decision_id": prior,
        "allow_prior_results": allow_prior,
        "exclude_original_attempt_outputs": bool(exclude_orig),
        "producer_attempt_id": producer,
        "correlation_id": metadata.get("correlation_id")
        if isinstance(metadata.get("correlation_id"), str)
        else None,
    }


def build_verification_metadata(
    *,
    claim_id: str,
    claim_version_id: str,
    idempotency_key: str,
    verification_mode: str = "support_check",
    verification_request_id: str | None = None,
    allowed_evidence_source_ids: list[str] | None = None,
    allowed_mechanism_ids: list[str] | None = None,
    independence_policy_id: str = "iv-policy-v1",
    independence_policy_version: str = "1.0.0",
    requested_by: dict[str, Any] | None = None,
    parent_verification_task_id: str | None = None,
    prior_decision_id: str | None = None,
    allow_prior_results: bool = False,
    exclude_original_attempt_outputs: bool = True,
    producer_attempt_id: str | None = None,
    correlation_id: str | None = None,
) -> dict[str, Any]:
    raw = {
        "purpose": VERIFICATION_PURPOSE,
        "claim_id": claim_id,
        "claim_version_id": claim_version_id,
        "verification_mode": verification_mode,
        "verification_request_id": verification_request_id or f"vreq-{uuid.uuid4().hex[:16]}",
        "allowed_evidence_source_ids": list(allowed_evidence_source_ids or []),
        "allowed_mechanism_ids": list(allowed_mechanism_ids or DEFAULT_MECHANISMS),
        "independence_policy_id": independence_policy_id,
        "independence_policy_version": independence_policy_version,
        "requested_by": requested_by
        or {"kind": "operator", "id": "operator"},
        "idempotency_key": idempotency_key,
        "parent_verification_task_id": parent_verification_task_id,
        "prior_decision_id": prior_decision_id,
        "allow_prior_results": allow_prior_results,
        "exclude_original_attempt_outputs": exclude_original_attempt_outputs,
        "producer_attempt_id": producer_attempt_id,
        "correlation_id": correlation_id,
    }
    return validate_verification_metadata(raw)


class VerificationTaskService:
    """Create VerificationTasks (ProgramStore Task + metadata) and bind Attempts."""

    def __init__(
        self,
        programs: ProgramStore | Any,
        claims: ClaimStore | None = None,
        attempts: AttemptStore | None = None,
    ) -> None:
        self.programs = programs
        self.claims = claims or ClaimStore(programs)
        self.attempts = attempts or AttemptStore(programs)
        self.root = self.programs.root / "claims"
        self._idem_path = self.root / "_verification_task_idempotency.json"
        self.root.mkdir(parents=True, exist_ok=True)

    def request_verification(
        self,
        program_id: str,
        claim_id: str,
        *,
        claim_version_id: str | None = None,
        verification_mode: str = "support_check",
        allowed_evidence_source_ids: list[str] | None = None,
        allowed_mechanism_ids: list[str] | None = None,
        independence_policy_id: str = "iv-policy-v1",
        independence_policy_version: str = "1.0.0",
        requested_by: dict[str, Any] | None = None,
        idempotency_key: str,
        seat_id: str | None = None,
        create_attempt: bool = False,
        prior_decision_id: str | None = None,
        parent_verification_task_id: str | None = None,
        allow_prior_results: bool = False,
        producer_attempt_id: str | None = None,
        correlation_id: str | None = None,
        instructions: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        """Create VerificationTask, transition Claim → Verification pending, optional Attempt."""
        with self.programs._lock:
            out = self.request_verification_unlocked(
                program_id,
                claim_id,
                claim_version_id=claim_version_id,
                verification_mode=verification_mode,
                allowed_evidence_source_ids=allowed_evidence_source_ids,
                allowed_mechanism_ids=allowed_mechanism_ids,
                independence_policy_id=independence_policy_id,
                independence_policy_version=independence_policy_version,
                requested_by=requested_by,
                idempotency_key=idempotency_key,
                seat_id=seat_id,
                create_attempt=False,
                prior_decision_id=prior_decision_id,
                parent_verification_task_id=parent_verification_task_id,
                allow_prior_results=allow_prior_results,
                producer_attempt_id=producer_attempt_id,
                correlation_id=correlation_id,
                instructions=instructions,
                title=title,
            )
        # AttemptStore.create_attempt acquires the program lock — call outside.
        if create_attempt:
            out["attempt"] = self.bind_attempt(
                program_id,
                out["verification_task"]["task_id"],
                seat_id=seat_id,
            )
        return out

    def request_verification_unlocked(
        self,
        program_id: str,
        claim_id: str,
        *,
        claim_version_id: str | None = None,
        verification_mode: str = "support_check",
        allowed_evidence_source_ids: list[str] | None = None,
        allowed_mechanism_ids: list[str] | None = None,
        independence_policy_id: str = "iv-policy-v1",
        independence_policy_version: str = "1.0.0",
        requested_by: dict[str, Any] | None = None,
        idempotency_key: str,
        seat_id: str | None = None,
        create_attempt: bool = False,
        prior_decision_id: str | None = None,
        parent_verification_task_id: str | None = None,
        allow_prior_results: bool = False,
        producer_attempt_id: str | None = None,
        correlation_id: str | None = None,
        instructions: str | None = None,
        title: str | None = None,
    ) -> dict[str, Any]:
        claim = self.claims._recover_claim_unlocked(self.claims._read_claim_unlocked(claim_id))
        if claim.get("program_id") != program_id:
            raise ProgramError(
                "program_mismatch",
                "claim does not belong to program",
                fields=["program_id"],
            )
        pin = claim_version_id or str(claim["head_version_id"])
        self.claims.require_claim_version_unlocked(program_id, claim_id, pin)

        existing_task_id = self._lookup_idem_unlocked(program_id, claim_id, idempotency_key)
        if existing_task_id:
            task = self._get_task_unlocked(program_id, existing_task_id)
            claim_pub = self.claims.request_verification_unlocked(
                claim_id,
                verification_task_id=existing_task_id,
                claim_version_id=pin,
                actor=_actor_from_requested_by(requested_by),
                idempotency_key=idempotency_key,
            )
            out: dict[str, Any] = {
                "claim": claim_pub,
                "verification_task": task,
                "attempt": None,
            }
            return out

        meta = build_verification_metadata(
            claim_id=claim_id,
            claim_version_id=pin,
            idempotency_key=idempotency_key,
            verification_mode=verification_mode,
            allowed_evidence_source_ids=allowed_evidence_source_ids,
            allowed_mechanism_ids=allowed_mechanism_ids,
            independence_policy_id=independence_policy_id,
            independence_policy_version=independence_policy_version,
            requested_by=requested_by,
            parent_verification_task_id=parent_verification_task_id,
            prior_decision_id=prior_decision_id,
            allow_prior_results=allow_prior_results,
            producer_attempt_id=producer_attempt_id,
            correlation_id=correlation_id,
        )
        task = self.programs.create_task_unlocked(
            program_id,
            title=title or f"Verify {claim_id}",
            description=f"Independent verification of {claim_id} @ {pin}",
            instructions=instructions
            or (
                "Evaluate the pinned claim version against permitted evidence only. "
                "Do not use producer answers, peer outputs, or the full claim ledger."
            ),
            status="pending",
            metadata=meta,
            seat_id=seat_id,
        )
        self._store_idem_unlocked(program_id, claim_id, idempotency_key, task["task_id"])

        claim_pub = self.claims.request_verification_unlocked(
            claim_id,
            verification_task_id=task["task_id"],
            claim_version_id=pin,
            actor=_actor_from_requested_by(requested_by),
            idempotency_key=idempotency_key,
            reason="verification requested",
        )

        return {
            "claim": claim_pub,
            "verification_task": task,
            "attempt": None,
        }

    def get_verification_task(self, program_id: str, task_id: str) -> dict[str, Any]:
        with self.programs._lock:
            task = self._get_task_unlocked(program_id, task_id)
            if not is_verification_task(task):
                raise ProgramError(
                    "invalid_request",
                    "task is not a VerificationTask",
                    fields=["task_id"],
                )
            return task

    def bind_attempt(
        self,
        program_id: str,
        task_id: str,
        *,
        seat_id: str | None = None,
        assembled_context_digest: str | None = None,
        verification_context_digest: str | None = None,
        input_manifest: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create Attempt bound to VerificationTask. Acquires program lock via AttemptStore."""
        task = self.get_verification_task(program_id, task_id)
        meta = validate_verification_metadata(task["metadata"])
        if seat_id and task.get("seat_id") != seat_id:
            self.programs.update_task(program_id, task_id, {"seat_id": seat_id})
        verification_binding = {
            "claim_id": meta["claim_id"],
            "claim_version_id": meta["claim_version_id"],
            "verification_request_id": meta["verification_request_id"],
            "producer_attempt_id": meta.get("producer_attempt_id"),
            "verification_context_digest": verification_context_digest,
            "assembled_context_digest": assembled_context_digest,
            "independence_policy_id": meta["independence_policy_id"],
            "independence_policy_version": meta["independence_policy_version"],
        }
        attempt_meta: dict[str, Any] = {"verification": verification_binding}
        if input_manifest is not None:
            attempt_meta["input_manifest"] = input_manifest
        return self.attempts.create_attempt(
            program_id,
            task_id,
            metadata=attempt_meta,
        )

    def _get_task_unlocked(self, program_id: str, task_id: str) -> dict[str, Any]:
        body = self.programs._read_program(program_id)
        for task in body.get("tasks") or []:
            if isinstance(task, dict) and task.get("task_id") == task_id:
                return dict(task)
        raise ProgramError("invalid_request", "task was not found", fields=["task_id"])

    def _lookup_idem_unlocked(
        self, program_id: str, claim_id: str, key: str
    ) -> str | None:
        idx = self._read_idem_unlocked()
        row = idx.get(f"{program_id}:{claim_id}:{key}")
        if isinstance(row, str):
            return row
        return None

    def _store_idem_unlocked(
        self, program_id: str, claim_id: str, key: str, task_id: str
    ) -> None:
        from programs.json_io import atomic_write_json

        idx = self._read_idem_unlocked()
        idx[f"{program_id}:{claim_id}:{key}"] = task_id
        atomic_write_json(self._idem_path, idx)

    def _read_idem_unlocked(self) -> dict[str, Any]:
        from programs.json_io import read_json_object

        if not self._idem_path.is_file():
            return {}
        try:
            return read_json_object(self._idem_path, corrupt_code="corrupt_claim")
        except ProgramError:
            return {}


def _actor_from_requested_by(requested_by: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(requested_by, dict):
        return {"actor_kind": "operator"}
    kind = requested_by.get("kind")
    if kind in {"operator", "architect", "system", "seat"}:
        return {"actor_kind": kind, "seat_id": requested_by.get("id") if kind == "seat" else None}
    return {"actor_kind": "operator"}
