"""Per-class execution authorization records.

A record is an audit of one decision. It is not a grant, not a bearer token,
and not a substitute for ``PermissionPolicy.check_execution``. An approved
record does not clear an unmet prerequisite and does not raise the experiment
execution budget.

Three objects stay distinct:

- ``AuthorizationRequest`` is what a component asked to run.
- ``PolicyEvaluation`` is the live permission result, including an unmet
  prerequisite.
- ``ExplicitAuthorization`` is a principal's decision for one exact scope.
  A manifest, model output, agent text, configuration file, workspace flag,
  package install, or policy grant is not one of these.

Policy A, for this local-first release: an operator may explicitly authorize
one scoped action. ARC records the principal label supplied with that
decision and marks it unauthenticated. The label documents the declared
authorizer. It does not prove the person's identity. ARC has no identity
provider.

Records are JSON files under ``<root>/.arc/authorization/records/``. That
directory is not the workspace SQLite store, so this module does not migrate
schema version 2 (``ST-02``). A file is durable only as a local write. The
fingerprint detects a later edit when the file is read back. The files are
not tamper-resistant and are not a non-repudiation mechanism. Enforcement
never reads a stored approval in place of the live policy check.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from config.workspace import CAPABILITY_CLASSES, EXECUTION_CLASSES
from permissions.policy import (
    EXECUTION_PREREQUISITES,
    PermissionAuthorizer,
    PermissionDecision,
)
from persistence.repository import canonical_fingerprint

RECORD_VERSION = 1
_KIND = "execution_authorization_record"
_ACTION = "execution"
_EXPLICIT_SOURCE = "explicit_principal"
_DECISIONS = frozenset({"approved", "denied", "prerequisite_unmet"})
_EXPLICIT_DECISIONS = frozenset({"approved", "denied"})
_REJECTED_SOURCES = frozenset(
    {
        "manifest",
        "model",
        "agent",
        "configuration",
        "workspace_flag",
        "package_install",
        "implementation",
        "policy",
        "grant",
    }
)
_DOCUMENT_MARKERS = frozenset(
    {"execution_classes", "schema_version", "permissions", "manifest", "providers", "capability_classes"}
)
_PRINCIPAL = re.compile(r"^[a-z][a-z0-9.]{0,63}\Z")
_REQUESTER = re.compile(r"^[a-z][a-z0-9._]{0,63}\Z")
_HEX_ID = re.compile(r"^[a-f0-9]{64}\Z")
_RUN_ID = re.compile(r"^run-[a-z0-9]{8,32}\Z")
_RECORD_ID = re.compile(r"^authz-[a-f0-9]{32}\Z")
_REQUEST_ID = re.compile(r"^req-[a-f0-9]{32}\Z")
_SENSITIVE = ("sk-", "api_key", "password", "bearer ", "huggingface_hub_token", "openai_api_key")
_NOT_STORED = "the authorization record was not stored"
_NOT_EXPLICIT = "an authorization document is not an explicit principal decision"
_NOT_A_GRANT = "a stored authorization record does not grant execution"


class AuthorizationError(Exception):
    """The authorization boundary refused the attempt. The message names no secret."""


class AuthorizationRejected(AuthorizationError):
    """The document or the scope is not an explicit authorization."""


class AuthorizationPersistenceError(AuthorizationError):
    """The record could not be stored. Execution must not start."""

    def __init__(self) -> None:
        super().__init__(_NOT_STORED)


class AuthorizationIntegrityError(AuthorizationError):
    """A stored file does not match its fingerprint. It is not a grant."""

    def __init__(self) -> None:
        super().__init__("the authorization record failed its integrity check")


class AuthorizationRefused(AuthorizationError):
    """The live decision is not approved. ``record`` is the audit row when one was stored."""

    def __init__(self, record: AuthorizationRecord) -> None:
        super().__init__(f"execution_not_authorized: {record.reason_code}")
        self.record = record


@dataclass(frozen=True)
class ExecutionScope:
    """The exact action an authorization may name. Raw inputs are not stored."""

    workspace_id: str
    execution_class: str
    input_fingerprint: str
    run_id: str | None = None
    capability_class: str | None = None
    action: str = _ACTION

    def __post_init__(self) -> None:
        if not isinstance(self.workspace_id, str) or _HEX_ID.fullmatch(self.workspace_id) is None:
            raise AuthorizationRejected("the authorization scope is invalid")
        if self.execution_class not in EXECUTION_CLASSES:
            raise AuthorizationRejected("the authorization scope is invalid")
        if _HEX_ID.fullmatch(self.input_fingerprint) is None:
            raise AuthorizationRejected("the authorization scope is invalid")
        if self.run_id is not None and _RUN_ID.fullmatch(self.run_id) is None:
            raise AuthorizationRejected("the authorization scope is invalid")
        if self.capability_class is not None and self.capability_class not in CAPABILITY_CLASSES:
            raise AuthorizationRejected("the authorization scope is invalid")
        if self.action != _ACTION:
            raise AuthorizationRejected("the authorization scope is invalid")
        _reject_sensitive(self.as_body())

    def as_body(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "capability_class": self.capability_class,
            "execution_class": self.execution_class,
            "input_fingerprint": self.input_fingerprint,
            "run_id": self.run_id,
            "workspace_id": self.workspace_id,
        }

    def fingerprint(self) -> str:
        return canonical_fingerprint(self.as_body())


@dataclass(frozen=True)
class AuthorizationRequest:
    """What was asked. This is not a policy result and not an approval."""

    request_id: str
    requester: str
    scope: ExecutionScope

    def __post_init__(self) -> None:
        if _REQUEST_ID.fullmatch(self.request_id) is None or _REQUESTER.fullmatch(self.requester) is None:
            raise AuthorizationRejected("the authorization request is invalid")

    def as_body(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "requester": self.requester, **self.scope.as_body()}


@dataclass(frozen=True)
class PolicyEvaluation:
    """The live permission result used for this attempt. It does not authorize by itself."""

    allowed: bool
    reason: str
    policy_fingerprint: str
    prerequisite: str | None
    grant_scope: str | None

    def as_body(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "grant_scope": self.grant_scope,
            "policy_fingerprint": self.policy_fingerprint,
            "prerequisite": self.prerequisite,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ExplicitAuthorization:
    """A principal's decision for one scope. The principal is not authenticated."""

    principal: str
    decision: str
    scope: ExecutionScope
    source: str = _EXPLICIT_SOURCE

    def __post_init__(self) -> None:
        if self.source != _EXPLICIT_SOURCE or self.source in _REJECTED_SOURCES:
            raise AuthorizationRejected(_NOT_EXPLICIT)
        if _PRINCIPAL.fullmatch(self.principal) is None or self.decision not in _EXPLICIT_DECISIONS:
            raise AuthorizationRejected(_NOT_EXPLICIT)
        _reject_sensitive({"principal": self.principal, "source": self.source})

    def as_body(self) -> dict[str, Any]:
        return {
            "authenticated": False,
            "decision": self.decision,
            "principal": self.principal,
            "scope_fingerprint": self.scope.fingerprint(),
            "source": self.source,
        }

    @classmethod
    def explicit(cls, *, principal: str, decision: str, scope: ExecutionScope) -> ExplicitAuthorization:
        return cls(principal=principal, decision=decision, scope=scope)

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> ExplicitAuthorization:
        """Accept only an explicit principal decision. Manifests and grants are rejected."""
        if not isinstance(document, Mapping):
            raise AuthorizationRejected(_NOT_EXPLICIT)
        if document.get("source") in _REJECTED_SOURCES or _DOCUMENT_MARKERS.intersection(document):
            raise AuthorizationRejected("a manifest or configuration is not an authorization")
        if document.get("source") != _EXPLICIT_SOURCE:
            raise AuthorizationRejected(_NOT_EXPLICIT)
        scope = document.get("scope")
        if not isinstance(scope, ExecutionScope):
            raise AuthorizationRejected(_NOT_EXPLICIT)
        return cls.explicit(principal=str(document.get("principal", "")), decision=str(document.get("decision", "")), scope=scope)


@dataclass(frozen=True)
class AuthorizationRecord:
    """One stored decision. ``approved`` means the live policy allowed and the principal agreed."""

    record_id: str
    request: AuthorizationRequest
    evaluation: PolicyEvaluation
    explicit: ExplicitAuthorization | None
    decision: str
    reason_code: str
    explanation: str
    recorded_at: str
    request_fingerprint: str
    record_fingerprint: str

    def as_body(self) -> dict[str, Any]:
        return {
            "version": RECORD_VERSION,
            "kind": _KIND,
            "record_id": self.record_id,
            "request": self.request.as_body(),
            "policy_evaluation": self.evaluation.as_body(),
            "explicit_authorization": None
            if self.explicit is None
            else {**self.explicit.as_body(), "scope": self.explicit.scope.as_body()},
            "decision": self.decision,
            "reason_code": self.reason_code,
            "explanation": self.explanation,
            "recorded_at": self.recorded_at,
            "run_link": self.request.scope.run_id,
            "request_fingerprint": self.request_fingerprint,
            "authenticated_principal": False,
        }


def fingerprint_inputs(payload: Any) -> str:
    """SHA-256 of canonical JSON. The payload itself is not retained."""
    return canonical_fingerprint(payload)


def workspace_label(workspace: Path) -> str:
    """Stable scope id for a workspace directory. The path is not stored."""
    return hashlib.sha256(str(workspace.resolve()).encode("utf-8")).hexdigest()


_IN_PROCESS_ACTIVITIES = frozenset({"computation", "method_development"})


def in_process_scope(*, workspace: Path, activity: str, question: Any, run_id: str | None) -> ExecutionScope:
    """Scope for one registered in-process activity. The question is fingerprinted, not stored."""
    if activity not in _IN_PROCESS_ACTIVITIES:
        raise AuthorizationRejected("the authorization scope is invalid")
    linked = run_id if isinstance(run_id, str) and _RUN_ID.fullmatch(run_id) else None
    return ExecutionScope(
        workspace_id=workspace_label(workspace),
        execution_class="in_process_registered",
        input_fingerprint=fingerprint_inputs({"activity": activity, "question": question, "run_id": run_id}),
        run_id=linked,
    )


def authorize_in_process(
    authorizer: PermissionAuthorizer | None,
    journal: AuthorizationJournal | None,
    explicit: ExplicitAuthorization | Mapping[str, Any] | None,
    *,
    activity: str,
    question: Any,
    run_id: str | None,
    requester: str,
) -> str | None:
    """Record a live decision for registered in-process work.

    Returns None only when that decision is approved. The caller then performs
    the work. A missing journal, a scope mismatch, a denial, or a write failure
    returns a reason code and the caller must not start the work. The principal
    on an explicit decision stays an unauthenticated label.
    """
    from permissions.guards import ExecutionGate

    if not isinstance(authorizer, PermissionAuthorizer) or not isinstance(journal, AuthorizationJournal):
        return "authorization_missing"
    chosen: Any = explicit.get(activity) if isinstance(explicit, Mapping) else explicit
    if chosen is not None and not isinstance(chosen, ExplicitAuthorization):
        return "authorization_missing"
    try:
        scope = in_process_scope(workspace=journal.root, activity=activity, question=question, run_id=run_id)
        ExecutionGate(authorizer).run(
            "in_process_registered",
            lambda: None,
            journal=journal,
            scope=scope,
            explicit=chosen,
            requester=requester,
        )
    except AuthorizationRefused as exc:
        return exc.record.reason_code
    except AuthorizationPersistenceError:
        return "persistence_failed"
    except AuthorizationError:
        return "authorization_missing"
    return None


def stored_record_grants_execution(record: AuthorizationRecord | None) -> bool:
    """A record is never an execution token. The live check has to run again."""
    del record
    return False


class AuthorizationJournal:
    """Append-only JSON records beside a workspace. Writes are atomic; reads check the fingerprint."""

    def __init__(self, root: Path) -> None:
        if not isinstance(root, Path):
            raise AuthorizationPersistenceError()
        self.root = root

    def directory(self, *, create: bool) -> Path:
        records = self.root / ".arc" / "authorization" / "records"
        parents = (self.root / ".arc", self.root / ".arc" / "authorization", records)
        if create:
            if self.root.is_symlink() or not self.root.is_dir():
                raise AuthorizationPersistenceError()
            for path in parents:
                if path.is_symlink():
                    raise AuthorizationPersistenceError()
            records.mkdir(parents=True, exist_ok=True)
        for path in parents:
            if path.exists() and (path.is_symlink() or not path.is_dir()):
                raise AuthorizationPersistenceError()
        return records

    def append(self, record: AuthorizationRecord) -> None:
        if _RECORD_ID.fullmatch(record.record_id) is None:
            raise AuthorizationPersistenceError()
        body = record.as_body()
        if canonical_fingerprint(body) != record.record_fingerprint:
            raise AuthorizationIntegrityError()
        _reject_sensitive(body)
        target = self.directory(create=True) / f"{record.record_id}.json"
        if target.exists():
            raise AuthorizationPersistenceError()
        payload = json.dumps(body | {"record_fingerprint": record.record_fingerprint}, sort_keys=True) + "\n"
        _reject_sensitive(json.loads(payload))
        fd, name = tempfile.mkstemp(prefix=".tmp-", suffix=".json", dir=target.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, target)
        except AuthorizationError:
            if os.path.exists(name):
                os.unlink(name)
            raise
        except Exception:
            if os.path.exists(name):
                os.unlink(name)
            raise AuthorizationPersistenceError() from None

    def load(self, record_id: str) -> AuthorizationRecord:
        if _RECORD_ID.fullmatch(record_id) is None:
            raise AuthorizationIntegrityError()
        path = self.directory(create=False) / f"{record_id}.json"
        if path.is_symlink() or not path.is_file():
            raise AuthorizationIntegrityError()
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raise AuthorizationIntegrityError() from None
        if not isinstance(stored, dict):
            raise AuthorizationIntegrityError()
        fingerprint = stored.get("record_fingerprint")
        body = {key: value for key, value in stored.items() if key != "record_fingerprint"}
        if not isinstance(fingerprint, str) or canonical_fingerprint(body) != fingerprint:
            raise AuthorizationIntegrityError()
        if body.get("kind") != _KIND or body.get("version") != RECORD_VERSION:
            raise AuthorizationIntegrityError()
        return _record_from_body(body, fingerprint)


def authorize_execution(
    authorizer: PermissionAuthorizer,
    *,
    journal: AuthorizationJournal,
    requester: str,
    scope: ExecutionScope,
    explicit: ExplicitAuthorization | None = None,
) -> AuthorizationRecord:
    """Evaluate the live policy, then store the decision. A write failure raises and allows nothing."""
    if not isinstance(authorizer, PermissionAuthorizer) or not isinstance(journal, AuthorizationJournal):
        raise AuthorizationPersistenceError()
    if not isinstance(scope, ExecutionScope):
        raise AuthorizationRejected("the authorization scope is invalid")
    if explicit is not None and not isinstance(explicit, ExplicitAuthorization):
        raise AuthorizationRejected(_NOT_EXPLICIT)
    decision = authorizer.check_execution(scope.execution_class)
    outcome, reason_code, explanation = _classify(decision, scope, explicit)
    if outcome == "approved" and not decision.allowed:
        outcome, reason_code, explanation = "denied", decision.reason, decision.message
    request = AuthorizationRequest(request_id="req-" + uuid.uuid4().hex, requester=requester, scope=scope)
    evaluation = PolicyEvaluation(
        allowed=decision.allowed,
        reason=decision.reason,
        policy_fingerprint=authorizer.policy.record()["fingerprint"],
        prerequisite=EXECUTION_PREREQUISITES.get(scope.execution_class),
        grant_scope=decision.scope,
    )
    recorded_at = datetime.now(timezone.utc).isoformat()
    partial = AuthorizationRecord(
        record_id="authz-" + uuid.uuid4().hex,
        request=request,
        evaluation=evaluation,
        explicit=explicit,
        decision=outcome,
        reason_code=reason_code,
        explanation=explanation,
        recorded_at=recorded_at,
        request_fingerprint=canonical_fingerprint(request.as_body()),
        record_fingerprint="",
    )
    body = partial.as_body()
    _reject_sensitive(body)
    record = AuthorizationRecord(
        record_id=partial.record_id,
        request=request,
        evaluation=evaluation,
        explicit=explicit,
        decision=outcome,
        reason_code=reason_code,
        explanation=explanation,
        recorded_at=recorded_at,
        request_fingerprint=partial.request_fingerprint,
        record_fingerprint=canonical_fingerprint(body),
    )
    journal.append(record)
    if record.decision == "approved" and not decision.allowed:
        raise AuthorizationRefused(record)
    return record


def run_authorized(
    authorizer: PermissionAuthorizer,
    start: Any,
    *,
    journal: AuthorizationJournal,
    requester: str,
    scope: ExecutionScope,
    explicit: ExplicitAuthorization | None = None,
) -> Any:
    """Start ``start`` only after a stored approval that the live policy also allows."""
    try:
        record = authorize_execution(
            authorizer,
            journal=journal,
            requester=requester,
            scope=scope,
            explicit=explicit,
        )
    except AuthorizationError:
        raise
    if record.decision != "approved":
        raise AuthorizationRefused(record)
    return start()


def _classify(
    decision: PermissionDecision,
    scope: ExecutionScope,
    explicit: ExplicitAuthorization | None,
) -> tuple[str, str, str]:
    if decision.reason == "prerequisite_unmet":
        return "prerequisite_unmet", "prerequisite_unmet", decision.message
    if not decision.allowed:
        return "denied", decision.reason, decision.message
    if explicit is None:
        return "denied", "authorization_missing", "no explicit authorization was presented for this scope"
    if explicit.decision != "approved":
        return "denied", "explicit_denial", "the principal denied this scope"
    if explicit.scope.fingerprint() != scope.fingerprint():
        return "denied", "scope_mismatch", "the authorization is for a different scope"
    return "approved", "granted", "the live policy allowed this scope and the principal authorized it"


def _reject_sensitive(payload: Any) -> None:
    text = json.dumps(payload, sort_keys=True).casefold()
    if any(marker in text for marker in _SENSITIVE):
        raise AuthorizationRejected("the authorization record would expose a sensitive value")


def _scope_from_body(body: Mapping[str, Any]) -> ExecutionScope:
    return ExecutionScope(
        workspace_id=str(body.get("workspace_id", "")),
        execution_class=str(body.get("execution_class", "")),
        input_fingerprint=str(body.get("input_fingerprint", "")),
        run_id=body.get("run_id"),
        capability_class=body.get("capability_class"),
        action=str(body.get("action", "")),
    )


def _record_from_body(body: dict[str, Any], fingerprint: str) -> AuthorizationRecord:
    request_body = body.get("request")
    evaluation_body = body.get("policy_evaluation")
    if not isinstance(request_body, dict) or not isinstance(evaluation_body, dict):
        raise AuthorizationIntegrityError()
    if body.get("decision") not in _DECISIONS:
        raise AuthorizationIntegrityError()
    scope = _scope_from_body(request_body)
    request = AuthorizationRequest(
        request_id=str(request_body.get("request_id", "")),
        requester=str(request_body.get("requester", "")),
        scope=scope,
    )
    evaluation = PolicyEvaluation(
        allowed=bool(evaluation_body.get("allowed")),
        reason=str(evaluation_body.get("reason", "")),
        policy_fingerprint=str(evaluation_body.get("policy_fingerprint", "")),
        prerequisite=evaluation_body.get("prerequisite"),
        grant_scope=evaluation_body.get("grant_scope"),
    )
    explicit_body = body.get("explicit_authorization")
    explicit = None
    if explicit_body is not None:
        if not isinstance(explicit_body, dict) or not isinstance(explicit_body.get("scope"), dict):
            raise AuthorizationIntegrityError()
        explicit_scope = _scope_from_body(explicit_body["scope"])
        if explicit_body.get("scope_fingerprint") != explicit_scope.fingerprint():
            raise AuthorizationIntegrityError()
        explicit = ExplicitAuthorization(
            principal=str(explicit_body.get("principal", "")),
            decision=str(explicit_body.get("decision", "")),
            scope=explicit_scope,
            source=str(explicit_body.get("source", "")),
        )
    return AuthorizationRecord(
        record_id=str(body.get("record_id", "")),
        request=request,
        evaluation=evaluation,
        explicit=explicit,
        decision=str(body.get("decision")),
        reason_code=str(body.get("reason_code", "")),
        explanation=str(body.get("explanation", "")),
        recorded_at=str(body.get("recorded_at", "")),
        request_fingerprint=str(body.get("request_fingerprint", "")),
        record_fingerprint=fingerprint,
    )
