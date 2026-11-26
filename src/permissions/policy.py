"""Default-deny permission policy over workspace, project and run scopes.

Each scope is a ``config.workspace.Permissions``. The workspace scope comes from
the validated workspace file; project and run scopes are optional and use the
same contract. Provider names are resolved against the workspace's declared
providers, which also give each provider's locality.

Precedence, applied in this order to every request:
  1. An unknown or malformed target (undeclared provider, unknown data class,
     execution class or action, malformed dataset or download identifier) is
     denied (``unknown_target``).
  2. An explicit denial at any scope denies (``explicitly_denied``). No grant,
     at any scope, overrides it.
  3. ``local_only`` at any scope denies remote providers, external literature
     sources and downloads (``local_only``).
  4. An execution class whose prerequisites are unmet is denied
     (``prerequisite_unmet``) even when granted.
  5. A grant at any scope allows. A model call also needs every data class it
     sends granted for that provider (``provider_data``) at some scope, and
     ``restricted`` data never goes to a remote provider.
  6. Anything else is denied (``no_grant``).
Narrower scopes can add grants for themselves and add restrictions; they cannot
lift a restriction set at any other scope. Decisions report the broadest scope
that granted or restricted.

Checks are pure: they read only the configuration and the request, never the
network, a provider, a file or a budget. Budgets are separate (``BG-01``): a
budget never grants permission and a grant never lifts a budget.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from config.workspace import (
    CAPABILITY_CLASSES,
    DATA_CLASSES,
    EXECUTION_CLASSES,
    SOURCE_ACTIONS,
    Permissions,
    WorkspaceConfig,
    WorkspaceConfigError,
    _field_errors,
    _identifier,
    dataset_identifier,
    download_target,
    permission_errors,
)
from persistence.repository import canonical_fingerprint

Scope = Literal["workspace", "project", "run"]
SCOPES: tuple[Scope, ...] = ("workspace", "project", "run")
Action = Literal["model_call", "literature_source", "dataset_read", "download", "capability", "execution"]
Reason = Literal[
    "granted",
    "no_grant",
    "explicitly_denied",
    "local_only",
    "unknown_target",
    "prerequisite_unmet",
    "data_class_not_granted",
    "unclassified_data",
    "restricted_data_remote",
    "no_policy",
]
PERMISSION_RECORD_VERSION = 1
GRANTABLE_REASONS = frozenset({"no_grant", "data_class_not_granted"})

                                                                                         
                                                                       
_EXECUTION_PREREQUISITES_BASE: dict[str, str | None] = {
    "in_process_registered": None,
    "supervised_worker": "the experiment execution budget is zero",
    "container": "container isolation has not been verified",
    "generated_code": "ARC does not run generated code",
}


def _execution_prerequisites() -> dict[str, str | None]:
    from contracts.container_isolation import container_isolation_accepted
    from contracts.feature_flags import DEFAULT_UNIVERSAL_ENGINE_FLAGS

    body = dict(_EXECUTION_PREREQUISITES_BASE)
    flags = DEFAULT_UNIVERSAL_ENGINE_FLAGS
    if container_isolation_accepted() and flags.l3_isolated_execution_enabled:
        body["container"] = None
    if container_isolation_accepted() and flags.generated_code_execution_enabled:
        body["generated_code"] = None
    return body


class _ExecutionPrerequisitesView:
    """Mapping view so importers always see isolation acceptance-aware prerequisites."""

    def get(self, key: str, default: str | None = None) -> str | None:
        return _execution_prerequisites().get(key, default)

    def __getitem__(self, key: str) -> str | None:
        return _execution_prerequisites()[key]

    def __setitem__(self, key: str, value: str | None) -> None:
                                                                          
        _EXECUTION_PREREQUISITES_BASE[key] = value

    def __contains__(self, key: object) -> bool:
        return key in _execution_prerequisites()

    def items(self):  # noqa: ANN201
        return _execution_prerequisites().items()

    def keys(self):  # noqa: ANN201
        return _execution_prerequisites().keys()

    def values(self):  # noqa: ANN201
        return _execution_prerequisites().values()

    def __eq__(self, other: object) -> bool:
        return _execution_prerequisites() == other


EXECUTION_PREREQUISITES = _ExecutionPrerequisitesView()

                                                                                         
ARC_OWNED_INPUTS = frozenset(
    {
        "instructions",
        "physics_operations",
        "algorithm_operations",
        "candidate_index",
        "max_candidates",
        "ari_plan",
        "ari_synthesis",
        "ari_gaps",
        "ari_evidence",
        "nmd_hypotheses",
        "nmd_methods",
        "nmd_assessments",
        "exp_lifecycle",
        "exp_design",
        "exp_readiness",
        "exp_evaluations",
        "exp_comparisons",
        "exp_reproducibility",
        "fixture_evaluation",
        "existing_evidence_evaluation",
        "iv_lifecycle",
        "iv_verification",
        "iv_counterexamples",
        "iv_decision",
        "iv_revision",
        "iv_iteration_index",
        "iv_fingerprint_history",
    }
)
INPUT_DATA_CLASSES: dict[str, str] = {
    "question": "research_question",
    "objective": "research_question",
    "scope": "research_question",
    "domain": "research_question",
    "assumptions": "research_question",
    "constraints": "research_question",
    "success_criteria": "research_question",
    "evidence": "retrieved_literature",
    "passages": "retrieved_literature",
    "inspected_sources": "retrieved_literature",
                                                                                  
    "citeable_ids": "retrieved_literature",
    "documents": "user_documents",
    "dataset": "user_documents",
    "plan": "generated_artifacts",
    "subquestions": "generated_artifacts",
    "required_evidence": "generated_artifacts",
    "searched": "generated_artifacts",
    "synthesis": "generated_artifacts",
    "claims": "generated_artifacts",
    "allowed_claim_ids": "generated_artifacts",
    "uncertainty": "generated_artifacts",
    "gaps": "generated_artifacts",
    "gap_id": "generated_artifacts",
    "hypotheses": "generated_artifacts",
    "hypothesis_id": "generated_artifacts",
    "critique": "generated_artifacts",
    "evidence_judgement": "generated_artifacts",
    "previous_error": "generated_artifacts",
}
                                                                                                         
LITERATURE_RUN_DATA = ("research_question", "retrieved_literature", "generated_artifacts")


class PermissionConfigError(WorkspaceConfigError):
    """Project or run permissions are malformed or contradictory. Nothing is authorised."""


@dataclass(frozen=True)
class PermissionDecision:
    """One authorisation outcome. Names targets and fields only; never data, prompts or credentials."""

    action: Action
    target: str
    allowed: bool
    reason: Reason
    message: str
    scope: Scope | None = None
    data_classes: tuple[str, ...] = ()
    required_grant: dict[str, Any] | None = None

    @property
    def grantable(self) -> bool:
        return not self.allowed and self.reason in GRANTABLE_REASONS

    def describe(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "allowed": self.allowed,
            "reason": self.reason,
            "scope": self.scope,
            "data_classes": list(self.data_classes),
            "message": self.message,
            "required_grant": self.required_grant,
        }

    def approval_request(self) -> dict[str, Any] | None:
        """What the caller must decide for this request to proceed, or None when it was allowed."""
        if self.allowed:
            return None
        return {
            "kind": "permission_request",
            "action": self.action,
            "target": self.target,
            "reason": self.reason,
            "grantable": self.grantable,
            "grant_scope": "run" if self.grantable else None,
            "required_grant": self.required_grant if self.grantable else None,
            "message": self.message,
        }


class PermissionDenied(Exception):
    """An operation was refused before any side effect. ``decision`` says why and what would allow it."""

    def __init__(self, decision: PermissionDecision) -> None:
        super().__init__(f"permission_denied: {decision.reason}: {decision.message}")
        self.decision = decision


def no_policy_decision(action: Action, target: str) -> PermissionDecision:
    return PermissionDecision(action, target, False, "no_policy", "no permission policy is attached; every request is denied")


def classify_model_input(value: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Data classes a model input carries, and the keys that could not be classified.

    Only dict inputs with known keys are classified. Any other input is unclassified as a whole.
    """
    if not isinstance(value, Mapping):
        return (), ("(input)",)
    classes: set[str] = set()
    unknown: list[str] = []
    for key in value:
        if key in ARC_OWNED_INPUTS:
            continue
        if isinstance(key, str) and key in INPUT_DATA_CLASSES:
            classes.add(INPUT_DATA_CLASSES[key])
        else:
            unknown.append(key if isinstance(key, str) and _is_name(key) else "(unnamed)")
    return tuple(sorted(classes)), tuple(sorted(set(unknown)))


def _is_name(value: str) -> bool:
    try:
        _identifier(value, "key")
    except ValueError:
        return False
    return True


class PermissionPolicy:
    """Workspace permissions plus optional project and run scopes, evaluated deterministically."""

    def __init__(
        self,
        config: WorkspaceConfig,
        *,
        project: Permissions | Mapping[str, Any] | None = None,
        run: Permissions | Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(config, WorkspaceConfig):
            raise TypeError("config must be a validated WorkspaceConfig")
        self.providers = dict(config.providers)
        scopes: dict[Scope, Permissions | None] = {"workspace": config.permissions, "project": None, "run": None}
        errors: list[dict[str, str]] = []
        for name, given in (("project", project), ("run", run)):
            if given is None:
                continue
            try:
                validated = given if isinstance(given, Permissions) else Permissions.model_validate(given)
            except ValidationError as exc:
                errors += [{**item, "field": f"{name}.{item['field']}"} for item in _field_errors(exc)]
                continue
            errors += permission_errors(validated, self.providers, prefix=f"{name}.permissions")
            scopes[name] = validated  # type: ignore[index]
        errors += permission_errors(config.permissions, self.providers)
        if errors:
            raise PermissionConfigError(errors)
        self.scopes = scopes


    def _present(self) -> list[tuple[Scope, Permissions]]:
        return [(name, item) for name, item in self.scopes.items() if item is not None]

    def _first(self, test: Any) -> Scope | None:
        return next((name for name, item in self._present() if test(item)), None)

    @staticmethod
    def _deny(action: Action, target: str, reason: Reason, message: str, scope: Scope | None = None, **extra: Any) -> PermissionDecision:
        return PermissionDecision(action, target, False, reason, message, scope, **extra)


    def check_model_call(self, provider: str, data_classes: Iterable[str] = (), *, locality: str | None = None) -> PermissionDecision:
        """May ``provider`` be called with data of these classes?"""
        classes = tuple(sorted(set(data_classes)))
        declared = self.providers.get(provider) if isinstance(provider, str) else None
        target = provider if declared is not None else "(undeclared provider)"
        if declared is None:
            return self._deny("model_call", target, "unknown_target", "the provider is not declared in the workspace", data_classes=classes)
        if locality is not None and locality != declared.locality:
            return self._deny("model_call", target, "unknown_target", "the provider's locality does not match its declaration", data_classes=classes)
        unknown = [item for item in classes if item not in DATA_CLASSES]
        if unknown:
            return self._deny("model_call", target, "unknown_target", "the request names an unknown data class")
        scope = self._first(lambda item: provider in item.deny.providers)
        if scope:
            return self._deny("model_call", target, "explicitly_denied", f"the provider is denied at {scope} scope", scope, data_classes=classes)
        remote = declared.locality == "remote"
        scope = self._first(lambda item: item.local_only)
        if remote and scope:
            return self._deny("model_call", target, "local_only", f"remote providers are not allowed: local_only is set at {scope} scope", scope, data_classes=classes)
        granted = self._first(lambda item: provider in item.providers)
        if granted is None:
            return self._deny(
                "model_call", target, "no_grant", "the provider is not granted at any scope",
                data_classes=classes, required_grant={"providers": [provider]},
            )
        for item in classes:
            scope = self._first(lambda perms, item=item: item in perms.deny.data_classes)
            if scope:
                return self._deny("model_call", target, "explicitly_denied", f"data class {item} is denied at {scope} scope", scope, data_classes=classes)
        if remote and "restricted" in classes:
            return self._deny("model_call", target, "restricted_data_remote", "restricted data is never sent to a remote provider", data_classes=classes)
        missing = [item for item in classes if self._first(lambda perms, item=item: item in perms.provider_data.get(provider, ())) is None]
        if missing:
            return self._deny(
                "model_call", target, "data_class_not_granted",
                f"the provider may not receive {', '.join(missing)}",
                data_classes=classes, required_grant={"provider_data": {provider: missing}},
            )
        return PermissionDecision("model_call", target, True, "granted", "the provider and every data class are granted", granted, classes)

    def check_literature_source(self, source: str, action: str) -> PermissionDecision:
        """May ``action`` be performed against the external literature source ``source``?"""
        target = source if isinstance(source, str) and _is_name(source) else "(unrecognised source)"
        if target != source or action not in SOURCE_ACTIONS:
            return self._deny("literature_source", target, "unknown_target", "the source name or action is not recognised")
        target = f"{source}:{action}"
        scope = self._first(lambda item: source in item.deny.literature_sources)
        if scope:
            return self._deny("literature_source", target, "explicitly_denied", f"the source is denied at {scope} scope", scope)
        scope = self._first(lambda item: item.local_only)
        if scope:
            return self._deny("literature_source", target, "local_only", f"external sources are not allowed: local_only is set at {scope} scope", scope)
        granted = self._first(lambda item: source in item.literature_sources and action in item.source_actions.get(source, ()))
        if granted is None:
            return self._deny(
                "literature_source", target, "no_grant", "the source and action are not granted at any scope",
                required_grant={"literature_sources": [source], "source_actions": {source: [action]}},
            )
        return PermissionDecision("literature_source", target, True, "granted", "the source and action are granted", granted)

    def check_dataset(self, identifier: str) -> PermissionDecision:
        """May the workspace dataset ``identifier`` be read? Reading local data needs no network grant."""
        try:
            canonical = dataset_identifier(identifier)
        except ValueError:
            return self._deny("dataset_read", "(unrecognised dataset)", "unknown_target", "datasets are named by workspace-relative paths")
        scope = self._first(lambda item: canonical in item.deny.datasets)
        if scope:
            return self._deny("dataset_read", canonical, "explicitly_denied", f"the dataset is denied at {scope} scope", scope)
        granted = self._first(lambda item: canonical in item.datasets)
        if granted is None:
            return self._deny("dataset_read", canonical, "no_grant", "the dataset is not granted at any scope", required_grant={"datasets": [canonical]})
        return PermissionDecision("dataset_read", canonical, True, "granted", "the dataset is granted", granted)

    def check_download(self, target: str) -> PermissionDecision:
        """May ``target`` (``<kind>:<identifier>``) be downloaded?"""
        try:
            download_target(target)
        except ValueError:
            return self._deny("download", "(unrecognised download)", "unknown_target", "download targets are <kind>:<identifier>")
        scope = self._first(lambda item: target in item.deny.downloads)
        if scope:
            return self._deny("download", target, "explicitly_denied", f"the download is denied at {scope} scope", scope)
        scope = self._first(lambda item: item.local_only)
        if scope:
            return self._deny("download", target, "local_only", f"downloads are not allowed: local_only is set at {scope} scope", scope)
        granted = self._first(lambda item: item.downloads and target in item.download_targets)
        if granted is None:
            return self._deny(
                "download", target, "no_grant", "the download is not granted at any scope",
                required_grant={"downloads": True, "download_targets": [target]},
            )
        return PermissionDecision("download", target, True, "granted", "the download is granted", granted)

    def check_capability(self, capability_class: str) -> PermissionDecision:
        if capability_class not in CAPABILITY_CLASSES:
            return self._deny("capability", "(unrecognised capability class)", "unknown_target", "the capability class is not recognised")
        scope = self._first(lambda item: capability_class in item.deny.capability_classes)
        if scope:
            return self._deny("capability", capability_class, "explicitly_denied", f"the capability class is denied at {scope} scope", scope)
        granted = self._first(lambda item: capability_class in item.capability_classes)
        if granted is None:
            return self._deny(
                "capability", capability_class, "no_grant", "the capability class is not granted at any scope",
                required_grant={"capability_classes": [capability_class]},
            )
        return PermissionDecision("capability", capability_class, True, "granted", "the capability class is granted", granted)

    def check_execution(self, execution_class: str) -> PermissionDecision:
        if execution_class not in EXECUTION_CLASSES:
            return self._deny("execution", "(unrecognised execution class)", "unknown_target", "the execution class is not recognised")
        scope = self._first(lambda item: execution_class in item.deny.execution_classes)
        if scope:
            return self._deny("execution", execution_class, "explicitly_denied", f"the execution class is denied at {scope} scope", scope)
        unmet = _execution_prerequisites().get(execution_class, "unrecognised execution class")
        if unmet is not None:
            return self._deny("execution", execution_class, "prerequisite_unmet", f"the execution class is unavailable: {unmet}")
        granted = self._first(lambda item: execution_class in item.execution_classes)
        if granted is None:
            return self._deny(
                "execution", execution_class, "no_grant", "the execution class is not granted at any scope",
                required_grant={"execution_classes": [execution_class]},
            )
        return PermissionDecision("execution", execution_class, True, "granted", "the execution class is granted", granted)


    def record(self) -> dict[str, Any]:
        """The grants in force, per scope, fingerprinted. Holds names and paths only."""
        body = {
            "version": PERMISSION_RECORD_VERSION,
            "scopes": {name: (None if item is None else item.model_dump(mode="json")) for name, item in self.scopes.items()},
            "local_only": any(item.local_only for _, item in self._present()),
        }
        return {**body, "fingerprint": canonical_fingerprint(body)}


@dataclass
class PermissionAuthorizer:
    """Runtime face of a policy: checks, records every decision, and raises ``PermissionDenied`` on refusal."""

    policy: PermissionPolicy
    decisions: list[PermissionDecision] = field(default_factory=list)

    def _keep(self, decision: PermissionDecision) -> PermissionDecision:
        self.decisions.append(decision)
        return decision

    def authorize_model_call(self, identity: Any, value: Any) -> PermissionDecision:
        """Check a model call by the provider's identity and the data classes its input carries."""
        provider = getattr(identity, "provider", None)
        locality = getattr(identity, "locality", None)
        classes, unknown = classify_model_input(value)
        if unknown:
            target = provider if isinstance(provider, str) and provider in self.policy.providers else "(undeclared provider)"
            return self._keep(
                PermissionDecision(
                    "model_call", target, False, "unclassified_data",
                    f"the input carries data ARC cannot classify ({', '.join(unknown)}); nothing was sent",
                    data_classes=classes,
                )
            )
        return self._keep(self.policy.check_model_call(provider, classes, locality=locality))

    def check_model_call(self, provider: str, data_classes: Iterable[str], *, locality: str | None = None) -> PermissionDecision:
        return self._keep(self.policy.check_model_call(provider, data_classes, locality=locality))

    def check_literature_source(self, source: str, action: str) -> PermissionDecision:
        return self._keep(self.policy.check_literature_source(source, action))

    def check_dataset(self, identifier: str) -> PermissionDecision:
        return self._keep(self.policy.check_dataset(identifier))

    def check_download(self, target: str) -> PermissionDecision:
        return self._keep(self.policy.check_download(target))

    def check_capability(self, capability_class: str) -> PermissionDecision:
        return self._keep(self.policy.check_capability(capability_class))

    def check_execution(self, execution_class: str) -> PermissionDecision:
        return self._keep(self.policy.check_execution(execution_class))

    @staticmethod
    def require(decision: PermissionDecision) -> PermissionDecision:
        if not decision.allowed:
            raise PermissionDenied(decision)
        return decision

    def record(self) -> dict[str, Any]:
        """Effective grants, every decision in order, and the approvals still needed. No data values."""
        pending: list[dict[str, Any]] = []
        for decision in self.decisions:
            request = decision.approval_request()
            if request is not None and request not in pending:
                pending.append(request)
        return {
            "grants": self.policy.record(),
            "decisions": [decision.describe() for decision in self.decisions],
            "pending_approvals": pending,
        }
