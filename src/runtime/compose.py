"""Compose one local research runtime from a validated workspace.

Environment-specific objects (scripted answers, a tool registry, a credential
store, caller-supplied manifests) are arguments. Routes, model names, grants
and prices come only from the workspace. A missing script, context window or
credential reference fails here; nothing is substituted.

One run shares one ``BudgetManager``, one authorizer and one event recorder.
The run row is written by ``ResearchEntryPoint`` before the graph's first model
or tool call. Credentials are resolved by the provider after permission and
budget admission, not while this module builds the provider.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agents.method_stage import MethodStageConfig
from agents.research_intake import ResearchEntryPoint
from budget.manager import BudgetManager, RunBudget
from budget.pricing import PriceTable
from capabilities import CapabilityManifest, check_manifest_permissions, validate_capability_manifest
from config.workspace import Workspace, WorkspaceConfig, capability_class, load_workspace
from credentials import CredentialResolver, install_log_redaction, select_credential_store
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.workspace_store import WorkspaceStore, open_workspace_store
from providers.anthropic import anthropic_provider_from_config
from providers.base import ModelIdentity, ModelProvider
from providers.gemini import gemini_provider_from_config
from providers.openai_compatible import provider_from_config
from providers.routing import ModelRouter, RoutedModel
from providers.scripted import ScriptedModelProvider
from tools.executor import ToolDependencies, ToolExecutor

_EXPLICIT_GRAPH_LIMITS = frozenset({"max_refinement_rounds", "max_refinement_tasks"})
_BUDGET_GRAPH_KEYS = _EXPLICIT_GRAPH_LIMITS | frozenset(
    {"max_task_attempts", "max_refinement_planning_attempts", "max_stalls"}
)


class RuntimeCompositionError(ValueError):
    """The workspace cannot be composed. ``field`` names the configuration that failed, when there is one."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(message)
        self.field = field


@dataclass
class PreparedRun:
    """One new run: a shared budget, the routed model, the executor and the entry point."""

    runtime: ResearchRuntime
    run_id: str
    budget: BudgetManager
    events: Any
    router: ModelRouter
    model: RoutedModel
    executor: ToolExecutor | None
    entry: ResearchEntryPoint
    persistence: Any
    providers: dict[tuple[str, str], ModelProvider]

    def submit(self, raw: Any, *, source: str = "caller") -> dict[str, Any]:
        """Validate and investigate ``raw``. The run row is stored before the first call."""
        return self.entry.submit(raw, source=source, run_id=self.run_id)


@dataclass
class ResumedRun:
    """A resumed run and the budget restored for it. Providers were not called while restoring."""

    runtime: ResearchRuntime
    run_id: str
    result: dict[str, Any]
    budget: BudgetManager
    events: Any
    providers: dict[tuple[str, str], ModelProvider]
    executor: ToolExecutor | None


@dataclass
class ResearchRuntime:
    """Shared, run-independent pieces of one workspace. A run binds its own budget."""

    workspace: Workspace
    store: WorkspaceStore
    policy: PermissionPolicy
    authorizer: PermissionAuthorizer
    prices: PriceTable
    contract: RunBudget
    credential_resolver: CredentialResolver | None
    manifests: tuple[CapabilityManifest, ...]
    manifest_decisions: tuple[tuple[Any, ...], ...]
    tool_registry: dict[str, Any] | None
    tool_dependencies: ToolDependencies
    computation_domains: frozenset[str]
    method_capabilities: tuple[MethodStageConfig, ...]
    require_approval: bool
    evidence_judgement: bool
    graph_options: dict[str, Any]
    _scripts: dict[tuple[str, str], list[Any]] = field(repr=False)
    _targets: dict[tuple[str, str], tuple[int | None, int | None]] = field(repr=False)
    domain_runners: tuple[Any, ...] = ()

    def prepare_run(
        self,
        run_id: str | None = None,
        *,
        clock: Callable[[], float] | None = None,
        authorizer: PermissionAuthorizer | None = None,
        cancellation: Any = None,
        authorization_journal: Any = None,
        explicit_authorization: Any = None,
    ) -> PreparedRun:
        """Bind one budget and one recorder. Does not call a model or resolve a credential.

        ``authorizer`` defaults to the runtime's authorizer. A run manager passes a
        new authorizer per run so decision logs stay isolated; the policy is the
        workspace policy either way. ``cancellation`` is checked by the graph at
        node boundaries.
        """
        run_id = run_id or f"run-{uuid.uuid4().hex[:16]}"
        authorizer = self.authorizer if authorizer is None else authorizer
        events = self.store.events(run_id)
        budget = BudgetManager(self.contract, prices=self.prices, events=events, clock=clock or time.monotonic)
        providers = self._build_providers(authorizer)
        router = ModelRouter(self.workspace.config, providers.values(), budget=budget, authorizer=authorizer, events=events)
        model = RoutedModel(router)
        executor = self._executor(budget, events, authorizer)
        persistence = self.store.persistence(permissions=self.policy.record())
        graph_options = dict(self.graph_options)
        graph_options["workspace_root"] = str(self.workspace.root)
        # ExecutionGrant is consumed by ExperimentSession (approve-execution), not
        # merged into research-graph options at compile time.
        entry = self._entry(
            model,
            executor,
            persistence,
            budget,
            events,
            authorizer,
            cancellation,
            authorization_journal,
            explicit_authorization,
            graph_options=graph_options,
        )
        return PreparedRun(
            runtime=self,
            run_id=run_id,
            budget=budget,
            events=events,
            router=router,
            model=model,
            executor=executor,
            entry=entry,
            persistence=persistence,
            providers=providers,
        )

    def resume_run(
        self,
        run_id: str,
        checkpoint_id: str,
        manifest_fingerprint: str,
        decision: dict[str, Any] | None = None,
        *,
        clock: Callable[[], float] | None = None,
        authorizer: PermissionAuthorizer | None = None,
    ) -> ResumedRun:
        """Restore the run's budget from its persisted events and continue, or stop when it cannot."""
        authorizer = self.authorizer if authorizer is None else authorizer
        recorded = self.store.repository.list_events(run_id)
        events = self.store.events(run_id)
        budget = BudgetManager.restore(
            self.contract,
            recorded,
            prices=self.prices,
            recorder=events,
            clock=clock or time.monotonic,
        )
        providers = self._build_providers(authorizer)
        ModelRouter(self.workspace.config, providers.values(), budget=budget, authorizer=authorizer, events=events)
        executor = self._executor(budget, events, authorizer)
        persistence = self.store.persistence(permissions=self.policy.record())
        result = persistence.resume_persisted(
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            manifest_fingerprint=manifest_fingerprint,
            decision=decision,
            executor=executor,
            budget=budget,
        )
        return ResumedRun(
            runtime=self,
            run_id=run_id,
            result=result,
            budget=budget,
            events=events,
            providers=providers,
            executor=executor,
        )

    def close(self) -> None:
        self.store.close()

    def _executor(self, budget: BudgetManager, events: Any, authorizer: PermissionAuthorizer) -> ToolExecutor | None:
        if self.tool_registry is None:
            return None
        from runtime.scholarly import with_scholarly_dependencies

        dependencies = with_scholarly_dependencies(
            self.tool_dependencies,
            authorizer=authorizer,
            events=events,
            workspace_root=self.workspace.root,
        )
        return ToolExecutor(
            dependencies,
            registry=self.tool_registry,
            authorizer=authorizer,
            events=events,
            budget=budget,
        )

    def _entry(
        self,
        model: RoutedModel,
        executor: ToolExecutor | None,
        persistence: Any,
        budget: BudgetManager,
        events: Any,
        authorizer: PermissionAuthorizer,
        cancellation: Any,
        authorization_journal: Any = None,
        explicit_authorization: Any = None,
        graph_options: dict[str, Any] | None = None,
    ) -> ResearchEntryPoint:
        return ResearchEntryPoint(
            adapter=model,
            executor=executor,
            computation_domains=self.computation_domains,
            method_capabilities=self.method_capabilities,
            checkpoint_store=self.store.checkpoint_store(),
            persistence=persistence,
            require_approval=self.require_approval,
            evidence_judgement=self.evidence_judgement,
            max_refinement_rounds=self.contract.refinement.max_rounds,
            max_refinement_tasks=self.contract.refinement.max_tasks,
            graph_options=dict(self.graph_options if graph_options is None else graph_options),
            permissions=authorizer,
            budget=budget,
            events=events,
            cancellation=cancellation,
            authorization_journal=authorization_journal,
            explicit_authorization=explicit_authorization,
            domain_runners=self.domain_runners,
        )

    def _build_providers(self, authorizer: PermissionAuthorizer | None = None) -> dict[tuple[str, str], ModelProvider]:
        authorizer = self.authorizer if authorizer is None else authorizer
        config = self.workspace.config
        built: dict[tuple[str, str], ModelProvider] = {}
        for key, (context_length, max_output_tokens) in self._targets.items():
            name, model = key
            declared = config.providers[name]
            if declared.kind == "scripted":
                provider: ModelProvider = ScriptedModelProvider(
                    list(self._scripts[key]),
                    identity=ModelIdentity(
                        provider=name,
                        kind="scripted",
                        model=model,
                        locality=declared.locality,
                        context_length=context_length,
                    ),
                    authorizer=authorizer,
                    max_output_tokens=max_output_tokens,
                )
            elif declared.kind == "openai_compatible":
                provider = provider_from_config(
                    name,
                    declared,
                    model=model,
                    credentials=self.credential_resolver if declared.credential is not None else None,
                    authorizer=authorizer,
                    context_length=context_length,
                    max_output_tokens=max_output_tokens,
                )
            elif declared.kind == "anthropic":
                provider = anthropic_provider_from_config(
                    name,
                    declared,
                    model=model,
                    credentials=self.credential_resolver if declared.credential is not None else None,
                    authorizer=authorizer,
                    context_length=context_length,
                    max_output_tokens=max_output_tokens,
                )
            elif declared.kind == "gemini":
                provider = gemini_provider_from_config(
                    name,
                    declared,
                    model=model,
                    credentials=self.credential_resolver if declared.credential is not None else None,
                    authorizer=authorizer,
                    context_length=context_length,
                    max_output_tokens=max_output_tokens,
                )
            else:
                raise RuntimeCompositionError(
                    f"provider {name!r} has unsupported kind {declared.kind!r}; "
                    "refusing to fall through to openai_compatible",
                    field=f"providers.{name}.kind",
                )
            built[key] = provider
        return built


def compose_runtime(
    workspace: Workspace | str | Path,
    *,
    scripts: Mapping[tuple[str, str], Iterable[Any]] | None = None,
    tool_registry: dict[str, Any] | None = None,
    tool_dependencies: ToolDependencies | None = None,
    manifests: Iterable[Any] | None = None,
    credential_store: Any | None = None,
    allow_file_fallback: bool = False,
    credential_directory: Path | str | None = None,
    method_capabilities: Iterable[MethodStageConfig] = (),
    require_approval: bool = True,
    evidence_judgement: bool = True,
    graph_options: Mapping[str, Any] | None = None,
    create_store: bool = True,
) -> ResearchRuntime:
    """Open ``workspace`` and assemble the runtime. Installing log redaction is the first step."""
    install_log_redaction()
    opened = workspace if isinstance(workspace, Workspace) else load_workspace(workspace)
    config = opened.config
    options = dict(graph_options or {})
    conflict = _BUDGET_GRAPH_KEYS & set(options)
    if conflict:
        raise RuntimeCompositionError(
            "refinement limits come from the workspace budget; remove "
            + ", ".join(sorted(conflict))
            + " from graph_options"
        )
    policy = PermissionPolicy(config)
    authorizer = PermissionAuthorizer(policy)
    checked = _manifests(manifests, policy)
    targets = _route_targets(config)
    scripted = _scripts(scripts, config, targets)
    domains, methods = _capabilities(config, tuple(method_capabilities))
    if "literature_review" in config.capabilities.enabled and tool_registry is None:
        from tools.registry import TOOLS_REGISTRY

        tool_registry = TOOLS_REGISTRY
    if tool_registry is not None and "literature_review" not in config.capabilities.enabled:
        raise RuntimeCompositionError(
            "a tool registry was supplied but literature_review is not enabled",
            field="capabilities.enabled",
        )
    resolver = _resolver(
        config,
        targets,
        credential_store=credential_store,
        allow_file_fallback=allow_file_fallback,
        credential_directory=credential_directory,
        workspace_root=opened.root,
    )
    store = open_workspace_store(opened, create=create_store)
    runners = _domain_runners(domains, store)
    contract = RunBudget.from_config(config.budgets)
    budget_options = {key: value for key, value in contract.graph_options().items() if key not in _EXPLICIT_GRAPH_LIMITS}
    return ResearchRuntime(
        workspace=opened,
        store=store,
        policy=policy,
        authorizer=authorizer,
        prices=PriceTable.from_config(config),
        contract=contract,
        credential_resolver=resolver,
        manifests=tuple(item[0] for item in checked),
        manifest_decisions=tuple(tuple(item[1]) for item in checked),
        tool_registry=tool_registry,
        tool_dependencies=tool_dependencies or ToolDependencies(),
        computation_domains=domains,
        method_capabilities=methods,
        require_approval=require_approval,
        evidence_judgement=evidence_judgement,
        graph_options={**budget_options, **options},
        domain_runners=runners,
        _scripts=scripted,
        _targets=targets,
    )


def _manifests(documents: Iterable[Any] | None, policy: PermissionPolicy) -> list[tuple[CapabilityManifest, list[Any]]]:
    checked = []
    for document in documents or ():
        manifest = document if isinstance(document, CapabilityManifest) else validate_capability_manifest(document)
        checked.append((manifest, check_manifest_permissions(manifest, policy)))
    return checked


def _route_targets(config: WorkspaceConfig) -> dict[tuple[str, str], tuple[int | None, int | None]]:
    grouped: dict[tuple[str, str], list[tuple[str, Any]]] = {}
    for role, route in config.routing.items():
        for target in (route, *route.fallbacks, *route.escalation):
            grouped.setdefault((target.provider, target.model), []).append((role, target))
    limits: dict[tuple[str, str], tuple[int | None, int | None]] = {}
    for key, uses in grouped.items():
        label = f"{key[0]}/{key[1]}"
        context = _one(uses, "context_length", label)
        if context is None:
            role = uses[0][0]
            raise RuntimeCompositionError(
                f"{label} has no context_length; the budget gate does not assume a context window",
                field=f"routing.{role}.context_length",
            )
        limits[key] = (context, _one(uses, "max_output_tokens", label))
    return limits


def _one(uses: list[tuple[str, Any]], attribute: str, label: str) -> int | None:
    values = [getattr(target, attribute) for _, target in uses]
    present = [value for value in values if value is not None]
    if any(value != present[0] for value in present):
        raise RuntimeCompositionError(f"{label} declares conflicting {attribute} values")
    return present[0] if present else None


def _scripts(
    scripts: Mapping[tuple[str, str], Iterable[Any]] | None,
    config: WorkspaceConfig,
    targets: Mapping[tuple[str, str], Any],
) -> dict[tuple[str, str], list[Any]]:
    normalized: dict[tuple[str, str], list[Any]] = {}
    for key, entries in (scripts or {}).items():
        if not (isinstance(key, tuple) and len(key) == 2 and all(isinstance(part, str) for part in key)):
            raise RuntimeCompositionError("scripts are keyed by (provider, model) for a declared route")
        if key not in targets:
            raise RuntimeCompositionError(
                f"script for {key[0]}/{key[1]} does not match a configured route; no model was added",
                field="routing",
            )
        if config.providers[key[0]].kind != "scripted":
            raise RuntimeCompositionError(
                f"{key[0]}/{key[1]} is {config.providers[key[0]].kind}; a script cannot replace it",
                field=f"providers.{key[0]}",
            )
        normalized[key] = list(entries)
    for key in targets:
        declared = config.providers[key[0]]
        if declared.kind == "scripted" and key not in normalized:
            raise RuntimeCompositionError(
                f"{key[0]}/{key[1]} is scripted but no script was supplied for that model",
                field=f"routing.{key[0]}",
            )
    return normalized


def _domain_runners(domains: frozenset[str], store: Any) -> tuple[Any, ...]:
    """Composition-owned fixtures. The research graph does not import them."""
    runners: list[Any] = []
    if "molecular" in domains:
        from science.molecular_fixture import molecular_runner

        runners.append(molecular_runner(store))
    return tuple(runners)


def _capabilities(
    config: WorkspaceConfig, methods: tuple[MethodStageConfig, ...]
) -> tuple[frozenset[str], tuple[MethodStageConfig, ...]]:
    if any(not isinstance(item, MethodStageConfig) for item in methods):
        raise RuntimeCompositionError("method_capabilities must be MethodStageConfig instances")
    supplied = {f"method_development:{item.capability.domain}:{item.capability.representation}": item for item in methods}
    domains: set[str] = set()
    for identifier in config.capabilities.enabled:
        kind = capability_class(identifier)
        if kind == "computation":
            domains.add(identifier.split(":", 1)[1])
        elif kind == "method_development" and identifier not in supplied:
            raise RuntimeCompositionError(
                f"{identifier} is enabled but no matching method stage was supplied",
                field="capabilities.enabled",
            )
    unknown = [name for name in supplied if name not in config.capabilities.enabled]
    if unknown:
        raise RuntimeCompositionError(
            "method stages were supplied for capabilities the workspace does not enable: " + ", ".join(sorted(unknown)),
            field="capabilities.enabled",
        )
    ordered = tuple(supplied[name] for name in config.capabilities.enabled if name in supplied)
    return frozenset(domains), ordered


def _resolver(
    config: WorkspaceConfig,
    targets: Mapping[tuple[str, str], Any],
    *,
    credential_store: Any,
    allow_file_fallback: bool,
    credential_directory: Path | str | None,
    workspace_root: Path,
) -> CredentialResolver | None:
    needs_store = False
    for provider, _model in targets:
        declared = config.providers[provider]
        if declared.kind == "openai_compatible" and declared.credential is not None:
            needs_store = True
    if not needs_store:
        return None
    if credential_store is None:
        credential_store = select_credential_store(
            allow_file_fallback=allow_file_fallback,
            directory=credential_directory,
            exclude=(workspace_root,),
        ).store
    return CredentialResolver(credential_store)
