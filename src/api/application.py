"""Local application services behind the HTTP API.

Handlers validate and call these methods. Research work goes through
``RunManager`` and the workspace runtime. Method development is reached only
when that runtime's graph calls ``run_method_stage``. This module does not
call ``develop_methods`` or ``reproduce``.

See ``api.product_boundary`` for the shared product-edge refusal catalog and
for the explicit limitation that a direct Python import can still bypass
Policy A until an owner-approved protocol change guards the engine.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
import os
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agents.research_intake import ResearchProblem
from config.workspace import (
    CONFIG_FILENAME,
    WorkspaceConfigError,
    WorkspaceError,
    WorkspaceExists,
    WorkspaceNotFound,
    init_workspace,
    load_workspace,
    validate_config,
)
from api.errors import ApiError
from api.stream import caught_up, events_after, format_sse, public_event
from credentials.management import CredentialManager, CredentialSubmission
from credentials.store import InMemoryCredentialStore, select_credential_store
from permissions.authorization import (
    AuthorizationJournal,
    AuthorizationRejected,
    ExplicitAuthorization,
    in_process_scope,
)
from persistence.errors import PayloadInvalid, PersistenceError, RecordNotFound
from persistence.models import TERMINAL_LIFECYCLES
from runtime.compose import RuntimeCompositionError, compose_runtime
from runtime.manager import RunManager, RunManagerError, RunStatus

_NAME = re.compile(r"^[a-z][a-z0-9-]{0,63}\Z")
_RUN = re.compile(r"^run-[a-z0-9]{8,32}\Z")
_ACTIVITIES = frozenset({"computation", "method_development"})


class ExecutionChoice(BaseModel):
    """A Policy A decision supplied with one run. It is not a verified identity."""

    model_config = ConfigDict(extra="forbid")

    principal: str
    decision: str
    activities: list[str] = Field(min_length=1)


class RunSubmission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    problem: ResearchProblem
    run_id: str | None = None
    execution: ExecutionChoice | None = None


class ApprovalBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action_id: str
    action_type: str
    decision: str
    decision_id: str


class ProjectBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    config: dict[str, Any] | None = None
    profile: str | None = None


class ExecutionApproveBody(BaseModel):
    """Fund an ExperimentSession via ExecutionGrant. Not a gate ApprovalBody."""

    model_config = ConfigDict(extra="forbid")

    approved_by: str = "operator.local"
    domains: list[str] = Field(
        default_factory=lambda: ["physics", "computer_science", "molecular"],
        min_length=1,
    )
    experiment_budget: int = Field(default=3, ge=1, le=100)
    max_spend_usd: float | None = Field(default=None, ge=0.0)
    start_session: bool = True
    lab_plan_id: str | None = None
    lab_plan: dict[str, Any] | None = None
    proposal_id: str | None = None
    step_approval: bool = False
    allow_adaptive_revise: bool = False
    allow_l3: bool = False
    allow_invented_code: bool | None = None
    invent_and_run_enabled: bool | None = None
    preferred_sandbox_worker: str = "fake"
    max_wall_s: int | None = Field(default=None, ge=1, le=3600)
    max_cpus: float | None = Field(default=None, gt=0.0, le=64.0)
    max_memory_mb: int | None = Field(default=None, ge=64, le=65536)
    max_egress: str | None = None
    shadow_mode: bool = False
    auto_redesign: bool = False
    resume: bool = False
    action_id: str | None = None
    action_type: str | None = None
    decision: str | None = None
    decision_id: str | None = None


class LabPlanProposeBody(BaseModel):
    """Invent a LabPlan + artifacts. Generate ≠ run; never starts execution."""

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(min_length=1, max_length=8000)
    domains: list[str] = Field(
        default_factory=lambda: ["physics", "computer_science"],
        min_length=1,
        max_length=16,
    )
    persist: bool = True


class CorpusBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    title: str | None = None


class ConversationCreateBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None


class ConversationBindBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    program_id: str = Field(min_length=1, max_length=64)


class ConversationMessageBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    start_run: bool = True
    entry_mode: str | None = None
    domain: str | None = None
    cost_mode: str | None = None
    execution: ExecutionChoice | None = None
                                                                       
    program_id: str | None = Field(default=None, max_length=64)
    plan_id: str | None = Field(default=None, max_length=64)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
                                                                                
    attachments: list[dict[str, Any]] | None = None
    source_refs: list[dict[str, Any]] | None = None
    source_scope: dict[str, Any] | None = None


class InterventionBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str
    run_id: str
    note: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    conversation_id: str | None = None
    pause_first: bool = True


def status_body(status: RunStatus) -> dict[str, Any]:
    return {
        "run_id": status.run_id,
        "state": status.state,
        "lifecycle": status.lifecycle,
        "stage": status.stage,
        "stop_reason": status.stop_reason,
        "checkpoint_id": status.checkpoint_id,
        "recoverable": status.recoverable,
        "recovery_error": status.recovery_error,
    }


class LocalApplication:
    """One process, one projects directory, one run manager per opened workspace."""

    def __init__(
        self,
        root: Path,
        *,
        scripts: Mapping[tuple[str, str], Iterable[Any]] | None = None,
        tool_registry: dict[str, Any] | None = None,
        tool_dependencies: Any = None,
        method_capabilities: Iterable[Any] = (),
        credential_manager: CredentialManager | None = None,
        connectivity_probe: Any = None,
        require_approval: bool = False,
        evidence_judgement: bool = False,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._scripts = dict(scripts or {})
        self._tools = tool_registry
        self._tool_dependencies = tool_dependencies
        self._methods = tuple(method_capabilities)
        self.credentials = credential_manager or self._default_credential_manager(self.root)
        self._probe = connectivity_probe
        self._require_approval = require_approval
        self._evidence = evidence_judgement
        self._managers: dict[str, RunManager] = {}
                                                                                           
        self._runtime_adapters: dict[str, Any] = {}
                                                                                
                                                                                     
        self._program_stores: dict[str, Any] = {}
        self._claim_stores: dict[str, Any] = {}
        self._evidence_stores: dict[str, Any] = {}
        self._verification_task_services: dict[str, Any] = {}
        self._verification_result_stores: dict[str, Any] = {}
        self._independence_stores: dict[str, Any] = {}
        self._verification_decision_services: dict[str, Any] = {}
        self._composition = threading.Lock()
        self._accepting = True

    @property
    def accepting(self) -> bool:
        return self._accepting

    @property
    def workspace_root(self) -> Path:
        """Projects root directory (C1/C2 and Program-scoped API helpers)."""
        return self.root

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "bind": "127.0.0.1", "accepting": self._accepting}

    def ready(self) -> dict[str, Any]:
        return {"ready": self._accepting, "projects": len(self.list_projects())}

    def list_projects(self) -> list[dict[str, Any]]:
        found = []
        for path in sorted(self.root.iterdir()) if self.root.is_dir() else []:
            if path.is_dir() and (path / CONFIG_FILENAME).is_file() and _NAME.fullmatch(path.name):
                found.append(self._project_summary(path.name))
        return found

    def create_project(self, raw: object) -> dict[str, Any]:
        body = _model(ProjectBody, raw)
        if _NAME.fullmatch(body.name) is None:
            raise _invalid("name")
        from config.lab_profile import (
            invent_lab_profile_config,
            is_invent_lab_profile,
            is_lab_profile,
            lab_profile_config,
            seed_invent_lab_workspace,
        )

        config = None
        if body.config is not None and body.profile is not None:
            raise _invalid("profile")
        if body.config is not None:
            try:
                config = validate_config(body.config)
            except WorkspaceConfigError as exc:
                raise _config_error(exc) from exc
        elif is_invent_lab_profile(body.profile):
            try:
                config = validate_config(invent_lab_profile_config())
            except WorkspaceConfigError as exc:
                raise _config_error(exc) from exc
        elif is_lab_profile(body.profile):
            try:
                config = validate_config(lab_profile_config())
            except WorkspaceConfigError as exc:
                raise _config_error(exc) from exc
        elif body.profile is not None:
            raise _invalid("profile")
        try:
            init_workspace(self.root / body.name, config)
        except WorkspaceExists as exc:
            raise _conflict("project_exists", str(exc)) from exc
        except WorkspaceError as exc:
            raise _invalid_message(str(exc)) from exc
        summary = self._project_summary(body.name)
        if is_invent_lab_profile(body.profile):
            seed_invent_lab_workspace(self.root / body.name)
            summary["profile"] = "invent-lab"
            summary["invent_and_run_enabled"] = True
        elif is_lab_profile(body.profile):
            summary["profile"] = "lab"
        return summary

    def open_project(self, name: str) -> dict[str, Any]:
        self._workspace(name)
        return self._project_summary(name)

    def capabilities(self, name: str) -> dict[str, Any]:
        workspace = self._workspace(name)
        enabled = list(workspace.config.capabilities.enabled)
        manifests: list[dict[str, Any]] = []
        try:
            runtime = self._runtime(name)
            manifests = [
                {
                    "id": item.id,
                    "version": item.version,
                    "title": item.title,
                    "capability_class": item.capability_class,
                }
                for item in runtime.manifests
            ]
        except ApiError as exc:
            if exc.code != "not_runnable":
                raise
        return {"project": name, "enabled": enabled, "manifests": manifests}

    def providers(self, name: str) -> dict[str, Any]:
        from providers.connectivity import describe_providers

        config = self._workspace(name).config
        return {"project": name, "providers": describe_providers(config, self._credential_state, None)}

    def test_provider(self, name: str, provider_name: str) -> dict[str, Any]:
        from credentials.store import CredentialResolver
        from providers.connectivity import describe_provider, models_for
        from providers.probe import OpenAICompatibleConnectivityProbe

        config = self._workspace(name).config
        provider = config.providers.get(provider_name)
        if provider is None:
            raise _missing("unknown_provider")
        probe = self._probe
        if probe is None:
            probe = OpenAICompatibleConnectivityProbe(config.providers, CredentialResolver(self.credentials._store))
        view = describe_provider(
            provider_name,
            provider,
            granted=provider_name in set(config.permissions.providers),
            credential_configured=True if provider.credential is None else self._credential_state(provider.credential),
            models=models_for(config, provider_name),
            probe=probe,
        )
        return {"project": name, "provider": view}

    def save_provider(self, name: str, provider_name: str, raw: object) -> dict[str, Any]:
        from api.workspace_settings import replace_provider

        workspace = self._workspace(name)
        try:
            updated = replace_provider(workspace.config, provider_name, raw)
        except WorkspaceConfigError as exc:
            raise _config_error(exc) from exc
        self._write_config(name, updated)
        return self.providers(name)

    def save_route(self, name: str, raw: object) -> dict[str, Any]:
        from api.workspace_settings import replace_route

        workspace = self._workspace(name)
        try:
            updated = replace_route(workspace.config, raw)
        except WorkspaceConfigError as exc:
            raise _config_error(exc) from exc
        self._write_config(name, updated)
        return self.workspace_settings(name)

    def save_capabilities(self, name: str, raw: object) -> dict[str, Any]:
        from api.workspace_settings import replace_capabilities

        workspace = self._workspace(name)
        try:
            updated = replace_capabilities(workspace.config, raw)
        except WorkspaceConfigError as exc:
            raise _config_error(exc) from exc
        self._write_config(name, updated)
        return self.workspace_settings(name)

    def save_literature_grants(self, name: str, raw: object) -> dict[str, Any]:
        from api.workspace_settings import replace_literature_grants

        workspace = self._workspace(name)
        try:
            updated = replace_literature_grants(workspace.config, raw)
        except WorkspaceConfigError as exc:
            raise _config_error(exc) from exc
        self._write_config(name, updated)
        with self._composition:
            self._managers.pop(name, None)
            self._runtime_adapters.pop(name, None)
        return self.workspace_settings(name)

    def scholarly_search(self, name: str, raw: object) -> dict[str, Any]:
        """Run federated scholarly search when literature sources are granted."""
        from permissions import PermissionAuthorizer, PermissionPolicy
        from runtime.scholarly import build_connector_fabric, load_workspace_flags

        body = raw if isinstance(raw, dict) else {}
        query = body.get("query") if isinstance(body.get("query"), str) else ""
        query = query.strip()
        if not query:
            raise _invalid("query")
        limit_raw = body.get("limit", 5)
        if isinstance(limit_raw, bool) or not isinstance(limit_raw, int) or limit_raw < 1 or limit_raw > 10:
            raise _invalid("limit")
        workspace = self._workspace(name)
        sources = list(workspace.config.permissions.literature_sources)
        if not sources:
            return {
                "project": name,
                "ok": False,
                "found": False,
                "status": "refused",
                "code": "no_grant",
                "query": query,
                "results": [],
                "papers": [],
                "enabled_connectors": [],
                "network_used": False,
                "message": (
                    "No literature_sources granted. Enable arxiv, openalex, and/or crossref "
                    "under Settings before searching online."
                ),
            }
        policy = PermissionPolicy(workspace.config)
        authorizer = PermissionAuthorizer(policy)
        flags = load_workspace_flags(workspace.root)
        fabric = build_connector_fabric(
            authorizer=authorizer,
            workspace_root=workspace.root,
            flags=flags,
        )
        result = fabric.federated_search(query, limit_per_connector=limit_raw)
        return {
            "project": name,
            "query": query,
            "ok": bool(result.get("ok", True)),
            "found": bool(result.get("found")),
            "status": result.get("status"),
            "code": result.get("code"),
            "message": result.get("message"),
            "results": list(result.get("results") or []),
            "papers": list(result.get("papers") or []),
            "enabled_connectors": list(result.get("enabled_connectors") or sources),
            "network_used": bool(result.get("network_used")),
            "live_gate": result.get("live_gate"),
            "coverage_notes": list(result.get("coverage_notes") or []),
            "absence_meaning": result.get("absence_meaning"),
            "dedupe": result.get("dedupe"),
        }

    def workspace_settings(self, name: str) -> dict[str, Any]:
        from api.workspace_settings import public_settings

        config = self._workspace(name).config
        return public_settings(name, config, self.providers(name)["providers"])

    def budget_settings(self, name: str) -> dict[str, Any]:
        from api.settings_budgets import public_budget_settings

        config = self._workspace(name).config
        return {"project": name, **public_budget_settings(config)}

    def save_budgets(self, name: str, raw: object) -> dict[str, Any]:
        from api.settings_budgets import public_budget_settings, replace_budgets
        from config.workspace import WorkspaceConfigError

        workspace = self._workspace(name)
        try:
            updated = replace_budgets(workspace.config, raw)
        except WorkspaceConfigError as exc:
            raise _config_error(exc) from exc
        self._write_config(name, updated)
        with self._composition:
            self._managers.pop(name, None)
            self._runtime_adapters.pop(name, None)
        return {"project": name, **public_budget_settings(updated)}

    def corpus_upload(
        self, name: str, body: bytes, content_type: str | None
    ) -> dict[str, Any]:
        from api.corpus_upload import handle_corpus_upload

        return handle_corpus_upload(
            project=name,
            body=body if isinstance(body, (bytes, bytearray)) else b"",
            content_type=content_type,
            corpus_factory=self._corpus,
        )

    def corpus_documents(self, name: str) -> dict[str, Any]:
        self._workspace(name)
        corpus = self._corpus(name)
        documents = corpus.list_documents()
        passage_sum = 0
        for row in documents:
            count = row.get("chunk_count")
            if isinstance(count, int) and count > 0:
                passage_sum += count
        catalog_passages = None
        catalog_path = self._workspace(name).root / "corpus" / "chunk_catalog.jsonl"
        if catalog_path.is_file():
            try:
                catalog_passages = sum(
                    1
                    for line in catalog_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
            except OSError:
                catalog_passages = None
        return {
            "project": name,
            "documents": documents,
            "document_count": len(documents),
            "indexed_passage_count": passage_sum,
            "catalog_passage_count": catalog_passages,
        }

    def corpus_register(self, name: str, raw: object) -> dict[str, Any]:
        body = _model(CorpusBody, raw)
        try:
            record = self._corpus(name).register_document(body.path, title=body.title)
        except Exception as exc:
            raise _corpus(exc) from exc
        return {"project": name, "document": _public_record(record)}

    def corpus_remove(self, name: str, document_id: str) -> dict[str, Any]:
        try:
            record = self._corpus(name).remove(document_id)
        except Exception as exc:
            raise _corpus(exc) from exc
        return {"project": name, "document": _public_record(record)}

    def corpus_search(self, name: str, query: str) -> dict[str, Any]:
        try:
            found = self._corpus(name).search(query)
        except Exception as exc:
            raise _corpus(exc) from exc
        results = found.get("results") if isinstance(found, dict) else []
        return {
            "project": name,
            "status": found.get("status") if isinstance(found, dict) else "empty",
            "results": [_public_hit(item) for item in results] if isinstance(results, list) else [],
        }

    def start_run(self, name: str, raw: object) -> dict[str, Any]:
        body = _model(RunSubmission, raw)
        run_id = body.run_id or f"run-{uuid.uuid4().hex[:16]}"
        if _RUN.fullmatch(run_id) is None:
            raise _invalid("run_id")
        manager = self._manager(name)
        journal, explicit = self._execution(name, body, run_id)
        try:
            status = manager.start(
                body.problem.model_dump(mode="json"),
                run_id=run_id,
                authorization_journal=journal,
                explicit_authorization=explicit,
            )
        except RunManagerError as exc:
            raise _manager(exc) from exc
        return status_body(status)

    def _conversations(self, name: str) -> Any:
        from conversations.store import ConversationStore

        return ConversationStore(self._workspace(name).root)

    def list_conversations(self, name: str) -> dict[str, Any]:
        self._workspace(name)
        return {"project": name, "conversations": self._conversations(name).list()}

    def create_conversation(self, name: str, raw: object) -> dict[str, Any]:
        body = _model(ConversationCreateBody, raw if raw is not None else {})
        self._workspace(name)
        thread = self._conversations(name).create(title=body.title)
        return {"project": name, "conversation": thread}

    def get_conversation(self, name: str, conversation_id: str) -> dict[str, Any]:
        from conversations.store import ConversationError

        self._workspace(name)
        try:
            thread = self._conversations(name).get(conversation_id)
        except ConversationError as exc:
            raise _conversation_error(exc) from exc
        return {"project": name, "conversation": thread}

    def delete_conversation(self, name: str, conversation_id: str) -> dict[str, Any]:
        from conversations.store import ConversationError

        self._workspace(name)
        try:
            self._conversations(name).delete(conversation_id, allow_nonempty=False)
        except ConversationError as exc:
            raise _conversation_error(exc) from exc
        return {"project": name, "deleted": conversation_id}

    def bind_conversation_program(
        self, name: str, conversation_id: str, raw: object
    ) -> dict[str, Any]:
        """Explicitly bind a conversation to a Program (once). Does not infer history."""
        from conversations.store import ConversationError

        body = _model(ConversationBindBody, raw if raw is not None else {})
        self._workspace(name)
        try:
            thread = self._conversations(name).bind_program(conversation_id, body.program_id)
        except ConversationError as exc:
            raise _conversation_error(exc) from exc
        return {"project": name, "conversation": thread}

    def corpus_document(self, name: str, document_id: str) -> dict[str, Any]:
        """Inspect one indexed corpus document including chunk metadata/text policy."""
        from ingestion.local_corpus import CorpusError

        self._workspace(name)
        try:
            record = self._corpus(name).inspect(document_id)
        except CorpusError as exc:
            raise _corpus(exc) from exc
        return {"project": name, "document": record}

    def post_conversation_message(self, name: str, conversation_id: str, raw: object) -> dict[str, Any]:
        """Persist a user chat turn, explain the plan, and optionally start a research run.

        When ``program_id`` is supplied, C1 intent assessment may route Architect
        plan/refinement/clarification/exploration turns through ChatArchitectService
        without replacing ordinary conversation or research-run formalisation.
        """
        from agents.chat_research import interpret_chat_message
        from agents.interventions import detect_intervention, explain_intervention
        from conversations.store import ConversationError

        body = _model(ConversationMessageBody, raw)
        store = self._conversations(name)
        try:
            thread = store.get(conversation_id)
        except ConversationError as exc:
            raise _conversation_error(exc) from exc

        active_run = thread.get("active_run_id") if isinstance(thread.get("active_run_id"), str) else None
        detected = detect_intervention(body.text) if active_run else None
        if detected is not None and active_run and self._interventions_enabled(name):
            try:
                user_msg = store.append_message(
                    conversation_id,
                    role="user",
                    text=body.text,
                    metadata={"intervention_intent": detected["intent"], "run_id": active_run},
                )
            except ConversationError as exc:
                raise _conversation_error(exc) from exc
            applied = self.apply_intervention(
                name,
                {
                    "intent": detected["intent"],
                    "run_id": active_run,
                    "note": detected.get("note"),
                    "payload": detected.get("payload") or {},
                    "conversation_id": conversation_id,
                    "pause_first": True,
                },
            )
            reply = explain_intervention(applied)
            try:
                assistant_msg = store.append_message(
                    conversation_id,
                    role="assistant",
                    text=reply,
                    metadata={
                        "intervention_id": (applied.get("intervention") or {}).get("intervention_id"),
                        "intent": detected["intent"],
                        "run_id": active_run,
                        "branch_id": (applied.get("intervention") or {}).get("branch_id"),
                    },
                )
            except ConversationError as exc:
                raise _conversation_error(exc) from exc
            return {
                "project": name,
                "conversation": store.get(conversation_id),
                "user_message": user_msg,
                "assistant_message": assistant_msg,
                "reply": reply,
                "formalisation": None,
                "abstentions": [],
                "can_start_run": False,
                "run": applied.get("run"),
                "problem": None,
                "intervention": applied.get("intervention"),
                "branch": applied.get("branch"),
            }

                                                                                      
                                                                                         
        if body.program_id and not thread.get("program_id"):
            try:
                thread = store.bind_program(conversation_id, body.program_id)
            except ConversationError as exc:
                raise _conversation_error(exc) from exc

                                                                                         
        program_id = body.program_id or (
            thread.get("program_id") if isinstance(thread.get("program_id"), str) else None
        )
        if program_id:
            c1_result = self._maybe_c1_architect_turn(
                name,
                conversation_id,
                store,
                thread,
                body,
                program_id=program_id,
            )
            if c1_result is not None:
                return c1_result

        try:
            interpreted = interpret_chat_message(
                body.text,
                entry_mode=body.entry_mode,
                domain=body.domain,
            )
        except ValueError as exc:
            raise _invalid_message(str(exc)) from exc

        problem = interpreted["problem"]
        if body.cost_mode:
            problem = problem.model_copy(update={"cost_mode": body.cost_mode})
        user_meta: dict[str, Any] = {
            "entry_mode": interpreted.get("entry_mode"),
            "cost_mode": problem.cost_mode,
        }
        if body.attachments:
            user_meta["attachments"] = list(body.attachments)
        if body.source_refs:
            user_meta["source_refs"] = list(body.source_refs)
        if body.source_scope:
            user_meta["source_scope"] = dict(body.source_scope)
        try:
            user_msg = store.append_message(
                conversation_id,
                role="user",
                text=body.text,
                metadata=user_meta,
            )
        except ConversationError as exc:
            raise _conversation_error(exc) from exc

        run_status = None
        started = False
        if body.start_run and interpreted.get("can_start_run"):
            submission = RunSubmission(problem=problem, execution=body.execution)
            run_status = self.start_run(name, submission.model_dump(mode="json"))
            started = True
            store.set_active_run(conversation_id, run_status.get("run_id"))
            if run_status.get("run_id"):
                self._lineage(name).ensure_run_branch(run_id=str(run_status["run_id"]))

        assistant_meta: dict[str, Any] = {
            "entry_mode": interpreted.get("entry_mode"),
            "formalisation": interpreted.get("formalisation"),
            "abstentions": interpreted.get("abstentions"),
            "run_started": started,
        }
        if run_status is not None:
            assistant_meta["run_id"] = run_status.get("run_id")
        try:
            assistant_msg = store.append_message(
                conversation_id,
                role="assistant",
                text=str(interpreted.get("reply") or ""),
                metadata=assistant_meta,
            )
        except ConversationError as exc:
            raise _conversation_error(exc) from exc

        thread = store.get(conversation_id)
        return {
            "project": name,
            "conversation": thread,
            "user_message": user_msg,
            "assistant_message": assistant_msg,
            "reply": interpreted.get("reply"),
            "formalisation": interpreted.get("formalisation"),
            "abstentions": interpreted.get("abstentions"),
            "can_start_run": interpreted.get("can_start_run"),
            "run": run_status,
            "problem": problem.model_dump(mode="json"),
            "intervention": None,
            "branch": None,
        }

    def _maybe_c1_architect_turn(
        self,
        name: str,
        conversation_id: str,
        store: Any,
        thread: dict[str, Any],
        body: ConversationMessageBody,
        *,
        program_id: str,
    ) -> dict[str, Any] | None:
        """Route plan/refinement/clarification/exploration/unsupported intents via C1.

        Ordinary ``conversation`` intent returns None so the existing chat path runs.
        Never starts research runs or Attempts from Architect planning turns.
        """
        from conversations.store import ConversationError
        from programs.chat_architect import (
            INTENT_CONVERSATION,
            INTENT_CLARIFICATION_REQUIRED,
            INTENT_PLAN_REFINEMENT,
            INTENT_RESEARCH_EXPLORATION,
            INTENT_RESEARCH_PLAN_REQUEST,
            INTENT_UNSUPPORTED_ACTION,
            assess_chat_intent,
        )
        from programs.store import ProgramError

        refs = thread.get("resource_refs") if isinstance(thread.get("resource_refs"), dict) else {}
        prior_plan = body.plan_id or refs.get("architect_plan_id")
        intent = assess_chat_intent(
            body.text,
            has_prior_plan=bool(prior_plan),
            explicit_plan_id=body.plan_id,
        )
        if intent.get("intent") == INTENT_CONVERSATION:
            return None

        architect_intents = {
            INTENT_RESEARCH_PLAN_REQUEST,
            INTENT_PLAN_REFINEMENT,
            INTENT_CLARIFICATION_REQUIRED,
            INTENT_RESEARCH_EXPLORATION,
            INTENT_UNSUPPORTED_ACTION,
        }
        if intent.get("intent") not in architect_intents:
            return None

        try:
            store.bind_program(conversation_id, program_id)
        except ConversationError as exc:
            raise _conversation_error(exc) from exc

        try:
            user_msg = store.append_message(
                conversation_id,
                role="user",
                text=body.text,
                metadata={
                    "c1": True,
                    "program_id": program_id,
                    "intent": intent.get("intent"),
                },
            )
        except ConversationError as exc:
            raise _conversation_error(exc) from exc

        from api.chat_architect import _service

        service = _service(self, name)
        try:
            result = service.handle_turn(
                program_id,
                text=body.text,
                conversation_id=conversation_id,
                message_id=(user_msg or {}).get("message_id"),
                plan_id=body.plan_id or (str(prior_plan) if prior_plan else None),
                actor="operator.local",
                idempotency_key=body.idempotency_key,
            )
        except ProgramError as exc:
            from api.chat_architect import _err

            raise _err(exc) from exc

        proposal = result.get("proposal") if isinstance(result.get("proposal"), dict) else None
        objective = result.get("objective") if isinstance(result.get("objective"), dict) else None
        intent_body = result.get("intent") if isinstance(result.get("intent"), dict) else intent
        assistant_meta: dict[str, Any] = {
            "c1": True,
            "operation_id": result.get("operation_id"),
            "intent": (intent_body or {}).get("intent"),
            "plan_id": result.get("plan_id"),
            "plan_status": result.get("plan_status"),
            "status": result.get("status"),
            "program_id": program_id,
            "decision": result.get("decision"),
            "rationale": result.get("rationale"),
            "architect_proposal": proposal,
            "objective": objective,
            "resource_refs": result.get("resource_refs"),
            "revision_of": result.get("revision_of"),
            "approved": False,
            "armed": False,
            "verified": False,
        }
        try:
            assistant_msg = store.append_message(
                conversation_id,
                role="assistant",
                text=str(result.get("reply") or ""),
                metadata=assistant_meta,
            )
        except ConversationError as exc:
            raise _conversation_error(exc) from exc

        return {
            "project": name,
            "conversation": store.get(conversation_id),
            "user_message": user_msg,
            "assistant_message": assistant_msg,
            "reply": result.get("reply"),
            "formalisation": None,
            "abstentions": [],
            "can_start_run": False,
            "run": None,
            "problem": None,
            "intervention": None,
            "branch": None,
            "c1": {
                "operation_id": result.get("operation_id"),
                "intent": intent_body,
                "plan_id": result.get("plan_id"),
                "status": result.get("status"),
                "proposal": proposal,
                "objective": objective,
                "resource_refs": result.get("resource_refs"),
            },
        }

    def _lineage(self, name: str) -> Any:
        from lineage.store import LineageStore

        return LineageStore(self._workspace(name).root)

    def _interventions_enabled(self, name: str) -> bool:
        from contracts.feature_flags import load_flags_sidecar

        flags = load_flags_sidecar(self._workspace(name).root)
        return bool(flags.interventions_enabled)

    def get_lineage(self, name: str) -> dict[str, Any]:
        self._workspace(name)
        store = self._lineage(name)
        snap = store.snapshot()
        return {
            "project": name,
            "branches": snap.get("branches") or [],
            "nodes": snap.get("nodes") or [],
            "interventions": snap.get("interventions") or [],
        }

    def lab_shell(self, name: str) -> dict[str, Any]:
        """Renderer registry and mode badges for the unified interactive lab."""
        from lab.renderers import shell_catalog

        self._workspace(name)
        catalog = shell_catalog()
        return {"project": name, **catalog, "triggers_llm": False}

    def lab_demo(self, name: str) -> dict[str, Any]:
        """One viewport opening physics, molecule 3D, and ML curves without domain apps."""
        from lab.demo import build_unified_lab_demo

        self._workspace(name)
        return build_unified_lab_demo(project=name, include_cs=True)

    def lab_resim(self, name: str, raw: object) -> dict[str, Any]:
        """Resim control: parameter change → new physics panel (no LLM)."""
        from lab.demo import resim_physics_panel

        self._workspace(name)
        body = raw if isinstance(raw, dict) else {}
        acceleration = float(body.get("acceleration") or body.get("value") or 3.0)
        run_id = body.get("run_id") if isinstance(body.get("run_id"), str) else None
        return resim_physics_panel(project=name, acceleration=acceleration, run_id=run_id)

    def lab_viewport_resolve(self, name: str, raw: object) -> dict[str, Any]:
        """Resolve artifact/live-frame/output into a lab panel (no LLM)."""
        from lab.viewport_resolve import resolve_panel_request

        self._workspace(name)
        body = raw if isinstance(raw, dict) else {}
        result = resolve_panel_request(body)
        return {"project": name, **result}

    def list_branches(self, name: str) -> dict[str, Any]:
        self._workspace(name)
        return {"project": name, "branches": self._lineage(name).list_branches()}

    def apply_intervention(self, name: str, raw: object) -> dict[str, Any]:
        """Pause at a safe boundary when possible, then mutate project lineage.

        Session tweak intents also patch the active ExperimentSession plan tail.
        """
        from agents.experiment_session import ExperimentSession, ExperimentSessionError
        from contracts.interventions import INTERVENTION_INTENTS, SESSION_TWEAK_INTENTS
        from lineage.store import LineageError

        if not self._interventions_enabled(name):
            raise ApiError(403, "interventions_disabled", "interventions are disabled for this workspace")
        body = _model(InterventionBody, raw)
        if body.intent not in INTERVENTION_INTENTS:
            raise _invalid_message(f"unsupported intervention intent: {body.intent}")
        self._check_run_id(body.run_id)

        run_status = None
        if body.pause_first:
            try:
                run_status = status_body(self._manager(name).pause(body.run_id))
            except RunManagerError as exc:
                if exc.code == "unknown_run":
                                                                            
                    run_status = None
                elif exc.code == "not_pausable":
                    run_status = status_body(self._status(name, body.run_id))
                else:
                    raise _manager(exc) from exc

        session_snapshot: dict[str, Any] | None = None
        if body.intent in SESSION_TWEAK_INTENTS:
            workspace = self._workspace(name)
            session = ExperimentSession.load_for_run(workspace.root, body.run_id)
            if session is not None:
                try:
                    if body.intent == "change_parameter" or body.intent in {
                        "replace_step",
                        "skip_step",
                        "insert_step",
                        "reroute_to_registered_op",
                        "downgrade_to_l1",
                        "raise_budget",
                    }:
                        session.pause()
                        session.apply_tweak(body.intent, body.payload)
                        session.save(workspace.root)
                        session_snapshot = session.as_dict()
                except ExperimentSessionError as exc:
                    raise _invalid_message(str(exc)) from exc

        try:
            result = self._lineage(name).apply_intervention(
                intent=body.intent,
                run_id=body.run_id,
                note=body.note,
                payload=body.payload,
                conversation_id=body.conversation_id,
            )
        except LineageError as exc:
            raise ApiError(400, getattr(exc, "code", "lineage_error"), str(exc)) from exc

                                                                                    
        if run_status is not None or self._run_exists(name, body.run_id):
            try:
                events = self._manager(name).runtime.store.events(body.run_id)
                intervention = result.get("intervention") or {}
                meta: dict[str, Any] = {"intent": body.intent}
                for key in ("intervention_id", "branch_id"):
                    value = intervention.get(key)
                    if isinstance(value, str) and value:
                        meta[key] = value
                preserved = intervention.get("preserved_stages") or []
                invalidated = intervention.get("invalidated_stages") or []
                if isinstance(preserved, list):
                    meta["preserved_count"] = len(preserved)
                if isinstance(invalidated, list):
                    meta["invalidated_count"] = len(invalidated)
                if session_snapshot is not None:
                    meta["session_id"] = session_snapshot.get("session_id")
                events.check("intervention_applied", "passed", stage="intervention", metadata=meta)
            except Exception:
                pass

        return {
            "project": name,
            "intervention": result.get("intervention"),
            "branch": result.get("branch"),
            "parent_branch": result.get("parent_branch"),
            "run": run_status,
            "session": session_snapshot,
            "explanation": (result.get("intervention") or {}).get("explanation"),
        }

    def _run_exists(self, name: str, run_id: str) -> bool:
        try:
            self._manager(name).runtime.store.repository.get_run(run_id)
            return True
        except Exception:
            return False

    def pause_run(self, name: str, run_id: str) -> dict[str, Any]:
        self._check_run_id(run_id)
        try:
            return status_body(self._manager(name).pause(run_id))
        except RunManagerError as exc:
            raise _manager(exc) from exc

    def list_runs(self, name: str, *, scope: str = "active") -> dict[str, Any]:
        """Active runs stay the default. ``history`` reads every stored run."""
        manager = self._manager(name)
        if scope == "active":
            return {"project": name, "runs": [status_body(item) for item in manager.list_runs()]}
        if scope != "history":
            raise _invalid("scope")
        stored = manager.runtime.store.repository.list_runs()
        runs = []
        for row in stored:
            status = status_body(manager.status(str(row["run_id"])))
            status["question"] = row["question"] if isinstance(row.get("question"), str) else ""
            status["created_at"] = row.get("created_at")
            status["updated_at"] = row.get("updated_at")
            runs.append(status)
        runs.sort(key=lambda item: item["run_id"])
        runs.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        return {"project": name, "scope": "history", "runs": runs}

    def run_status(self, name: str, run_id: str) -> dict[str, Any]:
        return status_body(self._status(name, run_id))

    def cancel_run(self, name: str, run_id: str) -> dict[str, Any]:
        self._check_run_id(run_id)
        try:
            return status_body(self._manager(name).cancel(run_id))
        except RunManagerError as exc:
            raise _manager(exc) from exc

    def resume_run(self, name: str, run_id: str, raw: object) -> dict[str, Any]:
        decision = None if raw in (None, {}) else _model(ApprovalBody, raw).model_dump()
        return self._resume(name, run_id, decision)

    def approve_run(self, name: str, run_id: str, raw: object) -> dict[str, Any]:
        return self._resume(name, run_id, _model(ApprovalBody, raw).model_dump())

    def propose_lab_plan(self, name: str, run_id: str, raw: object) -> dict[str, Any]:
        """Invent a LabPlan + artifacts. Generate ≠ run; does not start a session."""
        from agents.lab_inventor import LabInventError, invent_lab_plan, proposal_summary

        self._check_run_id(run_id)
        body = _model(LabPlanProposeBody, raw if raw is not None else {})
        workspace = self._workspace(name)
        try:
            proposal = invent_lab_plan(
                workspace_root=workspace.root,
                run_id=run_id,
                prompt=body.prompt,
                domains=list(body.domains),
                provider=None,
                persist=body.persist,
            )
        except LabInventError as exc:
            raise _invalid_message(str(exc)) from exc
        return {
            "project": name,
            "run_id": run_id,
            "proposal": proposal,
            "summary": proposal_summary(proposal),
            "executed": False,
            "honesty": [
                "Generate ≠ run: proposal only.",
                "Invented code is not executed on the host.",
                "Catalog Approve-execution remains the default runnable path.",
            ],
        }

    def get_lab_plan_proposal(self, name: str, run_id: str, proposal_id: str) -> dict[str, Any]:
        """Load a previously invented LabPlan proposal (no execution)."""
        from agents.lab_inventor import LabInventError, load_lab_proposal, proposal_summary

        self._check_run_id(run_id)
        workspace = self._workspace(name)
        try:
            proposal = load_lab_proposal(workspace.root, proposal_id)
        except LabInventError as exc:
            raise _invalid_message(str(exc)) from exc
        if proposal is None:
            raise ApiError(404, "proposal_not_found", "lab plan proposal was not found")
        if proposal.get("run_id") != run_id:
            raise ApiError(404, "proposal_not_found", "lab plan proposal was not found for this run")
        return {
            "project": name,
            "run_id": run_id,
            "proposal": proposal,
            "summary": proposal_summary(proposal),
            "executed": False,
        }

    def approve_execution(self, name: str, run_id: str, raw: object) -> dict[str, Any]:
        """Write an ExecutionGrant and start an ExperimentSession over a LabPlan."""
        from agents.experiment_session import ExperimentSessionError, start_session_from_grant
        from agents.lab_inventor import LabInventError, load_lab_proposal
        from contracts.feature_flags import load_flags_sidecar
        from runtime.execution_grant import ExecutionGrantError, create_execution_grant, save_execution_grant

        self._check_run_id(run_id)
        body = _model(ExecutionApproveBody, raw if raw is not None else {})
        workspace = self._workspace(name)
        worker = body.preferred_sandbox_worker if body.preferred_sandbox_worker in {"fake", "docker"} else "fake"

        lab_plan = body.lab_plan
        lab_plan_id = body.lab_plan_id
        proposal_meta: dict[str, Any] | None = None
        proposal_has_invented = False
        if body.proposal_id and lab_plan is None and lab_plan_id is None:
            try:
                proposal = load_lab_proposal(workspace.root, body.proposal_id)
            except LabInventError as exc:
                raise _invalid_message(str(exc)) from exc
            if proposal is None or proposal.get("run_id") != run_id:
                raise ApiError(404, "proposal_not_found", "lab plan proposal was not found for this run")
            plan_body = proposal.get("lab_plan")
            if not isinstance(plan_body, dict):
                raise _invalid_message("proposal is missing lab_plan")
            lab_plan = plan_body
            steps = plan_body.get("steps") if isinstance(plan_body.get("steps"), list) else []
            proposal_has_invented = any(
                isinstance(item, dict)
                and (item.get("source") == "llm_invented" or item.get("risk_tier") == "generated_sandbox")
                for item in steps
            )
            proposal_meta = {
                "proposal_id": proposal.get("proposal_id"),
                "fingerprint": proposal.get("fingerprint"),
                "executed": False,
                "note": "Invented steps require invent grant + flag; sandbox only; no host exec.",
            }

        flags = load_flags_sidecar(workspace.root)
        invent_enabled = (
            bool(body.invent_and_run_enabled)
            if body.invent_and_run_enabled is not None
            else bool(flags.invent_and_run_enabled)
        )
        allow_invented = (
            bool(body.allow_invented_code)
            if body.allow_invented_code is not None
            else bool(proposal_has_invented and invent_enabled)
        )
        classes = ["in_process_registered"]
        if body.allow_l3 or allow_invented:
            classes.append("generated_code")

        grant_kwargs: dict[str, Any] = {
            "run_id": run_id,
            "approved_by": body.approved_by,
            "domains": body.domains,
            "experiment_budget": body.experiment_budget,
            "execution_classes": classes,
            "max_spend_usd": body.max_spend_usd,
            "allow_invented_code": allow_invented,
            "require_step_approval_for_generated": True,
        }
        if allow_invented:
            grant_kwargs.update(
                {
                    "max_wall_s": body.max_wall_s if body.max_wall_s is not None else 60,
                    "max_cpus": body.max_cpus if body.max_cpus is not None else 1.0,
                    "max_memory_mb": body.max_memory_mb if body.max_memory_mb is not None else 512,
                    "max_egress": body.max_egress if body.max_egress is not None else "none",
                    "max_spend_usd": body.max_spend_usd if body.max_spend_usd is not None else 1.0,
                }
            )

        try:
            grant = create_execution_grant(**grant_kwargs)
            save_execution_grant(workspace.root, grant)
        except ExecutionGrantError as exc:
            raise _invalid_message(str(exc)) from exc

        session_result: dict[str, Any] | None = None
        if body.start_session:
            question = self._run_question(name, run_id)
            from permissions import PermissionAuthorizer, PermissionPolicy

            authorizer = PermissionAuthorizer(PermissionPolicy(workspace.config))
            store = None
            try:
                store = self._runtime(name).store
            except ApiError as exc:
                if exc.code != "not_runnable":
                    raise
            try:
                session_result = start_session_from_grant(
                    workspace_root=workspace.root,
                    run_id=run_id,
                    grant=grant,
                    lab_plan=lab_plan,
                    lab_plan_id=lab_plan_id,
                    require_step_approval=body.step_approval or allow_invented,
                    auto_redesign=body.auto_redesign,
                    allow_adaptive_revise=body.allow_adaptive_revise,
                    allow_l3=body.allow_l3 or allow_invented,
                    shadow_mode=body.shadow_mode,
                    question=question if isinstance(question, str) else None,
                    authorizer=authorizer,
                    store=store,
                    run_immediately=not (body.step_approval or allow_invented) and not body.shadow_mode,
                    invent_and_run_enabled=invent_enabled if allow_invented else False,
                    preferred_sandbox_worker=worker if allow_invented else "fake",
                )
            except ExperimentSessionError as exc:
                raise _invalid_message(str(exc)) from exc
            except Exception as exc:
                raise ApiError(500, "session_failed", "experiment session failed to start") from exc

        run_status: dict[str, Any] | None = None
        if body.resume:
            decision = None
            if body.decision_id and body.action_id and body.action_type and body.decision:
                decision = {
                    "action_id": body.action_id,
                    "action_type": body.action_type,
                    "decision": body.decision,
                    "decision_id": body.decision_id,
                }
            try:
                run_status = self._resume(name, run_id, decision)
            except ApiError as exc:
                if exc.code not in {"not_recoverable", "unknown_run"}:
                    raise

        report = None
        session_body = (session_result or {}).get("session") if session_result else None
        if isinstance(session_body, dict):
            from agents.experiment_session import ExperimentSession

            report = ExperimentSession(session_body).session_report()

        return {
            "project": name,
            "run_id": run_id,
            "grant": grant.as_dict(),
            "session": session_body,
            "session_result": session_result,
            "session_report": report,
            "run": run_status,
            "proposal": proposal_meta,
        }

    def get_lab_session(self, name: str, run_id: str, session_id: str | None = None) -> dict[str, Any]:
        """Return the ExperimentSession for a run (latest or by id)."""
        from agents.experiment_session import ExperimentSession, ExperimentSessionError

        self._check_run_id(run_id)
        workspace = self._workspace(name)
        try:
            if session_id:
                session = ExperimentSession.load(workspace.root, session_id)
            else:
                session = ExperimentSession.load_for_run(workspace.root, run_id)
        except ExperimentSessionError as exc:
            raise _invalid_message(str(exc)) from exc
        if session is None:
            raise ApiError(404, "session_not_found", "experiment session was not found")
        return {"project": name, "run_id": run_id, "session": session.as_dict()}

    def get_lab_session_live(self, name: str, run_id: str) -> dict[str, Any]:
        """LiveFrames + session chrome for the lab cockpit."""
        from agents.experiment_session import ExperimentSession

        self._check_run_id(run_id)
        workspace = self._workspace(name)
        loaded = ExperimentSession.load_for_run(workspace.root, run_id)
        if loaded is None:
            raise ApiError(404, "session_not_found", "experiment session was not found")
        # One sandbox-worker tick per live poll so the cockpit sees progress without blocking.
        loaded.reconcile_sandbox_jobs(workspace.root, drain=False)
        session = loaded.as_dict()
        report = loaded.session_report()
        return {
            "project": name,
            "run_id": run_id,
            "session_id": session.get("session_id"),
            "status": session.get("status"),
            "cursor": session.get("cursor"),
            "steps": [
                {
                    "step_id": step.get("step_id"),
                    "domain": step.get("domain"),
                    "title": step.get("title"),
                    "kind": step.get("kind"),
                    "runtime_status": step.get("runtime_status"),
                    "job_id": step.get("job_id"),
                    "honesty_badge": step.get("honesty_badge")
                    or ((step.get("result") or {}).get("honesty_badge") if isinstance(step.get("result"), dict) else None),
                }
                for step in (session.get("steps") or [])
                if isinstance(step, dict)
            ],
            "live_frames": list(session.get("live_frames") or []),
            "events": list(session.get("events") or []),
            "budget_remaining": session.get("budget_remaining"),
            "async_jobs": list(session.get("async_jobs") or []),
            "jobs": loaded.list_sandbox_jobs(workspace.root),
            "session_report": report,
            "discovery_claim": False,
            "honesty": session.get("honesty") or [],
        }

    def get_lab_session_report(self, name: str, run_id: str) -> dict[str, Any]:
        """Per-step honesty report for a completed or in-flight ExperimentSession."""
        body = self.get_lab_session(name, run_id)
        from agents.experiment_session import ExperimentSession

        report = ExperimentSession(body["session"]).session_report()
        return {"project": name, "run_id": run_id, "report": report}

    def advance_lab_session(self, name: str, run_id: str, raw: object) -> dict[str, Any]:
        """Approve / skip / pause / abandon and/or run the next session steps."""
        from agents.experiment_session import ExperimentSession, ExperimentSessionError
        from permissions import PermissionAuthorizer, PermissionPolicy

        self._check_run_id(run_id)
        workspace = self._workspace(name)
        body = raw if isinstance(raw, dict) else {}
        session = ExperimentSession.load_for_run(workspace.root, run_id)
        if session is None:
            raise ApiError(404, "session_not_found", "experiment session was not found")
        try:
            if body.get("approve_step"):
                session.approve_current_step()
            if body.get("skip_step"):
                payload = body.get("tweak_payload") if isinstance(body.get("tweak_payload"), dict) else {}
                step_id = body.get("step_id") or payload.get("step_id")
                session.apply_tweak(
                    "skip_step",
                    {"step_id": step_id} if step_id else {},
                    workspace_root=workspace.root,
                )
                session.cancel_pending_skip_jobs(workspace.root)
                session.save(workspace.root)
            if body.get("tweak_intent"):
                intent = str(body.get("tweak_intent"))
                payload = body.get("tweak_payload") if isinstance(body.get("tweak_payload"), dict) else {}
                session.apply_tweak(intent, payload, workspace_root=workspace.root)
                session.cancel_pending_skip_jobs(workspace.root)
                session.save(workspace.root)
            if body.get("abandon"):
                session.abandon()
                session.save(workspace.root)
                return {
                    "project": name,
                    "run_id": run_id,
                    "session": session.as_dict(),
                    "session_report": session.session_report(),
                }
            if body.get("pause"):
                session.pause()
                session.save(workspace.root)
                return {
                    "project": name,
                    "run_id": run_id,
                    "session": session.as_dict(),
                    "session_report": session.session_report(),
                }
            if body.get("skip_step") and body.get("max_steps") == 0:
                return {
                    "project": name,
                    "run_id": run_id,
                    "session": session.as_dict(),
                    "session_report": session.session_report(),
                }
            # Tick any running_async sandbox jobs before advancing further.
            drain = bool(body.get("drain_jobs"))
            session.reconcile_sandbox_jobs(workspace.root, drain=drain)
            authorizer = PermissionAuthorizer(PermissionPolicy(workspace.config))
            store = None
            try:
                store = self._runtime(name).store
            except ApiError as exc:
                if exc.code != "not_runnable":
                    raise
            max_steps = body.get("max_steps")
                                                                                  
            if max_steps is None and (body.get("skip_step") or body.get("tweak_intent") or body.get("approve_step")):
                max_steps = 1
            if body.get("reconcile_only"):
                return {
                    "project": name,
                    "run_id": run_id,
                    "session": session.as_dict(),
                    "session_report": session.session_report(),
                    "jobs": session.list_sandbox_jobs(workspace.root),
                }
            session.run(
                workspace_root=workspace.root,
                question=self._run_question(name, run_id),
                authorizer=authorizer,
                store=store,
                max_steps=int(max_steps) if isinstance(max_steps, int) else None,
            )
        except ExperimentSessionError as exc:
            raise _invalid_message(str(exc)) from exc
        return {
            "project": name,
            "run_id": run_id,
            "session": session.as_dict(),
            "session_report": session.session_report(),
            "jobs": session.list_sandbox_jobs(workspace.root),
        }

    def list_lab_session_jobs(self, name: str, run_id: str) -> dict[str, Any]:
        """List sandbox jobs for the run's ExperimentSession."""
        from agents.experiment_session import ExperimentSession, ExperimentSessionError

        self._check_run_id(run_id)
        workspace = self._workspace(name)
        session = ExperimentSession.load_for_run(workspace.root, run_id)
        if session is None:
            raise ApiError(404, "session_not_found", "experiment session was not found")
        try:
            session.reconcile_sandbox_jobs(workspace.root, drain=False)
            jobs = session.list_sandbox_jobs(workspace.root)
        except ExperimentSessionError as exc:
            raise _invalid_message(str(exc)) from exc
        return {
            "project": name,
            "run_id": run_id,
            "session_id": session.session_id,
            "jobs": jobs,
            "session": session.as_dict(),
        }

    def kill_lab_session_job(self, name: str, run_id: str, job_id: str, raw: object = None) -> dict[str, Any]:
        """Kill a sandbox job for the session (fake or Docker cancel)."""
        from agents.experiment_session import ExperimentSession, ExperimentSessionError

        self._check_run_id(run_id)
        workspace = self._workspace(name)
        session = ExperimentSession.load_for_run(workspace.root, run_id)
        if session is None:
            raise ApiError(404, "session_not_found", "experiment session was not found")
        body = raw if isinstance(raw, dict) else {}
        reason = str(body.get("reason") or "operator_kill")
        try:
            result = session.kill_sandbox_job(workspace.root, job_id, reason=reason)
        except ExperimentSessionError as exc:
            raise _invalid_message(str(exc)) from exc
        return {
            "project": name,
            "run_id": run_id,
            "job": result.get("job"),
            "session": result.get("session"),
            "session_report": session.session_report(),
        }

    def lab_coverage(self, name: str) -> dict[str, Any]:
        from agents.lab_coverage import coverage_matrix

        self._workspace(name)
        return {"project": name, **coverage_matrix()}

    def _run_question(self, name: str, run_id: str) -> str:
        try:
            from persistence.workspace_store import open_workspace_store

            workspace = self._workspace(name)
            opened = open_workspace_store(workspace, create=False)
            try:
                row = opened.repository.get_run(run_id)
            finally:
                opened.close()
        except Exception:
            return "grant-funded registered computation"
        question = row.get("question") if isinstance(row, dict) else None
        return question if isinstance(question, str) and question.strip() else "grant-funded registered computation"

    def artifacts(self, name: str, run_id: str) -> dict[str, Any]:
        self._check_run_id(run_id)
        try:
            stored = self._manager(name).runtime.store.repository.list_artifacts(run_id)
        except RecordNotFound as exc:
            raise _missing("unknown_run") from exc
        except PersistenceError as exc:
            raise _store(exc) from exc
        return {"project": name, "run_id": run_id, "artifacts": stored}

    def artifact(self, name: str, run_id: str, artifact_type: str, artifact_id: str) -> dict[str, Any]:
        self._check_run_id(run_id)
        try:
            stored = self._manager(name).runtime.store.repository.get_artifact(run_id, artifact_type, artifact_id)
        except RecordNotFound as exc:
            raise _missing("unknown_artifact") from exc
        except PayloadInvalid as exc:
            raise _invalid_message("the artifact request is invalid") from exc
        except PersistenceError as exc:
            raise _store(exc) from exc
        return stored

    def stored_artifacts(self, name: str, run_id: str) -> dict[str, Any]:
        self._check_run_id(run_id)
        try:
            rows = self._manager(name).runtime.store.artifacts.list_run(run_id)
        except RecordNotFound as exc:
            raise _missing("unknown_run") from exc
        except PersistenceError as exc:
            raise _store(exc) from exc
        return {"project": name, "run_id": run_id, "artifacts": [_stored_summary(item) for item in rows]}

    def stored_artifact(self, name: str, run_id: str, artifact_id: str) -> dict[str, Any]:
        from credentials.redaction import redact
        from persistence.errors import ArtifactIntegrityError
        from science.scientific_document import ScientificDocumentError, read_document

        self._check_run_id(run_id)
        try:
            store = self._manager(name).runtime.store.artifacts
            stored = store.get(artifact_id)
            if stored.run_id != run_id:
                raise _missing("unknown_artifact")
            raw = store.read(artifact_id)
        except RecordNotFound as exc:
            raise _missing("unknown_artifact") from exc
        except ArtifactIntegrityError as exc:
            raise ApiError(409, "integrity", "the stored artifact failed its digest check") from exc
        except PersistenceError as exc:
            raise _store(exc) from exc
        document = None
        unsupported = True
        try:
            if stored.media_type == "application/json":
                document = read_document(raw)
                unsupported = False
        except ScientificDocumentError as exc:
            if exc.code == "integrity":
                raise ApiError(409, "integrity", exc.message) from exc
            document = None
            unsupported = True
        text = None
        if unsupported and len(raw) <= 65536 and (
            stored.media_type.startswith("text/") or stored.media_type == "application/json"
        ):
            decoded = raw.decode("utf-8", errors="replace")
            text = None if "sk-" in decoded else decoded
        body = {
            "project": name,
            "run_id": run_id,
            "artifact": _stored_summary(stored),
            "document": document,
            "unsupported": unsupported,
            "text": text,
        }
        return redact(body)

    def events(self, name: str, run_id: str) -> dict[str, Any]:
        recorded = self._recorded_events(name, run_id)
        return {"project": name, "run_id": run_id, "events": [public_event(item) for item in recorded]}

    def prepare_event_stream(self, name: str, run_id: str, cursor: str | None) -> None:
        """Refuse an unknown run or a cursor this run's stored log cannot continue."""
        events_after(self._recorded_events(name, run_id), cursor)

    def iter_event_stream(self, name: str, run_id: str, cursor: str | None) -> Iterator[bytes]:
        """Yield stored events after ``cursor`` until the run is terminal and the log is caught up.

        Each poll reads the workspace store. Sent frames are not kept. A hole or a
        cursor that disappears becomes one ``replay_unavailable`` frame and the
        stream stops. The run itself is left alone.
        """
        sent = 0
        historical_ceiling: int | None = None
        while True:
            try:
                suffix = events_after(self._recorded_events(name, run_id), cursor)
            except ApiError as exc:
                if sent == 0:
                    raise
                yield format_sse("replay_unavailable", {"code": exc.code})
                return
            if historical_ceiling is None:
                historical_ceiling = len(suffix)
            for item in suffix[sent:]:
                                                                                        
                delivery = "replay" if sent < (historical_ceiling or 0) else "live"
                public = public_event(item, delivery=delivery)
                yield format_sse(str(public["event_type"]), public, event_id=str(public["event_id"]))
                sent += 1
            status = self.run_status(name, run_id)
            worker_done = not self._manager(name).worker_alive(run_id)
            if status["lifecycle"] in TERMINAL_LIFECYCLES and worker_done and sent >= len(suffix):
                settled = events_after(self._recorded_events(name, run_id), cursor)
                for item in settled[sent:]:
                    delivery = "replay" if sent < (historical_ceiling or 0) else "live"
                    public = public_event(item, delivery=delivery)
                    yield format_sse(str(public["event_type"]), public, event_id=str(public["event_id"]))
                    sent += 1
                if sent >= len(settled) and not self._manager(name).worker_alive(run_id):
                    yield caught_up()
                    return
            time.sleep(0.05)

    def _recorded_events(self, name: str, run_id: str) -> list[dict[str, Any]]:
        self._check_run_id(run_id)
        try:
            return list(self._manager(name).runtime.store.repository.list_events(run_id))
        except RecordNotFound as exc:
            raise _missing("unknown_run") from exc
        except PersistenceError as exc:
            raise _store(exc) from exc

    def report(self, name: str, run_id: str) -> dict[str, Any]:
        """Assemble the unified report from the stored run. Nothing is written."""
        from agents.research_report import assemble_research_report, public_stored_run

        status = self.run_status(name, run_id)
        repository = self._manager(name).runtime.store.repository
        stored: dict[str, Any] | None
        try:
            stored = repository.get_run(run_id)
        except RecordNotFound:
            stored = None
        artifacts: dict[str, Any] | None = None
        checkpoint: dict[str, Any] | None = None
        events: list[dict[str, Any]] = []
        if stored is not None:
            try:
                artifacts = repository.list_artifacts(run_id)
            except PersistenceError:
                artifacts = None
            checkpoint_id = stored.get("checkpoint_id")
            if isinstance(checkpoint_id, str) and checkpoint_id:
                try:
                    found = repository.get_artifact(run_id, "checkpoint", checkpoint_id)
                    payload = found.get("payload") if isinstance(found, dict) else None
                    checkpoint = payload if isinstance(payload, dict) else None
                except (RecordNotFound, PayloadInvalid, PersistenceError):
                    checkpoint = None
            try:
                events = [public_event(item) for item in repository.list_events(run_id)]
            except (RecordNotFound, PersistenceError):
                events = []
        report = assemble_research_report(
            project=name,
            status=status,
            stored=stored,
            artifacts=artifacts,
            checkpoint=checkpoint,
            events=events,
        )
        from agents.research_surface import project_research_surface

        surface = project_research_surface(status=status, artifacts=artifacts if isinstance(artifacts, dict) else {}, report=report)
        return {
            "project": name,
            "run": status,
            "stored": public_stored_run(stored),
            "report": report,
            "surface": surface,
        }

    def export_run_bundle(self, name: str, run_id: str, destination: str | Path) -> dict[str, Any]:
        """OB-02: write a reproducible run bundle beside the project (secrets redacted)."""
        from persistence.run_bundle import export_run_bundle

        payload = self.report(name, run_id)
        repository = self._manager(name).runtime.store.repository
        try:
            stored = repository.get_run(run_id)
            events = list(repository.list_events(run_id))
            artifacts = repository.list_artifacts(run_id)
        except RecordNotFound as exc:
            raise _missing("unknown_run") from exc
        except PersistenceError as exc:
            raise _store(exc) from exc
        checkpoint = None
        checkpoint_id = stored.get("checkpoint_id") if isinstance(stored, dict) else None
        if isinstance(checkpoint_id, str) and checkpoint_id:
            try:
                found = repository.get_artifact(run_id, "checkpoint", checkpoint_id)
                body = found.get("payload") if isinstance(found, dict) else None
                checkpoint = body if isinstance(body, dict) else None
            except (RecordNotFound, PayloadInvalid, PersistenceError):
                checkpoint = None
        configuration = None
        if isinstance(stored, dict):
            configuration = {
                "fingerprint": stored.get("configuration_fingerprint"),
                "schema_version": stored.get("schema_version"),
            }
        return export_run_bundle(
            project=name,
            run=stored if isinstance(stored, dict) else {},
            events=events,
            artifacts=artifacts,
            checkpoint=checkpoint,
            report=payload.get("report") if isinstance(payload.get("report"), dict) else None,
            configuration=configuration,
            destination=destination,
        )

    def _credential_state(self, reference: str) -> bool | None:
        result = self.credentials.status(reference)
        if getattr(result, "ok", True) is False:
            return None
        return bool(getattr(result, "configured", False))

    def _write_config(self, name: str, config: Any) -> None:
        manager = self._managers.get(name)
        if manager is not None and manager.list_runs():
            raise ApiError(409, "project_busy", "a run is active; change configuration after it stops")
        try:
            init_workspace(self.root / name, config, overwrite=True)
        except WorkspaceError as exc:
            raise _invalid_message(str(exc)) from exc
        if manager is not None:
            manager.shutdown(timeout=1)
            manager.runtime.close()
            self._managers.pop(name, None)
            self._runtime_adapters.pop(name, None)
        with self._composition:
            self._program_stores.pop(name, None)
            self._claim_stores.pop(name, None)
            self._evidence_stores.pop(name, None)
            self._verification_task_services.pop(name, None)
            self._verification_result_stores.pop(name, None)
            self._independence_stores.pop(name, None)
            self._verification_decision_services.pop(name, None)

    def _corpus(self, name: str) -> Any:
        from ingestion.local_corpus import LocalCorpus
        from permissions.policy import PermissionAuthorizer, PermissionPolicy

        workspace = self._workspace(name)
        return LocalCorpus(workspace, PermissionAuthorizer(PermissionPolicy(workspace.config)))

    def store_credential(self, raw: object) -> Any:
        try:
            submission = CredentialSubmission.model_validate(raw)
        except ValidationError as exc:
            raise _fields(exc) from exc
        result = self.credentials.submit(submission)
        if getattr(result, "ok", True) is False:
                                                                                          
            raise ApiError(
                400,
                str(getattr(result, "code", None) or "store_failed"),
                str(getattr(result, "message", None) or "credential was not stored"),
                fields=["reference"] if getattr(result, "reference", None) else None,
            )
                                                                                    
        self._managers.clear()
        self._runtime_adapters.clear()
        return result

    def credential_status(self, reference: str) -> Any:
        return self.credentials.status(reference)

    def delete_credential(self, reference: str) -> Any:
        result = self.credentials.delete(reference)
        if getattr(result, "ok", True) is False:
            raise ApiError(
                400,
                str(getattr(result, "code", None) or "delete_failed"),
                str(getattr(result, "message", None) or "credential was not deleted"),
                fields=["reference"] if getattr(result, "reference", None) else None,
            )
        self._managers.clear()
        self._runtime_adapters.clear()
        return result

    def list_credentials(self) -> Any:
        return self.credentials.list()

    def shutdown(self) -> None:
        self._accepting = False
        for manager in list(self._managers.values()):
            manager.shutdown(timeout=5)
            manager.runtime.close()
        self._managers.clear()
        self._runtime_adapters.clear()
        with self._composition:
            self._program_stores.clear()
            self._claim_stores.clear()
            self._evidence_stores.clear()
            self._verification_task_services.clear()
            self._verification_result_stores.clear()
            self._independence_stores.clear()
            self._verification_decision_services.clear()

    def wait(self, name: str, run_id: str, timeout: float = 60) -> dict[str, Any]:
        return status_body(self._manager(name).wait(run_id, timeout))

    def _resume(self, name: str, run_id: str, decision: dict[str, Any] | None) -> dict[str, Any]:
        self._check_run_id(run_id)
        try:
            return status_body(self._manager(name).resume(run_id, decision))
        except RunManagerError as exc:
            raise _manager(exc) from exc

    def _status(self, name: str, run_id: str) -> RunStatus:
        self._check_run_id(run_id)
        try:
            return self._manager(name).status(run_id)
        except RunManagerError as exc:
            raise _manager(exc) from exc

    def _execution(self, name: str, body: RunSubmission, run_id: str) -> tuple[Any, Any]:
        if body.execution is None:
            return None, None
        choice = body.execution
        if choice.decision not in {"approved", "denied"} or any(item not in _ACTIVITIES for item in choice.activities):
            raise _invalid("execution")
        workspace = self._workspace(name).root
        journal = AuthorizationJournal(workspace)
        explicit: dict[str, ExplicitAuthorization] = {}
        question = body.problem.question
        try:
            for activity in choice.activities:
                scope = in_process_scope(workspace=workspace, activity=activity, question=question, run_id=run_id)
                explicit[activity] = ExplicitAuthorization.explicit(
                    principal=choice.principal, decision=choice.decision, scope=scope
                )
        except AuthorizationRejected as exc:
            raise _invalid("execution") from exc
        return journal, explicit

    def program_store(self, name: str) -> Any:
        """Return the cached ``ProgramStore`` for ``name`` (shared FS lock)."""
        from programs.store import ProgramStore

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        self.open_project(name)
        with self._composition:
            store = self._program_stores.get(name)
            if store is None:
                store = ProgramStore(self.root / name)
                self._program_stores[name] = store
            return store

    def claim_store(self, name: str) -> Any:
        """Return the cached ``ClaimStore`` bound to ``program_store(name)`` (F4-1)."""
        from programs.claims import ClaimStore

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        programs = self.program_store(name)
        with self._composition:
            store = self._claim_stores.get(name)
            if store is None:
                store = ClaimStore(programs)
                self._claim_stores[name] = store
            return store

    def evidence_store(self, name: str) -> Any:
        """Return the cached ``EvidenceStore`` bound to claim lookup (F4-2)."""
        from programs.evidence import EvidenceStore

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        programs = self.program_store(name)
        claims = self.claim_store(name)
        with self._composition:
            store = self._evidence_stores.get(name)
            if store is None:
                store = EvidenceStore(programs, claim_lookup=claims)
                self._evidence_stores[name] = store
            else:
                store.bind_claim_lookup(claims)
            return store

    def verification_task_service(self, name: str) -> Any:
        """Cached VerificationTaskService sharing program_store lock (F4-3)."""
        from programs.verification_task import VerificationTaskService

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        programs = self.program_store(name)
        claims = self.claim_store(name)
        with self._composition:
            svc = self._verification_task_services.get(name)
            if svc is None:
                svc = VerificationTaskService(programs, claims=claims)
                self._verification_task_services[name] = svc
            return svc

    def verification_result_store(self, name: str) -> Any:
        """Cached VerificationResultStore (F4-3)."""
        from programs.verification_result import VerificationResultStore

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        programs = self.program_store(name)
        with self._composition:
            store = self._verification_result_stores.get(name)
            if store is None:
                store = VerificationResultStore(programs)
                self._verification_result_stores[name] = store
            return store

    def independence_assessment_store(self, name: str) -> Any:
        """Cached IndependenceAssessmentStore (F4-3)."""
        from programs.independence import IndependenceAssessmentStore

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        programs = self.program_store(name)
        with self._composition:
            store = self._independence_stores.get(name)
            if store is None:
                store = IndependenceAssessmentStore(programs)
                self._independence_stores[name] = store
            return store

    def verification_decision_service(self, name: str) -> Any:
        """Cached VerificationDecisionService — sole Verified path (F4-3)."""
        from programs.verification_decision import VerificationDecisionService

        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        programs = self.program_store(name)
        claims = self.claim_store(name)
        results = self.verification_result_store(name)
        assessments = self.independence_assessment_store(name)
        with self._composition:
            svc = self._verification_decision_services.get(name)
            if svc is None:
                svc = VerificationDecisionService(
                    programs, claims=claims, results=results, assessments=assessments
                )
                self._verification_decision_services[name] = svc
            return svc

    def _manager(self, name: str) -> RunManager:
        if not self._accepting:
            raise ApiError(503, "shutting_down", "the local API is not accepting work")
        with self._composition:
            if name not in self._managers:
                manager = RunManager(self._compose(name))
                self._managers[name] = manager
                self._wire_run_terminal(name, manager)
            return self._managers[name]

    def _wire_run_terminal(self, name: str, manager: RunManager) -> None:
        """Attach canonical Attempt reconcile + E2.1 settlement on Run terminal.

        Uses dependency injection on this application instance — no globals.
        Callback must not raise into the worker (finalize logs failures).
        """

        def on_terminal(run_id: str) -> None:
            from api.attempts import finalize_terminal_for_workspace

            finalize_terminal_for_workspace(self, name, run_id)

        manager.set_on_run_terminal(on_terminal)

    def _runtime(self, name: str) -> Any:
        with self._composition:
            return self._compose(name)

    def _compose(self, name: str) -> Any:
        workspace = self._workspace(name)
        scripts = dict(self._scripts)
        for route in workspace.config.routing.values():
            provider = workspace.config.providers.get(route.provider)
            if provider is None or provider.kind != "scripted":
                continue
            key = (route.provider, route.model)
            scripts.setdefault(key, [])
        try:
            return compose_runtime(
                workspace,
                scripts=scripts,
                tool_registry=self._tools,
                tool_dependencies=self._tool_dependencies or self._tool_dependencies_for(workspace),
                method_capabilities=self._methods,
                require_approval=self._require_approval,
                evidence_judgement=self._evidence,
                                                                            
                # credentials look configured in the UI but runs fail not_started.
                credential_store=self.credentials._store,
                allow_file_fallback=True,
            )
        except RuntimeCompositionError as exc:
            raise ApiError(409, "not_runnable", exc.args[0] if exc.args else "the workspace cannot be composed") from exc

    @staticmethod
    def _tool_dependencies_for(workspace: Any) -> Any:
        """Build retrieval deps from the workspace corpus catalog when present."""
        from tools.executor import ToolDependencies

        catalog = workspace.catalog_path()
        if catalog is None or not catalog.is_file():
            return ToolDependencies()
        try:
            import json

            from retrieval.facade import RetrievalFacade
            from retrieval.keyword_search import KeywordSearch

            chunks: list[dict[str, Any]] = []
            for line in catalog.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if isinstance(row, dict) and row.get("chunk_id") and row.get("text"):
                    chunks.append(row)
            if not chunks:
                return ToolDependencies()
            return ToolDependencies(retrieval_facade=RetrievalFacade(keyword=KeywordSearch(chunks)))
        except Exception:
            return ToolDependencies()

    @staticmethod
    def _default_credential_manager(root: Path) -> CredentialManager:
        """Prefer a working OS store; fall back to user file store, then memory."""
        from credentials.file_store import UserFileCredentialStore
        from credentials.store import default_directory

        force_file = os.environ.get("ARC_CREDENTIAL_STORE", "").strip().lower() in {"file", "user_file"}
        try:
            if force_file:
                store: Any = UserFileCredentialStore(default_directory(), exclude=(root,))
            else:
                selection = select_credential_store(allow_file_fallback=True, exclude=(root,))
                store = selection.store
                                                                                         
                probe = f"arc_probe_{os.getpid()}"
                try:
                    store.put(probe, "probe-value-not-a-secret")
                    if not store.contains(probe):
                        raise RuntimeError("credential store probe not readable")
                except Exception:
                    store = UserFileCredentialStore(default_directory(), exclude=(root,))
                finally:
                    try:
                        store.delete(probe)
                    except Exception:
                        pass
            print(f"ARC_CREDENTIAL_BACKEND={getattr(store, 'backend', type(store).__name__)}", file=sys.stderr, flush=True)
            return CredentialManager(store)
        except Exception:
            print("ARC_CREDENTIAL_BACKEND=memory", file=sys.stderr, flush=True)
            return CredentialManager(InMemoryCredentialStore())

    def _workspace(self, name: str) -> Any:
        if _NAME.fullmatch(name) is None:
            raise _invalid("project")
        path = self.root / name
        try:
            return load_workspace(path)
        except (WorkspaceNotFound, WorkspaceError) as exc:
            raise _missing("unknown_project") from exc

    def _project_summary(self, name: str) -> dict[str, Any]:
        workspace = self._workspace(name)
        return {
            "name": name,
            "fingerprint": workspace.fingerprint,
            "schema_version": workspace.config.schema_version,
        }

    def _check_run_id(self, run_id: str) -> None:
        if _RUN.fullmatch(run_id) is None:
            raise _invalid("run_id")


def _model(kind: type[BaseModel], raw: object) -> Any:
    try:
        return kind.model_validate(raw)
    except ValidationError as exc:
        raise _fields(exc) from exc


def _fields(exc: ValidationError) -> ApiError:
    names = []
    for item in exc.errors():
        location = item.get("loc") or ()
        names.append(".".join(str(part) for part in location) or "body")
    return ApiError(400, "invalid_request", "the request is invalid", fields=sorted(set(names)))


def _invalid(field: str) -> ApiError:
    return ApiError(400, "invalid_request", "the request is invalid", fields=[field])


def _invalid_message(message: str) -> ApiError:
    return ApiError(400, "invalid_request", message)


def _missing(code: str) -> ApiError:
    return ApiError(404, code, "the requested record was not found")


def _conflict(code: str, message: str) -> ApiError:
    return ApiError(409, code, message)


def _manager(exc: RunManagerError) -> ApiError:
    status = 404 if exc.code == "unknown_run" else 409
    return ApiError(status, exc.code, str(exc))


def _conversation_error(exc: Any) -> ApiError:
    code = getattr(exc, "code", "conversation_error")
    status = 404 if code in {"unknown_conversation", "invalid_conversation_id"} else 400
    return ApiError(status, code, str(exc))


def _config_error(exc: WorkspaceConfigError) -> ApiError:
    fields = []
    errors = getattr(exc, "errors", None)
    if isinstance(errors, list):
        for item in errors:
            if isinstance(item, dict) and isinstance(item.get("field"), str):
                fields.append(item["field"])
    return ApiError(400, "invalid_config", "the workspace configuration is invalid", fields=fields)


def _public_record(record: Any) -> dict[str, Any]:
    if hasattr(record, "model_dump"):
        return record.model_dump(mode="json")
    if hasattr(record, "__dataclass_fields__"):
        from dataclasses import asdict

        return asdict(record)
    if isinstance(record, dict):
        return {key: value for key, value in record.items() if key != "chunks"}
    return {"outcome": str(record)}


def _public_hit(item: Any) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {}
    licence = item.get("licence") if isinstance(item.get("licence"), dict) else {}
    public = {key: value for key, value in item.items() if key != "text"}
    if licence.get("redistribution") == "permitted" and isinstance(item.get("text"), str):
        public["text"] = item["text"]
        public["text_included"] = True
    else:
        public["text_included"] = False
        public["omission_reason"] = "Passage text is omitted because redistribution is not permitted or was not recorded."
    return public


def _corpus(exc: Exception) -> ApiError:
    from ingestion.local_corpus import CorpusError
    from permissions.policy import PermissionDenied

    if isinstance(exc, PermissionDenied):
        return ApiError(403, "not_permitted", "dataset access is not granted for that path")
    if isinstance(exc, CorpusError):
        return ApiError(400, "invalid_request", str(exc) or "the corpus request is invalid")
    if isinstance(exc, ApiError):
        return exc
    return ApiError(400, "invalid_request", "the corpus request is invalid")


def _stored_summary(item: Any) -> dict[str, Any]:
    return {
        "artifact_id": item.artifact_id,
        "digest": item.digest,
        "media_type": item.media_type,
        "kind": item.kind,
        "producer": item.producer,
        "producer_version": item.producer_version,
        "fingerprint": item.fingerprint,
        "size_bytes": item.size_bytes,
    }


def _store(exc: PersistenceError) -> ApiError:
    return ApiError(409, "persistence_error", "the workspace store could not complete the request")

