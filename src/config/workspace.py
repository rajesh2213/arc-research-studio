"""Workspace directory and its validated configuration file.

A workspace is a directory holding ``arc-workspace.json``. The file declares
model providers by name, role routing with explicit fallbacks, permissions,
default budgets, user-edited prices, enabled capabilities and the retrieval
corpus. It is a contract only: nothing here builds a provider, routes a call,
enforces a permission or budget, loads a capability, reads a corpus or resolves
a credential. ``permissions.policy`` enforces the permissions, ``budget`` the
budgets and prices, and ``providers.routing`` the routing declared here.

Credentials are referenced by name (``providers.<name>.credential``). The value
is kept outside the workspace, in the user's credential store (``credentials``),
and a reference is not checked for existence here.

Rules:
  - Unknown fields are rejected at every level. There is no forward
    compatibility: a file from a newer ARC fails on its schema version or on
    the unknown field.
  - ``schema_version`` must be 1 and is checked before anything else.
  - ``init_workspace`` writes every field, defaults included, so the file and
    the loaded configuration agree field for field.
  - Name lists (granted providers, literature sources and capability classes,
    enabled capabilities) are sets: duplicates are refused and they are stored
    sorted.
  - Paths use ``/``, are relative to the workspace root and may not leave it;
    ``./a//b`` is stored as ``a/b``.
  - The experiment execution budget stays zero; no field can raise it.
  - Errors name the field and never repeat the rejected value.

Configuration fingerprint (``configuration_fingerprint``): SHA-256 of canonical
JSON (sorted keys, no whitespace) of
``{"fingerprint_version": 1, "configuration": <every validated field>}``.
Every field participates, defaults and credential reference names included.
The workspace location and anything outside the file do not. Key order, the
order of name sets, ``1`` versus ``1.0`` for a number field and the spelling of
an equivalent relative path do not change it. Other strings are compared as
written.
"""

from __future__ import annotations

import ipaddress
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agents.corpus_identity import CORPUS_POLICIES, DEFAULT_CORPUS_POLICY
from agents.method_development import MethodBudget
from agents.method_stage import DEFAULT_METHOD_BUDGET
from agents.research_refinement import RefinementPolicy
from config.settings import RETRIEVAL_MODES, RetrievalSettings
from credentials.reference import REFERENCE_PATTERN, looks_like_key
from persistence.repository import canonical_fingerprint
from science.physics_workflow import ALGORITHM_DOMAINS, PHYSICS_DOMAINS

CONFIG_FILENAME = "arc-workspace.json"
WORKSPACE_SCHEMA_VERSION = 1
SUPPORTED_WORKSPACE_SCHEMA_VERSIONS = (WORKSPACE_SCHEMA_VERSION,)
CONFIG_FINGERPRINT_VERSION = 1
MAX_CONFIG_BYTES = 1_048_576

Role = Literal[
    "default",
    "planner",
    "synthesizer",
    "gap_detector",
    "hypothesis_generator",
    "critic",
    "research_task_planner",
    "physics_computation",
    "evidence_judge",
]
CapabilityClass = Literal["literature", "computation", "method_development"]
CAPABILITY_CLASSES = ("literature", "computation", "method_development")
DataClass = Literal["research_question", "retrieved_literature", "user_documents", "generated_artifacts", "restricted"]
DATA_CLASSES = ("research_question", "retrieved_literature", "user_documents", "generated_artifacts", "restricted")
SourceAction = Literal["search", "fetch_metadata", "fetch_full_text"]
SOURCE_ACTIONS = ("search", "fetch_metadata", "fetch_full_text")
ExecutionClass = Literal["in_process_registered", "supervised_worker", "container", "generated_code"]
EXECUTION_CLASSES = ("in_process_registered", "supervised_worker", "container", "generated_code")
DOWNLOAD_KINDS = ("model_weights", "dataset", "corpus")
# Provider failure codes a route may name for fallback or escalation. Permission, credential,
# authentication, request, budget and context failures are deliberately absent.
RetryableCode = Literal[
    "timeout",
    "connection",
    "rate_limited",
    "server_error",
    "not_found",
    "malformed_response",
    "empty_output",
    "truncated",
    "refused",
    "malformed_output",
    "schema_mismatch",
]
MOLECULAR_DOMAINS = frozenset({"molecular"})
BOUNDED_CAPABILITY_DOMAINS = frozenset({"mathematics", "statistics", "tabular"})
COMPUTATION_DOMAINS = frozenset(
    PHYSICS_DOMAINS | ALGORITHM_DOMAINS | MOLECULAR_DOMAINS | BOUNDED_CAPABILITY_DOMAINS
)

_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,63}$")
_CREDENTIAL = REFERENCE_PATTERN
_MODEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,199}$")
_SEGMENT = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_DEVICE = re.compile(r"^(cpu|mps|cuda(:[0-9]{1,2})?)$")
_NAME_RULE = "lowercase letters, digits, '_' or '-', starting with a letter, at most 64 characters"
_RETRIEVAL_DEFAULTS = {name: field.default for name, field in RetrievalSettings.model_fields.items()}


class WorkspaceError(Exception):
    """A workspace cannot be created or opened."""


class WorkspaceNotFound(WorkspaceError):
    """The workspace directory, or the parent it would be created in, is missing."""


class WorkspaceExists(WorkspaceError):
    """A configuration file is already present and overwriting was not requested."""


class WorkspaceConfigNotFound(WorkspaceError):
    """The workspace exists but holds no configuration file."""


class WorkspaceConfigError(WorkspaceError):
    """The configuration file is unreadable, malformed or invalid.

    ``errors`` lists ``{"field", "code", "message"}``. No entry repeats a rejected value.
    """

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = [dict(item) for item in errors]
        lines = [f"  {item['field']}: {item['message']}" for item in self.errors]
        super().__init__("Workspace configuration is invalid:\n" + "\n".join(lines))


def _secret_like(value: str) -> bool:
    return looks_like_key(value)


def _identifier(value: str, what: str) -> str:
    if not _NAME.match(value) or _secret_like(value):
        raise ValueError(f"{what} must use {_NAME_RULE}")
    return value


def _name_set(values: list[str], what: str) -> list[str]:
    for value in values:
        _identifier(value, what)
    if len(set(values)) != len(values):
        raise ValueError(f"{what} lists the same name more than once; keep one")
    return sorted(values)


def _class_set(values: list[str], what: str) -> list[str]:
    if len(set(values)) != len(values):
        raise ValueError(f"{what} lists the same entry more than once; keep one")
    return sorted(values)


def download_target(value: str) -> str:
    """``<kind>:<identifier>``, for example ``model_weights:sentence-transformers/all-MiniLM-L6-v2``, or ValueError."""
    kind, _, identifier = value.partition(":") if isinstance(value, str) else ("", "", "")
    if kind not in DOWNLOAD_KINDS or not _MODEL.match(identifier) or _secret_like(identifier):
        raise ValueError(f"download targets are <kind>:<identifier> with kind one of {', '.join(DOWNLOAD_KINDS)}")
    return value


def dataset_identifier(value: str) -> str:
    """Canonical workspace-relative dataset path, or ValueError."""
    if not isinstance(value, str) or _secret_like(value):
        raise ValueError("datasets are workspace-relative paths")
    return _relative_path(value)


def _relative_path(value: str) -> str:
    """Canonical form of a workspace-relative path, or ValueError."""
    if not value or "\x00" in value:
        raise ValueError("path must be a non-empty relative path")
    if "\\" in value:
        raise ValueError("path must use '/' as the separator")
    if value.startswith("/") or PureWindowsPath(value).drive or PureWindowsPath(value).is_absolute():
        raise ValueError("path must be relative to the workspace root")
    parts = [part for part in PurePosixPath(value).parts if part != "."]
    if any(part == ".." for part in parts):
        raise ValueError("path may not leave the workspace ('..' is not allowed)")
    if not parts:
        raise ValueError("path must name a file inside the workspace")
    return "/".join(parts)


def _url_parts(value: str) -> tuple[str, str]:
    """Scheme and host of a provider URL, or ValueError. The URL is never echoed."""
    try:
        parts = urlsplit(value)
        _ = parts.port
    except ValueError:
        raise ValueError("base_url is not a valid URL") from None
    if parts.scheme not in {"http", "https"}:
        raise ValueError("base_url must start with http:// or https://")
    if parts.username is not None or parts.password is not None:
        raise ValueError("base_url may not contain a user name or password; use a credential reference")
    if parts.query or parts.fragment:
        raise ValueError("base_url may not contain a query or fragment; keys belong in a credential reference")
    if not parts.hostname:
        raise ValueError("base_url must name a host")
    return parts.scheme, parts.hostname


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


ModelCapabilityName = Literal[
    "text",
    "structured_json",
    "tools",
    "streaming",
    "vision",
    "embeddings",
    "rerank",
]
MODEL_CAPABILITY_NAMES = (
    "text",
    "structured_json",
    "tools",
    "streaming",
    "vision",
    "embeddings",
    "rerank",
)
CapabilityProvenance = Literal[
    "provider_declared",
    "model_documented",
    "endpoint_probed",
    "arc_integration_tested",
]
CAPABILITY_PROVENANCE_CLASSES = (
    "provider_declared",
    "model_documented",
    "endpoint_probed",
    "arc_integration_tested",
)


class ModelCapabilityRecord(_Model):
    """Operator-recorded capabilities for one model id on a provider (M2).

    ``capabilities`` and ``capability_provenance`` must name the same set.
    Provenance is never inferred from the model name.
    """

    capabilities: list[ModelCapabilityName] = Field(default_factory=list)
    capability_provenance: dict[str, CapabilityProvenance] = Field(default_factory=dict)

    @field_validator("capabilities")
    @classmethod
    def _capabilities(cls, value: list[ModelCapabilityName]) -> list[ModelCapabilityName]:
        if len(value) != len(set(value)):
            raise ValueError("capabilities lists the same capability more than once; keep one")
        return list(value)

    @field_validator("capability_provenance")
    @classmethod
    def _provenance(cls, value: dict[str, CapabilityProvenance]) -> dict[str, CapabilityProvenance]:
        for key in value:
            if key not in MODEL_CAPABILITY_NAMES:
                raise ValueError(
                    "capability_provenance keys must be text, structured_json, tools, streaming, "
                    "vision, embeddings or rerank"
                )
        return dict(value)

    @model_validator(mode="after")
    def _aligned(self) -> ModelCapabilityRecord:
        caps = set(self.capabilities)
        prov = set(self.capability_provenance)
        if caps != prov:
            raise ValueError("capabilities and capability_provenance keys must match")
        return self


class ProviderConfig(_Model):
    """A model provider declared by name. ``credential`` names a stored key; it is never the key."""

    kind: Literal["openai_compatible", "scripted", "anthropic", "gemini"]
    locality: Literal["local", "remote"]
    base_url: str | None = None
    credential: str | None = None
    # OpenAI-compatible only. Native anthropic/gemini adapters ignore this field and
    # use protocol-native structured extraction (documented on each adapter).
    structured_output: Literal["json_schema", "json_object"] | None = None
    models: dict[str, ModelCapabilityRecord] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def _base_url(cls, value: str | None) -> str | None:
        if value is not None:
            _url_parts(value)
        return value

    @field_validator("credential")
    @classmethod
    def _credential(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _secret_like(value):
            raise ValueError("credential looks like a key value; store the key outside the workspace and give its name")
        if not _CREDENTIAL.match(value):
            raise ValueError(
                "credential must be a reference name: letters, digits, '_', '.' or '-', starting with a letter, "
                "at most 64 characters"
            )
        return value

    @field_validator("models")
    @classmethod
    def _models(cls, value: dict[str, ModelCapabilityRecord]) -> dict[str, ModelCapabilityRecord]:
        for model in value:
            if not _MODEL.match(model) or _secret_like(model):
                raise ValueError("models keys must be model identifiers such as 'gpt-4o-mini' or 'qwen2.5:7b'")
        return value


class RouteTarget(_Model):
    """One provider and model. ``max_output_tokens`` is sent with every request as its output limit;
    ``context_length`` is the model's window as the user configured it. Neither is ever guessed."""

    provider: str
    model: str
    max_output_tokens: int | None = Field(default=None, ge=1, le=10_000_000)
    context_length: int | None = Field(default=None, ge=1, le=100_000_000)

    @field_validator("provider")
    @classmethod
    def _provider(cls, value: str) -> str:
        return _identifier(value, "provider")

    @field_validator("model")
    @classmethod
    def _model(cls, value: str) -> str:
        if not _MODEL.match(value) or _secret_like(value):
            raise ValueError("model must be a model identifier such as 'gpt-4o-mini' or 'qwen2.5:7b'")
        return value


class RouteConfig(RouteTarget):
    """The provider and model one role uses, and the explicit alternatives after a failed call.

    ``fallbacks`` are tried in order after a failure whose code is in ``fallback_on``;
    ``escalation`` targets after a code in ``escalate_on``. Both lists are empty by
    default, so nothing is substituted unless configured. Permission, credential,
    authentication, budget and context failures can never be listed.
    """

    fallbacks: list[RouteTarget] = Field(default_factory=list, max_length=4)
    fallback_on: list[RetryableCode] = Field(default_factory=list)
    escalation: list[RouteTarget] = Field(default_factory=list, max_length=4)
    escalate_on: list[RetryableCode] = Field(default_factory=list)

    @field_validator("fallback_on", "escalate_on")
    @classmethod
    def _codes(cls, value: list[str]) -> list[str]:
        return _class_set(value, "failure codes")


_DECIMAL = re.compile(r"^(0|[1-9][0-9]{0,8})(\.[0-9]{1,12})?$")


def _price(value: str | None, what: str) -> str | None:
    if value is not None and not _DECIMAL.match(value):
        raise ValueError(f"{what} must be a decimal string such as '0.15' (no exponent, at most 12 decimal places)")
    return value


class PriceEntry(_Model):
    """What one remote model costs, as the user states it. Prices are decimal strings in ``currency``.

    ``input_price`` and ``output_price`` are charged per ``tokens_per_unit`` tokens and
    ``request_price`` per request. A missing input or output price makes the entry
    incomplete; ARC never fills one in.
    """

    currency: Literal["USD"] = "USD"
    tokens_per_unit: int = Field(default=1_000_000, ge=1, le=1_000_000_000)
    input_price: str | None = None
    output_price: str | None = None
    request_price: str = "0"

    @field_validator("input_price", "output_price", "request_price")
    @classmethod
    def _decimal(cls, value: str | None) -> str | None:
        return _price(value, "prices")


class PricingConfig(_Model):
    """User-edited prices per provider and model, and providers whose unpriced calls are explicitly allowed.

    A remote model without a complete entry is not called unless its provider is in
    ``allow_unpriced``; such calls have no guaranteed spend cap. Local providers have
    no external spend and take no entries.
    """

    prices: dict[str, dict[str, PriceEntry]] = Field(default_factory=dict)
    allow_unpriced: list[str] = Field(default_factory=list)

    @field_validator("prices")
    @classmethod
    def _keys(cls, value: dict[str, dict[str, PriceEntry]]) -> dict[str, dict[str, PriceEntry]]:
        for provider, models in value.items():
            _identifier(provider, "pricing providers")
            if not models:
                raise ValueError("each pricing provider must list at least one model; remove empty entries")
            for model in models:
                if not _MODEL.match(model) or _secret_like(model):
                    raise ValueError("pricing models must be model identifiers such as 'gpt-4o-mini'")
        return value

    @field_validator("allow_unpriced")
    @classmethod
    def _unpriced(cls, value: list[str]) -> list[str]:
        return _name_set(value, "pricing.allow_unpriced")


class Denials(_Model):
    """Explicit denials. A denial at any scope wins over every grant."""

    providers: list[str] = Field(default_factory=list)
    data_classes: list[DataClass] = Field(default_factory=list)
    literature_sources: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    downloads: list[str] = Field(default_factory=list)
    capability_classes: list[CapabilityClass] = Field(default_factory=list)
    execution_classes: list[ExecutionClass] = Field(default_factory=list)

    @field_validator("providers", "literature_sources")
    @classmethod
    def _names(cls, value: list[str]) -> list[str]:
        return _name_set(value, "deny entries")

    @field_validator("datasets")
    @classmethod
    def _datasets(cls, value: list[str]) -> list[str]:
        return _class_set([dataset_identifier(item) for item in value], "deny.datasets")

    @field_validator("downloads")
    @classmethod
    def _downloads(cls, value: list[str]) -> list[str]:
        return _class_set([download_target(item) for item in value], "deny.downloads")

    @field_validator("data_classes", "capability_classes", "execution_classes")
    @classmethod
    def _classes(cls, value: list[str]) -> list[str]:
        return _class_set(value, "deny entries")


class Permissions(_Model):
    """Grants for one scope (workspace, project or run). Anything not listed is denied.

    ``provider_data`` names the data classes each provider may receive; a granted
    provider with no entry receives ARC's own instructions only. ``source_actions``
    names what may be done with each granted literature source. A download needs
    ``downloads`` true and the target listed in ``download_targets``. ``datasets``
    are workspace-relative paths. ``deny`` lists explicit denials.
    """

    providers: list[str] = Field(default_factory=list)
    provider_data: dict[str, list[DataClass]] = Field(default_factory=dict)
    literature_sources: list[str] = Field(default_factory=list)
    source_actions: dict[str, list[SourceAction]] = Field(default_factory=dict)
    datasets: list[str] = Field(default_factory=list)
    capability_classes: list[CapabilityClass] = Field(default_factory=list)
    execution_classes: list[ExecutionClass] = Field(default_factory=list)
    local_only: bool = False
    downloads: bool = False
    download_targets: list[str] = Field(default_factory=list)
    deny: Denials = Field(default_factory=Denials)

    @field_validator("providers")
    @classmethod
    def _providers(cls, value: list[str]) -> list[str]:
        return _name_set(value, "permissions.providers")

    @field_validator("literature_sources")
    @classmethod
    def _sources(cls, value: list[str]) -> list[str]:
        return _name_set(value, "permissions.literature_sources")

    @field_validator("capability_classes")
    @classmethod
    def _classes(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("permissions.capability_classes lists the same class more than once; keep one")
        return sorted(value)

    @field_validator("execution_classes")
    @classmethod
    def _execution(cls, value: list[str]) -> list[str]:
        return _class_set(value, "permissions.execution_classes")

    @field_validator("provider_data", "source_actions")
    @classmethod
    def _per_name(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        for name, entries in value.items():
            _identifier(name, "provider and source names")
            if not entries:
                raise ValueError("each entry must list at least one class or action; remove empty entries")
            _class_set(entries, "an entry")
        return {name: sorted(entries) for name, entries in sorted(value.items())}

    @field_validator("datasets")
    @classmethod
    def _datasets(cls, value: list[str]) -> list[str]:
        return _class_set([dataset_identifier(item) for item in value], "permissions.datasets")

    @field_validator("download_targets")
    @classmethod
    def _targets(cls, value: list[str]) -> list[str]:
        return _class_set([download_target(item) for item in value], "permissions.download_targets")


def permission_errors(permissions: Permissions, providers: dict[str, ProviderConfig], prefix: str = "permissions") -> list[dict[str, str]]:
    """Contradictions in one scope's permissions, checked against the declared providers. Fails closed."""
    errors: list[dict[str, str]] = []
    deny = permissions.deny
    for name in permissions.providers:
        if name not in providers:
            errors.append(_error(f"{prefix}.providers", "unknown_provider", f"grants '{name}', which is not declared under providers"))
        elif permissions.local_only and providers[name].locality == "remote":
            errors.append(
                _error(f"{prefix}.providers", "contradiction", f"grants remote provider '{name}' while permissions.local_only is true")
            )
    for field, names in (("provider_data", list(permissions.provider_data)), ("deny.providers", deny.providers)):
        for name in names:
            if name not in providers:
                errors.append(_error(f"{prefix}.{field}", "unknown_provider", f"names '{name}', which is not declared under providers"))
    overlaps = (
        ("providers", set(permissions.providers) & set(deny.providers)),
        ("literature_sources", set(permissions.literature_sources) & set(deny.literature_sources)),
        ("datasets", set(permissions.datasets) & set(deny.datasets)),
        ("download_targets", set(permissions.download_targets) & set(deny.downloads)),
        ("capability_classes", set(permissions.capability_classes) & set(deny.capability_classes)),
        ("execution_classes", set(permissions.execution_classes) & set(deny.execution_classes)),
        ("provider_data", {item for entries in permissions.provider_data.values() for item in entries} & set(deny.data_classes)),
    )
    for field, both in overlaps:
        if both:
            errors.append(_error(f"{prefix}.{field}", "contradiction", f"grants and denies the same {len(both)} entr{'y' if len(both) == 1 else 'ies'}; keep one"))
    for name in permissions.source_actions:
        if name not in permissions.literature_sources:
            errors.append(
                _error(f"{prefix}.source_actions", "contradiction", f"names '{name}', which permissions.literature_sources does not grant")
            )
    if permissions.local_only and (permissions.literature_sources or permissions.source_actions):
        errors.append(_error(f"{prefix}.literature_sources", "contradiction", "external literature sources are granted while local_only is true"))
    if permissions.local_only and permissions.downloads:
        errors.append(_error(f"{prefix}.downloads", "contradiction", "downloads are allowed while local_only is true"))
    if permissions.download_targets and not permissions.downloads:
        errors.append(_error(f"{prefix}.download_targets", "contradiction", "lists download targets while downloads is false"))
    return errors


class Budgets(_Model):
    """Default limits for a run. ``refinement`` and ``method`` are the graph's existing budget types."""

    max_spend_usd: float = Field(default=0.0, ge=0.0, le=1_000_000.0)
    max_model_calls: int = Field(default=100, ge=0, le=100_000)
    max_input_tokens: int = Field(default=1_000_000, ge=0, le=1_000_000_000)
    max_output_tokens: int = Field(default=200_000, ge=0, le=1_000_000_000)
    max_capability_calls: int = Field(default=100, ge=0, le=100_000)
    max_retries: int = Field(default=2, ge=0, le=10)
    wall_clock_seconds: int = Field(default=3600, ge=1, le=7 * 24 * 3600)
    max_concurrent_runs: int = Field(default=1, ge=1, le=16)
    max_concurrent_operations: int = Field(default=1, ge=1, le=64)
    refinement: RefinementPolicy = Field(default_factory=RefinementPolicy)
    method: MethodBudget = Field(default_factory=lambda: DEFAULT_METHOD_BUDGET.model_copy())

    @field_validator("method", mode="before")
    @classmethod
    def _whole_numbers(cls, value: Any) -> Any:
        if isinstance(value, dict) and any(isinstance(item, bool) or not isinstance(item, int) for item in value.values()):
            raise ValueError("method budget values must be whole numbers")
        return value


class Capabilities(_Model):
    """Capabilities enabled by identifier. Nothing is discovered or loaded from this list."""

    enabled: list[str] = Field(default_factory=list)

    @field_validator("enabled")
    @classmethod
    def _enabled(cls, value: list[str]) -> list[str]:
        for identifier in value:
            capability_class(identifier)
        if len(set(value)) != len(value):
            raise ValueError("capabilities.enabled lists the same capability more than once; keep one")
        return sorted(value)


class RetrievalConfig(_Model):
    """File form of ``RetrievalSettings``; defaults are taken from it."""

    mode: str = _RETRIEVAL_DEFAULTS["mode"]
    pre_fusion_k: int = Field(default=_RETRIEVAL_DEFAULTS["pre_fusion_k"], ge=1, le=1000)
    rerank_pool: int = Field(default=_RETRIEVAL_DEFAULTS["rerank_pool"], ge=1, le=1000)
    k0: int = Field(default=_RETRIEVAL_DEFAULTS["k0"], ge=1, le=10_000)
    bm25_weight: float = Field(default=_RETRIEVAL_DEFAULTS["bm25_weight"], ge=0.0, le=100.0)
    vector_weight: float = Field(default=_RETRIEVAL_DEFAULTS["vector_weight"], ge=0.0, le=100.0)
    expand: bool = _RETRIEVAL_DEFAULTS["expand"]
    embedding_model: str = _RETRIEVAL_DEFAULTS["embedding_model"]
    reranker_model: str = _RETRIEVAL_DEFAULTS["reranker_model"]
    reranker_device: str = _RETRIEVAL_DEFAULTS["reranker_device"]
    final_k: int = Field(default=_RETRIEVAL_DEFAULTS["final_k"], ge=1, le=100)

    @field_validator("mode")
    @classmethod
    def _mode(cls, value: str) -> str:
        if value not in RETRIEVAL_MODES:
            raise ValueError(f"mode must be one of {', '.join(RETRIEVAL_MODES)}")
        return value

    @field_validator("embedding_model", "reranker_model")
    @classmethod
    def _model(cls, value: str) -> str:
        if not _MODEL.match(value) or _secret_like(value):
            raise ValueError("must be a model identifier such as 'sentence-transformers/all-MiniLM-L6-v2'")
        return value

    @field_validator("reranker_device")
    @classmethod
    def _device(cls, value: str) -> str:
        if not _DEVICE.match(value):
            raise ValueError("reranker_device must be cpu, mps, cuda or cuda:<index>")
        return value

    def to_settings(self) -> RetrievalSettings:
        """The same values as ``RetrievalSettings``. Every field is passed, so the environment cannot change them."""
        values = {
            (field.validation_alias if isinstance(field.validation_alias, str) else name): getattr(self, name)
            for name, field in RetrievalSettings.model_fields.items()
        }
        return RetrievalSettings(**values)


class CorpusConfig(_Model):
    """Where the chunk catalog lives and how it is retrieved. The catalog is not read here."""

    catalog: str | None = None
    policy: str = DEFAULT_CORPUS_POLICY
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    @field_validator("catalog")
    @classmethod
    def _catalog(cls, value: str | None) -> str | None:
        return None if value is None else _relative_path(value)

    @field_validator("policy")
    @classmethod
    def _policy(cls, value: str) -> str:
        if value not in CORPUS_POLICIES:
            raise ValueError(f"policy must be one of {', '.join(sorted(CORPUS_POLICIES))}")
        return value


class WorkspaceConfig(_Model):
    """The whole configuration file."""

    schema_version: Literal[1] = WORKSPACE_SCHEMA_VERSION
    providers: dict[str, ProviderConfig] = Field(default_factory=dict)
    routing: dict[Role, RouteConfig] = Field(default_factory=dict)
    permissions: Permissions = Field(default_factory=Permissions)
    budgets: Budgets = Field(default_factory=Budgets)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    capabilities: Capabilities = Field(default_factory=Capabilities)
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)

    @field_validator("providers")
    @classmethod
    def _provider_names(cls, value: dict[str, ProviderConfig]) -> dict[str, ProviderConfig]:
        for name in value:
            _identifier(name, "provider names")
        return value


def capability_class(identifier: str) -> str:
    """The capability class of a built-in identifier, or ValueError.

    ``literature_review``, ``registered_operations:<domain>`` for a registered
    computation domain, or ``method_development:<domain>:<representation>``.
    """
    parts = identifier.split(":") if isinstance(identifier, str) else []
    if parts == ["literature_review"]:
        return "literature"
    if len(parts) == 2 and parts[0] == "registered_operations":
        if parts[1] not in COMPUTATION_DOMAINS:
            raise ValueError(
                f"registered_operations domain must be one of {', '.join(sorted(COMPUTATION_DOMAINS))}"
            )
        return "computation"
    if len(parts) == 3 and parts[0] == "method_development" and all(_SEGMENT.match(part) for part in parts[1:]):
        return "method_development"
    raise ValueError(
        "capability identifiers are literature_review, registered_operations:<domain> or "
        "method_development:<domain>:<representation>"
    )


def _error(field: str, code: str, message: str) -> dict[str, str]:
    return {"field": field, "code": code, "message": message}


def _location(loc: tuple[Any, ...]) -> str:
    parts = []
    for part in loc:
        text = str(part)
        parts.append("<redacted>" if len(text) > 64 or _secret_like(text) else text)
    return ".".join(parts) or "(root)"


def _field_errors(exc: ValidationError) -> list[dict[str, str]]:
    errors = []
    for item in exc.errors(include_url=False, include_input=False, include_context=False):
        message = item["msg"]
        if item["type"] == "extra_forbidden":
            message = "unknown field; remove it or correct the spelling"
        elif message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        errors.append(_error(_location(tuple(item["loc"])), item["type"], message))
    return errors


def _contradictions(config: WorkspaceConfig) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    providers = config.providers
    granted = set(config.permissions.providers)
    for name, provider in sorted(providers.items()):
        path = f"providers.{name}"
        if provider.kind == "scripted":
            if provider.locality != "local":
                errors.append(_error(f"{path}.locality", "contradiction", "a scripted provider runs in process; set locality to local"))
            if provider.base_url is not None:
                errors.append(_error(f"{path}.base_url", "contradiction", "a scripted provider has no server; remove base_url"))
            if provider.credential is not None:
                errors.append(_error(f"{path}.credential", "contradiction", "a scripted provider uses no credential; remove it"))
            continue
        if provider.kind in ("anthropic", "gemini") and provider.structured_output is not None:
            errors.append(
                _error(
                    f"{path}.structured_output",
                    "contradiction",
                    f"kind {provider.kind!r} uses native structured extraction; remove structured_output "
                    "(OpenAI response_format modes do not apply)",
                )
            )
        if provider.base_url is None:
            if provider.locality == "local":
                example = (
                    "http://127.0.0.1:8080"
                    if provider.kind in ("anthropic", "gemini")
                    else "http://127.0.0.1:8000/v1"
                )
                errors.append(
                    _error(f"{path}.base_url", "missing", f"a local provider needs base_url, for example {example}")
                )
            continue
        scheme, host = _url_parts(provider.base_url)
        loopback = _is_loopback(host)
        if provider.locality == "local" and not loopback:
            errors.append(
                _error(
                    f"{path}.base_url",
                    "contradiction",
                    "a local provider must use localhost, 127.0.0.1 or ::1; declare a server on another machine as remote",
                )
            )
        if provider.locality == "remote" and scheme == "http" and not loopback:
            errors.append(_error(f"{path}.base_url", "contradiction", "a remote provider must use https"))
    errors.extend(permission_errors(config.permissions, providers))
    for role, route in sorted(config.routing.items()):
        path = f"routing.{role}.provider"
        if route.provider not in providers:
            errors.append(_error(path, "unknown_provider", f"'{route.provider}' is not declared under providers"))
        elif route.provider not in granted:
            errors.append(_error(path, "not_permitted", f"'{route.provider}' is not granted in permissions.providers"))
        errors.extend(_route_errors(f"routing.{role}", route, providers, granted))
    errors.extend(_pricing_errors(config.pricing, providers))
    classes = set(config.permissions.capability_classes)
    for identifier in config.capabilities.enabled:
        kind = capability_class(identifier)
        if kind not in classes:
            errors.append(
                _error(
                    "capabilities.enabled",
                    "not_permitted",
                    f"'{identifier}' is a {kind} capability, which permissions.capability_classes does not grant",
                )
            )
    if (
        "literature_review" in config.capabilities.enabled
        and config.corpus.catalog is None
        and not config.permissions.literature_sources
    ):
        errors.append(
            _error(
                "corpus.catalog",
                "missing",
                "literature_review needs a corpus catalog or granted literature_sources (arxiv/openalex/crossref)",
            )
        )
    retrieval = config.corpus.retrieval
    if retrieval.mode == "hybrid_rrf_rerank" and retrieval.final_k > retrieval.rerank_pool:
        errors.append(
            _error("corpus.retrieval.final_k", "range", "final_k cannot exceed rerank_pool when mode is hybrid_rrf_rerank")
        )
    if retrieval.bm25_weight == 0 and retrieval.vector_weight == 0:
        errors.append(
            _error("corpus.retrieval.vector_weight", "contradiction", "bm25_weight and vector_weight cannot both be 0")
        )
    return errors


def _route_errors(path: str, route: RouteConfig, providers: dict[str, ProviderConfig], granted: set[str]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    seen = {(route.provider, route.model)}
    for field, targets in (("fallbacks", route.fallbacks), ("escalation", route.escalation)):
        for index, target in enumerate(targets):
            where = f"{path}.{field}.{index}.provider"
            if target.provider not in providers:
                errors.append(_error(where, "unknown_provider", f"'{target.provider}' is not declared under providers"))
            elif target.provider not in granted:
                errors.append(_error(where, "not_permitted", f"'{target.provider}' is not granted in permissions.providers"))
            if (target.provider, target.model) in seen:
                errors.append(_error(f"{path}.{field}", "contradiction", "lists a provider and model that this route already uses; keep one"))
            seen.add((target.provider, target.model))
    for codes, targets, field in (("fallback_on", route.fallbacks, "fallbacks"), ("escalate_on", route.escalation, "escalation")):
        if getattr(route, codes) and not targets:
            errors.append(_error(f"{path}.{codes}", "contradiction", f"names failure codes but {field} is empty"))
        if targets and not getattr(route, codes):
            errors.append(_error(f"{path}.{codes}", "missing", f"{field} is set but no failure code triggers it"))
    if set(route.fallback_on) & set(route.escalate_on):
        errors.append(_error(f"{path}.escalate_on", "contradiction", "a failure code cannot trigger both fallback and escalation"))
    return errors


def _pricing_errors(pricing: PricingConfig, providers: dict[str, ProviderConfig]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for field, names in (("pricing.prices", sorted(pricing.prices)), ("pricing.allow_unpriced", pricing.allow_unpriced)):
        for name in names:
            if name not in providers:
                errors.append(_error(field, "unknown_provider", f"names '{name}', which is not declared under providers"))
            elif providers[name].locality == "local":
                errors.append(_error(field, "contradiction", f"'{name}' is local; local inference has no external spend to price"))
    return errors


def validate_config(data: Any) -> WorkspaceConfig:
    """Validate a decoded configuration. Raises ``WorkspaceConfigError`` with every field error found."""
    if not isinstance(data, dict):
        raise WorkspaceConfigError([_error("(root)", "type", "the configuration must be a JSON object")])
    if "schema_version" not in data:
        raise WorkspaceConfigError(
            [_error("schema_version", "missing", f"add \"schema_version\": {WORKSPACE_SCHEMA_VERSION}")]
        )
    version = data["schema_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise WorkspaceConfigError([_error("schema_version", "type", "schema_version must be a whole number")])
    if version not in SUPPORTED_WORKSPACE_SCHEMA_VERSIONS:
        raise WorkspaceConfigError(
            [
                _error(
                    "schema_version",
                    "unsupported_version",
                    f"version {version} is not supported; this ARC reads version {WORKSPACE_SCHEMA_VERSION}",
                )
            ]
        )
    errors: list[dict[str, str]] = []
    config: WorkspaceConfig | None = None
    try:
        config = WorkspaceConfig.model_validate(data)
    except ValidationError as exc:
        errors = _field_errors(exc)
    if config is None:
        raise WorkspaceConfigError(errors)
    errors = _contradictions(config)
    if errors:
        raise WorkspaceConfigError(errors)
    return config


def config_record(config: WorkspaceConfig) -> dict[str, Any]:
    """Every validated field as plain JSON values."""
    return config.model_dump(mode="json")


def serialize_config(config: WorkspaceConfig) -> str:
    """Deterministic file text: sorted keys, two-space indent, ASCII, one trailing newline."""
    return json.dumps(config_record(config), indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def configuration_fingerprint(config: WorkspaceConfig) -> str:
    """Fingerprint of the canonical configuration; see the module docstring."""
    return canonical_fingerprint({"fingerprint_version": CONFIG_FINGERPRINT_VERSION, "configuration": config_record(config)})


class _DuplicateKey(Exception):
    pass


class _BadConstant(Exception):
    pass


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _no_constant(name: str) -> Any:
    raise _BadConstant(name)


def parse_config_text(raw: bytes) -> WorkspaceConfig:
    """Decode and validate file bytes. Messages give positions, never content."""
    problem: dict[str, str] | None = None
    data: Any = None
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        problem = _error("(file)", "encoding", f"{CONFIG_FILENAME} must be UTF-8 text")
    else:
        try:
            data = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
        except json.JSONDecodeError as exc:
            problem = _error(
                "(file)", "malformed", f"{CONFIG_FILENAME} is not valid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"
            )
        except _DuplicateKey:
            problem = _error("(file)", "duplicate_key", f"{CONFIG_FILENAME} repeats a key inside one object; keep one")
        except _BadConstant:
            problem = _error("(file)", "malformed", f"{CONFIG_FILENAME} uses NaN or Infinity, which are not allowed")
    if problem is not None:
        raise WorkspaceConfigError([problem])
    return validate_config(data)


@dataclass(frozen=True)
class Workspace:
    """An opened workspace. Holds a validated configuration; builds nothing from it."""

    root: Path
    config: WorkspaceConfig

    @property
    def config_path(self) -> Path:
        return self.root / CONFIG_FILENAME

    @property
    def fingerprint(self) -> str:
        return configuration_fingerprint(self.config)

    def manifest_record(self) -> dict[str, Any]:
        """What a run manifest records about this configuration."""
        return {"config_schema_version": self.config.schema_version, "config_fingerprint": self.fingerprint}

    def resolve(self, relative: str) -> Path:
        """Absolute path of a workspace-relative path. Refuses a path that leaves the workspace, links included."""
        try:
            canonical = _relative_path(relative)
        except ValueError as exc:
            raise WorkspaceError(str(exc)) from None
        path = self.root.joinpath(*canonical.split("/"))
        if not path.resolve().is_relative_to(self.root.resolve()):
            raise WorkspaceError("path resolves outside the workspace")
        return path

    def catalog_path(self) -> Path | None:
        catalog = self.config.corpus.catalog
        return None if catalog is None else self.resolve(catalog)


def _root(path: str | os.PathLike[str]) -> Path:
    text = os.fspath(path)
    if not text:
        raise WorkspaceError("workspace path is empty")
    return Path(text).resolve()


def init_workspace(
    path: str | os.PathLike[str],
    config: WorkspaceConfig | None = None,
    *,
    overwrite: bool = False,
) -> Workspace:
    """Create the workspace directory if needed and write its configuration.

    The parent directory must exist; only the workspace directory itself is
    created. An existing configuration file is kept unless ``overwrite`` is
    true. Nothing is written outside the workspace.
    """
    root = _root(path)
    validated = validate_config(config_record(config if config is not None else WorkspaceConfig()))
    data = serialize_config(validated).encode("ascii")
    if root.exists():
        if not root.is_dir():
            raise WorkspaceError(f"{root} exists and is not a directory")
    else:
        if not root.parent.is_dir():
            raise WorkspaceNotFound(f"{root.parent} does not exist; create it before initialising a workspace in it")
        root.mkdir()
    target = root / CONFIG_FILENAME
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise WorkspaceError(f"{target} is not a regular file; remove it before initialising")
    if overwrite:
        handle, temporary = tempfile.mkstemp(dir=root, prefix=f".{CONFIG_FILENAME}.", suffix=".tmp")
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(data)
            os.replace(temporary, target)
        except BaseException:
            if os.path.exists(temporary):
                os.unlink(temporary)
            raise
    else:
        try:
            stream = open(target, "xb")
        except FileExistsError:
            raise WorkspaceExists(
                f"{target} already exists; open it with load_workspace or pass overwrite=True to replace it"
            ) from None
        try:
            with stream:
                stream.write(data)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
    return Workspace(root=root, config=validated)


def load_workspace(path: str | os.PathLike[str]) -> Workspace:
    """Open an existing workspace and validate its configuration. Nothing is created or written."""
    root = _root(path)
    if not root.exists():
        raise WorkspaceNotFound(f"workspace {root} does not exist; create it with init_workspace")
    if not root.is_dir():
        raise WorkspaceNotFound(f"workspace {root} is not a directory")
    target = root / CONFIG_FILENAME
    if not target.exists() and not target.is_symlink():
        raise WorkspaceConfigNotFound(f"{target} is missing; create it with init_workspace")
    if target.is_symlink() or not target.is_file():
        raise WorkspaceConfigError([_error("(file)", "not_a_file", f"{CONFIG_FILENAME} must be a regular file in the workspace")])
    problem: dict[str, str] | None = None
    raw = b""
    try:
        if target.stat().st_size > MAX_CONFIG_BYTES:
            problem = _error("(file)", "too_large", f"{CONFIG_FILENAME} is larger than {MAX_CONFIG_BYTES} bytes")
        else:
            raw = target.read_bytes()
    except OSError as exc:
        problem = _error("(file)", "unreadable", f"{CONFIG_FILENAME} cannot be read ({exc.strerror or type(exc).__name__})")
    if problem is not None:
        raise WorkspaceConfigError([problem])
    return Workspace(root=root, config=parse_config_text(raw))
