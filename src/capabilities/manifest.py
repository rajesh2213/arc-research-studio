"""Capability manifest contract (CP-01).

A capability manifest describes one capability well enough for the runtime to
inspect its identity, inputs and outputs, permission and execution
requirements, resource and cost estimates, dependencies, licence, limitations
and reproducibility without importing or invoking it. It is declarative data:
validating a manifest loads nothing, runs nothing and grants nothing.

Vocabularies are the existing ones, not copies: capability, execution and data
classes, source actions and download targets come from the workspace
configuration and PM-01 (``config.workspace``), evidence kinds from the E1
decision records (``agents.decision_record``), and stored artifact kinds and
media types from the artifact store (``persistence.models``).

Rules:
  - ``manifest_version`` must be 1 and is checked before anything else.
  - Every field is required; there are no defaults. A field that may be
    unknown (a resource limit, a token estimate, a dependency version) takes
    an explicit ``null``.
  - Unknown fields are rejected at every level and values are not coerced
    (``"1"`` is not a number).
  - Sets (task types, evidence kinds, side effects, data classes, download
    targets, recorded items, source actions) refuse duplicates and are stored
    sorted, so their order does not change the fingerprint.
  - Declarations must agree with each other; ``capability_manifest_errors``
    names every disagreement (see ``_contradictions``).
  - Errors are ``{"field", "code", "message"}`` and never repeat a rejected value.

Permissions: ``permission_requests`` lists the PM-01 checks a manifest needs
(capability class, execution class, external literature sources and actions,
downloads, and any dataset dependency) and ``check_manifest_permissions`` asks
a ``PermissionPolicy`` or ``PermissionAuthorizer`` for each. A declaration is
not a grant: an empty policy denies every request. Model calls are still
authorised per call by the provider (the manifest's ``data_classes`` say what
it will send). A dataset the run names, beyond those dependencies, is checked
with ``check_dataset`` when the run names it.

Side effects, each tied to the declaration that makes it true:
  - ``model_calls`` — ``cost.max_model_calls`` is above zero and ``data_classes`` is non-empty.
  - ``network`` — a literature source, a download, or non-zero ``external_spend_usd``.
  - ``reads_workspace_datasets`` — the capability may read workspace datasets.
    Required when a dependency has kind ``dataset``. Without one, the run names
    the dataset and PM-01 still decides.
  - ``writes_artifacts`` — an output names a ``stored_kind``.
  - ``spawns_process`` — ``execution_class`` is ``supervised_worker`` or ``container``.

The execution class is the environment the capability needs (the PM-01
``ExecutionClass``). Declaring ``supervised_worker``, ``container`` or
``generated_code`` does not make that class available; PM-01 still refuses it
while its prerequisite is unmet. ``reproducibility.recorded`` may include
``environment`` as something a call records. It is not a grant.

Budgets: ``cost`` and ``resources`` are estimates and declared limits. BG-01
reserves and charges capability and model calls at run time, whatever a
manifest says; enforcing the declared time and size limits is BG-04.

Manifest fingerprint: SHA-256 of canonical JSON of
``{"manifest_fingerprint_version": 1, "manifest": <validated manifest>}``.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from agents.decision_record import EvidenceKind
from capabilities.schema_subset import schema_errors
from config.workspace import (
    _MODEL,
    CapabilityClass,
    DataClass,
    ExecutionClass,
    SourceAction,
    _field_errors,
    _price,
    capability_class,
    dataset_identifier,
    download_target,
)
from credentials.reference import KEY_PREFIXES, looks_like_key
from persistence.repository import canonical_fingerprint

MANIFEST_VERSION = 1
SUPPORTED_MANIFEST_VERSIONS = (MANIFEST_VERSION,)
MANIFEST_FINGERPRINT_VERSION = 1
MAX_MANIFEST_BYTES = 262_144

# Same values, in the same order, as persistence.models.STORED_ARTIFACT_KINDS and STORED_MEDIA_TYPES.
StoredArtifactKind = Literal["report", "table", "figure", "data", "log", "structure", "trajectory", "other"]
MediaType = Literal[
    "application/json",
    "text/plain",
    "text/markdown",
    "text/csv",
    "text/tab-separated-values",
    "image/png",
    "image/jpeg",
    "application/octet-stream",
]
SideEffect = Literal["model_calls", "network", "reads_workspace_datasets", "writes_artifacts", "spawns_process"]
SIDE_EFFECTS = ("model_calls", "network", "reads_workspace_datasets", "writes_artifacts", "spawns_process")
DependencyKind = Literal["python_package", "capability", "model", "dataset", "corpus", "system_tool"]
Determinism = Literal["deterministic", "seeded", "nondeterministic"]
RecordedItem = Literal["capability_version", "input_fingerprint", "output_fingerprint", "seed", "dependency_versions", "environment"]
ALWAYS_RECORDED = ("capability_version", "input_fingerprint", "output_fingerprint")
# First segments of the identifiers ``capabilities.enabled`` accepts (``config.workspace.capability_class``).
BUILTIN_PREFIXES = frozenset({"literature_review", "registered_operations", "method_development"})
# Execution classes that run outside the ARC process and therefore start one.
PROCESS_EXECUTION_CLASSES = frozenset({"supervised_worker", "container"})

# ``literature_review``, ``registered_operations:physics``, ``method_development:d3:program``: up to four segments.
_ID = re.compile(r"^[a-z][a-z0-9_]{0,63}(?::[a-z][a-z0-9_]{0,63}){0,3}$")
_TOKEN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SEMVER = re.compile(
    r"^(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})\.(0|[1-9][0-9]{0,5})"
    r"(?:-((?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?$"
)
_PACKAGE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,98}[A-Za-z0-9])?$")
_CONSTRAINT = re.compile(r"^(?:==|>=|<=|~=|!=|<|>)\s*[0-9A-Za-z.*+!-]{1,40}(?:\s*,\s*(?:==|>=|<=|~=|!=|<|>)\s*[0-9A-Za-z.*+!-]{1,40}){0,4}$")
_LICENCE_ID = re.compile(r"^(?:LicenseRef-[A-Za-z0-9.-]{1,64}|[A-Za-z0-9][A-Za-z0-9.+-]{0,63})$")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class CapabilityManifestError(ValueError):
    """A capability manifest is malformed or inconsistent.

    ``errors`` lists ``{"field", "code", "message"}``. No entry repeats a rejected value.
    """

    def __init__(self, errors: list[dict[str, str]]) -> None:
        self.errors = [dict(item) for item in errors]
        lines = [f"  {item['field']}: {item['message']}" for item in self.errors]
        super().__init__("Capability manifest is invalid:\n" + "\n".join(lines))


def _error(field: str, code: str, message: str) -> dict[str, str]:
    return {"field": field, "code": code, "message": message}


def _text(value: str, limit: int) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("must be non-blank text")
    if len(stripped) > limit:
        raise ValueError(f"must be at most {limit} characters")
    if _CONTROL.search(stripped):
        raise ValueError("must not contain control characters")
    if any(word.strip("\"'`(),;:").lower().startswith(KEY_PREFIXES) for word in stripped.split()):
        raise ValueError("must not contain anything that looks like a credential")
    return stripped


def _token(value: str, what: str) -> str:
    if not _TOKEN.match(value):
        raise ValueError(f"{what} must be lowercase letters, digits or '_', starting with a letter, at most 64 characters")
    return value


def _token_set(values: list[str], what: str) -> list[str]:
    for value in values:
        _token(value, what)
    return _distinct(values, what)


def _distinct(values: list[Any], what: str) -> list[Any]:
    if len(set(values)) != len(values):
        raise ValueError(f"{what} lists the same entry more than once; keep one")
    return sorted(values)


def capability_version(value: str) -> str:
    """A semantic version ``MAJOR.MINOR.PATCH`` with an optional pre-release, or ValueError."""
    if not isinstance(value, str) or not _SEMVER.match(value):
        raise ValueError("version must be a semantic version such as '1.0.0' or '0.3.1-rc.1'")
    return value


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, populate_by_name=False)


class Condition(_Model):
    """A precondition the runtime must establish before a call, or a postcondition the capability guarantees after one."""

    id: str
    description: str

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        return _token(value, "condition ids")

    @field_validator("description")
    @classmethod
    def _description(cls, value: str) -> str:
        return _text(value, 1000)


class Port(_Model):
    """One input or output: its name, artifact type, media type and, for JSON, its schema.

    ``required`` means the input must be supplied, or the output is always produced.
    ``stored_kind`` names the artifact-store kind when the value is stored as an artifact.
    """

    name: str
    artifact_type: str
    description: str
    required: bool
    media_type: MediaType
    json_schema: dict[str, Any] | None = Field(alias="schema")
    stored_kind: StoredArtifactKind | None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        return _token(value, "port names")

    @field_validator("artifact_type")
    @classmethod
    def _artifact_type(cls, value: str) -> str:
        return _token(value, "artifact types")

    @field_validator("description")
    @classmethod
    def _description(cls, value: str) -> str:
        return _text(value, 1000)


class Execution(_Model):
    """How the capability runs (a PM-01 execution class) and the side effects a call may have; empty means none."""

    execution_class: ExecutionClass
    side_effects: list[SideEffect]

    @field_validator("side_effects")
    @classmethod
    def _side_effects(cls, value: list[str]) -> list[str]:
        return _distinct(value, "execution.side_effects")


class PermissionRequirements(_Model):
    """What PM-01 must grant beyond the capability and execution class. Declaring a requirement grants nothing.

    ``data_classes``: data the capability sends to model providers (empty when it calls none).
    ``literature_sources``: external sources and the actions used on each.
    ``download_targets``: ``<kind>:<identifier>`` targets the capability may download.
    """

    data_classes: list[DataClass]
    literature_sources: dict[str, list[SourceAction]]
    download_targets: list[str]

    @field_validator("data_classes")
    @classmethod
    def _data_classes(cls, value: list[str]) -> list[str]:
        return _distinct(value, "permissions.data_classes")

    @field_validator("literature_sources")
    @classmethod
    def _sources(cls, value: dict[str, list[str]]) -> dict[str, list[str]]:
        result = {}
        for source, actions in sorted(value.items()):
            _token(source, "literature source names")
            if not actions:
                raise ValueError("each literature source lists at least one action")
            result[source] = _distinct(actions, "source actions")
        return result

    @field_validator("download_targets")
    @classmethod
    def _downloads(cls, value: list[str]) -> list[str]:
        for target in value:
            download_target(target)
        return _distinct(value, "permissions.download_targets")


class Resources(_Model):
    """Declared resource limits and estimates per call; ``null`` means not declared. Enforcement is BG-04."""

    max_seconds_per_call: float | None = Field(gt=0, le=86_400)
    estimated_seconds_per_call: float | None = Field(gt=0, le=86_400)
    max_input_bytes: int | None = Field(ge=1, le=1_099_511_627_776)
    max_output_bytes: int | None = Field(ge=1, le=1_099_511_627_776)


class CostEstimate(_Model):
    """Worst-case cost of one call, for planning; BG-01 charges what actually happens.

    ``external_spend_usd`` is spend outside model providers (paid services), a
    decimal string, ``"0"`` when there is none. Model spend comes from the
    workspace price table (BG-02) for the model calls declared here.
    """

    max_model_calls: int = Field(ge=0, le=10_000)
    max_input_tokens: int | None = Field(ge=1, le=1_000_000_000)
    max_output_tokens: int | None = Field(ge=1, le=1_000_000_000)
    external_spend_usd: str

    @field_validator("external_spend_usd")
    @classmethod
    def _spend(cls, value: str) -> str:
        _price(value, "external_spend_usd")
        return value


class Dependency(_Model):
    """Something the capability needs: a Python package, another capability, a model, a dataset, a corpus or a system tool."""

    kind: DependencyKind
    name: str
    version: str | None

    @model_validator(mode="after")
    def _shape(self) -> Dependency:
        name, kind = self.name, self.kind
        if kind == "python_package" and not _PACKAGE.match(name):
            raise ValueError("a python_package name is a distribution name such as 'numpy'")
        if kind == "capability":
            if not _ID.match(name):
                raise ValueError("a capability dependency names a capability id")
            if self.version is not None and not _CONSTRAINT.match(self.version):
                capability_version(self.version)
        if kind == "model" and (not _MODEL.match(name) or looks_like_key(name)):
            raise ValueError("a model dependency names a model identifier such as 'sentence-transformers/all-MiniLM-L6-v2'")
        if kind == "dataset":
            name = dataset_identifier(name)
        if kind in ("corpus", "system_tool"):
            _token(name, f"{kind} names")
        if self.version is not None and kind != "capability" and not (_CONSTRAINT.match(self.version) or _SEMVER.match(self.version)):
            raise ValueError("version is a version such as '1.2.0' or a constraint such as '>=1.26,<2'")
        if name != self.name:
            return self.model_copy(update={"name": name})
        return self


class Licence(_Model):
    """The capability's licence as an SPDX expression, for example ``MIT`` or ``Apache-2.0 OR MIT``."""

    expression: str

    @field_validator("expression")
    @classmethod
    def _expression(cls, value: str) -> str:
        return spdx_expression(value)


class Reproducibility(_Model):
    """How repeatable a call is and what each call records so it can be repeated or audited."""

    determinism: Determinism
    recorded: list[RecordedItem]

    @field_validator("recorded")
    @classmethod
    def _recorded(cls, value: list[str]) -> list[str]:
        return _distinct(value, "reproducibility.recorded")


class CapabilityManifest(_Model):
    """One capability, described without loading or invoking it."""

    manifest_version: Literal[1]
    id: str
    version: str
    title: str
    summary: str
    capability_class: CapabilityClass
    task_types: list[str] = Field(min_length=1)
    inputs: list[Port] = Field(min_length=1)
    outputs: list[Port] = Field(min_length=1)
    preconditions: list[Condition]
    postconditions: list[Condition]
    evidence_kinds: list[EvidenceKind]
    execution: Execution
    permissions: PermissionRequirements
    resources: Resources
    cost: CostEstimate
    dependencies: list[Dependency]
    licence: Licence
    known_limitations: list[str] = Field(min_length=1)
    reproducibility: Reproducibility

    @field_validator("id")
    @classmethod
    def _id(cls, value: str) -> str:
        if not _ID.match(value):
            raise ValueError(
                "capability ids are lowercase segments separated by ':', such as 'literature_review' or 'registered_operations:physics'"
            )
        return value

    @field_validator("version")
    @classmethod
    def _version(cls, value: str) -> str:
        return capability_version(value)

    @field_validator("title")
    @classmethod
    def _title(cls, value: str) -> str:
        return _text(value, 120)

    @field_validator("summary")
    @classmethod
    def _summary(cls, value: str) -> str:
        return _text(value, 2000)

    @field_validator("task_types")
    @classmethod
    def _task_types(cls, value: list[str]) -> list[str]:
        return _token_set(value, "task types")

    @field_validator("evidence_kinds")
    @classmethod
    def _evidence_kinds(cls, value: list[str]) -> list[str]:
        return _distinct(value, "evidence_kinds")

    @field_validator("known_limitations")
    @classmethod
    def _limitations(cls, value: list[str]) -> list[str]:
        return [_text(item, 1000) for item in value]

    @property
    def key(self) -> tuple[str, str]:
        return self.id, self.version

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint({"manifest_fingerprint_version": MANIFEST_FINGERPRINT_VERSION, "manifest": self.document()})

    def document(self) -> dict[str, Any]:
        """The validated manifest as JSON data, in its file form."""
        return self.model_dump(mode="json", by_alias=True)

    def record(self) -> dict[str, Any]:
        """Identity and fingerprint, as a run manifest or event would cite the capability."""
        return {"id": self.id, "version": self.version, "capability_class": self.capability_class, "fingerprint": self.fingerprint}

    def permission_requests(self) -> list[tuple[str, str]]:
        """The PM-01 checks (action, target) this capability needs before it may be selected."""
        requests = [("capability", self.capability_class), ("execution", self.execution.execution_class)]
        for source, actions in self.permissions.literature_sources.items():
            requests += [("literature_source", f"{source}:{action}") for action in actions]
        requests += [("download", target) for target in self.permissions.download_targets]
        requests += [("dataset_read", dependency.name) for dependency in self.dependencies if dependency.kind == "dataset"]
        return requests


def spdx_expression(value: str) -> str:
    """An SPDX licence expression of identifiers joined by AND, OR and WITH, with parentheses, or ValueError."""
    message = "licence must be an SPDX expression such as 'MIT', 'Apache-2.0 OR MIT' or 'LicenseRef-arc-internal'"
    if not isinstance(value, str) or not value.strip() or len(value) > 200:
        raise ValueError(message)
    tokens = re.findall(r"\(|\)|[^\s()]+", value)
    depth, expect_operand, after_with = 0, True, False
    for token in tokens:
        if token == "(":
            if not expect_operand or after_with:
                raise ValueError(message)
            depth += 1
        elif token == ")":
            depth -= 1
            if expect_operand or depth < 0:
                raise ValueError(message)
        elif token in ("AND", "OR", "WITH"):
            if expect_operand:
                raise ValueError(message)
            expect_operand, after_with = True, token == "WITH"
        else:
            if not expect_operand or not _LICENCE_ID.match(token):
                raise ValueError(message)
            expect_operand, after_with = False, False
    if expect_operand or depth != 0:
        raise ValueError(message)
    return value.strip()


def _ports(manifest: CapabilityManifest, direction: str) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    ports: list[Port] = getattr(manifest, direction)
    names = [port.name for port in ports]
    for index, port in enumerate(ports):
        path = f"{direction}.{index}"
        if names.count(port.name) > 1 and names.index(port.name) == index:
            errors.append(_error(f"{path}.name", "duplicate", f"{direction} names the same port more than once; keep one"))
        if port.media_type == "application/json":
            if port.json_schema is None:
                errors.append(_error(f"{path}.schema", "missing", "a JSON port declares its schema"))
            else:
                errors += schema_errors(port.json_schema, f"{path}.schema")
        elif port.json_schema is not None:
            errors.append(_error(f"{path}.schema", "contradiction", "only an application/json port has a schema; set it to null"))
    return errors


def _contradictions(manifest: CapabilityManifest) -> list[dict[str, str]]:
    """Declarations that disagree with each other, each named at the field to change."""
    errors = _ports(manifest, "inputs") + _ports(manifest, "outputs")
    if manifest.id.split(":", 1)[0] in BUILTIN_PREFIXES:
        try:
            builtin = capability_class(manifest.id)
        except ValueError as exc:
            errors.append(_error("id", "invalid_value", f"ids starting with a built-in name follow the workspace grammar: {exc}"))
        else:
            if builtin != manifest.capability_class:
                errors.append(_error("capability_class", "contradiction", f"'{manifest.id}' is a built-in {builtin} capability"))
    for name in ("preconditions", "postconditions"):
        ids = [condition.id for condition in getattr(manifest, name)]
        if len(set(ids)) != len(ids):
            errors.append(_error(name, "duplicate", f"{name} uses the same id more than once; keep one"))

    effects = set(manifest.execution.side_effects)
    permissions, cost = manifest.permissions, manifest.cost
    execution_class = manifest.execution.execution_class
    if "spawns_process" in effects and execution_class not in PROCESS_EXECUTION_CLASSES:
        errors.append(_error("execution.side_effects", "contradiction", f"{execution_class} runs in the ARC process; it cannot spawn a process"))
    if execution_class in PROCESS_EXECUTION_CLASSES and "spawns_process" not in effects:
        errors.append(_error("execution.side_effects", "missing", f"{execution_class} starts a process; declare spawns_process"))
    needs_network = bool(permissions.literature_sources or permissions.download_targets)
    if needs_network and "network" not in effects:
        errors.append(_error("execution.side_effects", "missing", "external literature sources or downloads need the network side effect"))
    if "network" in effects and not needs_network and Decimal(cost.external_spend_usd) == 0:
        errors.append(
            _error("permissions", "missing", "network access must name the literature sources or download targets, or the paid service, that need it")
        )
    if Decimal(cost.external_spend_usd) > 0 and "network" not in effects:
        errors.append(_error("cost.external_spend_usd", "contradiction", "spend outside model providers needs the network side effect"))
    if cost.max_model_calls > 0:
        if "model_calls" not in effects:
            errors.append(_error("execution.side_effects", "missing", "cost.max_model_calls is above zero; declare model_calls"))
        if not permissions.data_classes:
            errors.append(_error("permissions.data_classes", "missing", "a capability that calls models names the data classes it sends"))
    else:
        if "model_calls" in effects:
            errors.append(_error("cost.max_model_calls", "contradiction", "model_calls is declared but cost.max_model_calls is zero"))
        if permissions.data_classes:
            errors.append(_error("permissions.data_classes", "contradiction", "data classes are only sent to models; cost.max_model_calls is zero"))
        for field in ("max_input_tokens", "max_output_tokens"):
            if getattr(cost, field) is not None:
                errors.append(_error(f"cost.{field}", "contradiction", f"{field} applies only to model calls; set it to null"))
    stored = any(port.stored_kind is not None for port in manifest.outputs)
    if stored and "writes_artifacts" not in effects:
        errors.append(_error("execution.side_effects", "missing", "an output is stored as an artifact; declare writes_artifacts"))
    if "writes_artifacts" in effects and not stored:
        errors.append(_error("outputs", "missing", "writes_artifacts is declared but no output names a stored_kind"))
    if any(dependency.kind == "dataset" for dependency in manifest.dependencies) and "reads_workspace_datasets" not in effects:
        errors.append(
            _error("execution.side_effects", "missing", "a dataset dependency reads a workspace dataset; declare reads_workspace_datasets")
        )

    resources = manifest.resources
    if (
        resources.max_seconds_per_call is not None
        and resources.estimated_seconds_per_call is not None
        and resources.estimated_seconds_per_call > resources.max_seconds_per_call
    ):
        errors.append(_error("resources.estimated_seconds_per_call", "contradiction", "the estimate exceeds max_seconds_per_call"))

    seen: set[tuple[str, str]] = set()
    for index, dependency in enumerate(manifest.dependencies):
        if (dependency.kind, dependency.name) in seen:
            errors.append(_error(f"dependencies.{index}", "duplicate", "the same dependency is listed more than once; keep one"))
        seen.add((dependency.kind, dependency.name))
        if dependency.kind == "capability" and dependency.name == manifest.id:
            errors.append(_error(f"dependencies.{index}.name", "contradiction", "a capability cannot depend on itself"))

    recorded = set(manifest.reproducibility.recorded)
    missing = [item for item in ALWAYS_RECORDED if item not in recorded]
    if missing:
        errors.append(_error("reproducibility.recorded", "missing", f"every capability records {', '.join(ALWAYS_RECORDED)}"))
    determinism = manifest.reproducibility.determinism
    if determinism == "seeded" and "seed" not in recorded:
        errors.append(_error("reproducibility.recorded", "missing", "a seeded capability records its seed"))
    if determinism != "seeded" and "seed" in recorded:
        errors.append(_error("reproducibility.recorded", "contradiction", f"a {determinism} capability has no seed to record"))
    return errors


def capability_manifest_errors(data: Any) -> tuple[CapabilityManifest | None, list[dict[str, str]]]:
    """Validate decoded manifest data. Returns the manifest and no errors, or None and every error found."""
    if not isinstance(data, dict):
        return None, [_error("(root)", "type", "a capability manifest must be a JSON object")]
    if "manifest_version" not in data:
        return None, [_error("manifest_version", "missing", f'add "manifest_version": {MANIFEST_VERSION}')]
    version = data["manifest_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        return None, [_error("manifest_version", "type", "manifest_version must be a whole number")]
    if version not in SUPPORTED_MANIFEST_VERSIONS:
        return None, [
            _error("manifest_version", "unsupported_version", f"version {version} is not supported; this ARC reads version {MANIFEST_VERSION}")
        ]
    try:
        manifest = CapabilityManifest.model_validate(data)
    except ValidationError as exc:
        return None, _field_errors(exc)
    errors = _contradictions(manifest)
    return (None, errors) if errors else (manifest, [])


def validate_capability_manifest(data: Any) -> CapabilityManifest:
    """Validate decoded manifest data. Raises ``CapabilityManifestError`` with every error found."""
    manifest, errors = capability_manifest_errors(data)
    if manifest is None:
        raise CapabilityManifestError(errors)
    return manifest


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise CapabilityManifestError([_error("(root)", "duplicate_key", "an object repeats a key; keep one")])
    return dict(pairs)


def parse_capability_manifest(text: str | bytes) -> CapabilityManifest:
    """Decode manifest JSON (UTF-8, at most 256 KiB, no repeated keys) and validate it."""
    raw = text.encode("utf-8") if isinstance(text, str) else text
    if not isinstance(raw, bytes):
        raise CapabilityManifestError([_error("(root)", "type", "a capability manifest is JSON text")])
    if len(raw) > MAX_MANIFEST_BYTES:
        raise CapabilityManifestError([_error("(root)", "too_large", f"a capability manifest is at most {MAX_MANIFEST_BYTES} bytes")])
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_keys, parse_constant=_refuse_constant)
    except UnicodeDecodeError:
        raise CapabilityManifestError([_error("(root)", "encoding", "a capability manifest is UTF-8 text")]) from None
    except json.JSONDecodeError as exc:
        raise CapabilityManifestError([_error("(root)", "malformed_json", f"not valid JSON (line {exc.lineno}, column {exc.colno})")]) from None
    return validate_capability_manifest(data)


def _refuse_constant(name: str) -> Any:
    raise CapabilityManifestError([_error("(root)", "malformed_json", "NaN and Infinity are not JSON numbers")])


def check_manifest_permissions(manifest: CapabilityManifest, policy: Any) -> list[Any]:
    """Ask ``policy`` (a ``PermissionPolicy`` or ``PermissionAuthorizer``) for each check the manifest needs.

    Returns the ``PermissionDecision`` for every request in ``permission_requests()`` order.
    The capability may be selected only when every decision is allowed; this
    function decides nothing itself.
    """
    if not isinstance(manifest, CapabilityManifest):
        raise TypeError("manifest must be a validated CapabilityManifest")
    decisions = []
    for action, target in manifest.permission_requests():
        if action == "capability":
            decisions.append(policy.check_capability(target))
        elif action == "execution":
            decisions.append(policy.check_execution(target))
        elif action == "literature_source":
            source, _, source_action = target.partition(":")
            decisions.append(policy.check_literature_source(source, source_action))
        elif action == "dataset_read":
            decisions.append(policy.check_dataset(target))
        else:
            decisions.append(policy.check_download(target))
    return decisions
