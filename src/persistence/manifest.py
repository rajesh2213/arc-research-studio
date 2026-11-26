"""Versioned manifest for one research run.

The fingerprint is a SHA-256 of the canonical manifest body. Key order does
not change it. The fingerprint is not stored inside that body, so it stays
distinct from a specification, request, result, or checkpoint fingerprint.

Request fingerprint versions, by manifest schema:
  schema 1: version 1, a fixed list of top-level keys. Stored results nest their
            inputs, so it covered only the request id and operation.
  schema 2: version 2, full simulation inputs. A C1 result recorded only its
            engine and operations.
  schema 3: version 3, adds the C1 request stored on the result. The simulation
            body is unchanged from version 2. Results without recorded inputs,
            including evaluations stored without their validated request, are
            listed in ``incomplete_request_results``.
Older manifests still pass integrity checks. Their request fingerprints are not
recomputed or reinterpreted, and reproduction reports them as unsupported.
"""

from __future__ import annotations

import re
import sys
from typing import Any

from agents.research_checkpoint import CHECKPOINT_SCHEMA_VERSION
from persistence.errors import PayloadInvalid
from persistence.models import RESEARCH_RUN_SCHEMA_VERSION, RESEARCH_WORKFLOW_VERSION
from persistence.repository import _reject_secrets, canonical_fingerprint
from science.evaluation import EVALUATION_SCHEMA_VERSION, evaluation_request_fingerprint
from science.experiment_specification import SPEC_SCHEMA_VERSION
from science.operation_contract import OPERATION_CONTRACTS, computation_identity_problem
from science.schemas import SCHEMA_VERSION

_FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
MANIFEST_SCHEMA_VERSION = 3
REQUEST_FINGERPRINT_VERSION = 3
_REQUEST_VERSION_BY_SCHEMA = {1: None, 2: 2, 3: REQUEST_FINGERPRINT_VERSION}
SUPPORTED_MANIFEST_SCHEMA_VERSIONS = tuple(_REQUEST_VERSION_BY_SCHEMA)
_SIMULATION_BODY_VERSION = 2
_C1_REQUEST_FIELDS = frozenset(
    {
        "schema_version",
        "expression",
        "equation",
        "variables",
        "operations",
        "assumptions",
        "absolute_tolerance",
        "relative_tolerance",
        "sample_count",
    }
)
RESUMABLE_STAGES = ("gate", "refine")
_SIMULATION_SETTINGS = {contract.operation: contract.manifest_settings for contract in OPERATION_CONTRACTS}
_TOLERANCES = ("absolute_tolerance", "relative_tolerance")

_REGISTERED = (
    {"name": "verify_mathematics", "schema_version": SCHEMA_VERSION},
    *({"name": contract.operation, "version": contract.simulator_version} for contract in OPERATION_CONTRACTS),
    {"name": "generate_experiment_specification", "schema_version": SPEC_SCHEMA_VERSION},
    {"name": "evaluate_experiment", "schema_version": EVALUATION_SCHEMA_VERSION},
)


def workspace_record(record: Any) -> dict[str, Any]:
    """Check the workspace entry of a run configuration: its config schema version and fingerprint only."""
    if (
        not isinstance(record, dict)
        or set(record) != {"config_schema_version", "config_fingerprint"}
        or isinstance(record["config_schema_version"], bool)
        or not isinstance(record["config_schema_version"], int)
        or record["config_schema_version"] < 1
        or not isinstance(record["config_fingerprint"], str)
        or not _FINGERPRINT.match(record["config_fingerprint"])
    ):
        raise PayloadInvalid("Workspace configuration record is invalid")
    return {
        "config_schema_version": record["config_schema_version"],
        "config_fingerprint": record["config_fingerprint"],
    }


def permissions_record(record: Any) -> dict[str, Any]:
    """Check the permission grants of a run configuration (``PermissionPolicy.record()``) against its fingerprint."""
    if (
        not isinstance(record, dict)
        or set(record) != {"version", "scopes", "local_only", "fingerprint"}
        or record["version"] != 1
        or not isinstance(record["scopes"], dict)
        or set(record["scopes"]) != {"workspace", "project", "run"}
        or not isinstance(record["scopes"]["workspace"], dict)
        or any(item is not None and not isinstance(item, dict) for item in record["scopes"].values())
        or not isinstance(record["local_only"], bool)
        or not isinstance(record["fingerprint"], str)
        or not _FINGERPRINT.match(record["fingerprint"])
    ):
        raise PayloadInvalid("Permission record is invalid")
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    if canonical_fingerprint(body) != record["fingerprint"]:
        raise PayloadInvalid("Permission record fingerprint does not match its grants")
    _reject_secrets(record)
    return dict(record)


def run_configuration(
    policy: dict[str, Any],
    workspace: dict[str, Any] | None = None,
    permissions: dict[str, Any] | None = None,
    formalisation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Configuration stored for a graph run. The experiment budget stays zero.

    ``workspace`` is ``Workspace.manifest_record()``; ``permissions`` is
    ``PermissionPolicy.record()``. Without them the configuration, and so its
    fingerprint, is the same as before either existed. ``formalisation`` carries
    declared objective, scope, assumptions, constraints and criteria (WF-01).
    """
    if not isinstance(policy, dict):
        raise PayloadInvalid("Refinement policy is invalid")
    configuration = {
        "experiment_execution_budget": 0,
        "workflow_version": RESEARCH_WORKFLOW_VERSION,
        "refinement_policy": policy,
    }
    if workspace is not None:
        configuration["workspace"] = workspace_record(workspace)
    if permissions is not None:
        configuration["permissions"] = permissions_record(permissions)
    if formalisation is not None:
        if not isinstance(formalisation, dict):
            raise PayloadInvalid("Run formalisation is invalid")
        configuration["formalisation"] = dict(formalisation)
    _reject_secrets(configuration)
    if policy.get("experiment_execution_budget", 0) != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    return configuration


def build_run_manifest(
    *,
    run_id: str,
    question: str,
    configuration: dict[str, Any],
    refinement_policy: dict[str, Any],
    artifacts: dict[str, Any] | None = None,
    checkpoint: dict[str, Any] | None = None,
    retrieval: dict[str, Any] | None = None,
    model: dict[str, Any] | None = None,
    seeds: dict[str, Any] | None = None,
    sampling: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build and fingerprint a manifest from captured fields only."""
    if not isinstance(question, str) or not question.strip():
        raise PayloadInvalid("Manifest question is invalid")
    if not isinstance(configuration, dict) or not isinstance(refinement_policy, dict):
        raise PayloadInvalid("Manifest configuration is invalid")
    _reject_secrets(configuration)
    _reject_secrets(refinement_policy)
    if configuration.get("experiment_execution_budget", 0) != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    if refinement_policy.get("experiment_execution_budget", 0) != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    captured = _captured(artifacts or {}, checkpoint or {})
    retrieval_record = retrieval if isinstance(retrieval, dict) else {"status": "unavailable"}
    model_record = model if isinstance(model, dict) else {"status": "unavailable"}
    seed_record = seeds if isinstance(seeds, dict) else {"status": "unavailable"}
    sampling_record = sampling if isinstance(sampling, dict) else captured["sampling"]
    for record in (retrieval_record, model_record, seed_record, sampling_record):
        _reject_secrets(record)
    unavailable = [
        name
        for name, record in (
            ("retrieval", retrieval_record),
            ("model", model_record),
            ("seeds", seed_record),
            ("sampling", sampling_record),
            ("science_templates", captured["science_templates"]),
        )
        if isinstance(record, dict) and record.get("status") == "unavailable"
    ]
    body = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "request_fingerprint_version": REQUEST_FINGERPRINT_VERSION,
        "persistence_layer": "a4",
        "run_id": run_id,
        "question": question.strip(),
        "configuration": configuration,
        "configuration_fingerprint": canonical_fingerprint(configuration),
        "workflow_version": RESEARCH_WORKFLOW_VERSION,
        "research_schema_version": RESEARCH_RUN_SCHEMA_VERSION,
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "resumable_stages": list(RESUMABLE_STAGES),
        "retrieval": retrieval_record,
        "registered_operations": [
            {**operation, "invoked": operation["name"] in captured["used_operations"]}
            for operation in _REGISTERED
        ],
        "used_operations": captured["used_operations"],
        "science_templates": captured["science_templates"],
        "specification_fingerprints": captured["specification_fingerprints"],
        "request_fingerprints": captured["request_fingerprints"],
        "incomplete_request_results": captured["incomplete_request_results"],
        "result_fingerprints": captured["result_fingerprints"],
        "model": model_record,
        "seeds": seed_record,
        "sampling": sampling_record,
        "refinement_policy": refinement_policy,
        "experiment_execution_budget": 0,
        "checkpoint_id": captured["checkpoint_id"],
        "checkpoint_fingerprint": captured["checkpoint_fingerprint"],
        "resumable_stage": captured["resumable_stage"],
        "runtime": _runtime(),
        "unavailable": unavailable,
    }
    fingerprint = canonical_fingerprint(body)
    manifest = {"schema_version": MANIFEST_SCHEMA_VERSION, "fingerprint": fingerprint, "manifest": body}
    validate_manifest(manifest)
    return manifest


def validate_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    """Reject a manifest whose body does not match its fingerprint."""
    if not isinstance(manifest, dict):
        raise PayloadInvalid("Manifest is invalid")
    _reject_secrets(manifest)
    body = manifest.get("manifest")
    fingerprint = manifest.get("fingerprint")
    if not isinstance(body, dict) or not isinstance(fingerprint, str):
        raise PayloadInvalid("Manifest is invalid")
    version = manifest.get("schema_version")
    if version not in SUPPORTED_MANIFEST_SCHEMA_VERSIONS or body.get("schema_version") != version:
        raise PayloadInvalid("Manifest schema version is not supported")
    if body.get("request_fingerprint_version") != _REQUEST_VERSION_BY_SCHEMA[version]:
        raise PayloadInvalid("Request fingerprint version is not supported")
    incomplete = body.get("incomplete_request_results")
    if version >= 3:
        if not isinstance(incomplete, list) or any(not isinstance(item, str) for item in incomplete):
            raise PayloadInvalid("Incomplete request list is invalid")
    elif "incomplete_request_results" in body:
        raise PayloadInvalid("Incomplete request list is not supported")
    if body.get("experiment_execution_budget") != 0:
        raise PayloadInvalid("Experiment execution budget must stay zero")
    if body.get("workflow_version") != RESEARCH_WORKFLOW_VERSION:
        raise PayloadInvalid("Workflow version is not supported")
    if body.get("research_schema_version") != RESEARCH_RUN_SCHEMA_VERSION:
        raise PayloadInvalid("Research schema version is not supported")
    if body.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise PayloadInvalid("Checkpoint schema version is not supported")
    if body.get("resumable_stages") != list(RESUMABLE_STAGES):
        raise PayloadInvalid("Resumable stages are not supported")
    configuration = body.get("configuration")
    if isinstance(configuration, dict) and "workspace" in configuration:
        workspace_record(configuration["workspace"])
    if isinstance(configuration, dict) and "permissions" in configuration:
        permissions_record(configuration["permissions"])
    if canonical_fingerprint(body) != fingerprint:
        raise PayloadInvalid("Manifest fingerprint does not match its body")
    if "fingerprint" in body:
        raise PayloadInvalid("Manifest fingerprint must stay outside the body")
    return manifest


def _captured(artifacts: dict[str, Any], checkpoint: dict[str, Any]) -> dict[str, Any]:
    specifications = [item for item in artifacts.get("specifications") or [] if isinstance(item, dict)]
    computations = [item for item in artifacts.get("computations") or [] if isinstance(item, dict)]
    evaluations = [item for item in artifacts.get("evaluations") or [] if isinstance(item, dict)]
    specification_fingerprints = sorted(
        {item["fingerprint"] for item in specifications if isinstance(item.get("fingerprint"), str)}
    )
    result_fingerprints = sorted(
        {item["content_fingerprint"] for item in computations if isinstance(item.get("content_fingerprint"), str)}
        | {item["result_fingerprint"] for item in evaluations if isinstance(item.get("result_fingerprint"), str)}
    )
    request_fingerprints = sorted(
        fingerprint
        for fingerprint in (
            {
                item["request_fingerprint"]
                for item in evaluations
                if isinstance(item.get("request_fingerprint"), str)
            }
            | {
                request_fingerprint(item.get("payload"))
                for item in computations
                if isinstance(item.get("payload"), dict)
            }
        )
        if isinstance(fingerprint, str)
    )
    incomplete = sorted(
        [str(item.get("result_id")) for item in computations if not request_inputs_recorded(item.get("payload"))]
        + [
            str(item.get("result_id"))
            for item in evaluations
            if isinstance(item.get("result_fingerprint"), str) and evaluation_request_fingerprint(item.get("payload")) is None
        ]
    )
    used = sorted(
        {
            item["operation"]
            for item in computations
            if isinstance(item.get("operation"), str)
        }
        | {item["operation"] for item in specifications if isinstance(item.get("operation"), str)}
        | ({"evaluate_experiment"} if evaluations else set())
        | ({"generate_experiment_specification"} if specifications else set())
    )
    templates = sorted(
        (
            {
                "template_id": item["template_id"],
                "template_version": item["template_version"],
                "fingerprint": item["fingerprint"],
            }
            for item in specifications
            if isinstance(item.get("template_id"), str) and isinstance(item.get("template_version"), str)
        ),
        key=lambda item: (item["template_id"], item["template_version"], item["fingerprint"]),
    )
    return {
        "specification_fingerprints": specification_fingerprints,
        "request_fingerprints": request_fingerprints,
        "incomplete_request_results": incomplete,
        "result_fingerprints": result_fingerprints,
        "used_operations": used,
        "science_templates": templates or {"status": "unavailable"},
        "sampling": {"strategy": "linspace_endpoints"} if _uses_sampling(evaluations) else {"status": "unavailable"},
        "checkpoint_id": checkpoint.get("checkpoint_id"),
        "checkpoint_fingerprint": checkpoint.get("fingerprint"),
        "resumable_stage": checkpoint.get("stage"),
    }


def request_canonical_body(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    """Effective inputs of one stored computation.

    Returns None for an unregistered operation or a result whose inputs were
    not recorded; ``request_inputs_recorded`` tells those apart.
    Included: operation, result schema, engine or simulator and version, every
    input value, unit, and dimension, requested operations, assumptions, and
    tolerance settings. Excluded: request and task ids, the question, outputs,
    checks, warnings, timestamps, and runtime data. Numbers are compared as
    floats, so ``2`` and ``2.0`` agree. Expression text, dimension spellings,
    and list order are kept as recorded, so they are never merged.
    """
    if not request_inputs_recorded(payload):
        return None
    assert payload is not None
    operation = payload["operation"]
    if operation in _SIMULATION_SETTINGS:
        provenance = payload.get("provenance") if isinstance(payload.get("provenance"), dict) else {}
        settings = payload.get(_SIMULATION_SETTINGS[operation])
        return {
            "request_fingerprint_version": _SIMULATION_BODY_VERSION,
            "operation": operation,
            "schema_version": payload.get("schema_version"),
            "simulator": provenance.get("simulator"),
            "simulator_version": provenance.get("simulator_version"),
            "inputs": _normalized(payload["inputs"]),
            "settings": _normalized({key: settings.get(key) for key in _TOLERANCES}) if isinstance(settings, dict) else None,
        }
    return {
        "request_fingerprint_version": REQUEST_FINGERPRINT_VERSION,
        "operation": operation,
        "schema_version": payload.get("schema_version"),
        "engine": payload.get("engine"),
        "request": _normalized(payload["request"]),
    }


def request_inputs_recorded(payload: dict[str, Any] | None) -> bool:
    """True when a stored result of a registered operation carries its full inputs.

    A result whose operation, result-id prefix, markers, or provenance disagree has
    no provable identity, so its inputs are treated as not recorded.
    """
    if not isinstance(payload, dict):
        return False
    if computation_identity_problem(payload, require_result_id=False) is not None:
        return False
    operation = payload.get("operation")
    if operation in _SIMULATION_SETTINGS:
        return isinstance(payload.get("inputs"), dict)
    if operation != "verify_mathematics":
        return False
    request = payload.get("request")
    if not isinstance(request, dict) or set(request) != _C1_REQUEST_FIELDS:
        return False
    sources = [request.get("expression"), request.get("equation")]
    if sum(isinstance(item, str) and bool(item.strip()) for item in sources) != 1 or None not in sources:
        return False
    operations = request.get("operations")
    return isinstance(operations, list) and bool(operations) and isinstance(request.get("variables"), list)


def request_fingerprint(payload: dict[str, Any] | None) -> str | None:
    body = request_canonical_body(payload)
    return None if body is None else canonical_fingerprint(body)


def _normalized(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _normalized(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalized(item) for item in value]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) + 0.0
    return value


def _uses_sampling(evaluations: list[dict[str, Any]]) -> bool:
    for item in evaluations:
        payload = item.get("payload")
        if isinstance(payload, dict) and isinstance(payload.get("sensitivity"), dict):
            return True
    return False


def _runtime() -> dict[str, str]:
    version = sys.version_info
    return {"python": f"{version[0]}.{version[1]}.{version[2]}", "platform": sys.platform}
