"""CP-01: the capability manifest contract, its strict validation and its relation to PM-01."""

from __future__ import annotations

import copy
import json
from typing import Any, get_args

import pytest

from capabilities import (
    CapabilityManifest,
    CapabilityManifestError,
    capability_manifest_errors,
    check_manifest_permissions,
    parse_capability_manifest,
    schema_errors,
    validate_capability_manifest,
)
from capabilities.manifest import (
    MAX_MANIFEST_BYTES,
    SIDE_EFFECTS,
    MediaType,
    SideEffect,
    StoredArtifactKind,
    spdx_expression,
)
from capabilities.schema_subset import MAX_SCHEMA_DEPTH, MAX_SCHEMA_NODES
from config.workspace import validate_config
from permissions import PermissionAuthorizer, PermissionPolicy
from persistence.models import STORED_ARTIFACT_KINDS, STORED_MEDIA_TYPES
from tools.schemas import TOOL_SCHEMAS

_EVIDENCE_SCHEMA = {
    "type": "object",
    "properties": {
        "evidence": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"paper_id": {"type": "string"}, "chunk_id": {"type": "string"}, "text": {"type": "string", "maxLength": 20000}},
                "required": ["paper_id", "chunk_id", "text"],
                "additionalProperties": False,
            },
            "maxItems": 50,
        }
    },
    "required": ["evidence"],
    "additionalProperties": False,
}


def _literature() -> dict[str, Any]:
    """A local literature capability: in process, no model calls, deterministic."""
    return {
        "manifest_version": 1,
        "id": "literature_review",
        "version": "1.0.0",
        "title": "Local corpus retrieval",
        "summary": "Retrieves passages for a question from the workspace chunk catalog.",
        "capability_class": "literature",
        "task_types": ["retrieve_evidence", "investigate_gap"],
        "inputs": [
            {
                "name": "question",
                "artifact_type": "research_question",
                "description": "The question to retrieve evidence for.",
                "required": True,
                "media_type": "application/json",
                "schema": {"type": "object", "properties": {"question": {"type": "string", "minLength": 1}}, "required": ["question"]},
                "stored_kind": None,
            }
        ],
        "outputs": [
            {
                "name": "evidence",
                "artifact_type": "evidence_passages",
                "description": "Retrieved passages with paper and chunk identifiers.",
                "required": True,
                "media_type": "application/json",
                "schema": _EVIDENCE_SCHEMA,
                "stored_kind": None,
            }
        ],
        "preconditions": [{"id": "catalog_configured", "description": "The workspace names a chunk catalog."}],
        "postconditions": [{"id": "passages_quoted", "description": "Every passage is quoted verbatim from the catalog."}],
        "evidence_kinds": ["literature_support"],
        "execution": {"execution_class": "in_process_registered", "side_effects": []},
        "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
        "resources": {"max_seconds_per_call": 30, "estimated_seconds_per_call": 1.5, "max_input_bytes": 65536, "max_output_bytes": None},
        "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
        "dependencies": [{"kind": "python_package", "name": "rank-bm25", "version": ">=0.2.2"}, {"kind": "corpus", "name": "workspace_catalog", "version": None}],
        "licence": {"expression": "MIT"},
        "known_limitations": ["Only the configured local corpus is searched; absence there is not absence from the literature."],
        "reproducibility": {"determinism": "deterministic", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint", "dependency_versions"]},
    }


def _computation() -> dict[str, Any]:
    """A registered computation capability that stores its results as artifacts."""
    return {
        "manifest_version": 1,
        "id": "registered_operations:physics",
        "version": "0.4.2",
        "title": "Registered kinematics operations",
        "summary": "Runs registered analytical kinematics simulations with independent audits.",
        "capability_class": "computation",
        "task_types": ["verify_claim"],
        "inputs": [
            {
                "name": "request",
                "artifact_type": "operation_request",
                "description": "A registered operation and its parameters.",
                "required": True,
                "media_type": "application/json",
                "schema": {
                    "type": "object",
                    "properties": {
                        "operation": {"type": "string", "enum": ["simulate_constant_acceleration", "simulate_projectile_motion"]},
                        "duration": {"type": "number", "minimum": 0, "maximum": 1000},
                        "sample_count": {"type": "integer", "minimum": 2, "maximum": 10000, "default": 100},
                    },
                    "required": ["operation", "duration"],
                    "additionalProperties": False,
                },
                "stored_kind": None,
            }
        ],
        "outputs": [
            {
                "name": "result",
                "artifact_type": "simulation_result",
                "description": "The simulation result with its audit outcome.",
                "required": True,
                "media_type": "application/json",
                "schema": {"type": "object", "properties": {"result_id": {"type": "string", "pattern": "^[a-z]+-[0-9a-f]+$"}}, "required": ["result_id"]},
                "stored_kind": "data",
            },
            {
                "name": "trajectory",
                "artifact_type": "trajectory_table",
                "description": "Sampled positions and velocities.",
                "required": False,
                "media_type": "text/csv",
                "schema": None,
                "stored_kind": "trajectory",
            },
        ],
        "preconditions": [{"id": "within_envelope", "description": "Speeds stay below one hundredth of the speed of light."}],
        "postconditions": [{"id": "audited", "description": "An independent audit recomputes every reported metric."}],
        "evidence_kinds": ["mathematical", "simulated_performance"],
        "execution": {"execution_class": "in_process_registered", "side_effects": ["writes_artifacts"]},
        "permissions": {"data_classes": [], "literature_sources": {}, "download_targets": []},
        "resources": {"max_seconds_per_call": None, "estimated_seconds_per_call": None, "max_input_bytes": 4096, "max_output_bytes": 10485760},
        "cost": {"max_model_calls": 0, "max_input_tokens": None, "max_output_tokens": None, "external_spend_usd": "0"},
        "dependencies": [{"kind": "python_package", "name": "numpy", "version": ">=1.26,<2"}],
        "licence": {"expression": "Apache-2.0 OR MIT"},
        "known_limitations": ["Analytical models only; no drag or relativistic effects."],
        "reproducibility": {"determinism": "deterministic", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"]},
    }


def _method() -> dict[str, Any]:
    """A method-development capability that calls models and is seeded."""
    manifest = _computation()
    manifest.update(
        id="method_development:algorithms:program",
        version="0.1.0-rc.1",
        title="Comparison program search",
        summary="Proposes and evaluates comparison programs under a fixed budget.",
        capability_class="method_development",
        task_types=["investigate_gap", "plan_experiment"],
        evidence_kinds=["software", "simulated_performance"],
        execution={"execution_class": "in_process_registered", "side_effects": ["model_calls", "writes_artifacts"]},
        permissions={"data_classes": ["generated_artifacts", "research_question"], "literature_sources": {}, "download_targets": []},
        cost={"max_model_calls": 12, "max_input_tokens": 200000, "max_output_tokens": 40000, "external_spend_usd": "0"},
        dependencies=[{"kind": "capability", "name": "registered_operations:computer_science", "version": ">=0.4.0"}],
        reproducibility={"determinism": "seeded", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint", "seed", "environment"]},
    )
    return manifest


def _external() -> dict[str, Any]:
    """An extension capability that searches an external source from a supervised worker."""
    manifest = _literature()
    manifest.update(
        id="scholar:openalex_search",
        title="OpenAlex search",
        summary="Searches the OpenAlex index (https://openalex.org) for works matching a query.",
        execution={"execution_class": "supervised_worker", "side_effects": ["network", "spawns_process"]},
        permissions={"data_classes": [], "literature_sources": {"openalex": ["search", "fetch_metadata"]}, "download_targets": ["corpus:openalex-snapshot"]},
        dependencies=[],
        licence={"expression": "LicenseRef-openalex-terms AND (MIT OR Apache-2.0)"},
        reproducibility={"determinism": "nondeterministic", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"]},
    )
    return manifest


_KINDS = {"literature": _literature, "computation": _computation, "method_development": _method, "external_literature": _external}


def _errors(data: Any) -> list[dict[str, str]]:
    manifest, errors = capability_manifest_errors(data)
    assert manifest is None and errors, "the manifest was expected to be refused"
    for error in errors:
        assert set(error) == {"field", "code", "message"} and all(isinstance(value, str) and value for value in error.values())
    return errors


def _codes(data: Any) -> set[tuple[str, str]]:
    return {(error["field"], error["code"]) for error in _errors(data)}


def _set(data: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    target = data
    parts = path.split(".")
    for part in parts[:-1]:
        target = target[int(part)] if isinstance(target, list) else target[part]
    last = parts[-1]
    if isinstance(target, list):
        target[int(last)] = value
    else:
        target[last] = value
    return data


def _with(factory: Any, **paths: Any) -> dict[str, Any]:
    data = factory()
    for path, value in paths.items():
        _set(data, path.replace("__", "."), value)
    return data


                                                                                        


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_manifests_of_different_capability_kinds_validate(kind: str) -> None:
    data = _KINDS[kind]()
    manifest = validate_capability_manifest(copy.deepcopy(data))
    assert isinstance(manifest, CapabilityManifest)
    assert manifest.id == data["id"] and manifest.version == data["version"]
    assert manifest.key == (data["id"], data["version"])
    assert validate_capability_manifest(manifest.document()) == manifest
    assert parse_capability_manifest(json.dumps(data)) == manifest
    record = manifest.record()
    assert record == {"id": data["id"], "version": data["version"], "capability_class": data["capability_class"], "fingerprint": manifest.fingerprint}
    assert len(manifest.fingerprint) == 64


def test_the_four_kinds_cover_every_capability_class_and_two_execution_classes() -> None:
    manifests = [validate_capability_manifest(factory()) for factory in _KINDS.values()]
    assert {manifest.capability_class for manifest in manifests} == {"literature", "computation", "method_development"}
    assert {manifest.execution.execution_class for manifest in manifests} == {"in_process_registered", "supervised_worker"}


def test_sets_are_stored_sorted_so_their_order_does_not_change_the_fingerprint() -> None:
    first = validate_capability_manifest(_method())
    shuffled = _method()
    shuffled["task_types"].reverse()
    shuffled["evidence_kinds"].reverse()
    shuffled["execution"]["side_effects"].reverse()
    shuffled["permissions"]["data_classes"].reverse()
    shuffled["reproducibility"]["recorded"].reverse()
    second = validate_capability_manifest(shuffled)
    assert second == first and second.fingerprint == first.fingerprint
    assert second.task_types == sorted(second.task_types)
    bumped = validate_capability_manifest(_with(_method, version="0.1.0"))
    assert bumped.fingerprint != first.fingerprint
    reordered_ports = _computation()
    reordered_ports["outputs"].reverse()
    assert validate_capability_manifest(reordered_ports).fingerprint != validate_capability_manifest(_computation()).fingerprint


def test_text_is_stripped_and_a_url_in_descriptive_text_is_allowed() -> None:
    manifest = validate_capability_manifest(_with(_literature, title="  Local corpus retrieval  "))
    assert manifest.title == "Local corpus retrieval"
    assert "https://openalex.org" in validate_capability_manifest(_external()).summary


def test_vocabularies_are_the_existing_ones() -> None:
    assert get_args(StoredArtifactKind) == STORED_ARTIFACT_KINDS
    assert get_args(MediaType) == STORED_MEDIA_TYPES
    assert set(get_args(SideEffect)) == set(SIDE_EFFECTS)


                                                                                                     


@pytest.mark.parametrize(
    "value, code",
    [(None, "missing"), (True, "type"), ("1", "type"), (1.0, "type"), (2, "unsupported_version"), (0, "unsupported_version")],
)
def test_the_manifest_version_is_checked_first(value: Any, code: str) -> None:
    data = _literature()
    if value is None:
        del data["manifest_version"]
    else:
        data["manifest_version"] = value
    data["id"] = "Not An Id"
    assert _errors(data) == [_errors(data)[0]] and _errors(data)[0]["field"] == "manifest_version"
    assert _errors(data)[0]["code"] == code


@pytest.mark.parametrize("data", [[], "manifest", None, 1])
def test_a_manifest_must_be_an_object(data: Any) -> None:
    assert _codes(data) == {("(root)", "type")}
    with pytest.raises(CapabilityManifestError):
        validate_capability_manifest(data)


def test_parsing_refuses_repeated_keys_non_json_numbers_malformed_text_other_encodings_and_oversize() -> None:
    text = json.dumps(_literature())
    cases = {
        "duplicate_key": text.replace('"title": "Local corpus retrieval"', '"title": "A", "title": "B"'),
        "malformed_json": text[:-1],
        "encoding": json.dumps(_literature()).encode("utf-16"),
        "too_large": text + " " * MAX_MANIFEST_BYTES,
    }
    for code, payload in cases.items():
        with pytest.raises(CapabilityManifestError) as raised:
            parse_capability_manifest(payload)
        assert raised.value.errors[0]["code"] == code
    with pytest.raises(CapabilityManifestError) as nan:
        parse_capability_manifest(text.replace('"max_seconds_per_call": 30', '"max_seconds_per_call": NaN'))
    assert nan.value.errors[0]["code"] == "malformed_json"
    with pytest.raises(CapabilityManifestError):
        parse_capability_manifest(123)  # type: ignore[arg-type]


                                                                                                               

_TOP_LEVEL = [name for name in _literature() if name != "manifest_version"]
_NESTED = [
    "inputs.0.schema",
    "inputs.0.stored_kind",
    "inputs.0.required",
    "outputs.0.media_type",
    "execution.side_effects",
    "permissions.literature_sources",
    "resources.max_output_bytes",
    "cost.max_input_tokens",
    "cost.external_spend_usd",
    "dependencies.1.version",
    "licence.expression",
    "reproducibility.recorded",
    "preconditions.0.description",
]


@pytest.mark.parametrize("field", _TOP_LEVEL)
def test_every_top_level_field_is_required(field: str) -> None:
    data = _literature()
    del data[field]
    assert (field, "missing") in _codes(data)


@pytest.mark.parametrize("path", _NESTED)
def test_nested_fields_are_required_even_when_they_may_be_null(path: str) -> None:
    data = _literature()
    *parents, last = path.split(".")
    target: Any = data
    for part in parents:
        target = target[int(part)] if isinstance(target, list) else target[part]
    del target[last]
    assert (path, "missing") in _codes(data)


@pytest.mark.parametrize("path", ["extra", "execution.extra", "inputs.0.extra", "cost.extra", "licence.url"])
def test_unknown_fields_are_refused_at_every_level(path: str) -> None:
    data = _set(_literature(), path, "x")
    errors = _errors(data)
    assert (path, "extra_forbidden") in {(error["field"], error["code"]) for error in errors}
    assert all("unknown field" in error["message"] for error in errors if error["code"] == "extra_forbidden")


@pytest.mark.parametrize(
    "path, value",
    [
        ("cost.max_model_calls", "0"),
        ("cost.max_model_calls", False),
        ("cost.max_model_calls", 1.5),
        ("resources.max_input_bytes", "65536"),
        ("resources.max_seconds_per_call", "30"),
        ("inputs.0.required", "yes"),
        ("inputs.0.required", 1),
        ("task_types", "retrieve_evidence"),
        ("cost.external_spend_usd", 0),
        ("known_limitations", []),
        ("task_types", []),
        ("inputs", []),
        ("outputs", []),
    ],
)
def test_values_are_not_coerced_and_required_lists_are_not_empty(path: str, value: Any) -> None:
    assert path in {error["field"].rsplit(".", 1)[0] if error["field"].rsplit(".", 1)[-1].isdigit() else error["field"] for error in _errors(_set(_literature(), path, value))}


                                                                                                       


@pytest.mark.parametrize(
    "value",
    ["", "Literature", "1abc", "a::b", "a:b:c:d:e", "a-b", "lit review", ":a", "a:", "a" * 65, "sk-abc"],
)
def test_malformed_capability_ids_are_refused(value: str) -> None:
    assert ("id", "value_error") in _codes(_with(_external, id=value))


def test_ids_that_reuse_a_built_in_name_follow_its_grammar_and_class() -> None:
    assert ("id", "invalid_value") in _codes(_with(_computation, id="registered_operations:astronomy"))
    assert ("id", "invalid_value") in _codes(_with(_literature, id="literature_review:extra"))
    assert ("capability_class", "contradiction") in _codes(_with(_literature, capability_class="computation"))
    assert validate_capability_manifest(_with(_computation, id="registered_operations:computer_science")).capability_class == "computation"


@pytest.mark.parametrize("value", ["1", "1.0", "01.0.0", "1.00.0", "v1.0.0", "1.0.0-", "1.0.0-01", "1.0.0+build.1", "1.0.0-rc..1", "1.0.0.0", 1])
def test_malformed_versions_are_refused(value: Any) -> None:
    codes = _codes(_with(_literature, version=value))
    assert any(field == "version" for field, _ in codes)


@pytest.mark.parametrize("value", ["0.0.0", "10.20.30", "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-0.3.7", "1.0.0-x.7.z.92"])
def test_semantic_versions_are_accepted(value: str) -> None:
    assert validate_capability_manifest(_with(_literature, version=value)).version == value


@pytest.mark.parametrize(
    "path, value",
    [
        ("title", "   "),
        ("title", "t" * 121),
        ("summary", "line\x00break"),
        ("summary", "uses key sk-live-123 for access"),
        ("known_limitations", ["fine", ""]),
        ("inputs.0.description", "(sk_test_abc)"),
        ("preconditions.0.description", ""),
        ("task_types", ["Retrieve"]),
        ("inputs.0.name", "Question"),
        ("outputs.0.artifact_type", "evidence passages"),
        ("preconditions.0.id", "1st"),
    ],
)
def test_malformed_text_and_tokens_are_refused(path: str, value: Any) -> None:
    errors = _errors(_set(_literature(), path, value))
    assert any(error["field"].startswith(path) for error in errors)


def test_errors_never_repeat_the_rejected_value() -> None:
    planted = "sk-planted-manifest-value-7f3a"
    data = _with(_literature, id=planted, title=f"title {planted}", summary="x" * 3000)
    dumped = json.dumps(_errors(data))
    assert planted not in dumped and "x" * 100 not in dumped
    with pytest.raises(CapabilityManifestError) as raised:
        validate_capability_manifest(data)
    assert planted not in str(raised.value)


def test_duplicate_set_entries_are_refused() -> None:
    for path, value in [
        ("task_types", ["retrieve_evidence", "retrieve_evidence"]),
        ("evidence_kinds", ["mathematical", "mathematical"]),
        ("execution.side_effects", ["network", "network"]),
        ("permissions.download_targets", ["corpus:x", "corpus:x"]),
        ("reproducibility.recorded", ["capability_version", "input_fingerprint", "output_fingerprint", "seed", "seed"]),
    ]:
        assert path in {error["field"] for error in _errors(_set(_literature(), path, value))}
    assert ("preconditions", "duplicate") in _codes(_with(_literature, preconditions=[{"id": "a", "description": "x"}, {"id": "a", "description": "y"}]))


@pytest.mark.parametrize("value", ["literature", "physics_proof", "unknown"])
def test_evidence_kinds_come_from_the_decision_record_vocabulary(value: str) -> None:
    assert "evidence_kinds.0" in {error["field"] for error in _errors(_with(_literature, evidence_kinds=[value]))}


                                                                                           


def test_port_names_are_unique_per_direction_and_may_repeat_across_directions() -> None:
    data = _literature()
    data["inputs"].append(copy.deepcopy(data["inputs"][0]))
    assert ("inputs.0.name", "duplicate") in _codes(data)
    same_name = _literature()
    same_name["outputs"][0]["name"] = "question"
    assert validate_capability_manifest(same_name).outputs[0].name == "question"


def test_a_json_port_has_a_schema_and_other_media_types_have_none() -> None:
    assert ("inputs.0.schema", "missing") in _codes(_with(_literature, inputs__0__schema=None))
    assert ("inputs.0.schema", "contradiction") in _codes(_with(_literature, inputs__0__media_type="text/plain"))
    assert ("outputs.1.media_type", "literal_error") in _codes(_with(_computation, outputs__1__media_type="text/html"))
    assert ("outputs.0.stored_kind", "literal_error") in _codes(_with(_computation, outputs__0__stored_kind="spreadsheet"))


@pytest.mark.parametrize(
    "schema, field, code",
    [
        ({"properties": {}}, "inputs.0.schema.type", "missing"),
        ({"type": ["string", "null"]}, "inputs.0.schema.type", "unsupported_value"),
        ({"type": "date"}, "inputs.0.schema.type", "unsupported_value"),
        ({"type": "object", "$ref": "#/x"}, "inputs.0.schema.<invalid>", "unsupported_keyword"),
        ({"type": "object", "oneOf": []}, "inputs.0.schema.oneOf", "unsupported_keyword"),
        ({"type": "string", "format": "uri"}, "inputs.0.schema.format", "unsupported_keyword"),
        ({"type": "string", "minimum": 1}, "inputs.0.schema.minimum", "inapplicable_keyword"),
        ({"type": "object", "items": {"type": "string"}}, "inputs.0.schema.items", "inapplicable_keyword"),
        ({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]}, "inputs.0.schema.required", "contradiction"),
        ({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a", "a"]}, "inputs.0.schema.required", "duplicate"),
        ({"type": "object", "properties": {"a b": {"type": "string"}}}, "inputs.0.schema.properties.<invalid>", "invalid_name"),
        ({"type": "object", "properties": []}, "inputs.0.schema.properties", "type"),
        ({"type": "object", "additionalProperties": {"type": "string"}}, "inputs.0.schema.additionalProperties", "type"),
        ({"type": "array"}, "inputs.0.schema.items", "missing"),
        ({"type": "array", "items": "string"}, "inputs.0.schema.items", "type"),
        ({"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 2}, "inputs.0.schema.minItems", "contradiction"),
        ({"type": "string", "minLength": -1}, "inputs.0.schema.minLength", "type"),
        ({"type": "integer", "minimum": 5, "maximum": 1}, "inputs.0.schema.minimum", "contradiction"),
        ({"type": "number", "maximum": True}, "inputs.0.schema.maximum", "type"),
        ({"type": "string", "pattern": "("}, "inputs.0.schema.pattern", "invalid_value"),
        ({"type": "string", "enum": []}, "inputs.0.schema.enum", "type"),
        ({"type": "string", "enum": ["a", 1]}, "inputs.0.schema.enum", "type"),
        ({"type": "string", "enum": ["a", "a"]}, "inputs.0.schema.enum", "duplicate"),
        ({"type": "integer", "default": "3"}, "inputs.0.schema.default", "type"),
        ({"type": "integer", "default": True}, "inputs.0.schema.default", "type"),
        ({"type": "integer", "minimum": 1, "default": 0}, "inputs.0.schema.default", "invalid_value"),
        ({"type": "string", "enum": ["a"], "default": "b"}, "inputs.0.schema.default", "invalid_value"),
        ({"type": "string", "description": ""}, "inputs.0.schema.description", "type"),
        ({"type": "object", "properties": {"a": {"type": "array", "items": {"type": "nope"}}}}, "inputs.0.schema.properties.a.items.type", "unsupported_value"),
    ],
)
def test_invalid_port_schemas_are_refused_at_the_offending_node(schema: dict[str, Any], field: str, code: str) -> None:
    assert (field, code) in _codes(_with(_literature, inputs__0__schema=schema))


def test_schema_depth_and_size_are_bounded() -> None:
    node: dict[str, Any] = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH):
        node = {"type": "array", "items": node}
    assert any(error["code"] == "too_deep" for error in schema_errors(node, "s"))
    shallow: dict[str, Any] = {"type": "string"}
    for _ in range(MAX_SCHEMA_DEPTH - 1):
        shallow = {"type": "array", "items": shallow}
    assert schema_errors(shallow, "s") == []
    wide = {"type": "object", "properties": {f"p{index}": {"type": "string"} for index in range(MAX_SCHEMA_NODES)}}
    assert [error["code"] for error in schema_errors(wide, "s")] == ["too_large"]
    fits = {"type": "object", "properties": {f"p{index}": {"type": "string"} for index in range(MAX_SCHEMA_NODES - 1)}}
    assert schema_errors(fits, "s") == []


@pytest.mark.parametrize("tool", TOOL_SCHEMAS, ids=lambda tool: tool["name"])
def test_existing_tool_argument_schemas_fit_the_manifest_schema_subset(tool: dict[str, Any]) -> None:
    assert schema_errors(tool["input_schema"], "input_schema") == []


def test_boundary_values_of_schema_bounds_and_defaults_are_accepted() -> None:
    schema = {
        "type": "object",
        "properties": {
            "n": {"type": "integer", "minimum": 1, "maximum": 1, "default": 1},
            "x": {"type": "number", "minimum": -0.5, "maximum": 0.5, "default": 0.5},
            "s": {"type": "string", "minLength": 0, "maxLength": 0, "default": ""},
            "flag": {"type": "boolean", "default": False},
            "nothing": {"type": "null"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 0, "maxItems": 0, "default": []},
        },
        "additionalProperties": True,
    }
    assert schema_errors(schema, "s") == []


                                                                                                                


@pytest.mark.parametrize(
    "factory, changes, expected",
    [
        (_literature, {"execution__side_effects": ["spawns_process"]}, ("execution.side_effects", "contradiction")),
        (_external, {"execution__side_effects": ["network"]}, ("execution.side_effects", "missing")),
        (_literature, {"execution__execution_class": "container"}, ("execution.side_effects", "missing")),
        (_external, {"execution__side_effects": ["spawns_process"]}, ("execution.side_effects", "missing")),
        (_literature, {"execution__side_effects": ["network"]}, ("permissions", "missing")),
        (_literature, {"cost__external_spend_usd": "0.01"}, ("cost.external_spend_usd", "contradiction")),
        (_literature, {"cost__max_model_calls": 2}, ("execution.side_effects", "missing")),
        (_literature, {"cost__max_model_calls": 2, "execution__side_effects": ["model_calls"]}, ("permissions.data_classes", "missing")),
        (_literature, {"execution__side_effects": ["model_calls"]}, ("cost.max_model_calls", "contradiction")),
        (_literature, {"permissions__data_classes": ["research_question"]}, ("permissions.data_classes", "contradiction")),
        (_literature, {"cost__max_input_tokens": 100}, ("cost.max_input_tokens", "contradiction")),
        (_literature, {"cost__max_output_tokens": 100}, ("cost.max_output_tokens", "contradiction")),
        (_literature, {"execution__side_effects": ["writes_artifacts"]}, ("outputs", "missing")),
        (_computation, {"execution__side_effects": []}, ("execution.side_effects", "missing")),
        (_literature, {"execution__execution_class": "remote_shell"}, ("execution.execution_class", "literal_error")),
        (_literature, {"execution__side_effects": ["deletes_files"]}, ("execution.side_effects.0", "literal_error")),
        (_literature, {"permissions__data_classes": ["secrets"]}, ("permissions.data_classes.0", "literal_error")),
        (_external, {"permissions__literature_sources": {"openalex": []}}, ("permissions.literature_sources", "value_error")),
        (_external, {"permissions__literature_sources": {"openalex": ["delete"]}}, ("permissions.literature_sources.openalex.0", "literal_error")),
        (_external, {"permissions__literature_sources": {"Open Alex": ["search"]}}, ("permissions.literature_sources", "value_error")),
        (_external, {"permissions__download_targets": ["weights:abc"]}, ("permissions.download_targets", "value_error")),
        (_external, {"permissions__download_targets": ["corpus:https://x"]}, ("permissions.download_targets", "value_error")),
    ],
)
def test_inconsistent_execution_and_permission_declarations_are_refused(factory: Any, changes: dict[str, Any], expected: tuple[str, str]) -> None:
    assert expected in _codes(_with(factory, **changes))


def test_paid_external_spend_with_network_is_consistent() -> None:
    data = _with(_literature, execution__side_effects=["network"], cost__external_spend_usd="0.002")
    assert validate_capability_manifest(data).cost.external_spend_usd == "0.002"
    assert ("cost.external_spend_usd", "value_error") in _codes(_with(_literature, cost__external_spend_usd="1e-3"))


def test_permission_requests_list_every_pm01_check_the_manifest_needs() -> None:
    assert validate_capability_manifest(_literature()).permission_requests() == [("capability", "literature"), ("execution", "in_process_registered")]
    assert validate_capability_manifest(_external()).permission_requests() == [
        ("capability", "literature"),
        ("execution", "supervised_worker"),
        ("literature_source", "openalex:fetch_metadata"),
        ("literature_source", "openalex:search"),
        ("download", "corpus:openalex-snapshot"),
    ]


def _policy(permissions: dict[str, Any] | None = None, **run: Any) -> PermissionPolicy:
    return PermissionPolicy(validate_config({"schema_version": 1, "permissions": permissions or {}}), run=run or None)


def test_declaring_requirements_grants_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    import contracts.container_isolation as container_isolation_mod

    monkeypatch.setattr(container_isolation_mod, "container_isolation_accepted", lambda **_kwargs: False)
    decisions = check_manifest_permissions(validate_capability_manifest(_external()), _policy())
    assert [decision.allowed for decision in decisions] == [False] * 5
    assert [decision.reason for decision in decisions] == ["no_grant", "prerequisite_unmet", "no_grant", "no_grant", "no_grant"]
    generated = _with(_literature, execution__execution_class="generated_code")
    decision = check_manifest_permissions(validate_capability_manifest(generated), _policy({"execution_classes": ["generated_code"]}))[1]
    assert not decision.allowed and decision.reason == "prerequisite_unmet"


def test_a_dataset_dependency_is_canonical_and_is_not_a_grant() -> None:
    """A named dataset is a PM-01 read requirement. Declaring it does not allow the read."""
    bare = _literature()["dependencies"] + [{"kind": "dataset", "name": "data/inputs.csv", "version": None}]
    assert ("execution.side_effects", "missing") in _codes(_with(_literature, dependencies=bare))
    data = _with(
        _literature,
        execution__side_effects=["reads_workspace_datasets"],
        dependencies=[{"kind": "dataset", "name": "./data//inputs.csv", "version": "1.0.0"}],
    )
    manifest = validate_capability_manifest(data)
    assert manifest.dependencies[0].name == "data/inputs.csv"
    assert manifest.permission_requests() == [
        ("capability", "literature"),
        ("execution", "in_process_registered"),
        ("dataset_read", "data/inputs.csv"),
    ]
    denied = check_manifest_permissions(manifest, _policy())
    assert [(decision.action, decision.allowed, decision.reason) for decision in denied] == [
        ("capability", False, "no_grant"),
        ("execution", False, "no_grant"),
        ("dataset_read", False, "no_grant"),
    ]
    granted = {
        "capability_classes": ["literature"],
        "execution_classes": ["in_process_registered"],
        "datasets": ["./data//inputs.csv"],
    }
    allowed = check_manifest_permissions(manifest, _policy(granted))
    assert [decision.allowed for decision in allowed] == [True, True, True]
    assert allowed[2].target == "data/inputs.csv"
    same_path = [
        {"kind": "dataset", "name": "./data//inputs.csv", "version": None},
        {"kind": "dataset", "name": "data/inputs.csv", "version": "1.0.0"},
    ]
    assert ("dependencies.1", "duplicate") in _codes(
        _with(_literature, execution__side_effects=["reads_workspace_datasets"], dependencies=same_path)
    )
    runtime_named = validate_capability_manifest(_with(_literature, execution__side_effects=["reads_workspace_datasets"]))
    assert runtime_named.permission_requests() == [("capability", "literature"), ("execution", "in_process_registered")]


def test_permission_checks_follow_the_policy_and_its_scopes() -> None:
    granted = {"capability_classes": ["literature", "computation"], "execution_classes": ["in_process_registered"]}
    manifest = validate_capability_manifest(_literature())
    assert all(decision.allowed for decision in check_manifest_permissions(manifest, _policy(granted)))
    denied = check_manifest_permissions(manifest, _policy(granted, deny={"capability_classes": ["literature"]}))
    assert denied[0].reason == "explicitly_denied" and denied[1].allowed
    external = validate_capability_manifest(_external())
    sources = {**granted, "literature_sources": ["openalex"], "source_actions": {"openalex": ["search", "fetch_metadata"]}, "downloads": True, "download_targets": ["corpus:openalex-snapshot"]}
    decisions = check_manifest_permissions(external, _policy(sources))
    assert [decision.allowed for decision in decisions] == [True, False, True, True, True]
    local = check_manifest_permissions(external, _policy(sources, local_only=True))
    assert [decision.reason for decision in local[2:]] == ["local_only"] * 3
    authorizer = PermissionAuthorizer(_policy(granted))
    assert all(decision.allowed for decision in check_manifest_permissions(manifest, authorizer))
    assert len(authorizer.decisions) == 2
    with pytest.raises(TypeError):
        check_manifest_permissions(_literature(), _policy(granted))  # type: ignore[arg-type]


                                                                                                                                


@pytest.mark.parametrize(
    "path, value, code",
    [
        ("resources.max_seconds_per_call", 0, "greater_than"),
        ("resources.max_seconds_per_call", -1, "greater_than"),
        ("resources.max_seconds_per_call", 86_401, "less_than_equal"),
        ("resources.estimated_seconds_per_call", 31, "contradiction"),
        ("resources.max_input_bytes", 0, "greater_than_equal"),
        ("resources.max_output_bytes", True, "int_type"),
        ("cost.max_model_calls", -1, "greater_than_equal"),
        ("cost.max_model_calls", 10_001, "less_than_equal"),
        ("cost.external_spend_usd", "-1", "value_error"),
        ("cost.external_spend_usd", "0.1234567890123", "value_error"),
    ],
)
def test_resource_and_cost_estimates_are_bounded(path: str, value: Any, code: str) -> None:
    field = "resources.estimated_seconds_per_call" if code == "contradiction" else path
    assert (field, code) in _codes(_set(_literature(), path, value))


def test_resource_boundaries_are_accepted() -> None:
    data = _with(
        _literature,
        resources__max_seconds_per_call=86_400,
        resources__estimated_seconds_per_call=86_400,
        resources__max_input_bytes=1,
        cost__external_spend_usd="0.000000000001",
        execution__side_effects=["network"],
    )
    assert validate_capability_manifest(data).resources.max_seconds_per_call == 86_400


@pytest.mark.parametrize(
    "dependency",
    [
        {"kind": "python_package", "name": "-numpy", "version": None},
        {"kind": "python_package", "name": "numpy", "version": "latest"},
        {"kind": "capability", "name": "Not:Valid", "version": None},
        {"kind": "capability", "name": "registered_operations:physics", "version": "1.0"},
        {"kind": "model", "name": "sk-model", "version": None},
        {"kind": "model", "name": "bad model", "version": None},
        {"kind": "dataset", "name": "../outside.csv", "version": None},
        {"kind": "dataset", "name": "/abs/path.csv", "version": None},
        {"kind": "corpus", "name": "Corpus", "version": None},
        {"kind": "system_tool", "name": "git bash", "version": None},
        {"kind": "binary", "name": "git", "version": None},
        {"kind": "python_package", "name": "numpy"},
    ],
)
def test_malformed_dependencies_are_refused(dependency: dict[str, Any]) -> None:
    assert any(error["field"].startswith("dependencies.0") for error in _errors(_with(_literature, dependencies=[dependency])))


def test_dependency_duplicates_and_self_references_are_refused() -> None:
    twice = [{"kind": "python_package", "name": "numpy", "version": None}, {"kind": "python_package", "name": "numpy", "version": ">=1"}]
    assert ("dependencies.1", "duplicate") in _codes(_with(_literature, dependencies=twice))
    itself = [{"kind": "capability", "name": "literature_review", "version": None}]
    assert ("dependencies.0.name", "contradiction") in _codes(_with(_literature, dependencies=itself))
    valid = [
        {"kind": "model", "name": "sentence-transformers/all-MiniLM-L6-v2", "version": None},
        {"kind": "dataset", "name": "data/inputs.csv", "version": "1.0.0"},
        {"kind": "capability", "name": "registered_operations:physics", "version": "0.4.2"},
        {"kind": "system_tool", "name": "docker", "version": ">=24"},
    ]
    accepted = validate_capability_manifest(
        _with(_literature, execution__side_effects=["reads_workspace_datasets"], dependencies=valid)
    )
    assert [dependency.name for dependency in accepted.dependencies] == [
        "sentence-transformers/all-MiniLM-L6-v2",
        "data/inputs.csv",
        "registered_operations:physics",
        "docker",
    ]


@pytest.mark.parametrize(
    "expression",
    ["MIT", "Apache-2.0", "GPL-2.0-or-later WITH Classpath-exception-2.0", "(MIT OR Apache-2.0) AND BSD-3-Clause", "LicenseRef-arc-internal", "MPL-2.0+"],
)
def test_spdx_expressions_are_accepted(expression: str) -> None:
    assert spdx_expression(expression) == expression


@pytest.mark.parametrize("expression", ["", "MIT OR", "AND MIT", "MIT MIT", "(MIT", "MIT)", "()", "MIT OR (Apache-2.0", "proprietary licence", "MIT WITH (X)", "x" * 201, "-MIT"])
def test_malformed_licences_are_refused(expression: str) -> None:
    assert ("licence.expression", "value_error") in _codes(_with(_literature, licence={"expression": expression}))


@pytest.mark.parametrize(
    "reproducibility, field, code",
    [
        ({"determinism": "deterministic", "recorded": ["capability_version", "input_fingerprint"]}, "reproducibility.recorded", "missing"),
        ({"determinism": "seeded", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"]}, "reproducibility.recorded", "missing"),
        ({"determinism": "deterministic", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint", "seed"]}, "reproducibility.recorded", "contradiction"),
        ({"determinism": "random", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint"]}, "reproducibility.determinism", "literal_error"),
        ({"determinism": "seeded", "recorded": ["capability_version", "input_fingerprint", "output_fingerprint", "seed", "hostname"]}, "reproducibility.recorded.4", "literal_error"),
    ],
)
def test_reproducibility_declarations_are_validated(reproducibility: dict[str, Any], field: str, code: str) -> None:
    assert (field, code) in _codes(_with(_literature, reproducibility=reproducibility))


def test_every_error_is_reported_at_once() -> None:
    data = _with(_literature, execution__side_effects=["spawns_process", "model_calls"], reproducibility={"determinism": "seeded", "recorded": ["capability_version"]})
    codes = _codes(data)
    assert {("execution.side_effects", "contradiction"), ("cost.max_model_calls", "contradiction"), ("reproducibility.recorded", "missing")} <= codes


def test_a_validated_manifest_is_immutable() -> None:
    manifest = validate_capability_manifest(_literature())
    with pytest.raises(Exception):
        manifest.version = "2.0.0"  # type: ignore[misc]
