"""D1.2.2: simulation request fingerprints cover every effective input, and manifest versions are explicit."""

from __future__ import annotations

import copy

import pytest

from persistence.errors import PayloadInvalid
from persistence.manifest import (
    MANIFEST_SCHEMA_VERSION,
    REQUEST_FINGERPRINT_VERSION,
    build_run_manifest,
    request_canonical_body,
    request_fingerprint,
    validate_manifest,
)
from persistence.repository import ResearchRunRepository, canonical_fingerprint
from persistence.reproduction import REPRODUCIBLE_CONFIGURATION, UNSUPPORTED_REPRODUCTION, verify_reproduction
from persistence.service import _with_operation
from persistence.sqlite import isolated_sqlite_factory
from science.registry import run_registered_computation

_RUN = "run-d1220002"
_JERK = {"x0": 1.0, "v0": 2.0, "a0": -1.0, "jerk": 0.5, "duration": 3.0, "sample_count": 4}
_ACCEL = {"x0": 1.0, "v0": 2.0, "acceleration": -1.0, "duration": 3.0, "sample_count": 4}


def _payload(operation: str, request_id: str = "sim-fpreq0001", **inputs: float) -> dict:
    base = _JERK if operation == "simulate_constant_jerk" else _ACCEL
    request = {"request_id": request_id, **base, **inputs}
    return _with_operation(run_registered_computation(operation, request).model_dump(mode="json"))


def _reversed(value: object) -> object:
    if isinstance(value, dict):
        return {key: _reversed(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed(item) for item in value]
    return value


@pytest.mark.parametrize("operation", ["simulate_constant_jerk", "simulate_constant_acceleration"])
def test_identical_logical_requests_share_a_fingerprint(operation: str) -> None:
    first = _payload(operation, "sim-fpreq0001")
    second = _payload(operation, "sim-fpreq0002")
    assert first["request_id"] != second["request_id"]
    assert request_fingerprint(first) == request_fingerprint(second)
    assert request_fingerprint(_reversed(first)) == request_fingerprint(first)
    body = request_canonical_body(first)
    assert body["request_fingerprint_version"] == 2
    assert "request_id" not in body and "samples" not in body


def test_simulation_fingerprints_are_unchanged_by_request_version_3() -> None:
    assert request_fingerprint(_payload("simulate_constant_jerk")) == (
        "865c939b1e46857b633cf3cc5f6024f45b71fe6043eed0e88502763aafe9ba77"
    )
    assert request_fingerprint(_payload("simulate_constant_acceleration")) == (
        "9ad8716d0490208b1a233c4e56ca14bb495162bde8031cb97df9bb5e1db54116"
    )


def test_outputs_and_runtime_fields_do_not_change_the_fingerprint() -> None:
    payload = _payload("simulate_constant_jerk")
    changed = copy.deepcopy(payload)
    changed["samples"][-1]["position"] += 1.0
    changed["warnings"] = ["other"]
    changed["question"] = "Another question"
    changed["task_id"] = "step-other"
    changed["consistency"]["max_absolute_position_error"] = 1.0
    assert request_fingerprint(changed) == request_fingerprint(payload)


def test_integer_and_float_spellings_agree() -> None:
    payload = _payload("simulate_constant_jerk")
    spelled = copy.deepcopy(payload)
    spelled["inputs"]["duration"]["value"] = 3
    spelled["inputs"]["sample_count"] = 4.0
    assert request_fingerprint(spelled) == request_fingerprint(payload)


@pytest.mark.parametrize(
    "change",
    [{"a0": -1.5}, {"jerk": 0.25}, {"v0": 2.5}, {"x0": 0.0}, {"duration": 2.0}, {"sample_count": 5}],
)
def test_each_jerk_input_changes_the_fingerprint(change: dict) -> None:
    assert request_fingerprint(_payload("simulate_constant_jerk", **change)) != request_fingerprint(
        _payload("simulate_constant_jerk")
    )


@pytest.mark.parametrize(
    "change",
    [{"acceleration": -1.5}, {"v0": 2.5}, {"x0": 0.0}, {"duration": 2.0}, {"sample_count": 5}],
)
def test_each_constant_acceleration_input_changes_the_fingerprint(change: dict) -> None:
    assert request_fingerprint(_payload("simulate_constant_acceleration", **change)) != request_fingerprint(
        _payload("simulate_constant_acceleration")
    )


def test_tolerances_units_operation_and_version_change_the_fingerprint() -> None:
    jerk = _payload("simulate_constant_jerk")
    tighter = _payload("simulate_constant_jerk", absolute_tolerance=1e-9)
    assert request_fingerprint(tighter) != request_fingerprint(jerk)
    unit = copy.deepcopy(jerk)
    unit["inputs"]["jerk"]["unit"] = "m/s^2"
    relabelled = dict(jerk, operation="simulate_constant_acceleration")
    version = copy.deepcopy(jerk)
    version["provenance"]["simulator_version"] = "d1.3"
    fingerprints = {request_fingerprint(item) for item in (jerk, unit, relabelled, version)}
    assert len(fingerprints) == 4
    accel = _payload("simulate_constant_acceleration")
    assert request_fingerprint(accel) != request_fingerprint(jerk)


def test_unregistered_operations_have_no_request_fingerprint() -> None:
    payload = dict(_payload("simulate_constant_jerk"), operation="simulate_drag")
    assert request_fingerprint(payload) is None
    assert request_fingerprint({"request_id": "sim-x", "x0": 1.0}) is None


def _manifest(artifacts: dict | None = None) -> dict:
    policy = {"experiment_execution_budget": 0}
    return build_run_manifest(
        run_id=_RUN,
        question="Constant jerk?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )


def test_manifest_records_versioned_fingerprints_from_sqlite_round_trip() -> None:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": "Constant jerk?", "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    jerk = _payload("simulate_constant_jerk")
    accel = _payload("simulate_constant_acceleration", "sim-fpreq0003")
    repository.record_computation_with_provenance(_RUN, jerk, task_id="step-experiment")
    repository.record_computation_with_provenance(_RUN, accel, task_id="step-experiment")
    artifacts = repository.list_artifacts(_RUN)
    manifest = _manifest(artifacts)
    body = manifest["manifest"]
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION == 3
    assert body["request_fingerprint_version"] == REQUEST_FINGERPRINT_VERSION == 3
    assert body["incomplete_request_results"] == []
    assert body["request_fingerprints"] == sorted([request_fingerprint(jerk), request_fingerprint(accel)])
    assert _manifest(artifacts)["fingerprint"] == manifest["fingerprint"]
    assert verify_reproduction(manifest, manifest, scope="computation")["status"] == REPRODUCIBLE_CONFIGURATION


def _as_version(manifest: dict, version: int) -> dict:
    body = {
        key: value
        for key, value in manifest["manifest"].items()
        if key not in {"request_fingerprint_version", "incomplete_request_results"}
    }
    body["schema_version"] = version
    if version == 2:
        body["request_fingerprint_version"] = 2
    return {"schema_version": version, "fingerprint": canonical_fingerprint(body), "manifest": body}


def _as_version_1(manifest: dict) -> dict:
    return _as_version(manifest, 1)


@pytest.mark.parametrize("version", [1, 2])
def test_older_manifests_keep_integrity_but_are_not_reinterpreted(version: int) -> None:
    old = _as_version(_manifest(), version)
    validate_manifest(old)
    outcome = verify_reproduction(old, old, scope="computation")
    assert outcome["status"] == UNSUPPORTED_REPRODUCTION
    assert outcome["execution_reproduced"] is False


def test_mixed_version_markers_are_rejected() -> None:
    current = _manifest()
    missing = copy.deepcopy(current)
    del missing["manifest"]["request_fingerprint_version"]
    missing["fingerprint"] = canonical_fingerprint(missing["manifest"])
    with pytest.raises(PayloadInvalid):
        validate_manifest(missing)
    old = _as_version_1(current)
    old["manifest"]["request_fingerprint_version"] = REQUEST_FINGERPRINT_VERSION
    old["fingerprint"] = canonical_fingerprint(old["manifest"])
    with pytest.raises(PayloadInvalid):
        validate_manifest(old)
    future = copy.deepcopy(current)
    future["schema_version"] = future["manifest"]["schema_version"] = 4
    future["fingerprint"] = canonical_fingerprint(future["manifest"])
    with pytest.raises(PayloadInvalid):
        validate_manifest(future)
