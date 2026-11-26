"""D1.5.1: operation identity is enforced by production persistence, manifests, and audits.

Invalid cases go through the real repository and service paths on isolated
SQLite, not only through copies of the contract tables.
"""

from __future__ import annotations

import copy

import pytest

from persistence.errors import PayloadInvalid, ResultNotPersisted
from persistence.manifest import build_run_manifest, request_fingerprint, request_inputs_recorded, validate_manifest
from persistence.repository import _RESULT_ID, ResearchRunRepository
from persistence.reproduction import (
    ARTIFACT_INTEGRITY_FAILURE,
    REPRODUCIBLE_CONFIGURATION,
    UNSUPPORTED_REPRODUCTION,
    verify_reproduction,
)
from persistence.service import ResearchPersistenceService, _with_operation
from persistence.sqlite import isolated_sqlite_factory
from science.experiment_templates import TEMPLATES
from science.independent_validation import _audit_sweeps, audit_evaluation_record
from science.operation_conformance import check_conformance, live_wiring, with_contract
from science.operation_contract import (
    CONTRACTS_BY_OPERATION,
    EVALUATION_RESULT_PREFIX,
    RESULT_PREFIX_BY_OPERATION,
    computation_identity_problem,
    infer_operation,
)
from science.registry import run_registered_computation

_RUN = "run-d1510001"
_POLICY = {"experiment_execution_budget": 0}
_OPERATIONS = sorted(RESULT_PREFIX_BY_OPERATION)


def _result(operation: str) -> dict:
    """A valid result of ``operation`` exactly as ``execute_registered`` stores it."""
    if operation == "verify_mathematics":
        request = {"request_id": "calc-d1510001", "expression": "2 + 3 * 4", "operations": ["numeric"]}
    else:
        template = TEMPLATES[CONTRACTS_BY_OPERATION[operation].template_id]
        request = {"request_id": "sim-d1510001", **{item["name"]: item["value"] for item in template["baseline"]}}
    dumped = run_registered_computation(operation, request).model_dump(mode="json")
    dumped["operation"] = operation
    return dumped


def _repository() -> ResearchRunRepository:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": "Identity?", "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    return repository


def _with_prefix(result: dict, prefix: str) -> dict:
    changed = copy.deepcopy(result)
    changed["result_id"] = f"{prefix}-{result['result_id'].split('-', 1)[1]}"
    return changed


_CROSS = [(own, other) for own in _OPERATIONS for other in _OPERATIONS if own != other]


                                     


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_every_operation_is_stored_under_its_own_prefix(operation: str) -> None:
    repository = _repository()
    result = _result(operation)
    assert result["result_id"].startswith(f"{RESULT_PREFIX_BY_OPERATION[operation]}-")
    assert computation_identity_problem(result) is None
    repository.upsert_computation(_RUN, result)
    repository.record_computation_with_provenance(_RUN, result)
    [row] = repository.list_artifacts(_RUN)["computations"]
    assert row["operation"] == operation and row["payload"] == result


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_service_execution_stores_each_operation(operation: str) -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    result = _result(operation)
    request_id = result["request_id"]
    request = (
        {"request_id": request_id, "expression": "2 + 3 * 4", "operations": ["numeric"]}
        if operation == "verify_mathematics"
        else {"request_id": request_id, **{i["name"]: i["value"] for i in TEMPLATES[CONTRACTS_BY_OPERATION[operation].template_id]["baseline"]}}
    )
    outcome = service.execute_registered(_RUN, operation, request)
    assert outcome["result"]["operation"] == operation


@pytest.mark.parametrize(("own", "other"), _CROSS)
def test_a_result_stored_under_another_operations_prefix_is_rejected(own: str, other: str) -> None:
    repository = _repository()
    relabelled = _with_prefix(_result(own), RESULT_PREFIX_BY_OPERATION[other])
    assert computation_identity_problem(relabelled) == "result_prefix_mismatch"
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, relabelled)
    with pytest.raises(PayloadInvalid):
        repository.record_computation_with_provenance(_RUN, relabelled)
    assert repository.list_artifacts(_RUN)["computations"] == []


@pytest.mark.parametrize(("own", "other"), _CROSS)
def test_a_payload_claiming_another_operation_is_rejected(own: str, other: str) -> None:
    repository = _repository()
    claimed = {**_result(own), "operation": other}
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, claimed)
    consistent_prefix = _with_prefix(claimed, RESULT_PREFIX_BY_OPERATION[other])
    assert computation_identity_problem(consistent_prefix) in {"identity_mismatch", "provenance_mismatch"}
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, consistent_prefix)


@pytest.mark.parametrize(
    "change",
    [
        {"operation": "simulate_damped_harmonic_motion"},
        {"operation": "evaluate_experiment"},
        {"operation": None},
        {"result_id": "orbres-d1510001"},
        {"result_id": f"{EVALUATION_RESULT_PREFIX}-d1510001"},
        {"result_id": "shmres"},
    ],
)
def test_unknown_operations_and_prefixes_are_rejected(change: dict) -> None:
    repository = _repository()
    with pytest.raises(PayloadInvalid):
        repository.upsert_computation(_RUN, {**_result("simulate_simple_harmonic_motion"), **change})


def test_the_service_cannot_store_an_unregistered_operation() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    with pytest.raises(ResultNotPersisted) as raised:
        service.execute_registered(_RUN, "simulate_orbit", {"request_id": "sim-d1510002"})
    assert isinstance(raised.value.__cause__, PayloadInvalid)
    assert service.repository.list_artifacts(_RUN)["computations"] == []


@pytest.mark.parametrize(("own", "other"), _CROSS)
def test_the_service_rejects_a_result_from_another_operation(own: str, other: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import science.registry as registry

    foreign = _result(other)
    del foreign["operation"]
    monkeypatch.setattr(registry, "run_registered_computation", lambda name, request: _Dumped(foreign))
    service = ResearchPersistenceService(_repository(), enabled=True)
    with pytest.raises(ResultNotPersisted) as raised:
        service.execute_registered(_RUN, own, {"request_id": foreign["request_id"]})
    assert isinstance(raised.value.__cause__, PayloadInvalid)
    assert service.repository.list_artifacts(_RUN)["computations"] == []


class _Dumped:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def model_dump(self, mode: str = "json") -> dict:
        return copy.deepcopy(self._payload)


@pytest.mark.parametrize(
    ("operation", "path", "value", "code"),
    [
        ("simulate_simple_harmonic_motion", ("provenance", "engine"), "d1.3/projectile-motion", "provenance_mismatch"),
        ("simulate_simple_harmonic_motion", ("provenance", "simulator"), "projectile_motion", "provenance_mismatch"),
        ("simulate_projectile_motion", ("provenance", "engine"), "d1.2/constant-jerk", "provenance_mismatch"),
        ("simulate_constant_jerk", ("model",), "projectile_motion", "identity_mismatch"),
        ("simulate_constant_acceleration", ("evaluation",), "exact_constant_jerk", "identity_mismatch"),
        ("simulate_constant_acceleration", ("provenance", "simulator"), "constant_jerk", "provenance_mismatch"),
        ("verify_mathematics", ("engine",), "d1.4/simple-harmonic-motion", "identity_mismatch"),
    ],
)
def test_mismatched_engine_or_marker_metadata_is_rejected(operation: str, path: tuple, value: str, code: str) -> None:
    result = _result(operation)
    target = result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    assert computation_identity_problem(result) == code
    with pytest.raises(PayloadInvalid):
        _repository().upsert_computation(_RUN, result)


def test_a_record_from_an_earlier_version_of_the_same_simulator_keeps_its_identity() -> None:
    result = _result("simulate_simple_harmonic_motion")
    result["provenance"]["simulator_version"] = "d1.4-legacy"
    result["provenance"]["engine"] = "d1.0/simple-harmonic-motion"
    assert computation_identity_problem(result) is None


def test_evaluations_are_stored_only_under_the_evaluation_prefix() -> None:
    from test_shm_integration import _evaluate, _spec

    spec = _spec()
    evaluation = _evaluate(spec).model_dump(mode="json")
    for prefix in RESULT_PREFIX_BY_OPERATION.values():
        repository = _repository()
        repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
        with pytest.raises(PayloadInvalid):
            repository.upsert_evaluation(_RUN, _with_prefix(evaluation, prefix))
    repository = _repository()
    repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    repository.upsert_evaluation(_RUN, evaluation)


                                    


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_inference_labels_only_unambiguous_results(operation: str) -> None:
    unlabelled = {key: value for key, value in _result(operation).items() if key != "operation"}
    assert infer_operation(unlabelled) == operation
    assert _with_operation(unlabelled)["operation"] == operation


@pytest.mark.parametrize(("own", "other"), _CROSS)
def test_inference_refuses_a_result_whose_prefix_contradicts_its_markers(own: str, other: str) -> None:
    unlabelled = {key: value for key, value in _result(own).items() if key != "operation"}
    relabelled = _with_prefix(unlabelled, RESULT_PREFIX_BY_OPERATION[other])
    assert infer_operation(relabelled) is None
    assert "operation" not in _with_operation(relabelled)
    with pytest.raises(PayloadInvalid):
        _repository().upsert_computation(_RUN, _with_operation(relabelled))


def test_inference_refuses_contradictory_markers() -> None:
    result = {key: value for key, value in _result("simulate_simple_harmonic_motion").items() if key != "operation"}
    result["provenance"]["engine"] = "d1.3/projectile-motion"
    assert infer_operation(result) is None
    result = {key: value for key, value in _result("simulate_constant_jerk").items() if key != "operation"}
    result["evaluation"] = "exact_constant_acceleration"
    assert infer_operation(result) is None


                             


def _stored(operation: str = "simulate_simple_harmonic_motion"):
    service = ResearchPersistenceService(_repository(), enabled=True)
    service.repository.upsert_computation(_RUN, _result(operation))
    artifacts = service.repository.list_artifacts(_RUN)
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Identity?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": _POLICY},
        refinement_policy=_POLICY,
        artifacts=artifacts,
    )
    return artifacts, manifest


@pytest.mark.parametrize("operation", _OPERATIONS)
def test_valid_identities_still_reproduce(operation: str) -> None:
    artifacts, manifest = _stored(operation)
    assert manifest["manifest"]["incomplete_request_results"] == []
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == (
        REPRODUCIBLE_CONFIGURATION
    )


@pytest.mark.parametrize(
    "tamper",
    [
        lambda row: row["payload"].__setitem__("result_id", "projres-d1510001"),
        lambda row: row["payload"].__setitem__("operation", "simulate_projectile_motion"),
        lambda row: row.__setitem__("operation", "simulate_projectile_motion"),
        lambda row: row.__setitem__("result_id", "shmres-other0001"),
        lambda row: row["payload"]["provenance"].__setitem__("engine", "d1.3/projectile-motion"),
    ],
)
def test_reproduction_reports_a_rewritten_identity_as_an_integrity_failure(tamper) -> None:
    artifacts, manifest = _stored()
    tampered = copy.deepcopy(artifacts)
    [row] = tampered["computations"]
    tamper(row)
    outcome = verify_reproduction(manifest, manifest, scope="computation", artifacts=tampered)
    assert outcome["status"] == ARTIFACT_INTEGRITY_FAILURE
    assert any(item.startswith("identity:") for item in outcome["differences"])


def test_a_manifest_does_not_fingerprint_a_mismatched_identity() -> None:
    artifacts, _ = _stored()
    tampered = copy.deepcopy(artifacts)
    [row] = tampered["computations"]
    row["payload"]["provenance"]["simulator"] = "projectile_motion"
    assert request_inputs_recorded(row["payload"]) is False and request_fingerprint(row["payload"]) is None
    body = build_run_manifest(
        run_id=_RUN,
        question="Identity?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": _POLICY},
        refinement_policy=_POLICY,
        artifacts=tampered,
    )["manifest"]
    assert body["incomplete_request_results"] == [row["result_id"]]
    assert body["request_fingerprints"] == []


def test_valid_payload_fingerprints_are_unchanged_by_identity_checks() -> None:
    payload = _result("simulate_simple_harmonic_motion")
    without_id = {key: value for key, value in payload.items() if key != "result_id"}
    assert request_fingerprint(payload) == request_fingerprint(without_id) is not None


@pytest.mark.parametrize("version", [1, 2])
def test_legacy_manifests_remain_readable_and_unsupported(version: int) -> None:
    from persistence.repository import canonical_fingerprint

    artifacts, manifest = _stored()
    body = {
        key: value
        for key, value in manifest["manifest"].items()
        if key not in {"request_fingerprint_version", "incomplete_request_results"}
    }
    body["schema_version"] = version
    if version == 2:
        body["request_fingerprint_version"] = 2
    old = {"schema_version": version, "fingerprint": canonical_fingerprint(body), "manifest": body}
    validate_manifest(old)
    tampered = copy.deepcopy(artifacts)
    tampered["computations"][0]["payload"]["operation"] = "simulate_projectile_motion"
    for candidate in (artifacts, tampered):
        outcome = verify_reproduction(old, old, scope="computation", artifacts=candidate)
        assert outcome["status"] == UNSUPPORTED_REPRODUCTION and outcome["execution_reproduced"] is False


# Fail-closed evaluation audit dispatch.


def _evaluations() -> dict[str, dict]:
    from test_constant_jerk_evaluation import _evaluate as jerk
    from test_evaluation import _evaluate as acceleration
    from test_projectile_integration import _evaluate as projectile
    from test_shm_integration import _evaluate as shm

    return {
        "c4/constant-acceleration": acceleration().model_dump(mode="json"),
        "c4/constant-jerk": jerk().model_dump(mode="json"),
        "c4/projectile-motion": projectile().model_dump(mode="json"),
        "c4/simple-harmonic-motion": shm().model_dump(mode="json"),
    }


def test_known_engines_pass_their_own_audits() -> None:
    for engine, record in _evaluations().items():
        assert record["provenance"]["engine"] == engine
        assert audit_evaluation_record(record)["status"] == "matched", engine


@pytest.mark.parametrize(
    "engine",
    [None, "", "c4/unknown", "c4/constant-acceleration-v2", "C4/constant-acceleration", "c2/constant-acceleration", "c4"],
)
def test_unknown_engines_never_reach_the_constant_acceleration_audit(engine: object) -> None:
    record = _evaluations()["c4/constant-acceleration"]
    record["provenance"]["engine"] = engine
    assert audit_evaluation_record(record) == {"status": "rejected", "code": "unsupported", "observed_error": None}


@pytest.mark.parametrize(
    ("source", "claimed"),
    [
        (source, claimed)
        for source in ("c4/constant-acceleration", "c4/constant-jerk", "c4/projectile-motion", "c4/simple-harmonic-motion")
        for claimed in ("c4/constant-acceleration", "c4/constant-jerk", "c4/projectile-motion", "c4/simple-harmonic-motion")
        if source != claimed
    ],
)
def test_an_evaluation_relabelled_to_another_known_engine_is_rejected(source: str, claimed: str) -> None:
    record = _evaluations()[source]
    record["provenance"]["engine"] = claimed
    assert audit_evaluation_record(record)["status"] != "matched"


def test_sweep_audit_rejects_an_unknown_engine_directly() -> None:
    record = _evaluations()["c4/constant-acceleration"]
    assert _audit_sweeps(record, record["runs"], "c4/unknown") == {
        "status": "rejected",
        "code": "unsupported",
        "observed_error": None,
    }


                                               


def test_conformance_and_production_use_the_same_prefix_table() -> None:
    assert check_conformance() == []
    for operation, contract in CONTRACTS_BY_OPERATION.items():
        assert RESULT_PREFIX_BY_OPERATION[operation] == contract.result_prefix
        assert _RESULT_ID.fullmatch(f"{contract.result_prefix}-d1510001")
    assert set(RESULT_PREFIX_BY_OPERATION) == set(CONTRACTS_BY_OPERATION) | {"verify_mathematics"}


def test_a_prefix_the_contract_does_not_declare_fails_conformance_and_persistence() -> None:
    wiring = with_contract(live_wiring(), "simulate_simple_harmonic_motion", result_prefix="oscres")
    assert any(item.code == "repository_result_prefix" for item in check_conformance(wiring))
    with pytest.raises(PayloadInvalid):
        _repository().upsert_computation(_RUN, _with_prefix(_result("simulate_simple_harmonic_motion"), "oscres"))
