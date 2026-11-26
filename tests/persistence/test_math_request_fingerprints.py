"""Math-verification results keep their effective request, and the manifest fingerprints it."""

from __future__ import annotations

import copy

import pytest

from persistence.manifest import (
    build_run_manifest,
    request_canonical_body,
    request_fingerprint,
    request_inputs_recorded,
)
from persistence.repository import ResearchRunRepository
from persistence.reproduction import (
    ARTIFACT_INTEGRITY_FAILURE,
    INSUFFICIENT_METADATA,
    REPRODUCIBLE_CONFIGURATION,
    verify_reproduction,
)
from persistence.service import ResearchPersistenceService, _with_operation
from persistence.sqlite import isolated_sqlite_factory
from science.registry import run_registered_computation
from science.verify import verify_mathematics

_RUN = "run-c1request01"
_QUESTION = "Is v t = d dimensionally consistent?"


def _request(request_id: str = "calc-c1req0001", **overrides: object) -> dict:
    payload: dict = {
        "request_id": request_id,
        "equation": "v * t = d",
        "operations": ["equivalence", "numeric"],
        "variables": [
            {"name": "v", "dimension": "velocity", "unit": "m/s", "value": 2.0},
            {"name": "t", "dimension": "time", "unit": "s", "value": 3.0},
            {"name": "d", "dimension": "length", "unit": "m", "value": 6.0},
        ],
        "assumptions": ["Speed is constant."],
    }
    payload.update(overrides)
    return payload


def _payload(**overrides: object) -> dict:
    return _with_operation(verify_mathematics(_request(**overrides)).model_dump(mode="json"))


def _with_variable(index: int, **change: object) -> list[dict]:
    variables = copy.deepcopy(_request()["variables"])
    variables[index].update(change)
    return variables


def _reversed(value: object) -> object:
    if isinstance(value, dict):
        return {key: _reversed(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed(item) for item in value]
    return value


def test_result_records_every_effective_request_field() -> None:
    payload = _payload(question="A question", task_id="step-check")
    assert payload["operation"] == "verify_mathematics"
    assert payload["request"] == {
        "schema_version": 1,
        "expression": None,
        "equation": "v * t = d",
        "variables": [
            {"name": "v", "dimension": "velocity", "unit": "m/s", "value": 2.0, "lower": None, "upper": None},
            {"name": "t", "dimension": "time", "unit": "s", "value": 3.0, "lower": None, "upper": None},
            {"name": "d", "dimension": "length", "unit": "m", "value": 6.0, "lower": None, "upper": None},
        ],
        "operations": ["equivalence", "numeric"],
        "assumptions": ["Speed is constant."],
        "absolute_tolerance": 1e-9,
        "relative_tolerance": 1e-9,
        "sample_count": 1,
    }
    body = request_canonical_body(payload)
    assert body["request_fingerprint_version"] == 3
    assert body["engine"].startswith("c1/sympy-")
    assert "request_id" not in body["request"] and "question" not in body["request"]


def test_identical_logical_requests_share_a_fingerprint() -> None:
    first = _payload()
    second = _payload(request_id="calc-c1req0002", question="Other wording", task_id="step-other")
    assert request_fingerprint(first) == request_fingerprint(second)
    assert request_fingerprint(_reversed(first)) == request_fingerprint(first)
    reordered = _request()
    reordered = {key: reordered[key] for key in reversed(list(reordered))}
    reordered["variables"] = [{key: item[key] for key in reversed(list(item))} for item in reordered["variables"]]
    assert request_fingerprint(_with_operation(verify_mathematics(reordered).model_dump(mode="json"))) == (
        request_fingerprint(first)
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"equation": "v * t = 2 * d"},
        {"equation": "v*t = d"},
        {"variables": _with_variable(0, value=2.5)},
        {"variables": _with_variable(2, unit=None)},
        {"variables": _with_variable(2, dimension={"L": 1})},
        {"variables": _with_variable(1, value=None, lower=1.0, upper=4.0)},
        {"operations": ["equivalence"]},
        {"operations": ["numeric", "equivalence"]},
        {"assumptions": []},
        {"absolute_tolerance": 1e-6},
        {"relative_tolerance": 1e-6},
        {"sample_count": 3},
    ],
)
def test_each_effective_input_changes_the_fingerprint(overrides: dict) -> None:
    changed = _payload(**overrides)
    assert changed["request"] is not None, changed["errors"]
    assert request_fingerprint(changed) != request_fingerprint(_payload())


def test_expression_and_equation_requests_stay_distinct() -> None:
    expression = _payload(equation=None, expression="v * t", operations=["simplify"])
    assert expression["request"]["expression"] == "v * t" and expression["request"]["equation"] is None
    assert request_fingerprint(expression) != request_fingerprint(_payload(operations=["simplify"]))


def test_rejected_requests_are_not_stored_and_marked_incomplete() -> None:
    invalid = _with_operation(verify_mathematics(_request(operations=[])).model_dump(mode="json"))
    assert invalid["executed"] is False and invalid["request"] is None
    secret = _with_operation(verify_mathematics(_request(assumptions=["sk-not-a-real-key"])).model_dump(mode="json"))
    assert secret["request"] is None and "sk-" not in str(secret)
    for payload in (invalid, secret):
        assert request_inputs_recorded(payload) is False
        assert request_fingerprint(payload) is None


def test_failed_but_valid_requests_keep_their_inputs() -> None:
    failed = _payload(equation="v + t = d")
    assert failed["status"] == "failed"
    assert failed["request"]["equation"] == "v + t = d"
    assert request_inputs_recorded(failed) is True


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p.pop("request"),
        lambda p: p["request"].pop("variables"),
        lambda p: p["request"].update(operations=[]),
        lambda p: p["request"].update(equation=None),
        lambda p: p["request"].update(expression="v * t"),
        lambda p: p["request"].update(extra=1),
    ],
)
def test_partial_or_legacy_c1_records_are_incomplete(change) -> None:
    payload = _payload()
    change(payload)
    assert request_inputs_recorded(payload) is False
    assert request_fingerprint(payload) is None


def _repository() -> ResearchRunRepository:
    factory, label = isolated_sqlite_factory("sqlite://")
    repository = ResearchRunRepository(factory, backend_label=label)
    repository.create_run(
        {"run_id": _RUN, "question": _QUESTION, "configuration": {"experiment_execution_budget": 0}, "stage": "plan"}
    )
    return repository


def _manifest(artifacts: dict) -> dict:
    policy = {"experiment_execution_budget": 0}
    return build_run_manifest(
        run_id=_RUN,
        question=_QUESTION,
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )


def test_request_round_trips_through_sqlite_and_recomputes_its_fingerprint() -> None:
    service = ResearchPersistenceService(_repository(), enabled=True)
    outcome = service.execute_registered(_RUN, "verify_mathematics", _request())
    assert outcome["result"]["status"] == "completed"
    artifacts = service.repository.list_artifacts(_RUN)
    [row] = artifacts["computations"]
    assert row["operation"] == "verify_mathematics"
    assert row["payload"]["request"] == outcome["result"]["request"]
    assert row["payload"]["request"]["variables"][0] == {
        "name": "v", "dimension": "velocity", "unit": "m/s", "value": 2.0, "lower": None, "upper": None,
    }
    expected = request_fingerprint(_payload())
    assert request_fingerprint(row["payload"]) == expected
    manifest = _manifest(artifacts)
    assert expected in manifest["manifest"]["request_fingerprints"]
    assert manifest["manifest"]["incomplete_request_results"] == []
    report = verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)
    assert report["status"] == REPRODUCIBLE_CONFIGURATION
    rerun = run_registered_computation("verify_mathematics", _request("calc-c1req0009"))
    assert request_fingerprint(_with_operation(rerun.model_dump(mode="json"))) == expected


def test_graph_hook_labels_and_stores_c1_results() -> None:
    result = verify_mathematics(_request()).model_dump(mode="json")
    assert "operation" not in result
    assert _with_operation(result)["operation"] == "verify_mathematics"
    repository = _repository()
    repository.record_computation_with_provenance(_RUN, _with_operation(result))
    assert repository.list_artifacts(_RUN)["computations"][0]["payload"]["request"] == result["request"]


def test_tampered_stored_request_fails_artifact_integrity() -> None:
    repository = _repository()
    repository.record_computation_with_provenance(_RUN, _payload())
    artifacts = repository.list_artifacts(_RUN)
    manifest = _manifest(artifacts)
    tampered = copy.deepcopy(artifacts)
    tampered["computations"][0]["payload"]["request"]["equation"] = "v * t = 2 * d"
    report = verify_reproduction(manifest, manifest, scope="computation", artifacts=tampered)
    assert report["status"] == ARTIFACT_INTEGRITY_FAILURE
    assert report["differences"] == [f"request:{artifacts['computations'][0]['result_id']}"]


def test_results_without_recorded_inputs_are_not_reported_reproducible() -> None:
    repository = _repository()
    legacy = _payload()
    legacy.pop("request")
    repository.record_computation_with_provenance(_RUN, legacy)
    artifacts = repository.list_artifacts(_RUN)
    manifest = _manifest(artifacts)
    result_id = artifacts["computations"][0]["result_id"]
    assert manifest["manifest"]["incomplete_request_results"] == [result_id]
    assert manifest["manifest"]["request_fingerprints"] == []
    report = verify_reproduction(manifest, manifest, scope="computation")
    assert report["status"] == INSUFFICIENT_METADATA
    assert report["missing"] == [f"request_inputs:{result_id}"]
    assert report["execution_reproduced"] is False
