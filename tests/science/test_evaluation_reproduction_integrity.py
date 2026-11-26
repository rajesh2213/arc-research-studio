"""Version-aware reproduction of evaluations that lack their recorded request.

Schema 3 manifests must not pass reproduction for a covered evaluation whose
request is missing, whether it was deleted or never recorded. Schema 1 and 2
manifests keep their established rule: integrity checks pass and reproduction
is unsupported, with nothing recomputed or reinterpreted.
"""

from __future__ import annotations

import copy

import pytest

from persistence.manifest import build_run_manifest, validate_manifest
from persistence.repository import canonical_fingerprint
from persistence.reproduction import (
    ARTIFACT_INTEGRITY_FAILURE,
    INSUFFICIENT_METADATA,
    REPRODUCIBLE_CONFIGURATION,
    UNSUPPORTED_REPRODUCTION,
    verify_reproduction,
)
from persistence.service import ResearchPersistenceService
from science.evaluation import evaluation_request_fingerprint
from science.independent_validation import _result_body, audit_evaluation_record
from test_projectile_integration import _RUN, _repository, _spec
from test_projectile_integration import _evaluate as projectile_evaluate
from test_projectile_sweeps import _sweep

_SWEEPS = {"sensitivity": _sweep("vy0", 0.0, 12.0, 5)}
_POLICY = {"experiment_execution_budget": 0}


def _store(*, drop_request: bool = False):
    service = ResearchPersistenceService(_repository(), enabled=True)
    spec = _spec()
    payload = projectile_evaluate(spec, **_SWEEPS).model_dump(mode="json")
    if drop_request:
        del payload["request"]
    service.repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(_RUN, payload, task_id="step-experiment")
    return service, spec, service.repository.list_artifacts(_RUN)


def _manifest(artifacts: dict) -> dict:
    return build_run_manifest(
        run_id=_RUN,
        question="Projectile?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": _POLICY},
        refinement_policy=_POLICY,
        artifacts=artifacts,
    )


def _raw_request(spec) -> dict:
    return {
        "evaluation_id": "eval-d1300001",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": "projectile_motion",
        "template_version": "1",
        "simulator_version": "d1.3",
        "metrics": ["final_x_position", "final_y_position", "final_x_velocity", "final_y_velocity"],
        "baseline": [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
        **_SWEEPS,
    }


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


def _verify(manifest: dict, artifacts: dict, scope: str = "computation") -> dict:
    return verify_reproduction(manifest, manifest, scope=scope, artifacts=artifacts)


def test_valid_current_evaluation_reproduces_and_reruns() -> None:
    service, spec, artifacts = _store()
    manifest = _manifest(artifacts)
    [row] = artifacts["evaluations"]
    assert manifest["manifest"]["incomplete_request_results"] == []
    assert row["request_fingerprint"] in manifest["manifest"]["request_fingerprints"]
    assert _verify(manifest, artifacts)["status"] == REPRODUCIBLE_CONFIGURATION
    assert audit_evaluation_record(row["payload"], expected_request_fingerprint=row["request_fingerprint"])["status"] == "matched"
    rerun = service.compare_evaluation_rerun(_RUN, _raw_request(spec), spec.model_dump(mode="json"), row["payload"])
    assert rerun["status"] == "outputs_match" and rerun["execution_reproduced"] is True
    assert _manifest(artifacts)["fingerprint"] == manifest["fingerprint"]


def test_deleted_request_fails_reproduction_audit_and_rerun_consistently() -> None:
    service, spec, artifacts = _store()
    manifest = _manifest(artifacts)
    stripped = copy.deepcopy(artifacts)
    [row] = stripped["evaluations"]
    del row["payload"]["request"]
    outcome = _verify(manifest, stripped)
    assert outcome["status"] == INSUFFICIENT_METADATA and outcome["execution_reproduced"] is False
    assert outcome["missing"] == [f"evaluation_request:{row['result_id']}"]
    assert _verify(manifest, stripped, scope="full_research")["status"] == INSUFFICIENT_METADATA
    assert audit_evaluation_record(row["payload"]) == {"status": "unverifiable", "code": "missing_request", "observed_error": None}
    events_before = len(service.repository.list_events(_RUN))
    rerun = service.compare_evaluation_rerun(_RUN, _raw_request(spec), spec.model_dump(mode="json"), row["payload"])
    assert rerun["status"] == "insufficient_metadata" and rerun["execution_reproduced"] is False
    assert rerun["missing"] == [f"evaluation_request:{row['result_id']}"]
    assert len(service.repository.list_events(_RUN)) == events_before


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda row: row["payload"].pop("request_fingerprint"),
        lambda row: row["payload"].update(request_fingerprint="0" * 64),
        lambda row: row.update(request_fingerprint=None),
        lambda row: row.update(request_fingerprint="0" * 64),
    ],
    ids=["payload_fingerprint_absent", "payload_fingerprint_wrong", "row_fingerprint_absent", "row_fingerprint_wrong"],
)
def test_missing_request_with_bad_fingerprint_is_an_integrity_failure(corrupt) -> None:
    _, _, artifacts = _store()
    manifest = _manifest(artifacts)
    tampered = copy.deepcopy(artifacts)
    [row] = tampered["evaluations"]
    del row["payload"]["request"]
    corrupt(row)
    outcome = _verify(manifest, tampered)
    assert outcome["status"] == ARTIFACT_INTEGRITY_FAILURE
    assert outcome["differences"] == [f"request:{row['result_id']}"]


def test_legacy_evaluation_in_a_current_manifest_is_listed_as_incomplete() -> None:
    service, spec, artifacts = _store(drop_request=True)
    [row] = artifacts["evaluations"]
    assert "request" not in row["payload"]
    manifest = _manifest(artifacts)
    assert manifest["manifest"]["incomplete_request_results"] == [row["result_id"]]
    assert row["request_fingerprint"] in manifest["manifest"]["request_fingerprints"]
    for outcome in (_verify(manifest, artifacts), verify_reproduction(manifest, manifest, scope="computation")):
        assert outcome["status"] == INSUFFICIENT_METADATA
        assert outcome["missing"] == [f"request_inputs:{row['result_id']}"]
    assert audit_evaluation_record(row["payload"])["code"] == "missing_request"
    rerun = service.compare_evaluation_rerun(_RUN, _raw_request(spec), spec.model_dump(mode="json"), row["payload"])
    assert rerun["status"] == "insufficient_metadata"


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("drop_request", [False, True])
def test_legacy_manifests_keep_their_compatibility_rule(version: int, drop_request: bool) -> None:
    _, _, artifacts = _store(drop_request=drop_request)
    old = _as_version(_manifest(artifacts), version)
    validate_manifest(old)
    assert "incomplete_request_results" not in old["manifest"]
    for outcome in (_verify(old, artifacts), verify_reproduction(old, old, scope="computation")):
        assert outcome["status"] == UNSUPPORTED_REPRODUCTION
        assert outcome["execution_reproduced"] is False
        assert outcome["missing"] == []


def test_request_and_manifest_fingerprint_mismatches_stay_detectable() -> None:
    _, _, artifacts = _store()
    manifest = _manifest(artifacts)
    edited = copy.deepcopy(artifacts)
    [row] = edited["evaluations"]
    row["payload"]["request"]["absolute_tolerance"] = 1e-9
    row["payload"]["request_fingerprint"] = evaluation_request_fingerprint(row["payload"])
    row["payload"]["result_fingerprint"] = canonical_fingerprint(_result_body(row["payload"]))
    assert audit_evaluation_record(row["payload"])["status"] == "matched"
    assert _verify(manifest, edited)["status"] == ARTIFACT_INTEGRITY_FAILURE
    forged = copy.deepcopy(manifest)
    forged["manifest"]["request_fingerprints"] = []
    assert _verify(forged, artifacts)["status"] == ARTIFACT_INTEGRITY_FAILURE
    forged["fingerprint"] = canonical_fingerprint(forged["manifest"])
    outcome = _verify(forged, artifacts)
    assert outcome["status"] == ARTIFACT_INTEGRITY_FAILURE
    assert outcome["differences"] == [f"request:{row['result_id']}"]


def test_evaluations_outside_the_manifest_are_not_reported() -> None:
    _, _, artifacts = _store()
    manifest = _manifest(artifacts)
    extra = copy.deepcopy(artifacts)
    stray = copy.deepcopy(extra["evaluations"][0])
    stray["result_id"] = "evalres-stray0001"
    stray["result_fingerprint"] = "f" * 64
    del stray["payload"]["request"]
    extra["evaluations"].append(stray)
    assert _verify(manifest, extra)["status"] == REPRODUCIBLE_CONFIGURATION
