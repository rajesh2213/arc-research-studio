"""D1.3.2.1: C4 sweep reports must match the validated request they were planned from.

The valid records are the existing constant-acceleration, constant-jerk, and projectile
evaluations, whose expected values were derived by hand in their own tests. Every
record carries the validated request exactly as fingerprinted.

Most cases edit the request and then recompute both the request and result
fingerprints, as a careful tamperer would. Those records are internally consistent,
so only the request binding can reject them. A recomputed hash cannot expose an edit
that changes nothing else in the record, such as a tolerance. Those cases are caught
only against a trusted fingerprint (``expected_request_fingerprint``) or the
manifest-bound value.
"""

from __future__ import annotations

import copy
import functools
from typing import Any, Callable

import pytest

from persistence.manifest import build_run_manifest
from persistence.reproduction import ARTIFACT_INTEGRITY_FAILURE, REPRODUCIBLE_CONFIGURATION, verify_reproduction
from persistence.service import ResearchPersistenceService
from science.evaluation import evaluation_request_fingerprint
from science.experiment_templates import get_template
from science.independent_validation import (
    _result_body,
    audit_evaluation_record,
    canonical_fingerprint,
    request_canonical_body,
)
from test_constant_jerk_evaluation import _evaluate as jerk_evaluate
from test_evaluation import _evaluate as accel_evaluate
from test_evaluation import _sweep as accel_sweep
from test_projectile_integration import _RUN, _repository, _spec
from test_projectile_integration import _evaluate as projectile_evaluate
from test_projectile_sweeps import _sweep as projectile_sweep

_OPS: dict[str, dict[str, Any]] = {
    "constant_acceleration": {
        "evaluate": accel_evaluate,
        "template": ("constant_acceleration", "1"),
        "other_parameter": "v0",
        "fixed": "x0",
        "wider": {"sensitivity": accel_sweep(0, 4, 3)},
    },
    "constant_jerk": {
        "evaluate": jerk_evaluate,
        "template": ("constant_jerk", "1"),
        "other_parameter": "a0",
        "fixed": "x0",
        "wider": {"sensitivity": {"parameter": "jerk", "lower": 2.0, "upper": 10.0, "samples": 3, "unit": "m/s^3"}},
    },
    "projectile_motion": {
        "evaluate": lambda **kw: projectile_evaluate(
            **{"sensitivity": projectile_sweep("vx0", 1.0, 5.0, 3), "uncertainty": projectile_sweep("vx0", 2.0, 4.0, 2), **kw}
        ),
        "template": ("projectile_motion", "1"),
        "other_parameter": "vy0",
        "fixed": "y0",
        "wider": {"sensitivity": projectile_sweep("vx0", 1.0, 9.0, 3)},
    },
}


@functools.lru_cache(maxsize=None)
def _cached(name: str, variant: str = "default") -> dict:
    op = _OPS[name]
    result = op["evaluate"](**op["wider"]) if variant == "wider" else op["evaluate"]()
    assert result.status == "completed", result.errors
    return result.model_dump(mode="json")


def _record(name: str, variant: str = "default") -> dict:
    return copy.deepcopy(_cached(name, variant))


def _rebind(record: dict) -> dict:
    """Recompute the self-contained hashes after an edit."""
    record["request_fingerprint"] = canonical_fingerprint(record["request"])
    record["result_fingerprint"] = canonical_fingerprint(_result_body(record))
    return record


def _units(name: str) -> dict[str, str]:
    return {item["name"]: item["unit"] for item in get_template(*_OPS[name]["template"])["parameters"]}


def _code(record: dict, **kwargs: Any) -> str:
    checked = audit_evaluation_record(record, **kwargs)
    assert checked["status"] in {"rejected", "unverifiable"}, checked
    return checked["code"]


@pytest.mark.parametrize("name", list(_OPS))
def test_valid_records_carry_their_exact_request_and_still_pass(name: str) -> None:
    record = _record(name)
    request = record["request"]
    assert request["sensitivity"] is not None and request["uncertainty"] is not None
    assert record["request_fingerprint"] == canonical_fingerprint(request) == evaluation_request_fingerprint(record)
    assert request_canonical_body(request, record["specification_fingerprint"]) == request
    assert audit_evaluation_record(record)["status"] == "matched"
    assert audit_evaluation_record(record, expected_request_fingerprint=record["request_fingerprint"])["status"] == "matched"
    assert not any(marker in repr(request).lower() for marker in ("sk-", "api_key", "database_url", "assumptions"))


def test_request_fingerprint_is_unchanged_from_the_raw_request() -> None:
    from test_evaluation import _request
    from test_evaluation import _spec as accel_spec

    spec = accel_spec()
    raw = _request(spec)
    result = accel_evaluate(spec)
    assert result.request_fingerprint == canonical_fingerprint(request_canonical_body(raw, spec.reproducibility.fingerprint))


def _set_sweep(key: str, field: str, value: Callable[[Any], Any]) -> Callable[[str, dict], None]:
    def change(name: str, record: dict) -> None:
        sweep = record["request"][key]
        sweep[field] = value(sweep[field])

    return change


def _other_parameter(name: str, record: dict) -> None:
    other = _OPS[name]["other_parameter"]
    record["request"]["sensitivity"].update(parameter=other, unit=_units(name)[other])


def _move_setting(role: str) -> Callable[[str, dict], None]:
    def change(name: str, record: dict) -> None:
        for item in record["request"][role]:
            if item["name"] == _OPS[name]["fixed"]:
                item["value"] += 1.0

    return change


def _drop_metric(name: str, record: dict) -> None:
    record["request"]["metrics"] = record["request"]["metrics"][:-1]


def _no_interval(name: str, record: dict) -> None:
    record["request"]["uncertainty"] = None


def _no_sensitivity(name: str, record: dict) -> None:
    record["request"]["sensitivity"] = None


def _strategy(name: str, record: dict) -> None:
    record["request"]["sampling_strategy"] = "random_uniform"


def _sweep_unit(name: str, record: dict) -> None:
    record["request"]["sensitivity"]["unit"] = "km"


def _setting_unit(name: str, record: dict) -> None:
    record["request"]["baseline"][0]["unit"] = "km"


def _specification(name: str, record: dict) -> None:
    record["request"]["specification_fingerprint"] = "1" * 64


def _simulator(name: str, record: dict) -> None:
    record["request"]["simulator_version"] = "c0.0"


def _template(name: str, record: dict) -> None:
    others = [item for item in ("constant_acceleration", "constant_jerk", "projectile_motion") if item != _OPS[name]["template"][0]]
    record["request"]["template_id"] = others[0]


def _extra_field(name: str, record: dict) -> None:
    record["request"]["api_key"] = "redacted"


def _unsorted_metrics(name: str, record: dict) -> None:
    record["request"]["metrics"] = list(reversed(record["request"]["metrics"]))


_REQUEST_EDITS = [
    (_set_sweep("sensitivity", "lower", lambda value: value - 1.0), "request_mismatch"),
    (_set_sweep("sensitivity", "upper", lambda value: value + 1.0), "request_mismatch"),
    (_set_sweep("sensitivity", "samples", lambda value: value + 1), "request_mismatch"),
    (_set_sweep("uncertainty", "lower", lambda value: value - 0.5), "request_mismatch"),
    (_set_sweep("uncertainty", "upper", lambda value: value + 0.5), "request_mismatch"),
    (_set_sweep("uncertainty", "samples", lambda value: value + 1), "request_mismatch"),
    (_other_parameter, "request_mismatch"),
    (_strategy, "request_mismatch"),
    (_move_setting("candidate"), "baseline_mismatch"),
    (_move_setting("baseline"), "baseline_mismatch"),
    (_drop_metric, "request_mismatch"),
    (_unsorted_metrics, "request_mismatch"),
    (_no_interval, "request_mismatch"),
    (_no_sensitivity, "request_mismatch"),
    (_sweep_unit, "request_mismatch"),
    (_setting_unit, "invalid_unit"),
    (_specification, "request_mismatch"),
    (_simulator, "request_mismatch"),
    (_template, "request_mismatch"),
    (_extra_field, "request_mismatch"),
]


@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize(("edit", "code"), _REQUEST_EDITS)
def test_rebound_request_edits_are_rejected(name: str, edit: Callable[[str, dict], None], code: str) -> None:
    record = _record(name)
    edit(name, record)
    assert _code(_rebind(record)) == code


@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize(("edit", "code"), _REQUEST_EDITS[:11])
def test_unrebound_request_edits_break_the_request_fingerprint(name: str, edit: Callable[[str, dict], None], code: str) -> None:
    record = _record(name)
    edit(name, record)
    assert _code(record) in {"fingerprint_mismatch", "request_mismatch"}


@pytest.mark.parametrize("name", list(_OPS))
@pytest.mark.parametrize("key", ["absolute_tolerance", "relative_tolerance"])
def test_tolerance_edits_need_a_trusted_fingerprint(name: str, key: str) -> None:
    original = _record(name)
    record = copy.deepcopy(original)
    record["request"][key] = 1e-9
    assert _code(record) == "fingerprint_mismatch"
    _rebind(record)
    assert audit_evaluation_record(record)["status"] == "matched"
    assert _code(record, expected_request_fingerprint=original["request_fingerprint"]) == "fingerprint_mismatch"
    record["request"][key] = 1e-3
    assert _code(_rebind(record)) == "limit_exceeded"


@pytest.mark.parametrize("name", list(_OPS))
def test_consistent_report_grafted_onto_another_request_is_rejected(name: str) -> None:
    original, wider = _record(name), _record(name, "wider")
    assert audit_evaluation_record(wider)["status"] == "matched"
    wider["request"] = copy.deepcopy(original["request"])
    wider["uncertainty"] = copy.deepcopy(original["uncertainty"])
    wider["runs"] = wider["runs"][:5] + copy.deepcopy(original["runs"][5:])
    assert _code(_rebind(wider)) == "request_mismatch"


@pytest.mark.parametrize("name", list(_OPS))
def test_request_fingerprint_must_match_the_stored_value(name: str) -> None:
    record = _record(name)
    stored = record["request_fingerprint"]
    assert _code(record, expected_request_fingerprint="0" * 64) == "fingerprint_mismatch"
    record["request_fingerprint"] = "0" * 64
    assert _code(record) == "fingerprint_mismatch"
    record["request_fingerprint"] = stored
    del record["request"]
    assert audit_evaluation_record(record) == {"status": "unverifiable", "code": "missing_request", "observed_error": None}


@pytest.mark.parametrize("name", list(_OPS))
def test_report_strategy_edits_are_still_rejected(name: str) -> None:
    record = _record(name)
    record["sensitivity"]["strategy"] = "random_uniform"
    assert _code(_rebind(record)) == "inconsistent_metadata"


def test_failed_and_rejected_evaluations_keep_or_omit_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    import science.registry as registry
    from science.projectile_motion import ProjectileResult

    rejected = accel_evaluate(metrics=["final_x_position"])
    assert rejected.status == "rejected" and rejected.request is None and rejected.request_fingerprint is None
    original = registry.run_registered_computation

    def corrupt(name: str, request: dict):
        dumped = original(name, request).model_dump(mode="json")
        dumped["samples"][-1]["x"] += 1e-3
        return ProjectileResult.model_validate(dumped)

    monkeypatch.setattr(registry, "run_registered_computation", corrupt)
    failed = _OPS["projectile_motion"]["evaluate"]()
    assert failed.status == "failed" and failed.request is not None
    assert failed.request_fingerprint == canonical_fingerprint(failed.request)
    assert audit_evaluation_record(failed.model_dump(mode="json"))["status"] == "failed"


def _stored_artifacts():
    service = ResearchPersistenceService(_repository(), enabled=True)
    spec = _spec()
    evaluation = _OPS["projectile_motion"]["evaluate"]()
    service.repository.upsert_specification(_RUN, spec.model_dump(mode="json"))
    service.repository.upsert_evaluation(_RUN, evaluation.model_dump(mode="json"), task_id="step-experiment")
    artifacts = service.repository.list_artifacts(_RUN)
    policy = {"experiment_execution_budget": 0}
    manifest = build_run_manifest(
        run_id=_RUN,
        question="Projectile?",
        configuration={"experiment_execution_budget": 0, "refinement_policy": policy},
        refinement_policy=policy,
        artifacts=artifacts,
    )
    return artifacts, manifest


def test_stored_request_round_trips_and_is_bound_by_the_manifest() -> None:
    artifacts, manifest = _stored_artifacts()
    [row] = artifacts["evaluations"]
    payload = row["payload"]
    assert row["request_fingerprint"] == evaluation_request_fingerprint(payload) == payload["request_fingerprint"]
    assert payload["request_fingerprint"] in manifest["manifest"]["request_fingerprints"]
    anchor = row["request_fingerprint"]
    assert audit_evaluation_record(payload, expected_request_fingerprint=anchor)["status"] == "matched"
    assert verify_reproduction(manifest, manifest, scope="computation", artifacts=artifacts)["status"] == REPRODUCIBLE_CONFIGURATION
    tampered = copy.deepcopy(artifacts)
    tampered_payload = tampered["evaluations"][0]["payload"]
    tampered_payload["request"]["absolute_tolerance"] = 1e-9
    _rebind(tampered_payload)
    assert audit_evaluation_record(tampered_payload, expected_request_fingerprint=anchor)["code"] == "fingerprint_mismatch"
    outcome = verify_reproduction(manifest, manifest, scope="computation", artifacts=tampered)
    assert outcome["status"] == ARTIFACT_INTEGRITY_FAILURE
