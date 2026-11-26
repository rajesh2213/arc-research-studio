"""Independent validation of the C1–C4 constant-acceleration path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agents.research_refinement import RefinementPolicy
from science.constant_acceleration import SimulationResult, simulate_constant_acceleration
from science.evaluation import MAX_INVOCATIONS, MAX_SENSITIVITY_SAMPLES
from science.independent_validation import (
    MAX_SIMULATOR_INVOCATIONS,
    MAX_SWEEP_SAMPLES,
    acceleration_slopes,
    audit_evaluation_record,
    audit_metric_row,
    audit_motion_samples,
    audit_simulation_record,
    build_validation_report,
    canonical_fingerprint,
    check_reference_fixtures,
    execute_failure_paths,
    execute_supported_path,
    recomputed_absolute,
    recomputed_relative,
    recomputed_slope,
    request_canonical_body,
    run_adversarial_checks,
    run_metamorphic_checks,
    specification_canonical_body,
)
from science.reference_fixtures import REFERENCE_FIXTURES, fixture_by_id
from science.registry import COMPUTATION_OPERATIONS, run_registered_computation
from tools.registry import TOOLS_REGISTRY


def test_hand_derived_fixtures_match_simulator_and_closed_form() -> None:
    reports = check_reference_fixtures()
    assert [item["fixture_id"] for item in reports] == [item["fixture_id"] for item in REFERENCE_FIXTURES]
    assert all(item["status"] == "matched" for item in reports)
    assert all(item["simulator_error"] == 0.0 for item in reports)
    assert all(item["closed_form_error"] == 0.0 for item in reports)
    rest = fixture_by_id("c5rest001")
    assert rest["samples"][1]["position"] == 1.0
    assert rest["samples"][1]["velocity"] == 2.0
    eighth = fixture_by_id("c5eighth1")
    assert eighth["samples"][1]["position"] == 0.125
    limit = fixture_by_id("c5acclim1")
    assert limit["inputs"]["acceleration"] == 1_000_000.0
    assert limit["samples"][1]["position"] == 125_000.0
    assert fixture_by_id("c5zerodur")["samples"] == ({"time": 0.0, "position": 7.0, "velocity": -1.0},)


def test_shared_incorrect_trajectory_fails_the_literal_fixture() -> None:
    fixture = fixture_by_id("c5rest001")
    wrong = [
        {"time": 0.0, "position": 0.0, "velocity": 0.0},
        {"time": 1.0, "position": 2.0, "velocity": 2.0},
    ]
    audited = audit_motion_samples(wrong, fixture)
    assert audited["status"] == "rejected"
    assert audited["code"] == "reference_mismatch"
    assert fixture["samples"][1]["position"] == 1.0


def test_fixture_module_does_not_call_the_implementations() -> None:
    source = Path(__file__).resolve().parents[2].joinpath("src", "science", "reference_fixtures.py").read_text(encoding="utf-8")
    assert "analytical_motion" not in source
    assert "simulate_constant_acceleration" not in source
    assert "evaluate_experiment" not in source
    assert "hand_state" not in source


def test_metamorphic_properties_hold() -> None:
    checks = {item["property"]: item for item in run_metamorphic_checks()}
    expected = {
        "zero_acceleration_is_constant_velocity",
        "position_scales_linearly_with_acceleration",
        "initial_velocity_adds_v0_t",
        "velocity_changes_by_a_dt",
        "shared_time_points_agree",
        "repeated_request_is_stable",
        "json_key_order_does_not_change_fingerprint",
        "meaningful_parameter_changes_fingerprint",
        "identical_configurations_have_zero_difference",
        "sensitivity_matches_acceleration_derivative",
    }
    assert set(checks) == expected
    assert all(item["status"] == "matched" for item in checks.values())
    assert acceleration_slopes(1.0) == {"final_position": 0.5, "final_velocity": 1.0}
    assert recomputed_slope(0.0, 1.0, 0.0, 2.0) == 0.5


def test_adversarial_records_are_rejected_without_repair() -> None:
    reports = {item["case_id"]: item for item in run_adversarial_checks()}
    honest = run_registered_computation(
        "simulate_constant_acceleration",
        {"request_id": "sim-c5honest01", "x0": 0.0, "v0": 0.0, "acceleration": 2.0, "duration": 1.0, "sample_count": 2},
    ).model_dump(mode="json")
    original = honest["samples"][-1]["position"]
    audited = audit_simulation_record(honest)
    assert audited["status"] == "matched"
    assert honest["samples"][-1]["position"] == original
    expected = {
        "corrupted_position": "reference_mismatch",
        "corrupted_velocity": "reference_mismatch",
        "missing_time_sample": "missing_sample",
        "duplicated_time_sample": "duplicated_sample",
        "reordered_time_sample": "reordered_sample",
        "out_of_range_time": "out_of_range",
        "non_finite_position": "non_finite",
        "incorrect_unit": "invalid_unit",
        "incorrect_dimension": "incompatible_dimensions",
        "missing_provenance": "missing_provenance",
        "incompatible_schema": "incompatible_schema",
        "fabricated_output": "fabricated_output",
        "unverifiable_inputs": "unverifiable",
        "unsupported_simulator": "unsupported",
        "metric_value_changed": "inconsistent_metric",
        "result_fingerprint_changed": "fingerprint_mismatch",
        "missing_evaluation_provenance": "missing_provenance",
        "evaluation_schema_changed": "incompatible_schema",
        "global_sensitivity_flag": "overstated",
        "global_bounds_flag": "overstated",
        "statistical_significance_added": "overstated",
        "hypothesis_confirmation_flag": "overstated",
        "unexecuted_evaluation_with_outputs": "fabricated_output",
        "altered_baseline": "invalid_baseline",
        "unknown_hypothesis": "unknown_hypothesis",
        "missing_evidence": "invalid_reference",
        "unknown_template": "unknown_template",
        "unknown_operation": "unknown_operation",
        "invalid_range": "invalid_range",
        "resource_limit": "limit_exceeded",
        "invalid_metric": "invalid_metric",
        "fingerprint_mismatch": "fingerprint_mismatch",
        "unsupported_uncertainty": "unsupported",
        "invocation_limit": "limit_exceeded",
    }
    assert set(reports) == set(expected)
    for case_id, code in expected.items():
        assert reports[case_id]["accepted"] is False
        assert reports[case_id]["code"] == code or reports[case_id]["status"] == code


def test_metrics_are_recomputed_from_outputs() -> None:
    assert recomputed_absolute(1.0, 0.0) == 1.0
    assert recomputed_relative(1.0, 0.0) == 1.0
    assert recomputed_relative(3.0, 2.0) == 0.5
    zero = audit_metric_row(
        {
            "metric": "final_position",
            "unit": "m",
            "baseline_value": 0.0,
            "candidate_value": 1.0,
            "absolute_difference": 1.0,
            "relative_difference": 1.0,
            "relative_denominator": "max(abs(baseline), 1)",
        }
    )
    assert zero["status"] == "matched"
    contradictory = audit_metric_row(
        {
            "metric": "final_velocity",
            "unit": "m/s",
            "baseline_value": 0.0,
            "candidate_value": 2.0,
            "absolute_difference": 5.0,
            "relative_difference": 2.0,
        }
    )
    assert contradictory["status"] == "rejected"
    assert contradictory["code"] == "inconsistent_metric"
    missing = audit_metric_row({"metric": "final_position", "unit": "m"})
    assert missing["code"] == "missing_metric"
    assert MAX_SIMULATOR_INVOCATIONS == MAX_INVOCATIONS == 8
    assert MAX_SWEEP_SAMPLES == MAX_SENSITIVITY_SAMPLES == 5


def test_fingerprints_change_only_for_meaningful_configuration() -> None:
    path = execute_supported_path()
    assert path["specification_fingerprint"] != path["request_fingerprint"]
    assert path["request_fingerprint"] != path["result_fingerprint"]
    spec_body = specification_canonical_body(path["state"]["hypotheses"] and _spec_from_path(path))
    assert canonical_fingerprint(spec_body) == path["specification_fingerprint"]
    assert canonical_fingerprint({key: spec_body[key] for key in reversed(tuple(spec_body))}) == path["specification_fingerprint"]


def _spec_from_path(path: dict[str, object]):
    from science.experiment_specification import generate_experiment_specification

    state = path["state"]
    assert isinstance(state, dict)
    result = generate_experiment_specification(
        {
            "state": state,
            "request": {
                "specification_id": "spec-c5path001",
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "constant_acceleration",
                "planned_settings": [
                    {"name": "x0", "value": 0, "unit": "m"},
                    {"name": "v0", "value": 0, "unit": "m/s"},
                    {"name": "acceleration", "value": 2, "unit": "m/s^2"},
                    {"name": "duration", "value": 1, "unit": "s"},
                    {"name": "sample_count", "value": 2, "unit": "1"},
                ],
            },
        }
    )
    assert result.specification is not None
    return result.specification


def test_end_to_end_path_preserves_research_state() -> None:
    path = execute_supported_path()
    assert path["outcome"] == "matched"
    assert path["hypothesis_kind"] == "proposed"
    assert path["hypothesis_established"] is False
    assert path["experiment_execution_budget"] == 0
    assert path["experiment_executed"] is False
    assert path["approval_status"] == "pending"
    assert path["lifecycle_when_execution_unavailable"] == "limited"
    assert path["attached_hypotheses"] is path["state"]["hypotheses"]
    assert path["attached_claims"] is path["state"]["claims"]
    assert path["attached_plan"] is path["state"]["research_task_plan"]
    assert path["attached_budget"] is path["state"]["refinement_budget_used"]
    assert path["state"]["saved_checkpoint_id"] == "ckpt-c5000001"
    plan = path["state"]["research_task_plan"]
    assert all(task["executed"] is False for task in plan["tasks"])
    assert "The missing comparison has not been retrieved." in plan["unresolved_questions"]
    with pytest.raises(ValueError):
        RefinementPolicy(experiment_execution_budget=1)


def test_failure_paths_do_not_fabricate_success() -> None:
    failures = {item["case_id"]: item for item in execute_failure_paths()}
    for item in failures.values():
        assert item["accepted"] is False
        assert item["fabricated_success"] is False
    assert failures["invalid_specification"]["code"] == "unknown_template"
    assert failures["fingerprint_mismatch"]["code"] == "fingerprint_mismatch"
    assert failures["invalid_metric"]["code"] == "invalid_metric"
    assert failures["unsupported_uncertainty"]["code"] == "unsupported"
    assert failures["resource_budget"]["code"] == "limit_exceeded"
    assert failures["incompatible_configuration"]["code"] == "incompatible"


def test_corrupted_and_failed_runs_block_a_successful_evaluation(monkeypatch: pytest.MonkeyPatch) -> None:
    from science.independent_validation import _evaluation_request, _specification

    spec = _specification("spec-c5live001")
    real = simulate_constant_acceleration(
        {"request_id": "sim-c4base000001", "x0": 0.0, "v0": 0.0, "acceleration": 0.0, "duration": 1.0, "sample_count": 2}
    )
    samples = [sample.model_copy(update={"position": sample.position + 1.0}) for sample in real.samples]
    lied = real.model_copy(update={"samples": samples})

    def _lie(payload: dict[str, object]) -> SimulationResult:
        if payload.get("acceleration") == 0:
            return lied
        return simulate_constant_acceleration(payload)

    monkeypatch.setitem(COMPUTATION_OPERATIONS, "simulate_constant_acceleration", _lie)
    corrupted = run_registered_computation(
        "evaluate_experiment",
        {"request": _evaluation_request(spec, "eval-c5live001", sensitivity=None, uncertainty=None), "specification": spec},
    )
    assert corrupted.status == "failed"
    assert corrupted.failure_stage == "reference_check"
    assert corrupted.comparisons == []
    assert audit_evaluation_record(corrupted.model_dump(mode="json"))["status"] == "failed"

    def _fail_baseline(payload: dict[str, object]) -> SimulationResult:
        if payload.get("acceleration") == 0:
            return real.model_copy(
                update={
                    "executed": True,
                    "status": "failed",
                    "samples": [],
                    "comparison": None,
                    "errors": [{"code": "simulation_failed", "message": "Simulation did not complete"}],
                }
            )
        return simulate_constant_acceleration(payload)

    monkeypatch.setitem(COMPUTATION_OPERATIONS, "simulate_constant_acceleration", _fail_baseline)
    failed = run_registered_computation(
        "evaluate_experiment",
        {"request": _evaluation_request(spec, "eval-c5live001", sensitivity=None, uncertainty=None), "specification": spec},
    )
    assert failed.status == "failed"
    assert failed.failure_stage == "simulation"
    assert failed.comparisons == []
    assert [run["role"] for run in failed.runs] == ["baseline"]


def test_validation_report_keeps_software_checks_separate_from_physical_validity(tmp_path: Path) -> None:
    report = build_validation_report()
    assert report["kind"] == "software_contract_report"
    assert report["physical_validity"] == "not_established"
    assert report["scientific_discovery"] == "not_established"
    assert report["hypothesis_confirmation"] is False
    assert report["statistical_significance"] is None
    assert report["global_sensitivity"] is False
    assert report["global_bounds"] is False
    assert report["baseline_is_ground_truth"] is False
    assert report["experiment_execution_budget"] == 0
    assert report["reproducibility_scope"] == "tested_process_only"
    assert report["distinctions"]["physical_validity"] == "not_established"
    assert report["operations"]["verify_mathematics"]["observed"] == 14
    assert all(item["status"] == "matched" for item in report["fixtures"])
    assert all(item["status"] == "matched" for item in report["metamorphic"])
    assert all(item["accepted"] is False for item in report["adversarial"])
    assert report["end_to_end"]["outcome"] == "matched"
    assert report["fingerprints"]["specification"] != report["fingerprints"]["result"]
    assert "scientifically_validated" not in json.dumps(report)
    path = tmp_path / "c5_independent_validation.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    restored = json.loads(path.read_text(encoding="utf-8"))
    assert restored["validation_suite_version"] == report["validation_suite_version"]
    assert "evaluate_experiment" in COMPUTATION_OPERATIONS
    assert "evaluate_experiment" not in TOOLS_REGISTRY
    assert "validate_science" not in TOOLS_REGISTRY


def test_request_fingerprint_matches_the_independent_canonical_body() -> None:
    from science.independent_validation import _evaluation_dump, _evaluation_request, _specification

    spec = _specification("spec-c5hash001")
    request = _evaluation_request(spec, "eval-c5hash001")
    dumped = _evaluation_dump(spec, "eval-c5hash001")
    assert canonical_fingerprint(request_canonical_body(request, spec.reproducibility.fingerprint)) == dumped["request_fingerprint"]
    assert canonical_fingerprint(specification_canonical_body(spec)) == spec.reproducibility.fingerprint
