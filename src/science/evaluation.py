"""Baseline comparison, sensitivity, and bounded uncertainty for one template.

The evaluator runs the template's registered operation (constant acceleration,
constant jerk, projectile motion, simple harmonic motion, or sorting comparison
counts) for declared configurations.
A baseline is a comparison configuration. An interval is not a probability
distribution. A passing comparison leaves the hypothesis proposed.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from science.analytical_motion import compare_to_closed_form
from science.constant_acceleration import MAX_NEWTONIAN_SPEED
from science.constant_jerk import peak_speed
from science.projectile_motion import projectile_peak_speed
from science.simple_harmonic_motion import harmonic_envelope_problem
from science.dimensions import parse_dimension, unit_matches
from science.experiment_specification import (
    ExperimentSpecification,
    configuration_fingerprint,
    evaluated_parameters,
    specification_baseline,
)
from science.experiment_templates import get_template
from science.operation_contract import CONTRACTS_BY_OPERATION

EVALUATION_SCHEMA_VERSION = 1
MAX_SENSITIVITY_SAMPLES = 5
MAX_UNCERTAINTY_SAMPLES = 5
MAX_VARIED_PARAMETERS = 1
MAX_INVOCATIONS = 8
_METRICS = frozenset({"final_position", "final_velocity", "final_acceleration"})
_PROJECTILE_OUTPUTS = (
    ("final_x_position", "m"),
    ("final_y_position", "m"),
    ("final_x_velocity", "m/s"),
    ("final_y_velocity", "m/s"),
)
_PROJECTILE_METRICS = frozenset(metric for metric, _ in _PROJECTILE_OUTPUTS)
_SORTING_OUTPUTS = (("insertion_sort_comparisons", "1"), ("merge_sort_comparisons", "1"))
_SORTING_METRICS = frozenset(metric for metric, _ in _SORTING_OUTPUTS)
_HEAP_OUTPUTS = (("heap_sort_comparisons", "1"),)
_HEAP_METRICS = frozenset(metric for metric, _ in _HEAP_OUTPUTS)
_UNITS = {
    "input_size": "1",
    "reversed_prefix": "1",
    "run_length": "1",
    "key_repeat": "1",
    "x0": "m",
    "y0": "m",
    "v0": "m/s",
    "vx0": "m/s",
    "vy0": "m/s",
    "acceleration": "m/s^2",
    "a0": "m/s^2",
    "g": "m/s^2",
    "jerk": "m/s^3",
    "omega": "rad/s",
    "duration": "s",
    "sample_count": "1",
}
_EVAL_ID = re.compile(r"^eval-[a-z0-9]{8,32}$")
_SECRET_MARKERS = ("sk-", "openai_api_key", "database_url")
_RELATIVE_RULE = "abs(candidate-baseline)/max(abs(baseline), 1)"
_MESSAGES = {
    "malformed": "Evaluation request is invalid",
    "unknown_template": "Experiment template is not approved",
    "unknown_operation": "Experiment operation is not registered",
    "incompatible": "Configurations are not comparable",
    "fingerprint_mismatch": "Specification fingerprint does not match",
    "invalid_range": "Parameter is outside the approved range",
    "invalid_unit": "Unit is not supported",
    "incompatible_dimensions": "Dimensions are not compatible",
    "invalid_metric": "Metric is not approved for this evaluation",
    "limit_exceeded": "Evaluation limit exceeded",
    "unsupported": "Evaluation action is not supported",
    "reference_mismatch": "Simulation does not match the analytical reference",
    "simulation_failed": "Simulation did not complete",
    "non_finite": "Evaluation output is not finite",
    "outside_model_envelope": "Configuration is outside the model envelope",
    "invalid_baseline": "Specification baseline does not keep its planned scenario with template reference values",
    "no_comparison": "No independent variable is a parameter this operation compares",
}
_WARNINGS = (
    "A baseline is a comparison configuration.",
    "One-at-a-time variation is a finite difference on this model.",
    "An interval is not a probability distribution.",
    "Observed ranges cover the evaluated points.",
    "A passing comparison leaves the hypothesis proposed.",
)
_EFFECTS = (
    {
        "output": "position",
        "unit": "m",
        "acceleration_term": "(1/2)*a*t*t",
        "initial_sample": "stays at the initial position",
    },
    {
        "output": "velocity",
        "unit": "m/s",
        "acceleration_term": "a*t",
        "initial_sample": "stays at the initial velocity",
    },
)
_JERK_EFFECTS = (
    {"output": "position", "unit": "m", "jerk_term": "(1/6)*j*t*t*t", "initial_sample": "stays at the initial position"},
    {"output": "velocity", "unit": "m/s", "jerk_term": "(1/2)*j*t*t", "initial_sample": "stays at the initial velocity"},
    {"output": "acceleration", "unit": "m/s^2", "jerk_term": "j*t", "initial_sample": "stays at the initial acceleration"},
)
_PROJECTILE_EFFECTS = (
    {"output": "x", "unit": "m", "velocity_term": "vx0*t", "initial_sample": "stays at the initial x"},
    {"output": "y", "unit": "m", "velocity_term": "vy0*t", "gravity_term": "-(1/2)*g*t*t", "initial_sample": "stays at the initial y"},
    {"output": "vx", "unit": "m/s", "velocity_term": "vx0", "initial_sample": "equals vx0"},
    {"output": "vy", "unit": "m/s", "velocity_term": "vy0", "gravity_term": "-g*t", "initial_sample": "equals vy0"},
)
_SHM_EFFECTS = (
    {"output": "position", "unit": "m", "formula": "x0*cos(omega*t) + (v0/omega)*sin(omega*t)", "initial_sample": "equals x0"},
    {"output": "velocity", "unit": "m/s", "formula": "-omega*x0*sin(omega*t) + v0*cos(omega*t)", "initial_sample": "equals v0"},
    {"output": "acceleration", "unit": "m/s^2", "formula": "-omega^2*x", "initial_sample": "equals -omega^2*x0"},
)
_SORTING_EFFECTS = (
    {
        "output": "insertion_sort_comparisons",
        "unit": "1",
        "formula": "inversions + (n-1) - (elements that reach the front); runs of k positions add k*(k-1)/2 inversions each, "
        "and only the first run's elements after its first reach the front",
        "sorted_input": "n-1",
    },
    {
        "output": "merge_sort_comparisons",
        "unit": "1",
        "formula": "sum over merges of |L| + |R| minus the uncompared tail",
        "sorted_input": "sum over merges of |L|",
    },
)
_HEAP_EFFECTS = (
    {
        "output": "heap_sort_comparisons",
        "unit": "1",
        "formula": "sum over build and extraction sift-downs of the children examined at each level visited",
        "sorted_input": "counted, no closed form is used",
    },
)
_SWEEP_CLAIMS = {"interpretation": "parameter_sensitivity_under_stated_model", "physical_validity": "not_assessed"}
_INTERVAL_CLAIMS = {
    "interpretation": "declared_input_interval_under_stated_model",
    "physical_validity": "not_assessed",
    "real_world_prediction": False,
}
_COUNT_SWEEP_CLAIMS = {"interpretation": "comparison_count_change_for_stated_implementations", "measures_runtime": False}
_COUNT_INTERVAL_CLAIMS = {
    "interpretation": "declared_input_interval_for_stated_implementations",
    "measures_runtime": False,
    "real_world_prediction": False,
}


class NamedSetting(BaseModel):
    """One named magnitude and its unit."""

    model_config = ConfigDict(extra="forbid")

    name: str
    value: float
    unit: str

    @field_validator("name", "unit")
    @classmethod
    def _text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("malformed")
        return value.strip()

    @field_validator("value", mode="before")
    @classmethod
    def _finite(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("malformed")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non_finite")
        return number


class ParameterSweep(BaseModel):
    """Inclusive bounds for one parameter."""

    model_config = ConfigDict(extra="forbid")

    parameter: str
    lower: float
    upper: float
    samples: int
    unit: str

    @field_validator("parameter", "unit")
    @classmethod
    def _text(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("malformed")
        return value.strip()

    @field_validator("lower", "upper", mode="before")
    @classmethod
    def _finite(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("malformed")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non_finite")
        return number

    @field_validator("samples", mode="before")
    @classmethod
    def _count(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("malformed")
        return value


class MetricComparison(BaseModel):
    """Absolute and relative difference for one output."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    unit: str
    baseline_value: float
    candidate_value: float
    absolute_difference: float
    relative_difference: float
    relative_denominator: Literal["max(abs(baseline), 1)"] = "max(abs(baseline), 1)"


class SensitivityEstimate(BaseModel):
    """Endpoint finite difference for one output."""

    model_config = ConfigDict(extra="forbid")

    output: str
    output_unit: str
    input_parameter: str
    input_unit: str
    sensitivity_unit: str
    absolute_output_change: float
    relative_output_change: float
    finite_difference: float
    finite_difference_definition: Literal["(output_last-output_first)/(input_last-input_first)"] = (
        "(output_last-output_first)/(input_last-input_first)"
    )


class EvaluationResult(BaseModel):
    """One finished or refused evaluation."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    evaluation_id: str
    schema_version: int = EVALUATION_SCHEMA_VERSION
    specification_id: str | None = None
    specification_fingerprint: str | None = None
    request_fingerprint: str | None = None
    request: dict[str, Any] | None = None
    result_fingerprint: str | None = None
    executed: bool
    status: Literal["completed", "failed", "rejected"]
    failure_stage: Literal["input_validation", "simulation", "reference_check", "metric_calculation"] | None = None
    baseline_is_ground_truth: Literal[False] = False
    hypothesis_established: Literal[False] = False
    hypothesis_confirmation: Literal[False] = False
    experiment_execution_budget: Literal[0] = 0
    experiment_executed: Literal[False] = False
    approval_requested: Literal[False] = False
    comparisons: list[MetricComparison] = Field(default_factory=list)
    comparison_basis: dict[str, Any] | None = None
    sensitivity: dict[str, Any] | None = None
    uncertainty: dict[str, Any] | None = None
    numerical_error: dict[str, Any] | None = None
    output_effects: list[dict[str, str]] = Field(default_factory=list)
    runs: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    provenance: dict[str, Any]


def comparison_basis(baseline: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    """What a comparison changes and what it holds fixed, read from its two configurations.

    It is derived from the request, which the request fingerprint covers.
    """
    before = {item["name"]: (float(item["value"]), item["unit"]) for item in baseline}
    after = {item["name"]: (float(item["value"]), item["unit"]) for item in candidate}
    changed = sorted(name for name in after if before.get(name) != after[name])
    return {
        "rule": "planned_scenario_with_template_reference",
        "changed_parameters": changed,
        "differences": [
            {"parameter": name, "unit": after[name][1], "baseline": before[name][0], "candidate": after[name][0]}
            for name in changed
        ],
        "fixed": [{"name": name, "value": after[name][0], "unit": after[name][1]} for name in sorted(after) if name not in changed],
        "baseline_is_ground_truth": False,
    }


def absolute_difference(candidate: float, baseline: float) -> float:
    """Absolute change from the baseline value to the candidate value."""
    return abs(candidate - baseline)


def relative_difference(candidate: float, baseline: float) -> float:
    """Relative change. The denominator is ``max(abs(baseline), 1)``.

    A baseline of zero uses a denominator of 1, so the relative difference
    equals the absolute difference.
    """
    return abs(candidate - baseline) / max(abs(baseline), 1.0)


def finite_difference(first_output: float, last_output: float, first_input: float, last_input: float) -> float:
    """Endpoint slope ``(output_last - output_first) / (input_last - input_first)``."""
    span = last_input - first_input
    if span == 0:
        raise ValueError("invalid_range")
    return (last_output - first_output) / span


def linspace_endpoints(lower: float, upper: float, count: int) -> list[float]:
    """Deterministic samples that include both bounds."""
    if count < 2:
        raise ValueError("invalid_range")
    values = [lower + (upper - lower) * index / (count - 1) for index in range(count)]
    values[0] = float(lower)
    values[-1] = float(upper)
    return values


def recheck_samples(config: dict[str, float], samples: list[object], *, atol: float, rtol: float) -> dict[str, Any]:
    """Compare samples with the closed-form reference. The simulator flag is not used."""
    return compare_to_closed_form(
        x0=config["x0"],
        v0=config["v0"],
        acceleration=config["acceleration"],
        duration=config["duration"],
        sample_count=int(config["sample_count"]),
        samples=samples,
        absolute_tolerance=atol,
        relative_tolerance=rtol,
    )


def evaluate_experiment(raw: dict[str, Any]) -> EvaluationResult:
    """Compare, vary, and bound one linked constant-acceleration or constant-jerk specification."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if not isinstance(raw, dict) or _contains_secret(raw.get("request")):
        return _rejected("eval-rejected", "malformed", specification_id=None)
    request_raw = raw.get("request")
    specification_raw = raw.get("specification")
    if not isinstance(request_raw, dict) or _contains_secret(request_raw):
        return _rejected(_safe_eval_id(request_raw), "malformed", specification_id=None)
    if set(request_raw) - _REQUEST_FIELDS:
        return _rejected(_safe_eval_id(request_raw), "unsupported", specification_id=None)
    try:
        request = _parse_request(request_raw)
        specification = (
            specification_raw
            if isinstance(specification_raw, ExperimentSpecification)
            else ExperimentSpecification.model_validate(specification_raw)
        )
    except (ValidationError, ValueError) as exc:
        return _rejected(_safe_eval_id(request_raw), _code_from(str(exc)), specification_id=None)
    path = _PATHS.get(specification.operation)
    if path is not None and any(metric not in path["metrics"] for metric in request["metrics"]):
        return _rejected(_safe_eval_id(request_raw), "invalid_metric", specification_id=None)
    return _evaluate(request, specification)


def _evaluate(request: dict[str, Any], specification: ExperimentSpecification) -> EvaluationResult:
    evaluation_id = request["evaluation_id"]
    path = _PATHS.get(specification.operation)
    if path is None:
        return _rejected(evaluation_id, "unknown_operation", specification.specification_id)
    template = get_template(specification.template_id, specification.template_version)
    if template is None or request["template_id"] != template["template_id"]:
        return _rejected(evaluation_id, "unknown_template", specification.specification_id)
    if request["template_version"] != template["template_version"]:
        return _rejected(evaluation_id, "unknown_template", specification.specification_id)
    if request["simulator_version"] != template["operation_version"] or specification.operation != template["operation"]:
        return _rejected(evaluation_id, "unknown_operation", specification.specification_id)
    fingerprint = configuration_fingerprint(specification)
    if request["specification_fingerprint"] != fingerprint or specification.reproducibility.fingerprint != fingerprint:
        return _rejected(evaluation_id, "fingerprint_mismatch", specification.specification_id)
    if specification.specification_id != request["specification_id"]:
        return _rejected(evaluation_id, "incompatible", specification.specification_id)
    if specification.lifecycle not in {"validated", "awaiting_approval"}:
        return _rejected(evaluation_id, "incompatible", specification.specification_id)
    if {item.name for item in specification.planned_settings} != {item["name"] for item in template["parameters"]}:
        return _rejected(evaluation_id, "incompatible", specification.specification_id)
    expected_baseline = {
        item["name"]: (float(item["value"]), item["unit"]) for item in specification_baseline(specification, template)
    }
    if _setting_map(specification.baseline) != expected_baseline:
        return _rejected(evaluation_id, "invalid_baseline", specification.specification_id)
    try:
        baseline = _configuration(request["baseline"], template)
        candidate = _configuration(request["candidate"], template)
    except ValueError as exc:
        return _rejected(evaluation_id, _code_from(str(exc)), specification.specification_id)
    if _setting_map(specification.baseline) != _value_map(baseline):
        return _rejected(evaluation_id, "incompatible", specification.specification_id)
    if _setting_map(specification.planned_settings) != _value_map(candidate):
        return _rejected(evaluation_id, "incompatible", specification.specification_id)
    if not _same_controls(baseline, candidate, path["varied"]):
        return _rejected(evaluation_id, "incompatible", specification.specification_id)
    if not evaluated_parameters(specification.operation, [item.name for item in specification.independent_variables]):
        return _rejected(evaluation_id, "no_comparison", specification.specification_id)
    basis = comparison_basis(request["baseline"], request["candidate"])
    if not _units_ok(template):
        return _rejected(evaluation_id, "incompatible_dimensions", specification.specification_id)
    sensitivity = request.get("sensitivity")
    uncertainty = request.get("uncertainty")
    allowed = path["sweep_parameters"]
    if allowed is not None and any(item is not None and item["parameter"] not in allowed for item in (sensitivity, uncertainty)):
        return _rejected(evaluation_id, "unsupported", specification.specification_id)
    invocations = 2
    if sensitivity is not None:
        try:
            _check_sweep(sensitivity, template, "sensitivity")
        except ValueError as exc:
            return _rejected(evaluation_id, _code_from(str(exc)), specification.specification_id)
        invocations += sensitivity["samples"]
    if uncertainty is not None:
        try:
            _check_sweep(uncertainty, template, "uncertainty")
        except ValueError as exc:
            return _rejected(evaluation_id, _code_from(str(exc)), specification.specification_id)
        invocations += uncertainty["samples"]
    if invocations > MAX_INVOCATIONS:
        return _rejected(evaluation_id, "limit_exceeded", specification.specification_id)
    envelope = path["envelope"]
    if envelope is not None and any(envelope(config) for config in _planned_configs(baseline, candidate, sensitivity, uncertainty)):
        return _rejected(evaluation_id, "outside_model_envelope", specification.specification_id)
    run = path["run"]
    request_body = _request_body(request, fingerprint)
    request_fingerprint = _sha256(request_body)
    runs: list[dict[str, Any]] = []
    baseline_run = run("baseline", baseline, "c4base000001", request)
    runs.append(_public_run(baseline_run))
    if baseline_run["error"] is not None:
        return _failed(
            evaluation_id,
            specification,
            request_body,
            "simulation" if baseline_run["stage"] == "simulation" else baseline_run["stage"],
            baseline_run["error"],
            runs,
            specification.assumptions,
        )
    candidate_run = run("candidate", candidate, "c4cand000001", request)
    runs.append(_public_run(candidate_run))
    if candidate_run["error"] is not None:
        return _failed(
            evaluation_id,
            specification,
            request_body,
            candidate_run["stage"],
            candidate_run["error"],
            runs,
            specification.assumptions,
        )
    try:
        comparisons = _comparisons(baseline_run, candidate_run, request["metrics"])
    except ValueError as exc:
        return _failed(
            evaluation_id,
            specification,
            request_body,
            "metric_calculation",
            _code_from(str(exc)),
            runs,
            specification.assumptions,
        )
    sensitivity_report = None
    if sensitivity is not None:
        sensitivity_report, sensitivity_runs, sensitivity_error = path["sensitivity"](candidate, sensitivity, request, run)
        runs.extend(sensitivity_runs)
        if sensitivity_error is not None:
            return _failed(
                evaluation_id,
                specification,
                request_body,
                sensitivity_error[0],
                sensitivity_error[1],
                runs,
                specification.assumptions,
            )
    uncertainty_report = path["uncertainty"](candidate, uncertainty, request, runs, run)
    if isinstance(uncertainty_report, tuple):
        return _failed(
            evaluation_id,
            specification,
            request_body,
            uncertainty_report[0],
            uncertainty_report[1],
            runs,
            specification.assumptions,
        )
    numerical = {
        "source": "independent_closed_form_reference",
        "max_absolute_error": max(run["max_absolute_error"] for run in runs),
        "distinct_from_input_uncertainty": True,
        "distinct_from_sensitivity": True,
    }
    body = {
        "specification_fingerprint": fingerprint,
        "request_fingerprint": request_fingerprint,
        "comparisons": [item.model_dump(mode="json") for item in comparisons],
        "sensitivity": sensitivity_report,
        "uncertainty": uncertainty_report,
        "numerical_error": numerical,
        "runs": runs,
    }
    return EvaluationResult(
        result_id=_result_id(evaluation_id),
        evaluation_id=evaluation_id,
        specification_id=specification.specification_id,
        specification_fingerprint=fingerprint,
        request_fingerprint=request_fingerprint,
        request=request_body,
        result_fingerprint=_sha256(body),
        executed=True,
        status="completed",
        comparisons=comparisons,
        comparison_basis=basis,
        sensitivity=sensitivity_report,
        uncertainty=uncertainty_report,
        numerical_error=numerical,
        output_effects=list(path["effects"]),
        runs=runs,
        warnings=list(_WARNINGS),
        assumptions=list(specification.assumptions),
        checks=["schema", "fingerprint", "units", "simulation", "reference", "metrics", "sensitivity", "uncertainty"],
        provenance=_provenance(template),
    )


def _run(role: str, config: dict[str, float], suffix: str, request: dict[str, Any]) -> dict[str, Any]:
    request_id = f"sim-{suffix}"
    payload = {
        "request_id": request_id,
        "x0": config["x0"],
        "v0": config["v0"],
        "acceleration": config["acceleration"],
        "duration": config["duration"],
        "sample_count": int(config["sample_count"]),
        "absolute_tolerance": request["absolute_tolerance"],
        "relative_tolerance": request["relative_tolerance"],
    }
    from science.registry import run_registered_computation

    result = run_registered_computation("simulate_constant_acceleration", payload)
    samples = [sample.model_dump() for sample in getattr(result, "samples", [])]
    stage = "simulation"
    error = None
    if getattr(result, "status", None) != "completed" or getattr(result, "executed", False) is not True:
        error = "simulation_failed"
    else:
        report = recheck_samples(
            config,
            samples,
            atol=request["absolute_tolerance"],
            rtol=request["relative_tolerance"],
        )
        stage = "reference_check"
        if report.get("within_tolerance") is not True:
            error = str(report.get("code") or "reference_mismatch")
            if error == "non_finite":
                error = "non_finite"
    final_position = None if error or not samples else samples[-1]["position"]
    final_velocity = None if error or not samples else samples[-1]["velocity"]
    reference_error = None
    comparison = getattr(result, "comparison", None)
    if comparison is not None and error is None:
        reference_error = comparison.max_absolute_error
    return {
        "role": role,
        "request_id": request_id,
        "configuration": dict(config),
        "executed": bool(getattr(result, "executed", False)),
        "status": getattr(result, "status", "failed"),
        "samples": [] if error else samples,
        "final_position": final_position,
        "final_velocity": final_velocity,
        "max_absolute_error": 0.0 if reference_error is None else reference_error,
        "error": error,
        "stage": stage if error else None,
    }


def _run_jerk(role: str, config: dict[str, float], suffix: str, request: dict[str, Any]) -> dict[str, Any]:
    """Run ``simulate_constant_jerk`` and audit its record against the independent hand reference."""
    from science.independent_validation import audit_constant_jerk_record
    from science.registry import run_registered_computation

    request_id = f"sim-{suffix}"
    payload = {
        "request_id": request_id,
        "x0": config["x0"],
        "v0": config["v0"],
        "a0": config["a0"],
        "jerk": config["jerk"],
        "duration": config["duration"],
        "sample_count": int(config["sample_count"]),
        "absolute_tolerance": request["absolute_tolerance"],
        "relative_tolerance": request["relative_tolerance"],
    }
    result = run_registered_computation("simulate_constant_jerk", payload)
    samples = [sample.model_dump() for sample in getattr(result, "samples", [])]
    stage = "simulation"
    error = None
    observed = None
    if getattr(result, "status", None) != "completed" or getattr(result, "executed", False) is not True:
        error = "simulation_failed"
    else:
        audit = audit_constant_jerk_record(result.model_dump(mode="json"))
        stage = "reference_check"
        if audit["status"] != "matched":
            error = str(audit.get("code") or "reference_mismatch")
        else:
            observed = audit.get("observed_error")
    last = samples[-1] if samples and error is None else None
    return {
        "role": role,
        "request_id": request_id,
        "operation": "simulate_constant_jerk",
        "configuration": dict(config),
        "executed": bool(getattr(result, "executed", False)),
        "status": getattr(result, "status", "failed"),
        "samples": [] if error else samples,
        "final_position": None if last is None else last["position"],
        "final_velocity": None if last is None else last["velocity"],
        "final_acceleration": None if last is None else last["acceleration"],
        "max_absolute_error": 0.0 if observed is None else float(observed),
        "error": error,
        "stage": stage if error else None,
    }


def _run_projectile(role: str, config: dict[str, float], suffix: str, request: dict[str, Any]) -> dict[str, Any]:
    """Run ``simulate_projectile_motion`` and audit its record against the independent hand reference."""
    from science.independent_validation import audit_projectile_record
    from science.registry import run_registered_computation

    request_id = f"sim-{suffix}"
    payload = {
        "request_id": request_id,
        **{name: config[name] for name in ("x0", "y0", "vx0", "vy0", "g", "duration")},
        "sample_count": int(config["sample_count"]),
        "absolute_tolerance": request["absolute_tolerance"],
        "relative_tolerance": request["relative_tolerance"],
    }
    result = run_registered_computation("simulate_projectile_motion", payload)
    samples = [sample.model_dump() for sample in getattr(result, "samples", [])]
    stage = "simulation"
    error = None
    observed = None
    if getattr(result, "status", None) != "completed" or getattr(result, "executed", False) is not True:
        error = "simulation_failed"
    else:
        audit = audit_projectile_record(result.model_dump(mode="json"))
        stage = "reference_check"
        if audit["status"] != "matched":
            error = str(audit.get("code") or "reference_mismatch")
        else:
            observed = audit.get("observed_error")
    last = samples[-1] if samples and error is None else None
    return {
        "role": role,
        "request_id": request_id,
        "operation": "simulate_projectile_motion",
        "configuration": dict(config),
        "executed": bool(getattr(result, "executed", False)),
        "status": getattr(result, "status", "failed"),
        "samples": [] if error else samples,
        "final_x_position": None if last is None else last["x"],
        "final_y_position": None if last is None else last["y"],
        "final_x_velocity": None if last is None else last["vx"],
        "final_y_velocity": None if last is None else last["vy"],
        "max_absolute_error": 0.0 if observed is None else float(observed),
        "error": error,
        "stage": stage if error else None,
    }


def _run_shm(role: str, config: dict[str, float], suffix: str, request: dict[str, Any]) -> dict[str, Any]:
    """Run ``simulate_simple_harmonic_motion`` and audit its record against the independent hand reference."""
    from science.independent_validation import audit_shm_record
    from science.registry import run_registered_computation

    request_id = f"sim-{suffix}"
    payload = {
        "request_id": request_id,
        **{name: config[name] for name in ("x0", "v0", "omega", "duration")},
        "sample_count": int(config["sample_count"]),
        "absolute_tolerance": request["absolute_tolerance"],
        "relative_tolerance": request["relative_tolerance"],
    }
    result = run_registered_computation("simulate_simple_harmonic_motion", payload)
    samples = [sample.model_dump() for sample in getattr(result, "samples", [])]
    stage = "simulation"
    error = None
    observed = None
    if getattr(result, "status", None) != "completed" or getattr(result, "executed", False) is not True:
        error = "simulation_failed"
    else:
        audit = audit_shm_record(result.model_dump(mode="json"))
        stage = "reference_check"
        if audit["status"] != "matched":
            error = str(audit.get("code") or "reference_mismatch")
        else:
            observed = audit.get("observed_error")
    last = samples[-1] if samples and error is None else None
    return {
        "role": role,
        "request_id": request_id,
        "operation": "simulate_simple_harmonic_motion",
        "configuration": dict(config),
        "executed": bool(getattr(result, "executed", False)),
        "status": getattr(result, "status", "failed"),
        "samples": [] if error else samples,
        "final_position": None if last is None else last["position"],
        "final_velocity": None if last is None else last["velocity"],
        "final_acceleration": None if last is None else last["acceleration"],
        "max_absolute_error": 0.0 if observed is None else float(observed),
        "error": error,
        "stage": stage if error else None,
    }


def _run_sorting(role: str, config: dict[str, float], suffix: str, request: dict[str, Any]) -> dict[str, Any]:
    """Run ``count_sorting_comparisons`` and audit its record against the independent recount."""
    from science.independent_validation import audit_sorting_record
    from science.registry import run_registered_computation

    request_id = f"sim-{suffix}"
    payload = {
        "request_id": request_id,
        "input_size": int(config["input_size"]),
        "reversed_prefix": int(config["reversed_prefix"]),
        "run_length": int(config["run_length"]),
        **({"key_repeat": int(config["key_repeat"])} if "key_repeat" in config else {}),
    }
    result = run_registered_computation("count_sorting_comparisons", payload)
    stage = "simulation"
    error = None
    counts = None
    if getattr(result, "status", None) != "completed" or getattr(result, "executed", False) is not True:
        error = "simulation_failed"
    else:
        audit = audit_sorting_record(result.model_dump(mode="json"))
        stage = "reference_check"
        if audit["status"] != "matched":
            error = str(audit.get("code") or "reference_mismatch")
        else:
            counts = result.counts
    return {
        "role": role,
        "request_id": request_id,
        "operation": "count_sorting_comparisons",
        "configuration": dict(config),
        "executed": bool(getattr(result, "executed", False)),
        "status": getattr(result, "status", "failed"),
        "insertion_sort_comparisons": None if counts is None else counts.insertion_sort_comparisons,
        "insertion_sort_shifts": None if counts is None else counts.insertion_sort_shifts,
        "merge_sort_comparisons": None if counts is None else counts.merge_sort_comparisons,
        "max_absolute_error": 0.0,
        "error": error,
        "stage": stage if error else None,
    }


def _run_heap_sort(role: str, config: dict[str, float], suffix: str, request: dict[str, Any]) -> dict[str, Any]:
    """Run ``count_heap_sort_comparisons`` and audit its record against the independent recount."""
    from science.independent_validation import audit_heap_sort_record
    from science.registry import run_registered_computation

    request_id = f"sim-{suffix}"
    payload = {
        "request_id": request_id,
        "input_size": int(config["input_size"]),
        "reversed_prefix": int(config["reversed_prefix"]),
        "run_length": int(config["run_length"]),
        **({"key_repeat": int(config["key_repeat"])} if "key_repeat" in config else {}),
    }
    result = run_registered_computation("count_heap_sort_comparisons", payload)
    stage = "simulation"
    error = None
    counts = None
    if getattr(result, "status", None) != "completed" or getattr(result, "executed", False) is not True:
        error = "simulation_failed"
    else:
        audit = audit_heap_sort_record(result.model_dump(mode="json"))
        stage = "reference_check"
        if audit["status"] != "matched":
            error = str(audit.get("code") or "reference_mismatch")
        else:
            counts = result.counts
    return {
        "role": role,
        "request_id": request_id,
        "operation": "count_heap_sort_comparisons",
        "configuration": dict(config),
        "executed": bool(getattr(result, "executed", False)),
        "status": getattr(result, "status", "failed"),
        "heap_build_comparisons": None if counts is None else counts.heap_build_comparisons,
        "heap_extraction_comparisons": None if counts is None else counts.heap_extraction_comparisons,
        "heap_sort_comparisons": None if counts is None else counts.heap_sort_comparisons,
        "max_absolute_error": 0.0,
        "error": error,
        "stage": stage if error else None,
    }


def _sensitivity(
    candidate: dict[str, float],
    sweep: dict[str, Any],
    request: dict[str, Any],
    run_one: Any = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], tuple[str, str] | None]:
    run_one = run_one or _run
    values = linspace_endpoints(sweep["lower"], sweep["upper"], sweep["samples"])
    runs: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    for index, value in enumerate(values, start=1):
        config = dict(candidate)
        config[sweep["parameter"]] = value
        if not _inside(config, get_template(request["template_id"], request["template_version"])):
            return None, runs, ("input_validation", "invalid_range")
        run = run_one("sensitivity", config, f"c4sens{index:06d}", request)
        runs.append(_public_run(run))
        if run["error"] is not None:
            return None, runs, (run["stage"], run["error"])
        points.append(
            {
                "input": value,
                "input_unit": sweep["unit"],
                "final_position": run["final_position"],
                "final_velocity": run["final_velocity"],
                "position_unit": "m",
                "velocity_unit": "m/s",
            }
        )
    estimates = []
    for output, unit, sensitivity_unit in (
        ("final_position", "m", _sensitivity_unit(sweep["unit"], "m")),
        ("final_velocity", "m/s", _sensitivity_unit(sweep["unit"], "m/s")),
    ):
        first = points[0][output]
        last = points[-1][output]
        change = absolute_difference(last, first)
        estimates.append(
            SensitivityEstimate(
                output=output,
                output_unit=unit,
                input_parameter=sweep["parameter"],
                input_unit=sweep["unit"],
                sensitivity_unit=sensitivity_unit,
                absolute_output_change=change,
                relative_output_change=relative_difference(last, first),
                finite_difference=finite_difference(first, last, values[0], values[-1]),
            ).model_dump(mode="json")
        )
    return {
        "strategy": "linspace_endpoints",
        "varied_parameters": 1,
        "parameter": sweep["parameter"],
        "samples": points,
        "estimates": estimates,
        "global_sensitivity": False,
    }, runs, None


def _uncertainty_report(
    candidate: dict[str, float],
    sweep: dict[str, Any] | None,
    request: dict[str, Any],
    runs: list[dict[str, Any]],
    run_one: Any = None,
) -> dict[str, Any] | tuple[str, str]:
    run_one = run_one or _run
    if sweep is None:
        return {
            "status": "not_assessed",
            "distribution": None,
            "reason": "No input uncertainty was supplied.",
        }
    values = linspace_endpoints(sweep["lower"], sweep["upper"], sweep["samples"])
    points = []
    for index, value in enumerate(values, start=1):
        config = dict(candidate)
        config[sweep["parameter"]] = value
        run = run_one("uncertainty", config, f"c4uncert{index:05d}", request)
        runs.append(_public_run(run))
        if run["error"] is not None:
            return run["stage"], run["error"]
        points.append({"input": value, "final_position": run["final_position"], "final_velocity": run["final_velocity"]})
    return {
        "status": "observed_range",
        "distribution": None,
        "probability": None,
        "confidence_interval": None,
        "global_bounds": False,
        "parameter": sweep["parameter"],
        "lower": sweep["lower"],
        "upper": sweep["upper"],
        "unit": sweep["unit"],
        "strategy": "linspace_endpoints",
        "evaluated_points": points,
        "observed_final_position": _range(points, "final_position"),
        "observed_final_velocity": _range(points, "final_velocity"),
    }


def _named_points(
    candidate: dict[str, float],
    sweep: dict[str, Any],
    request: dict[str, Any],
    role: str,
    suffix: str,
    runs: list[dict[str, Any]],
    path: dict[str, Any],
) -> list[dict[str, Any]] | tuple[str, str]:
    template = get_template(request["template_id"], request["template_version"])
    outputs = path["outputs"]
    points = []
    for index, value in enumerate(linspace_endpoints(sweep["lower"], sweep["upper"], sweep["samples"]), start=1):
        config = {**candidate, sweep["parameter"]: value}
        if not _inside(config, template):
            return "input_validation", "invalid_range"
        if path["envelope"](config):
            return "input_validation", "outside_model_envelope"
        run = path["run"](role, config, suffix.format(index), request)
        runs.append(_public_run(run))
        if run["error"] is not None:
            return run["stage"], run["error"]
        points.append(
            {
                "input": value,
                "input_parameter": sweep["parameter"],
                "input_unit": sweep["unit"],
                **{metric: run[metric] for metric, _ in outputs},
                "output_units": dict(outputs),
            }
        )
    return points


def _named_sensitivity(
    candidate: dict[str, float],
    sweep: dict[str, Any],
    request: dict[str, Any],
    path: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], tuple[str, str] | None]:
    runs: list[dict[str, Any]] = []
    points = _named_points(candidate, sweep, request, "sensitivity", "c4sens{:06d}", runs, path)
    if isinstance(points, tuple):
        return None, runs, points
    first, last = points[0], points[-1]
    estimates = [
        SensitivityEstimate(
            output=metric,
            output_unit=unit,
            input_parameter=sweep["parameter"],
            input_unit=sweep["unit"],
            sensitivity_unit=_sensitivity_unit(sweep["unit"], unit),
            absolute_output_change=absolute_difference(last[metric], first[metric]),
            relative_output_change=relative_difference(last[metric], first[metric]),
            finite_difference=finite_difference(first[metric], last[metric], first["input"], last["input"]),
        ).model_dump(mode="json")
        for metric, unit in path["outputs"]
    ]
    return {
        "strategy": "linspace_endpoints",
        "varied_parameters": 1,
        "parameter": sweep["parameter"],
        "input_unit": sweep["unit"],
        "held_fixed": sorted(name for name in candidate if name != sweep["parameter"]),
        "samples": points,
        "estimates": estimates,
        "global_sensitivity": False,
        **path["sweep_claims"],
    }, runs, None


def _named_uncertainty(
    candidate: dict[str, float],
    sweep: dict[str, Any] | None,
    request: dict[str, Any],
    runs: list[dict[str, Any]],
    path: dict[str, Any],
) -> dict[str, Any] | tuple[str, str]:
    if sweep is None:
        return _uncertainty_report(candidate, None, request, runs)
    points = _named_points(candidate, sweep, request, "uncertainty", "c4uncert{:05d}", runs, path)
    if isinstance(points, tuple):
        return points
    return {
        "status": "observed_range",
        "distribution": None,
        "probability": None,
        "confidence_interval": None,
        "global_bounds": False,
        "parameter": sweep["parameter"],
        "lower": sweep["lower"],
        "upper": sweep["upper"],
        "unit": sweep["unit"],
        "held_fixed": sorted(name for name in candidate if name != sweep["parameter"]),
        "strategy": "linspace_endpoints",
        "evaluated_points": points,
        "observed": {metric: {**_range(points, metric), "unit": unit} for metric, unit in path["outputs"]},
        **path["interval_claims"],
    }


def _projectile_sensitivity(
    candidate: dict[str, float],
    sweep: dict[str, Any],
    request: dict[str, Any],
    run_one: Any = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], tuple[str, str] | None]:
    """One-at-a-time sweep of vx0 or vy0 with every other setting fixed at the candidate."""
    return _named_sensitivity(candidate, sweep, request, _NAMED_SWEEPS["simulate_projectile_motion"])


def _projectile_uncertainty(
    candidate: dict[str, float],
    sweep: dict[str, Any] | None,
    request: dict[str, Any],
    runs: list[dict[str, Any]],
    run_one: Any = None,
) -> dict[str, Any] | tuple[str, str]:
    """Observed outputs over a declared vx0 or vy0 interval. No distribution is assumed."""
    return _named_uncertainty(candidate, sweep, request, runs, _NAMED_SWEEPS["simulate_projectile_motion"])


def _sorting_sensitivity(
    candidate: dict[str, float],
    sweep: dict[str, Any],
    request: dict[str, Any],
    run_one: Any = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], tuple[str, str] | None]:
    """One-at-a-time sweep of input size or reversed prefix with the other setting fixed at the candidate."""
    return _named_sensitivity(candidate, sweep, request, _NAMED_SWEEPS["count_sorting_comparisons"])


def _sorting_uncertainty(
    candidate: dict[str, float],
    sweep: dict[str, Any] | None,
    request: dict[str, Any],
    runs: list[dict[str, Any]],
    run_one: Any = None,
) -> dict[str, Any] | tuple[str, str]:
    """Observed counts over a declared integer interval. No distribution is assumed."""
    return _named_uncertainty(candidate, sweep, request, runs, _NAMED_SWEEPS["count_sorting_comparisons"])


def _heap_sensitivity(
    candidate: dict[str, float],
    sweep: dict[str, Any],
    request: dict[str, Any],
    run_one: Any = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], tuple[str, str] | None]:
    return _named_sensitivity(candidate, sweep, request, _NAMED_SWEEPS["count_heap_sort_comparisons"])


def _heap_uncertainty(
    candidate: dict[str, float],
    sweep: dict[str, Any] | None,
    request: dict[str, Any],
    runs: list[dict[str, Any]],
    run_one: Any = None,
) -> dict[str, Any] | tuple[str, str]:
    return _named_uncertainty(candidate, sweep, request, runs, _NAMED_SWEEPS["count_heap_sort_comparisons"])


def _comparisons(baseline: dict[str, Any], candidate: dict[str, Any], metrics: list[str]) -> list[MetricComparison]:
    units = {
        "final_position": "m",
        "final_velocity": "m/s",
        "final_acceleration": "m/s^2",
        "final_x_position": "m",
        "final_y_position": "m",
        "final_x_velocity": "m/s",
        "final_y_velocity": "m/s",
        **dict(_SORTING_OUTPUTS),
        **dict(_HEAP_OUTPUTS),
    }
    rows = []
    for metric in metrics:
        base = baseline[metric]
        cand = candidate[metric]
        if not math.isfinite(base) or not math.isfinite(cand):
            raise ValueError("non_finite")
        rows.append(
            MetricComparison(
                metric=metric,
                unit=units[metric],
                baseline_value=base,
                candidate_value=cand,
                absolute_difference=absolute_difference(cand, base),
                relative_difference=relative_difference(cand, base),
            )
        )
    return rows


def _configuration(settings: list[dict[str, Any]], template: dict[str, Any]) -> dict[str, float]:
    parameters = {item["name"]: item for item in template["parameters"]}
    parsed: dict[str, float] = {}
    for item in settings:
        setting = NamedSetting.model_validate(item)
        parameter = parameters.get(setting.name)
        if parameter is None:
            raise ValueError("invalid_range")
        if setting.unit != parameter["unit"]:
            raise ValueError("invalid_unit")
        if parameter["integer"] and not float(setting.value).is_integer():
            raise ValueError("invalid_range")
        if setting.value < parameter["minimum"] or setting.value > parameter["maximum"]:
            raise ValueError("invalid_range")
        parsed[setting.name] = float(setting.value)
    if set(parsed) != set(parameters):
        raise ValueError("invalid_range")
    if "duration" in parsed and parsed["duration"] == 0 and parsed["sample_count"] != 1:
        raise ValueError("invalid_range")
    return parsed


def _check_sweep(sweep: dict[str, Any], template: dict[str, Any], kind: str) -> None:
    parameter = next((item for item in template["parameters"] if item["name"] == sweep["parameter"]), None)
    if parameter is None:
        raise ValueError("invalid_range")
    if sweep["unit"] != parameter["unit"]:
        raise ValueError("invalid_unit")
    limit = MAX_SENSITIVITY_SAMPLES if kind == "sensitivity" else MAX_UNCERTAINTY_SAMPLES
    if sweep["samples"] < 2 or sweep["samples"] > limit:
        raise ValueError("limit_exceeded")
    if sweep["lower"] > sweep["upper"]:
        raise ValueError("invalid_range")
    if sweep["lower"] < parameter["minimum"] or sweep["upper"] > parameter["maximum"]:
        raise ValueError("invalid_range")
    if sweep["lower"] == sweep["upper"]:
        raise ValueError("invalid_range")
    if parameter["integer"] and not all(
        value.is_integer() for value in linspace_endpoints(sweep["lower"], sweep["upper"], sweep["samples"])
    ):
        raise ValueError("invalid_range")


def _inside(config: dict[str, float], template: dict[str, Any] | None) -> bool:
    if template is None:
        return False
    parameters = {item["name"]: item for item in template["parameters"]}
    return all(parameter["minimum"] <= config[name] <= parameter["maximum"] for name, parameter in parameters.items())


def _same_controls(baseline: dict[str, float], candidate: dict[str, float], varied: frozenset[str]) -> bool:
    return set(baseline) == set(candidate) and all(baseline[name] == candidate[name] for name in baseline if name not in varied)


def _planned_configs(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *sweeps: dict[str, Any] | None,
) -> list[dict[str, float]]:
    configs = [baseline, candidate]
    for sweep in sweeps:
        if sweep is None:
            continue
        for value in linspace_endpoints(sweep["lower"], sweep["upper"], sweep["samples"]):
            configs.append({**candidate, sweep["parameter"]: value})
    return configs


def _jerk_outside_envelope(config: dict[str, float]) -> bool:
    return peak_speed(config["v0"], config["a0"], config["jerk"], config["duration"]) >= MAX_NEWTONIAN_SPEED


def _projectile_outside_envelope(config: dict[str, float]) -> bool:
    if config["g"] <= 0:
        return True
    return projectile_peak_speed(config["vx0"], config["vy0"], config["g"], config["duration"]) >= MAX_NEWTONIAN_SPEED


def _shm_outside_envelope(config: dict[str, float]) -> bool:
    return harmonic_envelope_problem(config["x0"], config["v0"], config["omega"], config["duration"]) is not None


def _sorting_outside_envelope(config: dict[str, float]) -> bool:
    return config["reversed_prefix"] > config["input_size"]


def _units_ok(template: dict[str, Any]) -> bool:
    try:
        return all(
            unit_matches(item["unit"], parse_dimension(item["dimension"]))
            for item in [*template["parameters"], *template["expected_outputs"]]
        )
    except Exception:
        return False


def _setting_map(items: list[Any]) -> dict[str, tuple[float, str]]:
    return {item.name: (float(item.value), item.unit) for item in items}


def _value_map(config: dict[str, float]) -> dict[str, tuple[float, str]]:
    return {name: (value, _UNITS[name]) for name, value in config.items()}


def _parse_request(raw: dict[str, Any]) -> dict[str, Any]:
    evaluation_id = raw.get("evaluation_id")
    if not isinstance(evaluation_id, str) or _EVAL_ID.fullmatch(evaluation_id) is None:
        raise ValueError("malformed")
    for key in ("specification_id", "specification_fingerprint", "template_id", "template_version", "simulator_version"):
        if not isinstance(raw.get(key), str) or not raw[key].strip():
            raise ValueError("malformed")
    if raw.get("schema_version", EVALUATION_SCHEMA_VERSION) != EVALUATION_SCHEMA_VERSION:
        raise ValueError("malformed")
    metrics = raw.get("metrics")
    if not isinstance(metrics, list) or not metrics or any(
        metric not in _METRICS | _PROJECTILE_METRICS | _SORTING_METRICS | _HEAP_METRICS for metric in metrics
    ):
        raise ValueError("invalid_metric")
    absolute = _tolerance(raw.get("absolute_tolerance", 1e-8))
    relative = _tolerance(raw.get("relative_tolerance", 1e-8))
    if absolute < 0 or relative < 0 or absolute > 1e-6 or relative > 1e-6:
        raise ValueError("limit_exceeded")
    baseline = raw.get("baseline")
    candidate = raw.get("candidate")
    if not isinstance(baseline, list) or not isinstance(candidate, list):
        raise ValueError("malformed")
    sensitivity = _optional_sweep(raw.get("sensitivity"))
    uncertainty = _optional_sweep(raw.get("uncertainty"))
    if sensitivity is not None and uncertainty is not None and sensitivity["parameter"] != uncertainty["parameter"]:
        if 2 > MAX_VARIED_PARAMETERS:
            raise ValueError("limit_exceeded")
    varied = {item["parameter"] for item in (sensitivity, uncertainty) if item is not None}
    if len(varied) > MAX_VARIED_PARAMETERS:
        raise ValueError("limit_exceeded")
    return {
        "evaluation_id": evaluation_id,
        "specification_id": raw["specification_id"],
        "specification_fingerprint": raw["specification_fingerprint"],
        "template_id": raw["template_id"],
        "template_version": raw["template_version"],
        "simulator_version": raw["simulator_version"],
        "metrics": list(metrics),
        "absolute_tolerance": absolute,
        "relative_tolerance": relative,
        "baseline": baseline,
        "candidate": candidate,
        "sensitivity": sensitivity,
        "uncertainty": uncertainty,
    }


def _optional_sweep(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("malformed")
    if "distribution" in value or "probability" in value:
        raise ValueError("unsupported")
    parsed = ParameterSweep.model_validate(value)
    return parsed.model_dump()


_REQUEST_FIELDS = {
    "evaluation_id",
    "schema_version",
    "specification_id",
    "specification_fingerprint",
    "template_id",
    "template_version",
    "simulator_version",
    "baseline",
    "candidate",
    "metrics",
    "absolute_tolerance",
    "relative_tolerance",
    "sensitivity",
    "uncertainty",
    "assumptions",
}


def evaluation_request_fingerprint(record: object) -> str | None:
    """Fingerprint of the validated request recorded on an evaluation, or None if none is recorded."""
    request = record.get("request") if isinstance(record, dict) else None
    return _sha256(request) if isinstance(request, dict) else None


def _request_body(request: dict[str, Any], specification_fingerprint: str) -> dict[str, Any]:
    """The validated request exactly as fingerprinted. Free-text assumptions are not part of it."""
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "specification_fingerprint": specification_fingerprint,
        "template_id": request["template_id"],
        "template_version": request["template_version"],
        "simulator_version": request["simulator_version"],
        "baseline": _canonical_settings(request["baseline"]),
        "candidate": _canonical_settings(request["candidate"]),
        "metrics": sorted(request["metrics"]),
        "absolute_tolerance": request["absolute_tolerance"],
        "relative_tolerance": request["relative_tolerance"],
        "sampling_strategy": "linspace_endpoints",
        "sensitivity": request["sensitivity"],
        "uncertainty": request["uncertainty"],
    }


def _canonical_settings(settings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in settings:
        parsed = NamedSetting.model_validate(item)
        rows.append({"name": parsed.name, "value": parsed.value, "unit": parsed.unit})
    return sorted(rows, key=lambda item: item["name"])


def _public_run(run: dict[str, Any]) -> dict[str, Any]:
    if "operation" in run:
        return {key: value for key, value in run.items() if key != "stage"}
    return {
        "role": run["role"],
        "request_id": run["request_id"],
        "configuration": run["configuration"],
        "executed": run["executed"],
        "status": run["status"],
        "samples": run["samples"],
        "final_position": run["final_position"],
        "final_velocity": run["final_velocity"],
        "max_absolute_error": run["max_absolute_error"],
        "error": run["error"],
    }


def _failed(
    evaluation_id: str,
    specification: ExperimentSpecification,
    request_body: dict[str, Any],
    stage: str,
    code: str,
    runs: list[dict[str, Any]],
    assumptions: list[str],
) -> EvaluationResult:
    return EvaluationResult(
        result_id=_result_id(evaluation_id),
        evaluation_id=evaluation_id,
        specification_id=specification.specification_id,
        specification_fingerprint=specification.reproducibility.fingerprint,
        request_fingerprint=_sha256(request_body),
        request=request_body,
        executed=True,
        status="failed",
        failure_stage=stage,  # type: ignore[arg-type]
        runs=runs,
        errors=[{"code": code, "message": _MESSAGES.get(code, _MESSAGES["simulation_failed"])}],
        warnings=list(_WARNINGS),
        assumptions=list(assumptions),
        checks=["schema", "fingerprint", "simulation"],
        provenance=_provenance(get_template(specification.template_id, specification.template_version) or {}),
    )


def _rejected(evaluation_id: str, code: str, specification_id: str | None) -> EvaluationResult:
    return EvaluationResult(
        result_id=_result_id(evaluation_id),
        evaluation_id=evaluation_id,
        specification_id=specification_id,
        executed=False,
        status="rejected",
        failure_stage="input_validation",
        errors=[{"code": code, "message": _MESSAGES.get(code, _MESSAGES["malformed"])}],
        checks=["schema"],
        provenance=_provenance({}),
    )


def _provenance(template: dict[str, Any]) -> dict[str, Any]:
    contract = CONTRACTS_BY_OPERATION.get(template.get("operation"))
    extra = {"physical_validity": "not_assessed"} if contract and contract.evaluation_reports_physical_validity else {}
    return {
        **extra,
        "engine": contract.evaluation_engine if contract else "c4/constant-acceleration",
        "template_id": template.get("template_id", "constant_acceleration"),
        "template_version": template.get("template_version", "1"),
        "simulator_version": template.get("operation_version", "c2.1"),
        "sampling_strategy": "linspace_endpoints",
        "relative_difference": _RELATIVE_RULE,
        "spends_experiment_budget": False,
        "general_experiment": False,
        "hypothesis_confirmation": False,
    }


def _range(points: list[dict[str, Any]], key: str) -> dict[str, float]:
    values = [point[key] for point in points]
    return {"minimum": min(values), "maximum": max(values), "kind": "observed_on_evaluated_points"}


def _sensitivity_unit(input_unit: str, output_unit: str) -> str:
    return f"{output_unit}/({input_unit})"


def _tolerance(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("malformed")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non_finite")
    return number


def _result_id(evaluation_id: str) -> str:
    suffix = evaluation_id.removeprefix("eval-")
    if _EVAL_ID.fullmatch(evaluation_id) is None:
        suffix = "rejected"
    return f"evalres-{suffix}"


def _safe_eval_id(raw: object) -> str:
    if isinstance(raw, dict):
        value = raw.get("evaluation_id")
        if isinstance(value, str) and _EVAL_ID.fullmatch(value):
            return value
    return "eval-rejected"


def _sha256(payload: object) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _code_from(text: str) -> str:
    for code in _MESSAGES:
        if code in text:
            return code
    return "malformed"


_PATHS: dict[str, dict[str, Any]] = {
    "simulate_constant_acceleration": {
        "varied": frozenset({"acceleration"}),
        "metrics": frozenset({"final_position", "final_velocity"}),
        "run": _run,
        "envelope": None,
        "effects": _EFFECTS,
        "sweep_parameters": None,
        "sensitivity": _sensitivity,
        "uncertainty": _uncertainty_report,
    },
    "simulate_constant_jerk": {
        "varied": frozenset({"jerk"}),
        "metrics": _METRICS,
        "run": _run_jerk,
        "envelope": _jerk_outside_envelope,
        "effects": _JERK_EFFECTS,
        "sweep_parameters": None,
        "sensitivity": _sensitivity,
        "uncertainty": _uncertainty_report,
    },
    # Launch velocity is compared and swept with position, gravity, and sampling held fixed.
    "simulate_projectile_motion": {
        "varied": frozenset({"vx0", "vy0"}),
        "metrics": _PROJECTILE_METRICS,
        "run": _run_projectile,
        "envelope": _projectile_outside_envelope,
        "effects": _PROJECTILE_EFFECTS,
        "sweep_parameters": frozenset({"vx0", "vy0"}),
        "sensitivity": _projectile_sensitivity,
        "uncertainty": _projectile_uncertainty,
    },
    # Initial state or angular frequency is compared and swept with duration and sampling held fixed.
    "simulate_simple_harmonic_motion": {
        "varied": frozenset({"x0", "v0", "omega"}),
        "metrics": _METRICS,
        "run": _run_shm,
        "envelope": _shm_outside_envelope,
        "effects": _SHM_EFFECTS,
        "sweep_parameters": frozenset({"x0", "v0", "omega"}),
        "sensitivity": _sensitivity,
        "uncertainty": _uncertainty_report,
    },
    # Same input size throughout: a reversed prefix is compared with the sorted input, a run length with
    # one reversed run over the same prefix, and a key repeat with distinct keys over the same arrangement.
    # Any setting may be swept over integer points.
    "count_sorting_comparisons": {
        "varied": frozenset({"reversed_prefix", "run_length", "key_repeat"}),
        "metrics": _SORTING_METRICS,
        "run": _run_sorting,
        "envelope": _sorting_outside_envelope,
        "effects": _SORTING_EFFECTS,
        "sweep_parameters": frozenset({"input_size", "reversed_prefix", "run_length", "key_repeat"}),
        "sensitivity": _sorting_sensitivity,
        "uncertainty": _sorting_uncertainty,
    },
    # Same comparison rules as the sorting operation, on the same inputs.
    "count_heap_sort_comparisons": {
        "varied": frozenset({"reversed_prefix", "run_length", "key_repeat"}),
        "metrics": _HEAP_METRICS,
        "run": _run_heap_sort,
        "envelope": _sorting_outside_envelope,
        "effects": _HEAP_EFFECTS,
        "sweep_parameters": frozenset({"input_size", "reversed_prefix", "run_length", "key_repeat"}),
        "sensitivity": _heap_sensitivity,
        "uncertainty": _heap_uncertainty,
    },
}
# Operations whose sweep points carry named outputs with units, and the non-claims their reports state.
_NAMED_SWEEPS: dict[str, dict[str, Any]] = {
    "simulate_projectile_motion": {
        "outputs": _PROJECTILE_OUTPUTS,
        "run": _run_projectile,
        "envelope": _projectile_outside_envelope,
        "sweep_claims": _SWEEP_CLAIMS,
        "interval_claims": _INTERVAL_CLAIMS,
    },
    "count_sorting_comparisons": {
        "outputs": _SORTING_OUTPUTS,
        "run": _run_sorting,
        "envelope": _sorting_outside_envelope,
        "sweep_claims": _COUNT_SWEEP_CLAIMS,
        "interval_claims": _COUNT_INTERVAL_CLAIMS,
    },
    "count_heap_sort_comparisons": {
        "outputs": _HEAP_OUTPUTS,
        "run": _run_heap_sort,
        "envelope": _sorting_outside_envelope,
        "sweep_claims": _COUNT_SWEEP_CLAIMS,
        "interval_claims": _COUNT_INTERVAL_CLAIMS,
    },
}


def _contains_secret(payload: object) -> bool:
    if isinstance(payload, dict):
        return any(_contains_secret(key) or _contains_secret(value) for key, value in payload.items())
    if isinstance(payload, list):
        return any(_contains_secret(item) for item in payload)
    if isinstance(payload, str):
        lowered = payload.lower()
        return any(marker in lowered for marker in _SECRET_MARKERS)
    return False
