"""Independent checks for the C1–C4 constant-acceleration path, D1.2 constant-jerk, and D1.3 projectile results.

Expected fixture values come from ``reference_fixtures``. Metric arithmetic,
sample grids, and fingerprints are recomputed here. This module does not
repair records, and a passing report is a software check. It does not
establish physical validity, statistical significance, or a hypothesis.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from typing import Any

from agents.research_checkpoint import EXPERIMENT_UNAVAILABLE, experiment_approval, lifecycle_for
from agents.research_refinement import RefinementPolicy
from agents.research_schemas import Hypothesis, HypothesisVariables
from agents.research_task_planner import partial_task_plan
from science.evaluation import EVALUATION_SCHEMA_VERSION
from science.experiment_specification import (
    SPEC_SCHEMA_VERSION,
    ExperimentSpecification,
    generate_experiment_specification,
    validate_supplied_specification,
)
from science.experiment_templates import TEMPLATE_SCHEMA_VERSION, get_template
from science.operation_contract import OPERATION_CONTRACTS
from science.reference_fixtures import REFERENCE_FIXTURES, VALIDATION_SUITE_VERSION
from science.registry import run_registered_computation
from science.schemas import SCHEMA_VERSION

MAX_SIMULATOR_INVOCATIONS = 8
MAX_SWEEP_SAMPLES = 5
_TIME_TOLERANCE = 0.0
_METRIC_TOLERANCE = 1e-8
_QUESTION = "How does constant acceleration change position and velocity?"
_REFERENCE = "lora_2021_chunk_001"


def hand_state(x0: float, v0: float, acceleration: float, time: float) -> tuple[float, float]:
    """Position and velocity from the kinematic equations, written for this checker.

    The arithmetic is local to the validation layer.
    """
    position = x0 + (v0 * time) + ((acceleration * (time * time)) / 2.0)
    velocity = v0 + (acceleration * time)
    return position, velocity


def hand_times(duration: float, sample_count: int) -> list[float]:
    """Sample times, including both endpoints when more than one sample is requested."""
    if sample_count == 1 or duration == 0.0:
        return [0.0]
    span = sample_count - 1
    times = [(duration * index) / span for index in range(sample_count)]
    times[0] = 0.0
    times[-1] = float(duration)
    return times


def recomputed_absolute(candidate: float, baseline: float) -> float:
    """Absolute difference, computed without the evaluator's metric function."""
    delta = candidate - baseline
    if delta < 0.0:
        return -delta
    return delta


def recomputed_relative(candidate: float, baseline: float) -> float:
    """Relative difference with denominator ``max(abs(baseline), 1)``."""
    delta = recomputed_absolute(candidate, baseline)
    scale = baseline
    if scale < 0.0:
        scale = -scale
    if scale < 1.0:
        scale = 1.0
    return delta / scale


def recomputed_slope(first_output: float, last_output: float, first_input: float, last_input: float) -> float:
    """Endpoint slope ``(output_last - output_first) / (input_last - input_first)``."""
    span = last_input - first_input
    if span == 0.0:
        raise ValueError("invalid_range")
    return (last_output - first_output) / span


def acceleration_slopes(duration: float) -> dict[str, float]:
    """Analytical derivatives of position and velocity with respect to acceleration.

    For fixed initial conditions, position changes by ``(1/2)*t*t`` per unit
    acceleration and velocity changes by ``t``.
    """
    return {
        "final_position": (duration * duration) / 2.0,
        "final_velocity": duration,
    }


def canonical_fingerprint(payload: object) -> str:
    """SHA-256 of canonical JSON. Key order in the object does not change the hash."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def audit_motion_samples(samples: list[dict[str, Any]], fixture: dict[str, object]) -> dict[str, Any]:
    """Compare recorded samples with one hand-derived fixture. The input list is not changed."""
    expected = list(fixture["samples"])  # type: ignore[arg-type]
    tolerance = float(fixture["absolute_tolerance"])  # type: ignore[arg-type]
    if len(samples) != len(expected):
        return _decision("rejected", "sample_grid", observed_error=None)
    worst = 0.0
    for sample, reference in zip(samples, expected):
        for key in ("time", "position", "velocity"):
            observed = sample.get(key)
            if not isinstance(observed, (int, float)) or isinstance(observed, bool) or not math.isfinite(float(observed)):
                return _decision("rejected", "non_finite", observed_error=None)
            error = recomputed_absolute(float(observed), float(reference[key]))
            worst = error if error > worst else worst
            if error > tolerance:
                return _decision("rejected", "reference_mismatch", observed_error=worst)
    return _decision("matched", None, observed_error=worst)


def check_reference_fixtures() -> list[dict[str, Any]]:
    """Run every fixture through the registered simulator and the closed-form module.

    Both outputs are compared with the literal fixture. Agreement between the
    simulator and its closed-form checker is not enough.
    """
    from science.analytical_motion import closed_form_state

    reports = []
    for fixture in REFERENCE_FIXTURES:
        inputs = fixture["inputs"]
        assert isinstance(inputs, dict)
        payload = {
            "request_id": f"sim-{fixture['fixture_id']}",
            "x0": inputs["x0"],
            "v0": inputs["v0"],
            "acceleration": inputs["acceleration"],
            "duration": inputs["duration"],
            "sample_count": inputs["sample_count"],
        }
        result = run_registered_computation("simulate_constant_acceleration", payload)
        samples = [
            {"time": sample.time, "position": sample.position, "velocity": sample.velocity}
            for sample in result.samples
        ]
        simulated = audit_motion_samples(samples, fixture)
        reference_samples = []
        reference_error = 0.0
        for sample in fixture["samples"]:  # type: ignore[union-attr]
            assert isinstance(sample, dict)
            position, velocity = closed_form_state(
                float(inputs["x0"]),
                float(inputs["v0"]),
                float(inputs["acceleration"]),
                float(sample["time"]),
            )
            reference_samples.append({"time": sample["time"], "position": position, "velocity": velocity})
            reference_error = max(
                reference_error,
                recomputed_absolute(position, float(sample["position"])),
                recomputed_absolute(velocity, float(sample["velocity"])),
            )
        reference_audit = audit_motion_samples(reference_samples, fixture)
        oracle_samples = []
        for sample in fixture["samples"]:  # type: ignore[union-attr]
            assert isinstance(sample, dict)
            position, velocity = hand_state(
                float(inputs["x0"]),
                float(inputs["v0"]),
                float(inputs["acceleration"]),
                float(sample["time"]),
            )
            oracle_samples.append({"time": sample["time"], "position": position, "velocity": velocity})
        oracle_audit = audit_motion_samples(oracle_samples, fixture)
        status = "matched"
        code = None
        if result.status != "completed" or result.executed is not True:
            status = "failed"
            code = result.errors[0]["code"] if result.errors else "simulation_failed"
        elif simulated["status"] != "matched":
            status = simulated["status"]
            code = simulated["code"]
        elif reference_audit["status"] != "matched":
            status = "rejected"
            code = "reference_mismatch"
        elif oracle_audit["status"] != "matched":
            status = "rejected"
            code = "fixture_oracle_mismatch"
        reports.append(
            {
                "fixture_id": fixture["fixture_id"],
                "reason": fixture["reason"],
                "derivation": fixture["derivation"],
                "equation": fixture["equation"],
                "inputs": dict(inputs),
                "reference_samples": list(fixture["samples"]),  # type: ignore[arg-type]
                "absolute_tolerance": fixture["absolute_tolerance"],
                "relative_tolerance": fixture["relative_tolerance"],
                "simulator_error": simulated["observed_error"],
                "closed_form_error": reference_error,
                "status": status,
                "code": code,
                "simulator_status": result.status,
            }
        )
    return reports


def audit_simulation_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one simulation record. The record is not modified."""
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    if not isinstance(record.get("provenance"), dict):
        return _decision("rejected", "missing_provenance")
    provenance = record["provenance"]
    for key in ("engine", "simulator", "simulator_version"):
        if key not in provenance:
            return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != 1:
        return _decision("rejected", "incompatible_schema")
    if provenance.get("simulator") != "constant_acceleration" or provenance.get("simulator_version") != "c2.1":
        return _decision("rejected", "unsupported")
    samples = record.get("samples")
    if samples is None:
        samples = []
    if not isinstance(samples, list):
        return _decision("rejected", "malformed")
    if record.get("executed") is False and samples:
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        code = "simulation_failed"
        errors = record.get("errors")
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("failed", code)
    comparison = record.get("comparison")
    if not isinstance(comparison, dict) or comparison.get("within_tolerance") is not True:
        return _decision("rejected", "reference_mismatch")
    grid = _sample_structure(samples)
    if grid is not None:
        return grid
    inputs = _simulation_inputs(record.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    duration = inputs["duration"]
    for sample in samples:
        observed_time = float(sample["time"])
        if observed_time < 0.0 or observed_time > duration:
            return _decision("rejected", "out_of_range")
    expected = hand_times(duration, int(inputs["sample_count"]))
    if len(samples) < len(expected):
        return _decision("rejected", "missing_sample")
    if len(samples) != len(expected):
        return _decision("rejected", "sample_grid")
    worst = 0.0
    seen: list[float] = []
    for sample, time in zip(samples, expected):
        observed_time = float(sample["time"])
        if recomputed_absolute(observed_time, time) > _TIME_TOLERANCE:
            return _decision("rejected", "sample_grid")
        if observed_time in seen:
            return _decision("rejected", "duplicated_sample")
        seen.append(observed_time)
        position, velocity = hand_state(inputs["x0"], inputs["v0"], inputs["acceleration"], time)
        position_error = recomputed_absolute(float(sample["position"]), position)
        velocity_error = recomputed_absolute(float(sample["velocity"]), velocity)
        worst = max(worst, position_error, velocity_error)
        limit = float(comparison.get("absolute_tolerance", 0.0)) + float(
            comparison.get("relative_tolerance", 0.0)
        ) * max(recomputed_absolute(position, 0.0), recomputed_absolute(velocity, 0.0))
        if position_error > limit or velocity_error > limit:
            return _decision("rejected", "reference_mismatch", observed_error=worst)
    reported = comparison.get("max_absolute_error")
    if not isinstance(reported, (int, float)) or isinstance(reported, bool) or not math.isfinite(float(reported)):
        return _decision("rejected", "missing_metric")
    if recomputed_absolute(float(reported), worst) > _METRIC_TOLERANCE:
        return _decision("rejected", "inconsistent_metric", observed_error=worst)
    return _decision("matched", None, observed_error=worst)


_JERK_PROVENANCE = {
    "engine": "d1.2/constant-jerk",
    "simulator": "constant_jerk",
    "simulator_version": "d1.2",
    "method": "closed_form_constant_jerk",
    "position_formula": "x0 + v0*t + (1/2)*a0*t^2 + (1/6)*j*t^3",
    "velocity_formula": "v0 + a0*t + (1/2)*j*t^2",
    "acceleration_formula": "a0 + j*t",
    "numerical_integration": False,
    "general_experiment": False,
    "spends_experiment_budget": False,
    "agent_tool": False,
}
_JERK_ASSUMPTIONS = (
    "Jerk is constant, so acceleration changes linearly with time.",
    "Motion is one-dimensional.",
    "Drag, other velocity-dependent forces, and relativity are outside this model.",
    "Peak speed over the interval stays below 0.01c.",
)
_JERK_INPUT_UNITS = {"x0": "m", "v0": "m/s", "a0": "m/s^2", "jerk": "m/s^3", "duration": "s"}
_JERK_SAMPLE_UNITS = {"time_unit": "s", "position_unit": "m", "velocity_unit": "m/s", "acceleration_unit": "m/s^2"}
_JERK_QUANTITIES = ("time", "position", "velocity", "acceleration")


def hand_jerk_state(x0: float, v0: float, a0: float, jerk: float, time: float) -> tuple[float, float, float]:
    """Constant-jerk state in nested (Horner) form, written for this checker."""
    position = x0 + time * (v0 + time * ((a0 / 2.0) + time * (jerk / 6.0)))
    velocity = v0 + time * (a0 + time * (jerk / 2.0))
    acceleration = a0 + (jerk * time)
    return position, velocity, acceleration


def _jerk_limit(x0: float, v0: float, a0: float, jerk: float, time: float) -> tuple[float, float, float]:
    """Allowed difference per quantity: 1e-9 plus 1e-12 times the summed term magnitudes.

    The bound scales with the terms rather than the result, so cancellation near
    zero (a stop) is allowed only a few units in the last place of those terms.
    """
    t = abs(time)
    position_terms = abs(x0) + abs(v0) * t + abs(a0) * t * t / 2.0 + abs(jerk) * t * t * t / 6.0
    velocity_terms = abs(v0) + abs(a0) * t + abs(jerk) * t * t / 2.0
    acceleration_terms = abs(a0) + abs(jerk) * t
    return tuple(1e-9 + 1e-12 * terms for terms in (position_terms, velocity_terms, acceleration_terms))


def audit_constant_jerk_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one constant-jerk result without calling the operation. The record is not modified."""
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or any(key not in provenance for key in ("engine", "simulator", "simulator_version")):
        return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != 1:
        return _decision("rejected", "incompatible_schema")
    if provenance.get("simulator") != "constant_jerk" or provenance.get("simulator_version") != "d1.2":
        return _decision("rejected", "unsupported")
    if any(provenance.get(key) != value for key, value in _JERK_PROVENANCE.items()):
        return _decision("rejected", "inconsistent_metadata")
    if record.get("model") != "constant_jerk" or record.get("numerical_integration") is not False or "evaluation" in record:
        return _decision("rejected", "inconsistent_metadata")
    overstated = _overstated(record)
    if overstated is not None:
        return overstated
    if record.get("physical_validity") != "not_assessed":
        return _decision("rejected", "overstated")
    samples = record.get("samples")
    if samples is None:
        samples = []
    if not isinstance(samples, list):
        return _decision("rejected", "malformed")
    if record.get("executed") is False and samples:
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        errors = record.get("errors")
        code = "simulation_failed"
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("failed", code)
    if record.get("executed") is not True or not samples:
        return _decision("rejected", "malformed")
    consistency = record.get("consistency")
    if not isinstance(consistency, dict) or consistency.get("within_tolerance") is not True:
        return _decision("rejected", "reference_mismatch")
    assumptions = record.get("assumptions")
    if not isinstance(assumptions, list) or tuple(assumptions[: len(_JERK_ASSUMPTIONS)]) != _JERK_ASSUMPTIONS:
        return _decision("rejected", "inconsistent_metadata")
    inputs = _jerk_inputs(record.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    for sample in samples:
        problem = _jerk_sample_problem(sample)
        if problem is not None:
            return _decision("rejected", problem)
    times = [float(sample["time"]) for sample in samples]
    if len(times) != len(set(times)):
        return _decision("rejected", "duplicated_sample")
    if times != sorted(times):
        return _decision("rejected", "reordered_sample")
    expected = hand_times(inputs["duration"], int(inputs["sample_count"]))
    if len(samples) < len(expected):
        return _decision("rejected", "missing_sample")
    if len(samples) != len(expected) or any(observed != wanted for observed, wanted in zip(times, expected)):
        return _decision("rejected", "sample_grid")
    worst = 0.0
    args = (inputs["x0"], inputs["v0"], inputs["a0"], inputs["jerk"])
    for sample, time in zip(samples, expected):
        reference = hand_jerk_state(*args, time)
        limits = _jerk_limit(*args, time)
        observed = (float(sample["position"]), float(sample["velocity"]), float(sample["acceleration"]))
        for value, wanted, limit in zip(observed, reference, limits):
            error = recomputed_absolute(value, wanted)
            worst = max(worst, error)
            if error > limit:
                return _decision("rejected", "reference_mismatch", observed_error=worst)
    return _decision("matched", None, observed_error=worst)


def _jerk_inputs(raw: object) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    parsed: dict[str, float] = {}
    for name, unit in _JERK_INPUT_UNITS.items():
        item = raw.get(name)
        if not isinstance(item, dict) or item.get("unit") != unit:
            return None
        value = item.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return None
        parsed[name] = float(value)
    count = raw.get("sample_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return None
    parsed["sample_count"] = float(count)
    return parsed


def _jerk_sample_problem(sample: object) -> str | None:
    if not isinstance(sample, dict):
        return "malformed"
    if any(key not in sample for key in _JERK_QUANTITIES):
        return "missing_quantity"
    for key in _JERK_QUANTITIES:
        value = sample[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return "non_finite"
    if any(sample.get(key) != unit for key, unit in _JERK_SAMPLE_UNITS.items()):
        return "invalid_unit"
    return None


_PROJECTILE_PROVENANCE = {
    "engine": "d1.3/projectile-motion",
    "simulator": "projectile_motion",
    "simulator_version": "d1.3",
    "method": "closed_form_projectile",
    "x_formula": "x0 + vx0*t",
    "y_formula": "y0 + vy0*t - (1/2)*g*t^2",
    "vx_formula": "vx0",
    "vy_formula": "vy0 - g*t",
    "ax_formula": "0",
    "ay_formula": "-g",
    "gravity_direction": "negative_y",
    "numerical_integration": False,
    "general_experiment": False,
    "spends_experiment_budget": False,
    "agent_tool": False,
}
_PROJECTILE_ASSUMPTIONS = (
    "Motion is two-dimensional in Cartesian x and y.",
    "Gravity is uniform and constant, with magnitude g acting in the negative y direction.",
    "Air resistance, wind, propulsion, Coriolis force, and varying gravity are outside this model.",
    "Peak speed over the interval stays below 0.01c.",
)
_PROJECTILE_INPUT_UNITS = {"x0": "m", "y0": "m", "vx0": "m/s", "vy0": "m/s", "g": "m/s^2", "duration": "s"}
_PROJECTILE_SAMPLE_UNITS = {"time_unit": "s", "position_unit": "m", "velocity_unit": "m/s", "acceleration_unit": "m/s^2"}
_PROJECTILE_QUANTITIES = ("time", "x", "y", "vx", "vy", "ax", "ay")


def hand_projectile_state(
    x0: float, y0: float, vx0: float, vy0: float, g: float, time: float
) -> tuple[float, float, float, float, float, float]:
    """Projectile state with y in factored form t*(vy0 - g*t/2), written for this checker."""
    return (
        x0 + time * vx0,
        y0 + time * (vy0 - (g * time) / 2.0),
        vx0,
        vy0 - (g * time),
        0.0,
        -g,
    )


def _projectile_limit(x0: float, y0: float, vx0: float, vy0: float, g: float, time: float) -> tuple[float, ...]:
    """1e-9 plus 1e-12 times the summed term magnitudes, per quantity."""
    t = abs(time)
    terms = (
        abs(x0) + abs(vx0) * t,
        abs(y0) + abs(vy0) * t + abs(g) * t * t / 2.0,
        abs(vx0),
        abs(vy0) + abs(g) * t,
        0.0,
        abs(g),
    )
    return tuple(1e-9 + 1e-12 * item for item in terms)


def audit_projectile_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one projectile result without calling the operation. The record is not modified."""
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or any(key not in provenance for key in ("engine", "simulator", "simulator_version")):
        return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != 1:
        return _decision("rejected", "incompatible_schema")
    if provenance.get("simulator") != "projectile_motion" or provenance.get("simulator_version") != "d1.3":
        return _decision("rejected", "unsupported")
    if any(provenance.get(key) != value for key, value in _PROJECTILE_PROVENANCE.items()):
        return _decision("rejected", "inconsistent_metadata")
    if record.get("model") != "projectile_motion" or record.get("numerical_integration") is not False or "evaluation" in record:
        return _decision("rejected", "inconsistent_metadata")
    overstated = _overstated(record)
    if overstated is not None:
        return overstated
    if record.get("physical_validity") != "not_assessed":
        return _decision("rejected", "overstated")
    samples = record.get("samples")
    if samples is None:
        samples = []
    if not isinstance(samples, list):
        return _decision("rejected", "malformed")
    if record.get("executed") is False and samples:
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        errors = record.get("errors")
        code = "simulation_failed"
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("failed", code)
    if record.get("executed") is not True or not samples:
        return _decision("rejected", "malformed")
    consistency = record.get("consistency")
    if not isinstance(consistency, dict) or consistency.get("within_tolerance") is not True:
        return _decision("rejected", "reference_mismatch")
    assumptions = record.get("assumptions")
    if not isinstance(assumptions, list) or tuple(assumptions[: len(_PROJECTILE_ASSUMPTIONS)]) != _PROJECTILE_ASSUMPTIONS:
        return _decision("rejected", "inconsistent_metadata")
    inputs = _projectile_inputs(record.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    if inputs["g"] <= 0:
        return _decision("rejected", "inconsistent_metadata")
    for sample in samples:
        problem = _projectile_sample_problem(sample)
        if problem is not None:
            return _decision("rejected", problem)
    times = [float(sample["time"]) for sample in samples]
    if len(times) != len(set(times)):
        return _decision("rejected", "duplicated_sample")
    if times != sorted(times):
        return _decision("rejected", "reordered_sample")
    expected = hand_times(inputs["duration"], int(inputs["sample_count"]))
    if len(samples) < len(expected):
        return _decision("rejected", "missing_sample")
    if len(samples) != len(expected) or any(observed != wanted for observed, wanted in zip(times, expected)):
        return _decision("rejected", "sample_grid")
    return _projectile_samples_match(samples, expected, inputs)


def _projectile_samples_match(samples: list[Any], times: list[float], inputs: dict[str, float]) -> dict[str, Any]:
    args = (inputs["x0"], inputs["y0"], inputs["vx0"], inputs["vy0"], inputs["g"])
    worst = 0.0
    for sample, time in zip(samples, times):
        observed = tuple(float(sample[key]) for key in _PROJECTILE_QUANTITIES[1:])
        for value, wanted, limit in zip(observed, hand_projectile_state(*args, time), _projectile_limit(*args, time)):
            error = recomputed_absolute(value, wanted)
            worst = max(worst, error)
            if error > limit:
                return _decision("rejected", "reference_mismatch", observed_error=worst)
    return _decision("matched", None, observed_error=worst)


def _projectile_inputs(raw: object) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    parsed: dict[str, float] = {}
    for name, unit in _PROJECTILE_INPUT_UNITS.items():
        item = raw.get(name)
        if not isinstance(item, dict) or item.get("unit") != unit:
            return None
        value = item.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return None
        parsed[name] = float(value)
    count = raw.get("sample_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return None
    parsed["sample_count"] = float(count)
    return parsed


def _projectile_sample_problem(sample: object) -> str | None:
    if not isinstance(sample, dict):
        return "malformed"
    if any(key not in sample for key in _PROJECTILE_QUANTITIES):
        return "missing_quantity"
    for key in _PROJECTILE_QUANTITIES:
        value = sample[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return "non_finite"
    if any(sample.get(key) != unit for key, unit in _PROJECTILE_SAMPLE_UNITS.items()):
        return "invalid_unit"
    return None


_SHM_PROVENANCE = {
    "engine": "d1.4/simple-harmonic-motion",
    "simulator": "simple_harmonic_motion",
    "simulator_version": "d1.4",
    "method": "closed_form_harmonic_oscillator",
    "position_formula": "x0*cos(omega*t) + (v0/omega)*sin(omega*t)",
    "velocity_formula": "-omega*x0*sin(omega*t) + v0*cos(omega*t)",
    "acceleration_formula": "-omega^2*x",
    "numerical_integration": False,
    "bounded_computation": True,
    "general_experiment": False,
    "spends_experiment_budget": False,
    "agent_tool": False,
}
_SHM_ASSUMPTIONS = (
    "Motion is one-dimensional about the equilibrium position x = 0.",
    "The restoring force is ideal and linear, giving a(t) = -omega^2*x(t) with constant omega > 0.",
    "Damping, external forcing, and nonlinear effects are outside this model.",
    "Peak speed omega*A stays below 0.01c and amplitude A stays within the state limit.",
)
_SHM_INPUT_UNITS = {"x0": "m", "v0": "m/s", "omega": "rad/s", "duration": "s"}
_SHM_SAMPLE_UNITS = _JERK_SAMPLE_UNITS
_SHM_QUANTITIES = _JERK_QUANTITIES
_SHM_DERIVED_UNITS = {"amplitude": "m", "phase": "rad", "period": "s", "peak_speed": "m/s"}


def hand_shm_state(x0: float, v0: float, omega: float, time: float) -> tuple[float, float, float]:
    """Harmonic state written over a common factor, x = (x0*omega*cos + v0*sin)/omega, for this checker."""
    theta = time * omega
    c, s = math.cos(theta), math.sin(theta)
    position = (x0 * omega * c + v0 * s) / omega
    return position, v0 * c - x0 * omega * s, -omega * (omega * position)


def _shm_limit(x0: float, v0: float, omega: float) -> tuple[float, float, float]:
    """1e-9 plus 1e-12 times the summed term magnitudes, per quantity.

    Both forms take cos and sin of the same rounded product omega*t, so they differ only
    by a few roundings of the terms; the bound does not grow with elapsed phase.
    """
    span = abs(x0) + abs(v0) / omega
    return tuple(1e-9 + 1e-12 * item for item in (span, omega * span, omega * omega * span))  # type: ignore[return-value]


def audit_shm_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one harmonic-oscillator result without calling the operation. The record is not modified."""
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or any(key not in provenance for key in ("engine", "simulator", "simulator_version")):
        return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != 1:
        return _decision("rejected", "incompatible_schema")
    if provenance.get("simulator") != "simple_harmonic_motion" or provenance.get("simulator_version") != "d1.4":
        return _decision("rejected", "unsupported")
    if any(provenance.get(key) != value for key, value in _SHM_PROVENANCE.items()):
        return _decision("rejected", "inconsistent_metadata")
    if record.get("model") != "simple_harmonic_motion" or record.get("numerical_integration") is not False or "evaluation" in record:
        return _decision("rejected", "inconsistent_metadata")
    overstated = _overstated(record)
    if overstated is not None:
        return overstated
    if record.get("physical_validity") != "not_assessed":
        return _decision("rejected", "overstated")
    samples = record.get("samples")
    if samples is None:
        samples = []
    if not isinstance(samples, list):
        return _decision("rejected", "malformed")
    if record.get("executed") is False and (samples or record.get("initial_state") or record.get("final_state")):
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        errors = record.get("errors")
        code = "simulation_failed"
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("failed", code)
    if record.get("executed") is not True or not samples:
        return _decision("rejected", "malformed")
    consistency = record.get("consistency")
    if not isinstance(consistency, dict) or consistency.get("within_tolerance") is not True:
        return _decision("rejected", "reference_mismatch")
    assumptions = record.get("assumptions")
    if not isinstance(assumptions, list) or tuple(assumptions[: len(_SHM_ASSUMPTIONS)]) != _SHM_ASSUMPTIONS:
        return _decision("rejected", "inconsistent_metadata")
    inputs = _shm_inputs(record.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    if inputs["omega"] <= 0:
        return _decision("rejected", "inconsistent_metadata")
    for sample in samples:
        problem = _shm_sample_problem(sample)
        if problem is not None:
            return _decision("rejected", problem)
    if record.get("initial_state") != samples[0] or record.get("final_state") != samples[-1]:
        return _decision("rejected", "inconsistent_metadata")
    times = [float(sample["time"]) for sample in samples]
    if len(times) != len(set(times)):
        return _decision("rejected", "duplicated_sample")
    if times != sorted(times):
        return _decision("rejected", "reordered_sample")
    expected = hand_times(inputs["duration"], int(inputs["sample_count"]))
    if len(samples) < len(expected):
        return _decision("rejected", "missing_sample")
    if len(samples) != len(expected) or any(observed != wanted for observed, wanted in zip(times, expected)):
        return _decision("rejected", "sample_grid")
    derived = _shm_derived_problem(record.get("derived"), inputs)
    if derived is not None:
        return _decision("rejected", derived)
    return _shm_samples_match(samples, expected, inputs)


def _shm_samples_match(samples: list[Any], times: list[float], inputs: dict[str, float]) -> dict[str, Any]:
    args = (inputs["x0"], inputs["v0"], inputs["omega"])
    limits = _shm_limit(*args)
    omega_squared = inputs["omega"] ** 2
    worst = 0.0
    for sample, time in zip(samples, times):
        observed = tuple(float(sample[key]) for key in _SHM_QUANTITIES[1:])
        for value, wanted, limit in zip(observed, hand_shm_state(*args, time), limits):
            error = recomputed_absolute(value, wanted)
            worst = max(worst, error)
            if error > limit:
                return _decision("rejected", "reference_mismatch", observed_error=worst)
        if abs(observed[2] + omega_squared * observed[0]) > limits[2]:
            return _decision("rejected", "reference_mismatch", observed_error=worst)
    return _decision("matched", None, observed_error=worst)


def _shm_derived_problem(raw: object, inputs: dict[str, float]) -> str | None:
    """Derived constants must be the ones the inputs imply, checked without atan2 or hypot."""
    if not isinstance(raw, dict):
        return "missing_metric"
    values: dict[str, float] = {}
    for name, unit in _SHM_DERIVED_UNITS.items():
        item = raw.get(name)
        if not isinstance(item, dict) or item.get("unit") != unit:
            return "invalid_unit"
        value = item.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return "non_finite"
        values[name] = float(value)
    x0, v0, omega = inputs["x0"], inputs["v0"], inputs["omega"]
    amplitude = math.sqrt(x0 * x0 + (v0 / omega) ** 2)
    limit = 1e-9 + 1e-12 * amplitude
    if abs(values["amplitude"] - amplitude) > limit:
        return "inconsistent_metric"
    if abs(values["phase"]) > math.pi:
        return "inconsistent_metric"
    recovered_x0 = values["amplitude"] * math.cos(values["phase"])
    recovered_v0 = -values["amplitude"] * omega * math.sin(values["phase"])
    if abs(recovered_x0 - x0) > limit or abs(recovered_v0 - v0) > omega * limit:
        return "inconsistent_metric"
    if abs(values["period"] - 2.0 * math.pi / omega) > 1e-12 * (2.0 * math.pi / omega):
        return "inconsistent_metric"
    if abs(values["peak_speed"] - omega * amplitude) > omega * limit:
        return "inconsistent_metric"
    return None


def _shm_inputs(raw: object) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    parsed: dict[str, float] = {}
    for name, unit in _SHM_INPUT_UNITS.items():
        item = raw.get(name)
        if not isinstance(item, dict) or item.get("unit") != unit:
            return None
        value = item.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return None
        parsed[name] = float(value)
    count = raw.get("sample_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        return None
    parsed["sample_count"] = float(count)
    return parsed


def _shm_sample_problem(sample: object) -> str | None:
    if not isinstance(sample, dict):
        return "malformed"
    if any(key not in sample for key in _SHM_QUANTITIES):
        return "missing_quantity"
    for key in _SHM_QUANTITIES:
        value = sample[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return "non_finite"
    if any(sample.get(key) != unit for key, unit in _SHM_SAMPLE_UNITS.items()):
        return "invalid_unit"
    return None


_SORTING_PROVENANCE = {
    "engine": "d2.1/sorting-comparisons",
    "simulator": "sorting_comparisons",
    "simulator_version": "d2.1",
    "method": "instrumented_fixed_implementations",
    "insertion_sort": "for i in 1..n-1: compare a[j] > key for j = i-1 down to 0, stop at the first false",
    "merge_sort": "top-down, split at n // 2, compare heads until one half is exhausted",
    "cost_model": "element_comparisons",
    "executes_generated_code": False,
    "bounded_computation": True,
    "general_experiment": False,
    "spends_experiment_budget": False,
    "agent_tool": False,
}
_SORTING_ASSUMPTIONS = (
    "Cost is the number of element comparisons made by the stated insertion sort and top-down merge sort.",
    "Inputs are the distinct integers 0..n-1 with the first m positions reversed; other input orders are outside this model.",
    "Comparison counts are not wall-clock time; hardware, memory, language, and constant factors are outside this model.",
)
_SORTING_RUNS_ASSUMPTIONS = (
    _SORTING_ASSUMPTIONS[0],
    "Inputs are the distinct integers 0..n-1 whose first m positions form consecutive reversed runs of r positions; "
    "other input orders are outside this model.",
    _SORTING_ASSUMPTIONS[2],
)
_REPEATED_INPUTS = (
    "Inputs replace each value v of the reversed-prefix input of 0..n-1 (reversed in runs of r positions when r is "
    "given) by the key v // g, so each key occurs g times, the largest possibly fewer; g = 1 keeps distinct keys. "
    "Other input orders and key distributions are outside this model."
)
_SORTING_REPEATED_ASSUMPTIONS = (
    _SORTING_ASSUMPTIONS[0],
    _REPEATED_INPUTS,
    "On equal keys insertion sort stops because a[j] > key is false, and merge sort takes the left head because "
    "left <= right; both are stable.",
    _SORTING_ASSUMPTIONS[2],
)
_SORTING_COUNTS = ("insertion_sort_comparisons", "insertion_sort_shifts", "merge_sort_comparisons")
_SORTING_MAX_SIZE = 512


def hand_reversed_prefix(input_size: int, reversed_prefix: int) -> list[int]:
    """Position i holds m-1-i inside the prefix and i after it."""
    return [reversed_prefix - 1 - i if i < reversed_prefix else i for i in range(input_size)]


def hand_reversed_runs(input_size: int, reversed_prefix: int, run_length: int) -> list[int]:
    """Position i < m lies in run s..e-1 with s = r*(i//r), e = min(s+r, m), and holds s+e-1-i; later positions hold i."""
    values = []
    for i in range(input_size):
        if i < reversed_prefix:
            start = run_length * (i // run_length)
            values.append(start + min(start + run_length, reversed_prefix) - 1 - i)
        else:
            values.append(i)
    return values


def hand_family_values(
    input_size: int, reversed_prefix: int, run_length: int | None = None, key_repeat: int | None = None
) -> list[int]:
    """Position by position: the reversed-prefix or reversed-runs value v, then the key floor(v / g) when g is given."""
    values = (
        hand_reversed_prefix(input_size, reversed_prefix)
        if run_length is None
        else hand_reversed_runs(input_size, reversed_prefix, run_length)
    )
    if key_repeat is None:
        return values
    return [int(math.floor(value / key_repeat)) for value in values]


def hand_inversions(values: list[int]) -> int:
    """Pairs i < j with values[i] > values[j], by enumeration."""
    return sum(1 for j in range(len(values)) for i in range(j) if values[i] > values[j])


def hand_insertion_comparisons(values: list[int]) -> int:
    """Shifts plus one stopping comparison per inserted element that does not reach the front.

    Every shift is one comparison that returned true, and the shifts total the inversion
    count. An element smaller than all its predecessors moves to the front and stops
    without a false comparison.
    """
    reaches_front = sum(1 for i in range(1, len(values)) if values[i] < min(values[:i]))
    return hand_inversions(values) + max(len(values) - 1, 0) - reaches_front


def hand_merge_comparisons(values: list[int]) -> int:
    """Merge comparisons over the n // 2 split, from merge tails instead of merging.

    Merging sorted lists L and R compares heads until one is exhausted, taking the left
    head on a tie. If max L > max R, R runs out first and the elements of L above max R
    are appended without comparison; otherwise L runs out first, because a right element
    equal to max L waits behind it, and the elements of R at or above max L are appended.
    The merge costs |L| + |R| minus that tail.
    """
    if len(values) <= 1:
        return 0
    middle = len(values) // 2
    left, right = values[:middle], values[middle:]
    if max(left) > max(right):
        tail = sum(1 for value in left if value > max(right))
    else:
        tail = sum(1 for value in right if value >= max(left))
    return hand_merge_comparisons(left) + hand_merge_comparisons(right) + len(values) - tail


def hand_sorting_counts(
    input_size: int, reversed_prefix: int, run_length: int | None = None, key_repeat: int | None = None
) -> dict[str, int]:
    values = hand_family_values(input_size, reversed_prefix, run_length, key_repeat)
    return {
        "insertion_sort_comparisons": hand_insertion_comparisons(values),
        "insertion_sort_shifts": hand_inversions(values),
        "merge_sort_comparisons": hand_merge_comparisons(values),
    }


def audit_sorting_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one sorting-comparison result without calling the operation. The record is not modified."""
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or any(key not in provenance for key in ("engine", "simulator", "simulator_version")):
        return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != 1:
        return _decision("rejected", "incompatible_schema")
    if provenance.get("simulator") != "sorting_comparisons" or provenance.get("simulator_version") != "d2.1":
        return _decision("rejected", "unsupported")
    if any(provenance.get(key) != value for key, value in _SORTING_PROVENANCE.items()):
        return _decision("rejected", "inconsistent_metadata")
    if record.get("model") != "sorting_comparisons" or "evaluation" in record:
        return _decision("rejected", "inconsistent_metadata")
    overstated = _overstated(record)
    if overstated is not None:
        return overstated
    if record.get("measures_runtime") is not False:
        return _decision("rejected", "overstated")
    if record.get("executed") is False and record.get("counts") is not None:
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        errors = record.get("errors")
        code = "simulation_failed"
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("failed", code)
    if record.get("executed") is not True:
        return _decision("rejected", "malformed")
    consistency = record.get("consistency")
    if not isinstance(consistency, dict) or consistency.get("within_tolerance") is not True:
        return _decision("rejected", "reference_mismatch")
    inputs = _sorting_inputs(record.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    if inputs[3] is not None:
        stated = _SORTING_REPEATED_ASSUMPTIONS
    else:
        stated = _SORTING_ASSUMPTIONS if inputs[2] is None else _SORTING_RUNS_ASSUMPTIONS
    assumptions = record.get("assumptions")
    if not isinstance(assumptions, list) or tuple(assumptions[: len(stated)]) != stated:
        return _decision("rejected", "inconsistent_metadata")
    counts = record.get("counts")
    if not isinstance(counts, dict) or counts.get("unit") != "1":
        return _decision("rejected", "missing_metric")
    if any(isinstance(counts.get(key), bool) or not isinstance(counts.get(key), int) for key in _SORTING_COUNTS):
        return _decision("rejected", "missing_metric")
    return _sorting_counts_match(counts, *inputs)


def _sorting_counts_match(
    counts: dict[str, Any],
    input_size: int,
    reversed_prefix: int,
    run_length: int | None = None,
    key_repeat: int | None = None,
) -> dict[str, Any]:
    expected = hand_sorting_counts(input_size, reversed_prefix, run_length, key_repeat)
    worst = float(max(abs(counts[key] - expected[key]) for key in expected))
    if worst != 0.0:
        return _decision("rejected", "reference_mismatch", observed_error=worst)
    return _decision("matched", None, observed_error=0.0)


def _sorting_size(value: object, low: int, high: int) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return None
    if not float(value).is_integer() or not low <= value <= high:
        return None
    return int(value)


def _sorting_inputs(raw: object) -> tuple[int, int, int | None, int | None] | None:
    """(n, m, r, g) from recorded inputs.

    The reversed-prefix family has neither r nor g, the runs family must have r and not g,
    and the repeated-keys family must have g, with r optional.
    """
    if not isinstance(raw, dict):
        return None
    family = raw.get("input_family")
    base = ("input_size", "reversed_prefix")
    if family == "reversed_prefix":
        names: tuple[str, ...] = base
    elif family == "reversed_runs":
        names = (*base, "run_length")
    elif family == "repeated_keys":
        names = (*base, "run_length", "key_repeat") if "run_length" in raw else (*base, "key_repeat")
    else:
        return None
    if set(raw) != {"input_family", *names}:
        return None
    items = {name: raw.get(name) for name in names}
    if any(not isinstance(item, dict) or item.get("unit") != "1" for item in items.values()):
        return None
    size = _sorting_size(items["input_size"]["value"], 1, _SORTING_MAX_SIZE)
    prefix = None if size is None else _sorting_size(items["reversed_prefix"]["value"], 0, size)
    if prefix is None:
        return None
    optional: dict[str, int | None] = {"run_length": None, "key_repeat": None}
    for name in optional:
        if name in items:
            optional[name] = _sorting_size(items[name]["value"], 1, _SORTING_MAX_SIZE)
            if optional[name] is None:
                return None
    return size, prefix, optional["run_length"], optional["key_repeat"]


def hand_comparison_bounds(input_size: int) -> dict[str, dict[str, int]]:
    """Per-size comparison bounds, recomputed bottom-up over sizes 1..n rather than by recursion.

    Insertion sort: element i makes between 1 and i comparisons. Merge sort: a merge of
    sizes p <= q makes between p and p + q - 1 comparisons, summed over the fixed split tree.
    """
    lower = [0, 0]
    upper = [0, 0]
    for size in range(2, input_size + 1):
        half = size // 2
        lower.append(lower[half] + lower[size - half] + half)
        upper.append(upper[half] + upper[size - half] + size - 1)
    return {
        "insertion_sort_comparisons": {"minimum": input_size - 1, "maximum": sum(range(input_size))},
        "merge_sort_comparisons": {"minimum": lower[input_size], "maximum": upper[input_size]},
    }


def audit_comparison_bounds(input_size: int, reported: object) -> dict[str, Any]:
    """Check reported per-size bounds against the recurrences, their boundaries, a closed form, and a witness.

    The upper merge bound must also equal n*ceil(lg n) - 2^ceil(lg n) + 1, and the lower
    merge bound must equal the recounted comparisons on the sorted input.
    """
    size = _sorting_size(input_size, 1, _SORTING_MAX_SIZE)
    if size is None:
        return _decision("rejected", "invalid_range")
    expected = hand_comparison_bounds(size)
    levels = (size - 1).bit_length()
    if expected["merge_sort_comparisons"]["maximum"] != size * levels - (1 << levels) + 1:
        return _decision("rejected", "reference_mismatch")
    if expected["merge_sort_comparisons"]["minimum"] != hand_merge_comparisons(list(range(size))):
        return _decision("rejected", "reference_mismatch")
    if reported != expected or any(
        type(value) is not int for bounds in reported.values() for value in bounds.values()
    ):
        return _decision("rejected", "reference_mismatch")
    return _decision("matched", None)


_HEAP_PROVENANCE = {
    "engine": "d2.4/heap-sort-comparisons",
    "simulator": "heap_sort_comparisons",
    "simulator_version": "d2.4",
    "method": "instrumented_fixed_implementation",
    "heap_sort": (
        "max-heap, bottom-up build sift_down(i, n) for i = n//2-1..0, then swap a[0] with a[end] and sift_down(0, end) "
        "for end = n-1..1; sift_down picks 2i+2 only if a[2i+2] > a[2i+1] and swaps only if a[child] > a[i]"
    ),
    "counted_comparisons": "key-to-key comparisons a[2i+2] > a[2i+1] and a[child] > a[i]; index and bound checks are not counted",
    "cost_model": "element_comparisons",
    "executes_generated_code": False,
    "bounded_computation": True,
    "general_experiment": False,
    "spends_experiment_budget": False,
    "agent_tool": False,
}
_HEAP_ASSUMPTIONS = (
    "Cost is the number of key-to-key comparisons made by the stated bottom-up heap sort; index checks are not counted.",
    "Inputs are the distinct integers 0..n-1 with the first m positions reversed, in runs of r positions when r is given; "
    "other input orders are outside this model.",
    _SORTING_ASSUMPTIONS[2],
)
_HEAP_REPEATED_ASSUMPTIONS = (
    _HEAP_ASSUMPTIONS[0],
    _REPEATED_INPUTS,
    "On equal keys the heap keeps the left child because a[2i+2] > a[2i+1] is false, and stops at the parent because "
    "a[child] > a[i] is false.",
    _HEAP_ASSUMPTIONS[2],
)
_HEAP_COUNTS = ("heap_build_comparisons", "heap_extraction_comparisons", "heap_sort_comparisons")


def hand_heap_sort_counts(values: list[int]) -> dict[str, int] | None:
    """Recount heap-sort comparisons by moving a hole and charging each level its number of children.

    At a node with no child the sift stops free. Otherwise it costs one comparison per
    child: with two children one picks the larger, the left one on a tie, and one tests
    it against the sifted key. The larger child moves up into the hole only while its key
    strictly exceeds the sifted key, so an equal key stops the sift.
    Returns None if the recount's own heap or output is not ordered.
    """
    heap = list(values)

    def sift(hole: int, size: int) -> int:
        key, charged = heap[hole], 0
        while True:
            kids = [child for child in (2 * hole + 1, 2 * hole + 2) if child < size]
            if not kids:
                break
            charged += len(kids)
            larger = max(kids, key=heap.__getitem__)
            if heap[larger] <= key:
                break
            heap[hole], hole = heap[larger], larger
        heap[hole] = key
        return charged

    count = len(heap)
    build = sum(sift(node, count) for node in reversed(range(count // 2)))
    if any(heap[(child - 1) // 2] < heap[child] for child in range(1, count)):
        return None
    extraction = 0
    for size in range(count - 1, 0, -1):
        heap[0], heap[size] = heap[size], heap[0]
        extraction += sift(0, size)
    if heap != sorted(values):
        return None
    return {"heap_build_comparisons": build, "heap_extraction_comparisons": extraction, "heap_sort_comparisons": build + extraction}


MAX_GAP_SEARCH_SIZE = 20
_HEAP_GAP_SIZES = {"minimum": 16, "maximum": 13}
_HEAP_WITNESS_FIELDS = {"witness", "values", "witness_fingerprint", "witness_comparisons", "equals_bound"}


def hand_heap_bounds(input_size: int) -> dict[str, int]:
    """The d2.6 bounds from the shape bounds, a closed form for the forced extraction term, and an own gap search.

    For e >= 3 the extraction sift-down pays children(2, e) beyond the root; that is 0 for
    e <= 5, 1 for e = 6, and 2 from e = 7, so the sum over e = 3..n-1 is max(0, 2n - 13).
    """
    shape = hand_heap_shape_bounds(input_size)
    least = {end: hand_extraction_gap(end, min(input_size, size)) for end, size in _HEAP_GAP_SIZES.items()}
    return {
        "minimum": shape["minimum"] + max(0, 2 * input_size - 13) + least["minimum"],  # type: ignore[operator]
        "maximum": shape["maximum"] - least["maximum"],  # type: ignore[operator]
    }


@lru_cache(maxsize=None)
def hand_extraction_gap(end: str, input_size: int) -> int | None:
    """Least total gap of the extraction steps to their per-step targets over all heaps of n elements.

    Recomputed without the operation: each heap is rebuilt backwards from the sorted array by
    lifting, at each size e, the key at some stop node to position e while the keys above it
    drop one level, keeping the step only if the parent of e outranks the lifted key. Returns
    None above MAX_GAP_SEARCH_SIZE.
    """
    if not 1 <= input_size <= MAX_GAP_SEARCH_SIZE:
        return None

    def kids(node: int, size: int) -> int:
        return (2 * node + 1 < size) + (2 * node + 2 < size)

    def cost(node: int, size: int) -> int:
        total = kids(node, size)
        while node:
            node = (node - 1) // 2
            total += kids(node, size)
        return total

    def target(size: int) -> int:
        if end == "maximum":
            return max(cost(node, size) for node in range(size))
        return kids(0, size) + (kids(2, size) if size >= 3 else 0)

    options = {}
    for size in range(1, input_size):
        pairs = [((cost(node, size) - target(size)) * (1 if end == "minimum" else -1), node) for node in range(size)]
        options[size] = sorted(pair for pair in pairs if pair[0] >= 0)

    def lift(heap: tuple[int, ...], node: int, size: int) -> tuple[int, ...] | None:
        cells = list(heap)
        key = cells[node]
        while node:
            parent = (node - 1) // 2
            cells[node] = cells[parent]
            node = parent
        cells[0], cells[size] = heap[size], key
        return tuple(cells) if cells[(size - 1) // 2] > key else None

    dead: set[tuple[tuple[int, ...], int]] = set()

    def reachable(heap: tuple[int, ...], size: int, budget: int) -> bool:
        if size == input_size:
            return True
        if (heap, budget) in dead:
            return False
        for gap, node in options[size]:
            if gap > budget:
                break
            earlier = lift(heap, node, size)
            if earlier is not None and reachable(earlier, size + 1, budget - gap):
                return True
        dead.add((heap, budget))
        return False

    budget = 0
    while not reachable(tuple(range(input_size)), 1, budget):
        dead.clear()
        budget += 1
    return budget


def hand_heap_shape_bounds(input_size: int) -> dict[str, int]:
    """Shape-only bounds, bottom-up over node indices: a sift-down from a node with k children costs
    at least k and at most k plus the costlier child's maximum."""

    def per_node(size: int) -> tuple[list[int], list[int]]:
        least, most = [0] * size, [0] * size
        for node in range(size - 1, -1, -1):
            kids = [child for child in (2 * node + 1, 2 * node + 2) if child < size]
            least[node] = len(kids)
            most[node] = len(kids) + max((most[child] for child in kids), default=0)
        return least, most

    least, most = per_node(input_size)
    low = sum(least[: input_size // 2])
    high = sum(most[: input_size // 2])
    for size in range(1, input_size):
        root_least, root_most = per_node(size)
        low += root_least[0]
        high += root_most[0]
    return {"minimum": low, "maximum": high}


def audit_heap_sort_record(record: dict[str, Any]) -> dict[str, Any]:
    """Check one heap-sort result without calling the operation. The record is not modified."""
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict) or any(key not in provenance for key in ("engine", "simulator", "simulator_version")):
        return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != 1:
        return _decision("rejected", "incompatible_schema")
    if provenance.get("simulator") != "heap_sort_comparisons" or provenance.get("simulator_version") != "d2.4":
        return _decision("rejected", "unsupported")
    if provenance != _HEAP_PROVENANCE:
        return _decision("rejected", "inconsistent_metadata")
    if record.get("model") != "heap_sort_comparisons" or "evaluation" in record:
        return _decision("rejected", "inconsistent_metadata")
    overstated = _overstated(record)
    if overstated is not None:
        return overstated
    if record.get("measures_runtime") is not False:
        return _decision("rejected", "overstated")
    if record.get("executed") is False and record.get("counts") is not None:
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        errors = record.get("errors")
        code = "simulation_failed"
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("failed", code)
    if record.get("executed") is not True:
        return _decision("rejected", "malformed")
    consistency = record.get("consistency")
    if not isinstance(consistency, dict) or consistency.get("within_tolerance") is not True:
        return _decision("rejected", "reference_mismatch")
    inputs = _sorting_inputs(record.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    stated = _HEAP_REPEATED_ASSUMPTIONS if inputs[3] is not None else _HEAP_ASSUMPTIONS
    assumptions = record.get("assumptions")
    if not isinstance(assumptions, list) or tuple(assumptions[: len(stated)]) != stated:
        return _decision("rejected", "inconsistent_metadata")
    counts = record.get("counts")
    if not isinstance(counts, dict) or counts.get("unit") != "1" or set(counts) != {*_HEAP_COUNTS, "unit"}:
        return _decision("rejected", "missing_metric")
    if any(isinstance(counts[key], bool) or not isinstance(counts[key], int) for key in _HEAP_COUNTS):
        return _decision("rejected", "missing_metric")
    return _heap_counts_match(counts, *inputs)


def _heap_counts_match(
    counts: dict[str, Any],
    input_size: int,
    reversed_prefix: int,
    run_length: int | None,
    key_repeat: int | None = None,
) -> dict[str, Any]:
    expected = hand_heap_sort_counts(hand_family_values(input_size, reversed_prefix, run_length, key_repeat))
    if expected is None:
        return _decision("rejected", "reference_mismatch")
    worst = float(max(abs(counts[key] - expected[key]) for key in _HEAP_COUNTS))
    if worst != 0.0:
        return _decision("rejected", "reference_mismatch", observed_error=worst)
    return _decision("matched", None, observed_error=0.0)


MAX_EXHAUSTIVE_SIZE = 8
_BOUND_WITNESSES = {
    "insertion_sort_comparisons": {"minimum": "sorted", "maximum": "reversed"},
    "merge_sort_comparisons": {"minimum": "sorted", "maximum": "merge_interleaved"},
}
_EXHAUSTIVE_NOT_RUN = {"method": "exhaustive_enumeration", "status": "not_run", "limit": MAX_EXHAUSTIVE_SIZE}


def hand_merge_interleaved(input_size: int) -> list[int]:
    """Position by position: walk the n // 2 split tree, where a node's values are start + step*k.

    The left child keeps the odd ranks (start + step, step 2*step) and the right child
    the even ranks (start, step 2*step); the leaf reached by position i holds start.
    """
    values = []
    for position in range(input_size):
        low, size, start, step = 0, input_size, 0, 1
        while size > 1:
            half = size // 2
            if position < low + half:
                start, size = start + step, half
            else:
                low, size = low + half, size - half
            step *= 2
        values.append(start)
    return values


def hand_witness(name: object, input_size: int) -> list[int] | None:
    if name == "sorted":
        return list(range(input_size))
    if name == "reversed":
        return hand_reversed_prefix(input_size, input_size)
    if name == "merge_interleaved":
        return hand_merge_interleaved(input_size)
    return None


def _hand_count(output: str, values: list[int]) -> int:
    if output == "heap_sort_comparisons":
        counts = hand_heap_sort_counts(values)
        return -1 if counts is None else counts["heap_sort_comparisons"]
    return hand_insertion_comparisons(values) if output == "insertion_sort_comparisons" else hand_merge_comparisons(values)


def exhaustive_comparison_extremes(input_size: object) -> dict[str, Any]:
    """Least and greatest comparisons over all n! orders of 0..n-1, recounted by hand. Finite: n <= 8 only."""
    if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size < 1:
        return {"status": "refused", "code": "invalid_range"}
    if input_size > MAX_EXHAUSTIVE_SIZE:
        return {"status": "refused", "code": "limit_exceeded"}
    return copy.deepcopy(_exhaustive(input_size))


@lru_cache(maxsize=None)
def _exhaustive(input_size: int) -> dict[str, Any]:
    tallies: dict[str, dict[int, int]] = {output: {} for output in (*_BOUND_WITNESSES, "heap_sort_comparisons")}
    for order in permutations(range(input_size)):
        values = list(order)
        for output, tally in tallies.items():
            count = _hand_count(output, values)
            tally[count] = tally.get(count, 0) + 1
    result: dict[str, Any] = {"status": "verified", "input_size": input_size, "inputs_checked": math.factorial(input_size)}
    for output, tally in tallies.items():
        low, high = min(tally), max(tally)
        result[output] = {
            "method": "exhaustive_enumeration",
            "status": "verified",
            "limit": MAX_EXHAUSTIVE_SIZE,
            "inputs_checked": math.factorial(input_size),
            "minimum": low,
            "maximum": high,
            "minimum_inputs": tally[low],
            "maximum_inputs": tally[high],
        }
    return result


def audit_bound_row(row: object) -> dict[str, Any]:
    """Check one per-size bound row of a report: bounds, observed flags, witness claims, and finite verification.

    Witnesses are rebuilt here and recounted with the hand counters; the operation is not called.
    """
    if not isinstance(row, dict) or row.get("kind") != "per_size_bounds":
        return _decision("rejected", "malformed")
    output = row.get("output")
    if output not in _BOUND_WITNESSES and output != "heap_sort_comparisons":
        return _decision("rejected", "unsupported")
    size = row.get("input_size")
    if isinstance(size, bool) or not isinstance(size, int) or _sorting_size(size, 1, _SORTING_MAX_SIZE) is None:
        return _decision("rejected", "invalid_range")
    if output == "heap_sort_comparisons":
        return _audit_heap_bound_row(row, size)
    bounds = hand_comparison_bounds(size)[output]
    if any(type(row.get(end)) is not int or row[end] != bounds[end] for end in bounds):
        return _decision("rejected", "reference_mismatch")
    observed = row.get("observed")
    if isinstance(observed, bool) or not isinstance(observed, int):
        return _decision("rejected", "missing_metric")
    flags = {
        "observed_within_bounds": bounds["minimum"] <= observed <= bounds["maximum"],
        "observed_attains_minimum": observed == bounds["minimum"],
        "observed_attains_maximum": observed == bounds["maximum"],
    }
    if any(row.get(key) is not value for key, value in flags.items()):
        return _decision("rejected", "inconsistent_metadata")
    attainment = row.get("attainment")
    if not isinstance(attainment, dict):
        return _decision("rejected", "malformed")
    for end, name in _BOUND_WITNESSES[output].items():
        claim = attainment.get(end)
        if not isinstance(claim, dict) or claim.get("witness") != name:
            return _decision("rejected", "unsupported")
        values = hand_witness(name, size)
        count = _hand_count(output, values)
        if claim.get("witness_fingerprint") != canonical_fingerprint(values):
            return _decision("rejected", "reference_mismatch")
        if type(claim.get("witness_comparisons")) is not int or claim["witness_comparisons"] != count:
            return _decision("rejected", "reference_mismatch")
        if claim.get("equals_bound") is not (count == bounds[end]):
            return _decision("rejected", "overstated")
    finite = canonical_fingerprint(row.get("finite_verification"))
    if size > MAX_EXHAUSTIVE_SIZE:
        if finite != canonical_fingerprint(_EXHAUSTIVE_NOT_RUN):
            return _decision("rejected", "overstated")
        return _decision("matched", None)
    if finite != canonical_fingerprint(_exhaustive(size)[output]):
        return _decision("rejected", "reference_mismatch")
    return _decision("matched", None)


_CROSS_COUNTERS = {
    "insertion_sort_comparisons": hand_insertion_comparisons,
    "merge_sort_comparisons": hand_merge_comparisons,
    "heap_sort_comparisons": lambda values: (hand_heap_sort_counts(values) or {}).get("heap_sort_comparisons"),
}
_CROSS_OPERATIONS = {
    "count_sorting_comparisons": ("insertion_sort_comparisons", "merge_sort_comparisons"),
    "count_heap_sort_comparisons": ("heap_sort_comparisons",),
}


def audit_cross_algorithm(section: object) -> dict[str, Any]:
    """Recount every compared output by hand on the rebuilt input; the operations are not called.

    A compared section must list each sorting operation once, all audited, all counting element
    comparisons, on one recorded input whose rebuilt sequence matches the stated fingerprint.
    """
    if not isinstance(section, dict) or section.get("kind") != "cross_algorithm_comparison":
        return _decision("rejected", "malformed")
    if section.get("measures_runtime") is not False:
        return _decision("rejected", "overstated")
    if section.get("status") == "refused":
        if section.get("counts") is not None or section.get("differences"):
            return _decision("rejected", "fabricated_output")
        return _decision("matched", None)
    if section.get("status") != "compared":
        return _decision("rejected", "malformed")
    records = section.get("records")
    if not isinstance(records, list) or not records or not all(isinstance(entry, dict) for entry in records):
        return _decision("rejected", "malformed")
    operations = [entry.get("operation") for entry in records]
    if sorted(operations) != sorted(_CROSS_OPERATIONS):
        return _decision("rejected", "inconsistent_metadata")
    if any(entry.get("audit") != "matched" or entry.get("cost_model") != "element_comparisons" for entry in records):
        return _decision("rejected", "inconsistent_metadata")
    inputs = _sorting_inputs(section.get("inputs"))
    if inputs is None:
        return _decision("unverifiable", "missing_inputs")
    values = hand_family_values(*inputs)
    if section.get("input_sequence_fingerprint") != canonical_fingerprint(values):
        return _decision("rejected", "reference_mismatch")
    expected = {output: _CROSS_COUNTERS[output](values) for outputs in _CROSS_OPERATIONS.values() for output in outputs}
    counts = section.get("counts")
    if not isinstance(counts, dict) or canonical_fingerprint(counts) != canonical_fingerprint(expected):
        return _decision("rejected", "reference_mismatch")
    primary = _CROSS_OPERATIONS[operations[0]]
    differences = [
        {"output": output, "against": other, "difference": expected[output] - expected[other]}
        for output in sorted(primary)
        for other in expected
        if other not in primary
    ]
    if canonical_fingerprint(section.get("differences")) != canonical_fingerprint(differences):
        return _decision("rejected", "reference_mismatch")
    return _decision("matched", None)


def _audit_heap_bound_row(row: dict[str, Any], size: int) -> dict[str, Any]:
    """Bounds recomputed by hand; each attainment entry is a certificate, recounted here; the finite check as before."""
    bounds = hand_heap_bounds(size)
    if any(type(row.get(end)) is not int or row[end] != bounds[end] for end in bounds):
        return _decision("rejected", "reference_mismatch")
    if row.get("shape_bounds") != hand_heap_shape_bounds(size) or row.get("bound_version") != "d2.6":
        return _decision("rejected", "reference_mismatch")
    observed = row.get("observed")
    if isinstance(observed, bool) or not isinstance(observed, int):
        return _decision("rejected", "missing_metric")
    flags = {
        "observed_within_bounds": bounds["minimum"] <= observed <= bounds["maximum"],
        "observed_attains_minimum": observed == bounds["minimum"],
        "observed_attains_maximum": observed == bounds["maximum"],
    }
    if any(row.get(key) is not value for key, value in flags.items()):
        return _decision("rejected", "inconsistent_metadata")
    attainment = row.get("attainment")
    if not isinstance(attainment, dict) or set(attainment) != set(bounds):
        return _decision("rejected", "malformed")
    for end, entry in attainment.items():
        if entry is None:
            continue
        if not isinstance(entry, dict) or set(entry) != _HEAP_WITNESS_FIELDS or entry["witness"] != "reverse_extraction_search":
            return _decision("rejected", "malformed")
        values = entry["values"]
        if not isinstance(values, list) or any(type(value) is not int for value in values) or sorted(values) != list(range(size)):
            return _decision("rejected", "reference_mismatch")
        recount = hand_heap_sort_counts(values)
        if recount is None or entry["witness_fingerprint"] != canonical_fingerprint(values):
            return _decision("rejected", "reference_mismatch")
        total = recount["heap_sort_comparisons"]
        if type(entry["witness_comparisons"]) is not int or entry["witness_comparisons"] != total:
            return _decision("rejected", "reference_mismatch")
        if entry["equals_bound"] is not True or total != bounds[end]:
            return _decision("rejected", "overstated")
    finite = row.get("finite_verification")
    attained = row.get("finite_bound_attainment")
    if size > MAX_EXHAUSTIVE_SIZE:
        if canonical_fingerprint(finite) != canonical_fingerprint(_EXHAUSTIVE_NOT_RUN) or attained is not None:
            return _decision("rejected", "overstated")
        return _decision("matched", None)
    expected = _exhaustive(size)["heap_sort_comparisons"]
    if canonical_fingerprint(finite) != canonical_fingerprint(expected):
        return _decision("rejected", "reference_mismatch")
    reached = {end: expected[end] == bounds[end] for end in bounds}
    if canonical_fingerprint(attained) != canonical_fingerprint(reached):
        return _decision("rejected", "overstated")
    return _decision("matched", None)


_DUPLICATE_ROW_FIELDS = frozenset(
    {
        "kind", "output", "input_size", "key_counts", "multiset_fingerprint", "minimum", "maximum", "observed",
        "observed_within_bounds", "observed_attains_minimum", "observed_attains_maximum", "derivation", "attainment",
        "attainment_status", "finite_verification", "finite_bound_attainment", "distinct_key_bounds_applied", "scope",
        "independent_check", "bound_version", "operation_version", "tie_rule", "input_fingerprint", "bound_status",
    }
)
_DUPLICATE_HEAP_FIELDS = frozenset({"shape_bounds", "forced_steps", "forced_windows", "run_charges"})
_DUPLICATE_RUN_FIELDS = frozenset({"high", "low", "charge"})
_DUPLICATE_WINDOW_FIELDS = frozenset(
    {"high", "low", "copies", "path_positions", "left_steps", "held_left_steps", "charge"}
)
_DUPLICATE_WINDOW_LISTS = ("left_steps", "held_left_steps")
_DUPLICATE_BOUND_VERSION = "d2.12"
_DUPLICATE_TIE_RULES = {
    "insertion_sort_comparisons": "a[j] > key; an equal key stops the scan",
    "merge_sort_comparisons": "left <= right; an equal head is taken from the left half",
    "heap_sort_comparisons": "a[2i+2] > a[2i+1] and a[child] > a[i]; a tie keeps the left child and stops at the parent",
}
# Output -> (record model, operation version, assumptions a repeated-keys record must state first).
_DUPLICATE_RECORDS = {
    "insertion_sort_comparisons": ("sorting_comparisons", "d2.1", _SORTING_REPEATED_ASSUMPTIONS),
    "merge_sort_comparisons": ("sorting_comparisons", "d2.1", _SORTING_REPEATED_ASSUMPTIONS),
    "heap_sort_comparisons": ("heap_sort_comparisons", "d2.4", _HEAP_REPEATED_ASSUMPTIONS),
}
# Constructions a row may offer as attainment certificates; for the ends in _DUPLICATE_PROVEN a derivation
# shows the construction always attains the bound.
_DUPLICATE_WITNESSES = {
    "insertion_sort_comparisons": {"minimum": "sorted", "maximum": "non_increasing"},
    "merge_sort_comparisons": {"minimum": "sorted", "maximum": "merge_interleaved"},
    "heap_sort_comparisons": {"minimum": "non_increasing", "maximum": None},
}
_DUPLICATE_PROVEN = {("insertion_sort_comparisons", "minimum"), ("insertion_sort_comparisons", "maximum"), ("merge_sort_comparisons", "minimum")}
_DUPLICATE_NOT_RUN = {"method": "exhaustive_multiset_arrangements", "status": "not_run", "limit": MAX_EXHAUSTIVE_SIZE}


def _hand_multiset(counts: list[int]) -> list[int]:
    return [key for key, count in enumerate(counts) for _ in range(count)]


def _hand_construction(name: str, multiset: list[int]) -> list[int]:
    """The named arrangement of a sorted multiset: the distinct-key construction applied to its ranks."""
    if name == "non_increasing":
        return multiset[::-1]
    if name == "merge_interleaved":
        return [multiset[rank] for rank in hand_merge_interleaved(len(multiset))]
    return list(multiset)


def _hand_counter(output: str, values: list[int]) -> int | None:
    if output == "insertion_sort_comparisons":
        return hand_insertion_comparisons(values)
    if output == "merge_sort_comparisons":
        return hand_merge_comparisons(values)
    recount = hand_heap_sort_counts(values)
    return None if recount is None else recount["heap_sort_comparisons"]


def hand_duplicate_bounds(output: str, counts: list[int]) -> dict[str, int]:
    """Bounds over every arrangement of one multiset, recomputed without the operation.

    Insertion sort: at least one comparison per element after the first; at most the cost
    of the non-increasing arrangement, walked element by element: the first copy of a key
    passes every earlier element, a later copy passes the earlier larger keys and stops at
    the copy before it. Merge sort keeps its key-independent bounds. Heap sort adds, to the
    shape minimum, the charges of its one-key runs of steps.
    """
    size = sum(counts)
    if output == "merge_sort_comparisons":
        return hand_comparison_bounds(size)["merge_sort_comparisons"]
    if output == "heap_sort_comparisons":
        shape = hand_heap_shape_bounds(size)
        extra = sum(run[-1] for run in hand_heap_run_charges(counts))
        return {"minimum": shape["minimum"] + extra, "maximum": shape["maximum"]}
    most, position = 0, 0
    for count in reversed(counts):
        larger = position
        for copy in range(count):
            most += position if copy == 0 else (larger + 1)
            position += 1
    return {"minimum": max(size - 1, 0), "maximum": most}


def hand_heap_forced_steps(counts: list[int]) -> list[int]:
    """Extraction sizes e >= 3 whose root sift-down must descend, recomputed by hand.

    For each e: take the e smallest keys, count the copies of their largest, and walk from
    position e to the root by parent steps. The descent is forced when there are fewer
    copies than steps, because the steps' nodes other than the root must all hold that
    largest key for the key moved from position e to be a maximum.
    """
    keys = _hand_multiset(counts)
    steps = []
    for size in range(3, len(keys)):
        smallest = keys[:size]
        largest = max(smallest)
        copies = sum(1 for key in smallest if key == largest)
        walk, node = 0, size
        while node:
            node = (node - 1) // 2
            walk += 1
        if copies < walk:
            steps.append(size)
    return steps


def _hand_left_forced(keys: list[int], step: int) -> bool:
    """A descent at this step must move to child 1: the largest of the step smallest keys has more copies
    than node 2's subtree has positions below ``step`` (each position walked up to see if it passes node 2)."""
    smallest = keys[:step]
    copies = sum(1 for key in smallest if key == max(smallest))
    right = 0
    for position in range(1, step):
        node = position
        while node > 2:
            node = (node - 1) // 2
        right += node == 2
    return copies > right


def hand_heap_windows(
    counts: list[int],
) -> list[tuple[int, int, int, int, tuple[int, ...], tuple[int, ...], int]]:
    """Every run of extraction steps high..low that must contain a descent, with a positive charge, by hand.

    Each (high, low) pair with low >= 3 is tried: the maxima s_{low-1}..s_{high-1} must be
    one key, the copies of it among the high smallest keys are counted, and the path
    positions of the run's steps (each step's position and its ancestors below the root)
    are collected by parent steps. The run's first descending step pays; a step after a
    higher step of the run whose parent walk reaches node 1 is held left, because that
    free step left node 1 holding the top key. The charge is the least, over the run, of
    node 1's children at a left-forced or held-left step and node 2's children otherwise.
    Returned as (high, low, copies, path_positions, left_steps, held_left_steps, charge).
    """
    keys = _hand_multiset(counts)
    runs = []
    for high in range(3, len(keys)):
        smallest = keys[:high]
        largest = max(smallest)
        copies = sum(1 for key in smallest if key == largest)
        for low in range(3, high + 1):
            if any(keys[index] != largest for index in range(low - 1, high)):
                continue
            positions: set[int] = set()
            for step in range(low, high + 1):
                node = step
                while node:
                    positions.add(node)
                    node = (node - 1) // 2
            left = tuple(step for step in range(high, low - 1, -1) if _hand_left_forced(keys, step))
            held = tuple(
                step for step in range(high, low - 1, -1) if any(_hand_under_node_one(above) for above in range(step + 1, high + 1))
            )
            charge = min(
                sum(1 for child in ((3, 4) if step in left or step in held else (5, 6)) if child < step)
                for step in range(low, high + 1)
            )
            if copies < len(positions) and charge > 0:
                runs.append((high, low, copies, len(positions), left, held, charge))
    return runs


def _hand_under_node_one(position: int) -> bool:
    while position > 2:
        position = (position - 1) // 2
    return position == 1


def hand_heap_window_charge(counts: list[int]) -> int:
    """Largest total charge over pairwise disjoint runs from ``hand_heap_windows``, step by step from step 3 up."""
    runs = hand_heap_windows(counts)
    most = {step: 0 for step in range(3)}
    for step in range(3, sum(counts)):
        most[step] = max([most[step - 1], *(run[-1] + most[run[1] - 1] for run in runs if run[0] == step)])
    return most.get(sum(counts) - 1, 0)


def hand_heap_run_charges(counts: list[int]) -> list[tuple[int, int, int]]:
    """(high, low, charge) of every one-key run of steps with a positive charge, top run first, by hand.

    Walks each run forward from its top step. A state is the number of copies of the top
    key in node 1's subtree, either now or, while a block of free steps is open, at the
    block's top step. A free step extends the block. A descent first closes the open block,
    whose path positions (each step's position and its ancestors below the root, split by
    whether the parent walk reaches node 1 or node 2) must all have held the key at its top;
    it then needs the moved key not to be a copy, and goes to child 1 (node 1 holds a copy)
    or to child 2 (node 1's subtree holds none), and pays for following the copies below
    that child. Copies are counted against the positions each subtree has below the step.
    """
    keys = _hand_multiset(counts)
    runs, high = [], len(keys) - 1
    while high >= 3:
        low = high
        while low > 3 and keys[low - 2] == keys[high - 1]:
            low -= 1
        charge = _hand_run_walk(keys, high, low)
        if charge > 0:
            runs.append((high, low, charge))
        high = low - 1
    return runs


def _hand_follow_copies(node: int, copies: int, size: int, memo: dict[tuple[int, int, int], int]) -> int:
    """Least comparisons from ``node`` down when the moved key arrives there and node's subtree held ``copies``
    of the top key: node's children are compared; with a copy left among them the sift moves on, to the left
    child if it holds one, else the right; every split of the remaining copies that fits is tried."""
    key = (node, copies, size)
    if key in memo:
        return memo[key]
    kids = [child for child in (2 * node + 1, 2 * node + 2) if child < size]
    cost = len(kids)
    if copies >= 2:
        room = [_hand_room(child, size) for child in (2 * node + 1, 2 * node + 2)]
        best = None
        for to_left in range(copies):
            to_right = copies - 1 - to_left
            if to_left > room[0] or to_right > room[1]:
                continue
            more = (
                _hand_follow_copies(2 * node + 1, to_left, size, memo)
                if to_left
                else _hand_follow_copies(2 * node + 2, to_right, size, memo)
            )
            best = more if best is None else min(best, more)
        cost += best or 0
    memo[key] = cost
    return cost


_HAND_ROOM: dict[tuple[int, int], int] = {}


def _hand_room(node: int, size: int) -> int:
    """Positions below ``size`` whose parent walk reaches ``node``, counted level by level."""
    if (node, size) not in _HAND_ROOM:
        count, first, width = 0, node, 1
        while first < size:
            count += min(width, size - first)
            first, width = 2 * first + 1, 2 * width
        _HAND_ROOM[(node, size)] = count
    return _HAND_ROOM[(node, size)]


def _hand_run_walk(keys: list[int], high: int, low: int) -> int:
    top_key = keys[high - 1]
    copies = [sum(1 for key in keys[:step] if key == top_key) for step in range(high + 1)]
    is_left = [False] + [_hand_under_node_one(position) for position in range(1, high + 1)]
    under_one = [0] * (high + 1)
    for position in range(1, high + 1):
        under_one[position] = under_one[position - 1] + is_left[position]
    # Path positions of every open block, by its top step: (positions, how many under node 1).
    blocks: dict[int, tuple[set[int], int]] = {}
    follow: dict[tuple[int, int, int], int] = {}

    def holds(top: int, count: int) -> bool:
        positions, left = blocks[top]
        return count >= left and copies[top] - count >= len(positions) - left

    def consistent(step: int, count: int) -> bool:
        return 0 <= count <= under_one[step] and 0 <= copies[step] - count <= step - under_one[step]

    # (count, block top or None) -> least cost so far
    states = {(count, None): 0 for count in range(copies[high] + 1) if consistent(high, count)}
    for step in range(high, low - 1, -1):
        following: dict[tuple[int, int | None], int] = {}

        def keep(state: tuple[int, int | None], cost: int) -> None:
            if state not in following or cost < following[state]:
                following[state] = cost

        for (count, top), cost in states.items():
            now = count if top is None else count - (under_one[top] - under_one[step])
            if not consistent(step, now):
                continue
            keep((count, step if top is None else top), cost)
            if top is not None and not holds(top, count):
                continue
            if (under_one[step] - now if is_left[step] else step - under_one[step] - (copies[step] - now)) < 1:
                continue
            if now >= 1:
                keep((now - 1, None), cost + _hand_follow_copies(1, now, step, follow))
            else:
                keep((0, None), cost + _hand_follow_copies(2, copies[step], step, follow))
        states = following
        blocks[step] = (set(), 0)
        for top in {top for _, top in states if top is not None}:
            positions, left = blocks[top]
            node = step
            while node and node not in positions:
                positions.add(node)
                left += is_left[node]
                node = (node - 1) // 2
            blocks[top] = (positions, left)
    finals = [cost for (count, top), cost in states.items() if top is None or holds(top, count)]
    return min(finals)


def _hand_arrangements(counts: list[int]) -> Any:
    """Every distinct arrangement of the multiset, by choosing the key at each position in turn."""
    remaining = list(counts)
    chosen: list[int] = []

    def extend() -> Any:
        if len(chosen) == sum(counts):
            yield list(chosen)
            return
        for key, left in enumerate(remaining):
            if left:
                remaining[key] -= 1
                chosen.append(key)
                yield from extend()
                chosen.pop()
                remaining[key] += 1

    yield from extend()


@lru_cache(maxsize=None)
def hand_duplicate_extremes(output: str, counts: tuple[int, ...]) -> dict[str, Any]:
    """Least and greatest counts over all arrangements of the multiset, by enumeration, for n <= MAX_EXHAUSTIVE_SIZE."""
    if sum(counts) > MAX_EXHAUSTIVE_SIZE:
        return dict(_DUPLICATE_NOT_RUN)
    totals = [_hand_counter(output, values) for values in _hand_arrangements(list(counts))]
    return {
        "method": "exhaustive_multiset_arrangements",
        "status": "verified",
        "limit": MAX_EXHAUSTIVE_SIZE,
        "minimum": min(totals),  # type: ignore[type-var]
        "maximum": max(totals),  # type: ignore[type-var]
    }


@lru_cache(maxsize=None)
def hand_duplicate_extremisers(output: str, counts: tuple[int, ...]) -> dict[str, list[int]]:
    """The first arrangement, in the enumeration's lexicographic order, reaching each enumerated extreme."""
    extremes = hand_duplicate_extremes(output, counts)
    found: dict[str, list[int]] = {}
    if extremes["status"] != "verified":
        return found
    for values in _hand_arrangements(list(counts)):
        total = _hand_counter(output, values)
        for end in ("minimum", "maximum"):
            if end not in found and total == extremes[end]:
                found[end] = values
    return found


def audit_duplicate_bound_row(row: object, record: object = None) -> dict[str, Any]:
    """Check one duplicate-key bound row by hand against the record it describes.

    The record binds the row: its model and operation version, its stated tie rules, its
    observed count, and its inputs, from which the keys are rebuilt by hand and fingerprinted.
    Bounds and heap forced steps are recomputed; each attainment entry is a certificate
    recounted here (``recorded_input`` must be the rebuilt input, ``exhaustive_extremiser``
    the enumeration's first extremal arrangement); ends a derivation proves must carry one;
    an end without one must say ``not_attained_by_enumeration`` for n <= 8 and
    ``not_established`` above. Bounds must be labelled derived, never attained or exact.

    The audit cannot establish that the derivations are true: it recomputes the stated
    formulas and certificates, and for n <= 8 checks them against every arrangement.
    """
    if not isinstance(row, dict) or row.get("kind") != "duplicate_key_bounds":
        return _decision("rejected", "malformed")
    output = row.get("output")
    if output not in _DUPLICATE_WITNESSES:
        return _decision("rejected", "unsupported")
    if row.get("bound_version") != _DUPLICATE_BOUND_VERSION:
        return _decision("rejected", "unsupported")
    heap = output == "heap_sort_comparisons"
    if set(row) != (_DUPLICATE_ROW_FIELDS | _DUPLICATE_HEAP_FIELDS if heap else _DUPLICATE_ROW_FIELDS):
        return _decision("rejected", "malformed")
    model, version, stated = _DUPLICATE_RECORDS[output]
    if row["operation_version"] != version:
        return _decision("rejected", "unsupported")
    if row["tie_rule"] != _DUPLICATE_TIE_RULES[output]:
        return _decision("rejected", "inconsistent_metadata")
    if row["bound_status"] != {"minimum": "derived", "maximum": "derived"}:
        return _decision("rejected", "overstated")
    size, counts = row["input_size"], row["key_counts"]
    if type(size) is not int or not 2 <= size <= _SORTING_MAX_SIZE:
        return _decision("rejected", "malformed")
    if not isinstance(counts, list) or any(type(count) is not int or count < 1 for count in counts) or sum(counts) != size:
        return _decision("rejected", "malformed")
    if max(counts) < 2:
        return _decision("rejected", "inconsistent_metadata")
    multiset = _hand_multiset(counts)
    if row["multiset_fingerprint"] != canonical_fingerprint(multiset):
        return _decision("rejected", "reference_mismatch")
    if not isinstance(record, dict):
        return _decision("unverifiable", "missing_inputs")
    provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
    expected_provenance = _HEAP_PROVENANCE if heap else _SORTING_PROVENANCE
    if record.get("model") != model or any(provenance.get(key) != value for key, value in expected_provenance.items()):
        return _decision("rejected", "inconsistent_metadata")
    assumptions = record.get("assumptions")
    if not isinstance(assumptions, list) or tuple(assumptions[: len(stated)]) != stated:
        return _decision("rejected", "inconsistent_metadata")
    parsed = _sorting_inputs(record.get("inputs"))
    if parsed is None or parsed[3] is None:
        return _decision("unverifiable", "missing_inputs")
    rebuilt = hand_family_values(*parsed)
    if parsed[0] != size or sorted(rebuilt) != multiset or row["input_fingerprint"] != canonical_fingerprint(rebuilt):
        return _decision("rejected", "reference_mismatch")
    if row["distinct_key_bounds_applied"] is not False:
        return _decision("rejected", "overstated")
    bounds = hand_duplicate_bounds(output, counts)
    if any(type(row[end]) is not int or row[end] != bounds[end] for end in bounds):
        return _decision("rejected", "reference_mismatch")
    if heap and (row["shape_bounds"] != hand_heap_shape_bounds(size) or row["forced_steps"] != hand_heap_forced_steps(counts)):
        return _decision("rejected", "reference_mismatch")
    if heap:
        windows = row["forced_windows"]
        if not isinstance(windows, list) or any(
            not isinstance(window, dict)
            or set(window) != _DUPLICATE_WINDOW_FIELDS
            or any(type(value) is not int for key, value in window.items() if key not in _DUPLICATE_WINDOW_LISTS)
            or any(not isinstance(window[key], list) for key in _DUPLICATE_WINDOW_LISTS)
            or any(type(step) is not int for key in _DUPLICATE_WINDOW_LISTS for step in window[key])
            for window in windows
        ):
            return _decision("rejected", "malformed")
        runs = set(hand_heap_windows(counts))
        listed = [
            (
                window["high"], window["low"], window["copies"], window["path_positions"],
                *(tuple(window[key]) for key in _DUPLICATE_WINDOW_LISTS), window["charge"],
            )
            for window in windows
        ]
        if any(run not in runs for run in listed) or any(later[0] >= earlier[1] for earlier, later in zip(listed, listed[1:])):
            return _decision("rejected", "reference_mismatch")
        if sum(run[-1] for run in listed) != hand_heap_window_charge(counts):
            return _decision("rejected", "reference_mismatch")
        charges = row["run_charges"]
        if not isinstance(charges, list) or any(
            not isinstance(run, dict) or set(run) != _DUPLICATE_RUN_FIELDS or any(type(value) is not int for value in run.values())
            for run in charges
        ):
            return _decision("rejected", "malformed")
        if [(run["high"], run["low"], run["charge"]) for run in charges] != hand_heap_run_charges(counts):
            return _decision("rejected", "reference_mismatch")
        if sum(run["charge"] for run in charges) != bounds["minimum"] - hand_heap_shape_bounds(size)["minimum"]:
            return _decision("rejected", "reference_mismatch")
    observed = row["observed"]
    counts_recorded = record.get("counts") if isinstance(record.get("counts"), dict) else {}
    if counts_recorded.get(output) != observed:
        return _decision("rejected", "reference_mismatch")
    if isinstance(observed, bool) or not isinstance(observed, int):
        return _decision("rejected", "missing_metric")
    flags = {
        "observed_within_bounds": bounds["minimum"] <= observed <= bounds["maximum"],
        "observed_attains_minimum": observed == bounds["minimum"],
        "observed_attains_maximum": observed == bounds["maximum"],
    }
    if any(row[key] is not value for key, value in flags.items()):
        return _decision("rejected", "inconsistent_metadata")
    attainment, status = row["attainment"], row["attainment_status"]
    if not isinstance(attainment, dict) or set(attainment) != set(bounds) or not isinstance(status, dict) or set(status) != set(bounds):
        return _decision("rejected", "malformed")
    enumerated = size <= MAX_EXHAUSTIVE_SIZE
    expected = hand_duplicate_extremes(output, tuple(counts))
    for end, entry in attainment.items():
        if entry is None:
            if (output, end) in _DUPLICATE_PROVEN:
                return _decision("rejected", "inconsistent_metadata")
            if status[end] == "attained":
                return _decision("rejected", "overstated")
            if enumerated and expected[end] == bounds[end]:
                return _decision("rejected", "inconsistent_metadata")
            if status[end] != ("not_attained_by_enumeration" if enumerated else "not_established"):
                return _decision("rejected", "inconsistent_metadata")
            continue
        if status[end] != "attained":
            return _decision("rejected", "inconsistent_metadata")
        if not isinstance(entry, dict) or set(entry) != _HEAP_WITNESS_FIELDS:
            return _decision("rejected", "malformed")
        if entry["witness"] not in (_DUPLICATE_WITNESSES[output][end], "recorded_input", "exhaustive_extremiser"):
            return _decision("rejected", "malformed")
        values = entry["values"]
        if not isinstance(values, list) or any(type(value) is not int for value in values) or sorted(values) != multiset:
            return _decision("rejected", "reference_mismatch")
        if entry["witness"] == "recorded_input" and values != rebuilt:
            return _decision("rejected", "reference_mismatch")
        if entry["witness"] == _DUPLICATE_WITNESSES[output][end] and values != _hand_construction(entry["witness"], multiset):
            return _decision("rejected", "reference_mismatch")
        if entry["witness"] == "exhaustive_extremiser" and (
            not enumerated or values != hand_duplicate_extremisers(output, tuple(counts)).get(end)
        ):
            return _decision("rejected", "reference_mismatch")
        recount = _hand_counter(output, values)
        if recount is None or entry["witness_fingerprint"] != canonical_fingerprint(values):
            return _decision("rejected", "reference_mismatch")
        if type(entry["witness_comparisons"]) is not int or entry["witness_comparisons"] != recount:
            return _decision("rejected", "reference_mismatch")
        if entry["equals_bound"] is not True or recount != bounds[end]:
            return _decision("rejected", "overstated")
    finite, attained = row["finite_verification"], row["finite_bound_attainment"]
    if canonical_fingerprint(finite) != canonical_fingerprint(expected):
        return _decision("rejected", "overstated" if size > MAX_EXHAUSTIVE_SIZE else "reference_mismatch")
    if size > MAX_EXHAUSTIVE_SIZE:
        return _decision("matched", None) if attained is None else _decision("rejected", "overstated")
    reached = {end: expected[end] == bounds[end] for end in bounds}
    if canonical_fingerprint(attained) != canonical_fingerprint(reached):
        return _decision("rejected", "overstated")
    return _decision("matched", None)


_CLAIM_VERSIONS = ("d2.13", "d2.14", "d2.15")
_CLAIM_MAX_SIZE = 64
_CLAIM_PROOF_FIELDS = frozenset({"proof", "proof_audit", "evidence_types"})
_CLAIM_EVIDENCE_TYPES = (
    "derived_bound_per_size",
    "recounted_witness",
    "exhaustive_enumeration",
    "checked_derivation",
    "recurrence_derivation",
)
_CLAIM_RECURRENCE_LIMITATION = (
    "A recurrence derivation uses only the registered merge sort recurrence and its derived status; agreement of that "
    f"recurrence with the bound function is checked for n <= {_CLAIM_MAX_SIZE}, and no person has reviewed either."
)
_CLAIM_PROOF_LIMITATIONS = [
    "A checked derivation applies only its listed rules to a derived bound; it keeps that bound's derived status "
    "and is not a human-reviewed proof.",
    f"For a domain without an upper end, per-size checks cover n <= {_CLAIM_MAX_SIZE} only; "
    "only a checked derivation covers every n.",
]
_CLAIM_FIELDS = frozenset(
    {
        "kind", "version", "claim", "statement", "canonical_formula", "outcome", "established", "bound_reference",
        "assumptions", "domain", "search", "sizes", "reasons", "limitations", "provenance", "fingerprint",
    }
)
_CLAIM_SIZE_FIELDS = frozenset(
    {"n", "key_counts", "formula_value", "formula_approx", "bounds", "bound_signs", "bound_decision", "search", "witness", "status"}
)
_CLAIM_WITNESS_FIELDS = frozenset({"source", "values", "fingerprint", "count", "recount", "recount_matches"})
_CLAIM_CONSTRUCTIONS = ("sorted", "non_increasing", "merge_interleaved")
_CLAIM_LIMITATIONS = [
    "Derived bounds follow from stated derivations checked by an independent recount; no person has reviewed them.",
    "The claim is checked only for the integers n in its stated range; nothing is inferred outside it.",
    f"Exhaustive enumeration covers n <= {MAX_EXHAUSTIVE_SIZE} only; for larger n only the named constructions are tried, "
    "so a false claim can remain not established.",
]
# (quantity, repeated keys) -> derived bound source and version the claim must be compared against.
_CLAIM_SOURCES = {
    ("insertion_sort_comparisons", False): ("comparison_bounds", "d2.1"),
    ("merge_sort_comparisons", False): ("comparison_bounds", "d2.1"),
    ("heap_sort_comparisons", False): ("heap_comparison_bounds", "d2.6"),
    ("insertion_sort_comparisons", True): ("duplicate_key_bounds", "d2.1"),
    ("merge_sort_comparisons", True): ("duplicate_key_bounds", "d2.1"),
    ("heap_sort_comparisons", True): ("heap_key_bounds", _DUPLICATE_BOUND_VERSION),
}


def _hand_formula(node: Any, size: int) -> Any:
    """The formula at n = size in 60-digit arithmetic, walked here rather than through SymPy."""
    import mpmath
    from science.expressions import Bin, Call, Num, Var

    if isinstance(node, Num):
        return mpmath.mpf(node.value.numerator) / node.value.denominator
    if isinstance(node, Var):
        return mpmath.mpf(size)
    if isinstance(node, Call):
        return getattr(mpmath, node.name)(_hand_formula(node.arg, size))
    if isinstance(node, Bin):
        left, right = _hand_formula(node.left, size), _hand_formula(node.right, size)
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            return left / right
        return mpmath.power(left, right)
    raise ValueError("unsupported node")


def _hand_rational(node: Any, size: int) -> Fraction | None:
    """The formula at n = size as an exact fraction, or None once an irrational step appears."""
    from science.expressions import Bin, Num, Var

    if isinstance(node, Num):
        return node.value
    if isinstance(node, Var):
        return Fraction(size)
    if not isinstance(node, Bin):
        return None
    left, right = _hand_rational(node.left, size), _hand_rational(node.right, size)
    if left is None or right is None:
        return None
    if node.op == "+":
        return left + right
    if node.op == "-":
        return left - right
    if node.op == "*":
        return left * right
    if node.op == "/":
        return left / right
    return left ** int(right) if right.denominator == 1 else None


def _hand_claim_sign(count: int, node: Any, size: int) -> str:
    """Exact for rational formulas; otherwise below/above when 60 digits separate count from the formula,
    and a tie is equal only if SymPy proves it."""
    import mpmath
    import sympy
    from science.expressions import to_sympy

    rational = _hand_rational(node, size)
    if rational is not None:
        return "above" if count > rational else "below" if count < rational else "equal"
    with mpmath.workdps(60):
        value = _hand_formula(node, size)
        if not isinstance(value, mpmath.mpf):
            return "undecided"
        difference = mpmath.mpf(count) - value
        if abs(difference) > mpmath.mpf("1e-40") * max(1, abs(value)):
            return "above" if difference > 0 else "below"
    exact = sympy.Integer(count) - to_sympy(node).subs(sympy.Symbol("n", real=True), sympy.Integer(size))
    return "equal" if sympy.simplify(exact) == 0 else "undecided"


def _hand_violates(relation: str, sign: str) -> bool:
    if relation == "<=":
        return sign == "above"
    if relation == ">=":
        return sign == "below"
    return sign in ("above", "below")


def _hand_holds(relation: str, sign: str) -> bool:
    if relation == "<=":
        return sign in ("below", "equal")
    if relation == ">=":
        return sign in ("above", "equal")
    return sign == "equal"


def _hand_claim_size(claim: Any, node: Any, entry: object) -> str | None:
    """The rejection code for one recorded size, or None when every part recomputes."""
    import mpmath
    import sympy
    from science.expressions import to_sympy

    if not isinstance(entry, dict) or set(entry) != _CLAIM_SIZE_FIELDS or type(entry["n"]) is not int:
        return "invalid_record"
    size, relation, quantity = entry["n"], claim.relation, claim.quantity
    group = claim.key_repeat or 1
    counts = [group] * (size // group) + ([size % group] if size % group else [])
    if entry["key_counts"] != counts:
        return "reference_mismatch"
    if claim.key_repeat is None:
        bounds = hand_heap_bounds(size) if quantity == "heap_sort_comparisons" else hand_comparison_bounds(size)[quantity]
    else:
        bounds = hand_duplicate_bounds(quantity, counts)
    if entry["bounds"] != bounds:
        return "reference_mismatch"
    exact = to_sympy(node).subs(sympy.Symbol("n", real=True), sympy.Integer(size))
    if entry["formula_value"] != str(exact):
        return "reference_mismatch"
    with mpmath.workdps(60):
        approx = _hand_formula(node, size)
        try:
            recorded = mpmath.mpf(entry["formula_approx"])
        except (TypeError, ValueError):
            return "invalid_record"
        if abs(recorded - approx) > mpmath.mpf("1e-9") * max(1, abs(approx)):
            return "reference_mismatch"
    signs = {end: _hand_claim_sign(bounds[end], node, size) for end in ("minimum", "maximum")}
    if entry["bound_signs"] != signs:
        return "reference_mismatch"
    low, high = signs["minimum"], signs["maximum"]
    if relation == "<=":
        decision = "contradicted" if low == "above" else "implied" if _hand_holds("<=", high) else "undecided"
    elif relation == ">=":
        decision = "contradicted" if high == "below" else "implied" if _hand_holds(">=", low) else "undecided"
    elif low == "above" or high == "below":
        decision = "contradicted"
    else:
        decision = "implied" if bounds["minimum"] == bounds["maximum"] and low == "equal" else "undecided"
    if entry["bound_decision"] != decision:
        return "overstated"

    multiset = _hand_multiset(counts)
    search = entry["search"]
    if not isinstance(search, dict):
        return "invalid_record"
    candidates: list[tuple[str, list[int], int]] = []
    if size <= MAX_EXHAUSTIVE_SIZE:
        extremes = hand_duplicate_extremes(quantity, tuple(counts))
        arrangements = math.factorial(size)
        for count in counts:
            arrangements //= math.factorial(count)
        expected = {
            "method": "exhaustive_multiset_arrangements",
            "arrangements": arrangements,
            "minimum": extremes["minimum"],
            "maximum": extremes["maximum"],
            "signs": {end: _hand_claim_sign(extremes[end], node, size) for end in ("minimum", "maximum")},
        }
        if canonical_fingerprint(search) != canonical_fingerprint(expected):
            return "overstated"
        extremisers = hand_duplicate_extremisers(quantity, tuple(counts))
        candidates = [(f"exhaustive_{end}", extremisers[end], extremes[end]) for end in ("maximum", "minimum")]
    else:
        built = {name: _hand_construction(name, multiset) for name in _CLAIM_CONSTRUCTIONS}
        tallies = {name: _hand_counter(quantity, values) for name, values in built.items()}
        expected = {
            "method": "named_constructions",
            "counts": tallies,
            "signs": {name: _hand_claim_sign(count, node, size) for name, count in tallies.items()},  # type: ignore[arg-type]
        }
        if canonical_fingerprint(search) != canonical_fingerprint(expected):
            return "overstated"
        candidates = [(name, built[name], tallies[name]) for name in _CLAIM_CONSTRUCTIONS]  # type: ignore[misc]
    chosen = next(((name, values, count) for name, values, count in candidates if _hand_violates(relation, _hand_claim_sign(count, node, size))), None)

    witness = entry["witness"]
    if (witness is None) != (chosen is None):
        return "overstated"
    refuted = False
    if witness is not None and chosen is not None:
        if not isinstance(witness, dict) or set(witness) != _CLAIM_WITNESS_FIELDS or witness["source"] != chosen[0]:
            return "reference_mismatch"
        values = witness["values"]
        if not isinstance(values, list) or sorted(values) != multiset or values != chosen[1]:
            return "reference_mismatch"
        recount = _hand_counter(quantity, values)
        if witness["fingerprint"] != canonical_fingerprint(values) or recount != chosen[2]:
            return "reference_mismatch"
        if witness["count"] != recount or witness["recount"] != recount or witness["recount_matches"] is not True:
            return "reference_mismatch"
        refuted = True
    if decision == "contradicted":
        status = "contradicted"
    elif refuted:
        status = "refuted"
    elif decision == "implied":
        status = "implied"
    elif size <= MAX_EXHAUSTIVE_SIZE and all(_hand_holds(relation, sign) for sign in expected["signs"].values()):
        status = "enumerated"
    else:
        status = "open"
    return None if entry["status"] == status else "overstated"


_PROOF_VERSIONS = ("d2.14", "d2.15")
_PROOF_FIELDS = frozenset(
    {
        "kind", "version", "claim_fingerprint", "obligation", "bound", "steps", "status", "conclusion",
        "evidence_type", "human_reviewed", "limitations", "fingerprint",
    }
)
_PROOF_STEP_FIELDS = frozenset({"step_id", "rule", "status", "reason", "polynomial"})
_PROOF_MAX_DEGREE = 12
_PROOF_ALL_N = frozenset({"shifted_nonnegative_coefficients", "induction", "split_domain"})
# Closed forms read off the derivations: insertion sort makes between n - 1 and n(n-1)/2 comparisons on n distinct
# keys, and at least n - 1 on any multiset (n >= 1). Merge and heap bounds have no closed form here.
_PROOF_BOUND_FORMS = {
    ("insertion_sort_comparisons", False): {"minimum": "n - 1", "maximum": "n*(n-1)/2"},
    ("insertion_sort_comparisons", True): {"minimum": "n - 1"},
}
_PROOF_LIMITATIONS = [
    "A checked derivation applies only the listed rules, by exact polynomial arithmetic, to a derived bound; "
    "it keeps that bound's derived status and is not a human-reviewed proof.",
    "Only polynomial claims and bounds with a closed polynomial form are supported; merge sort and heap sort bounds "
    "are recurrences or searches here, so their derivations fail closed.",
]
_PROOF_RECURRENCE_LIMITATIONS = [
    _PROOF_LIMITATIONS[0],
    "Only polynomial claims are supported. Insertion sort bounds enter as closed forms; merge sort bounds only through "
    "their registered halving recurrence, by strong induction over even and odd sizes; heap sort bounds, other "
    "recurrences, and logarithmic closed forms fail closed.",
    "A registered recurrence restates a derived per-size bound; its derivation from the operation is not human-reviewed.",
]
_PROOF_RECURRENCE_ASSUMPTIONS = [
    "n_is_positive_integer",
    "split_floor_half_then_ceil_half",
    "merge_cost_between_p_and_p_plus_q_minus_1",
    "halves_sorted_independently",
    "registered_operation_version",
]
# Merge sort splits n into n // 2 and n - n // 2, and a merge of sizes p <= q makes between p and p + q - 1
# comparisons, so the per-size maximum adds n - 1 and the minimum adds n // 2 (= h) to the halves' values; both are 0 at 1.
_PROOF_RECURRENCE_COSTS = {
    ("merge_sort_comparisons", "maximum"): "n - 1",
    ("merge_sort_comparisons", "minimum"): "h",
}


def _proof_degree(node: Any, names: tuple[str, ...] = ("n",)) -> int | None:
    """An upper bound on the total degree in ``names``, or None when the node is not such a polynomial."""
    from science.expressions import Bin, Num, Var

    if isinstance(node, Num):
        return 0
    if isinstance(node, Var):
        return 1 if node.name in names else None
    if not isinstance(node, Bin):
        return None
    left, right = _proof_degree(node.left, names), _proof_degree(node.right, names)
    if left is None or right is None:
        return None
    if node.op in ("+", "-"):
        degree = max(left, right)
    elif node.op == "*":
        degree = left + right
    elif node.op == "/":
        if right != 0 or _hand_rational(node.right, 0) == 0:
            return None
        degree = left
    else:
        exponent = _hand_rational(node.right, 0) if right == 0 else None
        if exponent is None or exponent.denominator != 1 or exponent < 0:
            return None
        degree = left * int(exponent)
    return degree if degree <= _PROOF_MAX_DEGREE else None


def _proof_side(text: str) -> tuple[int, Any] | None:
    from science.expressions import parse_expression

    node = parse_expression(text)
    degree = _proof_degree(node)
    if degree is None:
        return None
    return degree, lambda x: _hand_rational(node, x)


def _proof_gap(step: dict[str, Any]) -> tuple[int, Any] | None:
    """right - left for <=, left - right otherwise, as (degree bound, exact value function)."""
    left, right = _proof_side(step["left"]), _proof_side(step["right"])
    if left is None or right is None:
        return None
    first, second = (right, left) if step["relation"] == "<=" else (left, right)
    return max(first[0], second[0]), lambda x: first[1](x) - second[1](x)


def _proof_same(a: tuple[int, Any], b: tuple[int, Any]) -> bool:
    """Two polynomials of degree at most d agree everywhere iff they agree at d + 1 points."""
    return all(a[1](x) == b[1](x) for x in range(max(a[0], b[0]) + 1))


def _proof_coefficients(side: tuple[int, Any], offset: int = 0) -> list[Fraction]:
    """Coefficients of x -> p(offset + x), solved exactly from its values at x = 0..d."""
    degree, value = side
    rows = [[Fraction(x) ** power for power in range(degree + 1)] + [value(offset + x)] for x in range(degree + 1)]
    for column in range(degree + 1):
        pivot = next(row for row in range(column, degree + 1) if rows[row][column] != 0)
        rows[column], rows[pivot] = rows[pivot], rows[column]
        for row in range(degree + 1):
            if row != column and rows[row][column] != 0:
                factor = rows[row][column] / rows[column][column]
                rows[row] = [a - factor * b for a, b in zip(rows[row], rows[column])]
    coefficients = [rows[power][-1] / rows[power][power] for power in range(degree + 1)]
    while coefficients and coefficients[-1] == 0:
        coefficients.pop()
    return coefficients


@lru_cache(maxsize=None)
def _proof_forms_consistent() -> bool:
    """The closed forms agree with the hand bounds for n = 1..64 (a guard against drift, not a proof of the forms)."""
    for (quantity, repeated), forms in _PROOF_BOUND_FORMS.items():
        for end, text in forms.items():
            side = _proof_side(text)
            for size in range(1, _CLAIM_MAX_SIZE + 1):
                if repeated:
                    expected = hand_duplicate_bounds(quantity, [2] * (size // 2) + [size % 2] * (size % 2))[end]
                else:
                    expected = hand_comparison_bounds(size)[quantity][end]
                if side is None or side[1](size) != expected:
                    return False
    return True


def _proof_value(node: Any, env: dict[str, int]) -> Fraction | None:
    """The node's exact value with each variable taken from ``env``; None outside rational arithmetic."""
    from science.expressions import Bin, Num, Var

    if isinstance(node, Num):
        return node.value
    if isinstance(node, Var):
        return Fraction(env[node.name]) if node.name in env else None
    if not isinstance(node, Bin):
        return None
    left, right = _proof_value(node.left, env), _proof_value(node.right, env)
    if left is None or right is None:
        return None
    if node.op == "+":
        return left + right
    if node.op == "-":
        return left - right
    if node.op == "*":
        return left * right
    if node.op == "/":
        return None if right == 0 else left / right
    return left ** int(right) if right.denominator == 1 and right >= 0 else None


def _proof_registered_recurrence(quantity: str, end: str) -> dict[str, Any] | None:
    cost = _PROOF_RECURRENCE_COSTS.get((quantity, end))
    if cost is None:
        return None
    _, operation_version, _ = _DUPLICATE_RECORDS[quantity]
    return {
        "form": "halving",
        "quantity": quantity,
        "end": end,
        "base_size": 1,
        "base_value": "0",
        "subproblems": ["floor_half", "ceil_half"],
        "cost": cost,
        "operation_version": operation_version,
        "tie_rule": _DUPLICATE_TIE_RULES[quantity],
        "assumptions": list(_PROOF_RECURRENCE_ASSUMPTIONS),
    }


def _proof_recurrence_table(spec: dict[str, Any], top: int) -> list[Fraction] | None:
    """T(1..top) bottom-up (index 0 unused), evaluating the cost at (n, n // 2) directly."""
    from science.expressions import parse_expression

    base, cost = _proof_value(parse_expression(spec["base_value"]), {}), parse_expression(spec["cost"])
    if base is None:
        return None
    table = [Fraction(0), base]
    while len(table) <= top:
        size = len(table)
        term = _proof_value(cost, {"n": size, "h": size // 2})
        if term is None:
            return None
        table.append(table[size // 2] + table[(size + 1) // 2] + term)
    return table


def _proof_recurrence_context(claim: Any, obligation: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(expected record entry, context for the recurrence rules) for the obligation's recurrence, if any."""
    from science.expressions import parse_expression

    spec = obligation.get("recurrence")
    if spec is None:
        return None, None
    registered_spec = _proof_registered_recurrence(spec["quantity"], spec["end"])
    registered = registered_spec is not None and canonical_fingerprint(spec) == canonical_fingerprint(registered_spec)
    table = _proof_recurrence_table(spec, _CLAIM_MAX_SIZE) if registered else None
    agrees = False
    if table is not None:
        agrees = True
        for size in range(1, _CLAIM_MAX_SIZE + 1):
            if claim.key_repeat is None:
                expected = hand_comparison_bounds(size)[spec["quantity"]][spec["end"]]
            else:
                group = claim.key_repeat
                counts = [group] * (size // group) + ([size % group] if size % group else [])
                expected = hand_duplicate_bounds(spec["quantity"], counts)[spec["end"]]
            agrees = agrees and table[size] == expected
    entry = {"spec": spec, "registered": registered, "agrees_with_bound": agrees, "status": "derived", "human_reviewed": False}
    cost = parse_expression(spec["cost"])
    context = {
        "end": spec["end"] if agrees else None,
        "table": table,
        "cost": cost,
        "cost_degree": _proof_degree(cost, ("n", "h")),
    }
    return entry, context


def _proof_recurrence_outcome(
    step: dict[str, Any], obligation: dict[str, Any], applicable: str, context: dict[str, Any] | None,
    by_id: dict[str, dict[str, Any]],
) -> tuple[bool, list[Fraction] | None]:
    right = _proof_side(step["right"])
    if right is None:
        return False, None
    coefficients = _proof_coefficients(right)
    end = "maximum" if step["relation"] == "<=" else "minimum"
    if obligation["bound_reference"] != applicable or context is None or context["end"] != end:
        return False, coefficients
    sign = 1 if step["relation"] == "<=" else -1
    if step["rule"] == "recurrence_base_cases":
        points = step["points"]
        if points != list(range(1, len(points) + 1)):
            return False, coefficients
        table = context["table"]
        return all(sign * (right[1](p) - table[p]) >= 0 for p in points), coefficients
    if len(step["uses"]) != 3 or step["domain_low"] != 1 or context["cost_degree"] is None:
        return False, coefficients
    base, even, odd = (by_id[used] for used in step["uses"])
    base_right = _proof_side(base["right"])
    if base["rule"] != "recurrence_base_cases" or base["relation"] != step["relation"] or base_right is None:
        return False, coefficients
    if not _proof_same(right, base_right):
        return False, coefficients
    first = len(base["points"]) + 1
    bound, cost = right[1], context["cost"]
    degree = max(right[0], context["cost_degree"])

    def even_need(m: int) -> Fraction:
        return sign * (bound(2 * m) - bound(m) - bound(m) - _proof_value(cost, {"n": 2 * m, "h": m}))

    def odd_need(m: int) -> Fraction:
        return sign * (bound(2 * m + 1) - bound(m) - bound(m + 1) - _proof_value(cost, {"n": 2 * m + 1, "h": m}))

    cases = ((even, even_need, max(1, -(-first // 2))), (odd, odd_need, max(1, -(-(first - 1) // 2))))
    for case, need, start in cases:
        gap = _proof_gap(case)
        if case["rule"] not in _PROOF_ALL_N or case["domain_low"] > start or gap is None:
            return False, coefficients
        if not _proof_same(gap, (degree, need)):
            return False, coefficients
    return True, coefficients


def _proof_step_outcome(
    step: dict[str, Any], claim: Any, obligation: dict[str, Any], applicable: str, forms: dict[str, str],
    status: dict[str, str], by_id: dict[str, dict[str, Any]], context: dict[str, Any] | None = None,
) -> tuple[bool, list[Fraction] | None]:
    """(holds, coefficients) for one step, recomputed by evaluation; coefficients None when not computed."""
    if any(status[used] != "checked" for used in step["uses"]):
        return False, None
    rule = step["rule"]
    if rule in ("recurrence_base_cases", "recurrence_induction"):
        return _proof_recurrence_outcome(step, obligation, applicable, context, by_id)
    if rule in ("derived_bound", "conclude_claim"):
        right = _proof_side(step["right"])
        if right is None:
            return False, None
        coefficients = _proof_coefficients(right)
        if rule == "derived_bound":
            form = forms.get("maximum" if step["relation"] == "<=" else "minimum")
            form_side = _proof_side(form) if form is not None else None
            holds = (
                obligation["bound_reference"] == applicable
                and form_side is not None
                and _proof_same(right, form_side)
                and step["domain_low"] >= 1
            )
            return holds, coefficients
        formula = _proof_side(claim.formula)
        if claim.relation not in ("<=", ">=") or step["relation"] != claim.relation or formula is None:
            return False, coefficients
        if not _proof_same(right, formula) or step["domain_low"] != claim.low or len(step["uses"]) != 2:
            return False, coefficients
        bound_step, gap_step = by_id[step["uses"][0]], by_id[step["uses"][1]]
        bound = _proof_side(bound_step["right"])
        gap = _proof_gap(gap_step)
        if bound_step["rule"] not in ("derived_bound", "recurrence_induction"):
            return False, coefficients
        if bound_step["relation"] != claim.relation or bound_step["domain_low"] > claim.low:
            return False, coefficients
        if bound is None or gap is None or gap_step["rule"] not in _PROOF_ALL_N or gap_step["domain_low"] > claim.low:
            return False, coefficients
        first, second = (formula, bound) if claim.relation == "<=" else (bound, formula)
        needed = (max(first[0], second[0]), lambda x: first[1](x) - second[1](x))
        return _proof_same(gap, needed), coefficients

    gap = _proof_gap(step)
    if gap is None:
        return False, None
    coefficients = _proof_coefficients(gap)
    low = step["domain_low"]
    if rule == "rational_identity":
        return coefficients == [], coefficients
    if rule == "base_cases":
        return all((gap[1](p) == 0) if step["relation"] == "=" else gap[1](p) >= 0 for p in step["points"]), coefficients
    if rule == "shifted_nonnegative_coefficients":
        return all(c >= 0 for c in _proof_coefficients(gap, low)), coefficients
    if len(step["uses"]) != 2:
        return False, coefficients
    first, second = by_id[step["uses"][0]], by_id[step["uses"][1]]
    first_gap, second_gap = _proof_gap(first), _proof_gap(second)
    if first_gap is None or second_gap is None or first["rule"] != "base_cases" or first["relation"] == "=":
        return False, coefficients
    if not _proof_same(first_gap, gap) or second["rule"] not in _PROOF_ALL_N:
        return False, coefficients
    if rule == "induction":
        rise = (gap[0], lambda x: gap[1](x + 1) - gap[1](x))
        holds = low in first["points"] and second["domain_low"] <= low and _proof_same(second_gap, rise)
        return holds, coefficients
    holds = (
        second["domain_low"] > low
        and _proof_same(second_gap, gap)
        and set(range(low, second["domain_low"])) <= set(first["points"])
    )
    return holds, coefficients


def audit_proof_record(record: object, claim: Any) -> dict[str, Any]:
    """Recheck a proof record without the proof checker.

    Identities are decided by exact evaluation at d + 1 points (d a degree bound computed
    here), shifted coefficients by solving for them from values, and induction transitions by
    comparing g(x + 1) - g(x) with the stated difference. A recurrence is rebuilt from this
    module's own table, evaluated bottom-up, compared with the hand bounds for n <= 64, and its
    even and odd case gaps are evaluated from B and the cost at (2m, m) and (2m + 1, m). The
    expression parser is shared with production; SymPy is not used. Passing does not make the
    proof human-reviewed.
    """
    if not isinstance(record, dict) or set(record) - {"recurrence"} != _PROOF_FIELDS:
        return _decision("rejected", "invalid_record")
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    if record["fingerprint"] != canonical_fingerprint(body):
        return _decision("rejected", "fingerprint_mismatch")
    version = record["version"]
    legacy = version == "d2.14"
    if (
        record["kind"] != "proof_record"
        or version not in _PROOF_VERSIONS
        or record["evidence_type"] != "checked_derivation"
        or record["human_reviewed"] is not False
        or record["limitations"] != (_PROOF_LIMITATIONS if legacy else _PROOF_RECURRENCE_LIMITATIONS)
    ):
        return _decision("rejected", "overstated")
    if ("recurrence" in record) == legacy:
        return _decision("rejected", "invalid_record")
    if claim.proof is None or (legacy and claim.proof.recurrence is not None):
        return _decision("rejected", "invalid_claim")
    claim_body = claim.model_dump()
    obligation = claim_body.pop("proof")
    if record["claim_fingerprint"] != canonical_fingerprint(claim_body):
        return _decision("rejected", "reference_mismatch")
    if canonical_fingerprint(record["obligation"]) != canonical_fingerprint(obligation):
        return _decision("rejected", "reference_mismatch")
    if sorted(obligation["assumptions"]) != sorted(
        ["n_is_integer", "n_at_least_domain_low", "keys_as_claimed", "registered_operation_version", "derived_bound_as_stated"]
    ):
        return _decision("rejected", "invalid_claim")
    if (obligation["domain_low"], obligation["domain_high"]) != (claim.low, claim.high):
        return _decision("rejected", "invalid_claim")
    source, bound_version = _CLAIM_SOURCES[(claim.quantity, claim.key_repeat is not None)]
    applicable = f"{source}@{bound_version}"
    forms = dict(_PROOF_BOUND_FORMS.get((claim.quantity, claim.key_repeat is not None), {}))
    expected_bound = {
        "reference": obligation["bound_reference"],
        "applicable": applicable,
        "status": "derived",
        "human_reviewed": False,
        "symbolic_forms": forms,
    }
    if canonical_fingerprint(record["bound"]) != canonical_fingerprint(expected_bound) or not _proof_forms_consistent():
        return _decision("rejected", "overstated")
    expected_recurrence, context = _proof_recurrence_context(claim, obligation)
    if not legacy and canonical_fingerprint(record["recurrence"]) != canonical_fingerprint(expected_recurrence):
        return _decision("rejected", "overstated")

    steps = obligation["steps"]
    seen: set[str] = set()
    for step in steps:
        if step["step_id"] in seen or not set(step["uses"]) <= seen or step["rule"] not in obligation["rules"]:
            return _decision("rejected", "invalid_claim")
        seen.add(step["step_id"])
    if not steps or steps[-1]["rule"] != "conclude_claim" or [s["rule"] for s in steps].count("conclude_claim") != 1:
        return _decision("rejected", "invalid_claim")
    recurrence_rules = any(s["rule"] in ("recurrence_base_cases", "recurrence_induction") for s in steps)
    if recurrence_rules != (obligation.get("recurrence") is not None):
        return _decision("rejected", "invalid_claim")
    recorded = record["steps"]
    if not isinstance(recorded, list) or len(recorded) != len(steps):
        return _decision("rejected", "invalid_record")
    by_id = {step["step_id"]: step for step in steps}
    status: dict[str, str] = {}
    for step, entry in zip(steps, recorded):
        if not isinstance(entry, dict) or set(entry) != _PROOF_STEP_FIELDS:
            return _decision("rejected", "invalid_record")
        if entry["step_id"] != step["step_id"] or entry["rule"] != step["rule"]:
            return _decision("rejected", "reference_mismatch")
        holds, coefficients = _proof_step_outcome(step, claim, obligation, applicable, forms, status, by_id, context)
        status[step["step_id"]] = "checked" if holds else "failed"
        if entry["status"] != status[step["step_id"]] or (entry["reason"] == "checked") != holds:
            return _decision("rejected", "overstated")
        if entry["polynomial"] != (None if coefficients is None else [str(c) for c in coefficients]):
            return _decision("rejected", "reference_mismatch")
    checked = all(value == "checked" for value in status.values())
    if record["status"] != ("checked" if checked else "failed"):
        return _decision("rejected", "overstated")
    domain = f"n >= {claim.low}" if claim.high is None else f"{claim.low} <= n <= {claim.high}"
    conclusion = (
        f"For every integer {domain} and every arrangement: {claim.quantity} {claim.relation} {claim.formula}, "
        "by a checked derivation from a derived bound (not human-reviewed)."
    )
    if record["conclusion"] != (conclusion if checked else None):
        return _decision("rejected", "overstated")
    return _decision("matched", None)


def audit_claim_check(record: object) -> dict[str, Any]:
    """Recheck a claim-check record without the checker: schema, bound identity, every size, witness, outcome.

    Bounds are recomputed by hand, counts by the hand counters, enumeration by the hand
    arrangement walk, and the formula in 60-digit arithmetic. A derived bound stays derived:
    a record that marks the claim established or the bound human-reviewed is rejected.
    """
    from pydantic import ValidationError

    from agents.research_schemas import HypothesisClaim
    from science.expressions import canonical, parse_expression, to_sympy

    if not isinstance(record, dict) or set(record) - _CLAIM_PROOF_FIELDS != _CLAIM_FIELDS:
        return _decision("rejected", "invalid_record")
    version = record["version"]
    legacy = version == "d2.13"
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    if record["fingerprint"] != canonical_fingerprint(body):
        return _decision("rejected", "fingerprint_mismatch")
    if record["kind"] != "claim_check" or record["established"] is not False or version not in _CLAIM_VERSIONS:
        return _decision("rejected", "overstated")
    if set(record) != (_CLAIM_FIELDS if legacy else _CLAIM_FIELDS | _CLAIM_PROOF_FIELDS):
        return _decision("rejected", "invalid_record")
    try:
        claim = HypothesisClaim.model_validate(record["claim"])
    except (ValidationError, TypeError):
        return _decision("rejected", "invalid_claim")
    if canonical_fingerprint(claim.model_dump()) != canonical_fingerprint(record["claim"]):
        return _decision("rejected", "invalid_claim")
    if legacy and (claim.high is None or claim.proof is not None):
        return _decision("rejected", "invalid_claim")
    if version == "d2.14" and claim.proof is not None and claim.proof.recurrence is not None:
        return _decision("rejected", "invalid_claim")
    node = parse_expression(claim.formula)
    if record["canonical_formula"] != str(canonical(to_sympy(node))):  # type: ignore[arg-type]
        return _decision("rejected", "reference_mismatch")
    keys = "n distinct keys" if claim.key_repeat is None else f"keys v // {claim.key_repeat} for v in 0..n-1"
    scope = f"n >= {claim.low}" if claim.high is None else f"n in [{claim.low}, {claim.high}]"
    statement = f"For every integer {scope} and every arrangement of {keys}: {claim.quantity} {claim.relation} {claim.formula}."
    if record["statement"] != statement:
        return _decision("rejected", "reference_mismatch")

    source, bound_version = _CLAIM_SOURCES[(claim.quantity, claim.key_repeat is not None)]
    reference = f"{source}@{bound_version}"
    applies = claim.reference is None or claim.reference == reference
    expected_reference = {
        "reference": reference,
        "source": source,
        "version": bound_version,
        "status": "derived",
        "human_reviewed": False,
        "applies": applies,
    }
    if canonical_fingerprint(record["bound_reference"]) != canonical_fingerprint(expected_reference):
        return _decision("rejected", "overstated")
    _, operation_version, _ = _DUPLICATE_RECORDS[claim.quantity]
    tie_rule = _DUPLICATE_TIE_RULES[claim.quantity]
    assumptions = [
        "Keys are n distinct values; every one of the n! orders is an input."
        if claim.key_repeat is None
        else f"Keys are v // {claim.key_repeat} for v in 0..n-1; every distinct arrangement of that multiset is an input.",
        f"Comparisons are counted by the registered operation at version {operation_version}.",
        f"Tie rule: {tie_rule}.",
    ]
    provenance = {"checker_version": version, "operation_version": operation_version, "bound_version": bound_version, "tie_rule": tie_rule}
    domain = {"variable": "n", "low": claim.low, "high": claim.high, "integers": True}
    if record["assumptions"] != assumptions or record["provenance"] != provenance or record["domain"] != domain:
        return _decision("rejected", "reference_mismatch")
    limitations = _CLAIM_LIMITATIONS if legacy else _CLAIM_LIMITATIONS + _CLAIM_PROOF_LIMITATIONS
    if version not in ("d2.13", "d2.14"):
        limitations = limitations + [_CLAIM_RECURRENCE_LIMITATION]
    if record["limitations"] != limitations:
        return _decision("rejected", "overstated")
    reasons = record["reasons"]
    if not isinstance(reasons, list) or not reasons or not all(isinstance(text, str) and text for text in reasons):
        return _decision("rejected", "invalid_record")

    sizes = record["sizes"]
    if not isinstance(sizes, list):
        return _decision("rejected", "invalid_record")
    if not applies:
        if sizes or record["outcome"] != "not_established":
            return _decision("rejected", "overstated")
    elif [entry.get("n") if isinstance(entry, dict) else None for entry in sizes] != list(
        range(claim.low, (claim.high or _CLAIM_MAX_SIZE) + 1)
    ):
        return _decision("rejected", "reference_mismatch")
    for entry in sizes:
        code = _hand_claim_size(claim, node, entry)
        if code is not None:
            return _decision("rejected", code)
    search = {
        "exhaustive_method": "exhaustive_multiset_arrangements",
        "exhaustive_limit": MAX_EXHAUSTIVE_SIZE,
        "constructions": list(_CLAIM_CONSTRUCTIONS),
        "enumerated_sizes": [entry["n"] for entry in sizes if entry["n"] <= MAX_EXHAUSTIVE_SIZE],
    }
    if canonical_fingerprint(record["search"]) != canonical_fingerprint(search):
        return _decision("rejected", "overstated")

    established = False
    if not legacy:
        proof, proof_audit = record["proof"], record["proof_audit"]
        if claim.proof is None or not applies:
            if proof is not None or proof_audit is not None:
                return _decision("rejected", "overstated")
        else:
            if not isinstance(proof, dict) or proof.get("version") != version:
                return _decision("rejected", "overstated")
            decision = audit_proof_record(proof, claim)
            if proof_audit != decision["status"]:
                return _decision("rejected", "overstated")
            established = decision["status"] == "matched" and proof.get("status") == "checked"

    statuses = [entry["status"] for entry in sizes]
    if not statuses:
        outcome = "not_established"
    elif "contradicted" in statuses:
        outcome = "contradicts_derived_bound"
    elif "refuted" in statuses:
        outcome = "refuted_by_witness"
    elif established:
        outcome = "established_by_checked_derivation"
    elif claim.high is None:
        outcome = "not_established"
    elif set(statuses) == {"implied"}:
        outcome = "implied_by_derived_bound"
    elif set(statuses) <= {"implied", "enumerated"}:
        outcome = "consistent_with_enumeration"
    else:
        outcome = "not_established"
    if record["outcome"] != outcome:
        return _decision("rejected", "overstated")
    if not legacy:
        kinds = {
            "derived_bound_per_size": bool(set(statuses) & {"contradicted", "implied"}),
            "recounted_witness": "refuted" in statuses,
            "exhaustive_enumeration": any(entry["n"] <= MAX_EXHAUSTIVE_SIZE for entry in sizes),
            "checked_derivation": established,
            "recurrence_derivation": established and record["proof"].get("recurrence") is not None,
        }
        if record["evidence_types"] != [name for name in _CLAIM_EVIDENCE_TYPES if kinds[name]]:
            return _decision("rejected", "overstated")
    return _decision("matched", None)


_CA_METRIC_UNITS = {"final_position": "m", "final_velocity": "m/s"}
_JERK_METRIC_UNITS = {**_CA_METRIC_UNITS, "final_acceleration": "m/s^2"}
_PROJECTILE_METRIC_UNITS = {
    "final_x_position": "m",
    "final_y_position": "m",
    "final_x_velocity": "m/s",
    "final_y_velocity": "m/s",
}
_SORTING_METRIC_UNITS = {"insertion_sort_comparisons": "1", "merge_sort_comparisons": "1"}
_HEAP_METRIC_UNITS = {"heap_sort_comparisons": "1"}
_SORTING_INPUT_UNITS = {"input_size": "1", "reversed_prefix": "1", "run_length": "1", "key_repeat": "1"}
# Evaluations before the repeated-keys family recorded no key_repeat; both forms are recounted.
_SORTING_CONFIG_KEYS = (frozenset(_SORTING_INPUT_UNITS) - {"key_repeat"}, frozenset(_SORTING_INPUT_UNITS))


def audit_metric_row(row: dict[str, Any], units: dict[str, str] | None = None) -> dict[str, Any]:
    """Recompute one comparison row from its baseline and candidate values."""
    required = ("metric", "unit", "baseline_value", "candidate_value", "absolute_difference", "relative_difference")
    if any(key not in row for key in required):
        return _decision("rejected", "missing_metric")
    units = units or _CA_METRIC_UNITS
    if row["metric"] not in units:
        return _decision("rejected", "invalid_metric")
    if row["unit"] != units[row["metric"]]:
        return _decision("rejected", "invalid_unit")
    values = [row["baseline_value"], row["candidate_value"], row["absolute_difference"], row["relative_difference"]]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) for value in values):
        return _decision("rejected", "non_finite")
    absolute = recomputed_absolute(float(row["candidate_value"]), float(row["baseline_value"]))
    relative = recomputed_relative(float(row["candidate_value"]), float(row["baseline_value"]))
    if recomputed_absolute(float(row["absolute_difference"]), absolute) > _METRIC_TOLERANCE:
        return _decision("rejected", "inconsistent_metric", observed_error=absolute)
    if recomputed_absolute(float(row["relative_difference"]), relative) > _METRIC_TOLERANCE:
        return _decision("rejected", "inconsistent_metric", observed_error=relative)
    if row.get("relative_denominator") not in (None, "max(abs(baseline), 1)"):
        return _decision("rejected", "inconsistent_metric")
    return _decision("matched", None, observed_error=0.0)


def audit_evaluation_record(record: dict[str, Any], *, expected_request_fingerprint: str | None = None) -> dict[str, Any]:
    """Check an evaluation record, including metrics, ranges, flags, and its result fingerprint.

    The recorded request is checked against its own fingerprint. That hash travels with
    the record, so it only detects deliberate edits when ``expected_request_fingerprint``
    comes from somewhere the editor could not also change.
    """
    if not isinstance(record, dict):
        return _decision("rejected", "malformed")
    if not isinstance(record.get("provenance"), dict):
        return _decision("rejected", "missing_provenance")
    if record.get("schema_version") != EVALUATION_SCHEMA_VERSION:
        return _decision("rejected", "incompatible_schema")
    overstated = _overstated(record)
    if overstated is not None:
        return overstated
    comparisons = record.get("comparisons") or []
    runs = record.get("runs") or []
    if record.get("executed") is False and (comparisons or runs):
        return _decision("rejected", "fabricated_output")
    if record.get("status") != "completed":
        errors = record.get("errors")
        code = "simulation_failed"
        if isinstance(errors, list) and errors and isinstance(errors[0], dict) and errors[0].get("code"):
            code = str(errors[0]["code"])
        return _decision("rejected" if record.get("status") == "rejected" else "failed", code)
    if not isinstance(comparisons, list) or not comparisons:
        return _decision("rejected", "missing_metric")
    engine = record["provenance"].get("engine")
    if engine not in _RUN_AUDITS:
        return _decision("rejected", "unsupported")
    units, audit_run = _RUN_AUDITS[engine]
    jerk = engine in _PER_SAMPLE_LIMIT_ENGINES
    for row in comparisons:
        checked = audit_metric_row(row, units)
        if checked["status"] != "matched":
            return checked
    if not isinstance(runs, list):
        return _decision("rejected", "malformed")
    if len(runs) > MAX_SIMULATOR_INVOCATIONS:
        return _decision("rejected", "limit_exceeded")
    hand_error = 0.0
    for run in runs:
        checked = audit_run(run)
        if checked["status"] != "matched":
            return checked
        hand_error = max(hand_error, float(checked["observed_error"] or 0.0))
    numerical = record.get("numerical_error")
    if not isinstance(numerical, dict) or "max_absolute_error" not in numerical:
        return _decision("rejected", "missing_metric")
    reported_error = numerical.get("max_absolute_error")
    if not isinstance(reported_error, (int, float)) or isinstance(reported_error, bool):
        return _decision("rejected", "non_finite")
    if not jerk and hand_error > _METRIC_TOLERANCE:
        return _decision("rejected", "reference_mismatch", observed_error=hand_error)
    if (not jerk and float(reported_error) > _METRIC_TOLERANCE) or recomputed_absolute(float(reported_error), hand_error) > _METRIC_TOLERANCE:
        return _decision("rejected", "inconsistent_metric", observed_error=hand_error)
    requested = _audit_request(record, engine, expected_request_fingerprint)
    if requested["status"] != "matched":
        return requested
    sweeps = _audit_sweeps(record, runs, engine)
    if sweeps["status"] != "matched":
        return sweeps
    fingerprint = record.get("result_fingerprint")
    if not isinstance(fingerprint, str) or fingerprint != canonical_fingerprint(_result_body(record)):
        return _decision("rejected", "fingerprint_mismatch")
    return _decision("matched", None, observed_error=hand_error)


def specification_canonical_body(specification: ExperimentSpecification) -> dict[str, Any]:
    """Canonical specification body. Approval and result hashes are excluded."""
    return {
        "schema_version": specification.schema_version,
        "template_id": specification.template_id,
        "template_version": specification.template_version,
        "operation": specification.operation,
        "operation_version": specification.operation_version,
        "hypothesis_id": specification.hypothesis_id,
        "hypothesis_statement": specification.hypothesis_statement,
        "question": specification.question,
        "rationale": specification.rationale,
        "objective": specification.objective,
        "predictions": list(specification.predictions),
        "falsifying_observations": list(specification.falsifying_observations),
        "supporting_references": sorted(specification.supporting_references),
        "contradicting_references": sorted(specification.contradicting_references),
        "unresolved_references": sorted(specification.unresolved_references),
        "assumptions": list(specification.assumptions),
        "independent_variables": _sorted_models(specification.independent_variables),
        "controlled_variables": _sorted_models(specification.controlled_variables),
        "baseline": _sorted_models(specification.baseline),
        "planned_settings": _sorted_models(specification.planned_settings),
        "trials": specification.trials,
        "expected_outputs": _sorted_models(specification.expected_outputs),
        "metrics": sorted(specification.metrics),
        "success_criteria": list(specification.success_criteria),
        "failure_conditions": list(specification.failure_conditions),
        "validation_procedure": specification.validation_procedure,
        "absolute_tolerance": specification.absolute_tolerance,
        "relative_tolerance": specification.relative_tolerance,
        "resource_limits": specification.resource_limits.model_dump(mode="json"),
        "missing_information": list(specification.missing_information),
    }


def request_canonical_body(request: dict[str, Any], specification_fingerprint: str) -> dict[str, Any]:
    """Canonical evaluation-request body used for an independent fingerprint."""
    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "specification_fingerprint": specification_fingerprint,
        "template_id": request["template_id"],
        "template_version": request["template_version"],
        "simulator_version": request["simulator_version"],
        "baseline": _canonical_settings(request["baseline"]),
        "candidate": _canonical_settings(request["candidate"]),
        "metrics": sorted(request["metrics"]),
        "absolute_tolerance": float(request.get("absolute_tolerance", 1e-8)),
        "relative_tolerance": float(request.get("relative_tolerance", 1e-8)),
        "sampling_strategy": "linspace_endpoints",
        "sensitivity": _canonical_sweep(request.get("sensitivity")),
        "uncertainty": _canonical_sweep(request.get("uncertainty")),
    }


def run_metamorphic_checks() -> list[dict[str, Any]]:
    """Properties checked from simulator outputs and literal expected relationships."""
    checks = [
        _zero_acceleration(),
        _position_scales_with_acceleration(),
        _initial_velocity_term(),
        _velocity_changes_by_acceleration_time(),
        _shared_grid_points(),
        _repeat_request(),
        _key_order_fingerprint(),
        _parameter_changes_fingerprint(),
        _identical_configurations(),
        _sensitivity_matches_derivative(),
    ]
    return checks


def run_adversarial_checks() -> list[dict[str, Any]]:
    """Corrupted records and unsupported requests. Each case must be rejected or failed."""
    honest = _completed_simulation()
    cases = [
        _corrupt_sample(honest, "position", 1.0, "corrupted_position"),
        _corrupt_sample(honest, "velocity", 1.0, "corrupted_velocity"),
        ("missing_time_sample", _drop_sample(honest)),
        ("duplicated_time_sample", _duplicate_time(honest)),
        ("reordered_time_sample", _reorder_samples(honest)),
        ("out_of_range_time", _replace_time(honest, 99.0)),
        ("non_finite_position", _replace_value(honest, "position", math.nan)),
        ("incorrect_unit", _replace_unit(honest, "cm")),
        ("incorrect_dimension", _replace_dimension(honest)),
        ("missing_provenance", _without(honest, "provenance")),
        ("incompatible_schema", _replace(honest, "schema_version", 99)),
        ("fabricated_output", _fabricate(honest)),
        ("unverifiable_inputs", _without(honest, "inputs")),
        ("unsupported_simulator", _replace_provenance(honest, "simulator", "fluid")),
    ]
    reports = []
    for case_id, record in cases:
        audited = audit_simulation_record(record)
        reports.append(
            {
                "case_id": case_id,
                "status": audited["status"],
                "code": audited["code"],
                "accepted": audited["status"] == "matched",
            }
        )
    spec = _specification("spec-c5adv0001")
    evaluation = _evaluation_dump(spec, "eval-c5adv0001")
    reports.extend(
        [
            _case("metric_value_changed", audit_evaluation_record(_change_metric(evaluation))),
            _case("result_fingerprint_changed", audit_evaluation_record(_replace(evaluation, "result_fingerprint", "0" * 64))),
            _case("missing_evaluation_provenance", audit_evaluation_record(_without(evaluation, "provenance"))),
            _case("evaluation_schema_changed", audit_evaluation_record(_replace(evaluation, "schema_version", 2))),
            _case("global_sensitivity_flag", audit_evaluation_record(_flag_sensitivity(evaluation))),
            _case("global_bounds_flag", audit_evaluation_record(_flag_bounds(evaluation))),
            _case("statistical_significance_added", audit_evaluation_record(_replace(evaluation, "statistical_significance", 0.05))),
            _case("hypothesis_confirmation_flag", audit_evaluation_record(_replace(evaluation, "hypothesis_confirmation", True))),
            _case("unexecuted_evaluation_with_outputs", audit_evaluation_record(_fabricate_evaluation(evaluation))),
            _named_failure("altered_baseline", _altered_baseline(spec)),
            _named_failure("unknown_hypothesis", _generate_case(hypothesis_id="hypothesis-999")),
            _named_failure("missing_evidence", _generate_case(evidence_id="missing_chunk_001")),
            _named_failure("unknown_template", _generate_case(template_id="fluid_dynamics")),
            _named_failure("unknown_operation", _generate_case(operation="simulate_fluid")),
            _named_failure("invalid_range", _generate_case(sample_count=300)),
            _named_failure("resource_limit", _generate_case(absolute_tolerance=1e-3)),
            _named_failure("invalid_metric", _evaluate_case(spec, metrics=["probability"])),
            _named_failure("fingerprint_mismatch", _evaluate_case(spec, specification_fingerprint="0" * 64)),
            _named_failure("unsupported_uncertainty", _evaluate_case(spec, uncertainty={"distribution": "normal"})),
            _named_failure("invocation_limit", _evaluate_case(spec, sensitivity=_sweep(samples=6))),
        ]
    )
    return reports


def execute_supported_path() -> dict[str, Any]:
    """Generate, simulate, evaluate, and attach one supported case."""
    state = _research_state()
    hypotheses = state["hypotheses"]
    claims = state["claims"]
    plan = state["research_task_plan"]
    budget = state["refinement_budget_used"]
    checkpoint = state["saved_checkpoint"]
    spec = _specification("spec-c5path001", state)
    fingerprint = canonical_fingerprint(specification_canonical_body(spec))
    simulation = run_registered_computation(
        "simulate_constant_acceleration",
        {
            "request_id": "sim-c5path001",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
        },
    )
    request = _evaluation_request(spec, "eval-c5path001")
    evaluation = run_registered_computation(
        "evaluate_experiment",
        {"request": request, "specification": spec},
    )
    policy = RefinementPolicy()
    attached = _attach(state, request, spec, policy)
    approval = experiment_approval(state)
    preserved = (
        attached["hypotheses"] is hypotheses
        and attached["claims"] is claims
        and attached["research_task_plan"] is plan
        and attached["refinement_budget_used"] is budget
        and state["saved_checkpoint"] is checkpoint
        and state["saved_checkpoint_id"] == "ckpt-c5000001"
        and hypotheses[0]["kind"] == "proposed"
        and hypotheses[0]["established"] is False
        and attached["experiment_execution_budget"] == 0
        and attached["experiment_executed"] is False
    )
    simulation_ok = simulation.status == "completed" and simulation.samples[-1].position == 1.0
    evaluation_ok = (
        evaluation.status == "completed"
        and evaluation.hypothesis_confirmation is False
        and evaluation.baseline_is_ground_truth is False
        and audit_evaluation_record(evaluation.model_dump(mode="json"))["status"] == "matched"
    )
    matched = (
        preserved
        and spec.lifecycle == "validated"
        and spec.executed is False
        and spec.reproducibility.fingerprint == fingerprint
        and simulation_ok
        and evaluation_ok
        and approval is not None
        and approval.status == "pending"
        and approval.action_type == "experiment_execution"
        and lifecycle_for(EXPERIMENT_UNAVAILABLE, None) == "limited"
    )
    return {
        "outcome": "matched" if matched else "rejected",
        "specification_lifecycle": spec.lifecycle,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "request_fingerprint": evaluation.request_fingerprint,
        "result_fingerprint": evaluation.result_fingerprint,
        "simulation_status": simulation.status,
        "evaluation_status": evaluation.status,
        "hypothesis_kind": hypotheses[0]["kind"],
        "hypothesis_established": hypotheses[0]["established"],
        "experiment_execution_budget": attached["experiment_execution_budget"],
        "experiment_executed": attached["experiment_executed"],
        "approval_status": None if approval is None else approval.status,
        "lifecycle_when_execution_unavailable": lifecycle_for(EXPERIMENT_UNAVAILABLE, None),
        "state_preserved": preserved,
        "state": state,
        "attached_hypotheses": attached["hypotheses"],
        "attached_claims": attached["claims"],
        "attached_plan": attached["research_task_plan"],
        "attached_budget": attached["refinement_budget_used"],
    }


def execute_failure_paths() -> list[dict[str, Any]]:
    """Failure cases that must not become a successful evaluation."""
    spec = _specification("spec-c5fail001")
    rows = [
        _named_failure("invalid_specification", _generate_case(template_id="fluid_dynamics")),
        _named_failure("fingerprint_mismatch", _evaluate_case(spec, specification_fingerprint="0" * 64)),
        _named_failure("invalid_metric", _evaluate_case(spec, metrics=["probability"])),
        _named_failure("unsupported_uncertainty", _evaluate_case(spec, uncertainty={"distribution": "normal"})),
        _named_failure("resource_budget", _evaluate_case(spec, sensitivity=_sweep(samples=6))),
        _named_failure("incompatible_configuration", _evaluate_case(spec, baseline=_shifted_baseline(spec))),
    ]
    for row in rows:
        row["fabricated_success"] = False
    return rows


def build_validation_report() -> dict[str, Any]:
    """Machine-readable software-validation report for the supported path."""
    mathematics = run_registered_computation(
        "verify_mathematics",
        {"request_id": "calc-c5000001", "expression": "2 + 3 * 4", "operations": ["numeric"]},
    )
    numeric = mathematics.numeric["samples"][0]["left"] if mathematics.numeric else None
    fixtures = check_reference_fixtures()
    metamorphic = run_metamorphic_checks()
    adversarial = run_adversarial_checks()
    path = execute_supported_path()
    failures = execute_failure_paths()
    public_path = {key: value for key, value in path.items() if key not in {"state", "attached_hypotheses", "attached_claims", "attached_plan", "attached_budget"}}
    return {
        "validation_suite_version": VALIDATION_SUITE_VERSION,
        "kind": "software_contract_report",
        "physical_validity": "not_established",
        "scientific_discovery": "not_established",
        "hypothesis_confirmation": False,
        "statistical_significance": None,
        "global_sensitivity": False,
        "global_bounds": False,
        "baseline_is_ground_truth": False,
        "experiment_execution_budget": 0,
        "reproducibility_scope": "tested_process_only",
        "distinctions": {
            "software_contract": "checked",
            "mathematical_reference_agreement": "checked_against_hand_derived_literals",
            "numerical_tolerance": "checked",
            "reproducibility": "checked_for_this_process",
            "physical_validity": "not_established",
        },
        "operations": {
            "verify_mathematics": {
                "schema_version": SCHEMA_VERSION,
                "outcome": "matched" if numeric == 14 and mathematics.executed else "rejected",
                "observed": numeric,
            },
            "simulate_constant_acceleration": {"schema_version": 1, "simulator_version": "c2.1"},
            "generate_experiment_specification": {
                "schema_version": SPEC_SCHEMA_VERSION,
                "template_schema_version": TEMPLATE_SCHEMA_VERSION,
            },
            "evaluate_experiment": {"schema_version": EVALUATION_SCHEMA_VERSION},
        },
        "fixtures": fixtures,
        "metamorphic": metamorphic,
        "adversarial": adversarial,
        "metrics": _metric_examples(),
        "end_to_end": public_path,
        "failure_paths": failures,
        "fingerprints": {
            "specification": public_path.get("specification_fingerprint"),
            "request": public_path.get("request_fingerprint"),
            "result": public_path.get("result_fingerprint"),
        },
        "limitations": [
            "The checks cover one constant-acceleration template.",
            "One-at-a-time finite differences are not a global sensitivity analysis.",
            "An observed range is the span of the evaluated points.",
            "No probability distribution, confidence interval, or statistical significance is computed.",
            "Agreement with the kinematic equations does not establish a physical measurement.",
            "A passing comparison leaves the hypothesis proposed.",
            "Reproducibility is for this process and these library versions.",
        ],
        "skipped_checks": [
            "PostgreSQL integration tests are outside this validation.",
            "Cross-platform reproducibility was not measured.",
            "No physical instrument trace was supplied.",
        ],
    }


def _metric_examples() -> list[dict[str, Any]]:
    absolute = recomputed_absolute(1.0, 0.0)
    relative = recomputed_relative(1.0, 0.0)
    slope = recomputed_slope(0.0, 1.0, 0.0, 2.0)
    return [
        {"name": "absolute_difference_near_zero", "expected": 1.0, "observed": absolute, "status": "matched" if absolute == 1.0 else "rejected"},
        {"name": "relative_difference_near_zero", "expected": 1.0, "observed": relative, "status": "matched" if relative == 1.0 else "rejected"},
        {"name": "finite_difference", "expected": 0.5, "observed": slope, "status": "matched" if slope == 0.5 else "rejected"},
        {"name": "acceleration_position_slope_at_one_second", "expected": 0.5, "observed": acceleration_slopes(1.0)["final_position"], "status": "matched"},
        {"name": "acceleration_velocity_slope_at_one_second", "expected": 1.0, "observed": acceleration_slopes(1.0)["final_velocity"], "status": "matched"},
    ]


def _zero_acceleration() -> dict[str, Any]:
    samples = _simulate(1.0, 4.0, 0.0, 2.0, 3, "c5metacoast")
    ok = all(sample["position"] == 1.0 + 4.0 * sample["time"] and sample["velocity"] == 4.0 for sample in samples)
    return _property("zero_acceleration_is_constant_velocity", ok)


def _position_scales_with_acceleration() -> dict[str, Any]:
    slow = _simulate(0.0, 0.0, 2.0, 2.0, 2, "c5metaslow")
    fast = _simulate(0.0, 0.0, 4.0, 2.0, 2, "c5metafast")
    ok = slow[-1]["position"] == 4.0 and fast[-1]["position"] == 8.0 and fast[-1]["position"] == 2.0 * slow[-1]["position"]
    return _property("position_scales_linearly_with_acceleration", ok)


def _initial_velocity_term() -> dict[str, Any]:
    rest = _simulate(0.0, 0.0, 2.0, 2.0, 2, "c5metavrest")
    moving = _simulate(0.0, 3.0, 2.0, 2.0, 2, "c5metamove")
    position_change = moving[-1]["position"] - rest[-1]["position"]
    velocity_change = moving[-1]["velocity"] - rest[-1]["velocity"]
    ok = position_change == 6.0 and velocity_change == 3.0
    return _property("initial_velocity_adds_v0_t", ok)


def _velocity_changes_by_acceleration_time() -> dict[str, Any]:
    samples = _simulate(0.0, 1.0, 5.0, 2.0, 3, "c5metadt01")
    change = samples[-1]["velocity"] - samples[0]["velocity"]
    return _property("velocity_changes_by_a_dt", change == 10.0)


def _shared_grid_points() -> dict[str, Any]:
    coarse = _simulate(0.0, 0.0, 1.0, 2.0, 2, "c5metagrid2")
    fine = _simulate(0.0, 0.0, 1.0, 2.0, 5, "c5metagrid5")
    fine_by_time = {sample["time"]: sample for sample in fine}
    ok = all(
        sample["time"] in fine_by_time
        and fine_by_time[sample["time"]]["position"] == sample["position"]
        and fine_by_time[sample["time"]]["velocity"] == sample["velocity"]
        for sample in coarse
    )
    return _property("shared_time_points_agree", ok)


def _repeat_request() -> dict[str, Any]:
    spec = _specification("spec-c5rep0001")
    first = _evaluation_dump(spec, "eval-c5rep0001")
    second = _evaluation_dump(spec, "eval-c5rep0001")
    ok = first["request_fingerprint"] == second["request_fingerprint"] and first["result_fingerprint"] == second["result_fingerprint"]
    ok = ok and first["comparisons"] == second["comparisons"]
    return _property("repeated_request_is_stable", ok)


def _key_order_fingerprint() -> dict[str, Any]:
    spec = _specification("spec-c5key0001")
    body = specification_canonical_body(spec)
    reversed_body = {key: body[key] for key in reversed(tuple(body))}
    request = _evaluation_request(spec, "eval-c5key0001")
    reversed_request = {key: request[key] for key in reversed(tuple(request))}
    ok = canonical_fingerprint(body) == canonical_fingerprint(reversed_body)
    ok = ok and canonical_fingerprint(body) == spec.reproducibility.fingerprint
    ok = ok and canonical_fingerprint(request_canonical_body(request, spec.reproducibility.fingerprint)) == canonical_fingerprint(
        request_canonical_body(reversed_request, spec.reproducibility.fingerprint)
    )
    return _property("json_key_order_does_not_change_fingerprint", ok)


def _parameter_changes_fingerprint() -> dict[str, Any]:
    spec = _specification("spec-c5chg0001")
    original = request_canonical_body(_evaluation_request(spec, "eval-c5chg0001"), spec.reproducibility.fingerprint)
    changed = dict(original)
    candidate = [dict(item) for item in changed["candidate"]]
    for item in candidate:
        if item["name"] == "acceleration":
            item["value"] = 4.0
    changed["candidate"] = candidate
    return _property(
        "meaningful_parameter_changes_fingerprint",
        canonical_fingerprint(original) != canonical_fingerprint(changed),
    )


def _identical_configurations() -> dict[str, Any]:
    spec = _specification("spec-c5same001", planned_acceleration=0.0)
    result = _evaluation_dump(spec, "eval-c5same001", sensitivity=None, uncertainty=None)
    ok = result["status"] == "completed" and all(
        row["absolute_difference"] == 0.0 and row["relative_difference"] == 0.0 for row in result["comparisons"]
    )
    return _property("identical_configurations_have_zero_difference", ok)


def _sensitivity_matches_derivative() -> dict[str, Any]:
    spec = _specification("spec-c5sens001")
    result = _evaluation_dump(spec, "eval-c5sens001", uncertainty=None)
    expected = acceleration_slopes(1.0)
    estimates = {item["output"]: item for item in result["sensitivity"]["estimates"]}
    ok = result["sensitivity"]["global_sensitivity"] is False
    ok = ok and estimates["final_position"]["finite_difference"] == expected["final_position"] == 0.5
    ok = ok and estimates["final_velocity"]["finite_difference"] == expected["final_velocity"] == 1.0
    ok = ok and estimates["final_position"]["absolute_output_change"] == 1.0
    ok = ok and estimates["final_velocity"]["absolute_output_change"] == 2.0
    return _property("sensitivity_matches_acceleration_derivative", ok)


def _simulate(x0: float, v0: float, acceleration: float, duration: float, sample_count: int, suffix: str) -> list[dict[str, float]]:
    result = run_registered_computation(
        "simulate_constant_acceleration",
        {
            "request_id": f"sim-{suffix}",
            "x0": x0,
            "v0": v0,
            "acceleration": acceleration,
            "duration": duration,
            "sample_count": sample_count,
        },
    )
    if result.status != "completed":
        raise ValueError(result.errors[0]["code"] if result.errors else "simulation_failed")
    return [
        {"time": sample.time, "position": sample.position, "velocity": sample.velocity}
        for sample in result.samples
    ]


def _completed_simulation() -> dict[str, Any]:
    result = run_registered_computation(
        "simulate_constant_acceleration",
        {
            "request_id": "sim-c5honest01",
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
        },
    )
    return result.model_dump(mode="json")


def _research_state() -> dict[str, Any]:
    plan = partial_task_plan(_QUESTION, _REFERENCE).model_dump()
    plan["experiment_executed"] = False
    plan["hypotheses_established"] = False
    return {
        "question": _QUESTION,
        "run_id": "run-c5000001",
        "hypotheses": [
            {
                "hypothesis_id": "hypothesis-001",
                "kind": "proposed",
                "established": False,
                "record": _hypothesis().model_dump(),
            }
        ],
        "claims": [
            {
                "claim_id": "claim-001",
                "support_status": "contested",
                "supporting_references": [_REFERENCE],
                "contradicting_references": ["qlora_2023_chunk_001"],
                "unresolved_references": ["gap_chunk_001"],
            }
        ],
        "evidence": [
            {"chunk_id": _REFERENCE, "text": "A retrieved passage."},
            {"chunk_id": "qlora_2023_chunk_001", "text": "A second passage."},
            {"chunk_id": "gap_chunk_001", "text": "A third passage."},
        ],
        "research_task_plan": plan,
        "refinement_budget_used": {"rounds": 0, "tasks": 0, "planning_attempts": 0, "stalls": 0},
        "saved_checkpoint_id": "ckpt-c5000001",
        "saved_checkpoint": {"durable": False, "stage": "gate"},
        "unresolved_questions": plan["unresolved_questions"],
    }


def _hypothesis() -> Hypothesis:
    return Hypothesis(
        hypothesis="Under constant acceleration, position follows the closed form.",
        motivation="The analytical model gives a definite position and velocity.",
        proposed_method="simulate_constant_acceleration",
        variables=HypothesisVariables(
            independent=["acceleration"],
            dependent=["position", "velocity"],
            controlled=["x0", "v0", "duration", "sample_count"],
        ),
        assumptions=["Acceleration is constant."],
        predictions=["Final velocity changes in proportion to acceleration."],
        failure_conditions=["A sample differs from the closed form by more than the tolerance."],
        evidence_references=[_REFERENCE, "qlora_2023_chunk_001", "gap_chunk_001"],
    )


def _candidate(acceleration: float, sample_count: int = 2) -> list[dict[str, object]]:
    return [
        {"name": "x0", "value": 0, "unit": "m"},
        {"name": "v0", "value": 0, "unit": "m/s"},
        {"name": "acceleration", "value": acceleration, "unit": "m/s^2"},
        {"name": "duration", "value": 1, "unit": "s"},
        {"name": "sample_count", "value": sample_count, "unit": "1"},
    ]


def _specification(specification_id: str, state: dict[str, Any] | None = None, planned_acceleration: float = 2.0) -> ExperimentSpecification:
    result = generate_experiment_specification(
        {
            "state": _research_state() if state is None else state,
            "request": {
                "specification_id": specification_id,
                "hypothesis_id": "hypothesis-001",
                "task_id": "step-experiment",
                "template_id": "constant_acceleration",
                "planned_settings": _candidate(planned_acceleration),
            },
        }
    )
    if result.specification is None:
        raise ValueError(result.errors[0]["code"] if result.errors else "rejected")
    return result.specification


def _evaluation_request(spec: ExperimentSpecification, evaluation_id: str, **overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "evaluation_id": evaluation_id,
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": spec.template_id,
        "template_version": spec.template_version,
        "simulator_version": spec.operation_version,
        "baseline": [item.model_dump() for item in spec.baseline],
        "candidate": [item.model_dump() for item in spec.planned_settings],
        "metrics": ["final_position", "final_velocity"],
        "sensitivity": _sweep(),
        "uncertainty": _sweep(samples=2),
    }
    payload.update(overrides)
    return payload


def _evaluation_dump(spec: ExperimentSpecification, evaluation_id: str, **overrides: object) -> dict[str, Any]:
    result = run_registered_computation(
        "evaluate_experiment",
        {"request": _evaluation_request(spec, evaluation_id, **overrides), "specification": spec},
    )
    return result.model_dump(mode="json")


def _sweep(samples: int = 3) -> dict[str, object]:
    return {"parameter": "acceleration", "lower": 0, "upper": 2, "samples": samples, "unit": "m/s^2"}


def _attach(state: dict[str, Any], request: dict[str, Any], spec: ExperimentSpecification, policy: RefinementPolicy) -> dict[str, Any]:
    from science.integration import attach_evaluation

    return attach_evaluation(state, request, spec.model_dump(), policy)


def _generate_case(**overrides: object) -> dict[str, Any]:
    state = _research_state()
    if "evidence_id" in overrides:
        state["hypotheses"][0]["record"]["evidence_references"] = [overrides.pop("evidence_id")]
    request: dict[str, Any] = {
        "specification_id": "spec-c5fail001",
        "hypothesis_id": overrides.pop("hypothesis_id", "hypothesis-001"),
        "task_id": "step-experiment",
        "template_id": overrides.pop("template_id", "constant_acceleration"),
        "planned_settings": _candidate(2.0, int(overrides.pop("sample_count", 2))),
    }
    if "operation" in overrides:
        request["operation"] = overrides.pop("operation")
    if "absolute_tolerance" in overrides:
        request["absolute_tolerance"] = overrides.pop("absolute_tolerance")
    result = generate_experiment_specification({"state": state, "request": request})
    return {
        "executed": result.executed,
        "status": result.lifecycle,
        "code": result.errors[0]["code"] if result.errors else None,
        "successful_output": result.lifecycle == "validated" and result.executed is True,
    }


def _evaluate_case(spec: ExperimentSpecification, **overrides: object) -> dict[str, Any]:
    request = _evaluation_request(spec, "eval-c5fail001", sensitivity=None, uncertainty=None)
    request.update(overrides)
    result = run_registered_computation(
        "evaluate_experiment",
        {"request": request, "specification": spec},
    )
    return {
        "executed": result.executed,
        "status": result.status,
        "code": result.errors[0]["code"] if result.errors else None,
        "comparisons": len(result.comparisons),
        "successful_output": result.status == "completed",
    }


def _altered_baseline(spec: ExperimentSpecification) -> dict[str, Any]:
    dumped = spec.model_dump()
    dumped["baseline"][2]["value"] = 9.0
    checked = validate_supplied_specification(dumped, _research_state())
    return {
        "executed": checked.executed,
        "status": checked.lifecycle,
        "code": checked.errors[0]["code"] if checked.errors else None,
        "successful_output": checked.lifecycle == "validated",
    }


def _shifted_baseline(spec: ExperimentSpecification) -> list[dict[str, Any]]:
    rows = [item.model_dump() for item in spec.baseline]
    for item in rows:
        if item["name"] == "duration":
            item["value"] = 2
    return rows


def _audit_run(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("status") != "completed" or run.get("executed") is not True:
        return _decision("rejected", "simulation_failed")
    samples = run.get("samples")
    config = run.get("configuration")
    if not isinstance(samples, list) or not isinstance(config, dict):
        return _decision("unverifiable", "missing_inputs")
    if "operation" in run or set(config) != {"x0", "v0", "acceleration", "duration", "sample_count"}:
        return _decision("rejected", "inconsistent_metadata")
    expected = hand_times(float(config["duration"]), int(config["sample_count"]))
    if len(samples) != len(expected):
        return _decision("rejected", "sample_grid")
    worst = 0.0
    for sample, time in zip(samples, expected):
        position, velocity = hand_state(float(config["x0"]), float(config["v0"]), float(config["acceleration"]), time)
        worst = max(
            worst,
            recomputed_absolute(float(sample["position"]), position),
            recomputed_absolute(float(sample["velocity"]), velocity),
        )
    if worst > _METRIC_TOLERANCE:
        return _decision("rejected", "reference_mismatch", observed_error=worst)
    if recomputed_absolute(float(run["final_position"]), float(samples[-1]["position"])) > _METRIC_TOLERANCE:
        return _decision("rejected", "inconsistent_metric")
    if recomputed_absolute(float(run["final_velocity"]), float(samples[-1]["velocity"])) > _METRIC_TOLERANCE:
        return _decision("rejected", "inconsistent_metric")
    return _decision("matched", None, observed_error=worst)


def _audit_jerk_run(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("status") != "completed" or run.get("executed") is not True:
        return _decision("rejected", "simulation_failed")
    samples = run.get("samples")
    config = run.get("configuration")
    if not isinstance(samples, list) or not isinstance(config, dict):
        return _decision("unverifiable", "missing_inputs")
    if run.get("operation") != "simulate_constant_jerk" or set(config) != {"x0", "v0", "a0", "jerk", "duration", "sample_count"}:
        return _decision("rejected", "inconsistent_metadata")
    expected = hand_times(float(config["duration"]), int(config["sample_count"]))
    if len(samples) != len(expected):
        return _decision("rejected", "sample_grid")
    args = (float(config["x0"]), float(config["v0"]), float(config["a0"]), float(config["jerk"]))
    worst = 0.0
    for sample, time in zip(samples, expected):
        if float(sample["time"]) != time:
            return _decision("rejected", "sample_grid")
        observed = (float(sample["position"]), float(sample["velocity"]), float(sample["acceleration"]))
        for value, wanted, limit in zip(observed, hand_jerk_state(*args, time), _jerk_limit(*args, time)):
            error = recomputed_absolute(value, wanted)
            worst = max(worst, error)
            if error > limit:
                return _decision("rejected", "reference_mismatch", observed_error=worst)
    last = samples[-1]
    for key in ("position", "velocity", "acceleration"):
        if recomputed_absolute(float(run[f"final_{key}"]), float(last[key])) > _METRIC_TOLERANCE:
            return _decision("rejected", "inconsistent_metric")
    return _decision("matched", None, observed_error=worst)


def _audit_projectile_run(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("status") != "completed" or run.get("executed") is not True:
        return _decision("rejected", "simulation_failed")
    samples = run.get("samples")
    config = run.get("configuration")
    if not isinstance(samples, list) or not isinstance(config, dict):
        return _decision("unverifiable", "missing_inputs")
    if run.get("operation") != "simulate_projectile_motion" or set(config) != {*_PROJECTILE_INPUT_UNITS, "sample_count"}:
        return _decision("rejected", "inconsistent_metadata")
    expected = hand_times(float(config["duration"]), int(config["sample_count"]))
    if len(samples) != len(expected) or any(float(sample["time"]) != time for sample, time in zip(samples, expected)):
        return _decision("rejected", "sample_grid")
    for sample in samples:
        problem = _projectile_sample_problem(sample)
        if problem is not None:
            return _decision("rejected", problem)
    checked = _projectile_samples_match(samples, expected, {key: float(value) for key, value in config.items()})
    if checked["status"] != "matched":
        return checked
    last = samples[-1]
    for metric, key in (("x_position", "x"), ("y_position", "y"), ("x_velocity", "vx"), ("y_velocity", "vy")):
        if recomputed_absolute(float(run[f"final_{metric}"]), float(last[key])) > _METRIC_TOLERANCE:
            return _decision("rejected", "inconsistent_metric")
    return checked


def _audit_shm_run(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("status") != "completed" or run.get("executed") is not True:
        return _decision("rejected", "simulation_failed")
    samples = run.get("samples")
    config = run.get("configuration")
    if not isinstance(samples, list) or not isinstance(config, dict):
        return _decision("unverifiable", "missing_inputs")
    if run.get("operation") != "simulate_simple_harmonic_motion" or set(config) != {*_SHM_INPUT_UNITS, "sample_count"}:
        return _decision("rejected", "inconsistent_metadata")
    if not float(config["omega"]) > 0:
        return _decision("rejected", "inconsistent_metadata")
    expected = hand_times(float(config["duration"]), int(config["sample_count"]))
    if len(samples) != len(expected):
        return _decision("rejected", "sample_grid")
    for sample in samples:
        problem = _shm_sample_problem(sample)
        if problem is not None:
            return _decision("rejected", problem)
    if any(float(sample["time"]) != time for sample, time in zip(samples, expected)):
        return _decision("rejected", "sample_grid")
    checked = _shm_samples_match(samples, expected, {key: float(value) for key, value in config.items()})
    if checked["status"] != "matched":
        return checked
    last = samples[-1]
    for key in ("position", "velocity", "acceleration"):
        if recomputed_absolute(float(run[f"final_{key}"]), float(last[key])) > _METRIC_TOLERANCE:
            return _decision("rejected", "inconsistent_metric")
    return checked


def _audit_sorting_run(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("status") != "completed" or run.get("executed") is not True:
        return _decision("rejected", "simulation_failed")
    config = run.get("configuration")
    if not isinstance(config, dict):
        return _decision("unverifiable", "missing_inputs")
    if run.get("operation") != "count_sorting_comparisons":
        return _decision("rejected", "inconsistent_metadata")
    inputs = _sorting_config(config)
    if inputs is None:
        return _decision("rejected", "inconsistent_metadata")
    if any(not _finite_number(run.get(key)) or not float(run[key]).is_integer() for key in _SORTING_COUNTS):
        return _decision("rejected", "missing_metric")
    return _sorting_counts_match({key: int(run[key]) for key in _SORTING_COUNTS}, *inputs)


def _sorting_config(config: dict[str, Any]) -> tuple[int, int, int, int | None] | None:
    """(n, m, r, g) from an evaluation run configuration; g is None for configurations recorded without it."""
    if frozenset(config) not in _SORTING_CONFIG_KEYS:
        return None
    size = _sorting_size(config["input_size"], 1, _SORTING_MAX_SIZE)
    prefix = None if size is None else _sorting_size(config["reversed_prefix"], 0, size)
    run_length = _sorting_size(config["run_length"], 1, _SORTING_MAX_SIZE)
    key_repeat = _sorting_size(config["key_repeat"], 1, _SORTING_MAX_SIZE) if "key_repeat" in config else None
    if prefix is None or run_length is None or ("key_repeat" in config and key_repeat is None):
        return None
    return size, prefix, run_length, key_repeat


def _audit_heap_sort_run(run: dict[str, Any]) -> dict[str, Any]:
    if run.get("status") != "completed" or run.get("executed") is not True:
        return _decision("rejected", "simulation_failed")
    config = run.get("configuration")
    if not isinstance(config, dict):
        return _decision("unverifiable", "missing_inputs")
    if run.get("operation") != "count_heap_sort_comparisons":
        return _decision("rejected", "inconsistent_metadata")
    inputs = _sorting_config(config)
    if inputs is None:
        return _decision("rejected", "inconsistent_metadata")
    if any(not _finite_number(run.get(key)) or not float(run[key]).is_integer() for key in _HEAP_COUNTS):
        return _decision("rejected", "missing_metric")
    return _heap_counts_match({key: int(run[key]) for key in _HEAP_COUNTS}, *inputs)


# Evaluation engine -> (comparison metric units, run auditor). An engine not listed here is
# rejected as unsupported; no other engine's equations are used in its place.
_RUN_AUDITS = {
    "c4/constant-acceleration": (_CA_METRIC_UNITS, _audit_run),
    "c4/constant-jerk": (_JERK_METRIC_UNITS, _audit_jerk_run),
    "c4/projectile-motion": (_PROJECTILE_METRIC_UNITS, _audit_projectile_run),
    "c4/simple-harmonic-motion": (_JERK_METRIC_UNITS, _audit_shm_run),
    "c4/sorting-comparisons": (_SORTING_METRIC_UNITS, _audit_sorting_run),
    "c4/heap-sort-comparisons": (_HEAP_METRIC_UNITS, _audit_heap_sort_run),
}
# Engines whose runs are checked against per-sample limits instead of the flat 1e-8 bound.
_PER_SAMPLE_LIMIT_ENGINES = frozenset({"c4/constant-jerk", "c4/projectile-motion", "c4/simple-harmonic-motion"})


def _ca_point(point: dict[str, Any], parameter: str, unit: str, kind: str) -> str | None:
    labels = {"input_unit": unit, "position_unit": "m", "velocity_unit": "m/s"} if kind == "sensitivity" else {}
    if set(point) != {"input", "final_position", "final_velocity", *labels}:
        return "inconsistent_metadata"
    if any(point[key] != value for key, value in labels.items()):
        return "invalid_unit"
    return None


def _projectile_point(point: dict[str, Any], parameter: str, unit: str, kind: str) -> str | None:
    if set(point) != {"input", "input_parameter", "input_unit", "output_units", *_PROJECTILE_METRIC_UNITS}:
        return "inconsistent_metadata"
    if point["input_parameter"] != parameter:
        return "inconsistent_metadata"
    if point["input_unit"] != unit or point["output_units"] != _PROJECTILE_METRIC_UNITS:
        return "invalid_unit"
    return None


def _sorting_point(point: dict[str, Any], parameter: str, unit: str, kind: str) -> str | None:
    return _count_point(point, parameter, unit, _SORTING_METRIC_UNITS)


def _heap_point(point: dict[str, Any], parameter: str, unit: str, kind: str) -> str | None:
    return _count_point(point, parameter, unit, _HEAP_METRIC_UNITS)


def _count_point(point: dict[str, Any], parameter: str, unit: str, outputs: dict[str, str]) -> str | None:
    if set(point) != {"input", "input_parameter", "input_unit", "output_units", *outputs}:
        return "inconsistent_metadata"
    if point["input_parameter"] != parameter:
        return "inconsistent_metadata"
    if point["input_unit"] != unit or point["output_units"] != outputs:
        return "invalid_unit"
    return None


def _ca_observed(uncertainty: dict[str, Any], metric: str, unit: str) -> object:
    return uncertainty.get(f"observed_{metric}")


def _projectile_observed(uncertainty: dict[str, Any], metric: str, unit: str) -> object:
    return _named_observed(uncertainty, metric, unit, _PROJECTILE_METRIC_UNITS)


def _sorting_observed(uncertainty: dict[str, Any], metric: str, unit: str) -> object:
    return _named_observed(uncertainty, metric, unit, _SORTING_METRIC_UNITS)


def _heap_observed(uncertainty: dict[str, Any], metric: str, unit: str) -> object:
    return _named_observed(uncertainty, metric, unit, _HEAP_METRIC_UNITS)


def _named_observed(uncertainty: dict[str, Any], metric: str, unit: str, metrics: dict[str, str]) -> object:
    observed = uncertainty.get("observed")
    if not isinstance(observed, dict) or set(observed) != set(metrics):
        return None
    reported = observed[metric]
    if isinstance(reported, dict) and reported.get("unit") != unit:
        return "invalid_unit"
    return reported


_CA_SWEEP_INPUTS = {"x0": "m", "v0": "m/s", "acceleration": "m/s^2", "duration": "s", "sample_count": "1"}
_JERK_SWEEP_INPUTS = {**_JERK_INPUT_UNITS, "sample_count": "1"}
_SWEEP_REPORT_KEYS = frozenset({"strategy", "varied_parameters", "parameter", "samples", "estimates", "global_sensitivity"})
_INTERVAL_REPORT_KEYS = frozenset(
    {"status", "distribution", "probability", "confidence_interval", "global_bounds", "parameter", "lower", "upper", "unit", "strategy", "evaluated_points"}
)
_NON_CLAIM_SWEEP = {"interpretation": "parameter_sensitivity_under_stated_model", "physical_validity": "not_assessed"}
_NON_CLAIM_INTERVAL = {
    "interpretation": "declared_input_interval_under_stated_model",
    "physical_validity": "not_assessed",
    "real_world_prediction": False,
}
_COUNT_NON_CLAIM_SWEEP = {"interpretation": "comparison_count_change_for_stated_implementations", "measures_runtime": False}
_COUNT_NON_CLAIM_INTERVAL = {
    "interpretation": "declared_input_interval_for_stated_implementations",
    "measures_runtime": False,
    "real_world_prediction": False,
}
# Sensitivity and interval reports only summarise final position and velocity for both
# one-dimensional engines; constant jerk adds final acceleration to comparisons only.
_SWEEP_PROFILES: dict[str, dict[str, Any]] = {
    "c4/constant-acceleration": {
        "inputs": _CA_SWEEP_INPUTS,
        "parameters": frozenset(_CA_SWEEP_INPUTS),
        "outputs": _CA_METRIC_UNITS,
        "point": _ca_point,
        "observed": _ca_observed,
        "sweep_keys": _SWEEP_REPORT_KEYS,
        "interval_keys": _INTERVAL_REPORT_KEYS | {"observed_final_position", "observed_final_velocity"},
        "sweep_claims": {},
        "interval_claims": {},
    },
    "c4/constant-jerk": {
        "inputs": _JERK_SWEEP_INPUTS,
        "parameters": frozenset(_JERK_SWEEP_INPUTS),
        "outputs": _CA_METRIC_UNITS,
        "point": _ca_point,
        "observed": _ca_observed,
        "sweep_keys": _SWEEP_REPORT_KEYS,
        "interval_keys": _INTERVAL_REPORT_KEYS | {"observed_final_position", "observed_final_velocity"},
        "sweep_claims": {},
        "interval_claims": {},
    },
    "c4/projectile-motion": {
        "inputs": {**_PROJECTILE_INPUT_UNITS, "sample_count": "1"},
        "parameters": frozenset({"vx0", "vy0"}),
        "outputs": _PROJECTILE_METRIC_UNITS,
        "point": _projectile_point,
        "observed": _projectile_observed,
        "sweep_keys": _SWEEP_REPORT_KEYS | {"input_unit", "held_fixed", *_NON_CLAIM_SWEEP},
        "interval_keys": _INTERVAL_REPORT_KEYS | {"held_fixed", "observed", *_NON_CLAIM_INTERVAL},
        "sweep_claims": _NON_CLAIM_SWEEP,
        "interval_claims": _NON_CLAIM_INTERVAL,
    },
    "c4/simple-harmonic-motion": {
        "inputs": {**_SHM_INPUT_UNITS, "sample_count": "1"},
        "parameters": frozenset({"x0", "v0", "omega"}),
        "outputs": _CA_METRIC_UNITS,
        "point": _ca_point,
        "observed": _ca_observed,
        "sweep_keys": _SWEEP_REPORT_KEYS,
        "interval_keys": _INTERVAL_REPORT_KEYS | {"observed_final_position", "observed_final_velocity"},
        "sweep_claims": {},
        "interval_claims": {},
    },
    "c4/sorting-comparisons": {
        "inputs": _SORTING_INPUT_UNITS,
        "parameters": frozenset(_SORTING_INPUT_UNITS),
        "outputs": _SORTING_METRIC_UNITS,
        "point": _sorting_point,
        "observed": _sorting_observed,
        "sweep_keys": _SWEEP_REPORT_KEYS | {"input_unit", "held_fixed", *_COUNT_NON_CLAIM_SWEEP},
        "interval_keys": _INTERVAL_REPORT_KEYS | {"held_fixed", "observed", *_COUNT_NON_CLAIM_INTERVAL},
        "sweep_claims": _COUNT_NON_CLAIM_SWEEP,
        "interval_claims": _COUNT_NON_CLAIM_INTERVAL,
    },
    "c4/heap-sort-comparisons": {
        "inputs": _SORTING_INPUT_UNITS,
        "parameters": frozenset(_SORTING_INPUT_UNITS),
        "outputs": _HEAP_METRIC_UNITS,
        "point": _heap_point,
        "observed": _heap_observed,
        "sweep_keys": _SWEEP_REPORT_KEYS | {"input_unit", "held_fixed", *_COUNT_NON_CLAIM_SWEEP},
        "interval_keys": _INTERVAL_REPORT_KEYS | {"held_fixed", "observed", *_COUNT_NON_CLAIM_INTERVAL},
        "sweep_claims": _COUNT_NON_CLAIM_SWEEP,
        "interval_claims": _COUNT_NON_CLAIM_INTERVAL,
    },
}
_FIXED_RUN_IDS = {"baseline": "sim-c4base000001", "candidate": "sim-c4cand000001"}
_SWEEP_RUN_IDS = {"sensitivity": "sim-c4sens{:06d}", "uncertainty": "sim-c4uncert{:05d}"}


def _audit_sweeps(record: dict[str, Any], runs: list[Any], engine: object) -> dict[str, Any]:
    """Tie comparisons and every sweep point to one audited run, then recompute the summaries.

    Runs must appear exactly as C4 issues them: baseline, candidate, sensitivity points,
    then interval points, each with its fixed request id. A result fingerprint is not
    accepted as evidence of this association.
    """
    profile = _SWEEP_PROFILES.get(engine)
    if profile is None:
        return _decision("rejected", "unsupported")
    sensitivity = record.get("sensitivity")
    uncertainty = record.get("uncertainty")
    if sensitivity is not None:
        if not isinstance(sensitivity, dict):
            return _decision("rejected", "malformed")
        if sensitivity.get("global_sensitivity") is not False:
            return _decision("rejected", "overstated")
        if any(sensitivity.get(key) != value for key, value in profile["sweep_claims"].items()):
            return _decision("rejected", "overstated")
    if not isinstance(uncertainty, dict):
        return _decision("rejected", "missing_metric")
    if any(uncertainty.get(key) is not None for key in ("distribution", "probability", "confidence_interval")):
        return _decision("rejected", "unsupported")
    if uncertainty.get("global_bounds") not in (None, False):
        return _decision("rejected", "overstated")
    status = uncertainty.get("status")
    if status == "not_assessed":
        if set(uncertainty) != {"status", "distribution", "reason"}:
            return _decision("rejected", "overstated")
    elif status != "observed_range":
        return _decision("unverifiable", "uncertainty_status")
    elif any(uncertainty.get(key) != value for key, value in profile["interval_claims"].items()):
        return _decision("rejected", "overstated")
    sweep_points = _report_points(sensitivity, "samples")
    interval_points = _report_points(uncertainty if status == "observed_range" else None, "evaluated_points")
    if sweep_points is None or interval_points is None:
        return _decision("rejected", "missing_metric")
    layout = [
        *_FIXED_RUN_IDS.items(),
        *(("sensitivity", _SWEEP_RUN_IDS["sensitivity"].format(index)) for index in range(1, len(sweep_points) + 1)),
        *(("uncertainty", _SWEEP_RUN_IDS["uncertainty"].format(index)) for index in range(1, len(interval_points) + 1)),
    ]
    if len(runs) != len(layout) or any(
        not isinstance(run, dict) or run.get("role") != role or run.get("request_id") != request_id
        for run, (role, request_id) in zip(runs, layout)
    ):
        return _decision("rejected", "inconsistent_metadata")
    baseline, candidate = runs[0], runs[1]
    metrics = [row.get("metric") for row in record.get("comparisons") or []]
    if len(metrics) != len(set(metrics)):
        return _decision("rejected", "inconsistent_metadata")
    for row in record.get("comparisons") or []:
        if row["baseline_value"] != baseline.get(row["metric"]) or row["candidate_value"] != candidate.get(row["metric"]):
            return _decision("rejected", "inconsistent_metric")
    if sensitivity is not None:
        checked = _audit_sweep_report(sensitivity, runs[2 : 2 + len(sweep_points)], candidate["configuration"], profile, "sensitivity")
        if checked["status"] != "matched":
            return checked
    if status == "observed_range":
        checked = _audit_sweep_report(uncertainty, runs[2 + len(sweep_points) :], candidate["configuration"], profile, "uncertainty")
        if checked["status"] != "matched":
            return checked
    return _bound_to_request(record, runs)


_ENGINE_BY_OPERATION = {contract.operation: contract.evaluation_engine for contract in OPERATION_CONTRACTS}
_VARIED_BY_OPERATION = {contract.operation: contract.varied_parameters for contract in OPERATION_CONTRACTS}
_REQUEST_KEYS = frozenset(
    {
        "schema_version", "specification_fingerprint", "template_id", "template_version", "simulator_version",
        "baseline", "candidate", "metrics", "absolute_tolerance", "relative_tolerance", "sampling_strategy",
        "sensitivity", "uncertainty",
    }
)
_MAX_REQUEST_TOLERANCE = 1e-6


def _audit_request(record: dict[str, Any], engine: object, expected: str | None) -> dict[str, Any]:
    """Check the recorded validated request: canonical form, fingerprint, and identity."""
    request = record.get("request")
    if not isinstance(request, dict):
        return _decision("unverifiable", "missing_request")
    if set(request) != _REQUEST_KEYS:
        return _decision("rejected", "request_mismatch")
    try:
        canonical = request_canonical_body(request, request["specification_fingerprint"])
    except (KeyError, TypeError, ValueError, AttributeError):
        return _decision("rejected", "request_mismatch")
    if canonical != request:
        return _decision("rejected", "request_mismatch")
    fingerprint = canonical_fingerprint(request)
    if record.get("request_fingerprint") != fingerprint or (expected is not None and expected != fingerprint):
        return _decision("rejected", "fingerprint_mismatch")
    if request["specification_fingerprint"] != record.get("specification_fingerprint"):
        return _decision("rejected", "request_mismatch")
    template = get_template(request["template_id"], request["template_version"])
    provenance = record["provenance"]
    if (
        template is None
        or template["operation_version"] != request["simulator_version"]
        or _ENGINE_BY_OPERATION.get(template["operation"]) != engine
        or provenance.get("template_id") != request["template_id"]
        or provenance.get("template_version") != request["template_version"]
        or provenance.get("simulator_version") != request["simulator_version"]
        or provenance.get("sampling_strategy") != request["sampling_strategy"]
    ):
        return _decision("rejected", "request_mismatch")
    units = {item["name"]: item["unit"] for item in template["parameters"]}
    for role in ("baseline", "candidate"):
        settings = request[role]
        if sorted(item["name"] for item in settings) != sorted(units):
            return _decision("rejected", "request_mismatch")
        if any(item["unit"] != units[item["name"]] for item in settings):
            return _decision("rejected", "invalid_unit")
    basis = _comparison_basis_problem(record, template)
    if basis is not None:
        return basis
    for key in ("absolute_tolerance", "relative_tolerance"):
        if not 0.0 <= request[key] <= _MAX_REQUEST_TOLERANCE:
            return _decision("rejected", "limit_exceeded")
    for key in ("sensitivity", "uncertainty"):
        sweep = request[key]
        if sweep is not None and (sweep["parameter"] not in units or sweep["unit"] != units[sweep["parameter"]]):
            return _decision("rejected", "request_mismatch")
    return _decision("matched", None)


def _comparison_basis_problem(record: dict[str, Any], template: dict[str, Any]) -> dict[str, Any] | None:
    """Baseline and candidate share every setting except evaluated ones, which sit at the template reference.

    A recorded ``comparison_basis`` must describe exactly that difference.
    """
    request = record["request"]
    varied = _VARIED_BY_OPERATION.get(template["operation"], frozenset())
    reference = {item["name"]: float(item["value"]) for item in template["baseline"]}
    baseline = {item["name"]: float(item["value"]) for item in request["baseline"]}
    candidate = {item["name"]: float(item["value"]) for item in request["candidate"]}
    changed = sorted(name for name in candidate if baseline[name] != candidate[name])
    if any(name not in varied or baseline[name] != reference[name] for name in changed):
        return _decision("rejected", "baseline_mismatch")
    recorded = record.get("comparison_basis")
    if recorded is None:
        return None
    units = {item["name"]: item["unit"] for item in request["candidate"]}
    expected = {
        "rule": "planned_scenario_with_template_reference",
        "changed_parameters": changed,
        "differences": [
            {"parameter": name, "unit": units[name], "baseline": baseline[name], "candidate": candidate[name]}
            for name in changed
        ],
        "fixed": [{"name": name, "value": candidate[name], "unit": units[name]} for name in sorted(candidate) if name not in changed],
        "baseline_is_ground_truth": False,
    }
    if recorded != expected:
        return _decision("rejected", "baseline_mismatch")
    return None


def _bound_to_request(record: dict[str, Any], runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Settings and sweeps actually run must be the ones in the validated request."""
    request = record["request"]
    if sorted(row["metric"] for row in record["comparisons"]) != request["metrics"]:
        return _decision("rejected", "request_mismatch")
    for role, run in (("baseline", runs[0]), ("candidate", runs[1])):
        if {item["name"]: item["value"] for item in request[role]} != run["configuration"]:
            return _decision("rejected", "request_mismatch")
    sensitivity = record.get("sensitivity")
    uncertainty = record.get("uncertainty")
    reports = (
        (request["sensitivity"], sensitivity, "samples", None if sensitivity is None else sensitivity.get("parameter")),
        (
            request["uncertainty"],
            uncertainty if uncertainty.get("status") == "observed_range" else None,
            "evaluated_points",
            uncertainty.get("parameter"),
        ),
    )
    for requested, report, key, parameter in reports:
        if (requested is None) != (report is None):
            return _decision("rejected", "request_mismatch")
        if requested is None:
            continue
        if parameter != requested["parameter"] or report.get("strategy") != request["sampling_strategy"]:
            return _decision("rejected", "request_mismatch")
        unit = report.get("unit", report.get("input_unit"))
        if unit is not None and unit != requested["unit"]:
            return _decision("rejected", "request_mismatch")
        if [point["input"] for point in report[key]] != _requested_inputs(requested):
            return _decision("rejected", "request_mismatch")
    return _decision("matched", None)


def _requested_inputs(sweep: dict[str, Any]) -> list[float]:
    """Inputs C4 plans for a validated sweep.

    Python float arithmetic is deterministic and JSON keeps floats exactly, so the evaluated
    inputs must equal these bit for bit. Both endpoints are the requested bounds themselves.
    """
    lower, upper, count = float(sweep["lower"]), float(sweep["upper"]), int(sweep["samples"])
    inner = [lower + (upper - lower) * index / (count - 1) for index in range(1, count - 1)]
    return [lower, *inner, upper]


def _report_points(report: object, key: str) -> list[dict[str, Any]] | None:
    if report is None:
        return []
    points = report.get(key) if isinstance(report, dict) else None
    if not isinstance(points, list) or len(points) < 2 or not all(isinstance(point, dict) for point in points):
        return None
    return points


def _audit_sweep_report(
    report: dict[str, Any],
    sweep_runs: list[dict[str, Any]],
    candidate: dict[str, Any],
    profile: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    parameter = report.get("parameter")
    if parameter not in profile["parameters"] or parameter not in candidate:
        return _decision("rejected", "unsupported")
    if set(report) != profile[f"{'sweep' if kind == 'sensitivity' else 'interval'}_keys"]:
        return _decision("rejected", "inconsistent_metadata")
    if report.get("strategy") != "linspace_endpoints":
        return _decision("rejected", "inconsistent_metadata")
    unit = profile["inputs"][parameter]
    others = sorted(name for name in candidate if name != parameter)
    if "held_fixed" in report and report["held_fixed"] != others:
        return _decision("rejected", "inconsistent_metadata")
    points = report["samples" if kind == "sensitivity" else "evaluated_points"]
    checked = _sweep_points_match(points, parameter, unit, sweep_runs, candidate, profile, kind)
    if checked["status"] != "matched":
        return checked
    outputs = profile["outputs"]
    if kind == "sensitivity":
        if report.get("varied_parameters") != 1 or report.get("input_unit", unit) != unit:
            return _decision("rejected", "inconsistent_metadata")
        return _audit_estimates(report.get("estimates"), points, parameter, unit, outputs)
    if report.get("unit") != unit:
        return _decision("rejected", "invalid_unit")
    if report.get("lower") != points[0]["input"] or report.get("upper") != points[-1]["input"]:
        return _decision("rejected", "inconsistent_metric")
    for metric, metric_unit in outputs.items():
        reported = profile["observed"](report, metric, metric_unit)
        if reported == "invalid_unit":
            return _decision("rejected", "invalid_unit")
        if not isinstance(reported, dict):
            return _decision("rejected", "missing_metric")
        if reported.get("kind") != "observed_on_evaluated_points":
            return _decision("rejected", "overstated")
        values = [float(point[metric]) for point in points]
        if reported.get("minimum") != min(values) or reported.get("maximum") != max(values):
            return _decision("rejected", "inconsistent_metric")
    return _decision("matched", None)


def _sweep_points_match(
    points: list[dict[str, Any]],
    parameter: str,
    unit: str,
    sweep_runs: list[dict[str, Any]],
    candidate: dict[str, Any],
    profile: dict[str, Any],
    kind: str,
) -> dict[str, Any]:
    if len(points) > MAX_SWEEP_SAMPLES:
        return _decision("rejected", "limit_exceeded")
    if len(sweep_runs) != len(points):
        return _decision("rejected", "inconsistent_metadata")
    inputs = [point.get("input") for point in points]
    if not all(_finite_number(value) for value in inputs) or not inputs[0] < inputs[-1]:
        return _decision("rejected", "inconsistent_metric")
    first, last, steps = float(inputs[0]), float(inputs[-1]), len(inputs) - 1
    spacing_limit = _METRIC_TOLERANCE * max(1.0, abs(first), abs(last))
    for index, (point, run) in enumerate(zip(points, sweep_runs)):
        if recomputed_absolute(float(point["input"]), first + (last - first) * index / steps) > spacing_limit:
            return _decision("rejected", "inconsistent_metric")
        problem = profile["point"](point, parameter, unit, kind)
        if problem is not None:
            return _decision("rejected", problem)
        config = run.get("configuration")
        if not isinstance(config, dict) or set(config) != set(candidate) or config[parameter] != point["input"]:
            return _decision("rejected", "inconsistent_metadata")
        if any(config[name] != candidate[name] for name in candidate if name != parameter):
            return _decision("rejected", "inconsistent_metadata")
        for metric in profile["outputs"]:
            if not _finite_number(point[metric]) or not _finite_number(run.get(metric)):
                return _decision("rejected", "non_finite")
            if point[metric] != run[metric]:
                return _decision("rejected", "inconsistent_metric")
    return _decision("matched", None)


def _audit_estimates(
    estimates: object, points: list[dict[str, Any]], parameter: str, unit: str, outputs: dict[str, str]
) -> dict[str, Any]:
    if not isinstance(estimates, list) or not all(isinstance(item, dict) for item in estimates):
        return _decision("rejected", "missing_metric")
    if sorted(str(item.get("output")) for item in estimates) != sorted(outputs):
        return _decision("rejected", "missing_metric")
    first, last = points[0], points[-1]
    for estimate in estimates:
        output_unit = outputs[estimate["output"]]
        if estimate.get("input_parameter") != parameter:
            return _decision("rejected", "inconsistent_metadata")
        if estimate.get("finite_difference_definition") != "(output_last-output_first)/(input_last-input_first)":
            return _decision("rejected", "inconsistent_metadata")
        if (
            estimate.get("output_unit") != output_unit
            or estimate.get("input_unit") != unit
            or estimate.get("sensitivity_unit") != f"{output_unit}/({unit})"
        ):
            return _decision("rejected", "invalid_unit")
        before, after = float(first[estimate["output"]]), float(last[estimate["output"]])
        expected = (
            (estimate.get("finite_difference"), recomputed_slope(before, after, float(first["input"]), float(last["input"]))),
            (estimate.get("absolute_output_change"), recomputed_absolute(after, before)),
            (estimate.get("relative_output_change"), recomputed_relative(after, before)),
        )
        for reported, wanted in expected:
            if not _finite_number(reported) or recomputed_absolute(float(reported), wanted) > _METRIC_TOLERANCE:
                return _decision("rejected", "inconsistent_metric")
    return _decision("matched", None)


def _finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _sample_structure(samples: list[Any]) -> dict[str, Any] | None:
    times: list[float] = []
    for sample in samples:
        if not isinstance(sample, dict):
            return _decision("rejected", "malformed")
        for key in ("time", "position", "velocity"):
            value = sample.get(key)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
                return _decision("rejected", "non_finite")
        if sample.get("position_unit", "m") != "m" or sample.get("velocity_unit", "m/s") != "m/s" or sample.get("time_unit", "s") != "s":
            return _decision("rejected", "invalid_unit")
        dimension = sample.get("position_dimension")
        if dimension not in (None, "length"):
            return _decision("rejected", "incompatible_dimensions")
        times.append(float(sample["time"]))
    if len(times) != len(set(times)):
        return _decision("rejected", "duplicated_sample")
    if times != sorted(times):
        return _decision("rejected", "reordered_sample")
    return None


def _simulation_inputs(raw: object) -> dict[str, float] | None:
    if not isinstance(raw, dict):
        return None
    parsed: dict[str, float] = {}
    units = {"x0": "m", "v0": "m/s", "acceleration": "m/s^2", "duration": "s"}
    for name, unit in units.items():
        item = raw.get(name)
        if not isinstance(item, dict) or item.get("unit") != unit:
            return None
        value = item.get("value")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)):
            return None
        parsed[name] = float(value)
    count = raw.get("sample_count")
    if isinstance(count, bool) or not isinstance(count, int):
        return None
    parsed["sample_count"] = float(count)
    return parsed


def _overstated(record: dict[str, Any]) -> dict[str, Any] | None:
    if record.get("hypothesis_confirmation") is not False or record.get("hypothesis_established") is not False:
        return _decision("rejected", "overstated")
    if record.get("baseline_is_ground_truth") is not False:
        return _decision("rejected", "overstated")
    if record.get("experiment_execution_budget") not in (0, None) or record.get("experiment_executed") not in (False, None):
        return _decision("rejected", "limit_exceeded")
    if record.get("statistical_significance") not in (None,):
        return _decision("rejected", "overstated")
    for key in ("physical_validity", "scientific_discovery"):
        if record.get(key) not in (None, "not_established", "not_assessed"):
            return _decision("rejected", "overstated")
    provenance = record.get("provenance")
    if isinstance(provenance, dict) and provenance.get("hypothesis_confirmation") not in (None, False):
        return _decision("rejected", "overstated")
    return None


def _result_body(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "specification_fingerprint": record.get("specification_fingerprint"),
        "request_fingerprint": record.get("request_fingerprint"),
        "comparisons": record.get("comparisons"),
        "sensitivity": record.get("sensitivity"),
        "uncertainty": record.get("uncertainty"),
        "numerical_error": record.get("numerical_error"),
        "runs": record.get("runs"),
    }


def _canonical_sweep(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        return None
    return {
        "parameter": value["parameter"],
        "lower": float(value["lower"]),
        "upper": float(value["upper"]),
        "samples": int(value["samples"]),
        "unit": value["unit"],
    }


def _canonical_settings(settings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [{"name": item["name"], "value": float(item["value"]), "unit": item["unit"]} for item in settings]
    return sorted(rows, key=lambda item: item["name"])


def _sorted_models(items: list[Any]) -> list[dict[str, Any]]:
    dumped = [item.model_dump(mode="json") for item in items]
    return sorted(dumped, key=lambda item: str(item.get("name", "")))


def _decision(status: str, code: str | None, observed_error: float | None = None) -> dict[str, Any]:
    return {"status": status, "code": code, "observed_error": observed_error}


def _property(name: str, ok: bool) -> dict[str, Any]:
    return {"property": name, "status": "matched" if ok else "rejected", "code": None if ok else "property_failed"}


def _case(case_id: str, audited: dict[str, Any]) -> dict[str, Any]:
    return {"case_id": case_id, "status": audited["status"], "code": audited["code"], "accepted": audited["status"] == "matched"}


def _named_failure(case_id: str, outcome: dict[str, Any]) -> dict[str, Any]:
    accepted = bool(outcome.get("successful_output"))
    return {
        "case_id": case_id,
        "status": "rejected" if outcome.get("status") in {"rejected", "failed", "incomplete"} or outcome.get("code") else outcome.get("status"),
        "code": outcome.get("code"),
        "executed": outcome.get("executed"),
        "accepted": accepted,
    }


def _copy_samples(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    copied["samples"] = [dict(sample) for sample in record["samples"]]
    copied["comparison"] = dict(record["comparison"])
    return copied


def _corrupt_sample(record: dict[str, Any], field: str, delta: float, case_id: str) -> tuple[str, dict[str, Any]]:
    copied = _copy_samples(record)
    copied["samples"][-1][field] = copied["samples"][-1][field] + delta
    return case_id, copied


def _drop_sample(record: dict[str, Any]) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"] = copied["samples"][:-1]
    return copied


def _duplicate_time(record: dict[str, Any]) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"][-1]["time"] = copied["samples"][0]["time"]
    return copied


def _reorder_samples(record: dict[str, Any]) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"] = list(reversed(copied["samples"]))
    return copied


def _replace_time(record: dict[str, Any], time: float) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"][-1]["time"] = time
    return copied


def _replace_value(record: dict[str, Any], field: str, value: float) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"][-1][field] = value
    return copied


def _replace_unit(record: dict[str, Any], unit: str) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"][-1]["position_unit"] = unit
    return copied


def _replace_dimension(record: dict[str, Any]) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["samples"][-1]["position_dimension"] = "time"
    return copied


def _without(record: dict[str, Any], key: str) -> dict[str, Any]:
    copied = dict(record)
    copied.pop(key, None)
    return copied


def _replace(record: dict[str, Any], key: str, value: object) -> dict[str, Any]:
    copied = dict(record)
    copied[key] = value
    return copied


def _fabricate(record: dict[str, Any]) -> dict[str, Any]:
    copied = _copy_samples(record)
    copied["executed"] = False
    copied["status"] = "completed"
    return copied


def _replace_provenance(record: dict[str, Any], key: str, value: str) -> dict[str, Any]:
    copied = dict(record)
    copied["provenance"] = dict(record["provenance"])
    copied["provenance"][key] = value
    return copied


def _change_metric(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    copied["comparisons"] = [dict(item) for item in record["comparisons"]]
    copied["comparisons"][0]["absolute_difference"] = copied["comparisons"][0]["absolute_difference"] + 1.0
    return copied


def _flag_sensitivity(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    copied["sensitivity"] = dict(record["sensitivity"])
    copied["sensitivity"]["global_sensitivity"] = True
    return copied


def _flag_bounds(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    copied["uncertainty"] = dict(record["uncertainty"])
    copied["uncertainty"]["global_bounds"] = True
    return copied


def _fabricate_evaluation(record: dict[str, Any]) -> dict[str, Any]:
    copied = dict(record)
    copied["executed"] = False
    copied["status"] = "completed"
    return copied
