"""Approved experiment templates.

A template names one registered operation and the limits that a specification
may use. Loading a template does not run the operation.
"""

from __future__ import annotations

from typing import Any

from science.constant_acceleration import (
    MAX_ABS_STATE,
    MAX_DURATION_SECONDS,
    MAX_SAMPLE_COUNT,
    SIMULATOR_VERSION,
)
from science.constant_jerk import JERK_SIMULATOR_VERSION
from science.constant_jerk import MODEL_ASSUMPTIONS as JERK_MODEL_ASSUMPTIONS
from science.operation_contract import SIMULATION_OPERATIONS
from science.projectile_motion import MODEL_ASSUMPTIONS as PROJECTILE_MODEL_ASSUMPTIONS
from science.projectile_motion import PROJECTILE_SIMULATOR_VERSION
from science.simple_harmonic_motion import MODEL_ASSUMPTIONS as SHM_MODEL_ASSUMPTIONS
from science.simple_harmonic_motion import SHM_SIMULATOR_VERSION
from science.heap_sort_comparisons import HEAP_REPEATED_KEYS_ASSUMPTIONS, HEAP_SIMULATOR_VERSION
from science.sorting_comparisons import MAX_INPUT_SIZE, REPEATED_KEYS_ASSUMPTIONS, SORTING_SIMULATOR_VERSION

TEMPLATE_SCHEMA_VERSION = 1
APPROVED_OPERATIONS = SIMULATION_OPERATIONS

_ASSUMPTIONS = (
    "Acceleration is constant.",
    "Motion is one-dimensional.",
    "Air resistance, time-varying forces, and relativity are outside this model.",
)
_SUCCESS = (
    "Every sample is finite.",
    "The maximum absolute error is within the absolute tolerance.",
    "The maximum relative error is within the relative tolerance.",
)
_FAILURES = (
    "A sample is non-finite.",
    "A sample exceeds the configured tolerance.",
    "An input is outside the template range.",
)
_OUTPUTS = (
    {"name": "time", "unit": "s", "dimension": "time"},
    {"name": "position", "unit": "m", "dimension": "length"},
    {"name": "velocity", "unit": "m/s", "dimension": "velocity"},
)


def _parameter(
    name: str,
    unit: str,
    dimension: str,
    minimum: float,
    maximum: float,
    baseline: float,
    *,
    integer: bool = False,
) -> dict[str, Any]:
    return {
        "name": name,
        "unit": unit,
        "dimension": dimension,
        "minimum": minimum,
        "maximum": maximum,
        "baseline": baseline,
        "integer": integer,
    }


CONSTANT_ACCELERATION = {
    "template_id": "constant_acceleration",
    "template_version": "1",
    "schema_version": TEMPLATE_SCHEMA_VERSION,
    "operation": "simulate_constant_acceleration",
    "operation_version": SIMULATOR_VERSION,
    "objective": "Compare planned samples with the closed-form constant-acceleration reference.",
    "validation_procedure": "Compare every sample with the closed-form reference.",
    "assumptions": _ASSUMPTIONS,
    "parameters": (
        _parameter("x0", "m", "length", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("v0", "m/s", "velocity", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("acceleration", "m/s^2", "acceleration", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("duration", "s", "time", 0.0, MAX_DURATION_SECONDS, 1.0),
        _parameter("sample_count", "1", "dimensionless", 1, MAX_SAMPLE_COUNT, 2, integer=True),
    ),
    "dependent_outputs": ("position", "velocity"),
    "baseline": (
        {"name": "x0", "value": 0.0, "unit": "m"},
        {"name": "v0", "value": 0.0, "unit": "m/s"},
        {"name": "acceleration", "value": 0.0, "unit": "m/s^2"},
        {"name": "duration", "value": 1.0, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ),
    "expected_outputs": _OUTPUTS,
    "metrics": ("max_absolute_error", "max_relative_error"),
    "success_criteria": _SUCCESS,
    "failure_conditions": _FAILURES,
    "default_absolute_tolerance": 1e-8,
    "default_relative_tolerance": 1e-8,
    "max_absolute_tolerance": 1e-6,
    "max_relative_tolerance": 1e-6,
    "max_trials": 1,
    "resource_limits": {
        "max_sample_count": MAX_SAMPLE_COUNT,
        "max_duration_seconds": MAX_DURATION_SECONDS,
        "max_abs_state": MAX_ABS_STATE,
        "max_trials": 1,
        "max_absolute_tolerance": 1e-6,
        "max_relative_tolerance": 1e-6,
        "experiment_execution_budget": 0,
    },
    "prerequisites": (
        "The operation simulate_constant_acceleration is registered.",
        "The experiment-execution budget is zero.",
    ),
    "cross_constraints": ("Zero duration accepts one sample.",),
}


CONSTANT_JERK = {
    "template_id": "constant_jerk",
    "template_version": "1",
    "schema_version": TEMPLATE_SCHEMA_VERSION,
    "operation": "simulate_constant_jerk",
    "operation_version": JERK_SIMULATOR_VERSION,
    "objective": "Compare planned samples with the closed-form constant-jerk model.",
    "validation_procedure": "Compare every closed-form sample with the exact constant-jerk step.",
    "assumptions": JERK_MODEL_ASSUMPTIONS,
    "parameters": (
        _parameter("x0", "m", "length", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("v0", "m/s", "velocity", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("a0", "m/s^2", "acceleration", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("jerk", "m/s^3", "jerk", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("duration", "s", "time", 0.0, MAX_DURATION_SECONDS, 1.0),
        _parameter("sample_count", "1", "dimensionless", 1, MAX_SAMPLE_COUNT, 2, integer=True),
    ),
    "dependent_outputs": ("position", "velocity", "acceleration"),
    "baseline": (
        {"name": "x0", "value": 0.0, "unit": "m"},
        {"name": "v0", "value": 0.0, "unit": "m/s"},
        {"name": "a0", "value": 0.0, "unit": "m/s^2"},
        {"name": "jerk", "value": 0.0, "unit": "m/s^3"},
        {"name": "duration", "value": 1.0, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ),
    "expected_outputs": (*_OUTPUTS, {"name": "acceleration", "unit": "m/s^2", "dimension": "acceleration"}),
    "metrics": ("max_absolute_error", "max_relative_error"),
    "success_criteria": _SUCCESS,
    "failure_conditions": (*_FAILURES, "Peak speed reaches 0.01c."),
    "default_absolute_tolerance": 1e-8,
    "default_relative_tolerance": 1e-8,
    "max_absolute_tolerance": 1e-6,
    "max_relative_tolerance": 1e-6,
    "max_trials": 1,
    "resource_limits": {
        "max_sample_count": MAX_SAMPLE_COUNT,
        "max_duration_seconds": MAX_DURATION_SECONDS,
        "max_abs_state": MAX_ABS_STATE,
        "max_trials": 1,
        "max_absolute_tolerance": 1e-6,
        "max_relative_tolerance": 1e-6,
        "experiment_execution_budget": 0,
    },
    "prerequisites": (
        "The operation simulate_constant_jerk is registered.",
        "The experiment-execution budget is zero.",
    ),
    "cross_constraints": ("Zero duration accepts one sample.", "Peak speed stays below 0.01c."),
    "model_envelope": "constant_jerk_peak_speed",
}


PROJECTILE_MOTION = {
    "template_id": "projectile_motion",
    "template_version": "1",
    "schema_version": TEMPLATE_SCHEMA_VERSION,
    "operation": "simulate_projectile_motion",
    "operation_version": PROJECTILE_SIMULATOR_VERSION,
    "objective": "Compare planned samples with the closed-form two-dimensional projectile model.",
    "validation_procedure": "Compare every closed-form sample with the exact constant-gravity step.",
    "assumptions": PROJECTILE_MODEL_ASSUMPTIONS,
    "parameters": (
        _parameter("x0", "m", "length", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("y0", "m", "length", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("vx0", "m/s", "velocity", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("vy0", "m/s", "velocity", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("g", "m/s^2", "acceleration", 0.0, MAX_ABS_STATE, 9.81),
        _parameter("duration", "s", "time", 0.0, MAX_DURATION_SECONDS, 1.0),
        _parameter("sample_count", "1", "dimensionless", 1, MAX_SAMPLE_COUNT, 2, integer=True),
    ),
    "dependent_outputs": ("x", "y", "vx", "vy"),
    "baseline": (
        {"name": "x0", "value": 0.0, "unit": "m"},
        {"name": "y0", "value": 0.0, "unit": "m"},
        {"name": "vx0", "value": 0.0, "unit": "m/s"},
        {"name": "vy0", "value": 0.0, "unit": "m/s"},
        {"name": "g", "value": 9.81, "unit": "m/s^2"},
        {"name": "duration", "value": 1.0, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ),
    "expected_outputs": (
        {"name": "time", "unit": "s", "dimension": "time"},
        {"name": "x", "unit": "m", "dimension": "length"},
        {"name": "y", "unit": "m", "dimension": "length"},
        {"name": "vx", "unit": "m/s", "dimension": "velocity"},
        {"name": "vy", "unit": "m/s", "dimension": "velocity"},
        {"name": "ay", "unit": "m/s^2", "dimension": "acceleration"},
    ),
    "metrics": ("max_absolute_error", "max_relative_error"),
    "success_criteria": _SUCCESS,
    "failure_conditions": (*_FAILURES, "Gravity is not positive.", "Peak speed reaches 0.01c."),
    "default_absolute_tolerance": 1e-8,
    "default_relative_tolerance": 1e-8,
    "max_absolute_tolerance": 1e-6,
    "max_relative_tolerance": 1e-6,
    "max_trials": 1,
    "resource_limits": {
        "max_sample_count": MAX_SAMPLE_COUNT,
        "max_duration_seconds": MAX_DURATION_SECONDS,
        "max_abs_state": MAX_ABS_STATE,
        "max_trials": 1,
        "max_absolute_tolerance": 1e-6,
        "max_relative_tolerance": 1e-6,
        "experiment_execution_budget": 0,
    },
    "prerequisites": (
        "The operation simulate_projectile_motion is registered.",
        "The experiment-execution budget is zero.",
    ),
    "cross_constraints": ("Zero duration accepts one sample.", "g is positive.", "Peak speed stays below 0.01c."),
    "model_envelope": "projectile_peak_speed",
}


SIMPLE_HARMONIC_MOTION = {
    "template_id": "simple_harmonic_motion",
    "template_version": "1",
    "schema_version": TEMPLATE_SCHEMA_VERSION,
    "operation": "simulate_simple_harmonic_motion",
    "operation_version": SHM_SIMULATOR_VERSION,
    "objective": "Compare planned samples with the closed-form ideal harmonic-oscillator model.",
    "validation_procedure": "Compare every state-equation sample with the amplitude-phase form.",
    "assumptions": SHM_MODEL_ASSUMPTIONS,
    "parameters": (
        _parameter("x0", "m", "length", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("v0", "m/s", "velocity", -MAX_ABS_STATE, MAX_ABS_STATE, 0.0),
        _parameter("omega", "rad/s", "frequency", 0.0, MAX_ABS_STATE, 1.0),
        _parameter("duration", "s", "time", 0.0, MAX_DURATION_SECONDS, 1.0),
        _parameter("sample_count", "1", "dimensionless", 1, MAX_SAMPLE_COUNT, 2, integer=True),
    ),
    "dependent_outputs": ("position", "velocity", "acceleration"),
    "baseline": (
        {"name": "x0", "value": 0.0, "unit": "m"},
        {"name": "v0", "value": 0.0, "unit": "m/s"},
        {"name": "omega", "value": 1.0, "unit": "rad/s"},
        {"name": "duration", "value": 1.0, "unit": "s"},
        {"name": "sample_count", "value": 2, "unit": "1"},
    ),
    "expected_outputs": (*_OUTPUTS, {"name": "acceleration", "unit": "m/s^2", "dimension": "acceleration"}),
    "metrics": ("max_absolute_error", "max_relative_error"),
    "success_criteria": _SUCCESS,
    "failure_conditions": (
        *_FAILURES,
        "Angular frequency is not positive.",
        "Amplitude exceeds the state limit or omega*duration exceeds the phase limit.",
        "Peak speed omega*A reaches 0.01c.",
    ),
    "default_absolute_tolerance": 1e-8,
    "default_relative_tolerance": 1e-8,
    "max_absolute_tolerance": 1e-6,
    "max_relative_tolerance": 1e-6,
    "max_trials": 1,
    "resource_limits": {
        "max_sample_count": MAX_SAMPLE_COUNT,
        "max_duration_seconds": MAX_DURATION_SECONDS,
        "max_abs_state": MAX_ABS_STATE,
        "max_trials": 1,
        "max_absolute_tolerance": 1e-6,
        "max_relative_tolerance": 1e-6,
        "experiment_execution_budget": 0,
    },
    "prerequisites": (
        "The operation simulate_simple_harmonic_motion is registered.",
        "The experiment-execution budget is zero.",
    ),
    "cross_constraints": (
        "Zero duration accepts one sample.",
        "omega is positive.",
        "Amplitude and omega*duration stay within their limits.",
        "Peak speed omega*A stays below 0.01c.",
    ),
    "model_envelope": "harmonic_envelope",
}


_COUNT_OUTPUTS = (
    {"name": "insertion_sort_comparisons", "unit": "1", "dimension": "dimensionless"},
    {"name": "merge_sort_comparisons", "unit": "1", "dimension": "dimensionless"},
)

SORTING_COMPARISONS = {
    "template_id": "sorting_comparisons",
    "template_version": "3",
    "schema_version": TEMPLATE_SCHEMA_VERSION,
    "operation": "count_sorting_comparisons",
    "operation_version": SORTING_SIMULATOR_VERSION,
    "objective": (
        "Count element comparisons of insertion sort and merge sort on an input whose prefix is reversed in runs, "
        "with keys repeated in groups of g."
    ),
    "validation_procedure": "Recompute both counts from inversions, prefix minima, and merge tails without running either sort.",
    "assumptions": REPEATED_KEYS_ASSUMPTIONS,
    "parameters": (
        _parameter("input_size", "1", "dimensionless", 1, MAX_INPUT_SIZE, 16, integer=True),
        _parameter("reversed_prefix", "1", "dimensionless", 0, MAX_INPUT_SIZE, 0, integer=True),
        _parameter("run_length", "1", "dimensionless", 1, MAX_INPUT_SIZE, MAX_INPUT_SIZE, integer=True),
        _parameter("key_repeat", "1", "dimensionless", 1, MAX_INPUT_SIZE, 1, integer=True),
    ),
    "dependent_outputs": ("insertion_sort_comparisons", "merge_sort_comparisons"),
    "baseline": (
        {"name": "input_size", "value": 16, "unit": "1"},
        {"name": "reversed_prefix", "value": 0, "unit": "1"},
        {"name": "run_length", "value": MAX_INPUT_SIZE, "unit": "1"},
        {"name": "key_repeat", "value": 1, "unit": "1"},
    ),
    "expected_outputs": _COUNT_OUTPUTS,
    "metrics": ("exact_count_match",),
    "success_criteria": (
        "Both implementations return the sorted input.",
        "Every count equals the independently recomputed count exactly.",
    ),
    "failure_conditions": (
        "A sorting output is not the sorted input.",
        "A count differs from the independent recomputation.",
        "An input is outside the template range or the reversed prefix exceeds the input size.",
    ),
    "default_absolute_tolerance": 0.0,
    "default_relative_tolerance": 0.0,
    "max_absolute_tolerance": 1e-6,
    "max_relative_tolerance": 1e-6,
    "max_trials": 1,
    "resource_limits": {
        "max_input_size": MAX_INPUT_SIZE,
        "max_trials": 1,
        "max_absolute_tolerance": 1e-6,
        "max_relative_tolerance": 1e-6,
        "experiment_execution_budget": 0,
    },
    "prerequisites": (
        "The operation count_sorting_comparisons is registered.",
        "The experiment-execution budget is zero.",
    ),
    "cross_constraints": (
        "reversed_prefix is at most input_size.",
        "run_length at least reversed_prefix gives one reversed run, the reversed-prefix input.",
        "key_repeat g replaces each value v by v // g; g = 1 keeps distinct keys and g >= input_size makes all keys equal.",
        "Counts are compared exactly; tolerances are not used.",
    ),
    "model_envelope": "reversed_prefix_within_size",
}

HEAP_SORT_COMPARISONS = {
    "template_id": "heap_sort_comparisons",
    "template_version": "2",
    "schema_version": TEMPLATE_SCHEMA_VERSION,
    "operation": "count_heap_sort_comparisons",
    "operation_version": HEAP_SIMULATOR_VERSION,
    "objective": (
        "Count key-to-key comparisons of a bottom-up heap sort on an input whose prefix is reversed in runs, "
        "with keys repeated in groups of g."
    ),
    "validation_procedure": "Recount by moving a hole and charging each sift-down level its number of children.",
    "assumptions": HEAP_REPEATED_KEYS_ASSUMPTIONS,
    "parameters": SORTING_COMPARISONS["parameters"],
    "dependent_outputs": ("heap_sort_comparisons",),
    "baseline": SORTING_COMPARISONS["baseline"],
    "expected_outputs": ({"name": "heap_sort_comparisons", "unit": "1", "dimension": "dimensionless"},),
    "metrics": ("exact_count_match",),
    "success_criteria": (
        "The heap sort returns the sorted input.",
        "Build and extraction counts equal the independent recount exactly.",
    ),
    "failure_conditions": (
        "The heap sort output is not the sorted input.",
        "A count differs from the independent recount.",
        "An input is outside the template range or the reversed prefix exceeds the input size.",
    ),
    "default_absolute_tolerance": 0.0,
    "default_relative_tolerance": 0.0,
    "max_absolute_tolerance": 1e-6,
    "max_relative_tolerance": 1e-6,
    "max_trials": 1,
    "resource_limits": SORTING_COMPARISONS["resource_limits"],
    "prerequisites": (
        "The operation count_heap_sort_comparisons is registered.",
        "The experiment-execution budget is zero.",
    ),
    "cross_constraints": (
        "reversed_prefix is at most input_size.",
        "run_length at least reversed_prefix gives one reversed run, the reversed-prefix input.",
        "key_repeat g replaces each value v by v // g; g = 1 keeps distinct keys and g >= input_size makes all keys equal.",
        "Only key-to-key comparisons are counted; index checks are not.",
        "Counts are compared exactly; tolerances are not used.",
    ),
    "model_envelope": "reversed_prefix_within_size",
}


TEMPLATES = {
    "constant_acceleration": CONSTANT_ACCELERATION,
    "constant_jerk": CONSTANT_JERK,
    "projectile_motion": PROJECTILE_MOTION,
    "simple_harmonic_motion": SIMPLE_HARMONIC_MOTION,
    "sorting_comparisons": SORTING_COMPARISONS,
    "heap_sort_comparisons": HEAP_SORT_COMPARISONS,
}


def get_template(template_id: str, template_version: str) -> dict[str, Any] | None:
    """Return one approved template. An unknown id returns none."""
    template = TEMPLATES.get(template_id)
    if template is None or template["template_version"] != template_version:
        return None
    return template
