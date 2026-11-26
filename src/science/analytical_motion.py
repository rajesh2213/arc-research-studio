"""Closed-form reference for one-dimensional constant acceleration.

This module does not import the simulator. It evaluates

    x(t) = x0 + v0*t + (1/2)*a*t*t
    v(t) = v0 + a*t

and compares caller-supplied samples with that result. Agreement means the
samples match this mathematical model. It does not establish that the model
describes a real physical system.
"""

from __future__ import annotations

import math
from typing import Mapping


def closed_form_state(
    x0: float,
    v0: float,
    acceleration: float,
    time: float,
) -> tuple[float, float]:
    """Position and velocity at one time from the analytical equations."""
    position = x0 + v0 * time + 0.5 * acceleration * time * time
    velocity = v0 + acceleration * time
    return position, velocity


def reference_times(duration: float, sample_count: int) -> list[float]:
    """Times the reference expects. One sample is only the initial instant."""
    if sample_count == 1 or duration == 0.0:
        return [0.0]
    times = [duration * index / (sample_count - 1) for index in range(sample_count)]
    times[0] = 0.0
    times[-1] = float(duration)
    return times


def compare_to_closed_form(
    *,
    x0: float,
    v0: float,
    acceleration: float,
    duration: float,
    sample_count: int,
    samples: list[object],
    absolute_tolerance: float,
    relative_tolerance: float,
) -> dict[str, object]:
    """Compare samples with an independent closed-form evaluation.

    Relative error is ``abs(simulated - reference) / max(abs(reference), 1)``.
    A sample is accepted when
    ``abs(simulated - reference) <= absolute_tolerance + relative_tolerance * abs(reference)``.
    """
    expected = reference_times(duration, sample_count)
    parsed = [_components(sample) for sample in samples]
    if len(parsed) != len(expected) or any(item is None for item in parsed):
        return {"within_tolerance": False, "code": "non_finite" if _non_finite(samples) else "sample_grid"}

    rows = [item for item in parsed if item is not None]
    if any(not math.isfinite(value) for row in rows for value in row):
        return {"within_tolerance": False, "code": "non_finite"}

    final_position, final_velocity = closed_form_state(x0, v0, acceleration, duration)
    if not math.isfinite(final_position) or not math.isfinite(final_velocity):
        return {"within_tolerance": False, "code": "non_finite"}

    max_abs_position = 0.0
    max_abs_velocity = 0.0
    max_relative = 0.0
    within = True
    code: str | None = None
    for (sample_time, position, velocity), time in zip(rows, expected):
        if abs(sample_time - time) > 1e-12:
            within = False
            code = "sample_grid"
        reference_position, reference_velocity = closed_form_state(x0, v0, acceleration, time)
        if not math.isfinite(reference_position) or not math.isfinite(reference_velocity):
            return {"within_tolerance": False, "code": "non_finite"}
        position_error = abs(position - reference_position)
        velocity_error = abs(velocity - reference_velocity)
        max_abs_position = max(max_abs_position, position_error)
        max_abs_velocity = max(max_abs_velocity, velocity_error)
        max_relative = max(
            max_relative,
            position_error / max(abs(reference_position), 1.0),
            velocity_error / max(abs(reference_velocity), 1.0),
        )
        if position_error > absolute_tolerance + relative_tolerance * abs(reference_position):
            within = False
            code = code or "reference_mismatch"
        if velocity_error > absolute_tolerance + relative_tolerance * abs(reference_velocity):
            within = False
            code = code or "reference_mismatch"

    initial_position_error = abs(rows[0][1] - x0)
    initial_velocity_error = abs(rows[0][2] - v0)
    if initial_position_error > absolute_tolerance + relative_tolerance * abs(x0):
        within = False
        code = code or "reference_mismatch"
    if initial_velocity_error > absolute_tolerance + relative_tolerance * abs(v0):
        within = False
        code = code or "reference_mismatch"

    final_time_sampled = sample_count >= 2 or duration == 0.0
    final_position_error: float | None = None
    final_velocity_error: float | None = None
    if final_time_sampled:
        final_position_error = abs(rows[-1][1] - final_position)
        final_velocity_error = abs(rows[-1][2] - final_velocity)
        if final_position_error > absolute_tolerance + relative_tolerance * abs(final_position):
            within = False
            code = code or "reference_mismatch"
        if final_velocity_error > absolute_tolerance + relative_tolerance * abs(final_velocity):
            within = False
            code = code or "reference_mismatch"

    return {
        "within_tolerance": within,
        "absolute_tolerance": absolute_tolerance,
        "relative_tolerance": relative_tolerance,
        "max_absolute_error": max(max_abs_position, max_abs_velocity),
        "max_absolute_position_error": max_abs_position,
        "max_absolute_velocity_error": max_abs_velocity,
        "max_relative_error": max_relative,
        "initial_position_error": initial_position_error,
        "initial_velocity_error": initial_velocity_error,
        "analytical_final_position": final_position,
        "analytical_final_velocity": final_velocity,
        "final_position_error": final_position_error,
        "final_velocity_error": final_velocity_error,
        "final_time_sampled": final_time_sampled,
        "sample_count": sample_count,
        "code": None if within else code or "reference_mismatch",
    }


def _components(sample: object) -> tuple[float, float, float] | None:
    if isinstance(sample, Mapping):
        time = sample.get("time")
        position = sample.get("position")
        velocity = sample.get("velocity")
    else:
        time = getattr(sample, "time", None)
        position = getattr(sample, "position", None)
        velocity = getattr(sample, "velocity", None)
    if isinstance(time, bool) or isinstance(position, bool) or isinstance(velocity, bool):
        return None
    if not isinstance(time, (int, float)) or not isinstance(position, (int, float)):
        return None
    if not isinstance(velocity, (int, float)):
        return None
    return float(time), float(position), float(velocity)


def _non_finite(samples: list[object]) -> bool:
    for sample in samples:
        row = _components(sample)
        if row is not None and any(not math.isfinite(value) for value in row):
            return True
    return False
