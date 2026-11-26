"""Hand-derived constant-acceleration reference cases.

Expected times, positions, and velocities are literals. This module does not
import the simulator, the closed-form checker, or the evaluator, and it does
not compute the expected samples from those implementations.
"""

from __future__ import annotations

VALIDATION_SUITE_VERSION = "c5.1"
POSITION_EQUATION = "x = x0 + v0*t + (1/2)*a*t*t"
VELOCITY_EQUATION = "v = v0 + a*t"
ACCEPTANCE = "abs(observed-reference) <= absolute_tolerance + relative_tolerance*abs(reference)"

REFERENCE_FIXTURES: tuple[dict[str, object], ...] = (
    {
        "fixture_id": "c5coast01",
        "reason": "Zero acceleration must reduce motion to constant velocity.",
        "derivation": "a = 0, so x = 0 + 3*t and v = 3. At t = 0, 1, 2 the positions are 0, 3, 6.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": 3.0,
            "acceleration": 0.0,
            "duration": 2.0,
            "sample_count": 3,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": 3.0},
            {"time": 1.0, "position": 3.0, "velocity": 3.0},
            {"time": 2.0, "position": 6.0, "velocity": 3.0},
        ),
    },
    {
        "fixture_id": "c5rest001",
        "reason": "Positive acceleration from rest sets the one-half factor in position.",
        "derivation": "x0 = 0, v0 = 0, a = 2, t = 1 gives x = (1/2)*2*1 = 1 and v = 2.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 2.0,
            "duration": 1.0,
            "sample_count": 2,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": 0.0},
            {"time": 1.0, "position": 1.0, "velocity": 2.0},
        ),
    },
    {
        "fixture_id": "c5negvel1",
        "reason": "A negative initial velocity moves position in the negative direction.",
        "derivation": "a = 0 and v0 = -4, so x = -4*t. At t = 2, x = -8 and v = -4.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": -4.0,
            "acceleration": 0.0,
            "duration": 2.0,
            "sample_count": 2,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": -4.0},
            {"time": 2.0, "position": -8.0, "velocity": -4.0},
        ),
    },
    {
        "fixture_id": "c5negacc1",
        "reason": "Negative acceleration changes the sign of velocity and position.",
        "derivation": "x0 = 0, v0 = 0, a = -2, t = 3 gives x = (1/2)*(-2)*9 = -9 and v = -6.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": -2.0,
            "duration": 3.0,
            "sample_count": 2,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": 0.0},
            {"time": 3.0, "position": -9.0, "velocity": -6.0},
        ),
    },
    {
        "fixture_id": "c5offset1",
        "reason": "A nonzero initial position is carried through constant-velocity motion.",
        "derivation": "x0 = 5, v0 = 1, a = 0, t = 4 gives x = 5 + 1*4 = 9 and v = 1.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 5.0,
            "v0": 1.0,
            "acceleration": 0.0,
            "duration": 4.0,
            "sample_count": 2,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 5.0, "velocity": 1.0},
            {"time": 4.0, "position": 9.0, "velocity": 1.0},
        ),
    },
    {
        "fixture_id": "c5zerodur",
        "reason": "Zero duration keeps the single sample at the initial state.",
        "derivation": "t = 0, so x = x0 = 7 and v = v0 = -1. No later sample is added.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 7.0,
            "v0": -1.0,
            "acceleration": 3.0,
            "duration": 0.0,
            "sample_count": 1,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 7.0, "velocity": -1.0},
        ),
    },
    {
        "fixture_id": "c5five001",
        "reason": "Interior samples on a uniform grid must match the same closed form.",
        "derivation": (
            "x0 = 1, v0 = 2, a = 4, T = 2, five samples. "
            "t = 0, 0.5, 1, 1.5, 2 gives positions 1, 2.5, 5, 8.5, 13 "
            "and velocities 2, 4, 6, 8, 10."
        ),
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 1.0,
            "v0": 2.0,
            "acceleration": 4.0,
            "duration": 2.0,
            "sample_count": 5,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 1.0, "velocity": 2.0},
            {"time": 0.5, "position": 2.5, "velocity": 4.0},
            {"time": 1.0, "position": 5.0, "velocity": 6.0},
            {"time": 1.5, "position": 8.5, "velocity": 8.0},
            {"time": 2.0, "position": 13.0, "velocity": 10.0},
        ),
    },
    {
        "fixture_id": "c5eighth1",
        "reason": "A non-integer position, one eighth of a metre, must be preserved.",
        "derivation": "x0 = 0, v0 = 0, a = 1, t = 1/2 gives x = (1/2)*(1/2)*(1/2) = 1/8 and v = 1/2.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 1.0,
            "duration": 1.0,
            "sample_count": 3,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": 0.0},
            {"time": 0.5, "position": 0.125, "velocity": 0.5},
            {"time": 1.0, "position": 0.5, "velocity": 1.0},
        ),
    },
    {
        "fixture_id": "c5acclim1",
        "reason": "Acceleration at the supported magnitude limit still has a finite exact output.",
        "derivation": "a = 1000000, t = 1/2, x0 = 0, v0 = 0 gives x = (1/2)*1000000*(1/4) = 125000 and v = 500000.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": 0.0,
            "acceleration": 1_000_000.0,
            "duration": 0.5,
            "sample_count": 2,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": 0.0},
            {"time": 0.5, "position": 125_000.0, "velocity": 500_000.0},
        ),
    },
    {
        "fixture_id": "c5durlim1",
        "reason": "Duration at the supported limit with unit velocity keeps an exact finite position.",
        "derivation": "x0 = 0, v0 = 1, a = 0, t = 1000000 gives x = 1000000 and v = 1.",
        "equation": POSITION_EQUATION,
        "velocity_equation": VELOCITY_EQUATION,
        "absolute_tolerance": 0.0,
        "relative_tolerance": 0.0,
        "inputs": {
            "x0": 0.0,
            "v0": 1.0,
            "acceleration": 0.0,
            "duration": 1_000_000.0,
            "sample_count": 2,
            "position_unit": "m",
            "velocity_unit": "m/s",
            "acceleration_unit": "m/s^2",
            "time_unit": "s",
        },
        "samples": (
            {"time": 0.0, "position": 0.0, "velocity": 1.0},
            {"time": 1_000_000.0, "position": 1_000_000.0, "velocity": 1.0},
        ),
    },
)


def fixture_by_id(fixture_id: str) -> dict[str, object]:
    """Return one hand-derived fixture. An unknown id is an error."""
    for fixture in REFERENCE_FIXTURES:
        if fixture["fixture_id"] == fixture_id:
            return fixture
    raise KeyError(fixture_id)
