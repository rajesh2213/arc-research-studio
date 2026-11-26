"""Bounded two-dimensional projectile motion under uniform gravity, without drag.

Samples come from the closed-form equations

    x(t)  = x0 + vx0*t            vx(t) = vx0           ax(t) = 0
    y(t)  = y0 + vy0*t - g*t^2/2  vy(t) = vy0 - g*t     ay(t) = -g

with g > 0 acting in the negative y direction. A second path advances the state
between sample times with the exact constant-acceleration step; the two must
agree within the request's tolerances. The module accepts only numbers, never
caller expressions, acceleration functions, or code, and does not spend the
experiment-execution budget. Agreement shows that ARC computes this model for
the given inputs. It does not assess physical validity.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from science.constant_acceleration import (
    MAX_ABS_STATE,
    MAX_DURATION_SECONDS,
    MAX_NEWTONIAN_SPEED,
    MAX_SAMPLE_COUNT,
    ScalarInput,
    _contains_secret,
    sample_times,
)
from science.dimensions import equation_dimensions, parse_dimension
from science.expressions import Equation, ExpressionError, parse_expression

PROJECTILE_SCHEMA_VERSION = 1
PROJECTILE_SIMULATOR_NAME = "projectile_motion"
PROJECTILE_SIMULATOR_VERSION = "d1.3"
_REQUEST_ID = re.compile(r"^sim-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_UNITS = {
    "position_unit": "m",
    "velocity_unit": "m/s",
    "acceleration_unit": "m/s^2",
    "time_unit": "s",
}
_FIELDS = {
    "request_id",
    "simulator",
    "simulator_version",
    "task_id",
    "question",
    "x0",
    "y0",
    "vx0",
    "vy0",
    "g",
    "duration",
    "sample_count",
    "absolute_tolerance",
    "relative_tolerance",
    "assumptions",
    "schema_version",
    *_UNITS,
}
# Requests naming physics outside this model are refused by name, not approximated.
UNSUPPORTED_MODEL_FIELDS = frozenset(
    {
        "drag",
        "drag_coefficient",
        "air_resistance",
        "air_density",
        "cross_sectional_area",
        "mass",
        "wind",
        "wind_velocity",
        "lift",
        "propulsion",
        "thrust",
        "coriolis",
        "earth_rotation",
        "angular_velocity",
        "gravity_function",
        "gravity_gradient",
        "gravity_vector",
        "variable_gravity",
        "altitude_dependent_gravity",
        "acceleration",
        "acceleration_function",
        "ax",
        "ay",
        "az",
        "z0",
        "vz0",
        "jerk",
    }
)
_NUMERIC = ("x0", "y0", "vx0", "vy0", "g", "duration", "absolute_tolerance", "relative_tolerance")
_MESSAGES = {
    "malformed": "Simulation request is invalid",
    "non_finite": "Simulation input is not finite",
    "invalid_duration": "Duration is not valid",
    "invalid_sample_count": "Sample count is not valid",
    "invalid_gravity": "Gravitational magnitude must be positive",
    "limit_exceeded": "Simulation limit exceeded",
    "outside_model_envelope": "Requested motion is outside the projectile model",
    "unsupported_model": "Requested physics is outside the projectile model",
    "unknown_unit": "Unit is not supported",
    "unsupported_parameter": "Simulation parameter is not supported",
    "unsupported": "Simulation parameter is not supported",
    "output_overflow": "Simulation output is not finite",
    "reference_mismatch": "Closed-form samples do not match the exact step",
    "incompatible_dimensions": "Dimensions are not compatible",
}
_CODES = (
    "non_finite",
    "invalid_duration",
    "invalid_sample_count",
    "invalid_gravity",
    "limit_exceeded",
    "unknown_unit",
    "unsupported_parameter",
    "unsupported",
)
MODEL_ASSUMPTIONS = (
    "Motion is two-dimensional in Cartesian x and y.",
    "Gravity is uniform and constant, with magnitude g acting in the negative y direction.",
    "Air resistance, wind, propulsion, Coriolis force, and varying gravity are outside this model.",
    "Peak speed over the interval stays below 0.01c.",
)
_WARNINGS = (
    "Agreement covers the closed-form projectile model for these inputs only.",
    "physical_validity is not_assessed; this result is not empirical validation.",
)
X_FORMULA = "x0 + vx0*t"
Y_FORMULA = "y0 + vy0*t - (1/2)*g*t^2"
VX_FORMULA = "vx0"
VY_FORMULA = "vy0 - g*t"
AX_FORMULA = "0"
AY_FORMULA = "-g"


class ProjectileRequest(BaseModel):
    """One projectile request. Creating it does not run the computation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    simulator: Literal["projectile_motion"] = "projectile_motion"
    simulator_version: Literal["d1.3"] = "d1.3"
    task_id: str | None = None
    question: str | None = None
    x0: float
    y0: float
    vx0: float
    vy0: float
    g: float
    duration: float
    sample_count: int
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"
    acceleration_unit: Literal["m/s^2"] = "m/s^2"
    time_unit: Literal["s"] = "s"
    absolute_tolerance: float = 1e-8
    relative_tolerance: float = 1e-8
    assumptions: list[str] = Field(default_factory=list)
    schema_version: int = PROJECTILE_SCHEMA_VERSION

    @field_validator("request_id")
    @classmethod
    def _request_id(cls, value: str) -> str:
        if not isinstance(value, str) or _REQUEST_ID.fullmatch(value) is None:
            raise ValueError("malformed")
        return value

    @field_validator("task_id")
    @classmethod
    def _task_id(cls, value: str | None) -> str | None:
        if value is not None and (not isinstance(value, str) or _TASK_ID.fullmatch(value) is None):
            raise ValueError("malformed")
        return value

    @field_validator("question")
    @classmethod
    def _question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise ValueError("malformed")
        return value.strip()

    @field_validator("assumptions")
    @classmethod
    def _assumptions(cls, values: list[str]) -> list[str]:
        if len(values) > 8 or any(not isinstance(item, str) or not item.strip() or len(item) > 200 for item in values):
            raise ValueError("malformed")
        return [item.strip() for item in values]

    @field_validator(*_NUMERIC, mode="before")
    @classmethod
    def _numeric(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("malformed")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non_finite")
        return number

    @field_validator("sample_count", "schema_version", mode="before")
    @classmethod
    def _ints(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("malformed")
        return value

    @model_validator(mode="after")
    def _bounds(self) -> ProjectileRequest:
        if self.schema_version != PROJECTILE_SCHEMA_VERSION:
            raise ValueError("malformed")
        if self.duration < 0 or (self.duration == 0 and self.sample_count != 1):
            raise ValueError("invalid_duration")
        if self.sample_count < 1:
            raise ValueError("invalid_sample_count")
        if self.g <= 0:
            raise ValueError("invalid_gravity")
        if (
            self.sample_count > MAX_SAMPLE_COUNT
            or self.duration > MAX_DURATION_SECONDS
            or any(abs(value) > MAX_ABS_STATE for value in (self.x0, self.y0, self.vx0, self.vy0, self.g))
        ):
            raise ValueError("limit_exceeded")
        if not (0 <= self.absolute_tolerance <= 1 and 0 <= self.relative_tolerance <= 1):
            raise ValueError("malformed")
        return self


class ProjectileSample(BaseModel):
    """State at one deterministic sample time."""

    model_config = ConfigDict(extra="forbid")

    index: int
    time: float
    x: float
    y: float
    vx: float
    vy: float
    ax: float
    ay: float
    time_unit: Literal["s"] = "s"
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"
    acceleration_unit: Literal["m/s^2"] = "m/s^2"

    @field_validator("time", "x", "y", "vx", "vy", "ax", "ay")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("non_finite")
        return value


class ProjectileInputs(BaseModel):
    """Validated inputs echoed with units."""

    model_config = ConfigDict(extra="forbid")

    x0: ScalarInput
    y0: ScalarInput
    vx0: ScalarInput
    vy0: ScalarInput
    g: ScalarInput
    duration: ScalarInput
    sample_count: int


class ProjectileConsistency(BaseModel):
    """Largest difference between closed-form samples and the exact step."""

    model_config = ConfigDict(extra="forbid")

    within_tolerance: bool
    check: Literal["closed_form_vs_exact_projectile_step"] = "closed_form_vs_exact_projectile_step"
    acceptance_rule: Literal["abs(step-closed_form) <= atol + rtol * abs(closed_form)"] = (
        "abs(step-closed_form) <= atol + rtol * abs(closed_form)"
    )
    absolute_tolerance: float
    relative_tolerance: float
    max_absolute_position_error: float
    max_absolute_velocity_error: float


class ProjectileProvenance(BaseModel):
    """Fixed identity of this bounded operation."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["d1.3/projectile-motion"] = "d1.3/projectile-motion"
    simulator: Literal["projectile_motion"] = "projectile_motion"
    simulator_version: Literal["d1.3"] = "d1.3"
    method: Literal["closed_form_projectile"] = "closed_form_projectile"
    x_formula: Literal["x0 + vx0*t"] = X_FORMULA
    y_formula: Literal["y0 + vy0*t - (1/2)*g*t^2"] = Y_FORMULA
    vx_formula: Literal["vx0"] = VX_FORMULA
    vy_formula: Literal["vy0 - g*t"] = VY_FORMULA
    ax_formula: Literal["0"] = AX_FORMULA
    ay_formula: Literal["-g"] = AY_FORMULA
    gravity_direction: Literal["negative_y"] = "negative_y"
    numerical_integration: Literal[False] = False
    dimensional_check: Literal["c1"] = "c1"
    dimensional_valid: bool | None = None
    bounded_computation: Literal[True] = True
    general_experiment: Literal[False] = False
    spends_experiment_budget: Literal[False] = False
    agent_tool: Literal[False] = False


class ProjectileResult(BaseModel):
    """One finished or refused projectile computation."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int = PROJECTILE_SCHEMA_VERSION
    executed: bool
    status: Literal["completed", "failed"]
    model: Literal["projectile_motion"] = "projectile_motion"
    numerical_integration: Literal[False] = False
    inputs: ProjectileInputs | None = None
    samples: list[ProjectileSample] = Field(default_factory=list)
    consistency: ProjectileConsistency | None = None
    errors: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    physical_validity: Literal["not_assessed"] = "not_assessed"
    scientific_discovery: Literal["not_established"] = "not_established"
    hypothesis_confirmation: Literal[False] = False
    hypothesis_established: Literal[False] = False
    baseline_is_ground_truth: Literal[False] = False
    statistical_significance: None = None
    experiment_execution_budget: Literal[0] = 0
    experiment_executed: Literal[False] = False
    provenance: ProjectileProvenance

    @model_validator(mode="after")
    def _consistent(self) -> ProjectileResult:
        if self.status == "completed":
            if not self.executed or self.errors or not self.samples:
                raise ValueError("malformed")
            if self.consistency is None or not self.consistency.within_tolerance:
                raise ValueError("malformed")
        if not self.executed and self.samples:
            raise ValueError("malformed")
        return self


def closed_form_projectile_state(
    x0: float, y0: float, vx0: float, vy0: float, g: float, time: float
) -> tuple[float, float, float, float, float, float]:
    """x, y, vx, vy, ax, ay at one time from the closed form."""
    return (
        x0 + vx0 * time,
        y0 + vy0 * time - 0.5 * g * time * time,
        vx0,
        vy0 - g * time,
        0.0,
        -g,
    )


def projectile_peak_speed(vx0: float, vy0: float, g: float, duration: float) -> float:
    """Largest speed on [0, duration].

    speed^2 = vx0^2 + (vy0 - g*t)^2 is a convex quadratic in t, so its maximum on
    a closed interval is at an endpoint, whichever samples are requested.
    """
    return max(math.hypot(vx0, vy0), math.hypot(vx0, vy0 - g * duration))


def simulate_projectile_motion(raw: ProjectileRequest | dict[str, object]) -> ProjectileResult:
    """Validate one request, evaluate the closed form, and cross-check with the exact step."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if isinstance(raw, ProjectileRequest):
        request = raw
    elif isinstance(raw, dict):
        refused = _precheck(raw)
        if refused is not None:
            return refused
        try:
            request = ProjectileRequest.model_validate(raw)
        except ValidationError as exc:
            return _refused(_safe_request_id(raw), _code_from(exc), _safe_task_id(raw))
    else:
        return _refused("sim-rejected", "malformed")
    if projectile_peak_speed(request.vx0, request.vy0, request.g, request.duration) >= MAX_NEWTONIAN_SPEED:
        return _refused(request.request_id, "outside_model_envelope", request.task_id)
    if _contains_secret(request.model_dump(mode="json")):
        return _refused(request.request_id, "malformed")
    if not _equations_compatible():
        return _finished(request, executed=False, code="incompatible_dimensions", dimensional_valid=False)
    times = sample_times(request.duration, request.sample_count)
    args = (request.x0, request.y0, request.vx0, request.vy0, request.g)
    closed = [closed_form_projectile_state(*args, t) for t in times]
    stepped = _exact_steps(*args, times)
    values = [v for row in closed + stepped for v in row]
    if not all(math.isfinite(v) for v in values):
        return _finished(request, executed=True, code="output_overflow", dimensional_valid=True)
    consistency = _consistency(closed, stepped, request.absolute_tolerance, request.relative_tolerance)
    samples = [
        ProjectileSample(index=i, time=t, x=x, y=y, vx=vx, vy=vy, ax=ax, ay=ay)
        for i, (t, (x, y, vx, vy, ax, ay)) in enumerate(zip(times, closed))
    ]
    code = None if consistency.within_tolerance else "reference_mismatch"
    return _finished(
        request,
        executed=True,
        code=code,
        dimensional_valid=True,
        samples=samples if code is None else [],
        consistency=consistency,
    )


def _exact_steps(
    x0: float, y0: float, vx0: float, vy0: float, g: float, times: list[float]
) -> list[tuple[float, float, float, float, float, float]]:
    x, y, vx, vy = float(x0), float(y0), float(vx0), float(vy0)
    rows = [(x, y, vx, vy, 0.0, -g)]
    for previous, current in zip(times, times[1:]):
        dt = current - previous
        x = x + vx * dt
        y = y + vy * dt - 0.5 * g * dt * dt
        vy = vy - g * dt
        rows.append((x, y, vx, vy, 0.0, -g))
    return rows


def _consistency(
    closed: list[tuple[float, ...]],
    stepped: list[tuple[float, ...]],
    atol: float,
    rtol: float,
) -> ProjectileConsistency:
    within = all(
        abs(s - c) <= atol + rtol * abs(c)
        for step_row, closed_row in zip(stepped, closed)
        for s, c in zip(step_row, closed_row)
    )
    return ProjectileConsistency(
        within_tolerance=within,
        absolute_tolerance=atol,
        relative_tolerance=rtol,
        max_absolute_position_error=max(max(abs(s[0] - c[0]), abs(s[1] - c[1])) for s, c in zip(stepped, closed)),
        max_absolute_velocity_error=max(max(abs(s[2] - c[2]), abs(s[3] - c[3])) for s, c in zip(stepped, closed)),
    )


def _precheck(raw: dict[str, object]) -> ProjectileResult | None:
    request_id, task_id = _safe_request_id(raw), _safe_task_id(raw)
    if _contains_secret(raw):
        return _refused(request_id, "malformed")
    if set(raw) & UNSUPPORTED_MODEL_FIELDS:
        return _refused(request_id, "unsupported_model", task_id)
    if set(raw) - _FIELDS:
        return _refused(request_id, "unsupported_parameter", task_id)
    for key, expected in _UNITS.items():
        if key in raw and raw[key] != expected:
            return _refused(request_id, "unknown_unit", task_id)
    for key in _NUMERIC:
        value = raw.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            return _refused(request_id, "non_finite", task_id)
    if raw.get("simulator", PROJECTILE_SIMULATOR_NAME) != PROJECTILE_SIMULATOR_NAME:
        return _refused(request_id, "unsupported", task_id)
    if raw.get("simulator_version", PROJECTILE_SIMULATOR_VERSION) != PROJECTILE_SIMULATOR_VERSION:
        return _refused(request_id, "unsupported", task_id)
    motion = [raw.get(key) for key in ("vx0", "vy0", "g", "duration")]
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in motion):
        vx0, vy0, g, duration = (float(value) for value in motion)
        in_bounds = (
            0 <= duration <= MAX_DURATION_SECONDS
            and 0 < g <= MAX_ABS_STATE
            and abs(vx0) <= MAX_ABS_STATE
            and abs(vy0) <= MAX_ABS_STATE
        )
        if in_bounds and projectile_peak_speed(vx0, vy0, g, duration) >= MAX_NEWTONIAN_SPEED:
            return _refused(request_id, "outside_model_envelope", task_id)
    return None


def _equations_compatible() -> bool:
    names = {
        "x": "length", "y": "length", "x0": "length", "y0": "length",
        "vx": "velocity", "vy": "velocity", "vx0": "velocity", "vy0": "velocity",
        "ay": "acceleration", "g": "acceleration", "t": "time",
    }
    declared = {name: parse_dimension(dimension) for name, dimension in names.items()}
    try:
        checks: list[str] = []
        for text in (
            f"x = {X_FORMULA}",
            f"y = {Y_FORMULA}",
            f"vx = {VX_FORMULA}",
            f"vy = {VY_FORMULA}",
            f"ay = {AY_FORMULA}",
        ):
            equation = parse_expression(text)
            if not isinstance(equation, Equation):
                return False
            equation_dimensions(equation, declared, checks)
    except ExpressionError:
        return False
    return True


def _finished(
    request: ProjectileRequest,
    *,
    executed: bool,
    code: str | None,
    dimensional_valid: bool | None,
    samples: list[ProjectileSample] | None = None,
    consistency: ProjectileConsistency | None = None,
) -> ProjectileResult:
    checks = ["schema", "units", "dimensions"]
    if executed:
        checks += ["finite_outputs", "step_consistency"] if consistency is not None else ["finite_outputs"]
    return ProjectileResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question if executed else None,
        executed=executed,
        status="completed" if code is None else "failed",
        inputs=ProjectileInputs(
            x0=ScalarInput(value=request.x0, unit="m"),
            y0=ScalarInput(value=request.y0, unit="m"),
            vx0=ScalarInput(value=request.vx0, unit="m/s"),
            vy0=ScalarInput(value=request.vy0, unit="m/s"),
            g=ScalarInput(value=request.g, unit="m/s^2"),
            duration=ScalarInput(value=request.duration, unit="s"),
            sample_count=request.sample_count,
        ),
        samples=samples or [],
        consistency=consistency,
        errors=[] if code is None else [{"code": code, "message": _MESSAGES[code]}],
        warnings=list(_WARNINGS) if executed else [],
        assumptions=list(MODEL_ASSUMPTIONS) + list(request.assumptions) if executed else [],
        checks=checks,
        provenance=ProjectileProvenance(dimensional_valid=dimensional_valid),
    )


def _refused(request_id: str, code: str, task_id: str | None = None) -> ProjectileResult:
    return ProjectileResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        task_id=task_id,
        executed=False,
        status="failed",
        errors=[{"code": code, "message": _MESSAGES[code]}],
        checks=["schema"],
        provenance=ProjectileProvenance(),
    )


def _safe_request_id(raw: dict[str, object]) -> str:
    value = raw.get("request_id")
    if isinstance(value, str) and _REQUEST_ID.fullmatch(value) and not _contains_secret(value):
        return value
    return "sim-rejected"


def _safe_task_id(raw: dict[str, object]) -> str | None:
    value = raw.get("task_id")
    if isinstance(value, str) and _TASK_ID.fullmatch(value) and not _contains_secret(value):
        return value
    return None


def _result_id(request_id: str) -> str:
    suffix = request_id.removeprefix("sim-") if _REQUEST_ID.fullmatch(request_id) else "rejected"
    return f"projres-{suffix}"


def _code_from(exc: ValidationError) -> str:
    text = str(exc)
    for code in _CODES:
        if code in text:
            return code
    return "malformed"
