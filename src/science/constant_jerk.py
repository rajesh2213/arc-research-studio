"""Bounded one-dimensional motion under constant jerk.

Samples come from the closed-form equations

    a(t) = a0 + j*t
    v(t) = v0 + a0*t + (1/2)*j*t^2
    x(t) = x0 + v0*t + (1/2)*a0*t^2 + (1/6)*j*t^3

A second path advances the same state between sample times with the exact
constant-jerk step. For a cubic the Taylor step terminates, so this is not a
numerical integration scheme. The two paths must agree within the request's
tolerances. The module accepts only numbers, never caller expressions or code,
and does not spend the experiment-execution budget. Agreement shows that ARC
computes this model for the given inputs. It does not assess physical validity.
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

JERK_SCHEMA_VERSION = 1
JERK_SIMULATOR_NAME = "constant_jerk"
JERK_SIMULATOR_VERSION = "d1.2"
_REQUEST_ID = re.compile(r"^sim-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_UNITS = {
    "position_unit": "m",
    "velocity_unit": "m/s",
    "acceleration_unit": "m/s^2",
    "jerk_unit": "m/s^3",
    "time_unit": "s",
}
_FIELDS = {
    "request_id",
    "simulator",
    "simulator_version",
    "task_id",
    "question",
    "x0",
    "v0",
    "a0",
    "jerk",
    "duration",
    "sample_count",
    "absolute_tolerance",
    "relative_tolerance",
    "assumptions",
    "schema_version",
    *_UNITS,
}
_NUMERIC = ("x0", "v0", "a0", "jerk", "duration", "absolute_tolerance", "relative_tolerance")
_MESSAGES = {
    "malformed": "Simulation request is invalid",
    "non_finite": "Simulation input is not finite",
    "invalid_duration": "Duration is not valid",
    "invalid_sample_count": "Sample count is not valid",
    "limit_exceeded": "Simulation limit exceeded",
    "outside_model_envelope": "Requested motion is outside the constant-jerk model",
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
    "limit_exceeded",
    "unknown_unit",
    "unsupported_parameter",
    "unsupported",
)
MODEL_ASSUMPTIONS = (
    "Jerk is constant, so acceleration changes linearly with time.",
    "Motion is one-dimensional.",
    "Drag, other velocity-dependent forces, and relativity are outside this model.",
    "Peak speed over the interval stays below 0.01c.",
)
_WARNINGS = (
    "Agreement covers the closed-form constant-jerk model for these inputs only.",
    "physical_validity is not_assessed; this result is not empirical validation.",
)
POSITION_FORMULA = "x0 + v0*t + (1/2)*a0*t^2 + (1/6)*j*t^3"
VELOCITY_FORMULA = "v0 + a0*t + (1/2)*j*t^2"
ACCELERATION_FORMULA = "a0 + j*t"


class ConstantJerkRequest(BaseModel):
    """One constant-jerk request. Creating it does not run the computation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    simulator: Literal["constant_jerk"] = "constant_jerk"
    simulator_version: Literal["d1.2"] = "d1.2"
    task_id: str | None = None
    question: str | None = None
    x0: float
    v0: float
    a0: float
    jerk: float
    duration: float
    sample_count: int
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"
    acceleration_unit: Literal["m/s^2"] = "m/s^2"
    jerk_unit: Literal["m/s^3"] = "m/s^3"
    time_unit: Literal["s"] = "s"
    absolute_tolerance: float = 1e-8
    relative_tolerance: float = 1e-8
    assumptions: list[str] = Field(default_factory=list)
    schema_version: int = JERK_SCHEMA_VERSION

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
    def _bounds(self) -> ConstantJerkRequest:
        if self.schema_version != JERK_SCHEMA_VERSION:
            raise ValueError("malformed")
        if self.duration < 0 or (self.duration == 0 and self.sample_count != 1):
            raise ValueError("invalid_duration")
        if self.sample_count < 1:
            raise ValueError("invalid_sample_count")
        if (
            self.sample_count > MAX_SAMPLE_COUNT
            or self.duration > MAX_DURATION_SECONDS
            or any(abs(value) > MAX_ABS_STATE for value in (self.x0, self.v0, self.a0, self.jerk))
        ):
            raise ValueError("limit_exceeded")
        if not (0 <= self.absolute_tolerance <= 1 and 0 <= self.relative_tolerance <= 1):
            raise ValueError("malformed")
        return self


class JerkSample(BaseModel):
    """State at one deterministic sample time."""

    model_config = ConfigDict(extra="forbid")

    index: int
    time: float
    position: float
    velocity: float
    acceleration: float
    time_unit: Literal["s"] = "s"
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"
    acceleration_unit: Literal["m/s^2"] = "m/s^2"

    @field_validator("time", "position", "velocity", "acceleration")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("non_finite")
        return value


class JerkInputs(BaseModel):
    """Validated inputs echoed with units."""

    model_config = ConfigDict(extra="forbid")

    x0: ScalarInput
    v0: ScalarInput
    a0: ScalarInput
    jerk: ScalarInput
    duration: ScalarInput
    sample_count: int


class StepConsistency(BaseModel):
    """Largest difference between closed-form samples and the exact step."""

    model_config = ConfigDict(extra="forbid")

    within_tolerance: bool
    check: Literal["closed_form_vs_exact_constant_jerk_step"] = "closed_form_vs_exact_constant_jerk_step"
    acceptance_rule: Literal["abs(step-closed_form) <= atol + rtol * abs(closed_form)"] = (
        "abs(step-closed_form) <= atol + rtol * abs(closed_form)"
    )
    absolute_tolerance: float
    relative_tolerance: float
    max_absolute_position_error: float
    max_absolute_velocity_error: float
    max_absolute_acceleration_error: float


class JerkProvenance(BaseModel):
    """Fixed identity of this bounded operation."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["d1.2/constant-jerk"] = "d1.2/constant-jerk"
    simulator: Literal["constant_jerk"] = "constant_jerk"
    simulator_version: Literal["d1.2"] = "d1.2"
    method: Literal["closed_form_constant_jerk"] = "closed_form_constant_jerk"
    position_formula: Literal["x0 + v0*t + (1/2)*a0*t^2 + (1/6)*j*t^3"] = POSITION_FORMULA
    velocity_formula: Literal["v0 + a0*t + (1/2)*j*t^2"] = VELOCITY_FORMULA
    acceleration_formula: Literal["a0 + j*t"] = ACCELERATION_FORMULA
    numerical_integration: Literal[False] = False
    dimensional_check: Literal["c1"] = "c1"
    dimensional_valid: bool | None = None
    bounded_computation: Literal[True] = True
    general_experiment: Literal[False] = False
    spends_experiment_budget: Literal[False] = False
    agent_tool: Literal[False] = False


class ConstantJerkResult(BaseModel):
    """One finished or refused constant-jerk computation."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int = JERK_SCHEMA_VERSION
    executed: bool
    status: Literal["completed", "failed"]
    model: Literal["constant_jerk"] = "constant_jerk"
    numerical_integration: Literal[False] = False
    inputs: JerkInputs | None = None
    samples: list[JerkSample] = Field(default_factory=list)
    consistency: StepConsistency | None = None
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
    provenance: JerkProvenance

    @model_validator(mode="after")
    def _consistent(self) -> ConstantJerkResult:
        if self.status == "completed":
            if not self.executed or self.errors or not self.samples:
                raise ValueError("malformed")
            if self.consistency is None or not self.consistency.within_tolerance:
                raise ValueError("malformed")
        if not self.executed and self.samples:
            raise ValueError("malformed")
        return self


def closed_form_jerk_state(
    x0: float, v0: float, a0: float, jerk: float, time: float
) -> tuple[float, float, float]:
    """Position, velocity, and acceleration at one time from the closed form."""
    position = x0 + v0 * time + 0.5 * a0 * time * time + jerk * time * time * time / 6.0
    velocity = v0 + a0 * time + 0.5 * jerk * time * time
    acceleration = a0 + jerk * time
    return position, velocity, acceleration


def peak_speed(v0: float, a0: float, jerk: float, duration: float) -> float:
    """Largest |v(t)| on [0, duration]. v is quadratic, so check both ends and the vertex."""
    candidates = [0.0, duration]
    if jerk != 0.0:
        vertex = -a0 / jerk
        if 0.0 < vertex < duration:
            candidates.append(vertex)
    return max(abs(v0 + a0 * t + 0.5 * jerk * t * t) for t in candidates)


def simulate_constant_jerk(raw: ConstantJerkRequest | dict[str, object]) -> ConstantJerkResult:
    """Validate one request, evaluate the closed form, and cross-check with the exact step."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if isinstance(raw, ConstantJerkRequest):
        request = raw
    elif isinstance(raw, dict):
        refused = _precheck(raw)
        if refused is not None:
            return refused
        try:
            request = ConstantJerkRequest.model_validate(raw)
        except ValidationError as exc:
            return _refused(_safe_request_id(raw), _code_from(exc), _safe_task_id(raw))
    else:
        return _refused("sim-rejected", "malformed")
    if peak_speed(request.v0, request.a0, request.jerk, request.duration) >= MAX_NEWTONIAN_SPEED:
        return _refused(request.request_id, "outside_model_envelope", request.task_id)
    if _contains_secret(request.model_dump(mode="json")):
        return _refused(request.request_id, "malformed")
    if not _equations_compatible():
        return _finished(request, executed=False, code="incompatible_dimensions", dimensional_valid=False)
    times = sample_times(request.duration, request.sample_count)
    closed = [closed_form_jerk_state(request.x0, request.v0, request.a0, request.jerk, t) for t in times]
    stepped = _exact_steps(request.x0, request.v0, request.a0, request.jerk, times)
    values = [v for row in closed + stepped for v in row]
    if not all(math.isfinite(v) for v in values):
        return _finished(request, executed=True, code="output_overflow", dimensional_valid=True)
    consistency = _consistency(closed, stepped, request.absolute_tolerance, request.relative_tolerance)
    samples = [
        JerkSample(index=i, time=t, position=x, velocity=v, acceleration=a)
        for i, (t, (x, v, a)) in enumerate(zip(times, closed))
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
    x0: float, v0: float, a0: float, jerk: float, times: list[float]
) -> list[tuple[float, float, float]]:
    position, velocity, acceleration = float(x0), float(v0), float(a0)
    rows = [(position, velocity, acceleration)]
    for previous, current in zip(times, times[1:]):
        dt = current - previous
        position = position + velocity * dt + 0.5 * acceleration * dt * dt + jerk * dt * dt * dt / 6.0
        velocity = velocity + acceleration * dt + 0.5 * jerk * dt * dt
        acceleration = acceleration + jerk * dt
        rows.append((position, velocity, acceleration))
    return rows


def _consistency(
    closed: list[tuple[float, float, float]],
    stepped: list[tuple[float, float, float]],
    atol: float,
    rtol: float,
) -> StepConsistency:
    errors = [[abs(s - c) for s, c in zip(step_row, closed_row)] for step_row, closed_row in zip(stepped, closed)]
    within = all(
        abs(s - c) <= atol + rtol * abs(c)
        for step_row, closed_row in zip(stepped, closed)
        for s, c in zip(step_row, closed_row)
    )
    return StepConsistency(
        within_tolerance=within,
        absolute_tolerance=atol,
        relative_tolerance=rtol,
        max_absolute_position_error=max(row[0] for row in errors),
        max_absolute_velocity_error=max(row[1] for row in errors),
        max_absolute_acceleration_error=max(row[2] for row in errors),
    )


def _precheck(raw: dict[str, object]) -> ConstantJerkResult | None:
    request_id, task_id = _safe_request_id(raw), _safe_task_id(raw)
    if _contains_secret(raw):
        return _refused(request_id, "malformed")
    if set(raw) - _FIELDS:
        return _refused(request_id, "unsupported_parameter", task_id)
    for key, expected in _UNITS.items():
        if key in raw and raw[key] != expected:
            return _refused(request_id, "unknown_unit", task_id)
    for key in _NUMERIC:
        value = raw.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            return _refused(request_id, "non_finite", task_id)
    if raw.get("simulator", JERK_SIMULATOR_NAME) != JERK_SIMULATOR_NAME:
        return _refused(request_id, "unsupported", task_id)
    if raw.get("simulator_version", JERK_SIMULATOR_VERSION) != JERK_SIMULATOR_VERSION:
        return _refused(request_id, "unsupported", task_id)
    motion = [raw.get(key) for key in ("v0", "a0", "jerk", "duration")]
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in motion):
        try:
            v0, a0, jerk, duration = (float(value) for value in motion)
        except OverflowError:
            return None
        in_bounds = 0 <= duration <= MAX_DURATION_SECONDS and abs(a0) <= MAX_ABS_STATE and abs(jerk) <= MAX_ABS_STATE
        if in_bounds and peak_speed(v0, a0, jerk, duration) >= MAX_NEWTONIAN_SPEED:
            return _refused(request_id, "outside_model_envelope", task_id)
    return None


def _equations_compatible() -> bool:
    declared = {name: parse_dimension(dim) for name, dim in (
        ("x", "length"), ("x0", "length"), ("v", "velocity"), ("v0", "velocity"),
        ("a", "acceleration"), ("a0", "acceleration"), ("t", "time"),
    )}
    declared["j"] = parse_dimension("jerk")
    try:
        checks: list[str] = []
        for text in (
            f"x = {POSITION_FORMULA}",
            f"v = {VELOCITY_FORMULA}",
            f"a = {ACCELERATION_FORMULA}",
        ):
            equation = parse_expression(text)
            if not isinstance(equation, Equation):
                return False
            equation_dimensions(equation, declared, checks)
    except ExpressionError:
        return False
    return True


def _finished(
    request: ConstantJerkRequest,
    *,
    executed: bool,
    code: str | None,
    dimensional_valid: bool | None,
    samples: list[JerkSample] | None = None,
    consistency: StepConsistency | None = None,
) -> ConstantJerkResult:
    checks = ["schema", "units", "dimensions"]
    if executed:
        checks += ["finite_outputs", "step_consistency"] if consistency is not None else ["finite_outputs"]
    return ConstantJerkResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question if executed else None,
        executed=executed,
        status="completed" if code is None else "failed",
        inputs=JerkInputs(
            x0=ScalarInput(value=request.x0, unit="m"),
            v0=ScalarInput(value=request.v0, unit="m/s"),
            a0=ScalarInput(value=request.a0, unit="m/s^2"),
            jerk=ScalarInput(value=request.jerk, unit="m/s^3"),
            duration=ScalarInput(value=request.duration, unit="s"),
            sample_count=request.sample_count,
        ),
        samples=samples or [],
        consistency=consistency,
        errors=[] if code is None else [{"code": code, "message": _MESSAGES[code]}],
        warnings=list(_WARNINGS) if executed else [],
        assumptions=list(MODEL_ASSUMPTIONS) + list(request.assumptions) if executed else [],
        checks=checks,
        provenance=JerkProvenance(dimensional_valid=dimensional_valid),
    )


def _refused(request_id: str, code: str, task_id: str | None = None) -> ConstantJerkResult:
    return ConstantJerkResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        task_id=task_id,
        executed=False,
        status="failed",
        errors=[{"code": code, "message": _MESSAGES[code]}],
        checks=["schema"],
        provenance=JerkProvenance(),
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
    return f"jerkres-{suffix}"


def _code_from(exc: ValidationError) -> str:
    text = str(exc)
    for code in _CODES:
        if code in text:
            return code
    return "malformed"
