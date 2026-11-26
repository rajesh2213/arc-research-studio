"""Bounded one-dimensional motion under constant acceleration.

The simulator advances each interval with the constant-acceleration identity

    x = x + v*dt + (1/2)*a*dt*dt
    v = v + a*dt

That identity is exact for constant acceleration in real arithmetic. It is a
fixed application formula. ``numerical_integration`` stays false. A separate
closed-form reference checks the samples. This module does not accept caller
code, and it does not spend the experiment-execution budget.
"""

from __future__ import annotations

import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from science.analytical_motion import compare_to_closed_form
from science.dimensions import equation_dimensions, parse_dimension, unit_matches
from science.expressions import Equation, ExpressionError, parse_expression

SIMULATION_SCHEMA_VERSION = 1
SIMULATOR_NAME = "constant_acceleration"
SIMULATOR_VERSION = "c2.1"
MAX_SAMPLE_COUNT = 256
MAX_DURATION_SECONDS = 1_000_000.0
MAX_ABS_STATE = 1_000_000.0
SPEED_OF_LIGHT = 299_792_458.0
# Newtonian envelope: peak speed below 1% of c, where 1/sqrt(1 - v^2/c^2) - 1 < 5.1e-5.
MAX_NEWTONIAN_SPEED = 0.01 * SPEED_OF_LIGHT
_REQUEST_ID = re.compile(r"^sim-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_SECRET_MARKERS = ("sk-", "openai_api_key", "database_url")
_FIELDS = {
    "request_id",
    "simulator",
    "simulator_version",
    "task_id",
    "question",
    "x0",
    "v0",
    "acceleration",
    "duration",
    "sample_count",
    "position_unit",
    "velocity_unit",
    "acceleration_unit",
    "time_unit",
    "absolute_tolerance",
    "relative_tolerance",
    "assumptions",
    "schema_version",
}
_UNITS = {
    "position_unit": "m",
    "velocity_unit": "m/s",
    "acceleration_unit": "m/s^2",
    "time_unit": "s",
}
_MESSAGES = {
    "malformed": "Simulation request is invalid",
    "non_finite": "Simulation input is not finite",
    "invalid_duration": "Duration is not valid",
    "invalid_sample_count": "Sample count is not valid",
    "limit_exceeded": "Simulation limit exceeded",
    "outside_model_envelope": "Requested motion is outside the constant-acceleration model",
    "unknown_unit": "Unit is not supported",
    "unsupported_parameter": "Simulation parameter is not supported",
    "unsupported": "Simulation parameter is not supported",
    "output_overflow": "Simulation output is not finite",
    "reference_mismatch": "Simulation does not match the analytical reference",
    "sample_grid": "Simulation samples do not match the requested grid",
    "incompatible_dimensions": "Dimensions are not compatible",
}
_MODEL_ASSUMPTIONS = [
    "Acceleration is constant.",
    "Motion is one-dimensional.",
    "Air resistance, time-varying forces, and relativity are outside this model.",
]
_WARNINGS = [
    "Agreement with this analytical model covers the stated assumptions only.",
    "The operation is a bounded registered computation with a fixed formula.",
]
_CODES = (
    "non_finite",
    "invalid_duration",
    "invalid_sample_count",
    "limit_exceeded",
    "unknown_unit",
    "unsupported_parameter",
    "output_overflow",
    "reference_mismatch",
    "sample_grid",
    "incompatible_dimensions",
    "unsupported",
)


class ScalarInput(BaseModel):
    """One validated magnitude and its SI unit."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str

    @field_validator("value")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("non_finite")
        return value


class SimulationInputs(BaseModel):
    """Inputs echoed on a validated simulation, with units attached."""

    model_config = ConfigDict(extra="forbid")

    x0: ScalarInput
    v0: ScalarInput
    acceleration: ScalarInput
    duration: ScalarInput
    sample_count: int

    @model_validator(mode="after")
    def _units(self) -> SimulationInputs:
        expected = {
            "x0": "m",
            "v0": "m/s",
            "acceleration": "m/s^2",
            "duration": "s",
        }
        for name, unit in expected.items():
            if getattr(self, name).unit != unit:
                raise ValueError("unknown_unit")
        return self


class MotionSample(BaseModel):
    """Position and velocity at one deterministic sample time."""

    model_config = ConfigDict(extra="forbid")

    index: int
    time: float
    position: float
    velocity: float
    time_unit: Literal["s"] = "s"
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"

    @field_validator("time", "position", "velocity")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("non_finite")
        return value

    @field_validator("index")
    @classmethod
    def _index(cls, value: int) -> int:
        if isinstance(value, bool) or value < 0:
            raise ValueError("malformed")
        return value


class ReferenceComparison(BaseModel):
    """Errors between produced samples and the closed-form reference."""

    model_config = ConfigDict(extra="forbid")

    within_tolerance: bool
    reference: Literal["closed_form_kinematics"] = "closed_form_kinematics"
    numerical_integration: Literal[False] = False
    absolute_tolerance: float
    relative_tolerance: float
    max_absolute_error: float
    max_absolute_position_error: float
    max_absolute_velocity_error: float
    max_relative_error: float
    relative_error_definition: Literal["abs(simulated-reference)/max(abs(reference), 1)"] = (
        "abs(simulated-reference)/max(abs(reference), 1)"
    )
    acceptance_rule: Literal["abs(simulated-reference) <= atol + rtol * abs(reference)"] = (
        "abs(simulated-reference) <= atol + rtol * abs(reference)"
    )
    position_formula: Literal["x0 + v0*t + (1/2)*a*t*t"] = "x0 + v0*t + (1/2)*a*t*t"
    velocity_formula: Literal["v0 + a*t"] = "v0 + a*t"
    initial_position_error: float
    initial_velocity_error: float
    analytical_final_position: float
    analytical_final_velocity: float
    final_position_error: float | None = None
    final_velocity_error: float | None = None
    final_time_sampled: bool
    sample_count: int
    code: str | None = None

    @field_validator(
        "absolute_tolerance",
        "relative_tolerance",
        "max_absolute_error",
        "max_absolute_position_error",
        "max_absolute_velocity_error",
        "max_relative_error",
        "initial_position_error",
        "initial_velocity_error",
        "analytical_final_position",
        "analytical_final_velocity",
        "final_position_error",
        "final_velocity_error",
    )
    @classmethod
    def _finite(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("non_finite")
        return float(value)

    @model_validator(mode="after")
    def _consistent(self) -> ReferenceComparison:
        if self.within_tolerance and self.code is not None:
            raise ValueError("malformed")
        if not self.within_tolerance and not self.code:
            raise ValueError("malformed")
        return self


class SimulationProvenance(BaseModel):
    """Fixed identity of this bounded operation."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["c2/constant-acceleration"] = "c2/constant-acceleration"
    simulator: Literal["constant_acceleration"] = "constant_acceleration"
    simulator_version: Literal["c2.1"] = "c2.1"
    method: Literal["exact_constant_acceleration_step"] = "exact_constant_acceleration_step"
    method_detail: Literal["x = x + v*dt + (1/2)*a*dt*dt; v = v + a*dt"] = (
        "x = x + v*dt + (1/2)*a*dt*dt; v = v + a*dt"
    )
    numerical_integration: Literal[False] = False
    reference: Literal["closed_form_kinematics"] = "closed_form_kinematics"
    dimensional_check: Literal["c1"] = "c1"
    dimensional_valid: bool | None = None
    bounded_computation: Literal[True] = True
    general_experiment: Literal[False] = False
    spends_experiment_budget: Literal[False] = False
    agent_tool: Literal[False] = False


class ConstantAccelerationRequest(BaseModel):
    """One simulation request. Creating it does not run the simulation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    simulator: Literal["constant_acceleration"] = "constant_acceleration"
    simulator_version: Literal["c2.1"] = "c2.1"
    task_id: str | None = None
    question: str | None = None
    x0: float
    v0: float
    acceleration: float
    duration: float
    sample_count: int
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"
    acceleration_unit: Literal["m/s^2"] = "m/s^2"
    time_unit: Literal["s"] = "s"
    absolute_tolerance: float = 1e-8
    relative_tolerance: float = 1e-8
    assumptions: list[str] = Field(default_factory=list)
    schema_version: int = SIMULATION_SCHEMA_VERSION

    @field_validator("request_id")
    @classmethod
    def _request_id(cls, value: str) -> str:
        if not isinstance(value, str) or _REQUEST_ID.fullmatch(value) is None:
            raise ValueError("malformed")
        return value

    @field_validator("task_id")
    @classmethod
    def _task_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or _TASK_ID.fullmatch(value) is None:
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
        if len(values) > 8:
            raise ValueError("malformed")
        cleaned = []
        for item in values:
            if not isinstance(item, str) or not item.strip() or len(item) > 200:
                raise ValueError("malformed")
            cleaned.append(item.strip())
        return cleaned

    @field_validator(
        "x0",
        "v0",
        "acceleration",
        "duration",
        "absolute_tolerance",
        "relative_tolerance",
        mode="before",
    )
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
    def _bounds(self) -> ConstantAccelerationRequest:
        if self.schema_version != SIMULATION_SCHEMA_VERSION:
            raise ValueError("malformed")
        if self.duration < 0 or (self.duration == 0 and self.sample_count != 1):
            raise ValueError("invalid_duration")
        if self.sample_count < 1:
            raise ValueError("invalid_sample_count")
        if (
            self.sample_count > MAX_SAMPLE_COUNT
            or self.duration > MAX_DURATION_SECONDS
            or abs(self.x0) > MAX_ABS_STATE
            or abs(self.v0) > MAX_ABS_STATE
            or abs(self.acceleration) > MAX_ABS_STATE
        ):
            raise ValueError("limit_exceeded")
        if (
            self.absolute_tolerance < 0
            or self.relative_tolerance < 0
            or self.absolute_tolerance > 1
            or self.relative_tolerance > 1
        ):
            raise ValueError("malformed")
        return self


class SimulationResult(BaseModel):
    """One finished or refused simulation. ``executed`` records the step itself."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int = SIMULATION_SCHEMA_VERSION
    executed: bool
    status: Literal["completed", "failed"]
    evaluation: Literal["exact_constant_acceleration"] = "exact_constant_acceleration"
    method: Literal["exact_constant_acceleration_step"] = "exact_constant_acceleration_step"
    numerical_integration: Literal[False] = False
    inputs: SimulationInputs | None = None
    samples: list[MotionSample] = Field(default_factory=list)
    comparison: ReferenceComparison | None = None
    errors: list[dict[str, str]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    checks: list[str] = Field(default_factory=list)
    provenance: SimulationProvenance

    @field_validator("schema_version")
    @classmethod
    def _schema(cls, value: int) -> int:
        if value != SIMULATION_SCHEMA_VERSION:
            raise ValueError("malformed")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> SimulationResult:
        if self.status == "completed":
            if not self.executed or self.errors or self.comparison is None or not self.comparison.within_tolerance:
                raise ValueError("malformed")
            if not self.samples:
                raise ValueError("malformed")
        return self


def sample_times(duration: float, sample_count: int) -> list[float]:
    """Deterministic times. Both endpoints are included when more than one sample is requested."""
    if sample_count == 1 or duration == 0.0:
        return [0.0]
    times = [duration * index / (sample_count - 1) for index in range(sample_count)]
    times[0] = 0.0
    times[-1] = float(duration)
    return times


def step_constant_acceleration(
    x0: float,
    v0: float,
    acceleration: float,
    times: list[float],
) -> tuple[list[tuple[float, float, float]], str | None]:
    """Advance the exact constant-acceleration identity. Returns no samples on overflow."""
    if not times:
        return [], "invalid_sample_count"
    position = float(x0)
    velocity = float(v0)
    samples: list[tuple[float, float, float]] = []
    previous = float(times[0])
    for index, time in enumerate(times):
        instant = float(time)
        if index == 0:
            if instant != 0.0:
                return [], "sample_grid"
        else:
            dt = instant - previous
            next_position = position + velocity * dt + 0.5 * acceleration * dt * dt
            next_velocity = velocity + acceleration * dt
            position = next_position
            velocity = next_velocity
            previous = instant
        if not math.isfinite(instant) or not math.isfinite(position) or not math.isfinite(velocity):
            return [], "output_overflow"
        samples.append((instant, position, velocity))
    return samples, None


def simulate_constant_acceleration(
    raw: ConstantAccelerationRequest | dict[str, object],
) -> SimulationResult:
    """Validate one request, step it, and check it against the closed-form reference."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if isinstance(raw, ConstantAccelerationRequest):
        request = raw
    elif isinstance(raw, dict):
        refused = _precheck(raw)
        if refused is not None:
            return refused
        try:
            request = ConstantAccelerationRequest.model_validate(raw)
        except ValidationError as exc:
            return _refused(_safe_request_id(raw), _code_from(exc), _safe_task_id(raw))
    else:
        return _refused("sim-rejected", "malformed")
    if _outside_envelope(request.v0, request.acceleration, request.duration):
        return _refused(request.request_id, "outside_model_envelope", request.task_id)
    if _contains_secret(request.model_dump(mode="json")):
        return _refused(request.request_id, "malformed")
    if not _units_supported():
        return _finished(request, executed=False, code="unknown_unit", dimensional_valid=False, checks=["schema", "units"])
    if not _equations_compatible():
        return _finished(
            request,
            executed=False,
            code="incompatible_dimensions",
            dimensional_valid=False,
            checks=["schema", "units", "dimensions"],
        )
    times = sample_times(request.duration, request.sample_count)
    stepped, step_code = step_constant_acceleration(request.x0, request.v0, request.acceleration, times)
    if step_code is not None:
        return _finished(
            request,
            executed=True,
            code=step_code,
            dimensional_valid=True,
            checks=["schema", "units", "dimensions", "finite_outputs"],
        )
    report = compare_to_closed_form(
        x0=request.x0,
        v0=request.v0,
        acceleration=request.acceleration,
        duration=request.duration,
        sample_count=request.sample_count,
        samples=[{"time": time, "position": position, "velocity": velocity} for time, position, velocity in stepped],
        absolute_tolerance=request.absolute_tolerance,
        relative_tolerance=request.relative_tolerance,
    )
    if report.get("code") == "non_finite":
        return _finished(
            request,
            executed=True,
            code="output_overflow",
            dimensional_valid=True,
            checks=["schema", "units", "dimensions", "finite_outputs"],
        )
    comparison = ReferenceComparison.model_validate(report)
    samples = [
        MotionSample(index=index, time=time, position=position, velocity=velocity)
        for index, (time, position, velocity) in enumerate(stepped)
    ]
    code = None if comparison.within_tolerance else str(comparison.code)
    return _finished(
        request,
        executed=True,
        code=code,
        samples=samples,
        comparison=comparison,
        dimensional_valid=True,
        checks=["schema", "units", "dimensions", "finite_outputs", "reference"],
        warnings=_sample_warnings(request),
    )


def _precheck(raw: dict[str, object]) -> SimulationResult | None:
    if _contains_secret(raw):
        return _refused(_safe_request_id(raw), "malformed")
    if set(raw) - _FIELDS:
        return _refused(_safe_request_id(raw), "unsupported_parameter", _safe_task_id(raw))
    for key, expected in _UNITS.items():
        if key in raw and raw[key] != expected:
            return _refused(_safe_request_id(raw), "unknown_unit", _safe_task_id(raw))
    for key in ("x0", "v0", "acceleration", "duration", "absolute_tolerance", "relative_tolerance"):
        value = raw.get(key)
        if isinstance(value, float) and not math.isfinite(value):
            return _refused(_safe_request_id(raw), "non_finite", _safe_task_id(raw))
    motion = [raw.get(key) for key in ("v0", "acceleration", "duration")]
    if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in motion):
        try:
            outside = _outside_envelope(*(float(value) for value in motion))
        except OverflowError:
            outside = False
        if outside:
            return _refused(_safe_request_id(raw), "outside_model_envelope", _safe_task_id(raw))
    if "simulator" in raw and raw["simulator"] != SIMULATOR_NAME:
        return _refused(_safe_request_id(raw), "unsupported", _safe_task_id(raw))
    if "simulator_version" in raw and raw["simulator_version"] != SIMULATOR_VERSION:
        return _refused(_safe_request_id(raw), "unsupported", _safe_task_id(raw))
    return None


def _outside_envelope(v0: float, acceleration: float, duration: float) -> bool:
    """Peak speed over [0, duration]; speed is linear in time under constant acceleration.

    Out-of-bound acceleration or duration is left to the generic limit check.
    """
    if not (0 <= duration <= MAX_DURATION_SECONDS and abs(acceleration) <= MAX_ABS_STATE):
        return False
    return max(abs(v0), abs(v0 + acceleration * duration)) >= MAX_NEWTONIAN_SPEED


def _finished(
    request: ConstantAccelerationRequest,
    *,
    executed: bool,
    code: str | None,
    dimensional_valid: bool | None,
    checks: list[str],
    samples: list[MotionSample] | None = None,
    comparison: ReferenceComparison | None = None,
    warnings: list[str] | None = None,
) -> SimulationResult:
    status: Literal["completed", "failed"] = "completed" if code is None else "failed"
    recorded = list(_WARNINGS)
    if executed:
        recorded.extend(warnings or [])
    else:
        recorded = []
    assumptions = list(_MODEL_ASSUMPTIONS) + list(request.assumptions) if executed else []
    return SimulationResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question if executed else None,
        schema_version=SIMULATION_SCHEMA_VERSION,
        executed=executed,
        status=status,
        inputs=_inputs(request),
        samples=samples or [],
        comparison=comparison,
        errors=[] if code is None else [{"code": code, "message": _MESSAGES[code]}],
        warnings=recorded,
        assumptions=assumptions,
        checks=checks,
        provenance=SimulationProvenance(dimensional_valid=dimensional_valid),
    )


def _refused(request_id: str, code: str, task_id: str | None = None) -> SimulationResult:
    return SimulationResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        task_id=task_id,
        schema_version=SIMULATION_SCHEMA_VERSION,
        executed=False,
        status="failed",
        errors=[{"code": code, "message": _MESSAGES[code]}],
        checks=["schema"],
        provenance=SimulationProvenance(dimensional_valid=None),
    )


def _inputs(request: ConstantAccelerationRequest) -> SimulationInputs:
    return SimulationInputs(
        x0=ScalarInput(value=request.x0, unit=request.position_unit),
        v0=ScalarInput(value=request.v0, unit=request.velocity_unit),
        acceleration=ScalarInput(value=request.acceleration, unit=request.acceleration_unit),
        duration=ScalarInput(value=request.duration, unit=request.time_unit),
        sample_count=request.sample_count,
    )


def _sample_warnings(request: ConstantAccelerationRequest) -> list[str]:
    if request.duration == 0:
        return ["Duration is zero, so the recorded state is the initial state."]
    if request.sample_count == 1:
        return ["A single sample records the state at time zero. The final time is not part of this sample."]
    return []


def _units_supported() -> bool:
    pairs = (("m", "length"), ("m/s", "velocity"), ("m/s^2", "acceleration"), ("s", "time"))
    return all(unit_matches(unit, parse_dimension(name)) for unit, name in pairs)


def _equations_compatible() -> bool:
    declared = {
        "x": parse_dimension("length"),
        "x0": parse_dimension("length"),
        "v0": parse_dimension("velocity"),
        "t": parse_dimension("time"),
        "a": parse_dimension("acceleration"),
        "v": parse_dimension("velocity"),
    }
    try:
        position = parse_expression("x = x0 + v0 * t + (1/2) * a * t ^ 2")
        velocity = parse_expression("v = v0 + a * t")
        if not isinstance(position, Equation) or not isinstance(velocity, Equation):
            return False
        checks: list[str] = []
        equation_dimensions(position, declared, checks)
        equation_dimensions(velocity, declared, checks)
    except ExpressionError:
        return False
    return True


def _safe_request_id(raw: object) -> str:
    if isinstance(raw, dict):
        value = raw.get("request_id")
        if isinstance(value, str) and _REQUEST_ID.fullmatch(value) and not _contains_secret(value):
            return value
    if isinstance(raw, ConstantAccelerationRequest):
        return raw.request_id
    return "sim-rejected"


def _safe_task_id(raw: dict[str, object]) -> str | None:
    value = raw.get("task_id")
    if isinstance(value, str) and _TASK_ID.fullmatch(value) and not _contains_secret(value):
        return value
    return None


def _result_id(request_id: str) -> str:
    suffix = request_id.removeprefix("sim-")
    if _REQUEST_ID.fullmatch(request_id) is None:
        suffix = "rejected"
    return f"simres-{suffix}"


def _code_from(exc: ValidationError) -> str:
    text = str(exc)
    for code in _CODES:
        if code in text:
            return code
    return "malformed"


def _contains_secret(payload: object) -> bool:
    if isinstance(payload, dict):
        return any(_contains_secret(key) or _contains_secret(value) for key, value in payload.items())
    if isinstance(payload, list):
        return any(_contains_secret(item) for item in payload)
    if isinstance(payload, str):
        lowered = payload.lower()
        return any(marker in lowered for marker in _SECRET_MARKERS)
    return False
