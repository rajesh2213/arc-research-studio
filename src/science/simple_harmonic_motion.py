"""Bounded ideal one-dimensional simple harmonic motion.

Samples come from the closed-form state equations

    x(t) = x0*cos(omega*t) + (v0/omega)*sin(omega*t)
    v(t) = -omega*x0*sin(omega*t) + v0*cos(omega*t)
    a(t) = -omega^2*x(t)

with omega > 0 in rad/s. Radians are dimensionless, so rad/s has dimension 1/s.
A second path evaluates the amplitude-phase form x = A*cos(omega*t + phi); the
two must agree within the request's tolerances, scaled by each quantity's
amplitude. The model is an ideal linear restoring force with no damping, no
forcing, and no nonlinear effects. The module accepts only numbers, never force
functions, expressions, or code, and does not spend the experiment-execution
budget. Agreement shows that ARC computes this model for the given inputs. It
does not assess physical validity.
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

SHM_SCHEMA_VERSION = 1
SHM_SIMULATOR_NAME = "simple_harmonic_motion"
SHM_SIMULATOR_VERSION = "d1.4"
# omega*t is rounded with relative error about 1.1e-16 before cos and sin are taken,
# so at 1e6 rad the phase error is about 1.1e-10 rad, well inside the 1e-8 defaults.
MAX_PHASE_RADIANS = 1e6
_REQUEST_ID = re.compile(r"^sim-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_UNITS = {
    "position_unit": "m",
    "velocity_unit": "m/s",
    "acceleration_unit": "m/s^2",
    "angular_frequency_unit": "rad/s",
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
    "omega",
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
        "damping",
        "damping_ratio",
        "damping_coefficient",
        "friction",
        "drag",
        "quality_factor",
        "forcing",
        "driving_force",
        "driving_amplitude",
        "driving_frequency",
        "external_force",
        "force",
        "force_function",
        "restoring_force_function",
        "potential",
        "nonlinear",
        "nonlinear_coefficient",
        "anharmonic",
        "cubic_stiffness",
        "duffing",
        "pendulum_angle",
        "gravity",
        "acceleration",
        "acceleration_function",
        "jerk",
        "mass",
        "spring_constant",
        "stiffness",
    }
)
_NUMERIC = ("x0", "v0", "omega", "duration", "absolute_tolerance", "relative_tolerance")
_MESSAGES = {
    "malformed": "Simulation request is invalid",
    "non_finite": "Simulation input is not finite",
    "invalid_duration": "Duration is not valid",
    "invalid_sample_count": "Sample count is not valid",
    "invalid_frequency": "Angular frequency must be positive",
    "limit_exceeded": "Simulation limit exceeded",
    "outside_model_envelope": "Requested motion is outside the harmonic-oscillator model",
    "unsupported_model": "Requested physics is outside the harmonic-oscillator model",
    "unknown_unit": "Unit is not supported",
    "unsupported_parameter": "Simulation parameter is not supported",
    "unsupported": "Simulation parameter is not supported",
    "output_overflow": "Simulation output is not finite",
    "reference_mismatch": "State equations do not match the amplitude-phase form",
    "incompatible_dimensions": "Dimensions are not compatible",
}
_CODES = (
    "non_finite",
    "invalid_duration",
    "invalid_sample_count",
    "invalid_frequency",
    "limit_exceeded",
    "unknown_unit",
    "unsupported_parameter",
    "unsupported",
)
MODEL_ASSUMPTIONS = (
    "Motion is one-dimensional about the equilibrium position x = 0.",
    "The restoring force is ideal and linear, giving a(t) = -omega^2*x(t) with constant omega > 0.",
    "Damping, external forcing, and nonlinear effects are outside this model.",
    "Peak speed omega*A stays below 0.01c and amplitude A stays within the state limit.",
)
_WARNINGS = (
    "Agreement covers the closed-form harmonic-oscillator model for these inputs only.",
    "physical_validity is not_assessed; this result is not empirical validation.",
)
X_FORMULA = "x0*cos(omega*t) + (v0/omega)*sin(omega*t)"
V_FORMULA = "-omega*x0*sin(omega*t) + v0*cos(omega*t)"
A_FORMULA = "-omega^2*x"
AMPLITUDE_FORMULA = "sqrt(x0^2 + (v0/omega)^2)"
PHASE_FORMULA = "atan2(-v0/omega, x0)"


class HarmonicRequest(BaseModel):
    """One harmonic-oscillator request. Creating it does not run the computation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    simulator: Literal["simple_harmonic_motion"] = "simple_harmonic_motion"
    simulator_version: Literal["d1.4"] = "d1.4"
    task_id: str | None = None
    question: str | None = None
    x0: float
    v0: float
    omega: float
    duration: float
    sample_count: int
    position_unit: Literal["m"] = "m"
    velocity_unit: Literal["m/s"] = "m/s"
    acceleration_unit: Literal["m/s^2"] = "m/s^2"
    angular_frequency_unit: Literal["rad/s"] = "rad/s"
    time_unit: Literal["s"] = "s"
    absolute_tolerance: float = 1e-8
    relative_tolerance: float = 1e-8
    assumptions: list[str] = Field(default_factory=list)
    schema_version: int = SHM_SCHEMA_VERSION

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
    def _bounds(self) -> HarmonicRequest:
        if self.schema_version != SHM_SCHEMA_VERSION:
            raise ValueError("malformed")
        if self.duration < 0 or (self.duration == 0 and self.sample_count != 1):
            raise ValueError("invalid_duration")
        if self.sample_count < 1:
            raise ValueError("invalid_sample_count")
        if self.omega <= 0:
            raise ValueError("invalid_frequency")
        if (
            self.sample_count > MAX_SAMPLE_COUNT
            or self.duration > MAX_DURATION_SECONDS
            or any(abs(value) > MAX_ABS_STATE for value in (self.x0, self.v0, self.omega))
        ):
            raise ValueError("limit_exceeded")
        if not (0 <= self.absolute_tolerance <= 1 and 0 <= self.relative_tolerance <= 1):
            raise ValueError("malformed")
        return self


class HarmonicSample(BaseModel):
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


class HarmonicInputs(BaseModel):
    """Validated inputs echoed with units."""

    model_config = ConfigDict(extra="forbid")

    x0: ScalarInput
    v0: ScalarInput
    omega: ScalarInput
    duration: ScalarInput
    sample_count: int


class HarmonicDerived(BaseModel):
    """Model-derived constants of the motion. They are not measurements."""

    model_config = ConfigDict(extra="forbid")

    amplitude: ScalarInput
    phase: ScalarInput
    period: ScalarInput
    peak_speed: ScalarInput
    amplitude_formula: Literal["sqrt(x0^2 + (v0/omega)^2)"] = AMPLITUDE_FORMULA
    phase_formula: Literal["atan2(-v0/omega, x0)"] = PHASE_FORMULA
    phase_convention: Literal["x = A*cos(omega*t + phase)"] = "x = A*cos(omega*t + phase)"


class HarmonicConsistency(BaseModel):
    """Largest difference between the state equations and the amplitude-phase form."""

    model_config = ConfigDict(extra="forbid")

    within_tolerance: bool
    check: Literal["state_equations_vs_amplitude_phase"] = "state_equations_vs_amplitude_phase"
    acceptance_rule: Literal["abs(phase_form-closed_form) <= atol + rtol * scale"] = (
        "abs(phase_form-closed_form) <= atol + rtol * scale"
    )
    scale_definition: Literal["A for position, omega*A for velocity, omega^2*A for acceleration"] = (
        "A for position, omega*A for velocity, omega^2*A for acceleration"
    )
    absolute_tolerance: float
    relative_tolerance: float
    max_absolute_position_error: float
    max_absolute_velocity_error: float
    max_absolute_acceleration_error: float


class HarmonicProvenance(BaseModel):
    """Fixed identity of this bounded operation."""

    model_config = ConfigDict(extra="forbid")

    engine: Literal["d1.4/simple-harmonic-motion"] = "d1.4/simple-harmonic-motion"
    simulator: Literal["simple_harmonic_motion"] = "simple_harmonic_motion"
    simulator_version: Literal["d1.4"] = "d1.4"
    method: Literal["closed_form_harmonic_oscillator"] = "closed_form_harmonic_oscillator"
    position_formula: Literal["x0*cos(omega*t) + (v0/omega)*sin(omega*t)"] = X_FORMULA
    velocity_formula: Literal["-omega*x0*sin(omega*t) + v0*cos(omega*t)"] = V_FORMULA
    acceleration_formula: Literal["-omega^2*x"] = A_FORMULA
    numerical_integration: Literal[False] = False
    dimensional_check: Literal["c1"] = "c1"
    dimensional_valid: bool | None = None
    bounded_computation: Literal[True] = True
    general_experiment: Literal[False] = False
    spends_experiment_budget: Literal[False] = False
    agent_tool: Literal[False] = False


class HarmonicResult(BaseModel):
    """One finished or refused harmonic-oscillator computation."""

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int = SHM_SCHEMA_VERSION
    executed: bool
    status: Literal["completed", "failed"]
    model: Literal["simple_harmonic_motion"] = "simple_harmonic_motion"
    numerical_integration: Literal[False] = False
    inputs: HarmonicInputs | None = None
    derived: HarmonicDerived | None = None
    initial_state: HarmonicSample | None = None
    final_state: HarmonicSample | None = None
    samples: list[HarmonicSample] = Field(default_factory=list)
    consistency: HarmonicConsistency | None = None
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
    provenance: HarmonicProvenance

    @model_validator(mode="after")
    def _consistent(self) -> HarmonicResult:
        if self.status == "completed":
            if not self.executed or self.errors or not self.samples:
                raise ValueError("malformed")
            if self.consistency is None or not self.consistency.within_tolerance:
                raise ValueError("malformed")
            if self.initial_state != self.samples[0] or self.final_state != self.samples[-1]:
                raise ValueError("malformed")
        if not self.executed and (self.samples or self.initial_state or self.final_state):
            raise ValueError("malformed")
        return self


def closed_form_harmonic_state(x0: float, v0: float, omega: float, time: float) -> tuple[float, float, float]:
    """Position, velocity, and acceleration at one time from the state equations."""
    angle = omega * time
    cosine, sine = math.cos(angle), math.sin(angle)
    position = x0 * cosine + (v0 / omega) * sine
    velocity = -omega * x0 * sine + v0 * cosine
    return position, velocity, -(omega * omega) * position


def harmonic_amplitude(x0: float, v0: float, omega: float) -> float:
    """A = sqrt(x0^2 + (v0/omega)^2), the largest |x| the motion reaches."""
    return math.hypot(x0, v0 / omega)


def harmonic_envelope_problem(x0: float, v0: float, omega: float, duration: float) -> str | None:
    """Refusal code for a request outside the model envelope, or None.

    The speed check uses omega*A, the largest speed over a full cycle, so it does
    not depend on which samples are requested. Short intervals that never reach
    that speed are still refused.
    """
    if omega <= 0:
        return "invalid_frequency"
    amplitude = harmonic_amplitude(x0, v0, omega)
    if not math.isfinite(amplitude) or amplitude > MAX_ABS_STATE or omega * duration > MAX_PHASE_RADIANS:
        return "limit_exceeded"
    if omega * amplitude >= MAX_NEWTONIAN_SPEED:
        return "outside_model_envelope"
    return None


def simulate_simple_harmonic_motion(raw: HarmonicRequest | dict[str, object]) -> HarmonicResult:
    """Validate one request, evaluate the state equations, and cross-check with the amplitude-phase form."""
    from science.registry import require_registered_operation

    require_registered_operation()
    if isinstance(raw, HarmonicRequest):
        request = raw
    elif isinstance(raw, dict):
        refused = _precheck(raw)
        if refused is not None:
            return refused
        try:
            request = HarmonicRequest.model_validate(raw)
        except ValidationError as exc:
            return _refused(_safe_request_id(raw), _code_from(exc), _safe_task_id(raw))
    else:
        return _refused("sim-rejected", "malformed")
    problem = harmonic_envelope_problem(request.x0, request.v0, request.omega, request.duration)
    if problem is not None:
        return _refused(request.request_id, problem, request.task_id)
    if _contains_secret(request.model_dump(mode="json")):
        return _refused(request.request_id, "malformed")
    if not _equations_compatible():
        return _finished(request, executed=False, code="incompatible_dimensions", dimensional_valid=False)
    times = sample_times(request.duration, request.sample_count)
    args = (request.x0, request.v0, request.omega)
    closed = [closed_form_harmonic_state(*args, t) for t in times]
    phased = [_phase_form_state(*args, t) for t in times]
    if not all(math.isfinite(v) for row in closed + phased for v in row):
        return _finished(request, executed=True, code="output_overflow", dimensional_valid=True)
    consistency = _consistency(closed, phased, request)
    samples = [
        HarmonicSample(index=i, time=t, position=x, velocity=v, acceleration=a)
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


def _phase_form_state(x0: float, v0: float, omega: float, time: float) -> tuple[float, float, float]:
    amplitude = harmonic_amplitude(x0, v0, omega)
    angle = omega * time + math.atan2(-v0 / omega, x0)
    position = amplitude * math.cos(angle)
    return position, -amplitude * omega * math.sin(angle), -amplitude * omega * omega * math.cos(angle)


def _consistency(
    closed: list[tuple[float, float, float]],
    phased: list[tuple[float, float, float]],
    request: HarmonicRequest,
) -> HarmonicConsistency:
    amplitude = harmonic_amplitude(request.x0, request.v0, request.omega)
    scales = (amplitude, request.omega * amplitude, request.omega * request.omega * amplitude)
    atol, rtol = request.absolute_tolerance, request.relative_tolerance
    within = all(
        abs(p - c) <= atol + rtol * scale
        for phased_row, closed_row in zip(phased, closed)
        for p, c, scale in zip(phased_row, closed_row, scales)
    )
    errors = [max(abs(p[index] - c[index]) for p, c in zip(phased, closed)) for index in range(3)]
    return HarmonicConsistency(
        within_tolerance=within,
        absolute_tolerance=atol,
        relative_tolerance=rtol,
        max_absolute_position_error=errors[0],
        max_absolute_velocity_error=errors[1],
        max_absolute_acceleration_error=errors[2],
    )


def _precheck(raw: dict[str, object]) -> HarmonicResult | None:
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
    if raw.get("simulator", SHM_SIMULATOR_NAME) != SHM_SIMULATOR_NAME:
        return _refused(request_id, "unsupported", task_id)
    if raw.get("simulator_version", SHM_SIMULATOR_VERSION) != SHM_SIMULATOR_VERSION:
        return _refused(request_id, "unsupported", task_id)
    return None


def _equations_compatible() -> bool:
    names = {"x": "length", "x0": "length", "v": "velocity", "v0": "velocity", "a": "acceleration", "t": "time"}
    declared = {name: parse_dimension(dimension) for name, dimension in names.items()}
    declared["omega"] = parse_dimension("frequency")
    try:
        checks: list[str] = []
        for text in (f"x = {X_FORMULA}", f"v = {V_FORMULA}", f"a = {A_FORMULA}"):
            equation = parse_expression(text)
            if not isinstance(equation, Equation):
                return False
            equation_dimensions(equation, declared, checks)
    except ExpressionError:
        return False
    return True


def _finished(
    request: HarmonicRequest,
    *,
    executed: bool,
    code: str | None,
    dimensional_valid: bool | None,
    samples: list[HarmonicSample] | None = None,
    consistency: HarmonicConsistency | None = None,
) -> HarmonicResult:
    checks = ["schema", "units", "dimensions", "envelope"]
    if executed:
        checks += ["finite_outputs", "amplitude_phase_consistency"] if consistency is not None else ["finite_outputs"]
    samples = samples or []
    amplitude = harmonic_amplitude(request.x0, request.v0, request.omega)
    return HarmonicResult(
        result_id=_result_id(request.request_id),
        request_id=request.request_id,
        task_id=request.task_id,
        question=request.question if executed else None,
        executed=executed,
        status="completed" if code is None else "failed",
        inputs=HarmonicInputs(
            x0=ScalarInput(value=request.x0, unit="m"),
            v0=ScalarInput(value=request.v0, unit="m/s"),
            omega=ScalarInput(value=request.omega, unit="rad/s"),
            duration=ScalarInput(value=request.duration, unit="s"),
            sample_count=request.sample_count,
        ),
        derived=HarmonicDerived(
            amplitude=ScalarInput(value=amplitude, unit="m"),
            phase=ScalarInput(value=math.atan2(-request.v0 / request.omega, request.x0), unit="rad"),
            period=ScalarInput(value=2.0 * math.pi / request.omega, unit="s"),
            peak_speed=ScalarInput(value=request.omega * amplitude, unit="m/s"),
        )
        if executed
        else None,
        initial_state=samples[0] if samples else None,
        final_state=samples[-1] if samples else None,
        samples=samples,
        consistency=consistency,
        errors=[] if code is None else [{"code": code, "message": _MESSAGES[code]}],
        warnings=list(_WARNINGS) if executed else [],
        assumptions=list(MODEL_ASSUMPTIONS) + list(request.assumptions) if executed else [],
        checks=checks,
        provenance=HarmonicProvenance(dimensional_valid=dimensional_valid),
    )


def _refused(request_id: str, code: str, task_id: str | None = None) -> HarmonicResult:
    return HarmonicResult(
        result_id=_result_id(request_id),
        request_id=request_id,
        task_id=task_id,
        executed=False,
        status="failed",
        errors=[{"code": code, "message": _MESSAGES[code]}],
        checks=["schema"],
        provenance=HarmonicProvenance(),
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
    return f"shmres-{suffix}"


def _code_from(exc: ValidationError) -> str:
    text = str(exc)
    for code in _CODES:
        if code in text:
            return code
    return "malformed"
