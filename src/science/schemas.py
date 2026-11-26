"""Request and result records for one constrained computation."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from science.dimensions import BASES, UNITS, Dimension, parse_dimension, unit_matches

SCHEMA_VERSION = 1
_REQUEST_ID = re.compile(r"^calc-[a-z0-9]{8,32}$")
_TASK_ID = re.compile(r"^step-[a-z0-9]+(?:-[a-z0-9]+)*$")
_OPERATIONS = frozenset({"simplify", "equivalence", "numeric"})
MAX_VARIABLES = 12


class VariableDeclaration(BaseModel):
    """One declared symbol. Its name does not imply a dimension."""

    model_config = ConfigDict(extra="forbid")

    name: str
    dimension: str | dict[str, int]
    unit: str | None = None
    value: float | None = None
    lower: float | None = None
    upper: float | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, value: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,31}", value):
            raise ValueError("variable name is invalid")
        return value

    @field_validator("value", "lower", "upper", mode="before")
    @classmethod
    def _finite(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("numeric assignment is invalid")
        if not math.isfinite(float(value)):
            raise ValueError("numeric assignment is invalid")
        return float(value)

    @model_validator(mode="after")
    def _consistent(self) -> VariableDeclaration:
        dimension = parse_dimension(self.dimension)
        if self.unit is not None and not unit_matches(self.unit, dimension):
            raise ValueError("unit does not match the declared dimension")
        ranged = self.lower is not None or self.upper is not None
        if ranged and (self.lower is None or self.upper is None or self.lower > self.upper):
            raise ValueError("numeric range is invalid")
        if self.value is not None and ranged:
            raise ValueError("numeric assignment is inconsistent")
        return self

    def as_dimension(self) -> Dimension:
        return parse_dimension(self.dimension)


class ComputationRequest(BaseModel):
    """One verification request. Creating it does not run the computation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    question: str | None = None
    task_id: str | None = None
    expression: str | None = None
    equation: str | None = None
    variables: list[VariableDeclaration] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    operations: list[Literal["simplify", "equivalence", "numeric"]] = Field(min_length=1)
    absolute_tolerance: float = 1e-9
    relative_tolerance: float = 1e-9
    sample_count: int = 1
    schema_version: int = SCHEMA_VERSION

    @field_validator("request_id")
    @classmethod
    def _request_id(cls, value: str) -> str:
        if not isinstance(value, str) or _REQUEST_ID.fullmatch(value) is None:
            raise ValueError("request id is invalid")
        return value

    @field_validator("task_id")
    @classmethod
    def _task_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if _TASK_ID.fullmatch(value) is None:
            raise ValueError("task id is invalid")
        return value

    @field_validator("question")
    @classmethod
    def _question(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip() or len(value) > 500:
            raise ValueError("question is invalid")
        return value.strip()

    @field_validator("assumptions")
    @classmethod
    def _assumptions(cls, values: list[str]) -> list[str]:
        if len(values) > 8:
            raise ValueError("assumptions exceed the size limit")
        cleaned = []
        for item in values:
            if not isinstance(item, str) or not item.strip() or len(item) > 200:
                raise ValueError("assumption is invalid")
            cleaned.append(item.strip())
        return cleaned

    @field_validator("absolute_tolerance", "relative_tolerance", mode="before")
    @classmethod
    def _tolerance(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("tolerance is invalid")
        number = float(value)
        if not math.isfinite(number) or number < 0:
            raise ValueError("tolerance is invalid")
        return number

    @field_validator("sample_count", "schema_version", mode="before")
    @classmethod
    def _positive(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("count is invalid")
        return value

    @field_validator("sample_count")
    @classmethod
    def _sample_cap(cls, value: int) -> int:
        if value > 5:
            raise ValueError("sample count exceeds the limit")
        return value

    @field_validator("schema_version")
    @classmethod
    def _schema(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            raise ValueError("schema version is not supported")
        return value

    @field_validator("variables")
    @classmethod
    def _variables(cls, values: list[VariableDeclaration]) -> list[VariableDeclaration]:
        if len(values) > MAX_VARIABLES:
            raise ValueError("variable list exceeds the size limit")
        names = [item.name for item in values]
        if len(names) != len(set(names)):
            raise ValueError("variable name is duplicated")
        reserved = {"sqrt", "sin", "cos", "exp", "log"}
        if any(name in reserved for name in names):
            raise ValueError("variable name is invalid")
        return values

    @model_validator(mode="after")
    def _source(self) -> ComputationRequest:
        present = (self.expression is not None) + (self.equation is not None)
        if present != 1:
            raise ValueError("one expression or equation is required")
        if self.expression is not None and not self.expression.strip():
            raise ValueError("expression is empty")
        if self.equation is not None and not self.equation.strip():
            raise ValueError("equation is empty")
        if any(item not in _OPERATIONS for item in self.operations):
            raise ValueError("operation is not supported")
        return self

    def effective_inputs(self) -> dict[str, Any]:
        """Every field that can change the result. Ids and the question are excluded.

        Text and list order are kept as supplied, so two spellings of one
        expression are recorded as different requests.
        """
        return {
            "schema_version": self.schema_version,
            "expression": self.expression,
            "equation": self.equation,
            "variables": [item.model_dump(mode="json") for item in self.variables],
            "operations": list(self.operations),
            "assumptions": list(self.assumptions),
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
            "sample_count": self.sample_count,
        }


class ComputationResult(BaseModel):
    """One finished or refused computation. ``executed`` records actual work.

    ``request`` holds ``ComputationRequest.effective_inputs()``. It is None only
    when the request failed validation, because unvalidated input is not stored.
    """

    model_config = ConfigDict(extra="forbid")

    result_id: str
    request_id: str
    task_id: str | None = None
    question: str | None = None
    schema_version: int
    engine: str
    executed: bool
    status: Literal["completed", "failed", "unsupported"]
    operations: list[str]
    errors: list[dict[str, str]]
    warnings: list[str]
    assumptions: list[str]
    checks: list[str]
    dimensional: dict[str, Any] | None = None
    symbolic: dict[str, Any] | None = None
    numeric: dict[str, Any] | None = None
    request: dict[str, Any] | None = None

    @field_validator("schema_version")
    @classmethod
    def _schema(cls, value: int) -> int:
        if value != SCHEMA_VERSION:
            raise ValueError("schema version is not supported")
        return value


def supported_dimension_names() -> tuple[str, ...]:
    """Names a declaration may use in addition to an exponent map."""
    return (
        "dimensionless",
        "length",
        "mass",
        "time",
        "current",
        "temperature",
        "amount",
        "luminous_intensity",
        "velocity",
        "acceleration",
        "jerk",
        "force",
        "energy",
        "power",
        "pressure",
    )


def supported_units() -> tuple[str, ...]:
    """The limited unit table. Every entry has SI scale 1."""
    return tuple(UNITS)


def base_dimensions() -> tuple[str, ...]:
    """Base exponent keys. ``Theta`` is thermodynamic temperature Θ."""
    return BASES
