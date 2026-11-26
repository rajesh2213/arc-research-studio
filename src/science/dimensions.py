"""SI base dimensions for the C1 expression subset.

A variable has a dimension only when a request declares one. The name of a
variable is not evidence of its dimension. ``Θ`` is stored as ``Theta``.
Unit ``J`` is the joule. Dimension key ``J`` is luminous intensity.
Unit ``N`` is the newton. Dimension key ``N`` is amount of substance.
Unit ``rad/s`` has dimension 1/s, because the radian is dimensionless.
"""

from __future__ import annotations

from fractions import Fraction

from science.expressions import Bin, Call, Equation, ExpressionError, Node, Num, Var, exact_fraction

BASES = ("L", "M", "T", "I", "Theta", "N", "J")

_DERIVED: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "dimensionless": (0, 0, 0, 0, 0, 0, 0),
    "length": (1, 0, 0, 0, 0, 0, 0),
    "mass": (0, 1, 0, 0, 0, 0, 0),
    "time": (0, 0, 1, 0, 0, 0, 0),
    "current": (0, 0, 0, 1, 0, 0, 0),
    "temperature": (0, 0, 0, 0, 1, 0, 0),
    "amount": (0, 0, 0, 0, 0, 1, 0),
    "luminous_intensity": (0, 0, 0, 0, 0, 0, 1),
    "velocity": (1, 0, -1, 0, 0, 0, 0),
    "acceleration": (1, 0, -2, 0, 0, 0, 0),
    "jerk": (1, 0, -3, 0, 0, 0, 0),
    "frequency": (0, 0, -1, 0, 0, 0, 0),
    "force": (1, 1, -2, 0, 0, 0, 0),
    "energy": (2, 1, -2, 0, 0, 0, 0),
    "power": (2, 1, -3, 0, 0, 0, 0),
    "pressure": (-1, 1, -2, 0, 0, 0, 0),
}

# Scale is 1 relative to the matching SI unit. Prefixed units are not included.
UNITS: dict[str, str] = {
    "1": "dimensionless",
    "m": "length",
    "kg": "mass",
    "s": "time",
    "A": "current",
    "K": "temperature",
    "mol": "amount",
    "cd": "luminous_intensity",
    "m/s": "velocity",
    "m/s^2": "acceleration",
    "m/s^3": "jerk",
    "rad/s": "frequency",
    "N": "force",
    "J": "energy",
    "W": "power",
    "Pa": "pressure",
}


class Dimension:
    """One exponent vector. A polymorphic zero may be added to any dimension."""

    def __init__(self, exponents: tuple[Fraction, ...], *, zero: bool = False) -> None:
        self.exponents = exponents
        self.zero = zero

    @classmethod
    def dimensionless(cls) -> Dimension:
        return cls(tuple(Fraction(0) for _ in BASES))

    @classmethod
    def polymorphic_zero(cls) -> Dimension:
        return cls(tuple(Fraction(0) for _ in BASES), zero=True)

    @classmethod
    def named(cls, name: str) -> Dimension:
        if name not in _DERIVED:
            raise ExpressionError("malformed", "Dimension is not supported")
        return cls(tuple(Fraction(item) for item in _DERIVED[name]))

    def is_dimensionless(self) -> bool:
        return self.zero or all(item == 0 for item in self.exponents)

    def scale(self, factor: Fraction) -> Dimension:
        if self.zero:
            return self
        return Dimension(tuple(item * factor for item in self.exponents))

    def multiply(self, other: Dimension) -> Dimension:
        if self.zero or other.zero:
            return Dimension.polymorphic_zero()
        return Dimension(tuple(a + b for a, b in zip(self.exponents, other.exponents)))

    def divide(self, other: Dimension) -> Dimension:
        if other.zero:
            raise ExpressionError("division_by_zero", "Division by zero")
        if self.zero:
            return Dimension.polymorphic_zero()
        return Dimension(tuple(a - b for a, b in zip(self.exponents, other.exponents)))

    def as_dict(self) -> dict[str, str]:
        return {name: _text(value) for name, value in zip(BASES, self.exponents)}


def parse_dimension(raw: str | dict[str, int]) -> Dimension:
    """Build a dimension from a supported name or an exponent map."""
    if isinstance(raw, str):
        return Dimension.named(raw)
    if not isinstance(raw, dict) or not raw:
        raise ExpressionError("malformed", "Dimension is not supported")
    values = [Fraction(0) for _ in BASES]
    for key, value in raw.items():
        lookup = "Theta" if key == "Θ" else key
        if lookup not in BASES or isinstance(value, bool) or not isinstance(value, int):
            raise ExpressionError("malformed", "Dimension is not supported")
        values[BASES.index(lookup)] = Fraction(value)
    return Dimension(tuple(values))


def unit_matches(unit: str, dimension: Dimension) -> bool:
    """True when the unit is in the limited table and has this dimension."""
    name = UNITS.get(unit)
    if name is None:
        return False
    return Dimension.named(name).exponents == dimension.exponents


def infer_dimension(node: Node, env: dict[str, Dimension], checks: list[str]) -> Dimension:
    """Propagate declared dimensions through one expression node."""
    if isinstance(node, Num):
        if node.value == 0:
            return Dimension.polymorphic_zero()
        return Dimension.dimensionless()
    if isinstance(node, Var):
        if node.name not in env:
            raise ExpressionError("unknown_symbol", "Symbol is not declared")
        return env[node.name]
    if isinstance(node, Bin):
        left = infer_dimension(node.left, env, checks)
        right = infer_dimension(node.right, env, checks)
        if node.op in {"+", "-"}:
            checks.append("add" if node.op == "+" else "subtract")
            return _compatible(left, right)
        if node.op == "*":
            checks.append("multiply")
            return left.multiply(right)
        if node.op == "/":
            checks.append("divide")
            return left.divide(right)
        if node.op == "^":
            checks.append("power")
            return _power_dimension(node, left, right)
        raise ExpressionError("unsupported", "Operator is not supported")
    if isinstance(node, Call):
        arg = infer_dimension(node.arg, env, checks)
        checks.append(node.name)
        if node.name == "sqrt":
            if arg.zero:
                return Dimension.polymorphic_zero()
            return arg.scale(Fraction(1, 2))
        if node.name in FUNCTIONS_NEEDING_DIMENSIONLESS:
            if not arg.is_dimensionless():
                raise ExpressionError(
                    "dimensionless_function",
                    f"{node.name} requires a dimensionless argument",
                )
            return Dimension.dimensionless()
        raise ExpressionError("unknown_function", "Function is not supported")
    raise ExpressionError("malformed", "Expression is malformed")


def equation_dimensions(
    equation: Equation,
    env: dict[str, Dimension],
    checks: list[str],
) -> tuple[Dimension, Dimension]:
    """Require both sides of an equation to have one compatible dimension."""
    left = infer_dimension(equation.left, env, checks)
    right = infer_dimension(equation.right, env, checks)
    checks.append("equation")
    _compatible(left, right)
    return left, right


FUNCTIONS_NEEDING_DIMENSIONLESS = frozenset({"sin", "cos", "exp", "log"})


def _compatible(left: Dimension, right: Dimension) -> Dimension:
    if left.zero:
        return right
    if right.zero:
        return left
    if left.exponents != right.exponents:
        raise ExpressionError("incompatible_dimensions", "Dimensions are not compatible")
    return left


def _power_dimension(node: Bin, base: Dimension, exponent: Dimension) -> Dimension:
    factor = exact_fraction(node.right)
    if factor is not None:
        if factor == 0 and base.zero:
            raise ExpressionError("invalid_domain", "Zero to the power zero is undefined")
        if factor < 0 and base.zero:
            raise ExpressionError("division_by_zero", "Division by zero")
        if factor == 0:
            return Dimension.dimensionless()
        if base.zero:
            return Dimension.polymorphic_zero()
        return base.scale(factor)
    if not exponent.is_dimensionless() or not base.is_dimensionless():
        raise ExpressionError("invalid_power", "A dimensioned power requires a constant rational exponent")
    return Dimension.dimensionless()


def _text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"
