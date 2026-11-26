"""Constrained arithmetic and elementary functions.

The parser accepts only the grammar documented on ``parse_expression``.
It does not call ``eval``, ``exec``, or SymPy's string parser.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Union

import sympy as sp

MAX_EXPRESSION_CHARS = 400
MAX_NAME_CHARS = 32
MAX_TOKENS = 80
MAX_NODES = 80
FUNCTIONS = frozenset({"sqrt", "sin", "cos", "exp", "log"})

Node = Union["Num", "Var", "Bin", "Call"]


class ExpressionError(ValueError):
    """A structured rejection of one expression."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Num:
    value: Fraction


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Bin:
    op: str
    left: Node
    right: Node


@dataclass(frozen=True)
class Call:
    name: str
    arg: Node


@dataclass(frozen=True)
class Equation:
    left: Node
    right: Node


@dataclass(frozen=True)
class _Tok:
    kind: str
    text: str


def parse_expression(text: str) -> Node | Equation:
    """Parse one expression or one equation.

    Grammar, from tightest binding to loosest:
    ``primary``, ``power`` (right-associative), ``unary``, ``term``
    (``*`` and ``/``, left-associative), ``expr`` (``+`` and ``-``,
    left-associative). A single ``=`` makes an equation. Functions are
    ``sqrt``, ``sin``, ``cos``, ``exp``, and ``log`` (natural log), each
    with one argument. Implicit multiplication and scientific notation are
    outside this subset.
    """
    if not isinstance(text, str) or not text.strip():
        raise ExpressionError("malformed", "Expression is malformed")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise ExpressionError("oversized", "Expression exceeds the size limit")
    parser = _Parser(_tokenize(text))
    parsed = parser.parse_input()
    _reject_constant_faults(parsed)
    return parsed


def free_names(parsed: Node | Equation) -> set[str]:
    """Variable names used by a parsed expression or equation."""
    found: set[str] = set()
    _walk_names(parsed.left if isinstance(parsed, Equation) else parsed, found)
    if isinstance(parsed, Equation):
        _walk_names(parsed.right, found)
    return found


def evaluate(node: Node, values: dict[str, float]) -> float:
    """Evaluate one validated node with explicit numeric assignments."""
    if isinstance(node, Num):
        return float(node.value)
    if isinstance(node, Var):
        if node.name not in values:
            raise ExpressionError("missing_values", "Numeric values are required")
        return float(values[node.name])
    if isinstance(node, Bin):
        left = evaluate(node.left, values)
        right = evaluate(node.right, values)
        if node.op == "+":
            result = left + right
        elif node.op == "-":
            result = left - right
        elif node.op == "*":
            result = left * right
        elif node.op == "/":
            if right == 0:
                raise ExpressionError("division_by_zero", "Division by zero")
            result = left / right
        elif node.op == "^":
            result = _power(node.right, left, right)
        else:
            raise ExpressionError("unsupported", "Operator is not supported")
        return _finite(result)
    if isinstance(node, Call):
        arg = evaluate(node.arg, values)
        if node.name == "sqrt":
            if arg < 0:
                raise ExpressionError("invalid_domain", "Square root requires a non-negative argument")
            return _finite(math.sqrt(arg))
        if node.name == "log":
            if arg <= 0:
                raise ExpressionError("invalid_domain", "Logarithm requires a positive argument")
            return _finite(math.log(arg))
        if node.name == "exp":
            try:
                return _finite(math.exp(arg))
            except OverflowError:
                raise ExpressionError("non_finite", "Result is not finite") from None
        if node.name == "sin":
            return _finite(math.sin(arg))
        if node.name == "cos":
            return _finite(math.cos(arg))
        raise ExpressionError("unknown_function", "Function is not supported")
    raise ExpressionError("malformed", "Expression is malformed")


def to_sympy(node: Node) -> sp.Expr:
    """Build a SymPy expression from a node this parser created."""
    if isinstance(node, Num):
        return sp.Rational(node.value.numerator, node.value.denominator)
    if isinstance(node, Var):
        return sp.Symbol(node.name, real=True)
    if isinstance(node, Bin):
        left = to_sympy(node.left)
        right = to_sympy(node.right)
        if node.op == "+":
            return sp.Add(left, right)
        if node.op == "-":
            return sp.Add(left, sp.Mul(-1, right))
        if node.op == "*":
            return sp.Mul(left, right)
        if node.op == "/":
            return sp.Mul(left, sp.Pow(right, -1))
        if node.op == "^":
            return sp.Pow(left, right)
        raise ExpressionError("unsupported", "Operator is not supported")
    if isinstance(node, Call):
        arg = to_sympy(node.arg)
        if node.name == "sqrt":
            return sp.sqrt(arg)
        if node.name == "sin":
            return sp.sin(arg)
        if node.name == "cos":
            return sp.cos(arg)
        if node.name == "exp":
            return sp.exp(arg)
        if node.name == "log":
            return sp.log(arg)
        raise ExpressionError("unknown_function", "Function is not supported")
    raise ExpressionError("malformed", "Expression is malformed")


def exact_fraction(node: Node) -> Fraction | None:
    """Return a rational value when the node is a numeric constant."""
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Var) or isinstance(node, Call):
        return None
    if isinstance(node, Bin):
        left = exact_fraction(node.left)
        right = exact_fraction(node.right)
        if left is None or right is None:
            return None
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            if right == 0:
                return None
            return left / right
        if node.op == "^" and right.denominator == 1 and right >= 0 and left.denominator == 1:
            return left ** int(right)
    return None


def is_polynomial(node: Node, name: str, *more: str) -> bool:
    """True when the node is a polynomial in ``name`` (and any of ``more``) with rational coefficients.

    Division only by constants, powers only to non-negative integer constants, no functions.
    A shape test only; it computes nothing.
    """
    names = (name, *more)
    if isinstance(node, Num):
        return True
    if isinstance(node, Var):
        return node.name in names
    if isinstance(node, Bin):
        if node.op in {"+", "-", "*"}:
            return is_polynomial(node.left, *names) and is_polynomial(node.right, *names)
        if node.op == "/":
            return is_polynomial(node.left, *names) and exact_fraction(node.right) not in (None, 0)
        if node.op == "^":
            exponent = exact_fraction(node.right)
            return is_polynomial(node.left, *names) and exponent is not None and exponent.denominator == 1 and exponent >= 0
    return False


def canonical(expr: sp.Expr) -> sp.Expr:
    """Supported simplification sequence. It is not a general prover."""
    rewritten = sp.expand(expr)
    rewritten = sp.trigsimp(rewritten)
    rewritten = sp.cancel(rewritten)
    return sp.simplify(rewritten)


def _power(exponent_node: Node, base: float, exponent: float) -> float:
    exact = exact_fraction(exponent_node)
    if base < 0 and (exact is None or exact.denominator != 1):
        raise ExpressionError("invalid_domain", "A negative base requires an integer power")
    try:
        result = math.pow(base, exponent)
    except (OverflowError, ValueError):
        raise ExpressionError("non_finite", "Result is not finite") from None
    return _finite(result)


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ExpressionError("non_finite", "Result is not finite")
    return value


def _reject_constant_faults(parsed: Node | Equation) -> None:
    nodes = [parsed.left, parsed.right] if isinstance(parsed, Equation) else [parsed]
    for node in nodes:
        _reject_node(node)


def _reject_node(node: Node) -> None:
    if isinstance(node, Bin):
        if node.op == "/" and exact_fraction(node.right) == 0:
            raise ExpressionError("division_by_zero", "Division by zero")
        if node.op == "^":
            base = exact_fraction(node.left)
            exponent = exact_fraction(node.right)
            if base == 0 and exponent is not None and exponent <= 0:
                raise ExpressionError("division_by_zero", "Division by zero")
            if base is not None and base < 0 and exponent is not None and exponent.denominator != 1:
                raise ExpressionError("invalid_domain", "A negative base requires an integer power")
        _reject_node(node.left)
        _reject_node(node.right)
        return
    if isinstance(node, Call):
        arg = exact_fraction(node.arg)
        if arg is not None and node.name == "log" and arg <= 0:
            raise ExpressionError("invalid_domain", "Logarithm requires a positive argument")
        if arg is not None and node.name == "sqrt" and arg < 0:
            raise ExpressionError("invalid_domain", "Square root requires a non-negative argument")
        _reject_node(node.arg)


def _walk_names(node: Node, found: set[str]) -> None:
    if isinstance(node, Var):
        found.add(node.name)
    elif isinstance(node, Bin):
        _walk_names(node.left, found)
        _walk_names(node.right, found)
    elif isinstance(node, Call):
        _walk_names(node.arg, found)


def _tokenize(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if char in "+-*/^(),=":
            tokens.append(_Tok(char, char))
            index += 1
            continue
        if char.isdigit():
            start = index
            index += 1
            while index < len(text) and text[index].isdigit():
                index += 1
            if index < len(text) and text[index] == ".":
                index += 1
                if index >= len(text) or not text[index].isdigit():
                    raise ExpressionError("malformed", "Expression is malformed")
                while index < len(text) and text[index].isdigit():
                    index += 1
            tokens.append(_Tok("num", text[start:index]))
            continue
        if char.isalpha() or char == "_":
            start = index
            index += 1
            while index < len(text) and (text[index].isalnum() or text[index] == "_"):
                index += 1
            name = text[start:index]
            if len(name) > MAX_NAME_CHARS:
                raise ExpressionError("oversized", "A variable name exceeds the size limit")
            tokens.append(_Tok("name", name))
            continue
        raise ExpressionError("malformed", "Expression is malformed")
    if len(tokens) > MAX_TOKENS:
        raise ExpressionError("oversized", "Expression exceeds the size limit")
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Tok]) -> None:
        self.tokens = tokens
        self.index = 0
        self.nodes = 0

    def parse_input(self) -> Node | Equation:
        if not self.tokens:
            raise ExpressionError("malformed", "Expression is malformed")
        left = self.parse_expr()
        if self._peek() == "=":
            self._eat()
            right = self.parse_expr()
            if self._peek() is not None:
                raise ExpressionError("malformed", "Expression is malformed")
            return Equation(left, right)
        if self._peek() is not None:
            raise ExpressionError("malformed", "Expression is malformed")
        return left

    def parse_expr(self) -> Node:
        node = self.parse_term()
        while self._peek() in {"+", "-"}:
            op = self._eat()
            node = self._bin(op, node, self.parse_term())
        return node

    def parse_term(self) -> Node:
        node = self.parse_factor()
        while self._peek() in {"*", "/"}:
            op = self._eat()
            node = self._bin(op, node, self.parse_factor())
        return node

    def parse_factor(self) -> Node:
        if self._peek() == "+":
            self._eat()
            return self.parse_factor()
        if self._peek() == "-":
            self._eat()
            inner = self.parse_factor()
            if isinstance(inner, Num):
                return Num(-inner.value)
            return self._bin("-", Num(Fraction(0)), inner)
        return self.parse_power()

    def parse_power(self) -> Node:
        base = self.parse_primary()
        if self._peek() == "^":
            self._eat()
            return self._bin("^", base, self.parse_factor())
        return base

    def parse_primary(self) -> Node:
        kind = self._peek()
        if kind == "num":
            token = self.tokens[self.index]
            self._eat()
            return self._keep(Num(Fraction(token.text)))
        if kind == "name":
            token = self.tokens[self.index]
            self._eat()
            if self._peek() == "(":
                if token.text not in FUNCTIONS:
                    raise ExpressionError("unknown_function", "Function is not supported")
                self._eat()
                arg = self.parse_expr()
                if self._peek() == ",":
                    raise ExpressionError("malformed", "Expression is malformed")
                self._expect(")")
                return self._keep(Call(token.text, arg))
            return self._keep(Var(token.text))
        if kind == "(":
            self._eat()
            inner = self.parse_expr()
            self._expect(")")
            return inner
        raise ExpressionError("malformed", "Expression is malformed")

    def _bin(self, op: str, left: Node, right: Node) -> Bin:
        return self._keep(Bin(op, left, right))

    def _keep(self, node: Num | Var | Bin | Call) -> Num | Var | Bin | Call:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise ExpressionError("oversized", "Expression exceeds the size limit")
        return node

    def _peek(self) -> str | None:
        if self.index >= len(self.tokens):
            return None
        return self.tokens[self.index].kind

    def _eat(self) -> str:
        kind = self._peek()
        if kind is None:
            raise ExpressionError("malformed", "Expression is malformed")
        self.index += 1
        return kind

    def _expect(self, kind: str) -> None:
        if self._eat() != kind:
            raise ExpressionError("malformed", "Expression is malformed")
