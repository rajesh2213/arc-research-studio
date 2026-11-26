"""Check a structured claim's proof obligation with a small set of exact polynomial rules.

Every expression in a checked step must be a polynomial in n with rational coefficients;
anything else fails closed. Statements are read as ``left relation right`` for every integer
n >= ``domain_low`` (``base_cases``: at the listed points only). Rules:

* ``derived_bound``: count <= B(n) (maximum) or count >= B(n) (minimum), where B is the
  closed form of the applicable derived bound in ``SYMBOLIC_BOUNDS``. It keeps the bound's
  ``derived`` status; nothing here proves the bound itself.
* ``rational_identity``: left and right are the same polynomial.
* ``base_cases``: the relation holds, exactly, at each listed point.
* ``shifted_nonnegative_coefficients``: g(a + k), as a polynomial in k, has no negative
  coefficient, so g >= 0 for every n >= a.
* ``induction``: g(a) >= 0 (a base_cases step) and g(n + 1) - g(n) >= 0 for n >= a (an earlier
  step for every n >= a or lower) give g >= 0 for every n >= a.
* ``split_domain``: g >= 0 at a, ..., m - 1 (base_cases) and for every n >= m give n >= a.
* ``conclude_claim``: count relation f(n) from a derived bound step and g >= 0 with g equal to
  f - B (for <=) or B - f (for >=), over the claim's domain.

Here g is right - left for ``<=`` and left - right for ``>=``. Coefficients are expanded with
exact fractions; no SymPy simplification is used. Testing many values is never a proof.

Since d2.15 a bound may also enter through its registered halving recurrence
T(n) = T(floor(n/2)) + T(ceil(n/2)) + c(n, n // 2), T(1) = T_1 (``REGISTERED_RECURRENCES``):

* ``recurrence_base_cases``: count relation B(n) at the points 1..b-1, by evaluating T
  exactly there (T bounds count by the derived bound; B is a polynomial).
* ``recurrence_induction``: count relation B(n) for every n >= 1, by strong induction. It
  uses the base step and two earlier all-n steps, written in the half size (n stands for
  m): for ``<=`` the even case B(2m) - 2B(m) - c(2m, m) >= 0 for m >= max(1, ceil(b/2)), and
  the odd case B(2m+1) - B(m) - B(m+1) - c(2m+1, m) >= 0 for m >= max(1, floor(b/2)); signs
  reverse for ``>=``. Floor and ceiling appear only through this parity split: for n = 2m
  both halves are m, for n = 2m + 1 they are m and m + 1. Every n >= b falls in one case,
  both halves lie in 1..n-1, so the hypothesis covers them.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb
from typing import Any

from agents.research_schemas import (
    CLAIM_VARIABLE,
    COUNT_VARIABLE,
    HALF_VARIABLE,
    MAX_CLAIM_SIZE,
    PROOF_ASSUMPTIONS,
    PROOF_RULES,
    RECURRENCE_ASSUMPTIONS,
    HypothesisClaim,
    ProofObligation,
    ProofStep,
    RecurrenceSpec,
)
from science.expressions import Bin, Call, Node, Num, Var, exact_fraction, parse_expression
from science.independent_validation import canonical_fingerprint
from science.sorting_comparisons import SORTING_SIMULATOR_VERSION, comparison_bounds, duplicate_key_bounds

PROOF_VERSION = "d2.15"
PROOF_VERSIONS = ("d2.14", "d2.15")
MAX_DEGREE = 12
MAX_INDUCTION_START = 64
# Closed forms of derived bounds whose production function computes exactly this polynomial for n >= 1.
SYMBOLIC_BOUNDS = {
    ("insertion_sort_comparisons", False): {"minimum": "n - 1", "maximum": "n*(n-1)/2"},
    ("insertion_sort_comparisons", True): {"minimum": "n - 1"},
}
SYMBOLIC_VALID_FROM = 1
# The merge sort recurrences of comparison_bounds and duplicate_key_bounds (the merge bounds ignore key repeats).
REGISTERED_RECURRENCES = {
    ("merge_sort_comparisons", "maximum"): "n - 1",
    ("merge_sort_comparisons", "minimum"): "h",
}
PROOF_LIMITATIONS = [
    "A checked derivation applies only the listed rules, by exact polynomial arithmetic, to a derived bound; "
    "it keeps that bound's derived status and is not a human-reviewed proof.",
    "Only polynomial claims and bounds with a closed polynomial form are supported; merge sort and heap sort bounds "
    "are recurrences or searches here, so their derivations fail closed.",
]
RECURRENCE_LIMITATIONS = [
    PROOF_LIMITATIONS[0],
    "Only polynomial claims are supported. Insertion sort bounds enter as closed forms; merge sort bounds only through "
    "their registered halving recurrence, by strong induction over even and odd sizes; heap sort bounds, other "
    "recurrences, and logarithmic closed forms fail closed.",
    "A registered recurrence restates a derived per-size bound; its derivation from the operation is not human-reviewed.",
]
ALL_N_RULES = frozenset({"shifted_nonnegative_coefficients", "induction", "split_domain"})
MERGE_TIE_RULE = "left <= right; an equal head is taken from the left half"

Poly = tuple[Fraction, ...]


def polynomial(node: Node) -> Poly | None:
    """Coefficients (constant first) of a polynomial in n, or None for anything outside that form."""
    return substitute(node, {CLAIM_VARIABLE: (Fraction(0), Fraction(1))})


def substitute(node: Node, values: dict[str, Poly]) -> Poly | None:
    """The node as a polynomial in n after replacing each named variable by a polynomial; None outside that form."""
    if isinstance(node, Num):
        return _trim((node.value,))
    if isinstance(node, Var):
        return values.get(node.name)
    if isinstance(node, Call) or not isinstance(node, Bin):
        return None
    left = substitute(node.left, values)
    if left is None:
        return None
    if node.op in {"+", "-", "*"}:
        right = substitute(node.right, values)
        if right is None:
            return None
        if node.op == "+":
            return _add(left, right)
        if node.op == "-":
            return _add(left, _scale(right, Fraction(-1)))
        product = _mul(left, right)
        return product if len(product) <= MAX_DEGREE + 1 else None
    constant = exact_fraction(node.right)
    if node.op == "/":
        return None if constant is None or constant == 0 else _scale(left, 1 / constant)
    if node.op == "^" and constant is not None and constant.denominator == 1 and 0 <= constant <= MAX_DEGREE:
        result: Poly = (Fraction(1),)
        for _ in range(int(constant)):
            result = _mul(result, left)
            if len(result) > MAX_DEGREE + 1:
                return None
        return result
    return None


def shift(p: Poly, offset: int) -> Poly:
    """p(n + offset) by binomial expansion."""
    out = [Fraction(0)] * len(p)
    for power, coefficient in enumerate(p):
        for j in range(power + 1):
            out[j] += coefficient * comb(power, j) * Fraction(offset) ** (power - j)
    return _trim(tuple(out))


def difference(p: Poly) -> Poly:
    """p(n + 1) - p(n)."""
    return _add(shift(p, 1), _scale(p, Fraction(-1)))


def compose(p: Poly, factor: int, offset: int) -> Poly:
    """p(factor * n + offset): shift by offset, then scale the k-th coefficient by factor^k."""
    return _trim(tuple(c * Fraction(factor) ** k for k, c in enumerate(shift(p, offset))))


def value_at(p: Poly, point: int) -> Fraction:
    total = Fraction(0)
    for coefficient in reversed(p):
        total = total * point + coefficient
    return total


def render(p: Poly) -> str:
    """A polynomial written in the expression grammar, highest power first."""
    terms = []
    for power in range(len(p) - 1, -1, -1):
        coefficient = p[power]
        if coefficient == 0:
            continue
        number = f"({coefficient})"
        terms.append(number if power == 0 else f"{number}*n" if power == 1 else f"{number}*n^{power}")
    return " + ".join(terms) or "0"


def bound_forms(claim: HypothesisClaim) -> dict[str, str]:
    return dict(SYMBOLIC_BOUNDS.get((claim.quantity, claim.key_repeat is not None), {}))


def registered_recurrence(quantity: str, end: str) -> dict[str, Any] | None:
    """The registered recurrence for one end of a quantity's bound, as a RecurrenceSpec dump, or None."""
    cost = REGISTERED_RECURRENCES.get((quantity, end))
    if cost is None:
        return None
    return {
        "form": "halving",
        "quantity": quantity,
        "end": end,
        "base_size": 1,
        "base_value": "0",
        "subproblems": ["floor_half", "ceil_half"],
        "cost": cost,
        "operation_version": SORTING_SIMULATOR_VERSION,
        "tie_rule": MERGE_TIE_RULE,
        "assumptions": list(RECURRENCE_ASSUMPTIONS),
    }


def recurrence_values(spec: RecurrenceSpec, top: int) -> list[Fraction] | None:
    """T(0..top) with T(0) unused, by the recurrence; None if the cost is not a polynomial in n and h."""
    base = exact_fraction(parse_expression(spec.base_value))  # type: ignore[arg-type]
    cost = parse_expression(spec.cost)
    if base is None:
        return None
    values = [Fraction(0), base]
    for size in range(2, top + 1):
        half = size // 2
        term = substitute(cost, {CLAIM_VARIABLE: (Fraction(size),), HALF_VARIABLE: (Fraction(half),)})  # type: ignore[arg-type]
        if term is None:
            return None
        values.append(values[half] + values[size - half] + value_at(term, 0))
    return values


def recurrence_status(claim: HypothesisClaim) -> dict[str, Any] | None:
    """Whether the obligation's recurrence is the registered one and agrees with the bound function for n <= 64."""
    if claim.proof is None or claim.proof.recurrence is None:
        return None
    spec = claim.proof.recurrence
    registered = spec.model_dump() == registered_recurrence(spec.quantity, spec.end)
    agrees = False
    if registered:
        values = recurrence_values(spec, MAX_CLAIM_SIZE)
        agrees = values is not None and all(
            values[size] == _bound_function(claim, size)[spec.end] for size in range(1, MAX_CLAIM_SIZE + 1)
        )
    return {"spec": spec.model_dump(), "registered": registered, "agrees_with_bound": agrees, "status": "derived", "human_reviewed": False}


def check_proof(claim: HypothesisClaim, applicable_reference: str, version: str = PROOF_VERSION) -> dict[str, Any]:
    """The fingerprinted proof record of ``claim.proof`` under ``version``. Every step either checks or fails, closed."""
    if claim.proof is None:
        raise ValueError("claim has no proof obligation")
    if version not in PROOF_VERSIONS or (version == "d2.14" and claim.proof.recurrence is not None):
        raise ValueError("unsupported_version")
    obligation = claim.proof
    forms = bound_forms(claim)
    recurrence = recurrence_status(claim)
    results: dict[str, dict[str, Any]] = {}
    for step in obligation.steps:
        results[step.step_id] = _check_step(step, claim, obligation, applicable_reference, forms, results, recurrence)
    checked = all(entry["status"] == "checked" for entry in results.values())
    claim_body = claim.model_dump()
    claim_body.pop("proof", None)
    body = {
        "kind": "proof_record",
        "version": version,
        "claim_fingerprint": canonical_fingerprint(claim_body),
        "obligation": obligation.model_dump(),
        "bound": {
            "reference": obligation.bound_reference,
            "applicable": applicable_reference,
            "status": "derived",
            "human_reviewed": False,
            "symbolic_forms": forms,
        },
        "steps": [
            {"step_id": step.step_id, "rule": step.rule, **results[step.step_id]} for step in obligation.steps
        ],
        "status": "checked" if checked else "failed",
        "conclusion": conclusion_statement(claim) if checked else None,
        "evidence_type": "checked_derivation",
        "human_reviewed": False,
        "limitations": list(PROOF_LIMITATIONS if version == "d2.14" else RECURRENCE_LIMITATIONS),
    }
    if version != "d2.14":
        body["recurrence"] = recurrence
    return {**body, "fingerprint": canonical_fingerprint(body)}


def conclusion_statement(claim: HypothesisClaim) -> str:
    domain = f"n >= {claim.low}" if claim.high is None else f"{claim.low} <= n <= {claim.high}"
    return (
        f"For every integer {domain} and every arrangement: {claim.quantity} {claim.relation} {claim.formula}, "
        "by a checked derivation from a derived bound (not human-reviewed)."
    )


def derive_proof(claim: HypothesisClaim, applicable_reference: str) -> ProofObligation | None:
    """A proof obligation by forward differences for a supported claim, or None.

    g = f - B (or B - f) and its forward differences g_1, ..., g_d (g_d constant). If all are
    >= 0 at some m, induction from the top gives each g_i >= 0 for n >= m; the points
    low..m-1 are base cases. The result still has to pass ``check_proof`` and the audit.

    A quantity with a registered recurrence instead gets a recurrence proof with B = f: base
    cases 1..b-1 for the least b whose even and odd case gaps have such a derivation from
    their required starts.
    """
    end = {"<=": "maximum", ">=": "minimum"}.get(claim.relation)
    if end is None or claim.reference not in (None, applicable_reference):
        return None
    if (claim.quantity, end) in REGISTERED_RECURRENCES:
        return _derive_recurrence(claim, applicable_reference, end)
    form = bound_forms(claim).get(end)
    if form is None:
        return None
    formula, bound = polynomial(parse_expression(claim.formula)), polynomial(parse_expression(form))  # type: ignore[arg-type]
    if formula is None or bound is None:
        return None
    gap = _add(formula, _scale(bound, Fraction(-1))) if end == "maximum" else _add(bound, _scale(formula, Fraction(-1)))
    derived = _gap_steps(gap, claim.low, "")
    if derived is None:
        return None
    gap_steps, previous = derived
    steps = [
        {
            "step_id": "bound",
            "rule": "derived_bound",
            "left": COUNT_VARIABLE,
            "relation": "<=" if end == "maximum" else ">=",
            "right": form,
            "domain_low": SYMBOLIC_VALID_FROM,
            "reference": applicable_reference,
        },
        *gap_steps,
        _conclusion_step(claim, ["bound", previous]),
    ]
    return _obligation(claim, applicable_reference, steps)


def case_gaps(bound: Poly, cost: Node, relation: str) -> tuple[Poly, Poly] | None:
    """The even and odd case gaps of a recurrence induction, as polynomials in the half size m."""
    even_cost = substitute(cost, {CLAIM_VARIABLE: (Fraction(0), Fraction(2)), HALF_VARIABLE: (Fraction(0), Fraction(1))})
    odd_cost = substitute(cost, {CLAIM_VARIABLE: (Fraction(1), Fraction(2)), HALF_VARIABLE: (Fraction(0), Fraction(1))})
    if even_cost is None or odd_cost is None:
        return None
    halves_even = _add(_scale(bound, Fraction(2)), even_cost)
    halves_odd = _add(_add(bound, shift(bound, 1)), odd_cost)
    even = _add(compose(bound, 2, 0), _scale(halves_even, Fraction(-1)))
    odd = _add(compose(bound, 2, 1), _scale(halves_odd, Fraction(-1)))
    sign = Fraction(1) if relation == "<=" else Fraction(-1)
    return _scale(even, sign), _scale(odd, sign)


def case_starts(base_points: int) -> tuple[int, int]:
    """Least half sizes m the even (n = 2m) and odd (n = 2m + 1) cases must cover once n = 1..b-1 are base cases."""
    first = base_points + 1
    return max(1, (first + 1) // 2), max(1, first // 2)


def _derive_recurrence(claim: HypothesisClaim, applicable_reference: str, end: str) -> ProofObligation | None:
    spec = RecurrenceSpec(**registered_recurrence(claim.quantity, end))  # type: ignore[arg-type]
    bound = polynomial(parse_expression(claim.formula))  # type: ignore[arg-type]
    if bound is None:
        return None
    gaps = case_gaps(bound, parse_expression(spec.cost), claim.relation)  # type: ignore[arg-type]
    values = recurrence_values(spec, MAX_CLAIM_SIZE)
    if gaps is None or values is None:
        return None
    for points in range(1, MAX_CLAIM_SIZE + 1):
        if not _holds(claim.relation, (value_at(bound, points) - values[points]) * (1 if claim.relation == "<=" else -1)):
            return None
        even_start, odd_start = case_starts(points)
        even, odd = _gap_steps(gaps[0], even_start, "even_", strict=True), _gap_steps(gaps[1], odd_start, "odd_", strict=True)
        if even is None or odd is None:
            continue
        zero = _gap_steps((), claim.low, "gap_")
        assert zero is not None
        steps = [
            {
                "step_id": "recurrence_base",
                "rule": "recurrence_base_cases",
                "left": COUNT_VARIABLE,
                "relation": claim.relation,
                "right": claim.formula,
                "domain_low": 1,
                "points": list(range(1, points + 1)),
            },
            *even[0],
            *odd[0],
            {
                "step_id": "recurrence",
                "rule": "recurrence_induction",
                "left": COUNT_VARIABLE,
                "relation": claim.relation,
                "right": claim.formula,
                "domain_low": 1,
                "uses": ["recurrence_base", even[1], odd[1]],
            },
            *zero[0],
            _conclusion_step(claim, ["recurrence", zero[1]]),
        ]
        return _obligation(claim, applicable_reference, steps, recurrence=spec)
    return None


def _gap_steps(gap: Poly, low: int, prefix: str, *, strict: bool = False) -> tuple[list[dict[str, Any]], str] | None:
    """Steps showing gap >= 0 for n >= low by forward differences, and the id of the last one.

    With ``strict``, None unless the early points low..m-1 also hold, so the steps will check.
    """
    chain = [gap]
    while len(chain[-1]) > 1:
        chain.append(difference(chain[-1]))
    start = next(
        (m for m in range(low, low + MAX_INDUCTION_START + 1) if all(value_at(g, m) >= 0 for g in chain)),
        None,
    )
    if start is None or (strict and any(value_at(gap, m) < 0 for m in range(low, start))):
        return None

    def step(step_id: str, rule: str, left: str, at: int, **extra: Any) -> dict[str, Any]:
        return {"step_id": prefix + step_id, "rule": rule, "left": left, "relation": ">=", "right": "0", "domain_low": at, **extra}

    top = len(chain) - 1
    steps = [step(f"top{top}", "shifted_nonnegative_coefficients", render(chain[top]), start)]
    previous = f"{prefix}top{top}"
    for index in range(top - 1, -1, -1):
        steps.append(step(f"base{index}", "base_cases", render(chain[index]), start, points=[start]))
        steps.append(step(f"step{index}", "induction", render(chain[index]), start, uses=[f"{prefix}base{index}", previous]))
        previous = f"{prefix}step{index}"
    if start > low:
        steps.append(step("early", "base_cases", render(gap), low, points=list(range(low, start))))
        steps.append(step("whole", "split_domain", render(gap), low, uses=[f"{prefix}early", previous]))
        previous = f"{prefix}whole"
    return steps, previous


def _conclusion_step(claim: HypothesisClaim, uses: list[str]) -> dict[str, Any]:
    return {
        "step_id": "claim",
        "rule": "conclude_claim",
        "left": COUNT_VARIABLE,
        "relation": claim.relation,
        "right": claim.formula,
        "domain_low": claim.low,
        "uses": uses,
    }


def _obligation(
    claim: HypothesisClaim, reference: str, steps: list[dict[str, Any]], recurrence: RecurrenceSpec | None = None
) -> ProofObligation:
    used = {item["rule"] for item in steps}
    return ProofObligation(
        method="checked_derivation",
        rules=[rule for rule in PROOF_RULES if rule in used],
        assumptions=list(PROOF_ASSUMPTIONS),
        bound_reference=reference,
        domain_low=claim.low,
        domain_high=claim.high,
        steps=[ProofStep(**item) for item in steps],
        recurrence=recurrence,
    )


def _bound_function(claim: HypothesisClaim, size: int) -> dict[str, int]:
    if claim.key_repeat is None:
        return comparison_bounds(size)[claim.quantity]
    counts = [claim.key_repeat] * (size // claim.key_repeat) + ([size % claim.key_repeat] if size % claim.key_repeat else [])
    return duplicate_key_bounds(counts)[claim.quantity]


def _check_step(
    step: ProofStep,
    claim: HypothesisClaim,
    obligation: ProofObligation,
    applicable: str,
    forms: dict[str, str],
    results: dict[str, dict[str, Any]],
    recurrence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    by_id = {item.step_id: item for item in obligation.steps}

    def failed(reason: str, poly: Poly | None = None) -> dict[str, Any]:
        return {"status": "failed", "reason": reason, "polynomial": _strings(poly)}

    if any(results[used]["status"] != "checked" for used in step.uses):
        return failed("dependency_failed")
    right = polynomial(parse_expression(step.right))  # type: ignore[arg-type]
    if step.rule in ("recurrence_base_cases", "recurrence_induction"):
        if right is None:
            return failed("unsupported_expression")
        return _check_recurrence_step(step, claim, obligation, applicable, right, by_id, recurrence)
    if step.rule in ("derived_bound", "conclude_claim"):
        if right is None:
            return failed("unsupported_expression")
        return _check_quantity_step(step, claim, obligation, applicable, forms, right, by_id, results)
    gap = _normalized(step)
    if gap is None:
        return failed("unsupported_expression")
    if step.rule == "rational_identity":
        return _passed(gap) if gap == () else failed("not_identical", gap)
    if step.rule == "base_cases":
        if all(_holds(step.relation, value_at(gap, point)) for point in step.points):
            return _passed(gap)
        return failed("base_case_failed", gap)
    if step.rule == "shifted_nonnegative_coefficients":
        shifted = shift(gap, step.domain_low)
        return _passed(gap) if all(c >= 0 for c in shifted) else failed("not_nonnegative", gap)
    if step.rule == "induction":
        if len(step.uses) != 2:
            return failed("dependency_mismatch", gap)
        base, rise = by_id[step.uses[0]], by_id[step.uses[1]]
        if base.rule != "base_cases" or base.relation == "=" or step.domain_low not in base.points or _normalized(base) != gap:
            return failed("dependency_mismatch", gap)
        if rise.rule not in ALL_N_RULES or rise.domain_low > step.domain_low or _normalized(rise) != difference(gap):
            return failed("dependency_mismatch", gap)
        return _passed(gap)
    if len(step.uses) != 2:
        return failed("dependency_mismatch", gap)
    early, rest = by_id[step.uses[0]], by_id[step.uses[1]]
    if early.rule != "base_cases" or early.relation == "=" or _normalized(early) != gap:
        return failed("dependency_mismatch", gap)
    if rest.rule not in ALL_N_RULES or _normalized(rest) != gap or rest.domain_low <= step.domain_low:
        return failed("dependency_mismatch", gap)
    if not set(range(step.domain_low, rest.domain_low)) <= set(early.points):
        return failed("domain_mismatch", gap)
    return _passed(gap)


def _check_quantity_step(
    step: ProofStep,
    claim: HypothesisClaim,
    obligation: ProofObligation,
    applicable: str,
    forms: dict[str, str],
    right: Poly,
    by_id: dict[str, ProofStep],
    results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    def failed(reason: str) -> dict[str, Any]:
        return {"status": "failed", "reason": reason, "polynomial": _strings(right)}

    if step.rule == "derived_bound":
        if obligation.bound_reference != applicable:
            return failed("incompatible_bound")
        form = forms.get("maximum" if step.relation == "<=" else "minimum")
        if form is None:
            return failed("unsupported_bound")
        if polynomial(parse_expression(form)) != right:  # type: ignore[arg-type]
            return failed("bound_mismatch")
        if step.domain_low < SYMBOLIC_VALID_FROM:
            return failed("domain_mismatch")
        return _passed(right)
    if claim.relation not in ("<=", ">=") or step.relation != claim.relation:
        return failed("relation_unsupported")
    formula = polynomial(parse_expression(claim.formula))  # type: ignore[arg-type]
    if formula is None or formula != right or step.domain_low != claim.low:
        return failed("conclusion_mismatch")
    if len(step.uses) != 2:
        return failed("dependency_mismatch")
    bound_step, gap_step = by_id[step.uses[0]], by_id[step.uses[1]]
    if bound_step.rule not in ("derived_bound", "recurrence_induction"):
        return failed("dependency_mismatch")
    if bound_step.relation != claim.relation or bound_step.domain_low > claim.low:
        return failed("dependency_mismatch")
    bound = polynomial(parse_expression(bound_step.right))  # type: ignore[arg-type]
    if bound is None:
        return failed("dependency_mismatch")
    needed = _add(formula, _scale(bound, Fraction(-1))) if claim.relation == "<=" else _add(bound, _scale(formula, Fraction(-1)))
    if gap_step.rule not in ALL_N_RULES or gap_step.domain_low > claim.low or _normalized(gap_step) != needed:
        return failed("dependency_mismatch")
    return _passed(right)


def _check_recurrence_step(
    step: ProofStep,
    claim: HypothesisClaim,
    obligation: ProofObligation,
    applicable: str,
    right: Poly,
    by_id: dict[str, ProofStep],
    recurrence: dict[str, Any] | None,
) -> dict[str, Any]:
    def failed(reason: str) -> dict[str, Any]:
        return {"status": "failed", "reason": reason, "polynomial": _strings(right)}

    spec = obligation.recurrence
    if obligation.bound_reference != applicable:
        return failed("incompatible_bound")
    if spec is None or recurrence is None or not recurrence["registered"]:
        return failed("unsupported_recurrence" if spec is None or registered_recurrence(spec.quantity, spec.end) is None else "recurrence_mismatch")
    if not recurrence["agrees_with_bound"] or spec.end != ("maximum" if step.relation == "<=" else "minimum"):
        return failed("recurrence_mismatch")
    if step.rule == "recurrence_base_cases":
        if step.points != list(range(1, len(step.points) + 1)):
            return failed("missing_base_case")
        values = recurrence_values(spec, len(step.points))
        if values is None:
            return failed("unsupported_recurrence")
        sign = 1 if step.relation == "<=" else -1
        if any((value_at(right, point) - values[point]) * sign < 0 for point in step.points):
            return failed("base_case_failed")
        return _passed(right)
    if len(step.uses) != 3 or step.domain_low != 1:
        return failed("dependency_mismatch")
    base, even, odd = (by_id[used] for used in step.uses)
    if base.rule != "recurrence_base_cases" or base.relation != step.relation:
        return failed("dependency_mismatch")
    if polynomial(parse_expression(base.right)) != right:  # type: ignore[arg-type]
        return failed("dependency_mismatch")
    gaps = case_gaps(right, parse_expression(spec.cost), step.relation)  # type: ignore[arg-type]
    if gaps is None:
        return failed("unsupported_recurrence")
    starts = case_starts(len(base.points))
    for case, required, start in zip((even, odd), gaps, starts):
        if case.rule not in ALL_N_RULES or case.domain_low > start or _normalized(case) != required:
            return failed("case_mismatch")
    return _passed(right)


def _normalized(step: ProofStep) -> Poly | None:
    left = polynomial(parse_expression(step.left))  # type: ignore[arg-type]
    right = polynomial(parse_expression(step.right))  # type: ignore[arg-type]
    if left is None or right is None:
        return None
    if step.relation == "<=":
        return _add(right, _scale(left, Fraction(-1)))
    return _add(left, _scale(right, Fraction(-1)))


def _holds(relation: str, gap: Fraction) -> bool:
    return gap == 0 if relation == "=" else gap >= 0


def _passed(poly: Poly) -> dict[str, Any]:
    return {"status": "checked", "reason": "checked", "polynomial": _strings(poly)}


def _strings(poly: Poly | None) -> list[str] | None:
    return None if poly is None else [str(coefficient) for coefficient in poly]


def _trim(p: tuple[Fraction, ...]) -> Poly:
    items = list(p)
    while items and items[-1] == 0:
        items.pop()
    return tuple(items)


def _add(a: Poly, b: Poly) -> Poly:
    size = max(len(a), len(b))
    return _trim(tuple((a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(size)))


def _scale(a: Poly, factor: Fraction) -> Poly:
    return _trim(tuple(coefficient * factor for coefficient in a))


def _mul(a: Poly, b: Poly) -> Poly:
    if not a or not b:
        return ()
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return _trim(tuple(out))
