"""Check a hypothesis's structured claim against derived bounds and a bounded search.

A claim says: for every n in [low, high] and every arrangement of the keys, a comparison
count stands in a relation to a formula in n. Each n is settled, if at all, by one of:

* a derived per-size bound that every arrangement obeys and the claim cannot meet
  (``contradicted``) or that already implies it (``implied``);
* an arrangement whose count violates the claim, recounted by hand (``refuted``);
* exhaustive enumeration of every arrangement, n <= 8, finding none (``enumerated``).

Any other n stays ``open``. Derived bounds are not human-reviewed proofs and enumeration
is finite evidence. Since d2.14 a claim may carry a proof obligation; when the proof checker
accepts it and the independent audit matches, the outcome is ``established_by_checked_derivation``:
the claim follows, for every integer in its domain, from a derived bound by the listed rules.
That is a mechanically checked derivation, not a human-reviewed proof, and it inherits the
bound's ``derived`` status. A claim without an upper end is never settled by per-size checks
alone. Since d2.15 the derivation may reach a merge sort bound through its registered
recurrence; the record lists that as ``recurrence_derivation`` evidence. Records keep their
version: a d2.13 or d2.14 record is rebuilt by its own version's rules.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from typing import Any

import sympy as sp

from agents.research_schemas import CLAIM_VARIABLE, MAX_CLAIM_SIZE, HypothesisClaim
from science import independent_validation
from science.expressions import canonical, parse_expression, to_sympy
from science.proof_checker import check_proof
from science.heap_sort_comparisons import (
    HEAP_BOUND_VERSION,
    HEAP_KEY_BOUND_VERSION,
    HEAP_SIMULATOR_VERSION,
    heap_comparison_bounds,
    heap_key_bounds,
    heap_sort_counts,
)
from science.independent_validation import canonical_fingerprint
from science.sorting_comparisons import (
    SORTING_SIMULATOR_VERSION,
    comparison_bounds,
    duplicate_key_bounds,
    insertion_sort_counts,
    merge_interleaved_input,
    merge_sort_counts,
)

CLAIM_CHECK_VERSION = "d2.15"
SUPPORTED_VERSIONS = ("d2.13", "d2.14", "d2.15")
OUTCOMES = (
    "contradicts_derived_bound",
    "established_by_checked_derivation",
    "implied_by_derived_bound",
    "refuted_by_witness",
    "consistent_with_enumeration",
    "not_established",
)
SIZE_STATUSES = ("contradicted", "refuted", "implied", "enumerated", "open")
EXHAUSTIVE_LIMIT = independent_validation.MAX_EXHAUSTIVE_SIZE
CONSTRUCTIONS = ("sorted", "non_increasing", "merge_interleaved")
# |count - formula| at or below this share of max(1, |formula|) is a numerical tie; only an exact proof makes it equal.
TIE_TOLERANCE = sp.Float("1e-40", 60)

OPERATION_VERSIONS = {
    "insertion_sort_comparisons": SORTING_SIMULATOR_VERSION,
    "merge_sort_comparisons": SORTING_SIMULATOR_VERSION,
    "heap_sort_comparisons": HEAP_SIMULATOR_VERSION,
}
TIE_RULES = {
    "insertion_sort_comparisons": "a[j] > key; an equal key stops the scan",
    "merge_sort_comparisons": "left <= right; an equal head is taken from the left half",
    "heap_sort_comparisons": "a[2i+2] > a[2i+1] and a[child] > a[i]; a tie keeps the left child and stops at the parent",
}
LIMITATION_REVIEW = "Derived bounds follow from stated derivations checked by an independent recount; no person has reviewed them."
LIMITATION_RANGE = "The claim is checked only for the integers n in its stated range; nothing is inferred outside it."
LIMITATION_FINITE = (
    f"Exhaustive enumeration covers n <= {EXHAUSTIVE_LIMIT} only; for larger n only the named constructions are tried, "
    "so a false claim can remain not established."
)
LIMITATION_DERIVATION = (
    "A checked derivation applies only its listed rules to a derived bound; it keeps that bound's derived status "
    "and is not a human-reviewed proof."
)
LIMITATION_UNBOUNDED = (
    f"For a domain without an upper end, per-size checks cover n <= {MAX_CLAIM_SIZE} only; "
    "only a checked derivation covers every n."
)
LIMITATION_RECURRENCE = (
    "A recurrence derivation uses only the registered merge sort recurrence and its derived status; agreement of that "
    f"recurrence with the bound function is checked for n <= {MAX_CLAIM_SIZE}, and no person has reviewed either."
)
EVIDENCE_TYPES = (
    "derived_bound_per_size",
    "recounted_witness",
    "exhaustive_enumeration",
    "checked_derivation",
    "recurrence_derivation",
)


def bound_source(quantity: str, key_repeat: int | None) -> tuple[str, str]:
    """The derived bound that applies to this quantity and input family, as (source, version)."""
    if key_repeat is None:
        if quantity == "heap_sort_comparisons":
            return "heap_comparison_bounds", HEAP_BOUND_VERSION
        return "comparison_bounds", SORTING_SIMULATOR_VERSION
    if quantity == "heap_sort_comparisons":
        return "heap_key_bounds", HEAP_KEY_BOUND_VERSION
    return "duplicate_key_bounds", SORTING_SIMULATOR_VERSION


def family_counts(size: int, key_repeat: int | None) -> list[int]:
    """Key multiplicities of v // g for v in 0..n-1 (all ones for distinct keys)."""
    group = key_repeat or 1
    counts = [group] * (size // group)
    return counts + [size % group] if size % group else counts


def check_claim(raw: HypothesisClaim | dict[str, Any], *, version: str = CLAIM_CHECK_VERSION) -> dict[str, Any]:
    """The fingerprinted check record of one claim under ``version`` (d2.13 or d2.14).

    Raises ``ValidationError`` for a malformed claim and ``ValueError`` for a version that
    cannot express it (d2.13 has no proofs and no open-ended domains).
    """
    if version not in SUPPORTED_VERSIONS:
        raise ValueError("unsupported_version")
    claim = raw if isinstance(raw, HypothesisClaim) else HypothesisClaim.model_validate(raw)
    legacy = version == "d2.13"
    if legacy and (claim.high is None or claim.proof is not None):
        raise ValueError("unsupported_version")
    if version == "d2.14" and claim.proof is not None and claim.proof.recurrence is not None:
        raise ValueError("unsupported_version")
    expression = to_sympy(parse_expression(claim.formula))
    source, bound_version = bound_source(claim.quantity, claim.key_repeat)
    reference = f"{source}@{bound_version}"
    applies = claim.reference is None or claim.reference == reference
    top = claim.high if claim.high is not None else MAX_CLAIM_SIZE
    sizes = [_check_size(claim, expression, size) for size in range(claim.low, top + 1)] if applies else []
    proof = proof_audit = None
    if not legacy and claim.proof is not None and applies:
        proof = check_proof(claim, reference, version)
        proof_audit = independent_validation.audit_proof_record(proof, claim)["status"]
    established = proof is not None and proof["status"] == "checked" and proof_audit == "matched"
    outcome = outcome_of([entry["status"] for entry in sizes], established=established, bounded=claim.high is not None)
    body = {
        "kind": "claim_check",
        "version": version,
        "claim": claim.model_dump(),
        "statement": claim_statement(claim),
        "canonical_formula": str(canonical(expression)),
        "outcome": outcome,
        "established": False,
        "bound_reference": {
            "reference": reference,
            "source": source,
            "version": bound_version,
            "status": "derived",
            "human_reviewed": False,
            "applies": applies,
        },
        "assumptions": _assumptions(claim),
        "domain": {"variable": CLAIM_VARIABLE, "low": claim.low, "high": claim.high, "integers": True},
        "search": {
            "exhaustive_method": "exhaustive_multiset_arrangements",
            "exhaustive_limit": EXHAUSTIVE_LIMIT,
            "constructions": list(CONSTRUCTIONS),
            "enumerated_sizes": [entry["n"] for entry in sizes if entry["search"]["method"] == "exhaustive_multiset_arrangements"],
        },
        "sizes": sizes,
        "reasons": _reasons(claim, reference, applies, sizes, outcome) + ([] if legacy else _proof_reasons(claim, proof, proof_audit)),
        "limitations": [LIMITATION_REVIEW, LIMITATION_RANGE, LIMITATION_FINITE]
        + ([] if legacy else [LIMITATION_DERIVATION, LIMITATION_UNBOUNDED])
        + ([LIMITATION_RECURRENCE] if version not in ("d2.13", "d2.14") else []),
        "provenance": {
            "checker_version": version,
            "operation_version": OPERATION_VERSIONS[claim.quantity],
            "bound_version": bound_version,
            "tie_rule": TIE_RULES[claim.quantity],
        },
    }
    if not legacy:
        body["proof"] = proof
        body["proof_audit"] = proof_audit
        recurrence = established and proof is not None and proof.get("recurrence") is not None
        body["evidence_types"] = evidence_types(sizes, established, recurrence=recurrence)
    return {**body, "fingerprint": canonical_fingerprint(body)}


def evidence_types(sizes: list[dict[str, Any]], established: bool, *, recurrence: bool = False) -> list[str]:
    """Which kinds of evidence the record rests on, kept apart: per-size bounds, witnesses, enumeration, derivations."""
    statuses = {entry["status"] for entry in sizes}
    found = {
        "derived_bound_per_size": bool(statuses & {"contradicted", "implied"}),
        "recounted_witness": "refuted" in statuses,
        "exhaustive_enumeration": any(entry["search"]["method"] == "exhaustive_multiset_arrangements" for entry in sizes),
        "checked_derivation": established,
        "recurrence_derivation": recurrence,
    }
    return [name for name in EVIDENCE_TYPES if found[name]]


def reproduce_claim_check(record: object) -> dict[str, Any]:
    """Rerun the check on a recorded claim; the rebuilt record must match the recorded one exactly."""
    if not isinstance(record, dict):
        return {"status": "integrity_failure", "code": "record"}
    body = {key: value for key, value in record.items() if key != "fingerprint"}
    if record.get("fingerprint") != canonical_fingerprint(body):
        return {"status": "integrity_failure", "code": "fingerprint"}
    if record.get("version") not in SUPPORTED_VERSIONS:
        return {"status": "unsupported_version", "code": "version"}
    try:
        rebuilt = check_claim(record.get("claim"), version=record["version"])  # type: ignore[arg-type]
    except ValueError:
        return {"status": "integrity_failure", "code": "claim"}
    if rebuilt["fingerprint"] != record["fingerprint"]:
        return {"status": "mismatch", "code": "rebuilt_record"}
    return {"status": "reproduced", "code": None, "fingerprint": record["fingerprint"]}


def outcome_of(statuses: list[str], *, established: bool = False, bounded: bool = True) -> str:
    """Contradiction and witnesses first; a checked, audited derivation next; per-size evidence only for bounded claims."""
    if not statuses:
        return "not_established"
    if "contradicted" in statuses:
        return "contradicts_derived_bound"
    if "refuted" in statuses:
        return "refuted_by_witness"
    if established:
        return "established_by_checked_derivation"
    if not bounded:
        return "not_established"
    if all(status == "implied" for status in statuses):
        return "implied_by_derived_bound"
    if all(status in ("implied", "enumerated") for status in statuses):
        return "consistent_with_enumeration"
    return "not_established"


def claim_statement(claim: HypothesisClaim) -> str:
    keys = "n distinct keys" if claim.key_repeat is None else f"keys v // {claim.key_repeat} for v in 0..n-1"
    domain = f"n >= {claim.low}" if claim.high is None else f"n in [{claim.low}, {claim.high}]"
    return f"For every integer {domain} and every arrangement of {keys}: {claim.quantity} {claim.relation} {claim.formula}."


def compare(count: int, value: sp.Expr) -> str:
    """Sign of count - value as below/equal/above, or undecided when a numerical tie has no exact proof."""
    difference = sp.Integer(count) - value
    if value.is_Rational:
        return "above" if difference > 0 else "below" if difference < 0 else "equal"
    approx = difference.evalf(60)
    scale = value.evalf(60)
    if not (approx.is_real and scale.is_real):
        return "undecided"
    if abs(approx) > TIE_TOLERANCE * max(1, abs(scale)):
        return "above" if approx > 0 else "below"
    return "equal" if sp.simplify(difference) == 0 else "undecided"


def violates(relation: str, sign: str) -> bool:
    return sign == "above" if relation == "<=" else sign == "below" if relation == ">=" else sign in ("above", "below")


def holds(relation: str, sign: str) -> bool:
    return sign in ("below", "equal") if relation == "<=" else sign in ("above", "equal") if relation == ">=" else sign == "equal"


def bound_decision(relation: str, signs: dict[str, str], bounds: dict[str, int]) -> str:
    """``contradicted`` if every value in [minimum, maximum] violates, ``implied`` if every value holds."""
    low, high = signs["minimum"], signs["maximum"]
    if relation == "<=":
        return "contradicted" if low == "above" else "implied" if holds("<=", high) else "undecided"
    if relation == ">=":
        return "contradicted" if high == "below" else "implied" if holds(">=", low) else "undecided"
    if low == "above" or high == "below":
        return "contradicted"
    return "implied" if bounds["minimum"] == bounds["maximum"] and low == "equal" else "undecided"


def _check_size(claim: HypothesisClaim, expression: sp.Expr, size: int) -> dict[str, Any]:
    value = expression.subs(sp.Symbol(CLAIM_VARIABLE, real=True), sp.Integer(size))
    counts = family_counts(size, claim.key_repeat)
    bounds = _bounds(claim.quantity, claim.key_repeat, size, counts)
    signs = {end: compare(bounds[end], value) for end in ("minimum", "maximum")}
    decision = bound_decision(claim.relation, signs, bounds)
    multiset = [key for key, count in enumerate(counts) for _ in range(count)]

    candidates: list[tuple[str, list[int], int]]
    if size <= EXHAUSTIVE_LIMIT:
        extremes = _arrangement_extremes(claim.quantity, tuple(multiset))
        search = {
            "method": "exhaustive_multiset_arrangements",
            "arrangements": extremes["arrangements"],
            "minimum": extremes["minimum"],
            "maximum": extremes["maximum"],
            "signs": {end: compare(extremes[end], value) for end in ("minimum", "maximum")},
        }
        candidates = [(f"exhaustive_{end}", list(extremes[f"{end}_input"]), extremes[end]) for end in ("maximum", "minimum")]
    else:
        built = {name: _construction(name, multiset) for name in CONSTRUCTIONS}
        tallies = {name: _count(claim.quantity, values) for name, values in built.items()}
        search = {
            "method": "named_constructions",
            "counts": tallies,
            "signs": {name: compare(count, value) for name, count in tallies.items()},
        }
        candidates = [(name, built[name], tallies[name]) for name in CONSTRUCTIONS]

    witness = None
    for name, values, count in candidates:
        if violates(claim.relation, compare(count, value)):
            recount = independent_validation._hand_counter(claim.quantity, values)
            witness = {
                "source": name,
                "values": values,
                "fingerprint": canonical_fingerprint(values),
                "count": count,
                "recount": recount,
                "recount_matches": recount == count,
            }
            break
    refuted = witness is not None and witness["recount_matches"]
    if decision == "contradicted":
        status = "contradicted"
    elif refuted:
        status = "refuted"
    elif decision == "implied":
        status = "implied"
    elif size <= EXHAUSTIVE_LIMIT and all(holds(claim.relation, sign) for sign in search["signs"].values()):
        status = "enumerated"
    else:
        status = "open"
    return {
        "n": size,
        "key_counts": counts,
        "formula_value": str(value),
        "formula_approx": str(value.evalf(15)),
        "bounds": dict(bounds),
        "bound_signs": signs,
        "bound_decision": decision,
        "search": search,
        "witness": witness,
        "status": status,
    }


def _bounds(quantity: str, key_repeat: int | None, size: int, counts: list[int]) -> dict[str, int]:
    if key_repeat is None:
        return heap_comparison_bounds(size) if quantity == "heap_sort_comparisons" else comparison_bounds(size)[quantity]
    return heap_key_bounds(counts) if quantity == "heap_sort_comparisons" else duplicate_key_bounds(counts)[quantity]


def _count(quantity: str, values: list[int]) -> int:
    if quantity == "insertion_sort_comparisons":
        return insertion_sort_counts(values)[1]
    if quantity == "merge_sort_comparisons":
        return merge_sort_counts(values)[1]
    return sum(heap_sort_counts(values)[1:])


def _construction(name: str, multiset: list[int]) -> list[int]:
    if name == "non_increasing":
        return multiset[::-1]
    if name == "merge_interleaved":
        return [multiset[rank] for rank in merge_interleaved_input(len(multiset))]
    return list(multiset)


@lru_cache(maxsize=None)
def _arrangement_extremes(quantity: str, multiset: tuple[int, ...]) -> dict[str, Any]:
    """Least and greatest counts over every distinct arrangement, each with its lexicographically first arrangement."""
    found: dict[str, Any] = {}
    arrangements = sorted(set(permutations(multiset)))
    for arrangement in arrangements:
        count = _count(quantity, list(arrangement))
        if "minimum" not in found or count < found["minimum"]:
            found["minimum"], found["minimum_input"] = count, arrangement
        if "maximum" not in found or count > found["maximum"]:
            found["maximum"], found["maximum_input"] = count, arrangement
    found["arrangements"] = len(arrangements)
    return found


def _assumptions(claim: HypothesisClaim) -> list[str]:
    keys = (
        "Keys are n distinct values; every one of the n! orders is an input."
        if claim.key_repeat is None
        else f"Keys are v // {claim.key_repeat} for v in 0..n-1; every distinct arrangement of that multiset is an input."
    )
    return [
        keys,
        f"Comparisons are counted by the registered operation at version {OPERATION_VERSIONS[claim.quantity]}.",
        f"Tie rule: {TIE_RULES[claim.quantity]}.",
    ]


def _proof_reasons(claim: HypothesisClaim, proof: dict[str, Any] | None, audit: str | None) -> list[str]:
    reasons = []
    if proof is not None:
        failed = [f"{step['step_id']} ({step['reason']})" for step in proof["steps"] if step["status"] != "checked"]
        if failed:
            reasons.append("The derivation did not check; failed steps: " + ", ".join(failed) + ".")
        elif audit != "matched":
            reasons.append(f"The derivation checked but its independent audit was {audit}, so it is not used.")
        else:
            rules = ", ".join(proof["obligation"]["rules"])
            source = (
                "the registered recurrence of the derived bound"
                if proof.get("recurrence") is not None
                else "the derived bound"
            )
            reasons.append(
                f"A checked derivation (rules: {rules}) gives the claim for every integer in its domain from {source} "
                f"{proof['bound']['reference']}; it is not human-reviewed."
            )
    if claim.high is None and (proof is None or proof["status"] != "checked" or audit != "matched"):
        reasons.append(f"The domain has no upper end; per-size checks up to n = {MAX_CLAIM_SIZE} do not establish it.")
    return reasons


def _reasons(claim: HypothesisClaim, reference: str, applies: bool, sizes: list[dict[str, Any]], outcome: str) -> list[str]:
    if not applies:
        return [
            f"The claim names {claim.reference}, but the derived bound for {claim.quantity} on this input family is "
            f"{reference}; quantities or assumptions differ, so nothing is compared."
        ]

    def listed(status: str) -> str:
        return ", ".join(str(entry["n"]) for entry in sizes if entry["status"] == status)

    reasons = []
    for status, text in (
        ("contradicted", "every arrangement violates the claim by the derived bound at n = "),
        ("refuted", "a recounted arrangement violates the claim at n = "),
        ("implied", "the derived bound implies the claim at n = "),
        ("enumerated", "every arrangement was counted and none violates the claim at n = "),
        ("open", "neither a derived bound, a witness, nor complete enumeration settles n = "),
    ):
        if listed(status):
            reasons.append(text + listed(status) + ".")
    if outcome == "consistent_with_enumeration":
        reasons.append("Surviving enumeration is finite evidence, not a proof.")
    if outcome == "implied_by_derived_bound":
        reasons.append("The implication rests on derived bounds, which are not human-reviewed proofs.")
    return reasons
