"""Domain capability: expression models of registered one-dimensional trajectories (a C6 proving adapter).

Candidates are C1-grammar expressions in time ``t`` that are linear in named parameters and polynomial in ``t``.
Parameters are fitted by least squares on the training samples (``t <= fit_until``) with ARC's own expression
interpreter. The fitted model is then evaluated on every sample, including later samples the fit never used,
through SymPy substitution, a separate evaluation path. Observations come from a registered in-process simulation.
No generated code runs and the experiment budget is not used.

This adapter exists to exercise the shared method-development engine. It is not the D3 domain choice, and
recovering the law a registered simulator implements demonstrates the loop, not a discovery.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import numpy as np
import sympy as sp

from agents.decision_record import ArtifactRef, CheckerIdentity, CheckResult, CheckScope, Dependency, EvidenceItem
from agents.method_development import (
    CandidateEvaluation,
    CapabilityUnavailable,
    DiagnosisFinding,
    Observations,
    ProblemSpecification,
    Revision,
)
from science.dimensions import Dimension, infer_dimension
from science.expressions import Bin, Call, Equation, ExpressionError, Node, evaluate, free_names, parse_expression, to_sympy
from science.independent_validation import canonical_fingerprint
from science.registry import run_registered_computation

DOMAIN = "physics"
REPRESENTATION = "c1_expression_linear_in_parameters"
VERSION = "c6.0"
OPERATIONS = ("simulate_constant_acceleration", "simulate_constant_jerk", "simulate_simple_harmonic_motion")
MEASURES = ("max_relative_error", "heldout_max_relative_error", "training_max_relative_error", "parameter_count")
TIME = "t"
MAX_TERMS = 8
MAX_POWER = 8
SIGNIFICANT_DIGITS = 12
# A revision term must explain at least this share of the training residual to be proposed.
MIN_RESIDUAL_REDUCTION = 0.5
_PARAMETER = re.compile(r"[a-z][a-z0-9_]{0,15}")
_T = sp.Symbol(TIME, real=True)
_FIT = "least_squares_fit"
_RANGE = "independent_evaluation"
_GRAMMAR = Dependency(kind="specification", identity="C1 expression grammar")
_INTERPRETER = Dependency(kind="implementation", identity="expressions.evaluate")
_TRAINING_VIEW = Dependency(kind="evidence_view", identity="training samples")


def _relative(predicted: float, observed: float) -> float:
    return abs(predicted - observed) / max(abs(observed), 1.0)


def _c1(expr: sp.Expr) -> str:
    return str(sp.expand(expr)).replace("**", "^")


def _calls(node: Node) -> list[Call]:
    if isinstance(node, Call):
        return [node, *_calls(node.arg)]
    if isinstance(node, Bin):
        return _calls(node.left) + _calls(node.right)
    return []


class ExpressionModelCapability:
    """Polynomial-in-time candidate models of a registered trajectory, fitted and checked on separate paths."""

    domain = DOMAIN
    representation = REPRESENTATION
    version = VERSION


    def problem_issues(self, problem: ProblemSpecification) -> list[str]:
        inputs = problem.domain_inputs
        issues: list[str] = []
        missing = {"operation", "request", "fit_until", "tolerance", "max_terms", "max_power"} - set(inputs)
        if missing:
            return [f"Domain inputs are missing: {', '.join(sorted(missing))}."]
        if inputs["operation"] not in OPERATIONS:
            issues.append(f"Operation {inputs['operation']} is not one of {', '.join(OPERATIONS)}.")
        request = inputs["request"]
        duration = request.get("duration") if isinstance(request, dict) else None
        if not isinstance(duration, (int, float)) or not isinstance(inputs["fit_until"], (int, float)) or not 0 < inputs["fit_until"] < duration:
            issues.append("fit_until must lie strictly inside the simulated duration, so later samples are held out from the fit.")
        if not isinstance(inputs["tolerance"], (int, float)) or inputs["tolerance"] <= 0:
            issues.append("tolerance must be positive.")
        for name, limit in (("max_terms", MAX_TERMS), ("max_power", MAX_POWER)):
            value = inputs[name]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= limit:
                issues.append(f"{name} must be an integer from 1 to {limit}.")
        named = {item.measure for item in problem.success_criteria} | {problem.primary.measure} | {item.measure for item in problem.tie_breaks}
        unknown = sorted(named - set(MEASURES))
        if unknown:
            issues.append(f"This capability reports no measure named {', '.join(unknown)}.")
        if "simulated_performance" not in problem.required_evidence:
            issues.append("This capability produces simulated_performance evidence only; the problem does not require it.")
        return issues

    def observations(self, problem: ProblemSpecification) -> Observations:
        inputs = problem.domain_inputs
        request_id = "sim-" + hashlib.sha256(problem.fingerprint().encode("utf-8")).hexdigest()[:16]
        request = {**inputs["request"], "request_id": request_id}
        result = run_registered_computation(inputs["operation"], request)
        if getattr(result, "status", None) != "completed" or not getattr(result, "samples", None):
            errors = "; ".join(str(item.get("message") or item) for item in getattr(result, "errors", []) or []) or "no samples"
            raise CapabilityUnavailable(f"{inputs['operation']} produced no observations ({errors})")
        samples = [(float(sample.time), float(sample.position)) for sample in result.samples]
        training = [item for item in samples if item[0] <= inputs["fit_until"]]
        return Observations(
            reference=f"{inputs['operation']}:{result.result_id}",
            fingerprint=canonical_fingerprint({"operation": inputs["operation"], "request": request, "samples": samples}),
            summary={
                "operation": inputs["operation"],
                "result_id": result.result_id,
                "sample_count": len(samples),
                "fit_until": inputs["fit_until"],
                "training_samples": len(training),
                "heldout_samples": len(samples) - len(training),
            },
            data=samples,
        )


    def validate(self, problem: ProblemSpecification, payload: dict[str, Any]) -> list[str]:
        inputs = problem.domain_inputs
        if not isinstance(payload, dict) or set(payload) != {"form", "parameters"}:
            return ["A candidate needs exactly a 'form' and a 'parameters' list."]
        parameters = payload["parameters"]
        if (
            not isinstance(parameters, list)
            or not parameters
            or not all(isinstance(name, str) and _PARAMETER.fullmatch(name) for name in parameters)
            or len(set(parameters)) != len(parameters)
            or TIME in parameters
        ):
            return ["Parameters must be distinct lower-case names other than t."]
        if len(parameters) > inputs["max_terms"]:
            return [f"The candidate has {len(parameters)} parameters; the problem allows {inputs['max_terms']}."]
        if not isinstance(payload["form"], str):
            return ["The form must be text in the C1 grammar."]
        try:
            node = parse_expression(payload["form"])
        except ExpressionError as exc:
            return [f"The form is not in the C1 grammar ({exc.code})."]
        if isinstance(node, Equation):
            return ["The form must be an expression, not an equation."]
        names = free_names(node)
        issues = [f"Name {name} is neither t nor a declared parameter." for name in sorted(names - set(parameters) - {TIME})]
        issues += [f"Parameter {name} does not appear in the form." for name in parameters if name not in names]
        env = {TIME: Dimension.named("time"), **{name: Dimension.dimensionless() for name in parameters}}
        for call in _calls(node):
            try:
                infer_dimension(call, env, [])
            except ExpressionError as exc:
                if exc.code == "dimensionless_function":
                    issues.append(f"{call.name}() of t is dimensionally invalid: t is a time in s, and {call.name} needs a dimensionless argument.")
        if issues:
            return issues
        expr, bases, offset = self._structure(node, parameters)
        symbols = {sp.Symbol(name, real=True) for name in parameters}
        if any(basis.free_symbols & symbols for basis in bases):
            return ["The form is not linear in its parameters, so least squares cannot fit it."]
        for term in [*bases, offset]:
            if not term.is_polynomial(_T):
                return [f"Term {_c1(term)} is not a polynomial in t."]
            if sp.Poly(term, _T).degree() > inputs["max_power"]:
                return [f"Term {_c1(term)} exceeds the allowed power t^{inputs['max_power']}."]
        rows = [[basis.subs(_T, point) for basis in bases] for point in range(1, len(bases) + 2)]
        if sp.Matrix(rows).rank() < len(bases):
            return ["The parameters are not identifiable: their terms are linearly dependent."]
        return []

    def canonical_key(self, problem: ProblemSpecification, payload: dict[str, Any]) -> str:
        _, bases, offset = self._structure(parse_expression(payload["form"]), payload["parameters"])
        return json.dumps({"terms": sorted(_c1(basis) for basis in bases), "offset": _c1(offset)})

    @staticmethod
    def _structure(node: Node, parameters: list[str]) -> tuple[sp.Expr, list[sp.Expr], sp.Expr]:
        expr = to_sympy(node)
        symbols = [sp.Symbol(name, real=True) for name in parameters]
        bases = [sp.expand(sp.diff(expr, symbol)) for symbol in symbols]
        offset = sp.expand(expr.subs({symbol: 0 for symbol in symbols}))
        return expr, bases, offset


    def evaluate(self, problem: ProblemSpecification, candidate_id: str, payload: dict[str, Any], observations: Observations) -> CandidateEvaluation:
        inputs = problem.domain_inputs
        node = parse_expression(payload["form"])
        parameters = list(payload["parameters"])
        samples = observations.data
        training = [item for item in samples if item[0] <= inputs["fit_until"]]
        heldout = [item for item in samples if item[0] > inputs["fit_until"]]
        values = self._fit(node, parameters, training)
        tolerance = float(inputs["tolerance"])

        fitted_train = [evaluate(node, {TIME: time, **values}) for time, _ in training]
        train_errors = [_relative(pred, obs) for pred, (_, obs) in zip(fitted_train, training)]
        fitted = to_sympy(node).subs({sp.Symbol(name, real=True): sp.Float(value, 17) for name, value in values.items()})
        predictions = [float(fitted.subs(_T, sp.Float(time, 17)).evalf(30)) for time, _ in samples]
        errors = [_relative(pred, obs) for pred, (_, obs) in zip(predictions, samples)]
        held_errors = errors[len(training):]
        measures = {
            "training_max_relative_error": max(train_errors),
            "max_relative_error": max(errors),
            "parameter_count": float(len(parameters)),
        }
        if held_errors:
            measures["heldout_max_relative_error"] = max(held_errors)

        source = observations.reference
        provenance = [ArtifactRef(kind="observations", reference=source, fingerprint=observations.fingerprint)]
        operation = inputs["operation"]
        model_note = f"Agreement is with the registered {operation} model, not with measurements; it is not empirical validity."
        fit_passed = measures["training_max_relative_error"] <= tolerance
        worst_train = sorted(zip(train_errors, training, fitted_train), key=lambda item: -item[0])[:3]
        fit_check = CheckResult(
            check_id=f"fit:{candidate_id}",
            purpose="Fit the candidate's parameters to the training samples and check the residuals.",
            subject_id=candidate_id,
            status="passed" if fit_passed else "failed",
            category="mechanical",
            evidence_kind="simulated_performance",
            scope=CheckScope(description=f"Training samples t <= {inputs['fit_until']} s ({len(training)} samples) of {operation}.", covers_subject=False),
            findings=[f"Maximum training relative error {measures['training_max_relative_error']:.3e} against tolerance {tolerance:g}."],
            evidence=[EvidenceItem(reference=source, role="supports" if fit_passed else "contradicts", detail=f"{len(training)} training samples", source=operation)],
            counterexamples=[] if fit_passed else [f"t={time:g} s: observed {obs:.9g}, fitted {pred:.9g}" for error, (time, obs), pred in worst_train if error > tolerance],
            provenance=provenance,
            limitations=[model_note],
            uncertainty=[f"Parameters are float least-squares estimates rounded to {SIGNIFICANT_DIGITS} significant digits."],
            checker=CheckerIdentity(implementation="numpy.linalg.lstsq with expressions.evaluate", version=VERSION),
            reviewer_id=_FIT,
        )
        range_passed = measures["max_relative_error"] <= tolerance
        worst = sorted(
            ((error, time, obs, pred, index >= len(training)) for index, (error, (time, obs), pred) in enumerate(zip(errors, samples, predictions))),
            key=lambda item: -item[0],
        )[:3]
        range_check = CheckResult(
            check_id=f"range:{candidate_id}",
            purpose="Evaluate the fitted candidate on every sample, including later samples the fit never used.",
            subject_id=candidate_id,
            status="passed" if range_passed else "failed",
            category="mechanical",
            evidence_kind="simulated_performance",
            scope=CheckScope(
                description=f"Every sample of {operation} over its simulated duration, including {len(heldout)} held-out samples after t = {inputs['fit_until']} s.",
                covers_subject=True,
            ),
            findings=[
                f"Maximum relative error {measures['max_relative_error']:.3e} over all samples against tolerance {tolerance:g}.",
                *([f"Maximum relative error {measures['heldout_max_relative_error']:.3e} on held-out samples."] if held_errors else []),
            ],
            evidence=[EvidenceItem(reference=source, role="supports" if range_passed else "contradicts", detail=f"{len(samples)} samples", source=operation)],
            counterexamples=[]
            if range_passed
            else [f"t={time:g} s{' (held out)' if held else ''}: observed {obs:.9g}, predicted {pred:.9g}" for error, time, obs, pred, held in worst if error > tolerance],
            provenance=provenance,
            limitations=[model_note, "Extrapolation was checked only up to the simulated duration."],
            checker=CheckerIdentity(implementation="sympy substitution and evalf", version=VERSION),
            reviewer_id=_RANGE,
        )
        failures = [*fit_check.counterexamples, *range_check.counterexamples]
        return CandidateEvaluation(
            measures=measures,
            checks=[fit_check, range_check],
            artifacts={"parameters": values, "fitted_form": _c1(fitted).replace(" ", ""), "training_samples": len(training), "heldout_samples": len(heldout)},
            failures=failures,
        )

    @staticmethod
    def _fit(node: Node, parameters: list[str], training: list[tuple[float, float]]) -> dict[str, float]:
        zero = {name: 0.0 for name in parameters}
        offsets = [evaluate(node, {TIME: time, **zero}) for time, _ in training]
        design = np.array(
            [[evaluate(node, {TIME: time, **zero, name: 1.0}) - offset for name in parameters] for (time, _), offset in zip(training, offsets)]
        )
        target = np.array([obs - offset for (_, obs), offset in zip(training, offsets)])
        coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
        return {name: float(f"{value:.{SIGNIFICANT_DIGITS}g}") for name, value in zip(parameters, coefficients)}


    def diagnose(
        self,
        problem: ProblemSpecification,
        payload: dict[str, Any],
        evaluation: CandidateEvaluation,
        observations: Observations,
        shortfalls: list[str],
    ) -> DiagnosisFinding:
        """Propose revisions from the training residuals only; held-out samples never shape a revision's form."""
        inputs = problem.domain_inputs
        tolerance = float(inputs["tolerance"])
        node = parse_expression(payload["form"])
        parameters = list(payload["parameters"])
        _, bases, offset = self._structure(node, parameters)
        values = evaluation.artifacts["parameters"]
        training = [item for item in observations.data if item[0] <= inputs["fit_until"]]
        if evaluation.measures["max_relative_error"] > tolerance:
            return self._missing_term(problem, node, parameters, bases, offset, values, training)
        scale = max(max(abs(obs) for _, obs in training), 1.0)
        negligible = []
        for name, basis in zip(parameters, bases):
            contribution = max(abs(values[name] * float(basis.subs(_T, time))) for time, _ in training)
            if contribution <= tolerance * scale:
                negligible.append((name, basis, contribution))
        kept = [(name, basis) for name, basis in zip(parameters, bases) if name not in {item[0] for item in negligible}]
        if negligible and kept:
            terms = ", ".join(f"{name}*{_c1(basis)}" for name, basis, _ in negligible)
            largest = max(item[2] for item in negligible)
            return DiagnosisFinding(
                weakness=f"The candidate is accurate but falls short on: {' '.join(shortfalls)}",
                evidence=[f"Terms {terms} contribute at most {largest:.3e} over the training range, below tolerance {tolerance:g} of the data scale."],
                revisions=[
                    Revision(
                        payload={"form": self._form(kept, offset), "parameters": [name for name, _ in kept]},
                        rationale=f"Drop {terms}: their fitted contribution is below the tolerance, so they add parameters without accuracy.",
                    )
                ],
            )
        return DiagnosisFinding(
            weakness=f"The candidate is accurate but falls short on: {' '.join(shortfalls)} No term can be removed without losing accuracy.",
            evidence=[f"Smallest term contribution exceeds tolerance {tolerance:g} of the data scale."],
        )

    def _missing_term(
        self,
        problem: ProblemSpecification,
        node: Node,
        parameters: list[str],
        bases: list[sp.Expr],
        offset: sp.Expr,
        values: dict[str, float],
        training: list[tuple[float, float]],
    ) -> DiagnosisFinding:
        inputs = problem.domain_inputs
        residual = np.array([obs - evaluate(node, {TIME: time, **values}) for time, obs in training])
        total = float(residual @ residual)
        if len(parameters) >= inputs["max_terms"]:
            return DiagnosisFinding(
                weakness=f"The candidate misses the tolerance, and the limit of {inputs['max_terms']} parameters leaves no room for another term.",
                evidence=[f"Training residual sum of squares {total:.3e}."],
            )
        if total == 0.0:
            return DiagnosisFinding(
                weakness="The fit is exact on the training samples but fails on later samples; the training residual gives no direction for a revision.",
                evidence=["Training residual sum of squares 0."],
            )
        times = np.array([time for time, _ in training])
        current = np.array([[float(basis.subs(_T, time)) for basis in bases] for time in times])
        reductions = []
        for power in range(inputs["max_power"] + 1):
            term = _T**power
            rows = [[basis.subs(_T, point) for basis in [*bases, term]] for point in range(1, len(bases) + 3)]
            if sp.Matrix(rows).rank() <= len(bases):
                continue
            # Refitting with the extra term changes the existing coefficients too, so score only the part of the
            # term that the current terms cannot already express.
            column = times**power
            projection, *_ = np.linalg.lstsq(current, column, rcond=None)
            novel = column - current @ projection
            if float(novel @ novel) <= 1e-12 * float(column @ column):
                continue
            reductions.append((float(novel @ residual) ** 2 / (float(novel @ novel) * total), power))
        evidence = [f"Training residual sum of squares {total:.3e}."]
        evidence += [f"A t^{power} term explains {share:.1%} of it." for share, power in reductions]
        best = max(reductions, default=None)
        if best is None or best[0] < MIN_RESIDUAL_REDUCTION:
            return DiagnosisFinding(
                weakness=(
                    f"No permitted power of t explains at least {MIN_RESIDUAL_REDUCTION:.0%} of the training residual; "
                    "the representation may be inadequate for this system."
                ),
                evidence=evidence,
            )
        share, power = best
        name = next(f"c{index}" for index in range(len(parameters) + MAX_TERMS + 1) if f"c{index}" not in parameters)
        kept = list(zip(parameters, bases)) + [(name, _T**power)]
        return DiagnosisFinding(
            weakness=f"The candidate leaves a systematic training residual that a t^{power} term explains ({share:.1%}).",
            evidence=evidence,
            revisions=[
                Revision(
                    payload={"form": self._form(kept, offset), "parameters": [item for item, _ in kept]},
                    rationale=f"Add {name}*t^{power}: it explains {share:.1%} of the training residual, the most of any permitted power.",
                )
            ],
        )

    @staticmethod
    def _form(terms: list[tuple[str, sp.Expr]], offset: sp.Expr) -> str:
        parts = []
        for name, basis in terms:
            if basis == 1:
                parts.append(name)
            elif basis.is_Symbol or basis.is_Pow:
                parts.append(f"{name}*{_c1(basis)}")
            else:
                parts.append(f"{name}*({_c1(basis)})")
        if offset != 0:
            parts.append(f"({_c1(offset)})")
        return " + ".join(parts)


    def generator_dependencies(self) -> list[Dependency]:
        return [_INTERPRETER, Dependency(kind="implementation", identity="numpy.linalg.lstsq"), _GRAMMAR, _TRAINING_VIEW]

    def reviewers(self) -> list[dict[str, Any]]:
        return [
            {
                "reviewer_id": _FIT,
                "role": "validation",
                "method": "mechanical",
                "implementation": "numpy.linalg.lstsq with expressions.evaluate",
                "outcome": "Fits the parameters and reports the training residuals.",
                "dependencies": [_INTERPRETER, Dependency(kind="implementation", identity="numpy.linalg.lstsq"), _TRAINING_VIEW],
            },
            {
                "reviewer_id": _RANGE,
                "role": "mechanical_verifier",
                "method": "mechanical",
                "implementation": "sympy substitution and evalf",
                "outcome": "Evaluates the fitted model on every registered sample, including held-out ones.",
                "dependencies": [Dependency(kind="implementation", identity="sympy.evalf"), _GRAMMAR, Dependency(kind="evidence_view", identity="all registered samples")],
            },
        ]

    def limitations(self, problem: ProblemSpecification) -> list[str]:
        operation = problem.domain_inputs.get("operation")
        return [
            f"Observations come from the registered {operation} simulation; agreement is with that model, not with measurements, and is not empirical validity.",
            "Recovering the law a registered simulator implements demonstrates the loop; it is not a discovery.",
            "Candidates are polynomials in t that are linear in their parameters; laws outside this representation cannot be found here.",
            "Revisions are triggered when later samples fail and are built from training residuals only; later samples still influence which candidates get revised, so they are not an untouched test for revised candidates.",
            "The fit and the range check share the C1 grammar specification, so the range check is only partially independent of the construction.",
        ]
