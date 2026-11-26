"""Seeding adapter for the expression-model capability: what a research run can defensibly hand it . The adapter applies only when the run computed, and audited, one registered one-dimensional trajectory operation;
the problem is then to model that run's position samples. Seeds come from two places: * a hypothesis's typed ``equation`` field, parsed with the C1 grammar. ``target = expression`` contributes the right side; a bare expression contributes itself. Every name other than ``t`` and the target becomes a fitted parameter. Text that does not parse is still handed over unchanged, so the capability rejects it visibly before evaluation;
* seeds the caller put in the run state, kept apart by origin. Free-text critique baselines and hypotheses without an equation are listed as unconverted. Nothing is generated,
no model is asked for a candidate, and no candidate text is executed."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from agents.decision_record import ArtifactRef
from agents.method_development import CandidateSeed, MeasurePreference, SuccessCriterion
from agents.method_stage import ProblemFraming, SeedingResult, StageInputs
from science.expression_candidates import DOMAIN, OPERATIONS, TIME
from science.expressions import Equation, ExpressionError, Var, free_names, parse_expression
from science.independent_validation import canonical_fingerprint

TOLERANCE = 1e-6
RESOLUTION = 1e-9
MAX_TERMS = 5
MAX_POWER = 5
MIN_SAMPLES = 8
BASELINES = [
    CandidateSeed(payload={"form": "c0", "parameters": ["c0"]}, rationale="Constant position."),
    CandidateSeed(payload={"form": "c0 + c1*t", "parameters": ["c0", "c1"]}, rationale="Constant velocity."),
]
FUTURE_NEEDS = [
    "A capability for this operation's outputs (for example multi-dimensional or discrete results) and a seeding adapter that frames its problem.",
    "A typed candidate field in the critique; free-text baselines cannot be converted without guessing.",
]


class ExpressionSeeding:
    """Frames a position-modelling problem from one audited trajectory run and converts typed seeds."""

    domain = DOMAIN

    def seed(self, inputs: StageInputs) -> SeedingResult:
        computation = inputs.computation
        if computation is None:
            return SeedingResult(supported=False, reason="no_computation", needs=FUTURE_NEEDS)
        operation = computation.get("operation")
        if operation not in OPERATIONS:
            return SeedingResult(supported=False, reason="unsupported_operation", needs=FUTURE_NEEDS)
        if computation.get("status") not in {"computed", "evaluated"} or (computation.get("audit") or {}).get("status") != "matched":
            return SeedingResult(supported=False, reason="computation_not_completed")
        request = {key: value for key, value in (computation.get("computation_request") or {}).items() if key != "request_id"}
        duration = request.get("duration")
        count = request.get("sample_count")
        if not isinstance(duration, (int, float)) or duration <= 0 or not isinstance(count, int) or count < MIN_SAMPLES:
            return SeedingResult(supported=False, reason="too_few_samples")

        seeds: list[CandidateSeed] = []
        unconverted: list[dict[str, Any]] = []
        for item in inputs.hypotheses:
            seed, problem = _from_hypothesis(item)
            if seed is not None:
                seeds.append(seed)
            else:
                unconverted.append({"source": item["subject_id"], "reason": problem})
        for index, raw in enumerate(inputs.caller_seeds):
            try:
                seed = CandidateSeed.model_validate(raw)
            except ValidationError as exc:
                unconverted.append({"source": f"method_seeds[{index}]", "reason": f"Not a candidate seed: {exc.errors()[0]['msg']}."})
                continue
            if seed.origin != "caller":
                unconverted.append({"source": f"method_seeds[{index}]", "reason": "A caller seed cannot claim another origin."})
                continue
            source = ArtifactRef(kind="caller_seed", reference=f"method_seeds[{index}]", fingerprint=canonical_fingerprint(seed.payload))
            seeds.append(seed.model_copy(update={"source": source}))
        for index, baseline in enumerate((inputs.critique or {}).get("missing_baselines") or []):
            unconverted.append(
                {
                    "source": f"critique.missing_baselines[{index}]",
                    "reason": "Critique baselines are free text; only a typed C1 expression can become a candidate.",
                }
            )

        framing = ProblemFraming(
            objective=f"Predict position over the whole simulated duration of the registered {operation} run within relative tolerance {TOLERANCE:g}.",
            scope=f"Position samples of this run's registered {operation} computation over its simulated duration; not measurements.",
            required_evidence=["simulated_performance"],
            success_criteria=[SuccessCriterion(measure="max_relative_error", comparator="<=", threshold=TOLERANCE)],
            primary=MeasurePreference(measure="max_relative_error", direction="minimize"),
            resolution=RESOLUTION,
            tie_breaks=[MeasurePreference(measure="parameter_count", direction="minimize")],
            baselines=BASELINES,
            evidence=[
                ArtifactRef(
                    kind="computation",
                    reference=str(computation.get("computation_result_id") or operation),
                    fingerprint=computation.get("computation_request_fingerprint"),
                )
            ],
            domain_inputs={
                "operation": operation,
                "request": request,
                "fit_until": duration / 2,
                "tolerance": TOLERANCE,
                "max_terms": MAX_TERMS,
                "max_power": MAX_POWER,
            },
        )
        return SeedingResult(supported=True, framing=framing, seeds=seeds, unconverted=unconverted, needs=FUTURE_NEEDS if unconverted else [])


def _from_hypothesis(item: dict[str, Any]) -> tuple[CandidateSeed | None, str | None]:
    equation = item["record"].get("equation")
    if not isinstance(equation, dict) or not isinstance(equation.get("expression"), str):
        return None, "The hypothesis states no equation, so there is no typed form to convert."
    text = equation["expression"]
    source = ArtifactRef(kind="hypothesis", reference=item["subject_id"], fingerprint=item["fingerprint"])
    declared = [entry.get("symbol") for entry in equation.get("symbols") or [] if isinstance(entry, dict)]
    try:
        parsed = parse_expression(text)
    except ExpressionError:
        # Handed over unchanged: the capability's validation rejects it before any evaluation.
        parameters = sorted({name for name in declared if isinstance(name, str) and name != TIME})
        payload = {"form": text, "parameters": parameters}
    else:
        if isinstance(parsed, Equation) and isinstance(parsed.left, Var):
            target = parsed.left.name
            form = text.split("=", 1)[1].strip()
            parameters = sorted(free_names(parsed.right) - {TIME, target})
        else:
            form = text
            parameters = sorted(free_names(parsed) - {TIME})
        payload = {"form": form, "parameters": parameters}
    rationale = f"Converted from the equation stated by {item['subject_id']}: {text}"
    return CandidateSeed(payload=payload, rationale=rationale, origin="hypothesis", source=source), None
