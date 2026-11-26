"""Seeding adapter for the comparison-program capability (, B6 stage, C6 capability). The adapter applies only when the problem's author declared a typed algorithm task (``method_task`` at intake):
a family (sort, select, min_max, merge), a size of 2 to 6 keys, and the family's parameters. It never reads the
question text to decide what was asked. Seeds come from: * the scripted generator, labelled ``generated`` with the strategy and construction kind as their source;
* candidates the author supplied, labelled ``caller``. Hypotheses and critique baselines are free text with no typed program, so they are listed as unconverted. The
default baselines are known methods: the registered insertion, merge and heap sorts, or a textbook program for the
family. They are capability defaults, marked as proposed unless the author declared baselines."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from agents.decision_record import ArtifactRef
from agents.method_development import CandidateSeed, MeasurePreference, SuccessCriterion
from agents.method_stage import ProblemFraming, SeedingResult, StageInputs
from science.comparison_candidates import DOMAIN, EVIDENCE
from science.comparison_generator import ScriptedComparisonGenerator
from science.comparison_programs import AlgorithmTask, behaviour_key, parse_task, program_issues
from science.independent_validation import canonical_fingerprint

RESOLUTION = 1e-9
FUTURE_NEEDS = [
    "A typed comparison program in the hypothesis or critique; free text cannot be converted without guessing.",
]


def _registered(name: str, text: str) -> CandidateSeed:
    return CandidateSeed(payload={"registered": name}, rationale=text)


def _two_pass_min_max(size: int) -> dict[str, Any]:
    steps = [{"op": "cmp_swap", "i": i - 1, "j": i} for i in range(size - 1, 0, -1)]
    steps += [{"op": "cmp_swap", "i": i, "j": i + 1} for i in range(1, size - 1)]
    return {"op": "seq", "steps": steps}


def _linear_merge(split: int, size: int) -> dict[str, Any]:
    def build(first: int, second: int, taken: list[int]) -> dict[str, Any]:
        if first == split or second == size:
            order = [*taken, *range(first, split), *range(second, size)]
            return {"op": "seq", "steps": []} if order == list(range(size)) else {"op": "permute", "order": order}
        return {
            "op": "if_le",
            "i": first,
            "j": second,
            "then": build(first + 1, second, [*taken, first]),
            "else": build(first, second + 1, [*taken, second]),
        }

    return build(0, split, [])


def default_baselines(task: AlgorithmTask) -> list[CandidateSeed]:
    """Known methods to beat. None of them is generated; all are textbook or registered procedures."""
    if task.family == "sort":
        return [
            _registered("insertion_sort", "Registered insertion sort (known method)."),
            _registered("merge_sort", "Registered top-down merge sort (known method)."),
            _registered("heap_sort", "Registered heap sort (known method)."),
        ]
    if task.family == "select":
        return [_registered("merge_sort", "Sort with the registered merge sort, then read the requested position (known method).")]
    if task.family == "min_max":
        return [CandidateSeed(payload={"program": _two_pass_min_max(task.size)}, rationale="Two passes: bubble the minimum down, then the maximum up (known method, 2n - 3).")]
    return [CandidateSeed(payload={"program": _linear_merge(task.split, task.size)}, rationale="Linear merge of the two runs (known method, m + n - 1).")]


class ComparisonSeeding:
    """Frames one declared algorithm task and supplies generated and caller seeds."""

    domain = DOMAIN

    def __init__(self, generator: Any = None) -> None:
        self.generator = generator or ScriptedComparisonGenerator()

    def task_issues(self, task: Any) -> list[dict[str, str]]:
        """Field-level issues with a declared task; ``outside_capability`` marks a request beyond this capability."""
        if task is None:
            return [{"field": "task", "code": "missing", "message": "Declare the task: family, size and the family's parameters."}]
        return parse_task(task)[1]

    def seed(self, inputs: StageInputs) -> SeedingResult:
        task, errors = parse_task(inputs.preferences.get("task"))
        if task is None:
            reason = "no_task_declared" if inputs.preferences.get("task") is None else "task_not_supported"
            return SeedingResult(supported=False, reason=reason, needs=[item["message"] for item in errors])
        declared = inputs.preferences.get("baselines")
        baselines = [CandidateSeed.model_validate(item) for item in declared] if declared else default_baselines(task)
        framing = ProblemFraming(
            objective=f"{task.describe().capitalize()} for every input, with as few key comparisons as possible in the worst case.",
            scope=(
                f"Inputs of exactly {task.size} keys from a totally ordered set, ties allowed, compared only with each other; "
                "procedures in the comparison-program representation. Nothing is claimed for other sizes, other cost models or running time."
            ),
            required_evidence=list(EVIDENCE),
            success_criteria=[SuccessCriterion(measure="worst_case_comparisons", comparator="<=", threshold=task.comparisons_budget)],
            primary=MeasurePreference(measure="worst_case_comparisons", direction="minimize"),
            resolution=RESOLUTION,
            tie_breaks=[
                MeasurePreference(measure="mean_comparisons", direction="minimize"),
                MeasurePreference(measure="program_size", direction="minimize"),
            ],
            baselines=baselines,
            evidence=[ArtifactRef(kind="algorithm_task", reference=f"{task.family}:n{task.size}", fingerprint=canonical_fingerprint(task.model_dump(mode="json")))],
            domain_inputs=task.model_dump(mode="json"),
        )

        def key(payload: dict[str, Any]) -> str:
            if "registered" in payload:
                return f"registered:{payload['registered']}"
            if program_issues(payload.get("program"), task.size):
                return f"invalid:{canonical_fingerprint(payload)}"
            return behaviour_key(payload["program"], task)

        generation = self.generator.generate(task, [seed.payload for seed in baselines], key)
        seeds = list(generation.seeds)
        unconverted: list[dict[str, Any]] = []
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
        for item in inputs.hypotheses:
            unconverted.append({"source": item["subject_id"], "reason": "The hypothesis states no typed comparison program, so there is nothing to convert."})
        for index, _ in enumerate((inputs.critique or {}).get("missing_baselines") or []):
            unconverted.append(
                {"source": f"critique.missing_baselines[{index}]", "reason": "Critique baselines are free text; only a typed comparison program can become a candidate."}
            )
        return SeedingResult(
            supported=True,
            framing=framing,
            seeds=seeds,
            unconverted=unconverted,
            needs=FUTURE_NEEDS if unconverted else [],
            generation=generation.report,
        )
