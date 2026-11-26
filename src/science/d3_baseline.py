"""Scripted-generator baseline on a frozen D3 problem set (, C6). Each problem runs through the comparison seeding adapter and the shared method engine with the problem's declared
criteria, baselines and the set's method budget, exactly as the B6 stage would. Results name the set's version and
fingerprint and fingerprints of the code that produced them, so a result cannot be mistaken for one from different
code. Wall-clock times are kept apart from the reproducible part. Nothing here executes candidate code: candidates are comparison programs interpreted by the capability, and no model,
network or experiment is involved."""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from math import comb
from typing import Any

from agents.method_development import MethodBudget, develop_methods
from agents.method_stage import MethodStageConfig, StageInputs, build_problem
from science.comparison_candidates import VERSION as CAPABILITY_VERSION
from science.comparison_candidates import ComparisonProgramCapability
from science.comparison_seeding import ComparisonSeeding
from science.d3_problem_set import FROZEN, ROOT, Problem, ProblemSet
from science.independent_validation import canonical_fingerprint

RESULT_KIND = "d3_scripted_generator_baseline"
CODE_FILES = (
    "src/science/comparison_programs.py",
    "src/science/comparison_generator.py",
    "src/science/comparison_candidates.py",
    "src/science/comparison_seeding.py",
    "src/science/d3_baseline.py",
    "src/agents/method_development.py",
    "src/agents/method_stage.py",
    "src/agents/decision_record.py",
)
COMMON_MODE = [
    "The generator, the three checks and the duplicate key all use the same representation specification and interpreter semantics (science/comparison_programs.py).",
    "The exhaustive check compares against Python's sorted(), which shares nothing with candidates; it runs candidates through the same interpreter the generator's duplicate screen uses.",
    "The count audit consults the capability's published-optimum table, written by the same author as this set's references: a value that is too high would let an impossible count through, and one that is too low would block a correct candidate.",
    "The recorded information bounds were written with the capability's lower_bound function; the compatibility check confirms they agree, which is consistency, not independent verification.",
    "No reviewer outside ARC has checked the capability, the references or these results.",
]


class ProtocolDrift(RuntimeError):
    """The engine would not apply the set's declared protocol."""


def code_fingerprints() -> dict[str, str]:
    """SHA-256 of each file with line endings normalised, so a checkout's line-ending style does not matter."""
    return {
        name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in CODE_FILES
    }


def _inputs(problem: Problem) -> StageInputs:
    evaluation = problem.evaluation
    return StageInputs(
        question=problem.statement,
        hypotheses=[],
        critique=None,
        evidence_ids=[],
        computation=None,
        caller_seeds=[],
        preferences={
            "task": problem.task,
            "success_criteria": [item.model_dump(mode="json") for item in evaluation.success_criteria],
            "primary": evaluation.primary.model_dump(mode="json"),
            "tie_breaks": [item.model_dump(mode="json") for item in evaluation.tie_breaks],
            "baselines": [item.model_dump(mode="json") for item in problem.baselines],
        },
    )


def _strategy(candidate: dict[str, Any]) -> str | None:
    reference = (candidate.get("source") or {}).get("reference") or ""
    return reference.split(":", 1)[1] if reference.startswith("scripted_comparison_generator:") else None


def _summarise(problem: Problem, record: dict[str, Any], generation: dict[str, Any]) -> dict[str, Any]:
    candidates = []
    for candidate in record["candidates"]:
        cid = candidate["candidate_id"]
        evaluation = record["evaluations"].get(cid)
        decision = record["decisions"].get(cid)
        candidates.append(
            {
                "candidate_id": cid,
                "origin": candidate["origin"],
                "strategy": _strategy(candidate),
                "parent_id": candidate["parent_id"],
                "status": candidate["status"],
                "issues": list(candidate["issues"]),
                "duplicate_of": candidate["duplicate_of"],
                "decision": decision["outcome"] if decision else None,
                "checks": {check["check_id"].split(":", 1)[0]: check["status"] for check in evaluation["checks"]} if evaluation else {},
                "measures": dict(evaluation["measures"]) if evaluation else {},
                "counterexamples": len(evaluation["artifacts"].get("counterexamples") or []) if evaluation else 0,
            }
        )
    primary = problem.evaluation.primary.measure

    def correct(item: dict[str, Any]) -> bool:
        return item["checks"].get("exhaustive") == "passed" and primary in item["measures"]

    generated = [item for item in candidates if item["origin"] in ("generated_seed", "revision") and correct(item)]
    baselines = [item for item in candidates if item["origin"] == "baseline" and correct(item)]
    best_generated = min((item["measures"][primary] for item in generated), default=None)
    best_baseline = min((item["measures"][primary] for item in baselines), default=None)
    floor = max(ref.value for ref in problem.references if ref.role == "validity_floor")
    cited = next((ref for ref in problem.references if ref.origin == "published"), None)
    threshold = problem.evaluation.success_criteria[0].threshold
    if threshold >= comb(int(problem.task["size"]), 2):
        attainable = "all_pairs_budget"
    elif any(correct(item) and item["measures"][primary] <= threshold for item in candidates):
        attainable = "met_in_run"
    else:
        attainable = "unestablished"
    screened_out = record["outcome"] == "rejected" and generation.get("accepted") == 0 and not record["candidates"]
    benchmark_outcome = "no_admissible_generated_candidate" if screened_out else record["outcome"]
    blocked_audit = any(item["checks"].get("count") == "blocked" for item in candidates)
    if record["outcome"] == "blocked" or blocked_audit:
        case_status, reason = "inconclusive", "the run was blocked or an audit blocked a candidate"
    elif record["outcome"] == "rejected" and not screened_out:
        case_status, reason = "excluded", "the capability rejected the problem"
    elif benchmark_outcome != "candidate_selected" and attainable == "unestablished":
        case_status, reason = "inconclusive", "no candidate met a threshold whose attainability rests only on an unverified citation"
    else:
        case_status, reason = "measured", None
    if best_generated is None:
        optimality = "no_correct_generated_candidate"
    elif best_generated == floor:
        optimality = "matches_lower_bound"
    else:
        optimality = "above_lower_bound"
    selected = record["selection"]["candidate_id"]
    chosen = next((item for item in candidates if item["candidate_id"] == selected), None)
    return {
        "problem_id": problem.problem_id,
        "family": problem.family,
        "difficulty": problem.difficulty,
        "task": problem.task,
        "outcome": benchmark_outcome,
        "engine_outcome": record["outcome"],
        "stop_reason": record["stop_reason"],
        "problem_issues": list(record["problem_issues"]),
        "case_status": case_status,
        "case_reason": reason,
        "threshold_attainability": attainable,
        "selected": {"candidate_id": chosen["candidate_id"], "origin": chosen["origin"], "strategy": chosen["strategy"], primary: chosen["measures"].get(primary)} if chosen else None,
        "tied": list(record["selection"]["tied"]),
        "not_eligible": dict(record["selection"]["not_eligible"]),
        "generation": {
            "accepted": generation["accepted"],
            "rejected": generation["rejected"],
            "proposals": [
                {key: item.get(key) for key in ("strategy", "kind", "derived_from", "status", "reason", "duplicate_of")} for item in generation["proposals"]
            ],
            "model_used": generation["model_used"],
        },
        "candidates": candidates,
        "baseline_comparisons": [
            {key: item[key] for key in ("candidate_id", "baseline_id", "candidate_value", "baseline_value", "outcome")}
            for item in record["comparisons"]
            if item["measure"] == primary
        ],
        "best_generated_worst_case": best_generated,
        "best_baseline_worst_case": best_baseline,
        "derived_lower_bound": floor,
        "optimality": optimality,
        "cited_reference": {
            "value": cited.value,
            "status": cited.status,
            "difference_of_best_generated": (best_generated - cited.value) if best_generated is not None and cited.value is not None else None,
            "scored": False,
        }
        if cited
        else None,
        "budget_used": record["budget_used"],
        "notes": list(record["notes"]),
        "record_fingerprint": record["record_fingerprint"],
    }


def run_problem(problem: Problem, protocol: dict[str, Any], seeding: ComparisonSeeding | None = None) -> dict[str, Any]:
    seeding = seeding or ComparisonSeeding()
    inputs = _inputs(problem)
    result = seeding.seed(inputs)
    if not result.supported:
        return {"problem_id": problem.problem_id, "family": problem.family, "difficulty": problem.difficulty, "task": problem.task,
                "outcome": None, "case_status": "excluded", "reason": result.reason, "needs": list(result.needs)}
    capability = ComparisonProgramCapability()
    config = MethodStageConfig(capability=capability, seeding=seeding, budget=MethodBudget(**protocol["method_budget"]))
    spec = build_problem(inputs, result.framing, config)
    if list(spec.required_evidence) != list(protocol["required_evidence"]) or spec.resolution != protocol["resolution"]:
        raise ProtocolDrift(f"{problem.problem_id}: the capability's evidence kinds or resolution differ from the frozen protocol")
    declared = inputs.preferences
    if [c.model_dump(mode="json") for c in spec.success_criteria] != declared["success_criteria"] or len(spec.baselines) != len(problem.baselines):
        raise ProtocolDrift(f"{problem.problem_id}: the declared criteria or baselines were not applied")
    record = develop_methods(spec, result.seeds, capability)
    return _summarise(problem, record, result.generation or {})


def run_baseline(problem_set: ProblemSet, seeding: ComparisonSeeding | None = None) -> dict[str, Any]:
    """The reproducible baseline record and, separately, wall-clock seconds per problem.

    ``problem_set`` must come from ``load_problem_set``, which has checked it against its frozen fingerprint.
    """
    results: list[dict[str, Any]] = []
    seconds: dict[str, float] = {}
    for problem in problem_set.problems:
        start = time.perf_counter()
        results.append(run_problem(problem, problem_set.evaluation_protocol, seeding))
        seconds[problem.problem_id] = round(time.perf_counter() - start, 3)
    generator = seeding.generator if seeding else ComparisonSeeding().generator
    body = {
        "kind": RESULT_KIND,
        "dataset": {
            "dataset_id": problem_set.dataset_id,
            "dataset_version": problem_set.dataset_version,
            "fingerprint": FROZEN[problem_set.dataset_version]["fingerprint"],
        },
        "generator": {"name": generator.name, "version": generator.version, "strategies": [strategy.__name__ for strategy in generator.strategies], "model_used": False},
        "capability_version": CAPABILITY_VERSION,
        "code_fingerprints": code_fingerprints(),
        "protocol": problem_set.evaluation_protocol,
        "results": results,
        "summary": summarise(results),
        "common_mode_dependencies": COMMON_MODE,
    }
    body["result_fingerprint"] = canonical_fingerprint({key: body[key] for key in ("dataset", "generator", "capability_version", "code_fingerprints", "results")})
    return {"baseline": body, "timing": {"unit": "seconds", "note": "One run on the development machine; not reproducible and not a speed benchmark.", "per_problem": seconds, "total": round(sum(seconds.values()), 3)}}


def summarise(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_family: dict[str, dict[str, int]] = {}
    for item in results:
        counts = by_family.setdefault(item["family"], {})
        counts[item["outcome"] or "excluded"] = counts.get(item["outcome"] or "excluded", 0) + 1
    return {
        "problems": len(results),
        "outcomes": dict(sorted(Counter(item["outcome"] or "excluded" for item in results).items())),
        "case_status": dict(sorted(Counter(item["case_status"] for item in results).items())),
        "optimality": dict(sorted(Counter(item.get("optimality", "excluded") for item in results).items())),
        "generated_selected": sum(1 for item in results if (item.get("selected") or {}).get("origin") in ("generated_seed", "revision")),
        "by_family": {family: dict(sorted(counts.items())) for family, counts in sorted(by_family.items())},
    }
