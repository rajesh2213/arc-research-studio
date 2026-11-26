"""Domain capability: comparison programs for small algorithm-design problems (, C6 capability). Candidates are programs in the restricted representation of ``science.comparison_programs``; known baselines may
also be the registered sorting implementations, named by ``{"registered": name}``. Each candidate is evaluated by
three separate paths: * ``exhaustive``: ARC's interpreter runs it on every admissible order type of the task's size, ties included, and every output is compared with Python's ``sorted`` of the input (software evidence);
* ``entailment``: a symbolic walk of every feasible comparison path checks that the path's facts entail the goal, without the interpreter or the reference sort (mathematical evidence; a proof for this size only);
* ``count_audit``: the worst-case comparison counts from the two paths must agree, and a correct candidate may not beat the information-theoretic lower bound or a published optimum (simulated performance evidence). Correctness is decided only by the checks; comparison counts enter only as measures, after correctness. Counts are
exact because every input type is enumerated, so measurement is deterministic. Nothing runs outside these walks."""

from __future__ import annotations

from typing import Any

from agents.decision_record import ArtifactRef, CheckerIdentity, CheckResult, CheckScope, Dependency, EvidenceItem
from agents.method_development import CandidateEvaluation, DiagnosisFinding, Observations, ProblemSpecification, Revision
from science.comparison_programs import (
    MAX_NODES,
    AlgorithmTask,
    behaviour_key,
    goal_met,
    known_optimum,
    lower_bound,
    node_count,
    parse_task,
    program_issues,
    prove,
    run,
    simplify,
    static_comparisons,
    straight_line,
    task_inputs,
)
from science.heap_sort_comparisons import heap_comparison_bounds, heap_sort_counts
from science.independent_validation import canonical_fingerprint
from science.sorting_comparisons import comparison_bounds, insertion_sort_counts, merge_sort_counts

DOMAIN = "computer_science"
REPRESENTATION = "comparison_program"
VERSION = "d3.0"
MEASURES = ("worst_case_comparisons", "mean_comparisons", "program_size")
EVIDENCE = ("software", "mathematical", "simulated_performance")
TASK_FIELDS = ("family", "size", "rank", "split", "max_comparisons", "max_nodes")
_EXHAUSTIVE = "exhaustive_execution"
_ENTAILMENT = "order_entailment"
_COUNT = "count_audit"
_REPRESENTATION = Dependency(kind="specification", identity="comparison program representation")
_INTERPRETER = Dependency(kind="implementation", identity="comparison_programs.run")
_PROVER = Dependency(kind="implementation", identity="comparison_programs.prove")


def _sorted_values(name: str, values: list[int]) -> tuple[list[int], int]:
    if name == "insertion_sort":
        output, comparisons, _ = insertion_sort_counts(values)
    elif name == "merge_sort":
        output, comparisons = merge_sort_counts(values)
    else:
        output, build, extraction = heap_sort_counts(values)
        comparisons = build + extraction
    return output, comparisons


def _registered_maximum(name: str, size: int) -> int:
    if name == "heap_sort":
        return heap_comparison_bounds(size)["maximum"]
    return comparison_bounds(size)[f"{name}_comparisons"]["maximum"]


REGISTERED = ("insertion_sort", "merge_sort", "heap_sort")


def task_of(problem: ProblemSpecification) -> AlgorithmTask:
    return AlgorithmTask.model_validate({key: problem.domain_inputs.get(key) for key in TASK_FIELDS})


class ComparisonProgramCapability:
    """Candidate comparison programs, checked by execution, by entailment and by a count audit."""

    domain = DOMAIN
    representation = REPRESENTATION
    version = VERSION


    def problem_issues(self, problem: ProblemSpecification) -> list[str]:
        extra = sorted(set(problem.domain_inputs) - set(TASK_FIELDS))
        if extra:
            return [f"Domain inputs not understood: {', '.join(extra)}."]
        _, errors = parse_task({key: value for key, value in problem.domain_inputs.items() if value is not None})
        issues = [f"Task {item['field']}: {item['message']}." for item in errors]
        named = {item.measure for item in problem.success_criteria} | {problem.primary.measure} | {item.measure for item in problem.tie_breaks}
        unknown = sorted(named - set(MEASURES))
        if unknown:
            issues.append(f"This capability reports no measure named {', '.join(unknown)}.")
        foreign = sorted(set(problem.required_evidence) - set(EVIDENCE))
        if foreign:
            issues.append(f"This capability produces no {', '.join(foreign)} evidence.")
        return issues

    def observations(self, problem: ProblemSpecification) -> Observations:
        task = task_of(problem)
        inputs, distinct = task_inputs(task)
        return Observations(
            reference=f"order_types:{task.family}:n{task.size}",
            fingerprint=canonical_fingerprint({"task": task.model_dump(mode="json"), "inputs": inputs}),
            summary={
                "family": task.family,
                "size": task.size,
                "order_types": len(inputs),
                "distinct_key_inputs": len(distinct),
                "ties_included": True,
                "source": "complete enumeration; no sampled or external data",
            },
            data=(inputs, distinct),
        )


    def validate(self, problem: ProblemSpecification, payload: dict[str, Any]) -> list[str]:
        task = task_of(problem)
        if isinstance(payload, dict) and set(payload) == {"registered"}:
            if payload["registered"] not in REGISTERED:
                return [f"Registered implementations are {', '.join(REGISTERED)}."]
            if payload not in [seed.payload for seed in problem.baselines]:
                return ["A registered implementation is a known baseline; it can only be declared as one."]
            return []
        if not isinstance(payload, dict) or set(payload) != {"program"}:
            return ["A candidate needs exactly a 'program' in the comparison-program representation."]
        issues = program_issues(payload["program"], task.size, max_nodes=MAX_NODES)
        if issues:
            return issues
        program = payload["program"]
        if node_count(program) > task.nodes_budget:
            return [f"The program has {node_count(program)} nodes; the budget is {task.nodes_budget}."]
        if static_comparisons(program) > task.comparisons_budget:
            return [f"The program can make {static_comparisons(program)} comparisons; the budget is {task.comparisons_budget}."]
        return []

    def canonical_key(self, problem: ProblemSpecification, payload: dict[str, Any]) -> str:
        if "registered" in payload:
            return f"registered:{payload['registered']}"
        return behaviour_key(payload["program"], task_of(problem))


    def evaluate(self, problem: ProblemSpecification, candidate_id: str, payload: dict[str, Any], observations: Observations) -> CandidateEvaluation:
        task = task_of(problem)
        if "registered" in payload:
            return self._evaluate_registered(task, candidate_id, payload["registered"], observations)
        program = payload["program"]
        inputs, distinct = observations.data
        provenance = [ArtifactRef(kind="observations", reference=observations.reference, fingerprint=observations.fingerprint)]
        counts: dict[tuple[int, ...], int] = {}
        failures: list[dict[str, Any]] = []
        for values in inputs:
            arrangement, comparisons = run(program, values)
            counts[values] = comparisons
            output = [values[k] for k in arrangement]
            if not goal_met(task, values, output):
                failures.append({"input": list(values), "output": output, "expected": sorted(values)})
        worst = max(counts.values())
        measures = {
            "worst_case_comparisons": float(worst),
            "mean_comparisons": sum(counts[values] for values in distinct) / len(distinct),
            "program_size": float(node_count(program)),
        }
        proof = prove(program, task)
        static = static_comparisons(program)
        exhaustive = self._exhaustive_check(task, candidate_id, inputs, failures, provenance)
        entailment = self._entailment_check(task, candidate_id, proof, provenance)
        audit = self._count_audit(task, candidate_id, worst, proof["worst_case"], static, not failures, provenance)
        witnesses = [{"input": item["input"], "output": item["output"], "found_by": _EXHAUSTIVE} for item in failures[:5]]
        witnesses += [{"input": item["input"], "output": item["output"], "path": item["path"], "found_by": _ENTAILMENT} for item in proof["witnesses"]]
        return CandidateEvaluation(
            measures=measures,
            checks=[exhaustive, entailment, audit],
            artifacts={
                "kind": "program",
                "static_comparisons": static,
                "straight_line": straight_line(program),
                "failing_inputs": len(failures),
                "counterexamples": witnesses,
                "proof": {key: proof[key] for key in ("proven", "feasible_paths", "worst_case", "unproven_paths", "witness_count")},
                "comparison_outcomes": proof["outcomes"],
                "lower_bound": lower_bound(task),
                "known_optimum": known_optimum(task),
            },
            failures=[*exhaustive.counterexamples, *entailment.counterexamples],
        )

    def _exhaustive_check(
        self, task: AlgorithmTask, candidate_id: str, inputs: list[tuple[int, ...]], failures: list[dict[str, Any]], provenance: list[ArtifactRef]
    ) -> CheckResult:
        passed = not failures
        return CheckResult(
            check_id=f"exhaustive:{candidate_id}",
            purpose=f"Run the candidate on every admissible input and check that it does what the task requires: {task.describe()}.",
            subject_id=candidate_id,
            status="passed" if passed else "failed",
            category="mechanical",
            evidence_kind="software",
            scope=CheckScope(
                description=f"All {len(inputs)} admissible order types of {task.size} keys, ties included; a comparison program's behaviour depends only on the order type, so this covers every input of this size and no other size.",
                covers_subject=True,
            ),
            findings=[f"{len(inputs) - len(failures)} of {len(inputs)} order types give the required output."],
            evidence=[
                EvidenceItem(
                    reference=f"order_types:{task.family}:n{task.size}",
                    role="supports" if passed else "contradicts",
                    detail=f"{len(inputs)} inputs, reference Python sorted()",
                    source="complete enumeration",
                )
            ],
            counterexamples=[f"input {item['input']}: output {item['output']}, sorted {item['expected']}" for item in failures[:3]],
            provenance=provenance,
            limitations=["Covers inputs of exactly this size; nothing is claimed for larger inputs."],
            checker=CheckerIdentity(implementation="comparison_programs.run with Python sorted() reference", version=VERSION),
            reviewer_id=_EXHAUSTIVE,
        )

    def _entailment_check(self, task: AlgorithmTask, candidate_id: str, proof: dict[str, Any], provenance: list[ArtifactRef]) -> CheckResult:
        scope = CheckScope(
            description=f"Every feasible comparison path ({proof['feasible_paths']}) of the candidate on {task.size} keys, ties included; a proof for this size only.",
            covers_subject=True,
        )
        common = {
            "check_id": f"entailment:{candidate_id}",
            "purpose": "Check symbolically that every feasible path's comparison results entail the goal.",
            "subject_id": candidate_id,
            "category": "mechanical",
            "evidence_kind": "mathematical",
            "scope": scope,
            "provenance": provenance,
            "limitations": ["The proof covers inputs of exactly this size; it is not a proof for every size."],
            "checker": CheckerIdentity(implementation="comparison_programs.prove (transitive order facts per path)", version=VERSION),
            "reviewer_id": _ENTAILMENT,
        }
        if proof["proven"]:
            return CheckResult(
                **common,
                status="passed",
                findings=[f"All {proof['feasible_paths']} feasible paths entail the goal."],
                evidence=[EvidenceItem(reference=f"paths:{candidate_id}", role="supports", detail=f"{proof['feasible_paths']} feasible paths", source="order entailment")],
            )
        if proof["witnesses"]:
            return CheckResult(
                **common,
                status="failed",
                findings=[f"{proof['unproven_paths']} feasible paths do not entail the goal; {proof['witness_count']} have a witness input."],
                evidence=[EvidenceItem(reference=f"paths:{candidate_id}", role="contradicts", detail=f"{proof['unproven_paths']} paths", source="order entailment")],
                counterexamples=[f"input {item['input']} follows path {item['path']} to output {item['output']}" for item in proof["witnesses"][:3]],
            )
        return CheckResult(
            **common,
            status="inconclusive",
            findings=[f"{proof['unproven_paths']} paths were not shown to entail the goal, and no input on them misses it."],
            abstention_reasons=["insufficient_evidence"],
        )

    def _count_audit(
        self, task: AlgorithmTask, candidate_id: str, executed: int, proved: int, static: int, correct: bool, provenance: list[ArtifactRef]
    ) -> CheckResult:
        bound, optimum = lower_bound(task), known_optimum(task)
        problems = []
        if executed != proved:
            problems.append(f"Execution measured {executed} worst-case comparisons but the path analysis found {proved}.")
        if executed > static:
            problems.append(f"Execution measured {executed} comparisons, above the syntactic maximum {static}.")
        findings = [f"Worst case {executed} comparisons by execution and {proved} by path analysis; syntactic maximum {static}."]
        if correct:
            if executed < bound:
                problems.append(f"A correct candidate cannot use fewer than {bound} comparisons (information-theoretic bound).")
            if optimum and executed < optimum["value"]:
                problems.append(f"A correct candidate cannot beat the published optimum {optimum['value']} ({optimum['source']}).")
            findings.append(f"Information-theoretic lower bound {bound}.")
            if optimum:
                relation = "meets" if executed == optimum["value"] else f"is {executed - optimum['value']} above"
                findings.append(f"It {relation} the published optimum {optimum['value']} ({optimum['source']}).")
            else:
                findings.append("No published optimum is recorded for this task.")
        else:
            findings.append("The candidate is incorrect, so the lower bounds do not apply to it.")
        common = {
            "check_id": f"count:{candidate_id}",
            "purpose": "Audit the worst-case comparison count: two derivations must agree and respect proven bounds.",
            "subject_id": candidate_id,
            "category": "mechanical",
            "evidence_kind": "simulated_performance",
            "scope": CheckScope(description=f"Worst-case comparisons over every input of {task.size} keys.", covers_subject=True),
            "provenance": provenance,
            "checker": CheckerIdentity(implementation="count agreement and published bounds", version=VERSION),
            "reviewer_id": _COUNT,
        }
        if problems:
            return CheckResult(**common, status="blocked", findings=[*findings, *problems], abstention_reasons=["audit_rejected"])
        return CheckResult(
            **common,
            status="passed",
            findings=findings,
            evidence=[EvidenceItem(reference=f"count:{candidate_id}", role="supports", detail=f"{executed} comparisons", source="count audit")],
        )

    def _evaluate_registered(self, task: AlgorithmTask, candidate_id: str, name: str, observations: Observations) -> CandidateEvaluation:
        inputs, distinct = observations.data
        provenance = [ArtifactRef(kind="observations", reference=observations.reference, fingerprint=observations.fingerprint)]
        counts: dict[tuple[int, ...], int] = {}
        failures = []
        for values in inputs:
            output, comparisons = _sorted_values(name, list(values))
            counts[values] = comparisons
            if not goal_met(task, values, output):
                failures.append({"input": list(values), "output": output, "expected": sorted(values)})
        worst = max(counts.values())
        distinct_worst = max(counts[values] for values in distinct)
        exhaustive = self._exhaustive_check(task, candidate_id, inputs, failures, provenance)
        maximum = _registered_maximum(name, task.size)
        agrees = distinct_worst == maximum if task.family == "sort" else distinct_worst <= maximum
        relation = "equals" if task.family == "sort" else "is within"
        audit_common = {
            "check_id": f"count:{candidate_id}",
            "purpose": "Audit the registered implementation's measured comparison count against its registered derivation.",
            "subject_id": candidate_id,
            "category": "mechanical",
            "evidence_kind": "simulated_performance",
            "scope": CheckScope(description=f"Worst-case comparisons over every input of {task.size} keys.", covers_subject=True),
            "provenance": provenance,
            "findings": [f"Measured worst case on distinct keys {distinct_worst}; registered maximum {maximum}; with ties {worst}."],
            "checker": CheckerIdentity(implementation="registered comparison bounds", version=VERSION),
            "reviewer_id": _COUNT,
        }
        if agrees:
            audit = CheckResult(
                **audit_common,
                status="passed",
                evidence=[EvidenceItem(reference=f"registered:{name}", role="supports", detail=f"measured {relation} the registered maximum", source="registered derivation")],
            )
        else:
            audit = CheckResult(**audit_common, status="blocked", abstention_reasons=["audit_rejected"])
        return CandidateEvaluation(
            measures={"worst_case_comparisons": float(worst), "mean_comparisons": sum(counts[values] for values in distinct) / len(distinct)},
            checks=[exhaustive, audit],
            artifacts={"kind": "registered", "implementation": name, "registered_maximum": maximum, "failing_inputs": len(failures)},
            failures=exhaustive.counterexamples,
        )


    def diagnose(
        self,
        problem: ProblemSpecification,
        payload: dict[str, Any],
        evaluation: CandidateEvaluation,
        observations: Observations,
        shortfalls: list[str],
    ) -> DiagnosisFinding:
        """Repair a straight-line program from a counterexample, or remove comparisons whose result never varies."""
        task = task_of(problem)
        program = payload["program"]
        witnesses = evaluation.artifacts.get("counterexamples") or []
        if witnesses:
            return self._repair(task, program, witnesses[0])
        simpler = simplify(program, evaluation.artifacts["comparison_outcomes"], task.size)
        saved = static_comparisons(program) - static_comparisons(simpler)
        if saved > 0:
            return DiagnosisFinding(
                weakness=f"The candidate is correct but falls short on: {' '.join(shortfalls)}",
                evidence=[f"{saved} comparisons give the same result on every feasible path through them."],
                revisions=[
                    Revision(
                        payload={"program": simpler},
                        rationale="Remove comparisons whose result never varies; the program behaves identically on every input with fewer comparisons.",
                    )
                ],
            )
        return DiagnosisFinding(
            weakness=f"The candidate is correct but falls short on: {' '.join(shortfalls)} No comparison is redundant, so the permitted rewrites cannot reduce its count.",
            evidence=[f"Every comparison takes both results on some feasible path ({evaluation.artifacts['proof']['feasible_paths']} paths)."],
        )

    def _repair(self, task: AlgorithmTask, program: dict[str, Any], witness: dict[str, Any]) -> DiagnosisFinding:
        values = witness["input"]
        evidence = [f"Counterexample found by {witness['found_by']}: input {values}, output {witness['output']}."]
        if not straight_line(program):
            return DiagnosisFinding(
                weakness="The candidate is incorrect, and the representation offers no justified local repair for a branching program.",
                evidence=evidence,
            )
        arrangement, _ = run(program, values)
        output = [values[k] for k in arrangement]
        step = _repair_step(task, output)
        if step is None:
            return DiagnosisFinding(weakness="The candidate is incorrect, and no single compare-exchange corrects this counterexample.", evidence=evidence)
        i, j = step
        repaired = {"op": "seq", "steps": [*(program["steps"] if program["op"] == "seq" else [program]), {"op": "cmp_swap", "i": i, "j": j}]}
        return DiagnosisFinding(
            weakness="The candidate is incorrect on at least one input.",
            evidence=[*evidence, f"Positions {i} and {j} hold keys {output[i]} and {output[j]} in the wrong order for the goal."],
            revisions=[Revision(payload={"program": repaired}, rationale=f"Append a compare-exchange of positions {i} and {j}, which corrects this counterexample.")],
        )


    def generator_dependencies(self) -> list[Dependency]:
        return [
            Dependency(kind="implementation", identity="comparison_generator strategies"),
            Dependency(kind="implementation", identity="comparison_programs behaviour tracer"),
            _REPRESENTATION,
        ]

    def reviewers(self) -> list[dict[str, Any]]:
        return [
            {
                "reviewer_id": _EXHAUSTIVE,
                "role": "mechanical_verifier",
                "method": "mechanical",
                "implementation": "comparison_programs.run with Python sorted() reference",
                "outcome": "Runs the candidate on every admissible order type and compares each output with the sorted input.",
                "dependencies": [_INTERPRETER, Dependency(kind="implementation", identity="Python sorted"), _REPRESENTATION],
            },
            {
                "reviewer_id": _ENTAILMENT,
                "role": "validation",
                "method": "mechanical",
                "implementation": "comparison_programs.prove (transitive order facts per path)",
                "outcome": "Proves, path by path, that the comparison results entail the goal, or finds a witness input.",
                "dependencies": [_PROVER, _REPRESENTATION],
            },
            {
                "reviewer_id": _COUNT,
                "role": "validation",
                "method": "mechanical",
                "implementation": "count agreement and published bounds",
                "outcome": "Checks that two derivations of the worst-case count agree and respect proven lower bounds.",
                "dependencies": [_INTERPRETER, _PROVER, _REPRESENTATION, Dependency(kind="specification", identity="published comparison optima")],
            },
        ]

    def limitations(self, problem: ProblemSpecification) -> list[str]:
        task = task_of(problem)
        return [
            f"Every result concerns inputs of exactly {task.size} keys; exhaustive checks and proofs for one size say nothing about other sizes.",
            "The cost model counts key comparisons only; moves, memory and wall-clock time are not measured.",
            "Candidates are comparison programs without loops; procedures for arbitrary input sizes cannot be expressed or found here.",
            "Generated candidates come from scripted strategies (search over consistent orderings with fixed splitting rules, a textbook network and its pruning); they are not model proposals, and matching a published optimum is a rediscovery, not a discovery.",
            "Every check shares the representation's specification with the generator, so no check is fully independent; the entailment proof and the execution use different implementations and evidence views.",
            "Published optima are transcribed from the literature and have not been reviewed by a person here.",
            "Registered baselines are checked by execution and their registered derivations only; no entailment proof applies to them, so their decisions stay unvalidated.",
        ]


def _repair_step(task: AlgorithmTask, output: list[int]) -> tuple[int, int] | None:
    """A compare-exchange that moves this output toward the goal, from the counterexample alone."""
    n = task.size
    reference = sorted(output)
    if task.family in ("sort", "merge"):
        return next(((p, p + 1) for p in range(n - 1) if output[p] > output[p + 1]), None)
    if task.family == "min_max":
        if output[0] != reference[0]:
            return 0, output.index(reference[0])
        if output[-1] != reference[-1]:
            return len(output) - 1 - output[::-1].index(reference[-1]), n - 1
        return None
    k = task.rank
    if output[k] > reference[k]:
        return next(((k, x) for x in range(k + 1, n) if output[x] < output[k]), None)
    return next(((x, k) for x in range(k) if output[x] > output[k]), None)
