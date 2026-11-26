"""Connect one proposed hypothesis to a registered computation operation.

``run_physics_stage`` checks a computation plan against the hypothesis and the
approved template, generates the specification and records a pending approval,
runs the registered operation on the planned inputs, audits that record against
the independent hand reference, and runs the bounded baseline evaluation.
``build_physics_report`` collects evidence, methods, results, limitations, and
unresolved questions.

Only operations whose contract domain is in ``domains`` are selectable; the
default is physics. A matched audit shows the operation computed its own model
correctly. It is not a measurement, and nothing here establishes a hypothesis or
spends the experiment-execution budget.
"""

from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from typing import Any

from pydantic import ValidationError

from agents.evidence_recovery import recovery_findings, recovery_summary
from agents.research_schemas import Hypothesis
from science import independent_validation
from science.claim_checker import check_claim
from science.experiment_specification import request_specification_approval
from science.experiment_templates import TEMPLATES
from science.heap_sort_comparisons import (
    HEAP_BOUND_VERSION,
    HEAP_KEY_BOUND_VERSION,
    heap_bound_witness,
    heap_comparison_bounds,
    heap_forced_steps,
    heap_forced_windows,
    heap_key_bounds,
    heap_run_charges,
    heap_shape_bounds,
    heap_sort_counts,
)
from science.independent_validation import canonical_fingerprint
from science.operation_contract import CONTRACTS_BY_OPERATION, OPERATION_CONTRACTS
from science.registry import (
    ComputationUnauthorized,
    bind_registered_computation,
    reset_registered_computation,
    run_registered_computation,
)
from science.sorting_comparisons import (
    EXTREMAL_WITNESSES,
    comparison_bounds,
    duplicate_key_bounds,
    extremal_input,
    family_input,
    insertion_sort_counts,
    key_counts,
    merge_interleaved_input,
    merge_sort_counts,
)

PHYSICS_STAGE_VERSION = 1
REPORT_SCHEMA_VERSION = 1
_SINGLE_HYPOTHESIS = "hypothesis-001"
TEMPLATE_BY_OPERATION = {template["operation"]: template for template in TEMPLATES.values()}
PHYSICS_DOMAINS = frozenset({"physics"})
ALGORITHM_DOMAINS = frozenset({"computer_science"})


def catalogs_for_domains(domains: frozenset[str] | set[str]) -> dict[str, Any]:
    """Operation catalogs for the shared graph. Domain names stay outside the graph module."""
    catalogs: dict[str, Any] = {}
    if set(domains) & PHYSICS_DOMAINS:
        catalogs["physics_operations"] = physics_catalog()
    if set(domains) & ALGORITHM_DOMAINS:
        catalogs["algorithm_operations"] = algorithm_catalog()
    return catalogs


def graph_computation_kwargs(*, physics: bool = False, algorithm: bool = False) -> dict[str, Any]:
    """Kwargs for ``build_research_graph`` from the former physics/algorithm flags."""
    domains: set[str] = set()
    if physics:
        domains |= set(PHYSICS_DOMAINS)
    if algorithm:
        domains |= set(ALGORITHM_DOMAINS)
    frozen = frozenset(domains)
    return {"computation_domains": frozen, "operation_catalogs": catalogs_for_domains(frozen)}
_REFUSALS = {
    "unknown_operation": "The hypothesis does not name a registered operation enabled for this run.",
    "invalid_hypothesis": "The hypothesis record cannot be read as a proposal.",
    "mismatched_hypothesis": "The computation plan names a different operation than the hypothesis.",
}
_EMPIRICAL = {
    "physics": (
        "No measurement or observational data was compared. "
        "The results are calculations within the operation's model."
    ),
    "computer_science": (
        "No benchmark, runtime measurement, or dataset was used. "
        "The results are exact counts for the stated implementations on the stated input family."
    ),
    "research": "No measurement, benchmark, or dataset was used, and no registered operation ran.",
}
_AUDIT = {"physics": "independent closed-form audit", "computer_science": "independent recount audit"}
_UNTESTED = {
    "physics": "Whether the model's predictions hold for physical measurements has not been tested.",
    "computer_science": (
        "Whether these counts predict runtime on real hardware, or hold for other inputs or implementations, "
        "has not been tested."
    ),
    "research": "Whether the hypothesis holds has not been tested by any computation or measurement.",
}
_REPORT_KIND = {
    "physics": "physics_research_report",
    "computer_science": "algorithm_research_report",
    "research": "research_report",
}
_SENSITIVITY = {
    "physics": "One-at-a-time finite differences describe this model, not a measured system.",
    "computer_science": (
        "Finite differences describe the evaluated points only. They are not a growth-rate or asymptotic claim."
    ),
}
_BOUND_DERIVATIONS = {
    "insertion_sort_comparisons": (
        "The element at position i with d larger predecessors makes d+1 comparisons if d < i and i if d = i, "
        "so between 1 and i. The sorted input makes 1 per element (n-1) and the reversed input makes i (n(n-1)/2)."
    ),
    "merge_sort_comparisons": (
        "A merge of sorted distinct lists of sizes p <= q makes p+q-t comparisons, where t >= 1 counts the elements "
        "of the list holding the largest value that exceed the other list's largest value; so between p and p+q-1. "
        "Summed over the fixed split tree: L(n) = L(n//2) + L(n-n//2) + n//2 and U(n) = U(n//2) + U(n-n//2) + n-1, "
        "with L(1) = U(1) = 0. A merge depends only on which values reach each half and a half's cost only on its "
        "own order, so all merges can be extremal together. The sorted input gives t = q at every merge (L(n)). "
        "The interleaved input, which sends each node's odd ranks left and even ranks right, puts the two largest "
        "values of every node in different halves, so t = 1 at every merge (U(n))."
    ),
}
_ATTAINMENT_STATUS = (
    "Each bound is attained at this n by the named witness, recounted by the independent audit. The derivation "
    "extends attainment to every n in 1..512 but has not been reviewed by a person; exhaustive enumeration is a "
    "finite check for n <= 8 only."
)
_HEAP_DERIVATION = (
    "Shape bounds: a sift-down at a node with k children makes k comparisons there and then stops or continues at "
    "one child, so it costs at least k and at most its costliest downward path; summed over the build (nodes "
    "n//2-1..0, size n) and the extraction (the root, sizes n-1..1). Minimum: for an extraction heap of e >= 3 "
    "elements the key moved to the root came from position e, whose parent is not the root and holds a larger key, "
    "so the sift-down moves to child c in {1, 2} and pays children(c, e) >= children(2, e) more. Maximum: undoing "
    "each build sift-down along a costliest path turns any heap into an input with the largest build cost. After "
    "one extraction step a heap of n elements is one of n-1 with the same remaining per-size targets, so the least "
    "extraction gap to the per-step targets never decreases with n; a complete reverse search over all heaps finds "
    "it is 2 above the minima at n = 16 and 1 below the maxima at n = 13, and those gaps are applied for all larger n."
)
_HEAP_ATTAINMENT = (
    "Each listed witness is an input of 0..n-1 that the independent audit recounts. The minimum is attained for "
    "n <= 16 and the maximum for n <= 24 by such witnesses; beyond those limits attainment is not established here. "
    "The derivation and the reverse search are the coding assistant's and have not been reviewed by a person."
)
_HEAP_SCOPE = "Every input of n distinct values, for this heap sort, at this n only."
_DUPLICATE_WITNESSES = {
    "insertion_sort_comparisons": {"minimum": "sorted", "maximum": "non_increasing"},
    "merge_sort_comparisons": {"minimum": "sorted", "maximum": "merge_interleaved"},
    "heap_sort_comparisons": {"minimum": "non_increasing", "maximum": None},
}
_DUPLICATE_DERIVATIONS = {
    "insertion_sort_comparisons": (
        "The element at position i with d strictly larger predecessors makes d+1 comparisons if d < i and i if d = i; "
        "equal keys stop it. With e >= 1 equal predecessors d <= i-e < i, so it makes at most i-e+1, and the first "
        "copy of a key at most i. Summed: between n-1 and n(n-1)/2 - sum over keys of C(c-1, 2). The sorted "
        "arrangement makes 1 per element; the non-increasing arrangement makes the maximum."
    ),
    "merge_sort_comparisons": (
        "A merge of sorted lists of sizes p <= q stops when one list is exhausted, after at least p and at most p+q-1 "
        "comparisons whatever the keys, so L(n) and U(n) still bound it. The sorted arrangement reaches L(n) because "
        "ties take the left head. Equal keys can make U(n) unreachable (all-equal keys give L(n) only), so U(n) is a "
        "valid upper bound whose attainment for this multiset is not established unless a listed witness recounts to it."
    ),
    "heap_sort_comparisons": (
        "A sift-down at a node with k children makes k comparisons there whatever the keys, and at most its costliest "
        "downward path (the shape bounds). Before the extraction step with end = e the heap holds the e+1 smallest "
        "keys; the key x moved from position e is sifted over the e smallest. Its ancestors other than the root, "
        "depth(e) - 1 of them, stay and are each >= x, so x can be a maximum only if that maximum occurs at least "
        "depth(e) times among the e smallest keys. At every listed forced step it occurs fewer times, so the root's "
        "larger child strictly exceeds x and the sift pays children(c, e) >= children(2, e) more at child c. "
        "More generally, take a run of steps e, ..., low whose maxima s_{e-1}, ..., s_{low-1} are one key: free "
        "steps leave positions 1..e-1 unchanged apart from removing the last, so if every step in the run were free "
        "all their paths would hold that key before step e. Fewer copies below the root than path positions means "
        "some step in the run descends. A descent moves to child 2 only if a[2] > a[1], which puts node 1's subtree "
        "below the maximum s_{w-1}, so every copy of it must fit in node 2's subtree; when s_{w-1} has more copies "
        "among s_0..s_{w-1} than that subtree has nodes, the descent must move to child 1 (the window's left_steps). "
        "The run's first descending step w is the one charged: the higher steps of the run are then free and leave "
        "their path positions below w holding the top key, so if a higher step lies in node 1's subtree, a[1] is the "
        "largest non-root key, a[2] > a[1] fails, and the descent moves to child 1 (the window's held_left_steps). "
        "The run is charged the least of children(1, w) at left or held-left steps and children(2, w) at the others; a single "
        "forced step is a run of one; the largest total over disjoint forced windows is the d2.11 bound. "
        "The d2.12 run charges track, through each whole run with one top key, how many copies of it lie in node 1's "
        "subtree and how many in node 2's. A free step or a move to child 1 leaves node 2's subtree unchanged apart "
        "from removing the last position, and a move to child 2 leaves node 1's; a block of free steps needs every "
        "path position of the block to hold the key at its top; a move to child 1 needs a copy at node 1 and a move to "
        "child 2 needs none in node 1's subtree. Copies sit on a set closed under parents, so below the child the "
        "sift keeps moving while its subtree holds two or more of them. The run charge is the least extra cost over "
        "every sequence of moves consistent with these counts; any heap follows one, and each step is counted once. Every window lies in one run, so the run charges are never below the windows. "
        "Minimum: shape minimum plus the run charges. Maximum: shape maximum. Distinct keys allow only runs of one, "
        "the d2.6 forced term; the d2.6 searched gap assumes distinct keys and is not applied."
    ),
}
_TIE_RULES = {
    "insertion_sort_comparisons": "a[j] > key; an equal key stops the scan",
    "merge_sort_comparisons": "left <= right; an equal head is taken from the left half",
    "heap_sort_comparisons": "a[2i+2] > a[2i+1] and a[child] > a[i]; a tie keeps the left child and stops at the parent",
}
_DUPLICATE_SCOPE = (
    "Every arrangement of this multiset of keys, for this implementation, at this n only. Distinct-key bounds are not "
    "applied. The derivations are the coding assistant's and have not been reviewed by a person; finite enumeration "
    "covers n <= 8 only and is not a proof for larger n."
)
_CROSS_STATEMENT = (
    "Exact key-comparison counts of fixed implementations on one identical input. They are not runtime and do not "
    "rank the algorithms on other inputs or sizes."
)
_DEFINITION_FIELDS = ("insertion_sort", "merge_sort", "heap_sort", "counted_comparisons")
_BOUND_SCOPE = "Every input of n distinct values, for these two implementations, at this n only."
_NO_EXTRAPOLATION = "No growth rate is inferred from evaluated points; each bound follows from its stated derivation."
_BASELINE = (
    "The baseline keeps the planned scenario and sets each evaluated parameter to its template reference value. "
    "It is a comparison configuration, not ground truth."
)


def physics_catalog(domains: frozenset[str] = PHYSICS_DOMAINS) -> list[dict[str, Any]]:
    """Registered operations in ``domains`` as the planning step sees them: inputs, limits, outputs, and assumptions."""
    rows = []
    for template in TEMPLATES.values():
        contract = CONTRACTS_BY_OPERATION[template["operation"]]
        if contract.domain not in domains:
            continue
        rows.append(
            {
                "operation": template["operation"],
                "template_id": template["template_id"],
                "parameters": [
                    {
                        "name": item["name"],
                        "unit": item["unit"],
                        "minimum": item["minimum"],
                        "maximum": item["maximum"],
                        "baseline": item["baseline"],
                        "integer": item["integer"],
                    }
                    for item in template["parameters"]
                ],
                "baseline_comparison_varies": sorted(contract.varied_parameters),
                "sweepable": sorted(contract.sweep_parameters),
                "outputs": list(template["dependent_outputs"]),
                "assumptions": list(template["assumptions"]),
                "constraints": list(template["cross_constraints"]),
            }
        )
    return rows


def algorithm_catalog() -> list[dict[str, Any]]:
    """Registered computer-science operations, in the same shape as ``physics_catalog``."""
    return physics_catalog(ALGORITHM_DOMAINS)


def physics_operation(state: dict[str, Any], domains: frozenset[str] = PHYSICS_DOMAINS) -> str | None:
    """The registered operation in ``domains`` that the first proposed hypothesis names, or none."""
    item = _hypothesis_item(state)
    record = item.get("record") if item is not None else None
    method = record.get("proposed_method") if isinstance(record, dict) else None
    return method if isinstance(method, str) and _enabled_template(method, domains) is not None else None


def run_physics_stage(
    state: dict[str, Any],
    plan: dict[str, Any] | None,
    *,
    evidence_ids: set[str] | None = None,
    domains: frozenset[str] = PHYSICS_DOMAINS,
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Return a ``physics`` summary plus any specification, computation, and evaluation results.

    ``plan`` is a validated ``PhysicsComputationPlan`` dump, or none when no
    registered operation applies. ``evidence_ids`` are ids the caller already
    verified against successful tool results; when given they replace
    ``state["evidence"]`` for the specification's reference checks, because
    graph state holds tool envelopes. Refusals are returned, not raised.

    When computer-science operations are enabled and the hypothesis carries a structured
    claim, the summary also holds its check and the check's finding. The check counts
    comparisons directly; it requests no specification, approval, or experiment.
    """
    stage = _run_stage(
        state,
        plan,
        evidence_ids=evidence_ids,
        domains=domains,
        authorizer=authorizer,
        journal=journal,
        explicit=explicit,
        run_id=run_id,
    )
    check = claim_check_section(state) if "computer_science" in domains else None
    if check is not None:
        record = check["record"]
        statement = (
            f"Structured claim ({record['version']}): {record['outcome']}, independent check {check['independent_check']}. "
            f"{record['statement']} " + " ".join(record["reasons"])
        )
        stage["physics"] = {
            **stage["physics"],
            "claim_check": check,
            "findings": [*stage["physics"].get("findings", []), {"kind": "claim_check", "statement": statement}],
        }
    return stage


def claim_check_section(state: dict[str, Any]) -> dict[str, Any] | None:
    """The check record of the hypothesis's structured claim plus its independent audit, or None without one."""
    item = _hypothesis_item(state)
    try:
        hypothesis = Hypothesis.model_validate(item.get("record") if item else None)
    except ValidationError:
        return None
    if hypothesis.claim is None:
        return None
    record = check_claim(hypothesis.claim)
    return {"record": record, "independent_check": independent_validation.audit_claim_check(record)["status"]}


def _run_stage(
    state: dict[str, Any],
    plan: dict[str, Any] | None,
    *,
    evidence_ids: set[str] | None,
    domains: frozenset[str],
    authorizer: Any = None,
    journal: Any = None,
    explicit: Any = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    if evidence_ids is not None:
        state = {**state, "evidence": [{"chunk_id": value} for value in sorted(evidence_ids)]}
    item = _hypothesis_item(state)
    try:
        hypothesis = Hypothesis.model_validate(item.get("record") if item else None)
    except ValidationError:
        return {"physics": _summary("rejected", errors=[_refusal("invalid_hypothesis")])}
    template = _enabled_template(hypothesis.proposed_method, domains)
    if template is None or plan is None:
        return {"physics": _summary("unsupported", errors=[_refusal("unknown_operation")])}
    if plan.get("operation") is None:
        reason = str(plan.get("unsupported_reason") or "").strip()
        return {
            "physics": _summary(
                "unsupported",
                template=template,
                errors=[{"code": "unsupported_question", "message": reason}],
            )
        }
    if plan["operation"] != template["operation"]:
        return {"physics": _summary("rejected", template=template, errors=[_refusal("mismatched_hypothesis")])}

    token = bind_registered_computation(
        authorizer,
        journal,
        explicit,
        question=state.get("question"),
        run_id=run_id,
        requester="physics_stage",
    )
    try:
        return _run_authorized_physics(state, template, hypothesis, plan, item)
    except ComputationUnauthorized as refused:
        return {
            "physics": _summary(
                "refused",
                template=template,
                errors=[{"code": refused.reason, "message": "Registered computation is not authorised"}],
            )
        }
    finally:
        reset_registered_computation(token)


def _run_authorized_physics(
    state: dict[str, Any],
    template: dict[str, Any],
    hypothesis: Any,
    plan: dict[str, Any],
    item: dict[str, Any] | None,
) -> dict[str, Any]:
    suffix = canonical_fingerprint(
        {"question": state.get("question"), "hypothesis": hypothesis.model_dump(), "plan": plan}
    )[:16]
    generated = run_registered_computation(
        "generate_experiment_specification",
        {
            "state": state,
            "request": {
                "specification_id": f"spec-{suffix}",
                "hypothesis_id": (item or {}).get("hypothesis_id") or _SINGLE_HYPOTHESIS,
                "template_id": template["template_id"],
                "template_version": template["template_version"],
                "planned_settings": [dict(setting) for setting in plan.get("planned_settings") or []],
                "trials": 1,
            },
        },
    )
    if generated.lifecycle != "validated" or generated.specification is None:
        return {
            "physics": _summary(
                "incomplete" if generated.lifecycle == "incomplete" else "rejected",
                template=template,
                errors=list(generated.errors),
                missing=list(generated.missing_information),
            )
        }
    waiting = request_specification_approval(generated.specification)
    spec = waiting.specification
    if waiting.lifecycle != "awaiting_approval" or spec is None or spec.reproducibility.fingerprint is None:
        return {"physics": _summary("rejected", template=template, errors=list(waiting.errors))}
    settings = {item.name: item.value for item in spec.planned_settings}
    contract = CONTRACTS_BY_OPERATION[template["operation"]]

    request: dict[str, Any] = {
        "request_id": f"sim-{suffix}",
        **{
            parameter["name"]: int(settings[parameter["name"]]) if parameter["integer"] else settings[parameter["name"]]
            for parameter in template["parameters"]
        },
    }
    if "absolute_tolerance" in contract.request_model.model_fields:
        request["absolute_tolerance"] = spec.absolute_tolerance
        request["relative_tolerance"] = spec.relative_tolerance
    computation = run_registered_computation(template["operation"], request).model_dump(mode="json")
    computation["operation"] = template["operation"]
    audit = getattr(independent_validation, contract.record_audit)(computation)
    cross, partners = (
        _cross_algorithm(template["operation"], request, computation, audit) if contract.domain == "computer_science" else (None, [])
    )

    sweeps = {key: plan.get(key) for key in ("sensitivity", "uncertainty")}
    evaluation_request = {
        "evaluation_id": f"eval-{suffix}",
        "specification_id": spec.specification_id,
        "specification_fingerprint": spec.reproducibility.fingerprint,
        "template_id": template["template_id"],
        "template_version": template["template_version"],
        "simulator_version": template["operation_version"],
        "metrics": sorted(contract.metrics),
        "baseline": [item.model_dump(mode="json") for item in spec.baseline],
        "candidate": [item.model_dump(mode="json") for item in spec.planned_settings],
        "absolute_tolerance": spec.absolute_tolerance,
        "relative_tolerance": spec.relative_tolerance,
        **sweeps,
    }
    evaluation = run_registered_computation(
        "evaluate_experiment",
        {"specification": spec, "request": evaluation_request},
    ).model_dump(mode="json")

    computed = computation.get("status") == "completed" and audit.get("status") == "matched"
    if not computed:
        status = "failed"
    elif evaluation.get("status") == "completed":
        status = "evaluated"
    else:
        status = "computed"
    summary = _summary(
        status,
        template=template,
        errors=list(evaluation.get("errors") or []) + list(computation.get("errors") or []),
    )
    summary.update(
        {
            "specification_id": spec.specification_id,
            "specification_fingerprint": spec.reproducibility.fingerprint,
            "approval": spec.approval.model_dump(mode="json") if spec.approval else None,
            "computation_result_id": computation.get("result_id"),
            "computation_request": request,
            "computation_request_fingerprint": canonical_fingerprint(request),
            "evaluation_result_id": evaluation.get("result_id"),
            "evaluation_request": evaluation_request,
            "inputs": [item.model_dump(mode="json") for item in spec.planned_settings],
            "baseline": [item.model_dump(mode="json") for item in spec.baseline],
            "absolute_tolerance": spec.absolute_tolerance,
            "relative_tolerance": spec.relative_tolerance,
            "sweeps": sweeps,
            "audit": dict(audit),
            "comparison_basis": evaluation.get("comparison_basis"),
            "computation_executed": bool(computation.get("executed")),
        }
    )
    if cross is not None:
        summary["cross_algorithm"] = cross
    summary["findings"] = _findings(template, computation, audit, evaluation)
    stage = {
        "physics": summary,
        "specification_result": waiting.model_dump(mode="json"),
        "computation_result": computation,
        "evaluation_result": evaluation,
    }
    if cross is not None:
        stage["cross_algorithm_results"] = partners
    return stage


def physics_findings_for_critique(critique: dict[str, Any] | None, physics: dict[str, Any]) -> dict[str, Any] | None:
    """Attach the deterministic findings to the critique. The model's critique fields are unchanged."""
    if not isinstance(critique, dict):
        return critique
    return {**critique, "computation_findings": list(physics.get("findings") or [])}


def build_physics_report(state: dict[str, Any], *, domains: frozenset[str] | None = None) -> dict[str, Any]:
    """One reproducible report for the physics stage. The fingerprint excludes nothing but itself.

    Without a registered operation the report takes the run's domain when exactly one is enabled, and the
    neutral ``research_report`` kind when several are.
    """
    physics = state.get("physics") if isinstance(state.get("physics"), dict) else _summary("not_run")
    item = _hypothesis_item(state) or {}
    record = item.get("record") if isinstance(item.get("record"), dict) else {}
    synthesis = state.get("synthesis") if isinstance(state.get("synthesis"), dict) else {}
    critique = state.get("critique") if isinstance(state.get("critique"), dict) else {}
    plan = state.get("research_task_plan") if isinstance(state.get("research_task_plan"), dict) else {}
    computation = state.get("computation_result") if isinstance(state.get("computation_result"), dict) else None
    evaluation = state.get("evaluation_result") if isinstance(state.get("evaluation_result"), dict) else None
    template = TEMPLATE_BY_OPERATION.get(physics.get("operation") or "")
    domain = _domain(template)
    if template is None and domains is not None and len(domains) == 1:
        domain = next(iter(domains))
    elif template is None and domains is not None and len(domains) > 1:
        domain = "research"
    proposal = plan.get("method_proposal") if isinstance(plan.get("method_proposal"), dict) else None
    recovery = plan.get("evidence_recovery") if isinstance(plan.get("evidence_recovery"), dict) else None

    limitations = [_EMPIRICAL[domain], _BASELINE]
    if template is not None:
        limitations += [f"Model assumption: {text}" for text in template["assumptions"]]
    limitations += [str(text) for text in synthesis.get("limitations") or [] if isinstance(text, str)]
    limitations += [
        str(weakness.get("issue"))
        for weakness in critique.get("weaknesses") or []
        if isinstance(weakness, dict) and isinstance(weakness.get("issue"), str)
    ]
    unresolved = [str(text) for text in plan.get("unresolved_questions") or [] if isinstance(text, str)]
    unresolved += [str(text) for text in physics.get("missing_information") or []]
    unresolved += [
        f"{error.get('code')}: {error.get('message')}" for error in physics.get("errors") or [] if isinstance(error, dict)
    ]
    if proposal is not None and proposal.get("status") in ("proposed", "invalid"):
        unresolved.append(
            f"The proposed method is {proposal.get('status')}, not validated or executed: {proposal.get('method')}"
        )
    if recovery is not None:
        unresolved += recovery_findings(recovery)
        if proposal is not None and proposal.get("status") != "executable":
            unresolved.append(f"Evidence recovery retrieved literature only; it does not validate: {proposal.get('method')}")
    unresolved.append(_UNTESTED[domain])

    body = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "kind": _REPORT_KIND[domain],
        "question": state.get("question"),
        "physics_status": physics.get("status"),
        "hypothesis": {
            "statement": record.get("hypothesis"),
            "proposed_method": record.get("proposed_method"),
            "variables": record.get("variables"),
            "assumptions": record.get("assumptions"),
            "predictions": record.get("predictions"),
            "failure_conditions": record.get("failure_conditions"),
            "established": False,
        },
        "evidence": {
            "references": list(record.get("evidence_references") or []),
            "claims": [
                {"claim_id": claim.get("claim_id"), "support_status": claim.get("support_status")}
                for claim in state.get("claims") or []
                if isinstance(claim, dict)
            ],
        },
        "methods": {
            key: physics.get(key)
            for key in (
                "operation",
                "operation_version",
                "template_id",
                "template_version",
                "engine",
                "evaluation_engine",
                "specification_id",
                "specification_fingerprint",
                "approval",
                "inputs",
                "baseline",
                "absolute_tolerance",
                "relative_tolerance",
                "sweeps",
                "computation_request",
                "evaluation_request",
            )
        },
        "results": {
            "computation": _computation_result(computation, physics),
            "evaluation": _evaluation_result(evaluation),
        },
        "evidence_classes": {
            "mathematical_correctness": _math_status(physics, domain),
            "model_assumptions": "stated, not tested" if template is not None else "not applicable",
            "empirical_evidence": "none",
        },
        "findings": list(physics.get("findings") or []),
        "limitations": _dedupe(limitations),
        "unresolved_questions": _dedupe(unresolved),
        "conclusion": "The hypothesis remains proposed. A computed result is not empirical support.",
        "hypothesis_established": False,
        "experiment_executed": False,
        "experiment_execution_budget": 0,
    }
    if proposal is not None:
        body["method_proposal"] = proposal
    if recovery is not None:
        body["evidence_recovery"] = recovery_summary(recovery)
    if domain == "computer_science":
        body["derived_conclusions"] = _derived_conclusions(computation)
        body["unresolved_questions"] = _dedupe(
            [*body["unresolved_questions"], *_unresolved_bounds(body["derived_conclusions"])]
        )
        body["evidence_classes"]["derived_conclusions"] = (
            "per-size bounds and attaining constructions from stated derivations, witnesses independently recounted"
        )
        body["cross_algorithm"] = physics.get("cross_algorithm")
        body["evidence_classes"]["cross_algorithm"] = (
            "exact counts of each registered sorting operation on the identical input, each record independently audited"
        )
    check = physics.get("claim_check")
    if isinstance(check, dict) and isinstance(check.get("record"), dict):
        record = check["record"]
        body["hypothesis"]["claim"] = record["claim"]
        body["claim_check"] = check
        body["evidence_classes"]["structured_claim"] = (
            "derived bounds (not human-reviewed), hand-recounted witnesses, and exhaustive enumeration for n <= "
            f"{record['search']['exhaustive_limit']}; none of these establishes the claim"
            if record["version"] == "d2.13"
            else "kept apart by type: derived per-size bounds (not human-reviewed), hand-recounted witnesses, exhaustive "
            f"enumeration for n <= {record['search']['exhaustive_limit']} (finite evidence), and checked derivations "
            "(listed rules applied to a derived bound or, for merge sort, to its registered recurrence, independently "
            "audited, not human-reviewed); none of these is a human-reviewed proof"
        )
        body["limitations"] = _dedupe([*body["limitations"], *record["limitations"]])
        if record["outcome"] in ("consistent_with_enumeration", "not_established"):
            body["unresolved_questions"] = _dedupe(
                [*body["unresolved_questions"], f"Unresolved: the structured claim is {record['outcome']}. {record['statement']}"]
            )
    return {**body, "report_fingerprint": canonical_fingerprint(body)}


def _summary(
    status: str,
    *,
    template: dict[str, Any] | None = None,
    errors: list[dict[str, str]] | None = None,
    missing: list[str] | None = None,
) -> dict[str, Any]:
    contract = CONTRACTS_BY_OPERATION.get(template["operation"]) if template else None
    return {
        "stage_version": PHYSICS_STAGE_VERSION,
        "status": status,
        "operation": template["operation"] if template else None,
        "operation_version": template["operation_version"] if template else None,
        "template_id": template["template_id"] if template else None,
        "template_version": template["template_version"] if template else None,
        "engine": contract.record_engine if contract else None,
        "evaluation_engine": contract.evaluation_engine if contract else None,
        "errors": list(errors or []),
        "missing_information": list(missing or []),
        "findings": [],
        "computation_executed": False,
        "experiment_executed": False,
        "experiment_execution_budget": 0,
        "hypothesis_established": False,
    }


def _findings(
    template: dict[str, Any],
    computation: dict[str, Any],
    audit: dict[str, Any],
    evaluation: dict[str, Any],
) -> list[dict[str, str]]:
    operation = template["operation"]
    domain = _domain(template)
    if audit.get("status") == "matched":
        math = (
            f"{operation} matched the {_AUDIT[domain]} "
            f"(largest absolute difference {audit.get('observed_error')})."
        )
    else:
        math = f"{operation} did not pass the {_AUDIT[domain]} ({audit.get('status')}: {audit.get('code')})."
    findings = [
        {"kind": "mathematical_check", "statement": math},
        {"kind": "model_scope", "statement": "Valid only under: " + " ".join(template["assumptions"])},
        {"kind": "empirical_status", "statement": _EMPIRICAL[domain]},
        {"kind": "baseline", "statement": _BASELINE},
    ]
    if computation.get("status") != "completed":
        codes = ", ".join(str(error.get("code")) for error in computation.get("errors") or [] if isinstance(error, dict))
        findings.append({"kind": "refusal", "statement": f"The operation did not complete ({codes or 'no code'})."})
    if evaluation.get("status") == "completed":
        findings.append({"kind": "comparison", "statement": _comparison_statement(evaluation.get("comparison_basis") or {})})
        if evaluation.get("sensitivity"):
            findings.append({"kind": "sensitivity", "statement": _SENSITIVITY[domain]})
        if evaluation.get("uncertainty"):
            findings.append(
                {"kind": "uncertainty", "statement": "The interval covers the evaluated input points. It is not a probability distribution."}
            )
    else:
        reasons = "; ".join(
            f"{error.get('code')}: {error.get('message')}" for error in evaluation.get("errors") or [] if isinstance(error, dict)
        )
        findings.append({"kind": "refusal", "statement": f"The baseline evaluation was refused ({reasons or 'no code'})."})
    return findings


def _comparison_statement(basis: dict[str, Any]) -> str:
    changed = [f"{row['parameter']} {row['baseline']} -> {row['candidate']} {row['unit']}" for row in basis.get("differences") or []]
    fixed = [f"{row['name']} = {row['value']} {row['unit']}" for row in basis.get("fixed") or []]
    if not changed:
        return "The candidate equals the baseline, so every difference is zero. Held fixed: " + ", ".join(fixed) + "."
    return "The comparison changes only " + "; ".join(changed) + ". Held fixed: " + ", ".join(fixed) + "."


def _computation_result(computation: dict[str, Any] | None, physics: dict[str, Any]) -> dict[str, Any] | None:
    if computation is None:
        return None
    samples = computation.get("samples") or []
    counts = {"counts": computation.get("counts")} if "counts" in computation else {}
    return {
        "result_id": computation.get("result_id"),
        "status": computation.get("status"),
        "executed": computation.get("executed"),
        "final_sample": samples[-1] if samples and computation.get("status") == "completed" else None,
        "sample_count": len(samples),
        **counts,
        "audit": physics.get("audit"),
        "request_fingerprint": physics.get("computation_request_fingerprint"),
    }


def _derived_conclusions(computation: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Per-size comparison bounds for the computed input size, each with its derivation, scope, and check."""
    if computation is None or computation.get("status") != "completed":
        return []
    size = int(computation["inputs"]["input_size"]["value"])
    values = _input_values(computation["inputs"])
    if len(set(values)) < len(values):
        outputs = (
            ("heap_sort_comparisons",)
            if computation.get("model") == "heap_sort_comparisons"
            else tuple(_BOUND_DERIVATIONS)
        )
        rows = [_duplicate_bound_row(output, values, computation) for output in outputs]
        return [*rows, {"kind": "scope", "statement": _NO_EXTRAPOLATION}]
    if computation.get("model") == "heap_sort_comparisons":
        observed = (computation.get("counts") or {}).get("heap_sort_comparisons")
        return [_heap_bound_row(size, observed), {"kind": "scope", "statement": _NO_EXTRAPOLATION}]
    bounds = comparison_bounds(size)
    bounds_check = independent_validation.audit_comparison_bounds(size, bounds)
    counts = computation.get("counts") or {}
    rows: list[dict[str, Any]] = []
    for output, derivation in _BOUND_DERIVATIONS.items():
        observed = counts.get(output)
        row = {
            "kind": "per_size_bounds",
            "output": output,
            "input_size": size,
            **bounds[output],
            "observed": observed,
            "observed_within_bounds": bounds[output]["minimum"] <= observed <= bounds[output]["maximum"],
            "observed_attains_minimum": observed == bounds[output]["minimum"],
            "observed_attains_maximum": observed == bounds[output]["maximum"],
            "derivation": derivation,
            "attainment": _attainment(output, size, bounds[output]),
            "attainment_status": _ATTAINMENT_STATUS,
            "finite_verification": _finite_verification(output, size),
            "scope": _BOUND_SCOPE,
        }
        row_check = independent_validation.audit_bound_row(row)
        row["independent_check"] = "matched" if bounds_check["status"] == row_check["status"] == "matched" else "rejected"
        rows.append(row)
    rows.append({"kind": "scope", "statement": _NO_EXTRAPOLATION})
    return rows


def _attainment(output: str, size: int, bounds: dict[str, int]) -> dict[str, Any]:
    counter = insertion_sort_counts if output == "insertion_sort_comparisons" else merge_sort_counts
    claims: dict[str, Any] = {}
    for end, name in EXTREMAL_WITNESSES[output].items():
        values = extremal_input(name, size)
        count = counter(values)[1]
        claims[end] = {
            "witness": name,
            "witness_fingerprint": canonical_fingerprint(values),
            "witness_comparisons": count,
            "equals_bound": count == bounds[end],
        }
    return claims


def _heap_bound_row(size: int, observed: Any) -> dict[str, Any]:
    bounds = heap_comparison_bounds(size)
    finite = _finite_verification("heap_sort_comparisons", size)
    attainment: dict[str, Any] = {}
    for end in bounds:
        values = heap_bound_witness(end, size)
        count = sum(heap_sort_counts(values)[1:]) if values is not None else None
        attainment[end] = None if values is None else {
            "witness": "reverse_extraction_search",
            "values": values,
            "witness_fingerprint": canonical_fingerprint(values),
            "witness_comparisons": count,
            "equals_bound": count == bounds[end],
        }
    row = {
        "kind": "per_size_bounds",
        "output": "heap_sort_comparisons",
        "input_size": size,
        **bounds,
        "shape_bounds": heap_shape_bounds(size),
        "bound_version": HEAP_BOUND_VERSION,
        "observed": observed,
        "observed_within_bounds": bounds["minimum"] <= observed <= bounds["maximum"],
        "observed_attains_minimum": observed == bounds["minimum"],
        "observed_attains_maximum": observed == bounds["maximum"],
        "derivation": _HEAP_DERIVATION,
        "attainment": attainment,
        "attainment_status": _HEAP_ATTAINMENT,
        "finite_verification": finite,
        "finite_bound_attainment": None
        if finite.get("status") != "verified"
        else {end: finite[end] == bounds[end] for end in bounds},
        "scope": _HEAP_SCOPE,
    }
    row["independent_check"] = independent_validation.audit_bound_row(row)["status"]
    return row


def _duplicate_bound_row(output: str, values: list[int], computation: dict[str, Any]) -> dict[str, Any]:
    """Bounds over every arrangement of the record's multiset of keys, never the distinct-key or d2.6 bounds.

    An end is ``attained`` when a witness recounts to its bound: the named construction,
    the recorded input, or for n <= 8 an arrangement found by enumeration. Without one it is
    ``not_attained_by_enumeration`` when every arrangement was counted, else ``not_established``.
    """
    size, counts = len(values), key_counts(values)
    heap = output == "heap_sort_comparisons"
    bounds = heap_key_bounds(counts) if heap else duplicate_key_bounds(counts)[output]
    multiset = sorted(values)
    finite = _duplicate_extremes(output, tuple(multiset))
    constructions = {
        "sorted": multiset,
        "non_increasing": multiset[::-1],
        "merge_interleaved": [multiset[rank] for rank in merge_interleaved_input(size)],
    }
    observed = (computation.get("counts") or {}).get(output)
    attainment: dict[str, Any] = {}
    for end, name in _DUPLICATE_WITNESSES[output].items():
        witness = constructions.get(name) if name is not None else None
        count = None if witness is None else _counter(output, witness)
        if count != bounds[end] and observed == bounds[end]:
            name, witness, count = "recorded_input", list(values), observed
        if count != bounds[end] and finite["status"] == "verified" and finite[end] == bounds[end]:
            name, witness = "exhaustive_extremiser", _duplicate_extremisers(output, tuple(multiset))[end]
            count = _counter(output, witness)
        attainment[end] = None if count != bounds[end] else {
            "witness": name,
            "values": witness,
            "witness_fingerprint": canonical_fingerprint(witness),
            "witness_comparisons": count,
            "equals_bound": True,
        }
    unattained = "not_attained_by_enumeration" if finite["status"] == "verified" else "not_established"
    provenance = computation.get("provenance") if isinstance(computation.get("provenance"), dict) else {}
    row = {
        "kind": "duplicate_key_bounds",
        "output": output,
        "bound_version": HEAP_KEY_BOUND_VERSION,
        "operation_version": provenance.get("simulator_version"),
        "tie_rule": _TIE_RULES[output],
        "input_size": size,
        "key_counts": counts,
        "multiset_fingerprint": canonical_fingerprint(multiset),
        "input_fingerprint": canonical_fingerprint(list(values)),
        **bounds,
        "bound_status": {"minimum": "derived", "maximum": "derived"},
        **(
            {
                "shape_bounds": heap_shape_bounds(size),
                "forced_steps": heap_forced_steps(counts),
                "forced_windows": heap_forced_windows(counts),
                "run_charges": heap_run_charges(counts),
            }
            if heap
            else {}
        ),
        "observed": observed,
        "observed_within_bounds": bounds["minimum"] <= observed <= bounds["maximum"],
        "observed_attains_minimum": observed == bounds["minimum"],
        "observed_attains_maximum": observed == bounds["maximum"],
        "derivation": _DUPLICATE_DERIVATIONS[output],
        "attainment": attainment,
        "attainment_status": {end: unattained if entry is None else "attained" for end, entry in attainment.items()},
        "finite_verification": finite,
        "finite_bound_attainment": None
        if finite["status"] != "verified"
        else {end: finite[end] == bounds[end] for end in bounds},
        "distinct_key_bounds_applied": False,
        "scope": _DUPLICATE_SCOPE,
        "independent_check": None,
    }
    row["independent_check"] = independent_validation.audit_duplicate_bound_row(row, computation)["status"]
    return row


def _unresolved_bounds(rows: list[dict[str, Any]]) -> list[str]:
    def text(row: dict[str, Any], end: str, status: str) -> str:
        if status == "not_established":
            return (
                f"Unresolved: no derivation or witness here shows whether {row['output']} reaches its {end} bound "
                f"{row[end]} on some arrangement of this multiset of keys (n = {row['input_size']})."
            )
        return (
            f"Unresolved: the derived {end} bound {row[end]} for {row['output']} is not reached by this multiset of keys; "
            f"enumerating every arrangement at n = {row['input_size']} gives {row['finite_verification'][end]}. "
            "A tighter key-dependent bound is not established; the enumeration settles this n only."
        )

    return [
        text(row, end, status)
        for row in rows
        if row.get("kind") == "duplicate_key_bounds"
        for end, status in row["attainment_status"].items()
        if status != "attained"
    ]


def _counter(output: str, values: list[int]) -> int:
    if output == "insertion_sort_comparisons":
        return insertion_sort_counts(values)[1]
    if output == "merge_sort_comparisons":
        return merge_sort_counts(values)[1]
    return sum(heap_sort_counts(values)[1:])


@lru_cache(maxsize=None)
def _duplicate_extremes(output: str, values: tuple[int, ...]) -> dict[str, Any]:
    limit = independent_validation.MAX_EXHAUSTIVE_SIZE
    if len(values) > limit:
        return {"method": "exhaustive_multiset_arrangements", "status": "not_run", "limit": limit}
    totals = [_counter(output, list(arrangement)) for arrangement in set(permutations(values))]
    return {
        "method": "exhaustive_multiset_arrangements",
        "status": "verified",
        "limit": limit,
        "minimum": min(totals),
        "maximum": max(totals),
    }


@lru_cache(maxsize=None)
def _duplicate_extremisers(output: str, values: tuple[int, ...]) -> dict[str, list[int]]:
    """The lexicographically first arrangement reaching each enumerated extreme, for n <= MAX_EXHAUSTIVE_SIZE."""
    finite = _duplicate_extremes(output, values)
    found: dict[str, list[int]] = {}
    for arrangement in sorted(set(permutations(values))):
        count = _counter(output, list(arrangement))
        for end in ("minimum", "maximum"):
            if end not in found and count == finite[end]:
                found[end] = list(arrangement)
    return found


def _cross_algorithm(
    operation: str, request: dict[str, Any], computation: dict[str, Any], audit: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run every other registered sorting operation on the identical request and compare when the basis allows.

    Returns the comparison and the other operations' records, which the caller persists
    beside the planned computation so the comparison's references resolve.
    """
    records = [(operation, computation, audit)]
    for contract in OPERATION_CONTRACTS:
        if contract.domain == "computer_science" and contract.operation != operation:
            other = run_registered_computation(contract.operation, dict(request)).model_dump(mode="json")
            other["operation"] = contract.operation
            records.append((contract.operation, other, getattr(independent_validation, contract.record_audit)(other)))
    return cross_algorithm_section(records), [record for _, record, _ in records[1:]]


def cross_algorithm_section(records: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """The comparison of audited records plus its own independent recount."""
    section = compare_on_identical_input(records)
    section["independent_check"] = independent_validation.audit_cross_algorithm(section)["status"]
    return section


def compare_on_identical_input(records: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Counts side by side only if every record is audited, the inputs are identical, and the cost models agree.

    ``records`` are (operation, record, audit decision); the first is the planned operation.
    Each entry names its record by result id, request id, and a fingerprint of the whole
    record, so a reproduction can resolve and recheck the exact artifact behind every count.
    """
    entries = []
    for operation, record, decision in records:
        provenance = record.get("provenance") if isinstance(record.get("provenance"), dict) else {}
        entries.append(
            {
                "operation": operation,
                "result_id": record.get("result_id"),
                "request_id": record.get("request_id"),
                "record_fingerprint": canonical_fingerprint(record),
                "inputs_fingerprint": canonical_fingerprint(record.get("inputs")),
                "simulator_version": provenance.get("simulator_version"),
                "cost_model": provenance.get("cost_model"),
                "definitions": {key: provenance[key] for key in _DEFINITION_FIELDS if key in provenance},
                "audit": decision.get("status"),
            }
        )
    base = {"kind": "cross_algorithm_comparison", "records": entries, "measures_runtime": False, "statement": _CROSS_STATEMENT}

    def refused(code: str) -> dict[str, Any]:
        return {**base, "status": "refused", "code": code, "inputs": None, "input_sequence_fingerprint": None, "counts": None, "differences": []}

    if len(records) < 2 or len({operation for operation, _, _ in records}) != len(records):
        return refused("no_comparison")
    if any(record.get("status") != "completed" or decision.get("status") != "matched" for _, record, decision in records):
        return refused("unverified_record")
    inputs = [record.get("inputs") for _, record, _ in records]
    if any(canonical_fingerprint(item) != canonical_fingerprint(inputs[0]) for item in inputs):
        return refused("incompatible_inputs")
    if {entry["cost_model"] for entry in entries} != {"element_comparisons"}:
        return refused("incompatible_comparison_definition")
    counts: dict[str, int] = {}
    for operation, record, _ in records:
        for metric in sorted(CONTRACTS_BY_OPERATION[operation].metrics):
            counts[metric] = record["counts"][metric]
    primary = sorted(CONTRACTS_BY_OPERATION[records[0][0]].metrics)
    differences = [
        {"output": output, "against": other, "difference": counts[output] - counts[other]}
        for output in primary
        for other in counts
        if other not in primary
    ]
    return {
        **base,
        "status": "compared",
        "code": None,
        "inputs": inputs[0],
        "input_sequence_fingerprint": canonical_fingerprint(_input_values(inputs[0])),
        "counts": counts,
        "differences": differences,
    }


def _input_values(inputs: dict[str, Any]) -> list[int]:
    def optional(name: str) -> int | None:
        return int(inputs[name]["value"]) if name in inputs else None

    size, prefix = int(inputs["input_size"]["value"]), int(inputs["reversed_prefix"]["value"])
    return family_input(size, prefix, optional("run_length"), optional("key_repeat"))


def _finite_verification(output: str, size: int) -> dict[str, Any]:
    if size > independent_validation.MAX_EXHAUSTIVE_SIZE:
        return {"method": "exhaustive_enumeration", "status": "not_run", "limit": independent_validation.MAX_EXHAUSTIVE_SIZE}
    return independent_validation.exhaustive_comparison_extremes(size)[output]


def _evaluation_result(evaluation: dict[str, Any] | None) -> dict[str, Any] | None:
    if evaluation is None:
        return None
    return {
        key: evaluation.get(key)
        for key in (
            "result_id",
            "status",
            "errors",
            "comparison_basis",
            "comparisons",
            "sensitivity",
            "uncertainty",
            "numerical_error",
            "request_fingerprint",
            "result_fingerprint",
            "baseline_is_ground_truth",
        )
    }


def _math_status(physics: dict[str, Any], domain: str) -> str:
    audit = physics.get("audit")
    if not isinstance(audit, dict):
        return "not checked"
    if audit.get("status") == "matched":
        return f"operation matched the {_AUDIT[domain]}"
    return f"audit {audit.get('status')}: {audit.get('code')}"


def _enabled_template(operation: object, domains: frozenset[str]) -> dict[str, Any] | None:
    template = TEMPLATE_BY_OPERATION.get(operation) if isinstance(operation, str) else None
    if template is None or CONTRACTS_BY_OPERATION[template["operation"]].domain not in domains:
        return None
    return template


def _domain(template: dict[str, Any] | None) -> str:
    return CONTRACTS_BY_OPERATION[template["operation"]].domain if template is not None else "physics"


def _hypothesis_item(state: dict[str, Any]) -> dict[str, Any] | None:
    items = state.get("hypotheses")
    if not isinstance(items, list) or not items or not isinstance(items[0], dict):
        return None
    item = items[0]
    if item.get("kind") != "proposed" or item.get("established") is not False:
        return None
    return item


def _refusal(code: str) -> dict[str, str]:
    return {"code": code, "message": _REFUSALS[code]}


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    return [item for item in items if not (item in seen or seen.add(item))]
