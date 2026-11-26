"""EXP-06: orchestrate design → readiness → safe evaluation → comparison → repro.
"""

from __future__ import annotations

from typing import Any

from agents.exp_comparison import compare_candidates
from agents.exp_design import bump_specification_version, design_experiments, mark_stale
from agents.exp_metrics import evaluate_predictions
from agents.exp_readiness import (
    EVALUATED_FIXTURE_ONLY,
    EVALUATED_WITH_EXISTING_EVIDENCE,
    READY_FOR_AUTHORIZED_EXECUTION,
    assess_design_set,
    assess_experiment_readiness,
)
from agents.exp_reproducibility import build_reproducibility_manifest, detect_stale_result

EXP_LIFECYCLE_KIND = "exp_lifecycle_bundle"
STOP_BUDGET = "stop_budget_zero"
STOP_CAPABILITY = "stop_capability_unavailable"
STOP_AUTHORIZATION = "stop_authorization_missing"
STOP_EXECUTION_CLASS = "stop_execution_class_unsupported"
STOP_L1_COMPLETED = "stop_l1_execution_completed"


def run_experiment_lifecycle(
    *,
    question: str,
    run_id: str | None = None,
    ari_plan: dict[str, Any] | None = None,
    ari_evidence: dict[str, Any] | None = None,
    ari_gaps: dict[str, Any] | None = None,
    nmd_hypotheses: dict[str, Any] | None = None,
    nmd_methods: list[dict[str, Any]] | None = None,
    nmd_assessments: dict[str, Any] | None = None,
    problem_context: dict[str, Any] | None = None,
    fixture_evaluation: dict[str, Any] | None = None,
    existing_evidence_evaluation: dict[str, Any] | None = None,
    experiment_budget: int = 0,
    execution_authorized: bool = False,
    enabled_capabilities: set[str] | frozenset[str] | None = None,
    l1_live_execution_allowed: bool = False,
    l1_runner: Any = None,
    l1_specifications: list[dict[str, Any]] | None = None,
    execution_grant: dict[str, Any] | None = None,
    workspace_root: str | None = None,
    execution_authorizer: Any = None,
    authorization_journal: Any = None,
    explicit_authorization: Any = None,
    enabled_domains: set[str] | frozenset[str] | None = None,
    artifact_store: Any = None,
) -> dict[str, Any]:
    """Connected EXP design path. Live registered ops run via ExperimentSession, not here.

    Executes in-graph only when an L1 runner is explicitly enabled with budget+auth.
    """
    fixture_datasets = None
    if isinstance(fixture_evaluation, dict):
        fixture_datasets = fixture_evaluation.get("dataset")

    design_set = design_experiments(
        question=question,
        run_id=run_id,
        ari_plan=ari_plan,
        ari_evidence=ari_evidence,
        ari_gaps=ari_gaps,
        nmd_hypotheses=nmd_hypotheses,
        nmd_methods=nmd_methods,
        nmd_assessments=nmd_assessments,
        problem_context=problem_context,
        fixture_datasets=fixture_datasets if isinstance(fixture_datasets, dict) else None,
    )

    # Construction/eval helpers already available offline; never enable execution classes.
    caps = set(enabled_capabilities or ()) | {
        "deterministic_evaluator",
        "fixture_evaluator",
        "method_development",
    }

    readiness_set = assess_design_set(
        design_set,
        experiment_budget=experiment_budget,
        execution_authorized=execution_authorized,
        enabled_capabilities=caps,
        security_restrictions={
            "deny_supervised_worker": True,
            "deny_container": True,
            "deny_generated_code": True,
            "deny_secure_execution": True,
        },
        l1_live_execution_allowed=l1_live_execution_allowed,
    )

    evaluations: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    manifests: list[dict[str, Any]] = []
    readiness_updates: list[dict[str, Any]] = []
    execution_records: list[dict[str, Any]] = []
    execution_dispatcher_invoked = False
    any_executed = False
    budget_consumed = 0

    for index, spec in enumerate(design_set.get("specifications") or []):
        if not isinstance(spec, dict):
            continue
        base_readiness = (readiness_set.get("assessments") or [None])[index]
        evaluation = None
        evidence_class = None

        if isinstance(fixture_evaluation, dict) and fixture_evaluation.get("predictions") is not None:
            evaluation = _evaluate_fixture(spec, fixture_evaluation)
            evidence_class = EVALUATED_FIXTURE_ONLY
        elif isinstance(existing_evidence_evaluation, dict) and existing_evidence_evaluation.get("predictions") is not None:
            evaluation = _evaluate_existing(spec, existing_evidence_evaluation)
            evidence_class = EVALUATED_WITH_EXISTING_EVIDENCE

        if evaluation is not None and isinstance(base_readiness, dict):
            readiness = assess_experiment_readiness(
                spec,
                experiment_budget=experiment_budget,
                execution_authorized=execution_authorized,
                enabled_capabilities=caps,
                evaluation_mode=evidence_class,
                l1_live_execution_allowed=l1_live_execution_allowed,
            )
            readiness_updates.append(readiness)
        else:
            readiness = base_readiness if isinstance(base_readiness, dict) else {}
            readiness_updates.append(readiness)

        if evaluation is not None:
            evaluations.append(evaluation)

        comparison = _compare_for_spec(spec, evaluation, fixture_evaluation)
        comparisons.append(comparison)
        manifests.append(
            build_reproducibility_manifest(
                specification=spec,
                readiness=readiness,
                evaluation=evaluation,
                comparison=comparison,
                environment={"runtime": "local_offline", "experiment_budget": experiment_budget},
                executed=False,
            )
        )

    # ExecutionGrant funds ExperimentSession (approve-execution), not this design path.
    _ = (execution_grant, workspace_root, execution_authorizer, authorization_journal, explicit_authorization, enabled_domains, artifact_store)

    if (
        l1_live_execution_allowed
        and l1_runner is not None
        and experiment_budget > 0
        and execution_authorized
        and isinstance(l1_specifications, list)
        and l1_specifications
    ):
        from contracts.experiment_runner import ExperimentExecutionRequest

        for l1_spec in l1_specifications:
            if not isinstance(l1_spec, dict):
                continue
            if budget_consumed >= experiment_budget:
                break
            l1_readiness = assess_experiment_readiness(
                l1_spec,
                experiment_budget=experiment_budget - budget_consumed,
                execution_authorized=execution_authorized,
                enabled_capabilities=caps | set(l1_spec.get("required_capabilities") or []),
                security_restrictions={
                    "deny_supervised_worker": True,
                    "deny_container": True,
                    "deny_generated_code": True,
                    "deny_secure_execution": True,
                },
                l1_live_execution_allowed=True,
            )
            readiness_updates.append(l1_readiness)
            if l1_readiness.get("state") != READY_FOR_AUTHORIZED_EXECUTION:
                continue
            execution_dispatcher_invoked = True
            result = l1_runner.execute(
                ExperimentExecutionRequest(
                    specification=l1_spec,
                    execution_class=str(l1_spec.get("execution_class") or "in_process_registered"),
                    execution_level=str(l1_spec.get("execution_level") or "L1"),
                    experiment_budget=max(0, experiment_budget - budget_consumed),
                    execution_authorized=execution_authorized,
                    run_id=run_id,
                )
            )
            record = result.execution_record if isinstance(result.execution_record, dict) else None
            if record is not None:
                execution_records.append(record)
            if result.executed:
                any_executed = True
                budget_consumed += int((record or {}).get("budget_consumed") or 1)
                evaluation = _evaluation_from_l1(l1_spec, result)
                evaluations.append(evaluation)
                comparison = _compare_for_spec(l1_spec, evaluation, None)
                comparisons.append(comparison)
                manifests.append(
                    build_reproducibility_manifest(
                        specification=l1_spec,
                        readiness=l1_readiness,
                        evaluation=evaluation,
                        comparison=comparison,
                        environment={
                            "runtime": "local_offline_l1",
                            "experiment_budget": experiment_budget,
                            "budget_consumed": budget_consumed, 
                            "execution_level": "L1",
                        },
                        executed=True,
                        execution_record=record,
                    )
                )

    stop = _stop_conditions(
        readiness_updates or readiness_set.get("assessments") or [],
        experiment_budget=experiment_budget,
        execution_authorized=execution_authorized,
        l1_live_execution_allowed=l1_live_execution_allowed,
        executed=any_executed,
    )

    allows = bool(l1_live_execution_allowed and experiment_budget > 0 and execution_authorized)
    return {
        "kind": EXP_LIFECYCLE_KIND,
        "design": design_set,
        "readiness": {
            **readiness_set,
            "assessments": readiness_updates or readiness_set.get("assessments") or [],
            "allows_execution": allows,
            "any_authorized_execution": any(
                item.get("state") == READY_FOR_AUTHORIZED_EXECUTION
                for item in (readiness_updates or readiness_set.get("assessments") or [])
                if isinstance(item, dict)
            ),
        },
        "evaluations": evaluations,
        "comparisons": comparisons,
        "reproducibility_manifests": manifests,
        "execution_records": execution_records,
        "stop_conditions": stop,
        "execution_dispatcher_invoked": execution_dispatcher_invoked,
        "allows_execution": allows,
        "experiment_budget": experiment_budget,
        "budget_consumed": budget_consumed,
        "executed": any_executed,
        "discovery_claim": False,
        "next_actions": _next_actions(design_set, readiness_updates or readiness_set.get("assessments") or [], stop),
    }


def _evaluation_from_l1(spec: dict[str, Any], result: Any) -> dict[str, Any]:
    record = result.execution_record if isinstance(getattr(result, "execution_record", None), dict) else {}
    computation = record.get("computation") if isinstance(record.get("computation"), dict) else {}
    metrics = computation.get("metrics") if isinstance(computation.get("metrics"), dict) else {}
    return {
        "kind": "exp_evaluation_result",
        "evaluator_version": "l1-runner-1",
        "evidence_class": "evaluated_l1_execution",
        "experiment_id": spec.get("experiment_id"),
        "label": "evaluated_l1_execution",
        "executed": bool(getattr(result, "executed", False)),
        "metrics": metrics,
        "computation_status": computation.get("status"),
        "computation_result_id": computation.get("result_id"),
        "result_fingerprint": computation.get("fingerprint") or record.get("execution_record_fingerprint"),
        "configuration_fingerprint": record.get("specification_fingerprint"),
        "warnings": [],
        "exclusions": [],
        "synthetic": False,
    }


def apply_upstream_change(
    *,
    specification: dict[str, Any],
    evaluation: dict[str, Any] | None,
    new_hypothesis_fingerprint: str | None = None,
    new_method_fingerprint: str | None = None,
    revise: bool = True,
) -> dict[str, Any]:
    """Scenario G: mark historical result stale; optionally mint a new spec version."""
    stale = detect_stale_result(
        specification=specification,
        evaluation=evaluation,
        current_hypothesis_fingerprint=new_hypothesis_fingerprint,
        current_method_fingerprint=new_method_fingerprint,
        current_specification_fingerprint=None,
    )
    # Force stale when fingerprints intentionally differ from stored parents.
    if new_hypothesis_fingerprint and new_hypothesis_fingerprint != specification.get("parent_hypothesis_fingerprint"):
        stale = detect_stale_result(
            specification=specification,
            evaluation=evaluation,
            current_hypothesis_fingerprint=new_hypothesis_fingerprint,
        )
    if new_method_fingerprint and new_method_fingerprint != specification.get("parent_method_fingerprint"):
        stale = detect_stale_result(
            specification=specification,
            evaluation=evaluation,
            current_method_fingerprint=new_method_fingerprint,
        )
    marked_spec = mark_stale(
        specification,
        reason=";".join(stale.get("reasons") or ["upstream_changed"]),
        upstream_fingerprint=new_hypothesis_fingerprint or new_method_fingerprint,
    )
    new_spec = bump_specification_version(marked_spec, reason="upstream_artifact_changed") if revise else None
    return {
        "historical_specification": marked_spec,
        "historical_evaluation": stale.get("historical_evaluation"),
        "new_specification": new_spec,
        "stale": True,
        "rewrote_history": False,
        "requires_new_version": True,
    }


def _evaluate_fixture(spec: dict[str, Any], fixture: dict[str, Any]) -> dict[str, Any]:
    task = str(fixture.get("task") or "classification")
    result = evaluate_predictions(
        task=task,
        y_true=fixture.get("y_true"),
        y_pred=fixture.get("predictions") if fixture.get("y_pred") is None else fixture.get("y_pred"),
        y_score=fixture.get("y_score"),
        ranking_results=fixture.get("ranking_results"),
        metrics=list(spec.get("metrics") or fixture.get("metrics") or []),
        k=int(fixture.get("k") or 5),
        source_fingerprint=(fixture.get("dataset") or {}).get("fingerprint")
        if isinstance(fixture.get("dataset"), dict)
        else fixture.get("fingerprint"),
        synthetic=True,
        evidence_class=EVALUATED_FIXTURE_ONLY,
    )
    return {
        **result,
        "experiment_id": spec.get("experiment_id"),
        "label": "evaluated_fixture_only",
    }


def _evaluate_existing(spec: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    task = str(payload.get("task") or "classification")
    result = evaluate_predictions(
        task=task,
        y_true=payload.get("y_true"),
        y_pred=payload.get("predictions") if payload.get("y_pred") is None else payload.get("y_pred"),
        y_score=payload.get("y_score"),
        ranking_results=payload.get("ranking_results"),
        metrics=list(spec.get("metrics") or payload.get("metrics") or []),
        k=int(payload.get("k") or 5),
        source_fingerprint=payload.get("fingerprint"),
        synthetic=False,
        evidence_class=EVALUATED_WITH_EXISTING_EVIDENCE,
    )
    return {
        **result,
        "experiment_id": spec.get("experiment_id"),
        "label": "evaluated_with_existing_evidence",
    }


def _compare_for_spec(
    spec: dict[str, Any],
    evaluation: dict[str, Any] | None,
    fixture: dict[str, Any] | None,
) -> dict[str, Any]:
    candidates = []
    if evaluation is not None:
        candidates.append(
            {
                "candidate_id": spec.get("parent_method_id") or spec.get("experiment_id"),
                "name": spec.get("parent_method_id") or "candidate",
                "metrics": evaluation.get("metrics"),
            }
        )
    baselines = []
    for item in spec.get("baselines") or []:
        if not isinstance(item, dict):
            continue
        baseline_metrics = None
        if isinstance(fixture, dict) and isinstance(fixture.get("baseline_metrics"), dict):
            if item.get("name") in fixture["baseline_metrics"]:
                baseline_metrics = fixture["baseline_metrics"][item["name"]]
            elif item.get("available"):
                baseline_metrics = fixture.get("baseline_metrics")
        baselines.append(
            {
                **item,
                "metrics": baseline_metrics,
                "available": bool(item.get("available")) and baseline_metrics is not None
                if fixture is not None
                else bool(item.get("available")),
            }
        )
    # When fixture supplies explicit candidate comparisons (contradictory metrics).
    if isinstance(fixture, dict) and isinstance(fixture.get("candidates"), list):
        candidates = [item for item in fixture["candidates"] if isinstance(item, dict)] or candidates
    ablations = []
    for item in spec.get("ablation_requirements") or []:
        if isinstance(item, dict):
            ablations.append({**item, "metrics": None, "available": False})
    return compare_candidates(
        candidates=candidates,
        baselines=baselines,
        ablations=ablations,
        metric_names=list(spec.get("metrics") or []),
    )


def _stop_conditions(
    assessments: list[dict[str, Any]],
    *,
    experiment_budget: int,
    execution_authorized: bool,
    l1_live_execution_allowed: bool = False,
    executed: bool = False,
) -> dict[str, Any]:
    reasons = []
    if experiment_budget <= 0:
        reasons.append(STOP_BUDGET)
    if not execution_authorized:
        reasons.append(STOP_AUTHORIZATION)
    if not l1_live_execution_allowed:
        reasons.append(STOP_EXECUTION_CLASS)
    if executed:
        reasons.append(STOP_L1_COMPLETED)
    # Capability stop if any assessment reports missing capability.
    for item in assessments:
        for blocker in item.get("blockers") or []:
            if isinstance(blocker, dict) and blocker.get("code") == "blocked_missing_capability":
                reasons.append(STOP_CAPABILITY)
                break
    return {
        "terminate": True,
        "retry_allowed": False,
        "execution_attempted": bool(executed),
        "reasons": sorted(set(reasons)),
        "note": "Bounded stop: no autonomous experiment retry loop.",
    }


def _next_actions(
    design_set: dict[str, Any],
    assessments: list[dict[str, Any]],
    stop: dict[str, Any],
) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    for spec in design_set.get("specifications") or []:
        if not isinstance(spec, dict):
            continue
        if not spec.get("complete"):
            actions.append(
                {
                    "action": "refine_hypothesis_or_method",
                    "experiment_id": spec.get("experiment_id"),
                    "reason": spec.get("missing_information") or ["incomplete_design"],
                }
            )
    for assessment in assessments:
        for blocker in assessment.get("blockers") or []:
            if not isinstance(blocker, dict):
                continue
            code = blocker.get("code")
            if code in {"blocked_missing_dataset", "blocked_missing_baseline"}:
                actions.append(
                    {
                        "action": "supply_missing_artifacts",
                        "experiment_id": assessment.get("experiment_id"),
                        "blocker": code,
                    }
                )
            elif code in {"blocked_budget", "blocked_authorization", "blocked_execution_policy"}:
                actions.append(
                    {
                        "action": "stop_no_execution",
                        "experiment_id": assessment.get("experiment_id"),
                        "blocker": code,
                    }
                )
    if stop.get("terminate"):
        actions.append({"action": "terminate_experiment_path", "reasons": stop.get("reasons")})
    # Deduplicate by action+experiment_id
    seen: set[tuple[Any, Any]] = set()
    unique = []
    for item in actions:
        key = (item.get("action"), item.get("experiment_id"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique
