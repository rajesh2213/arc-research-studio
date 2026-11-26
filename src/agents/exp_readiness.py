"""EXP-02: fail-closed experiment readiness and safety gate. `ready_for_authorized_execution` describes readiness only — it never authorizes
or dispatches execution. Live L1 execution is allowed only when the caller
passes ``l1_live_execution_allowed=True`` after an owner/gate check ( /
D57-02). Product defaults keep that flag false."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from science.independent_validation import canonical_fingerprint

EXP_READINESS_KIND = "exp_readiness_assessment"
EXP_READINESS_VERSION = 1

                                               
DESIGN_INVALID = "design_invalid"
DESIGN_INCOMPLETE = "design_incomplete"
BLOCKED_MISSING_DATASET = "blocked_missing_dataset"
BLOCKED_MISSING_BASELINE = "blocked_missing_baseline"
BLOCKED_MISSING_CAPABILITY = "blocked_missing_capability"
BLOCKED_AUTHORIZATION = "blocked_authorization"
BLOCKED_BUDGET = "blocked_budget"
BLOCKED_EXECUTION_POLICY = "blocked_execution_policy"
READY_FOR_REVIEW = "ready_for_review"
READY_FOR_AUTHORIZED_EXECUTION = "ready_for_authorized_execution"
EVALUATED_FIXTURE_ONLY = "evaluated_fixture_only"
EVALUATED_WITH_EXISTING_EVIDENCE = "evaluated_with_existing_evidence"


def assess_experiment_readiness(
    specification: dict[str, Any],
    *,
    experiment_budget: int = 0,
    execution_authorized: bool = False,
    enabled_capabilities: set[str] | frozenset[str] | None = None,
    security_restrictions: dict[str, Any] | None = None,
    evaluation_mode: str | None = None,
    l1_live_execution_allowed: bool = False,
) -> dict[str, Any]:
    """Deterministic readiness gate. Model status cannot override policy checks."""
    now = datetime.now(timezone.utc).isoformat()
    gates: list[dict[str, Any]] = []
    blockers: list[dict[str, Any]] = []
    enabled = set(enabled_capabilities or ())
    restrictions = security_restrictions if isinstance(security_restrictions, dict) else {}

    if not isinstance(specification, dict) or specification.get("kind") != "exp_experiment_specification":
        gates.append(_gate("specification_validity", False, DESIGN_INVALID, "Missing or invalid specification kind."))
        return _assessment(
            state=DESIGN_INVALID,
            specification=specification if isinstance(specification, dict) else {},
            gates=gates,
            blockers=[{"code": DESIGN_INVALID, "detail": "Invalid experiment specification."}],
            timestamp=now,
            evaluation_mode="static",
        )

    complete = bool(specification.get("complete"))
    missing = [str(item) for item in specification.get("missing_information") or []]
    gates.append(
        _gate(
            "specification_validity",
            complete and not missing,
            None if complete else DESIGN_INCOMPLETE,
            "Specification complete." if complete else f"Incomplete: {', '.join(missing) or 'unknown'}.",
        )
    )
    if not complete:
        blockers.append({"code": DESIGN_INCOMPLETE, "detail": missing or ["unspecified"], "policy": "EXP-01"})

    dataset = specification.get("dataset_requirements") if isinstance(specification.get("dataset_requirements"), dict) else {}
    dataset_ok = bool(dataset.get("available") and dataset.get("dataset_id"))
    gates.append(
        _gate(
            "dataset_availability",
            dataset_ok,
            BLOCKED_MISSING_DATASET,
            "Dataset available." if dataset_ok else "Dataset missing or without provenance.",
        )
    )
    if not dataset_ok:
        blockers.append({"code": BLOCKED_MISSING_DATASET, "detail": dataset.get("missing") or "dataset unavailable", "policy": "EXP-02"})

    baselines = [item for item in specification.get("baselines") or [] if isinstance(item, dict)]
    baseline_ok = any(item.get("available") for item in baselines) if baselines else False
    gates.append(
        _gate(
            "baseline_availability",
            baseline_ok,
            BLOCKED_MISSING_BASELINE,
            "Baseline available." if baseline_ok else "No available baseline.",
        )
    )
    if not baseline_ok:
        blockers.append({"code": BLOCKED_MISSING_BASELINE, "detail": "baseline unavailable", "policy": "EXP-02"})

    metrics = [str(item) for item in specification.get("metrics") or [] if item]
    metrics_ok = bool(metrics)
    gates.append(
        _gate(
            "metrics_protocol",
            metrics_ok,
            DESIGN_INCOMPLETE,
            "Metrics declared." if metrics_ok else "No evaluation metrics declared.",
        )
    )
    if not metrics_ok:
        blockers.append({"code": DESIGN_INCOMPLETE, "detail": "metrics", "policy": "EXP-02"})

    required_caps = [str(item) for item in specification.get("required_capabilities") or [] if item]
    # deterministic_evaluator is always available offline; others must be enabled.
    missing_caps = [
        cap
        for cap in required_caps
        if cap not in {"deterministic_evaluator", "fixture_evaluator"} and cap not in enabled
    ]
    caps_ok = not missing_caps
    gates.append(
        _gate(
            "required_capabilities",
            caps_ok,
            BLOCKED_MISSING_CAPABILITY,
            "Capabilities satisfied." if caps_ok else f"Missing capabilities: {', '.join(missing_caps)}.",
        )
    )
    if missing_caps:
        blockers.append(
            {
                "code": BLOCKED_MISSING_CAPABILITY,
                "detail": missing_caps,
                "policy": "capability_registry",
            }
        )

    # Authorization: never granted by this gate for live execution.
    auth_ok = bool(execution_authorized)
    gates.append(
        _gate(
            "execution_authorization",
            auth_ok,
            BLOCKED_AUTHORIZATION,
            "Execution authorization present." if auth_ok else "Execution authorization absent.",
        )
    )
    if not auth_ok:
        blockers.append(
            {
                "code": BLOCKED_AUTHORIZATION,
                "detail": "execution_authorized=false",
                "policy": "Policy A / execution authorization",
            }
        )

    budget = int(experiment_budget)
    budget_ok = budget > 0
    gates.append(
        _gate(
            "budget_availability",
            budget_ok,
            BLOCKED_BUDGET,
            f"Budget={budget}." if budget_ok else "Experiment budget is 0.",
        )
    )
    if not budget_ok:
        blockers.append({"code": BLOCKED_BUDGET, "detail": {"budget": budget}, "policy": "BG-01"})

    # Hard policy: no supervised_worker / container / generated_code / secure_execution.
    denied = {
        "supervised_worker": True,
        "container": True,
        "generated_code": True,
        "secure_execution": True,
        **{key: bool(value) for key, value in restrictions.items()},
    }
    forbidden_enabled = [key for key, value in denied.items() if value is False]
    # denied True means restriction active (execution class blocked). Policy OK when those remain blocked.
    policy_ok = not any(
        restrictions.get(key) is True
        for key in ("supervised_worker", "container", "generated_code", "secure_execution")
    )
    # Default: those classes are unavailable → policy blocks execution.
    execution_classes_blocked = all(
        restrictions.get(key, True) is not False
        for key in ("deny_supervised_worker", "deny_container", "deny_generated_code", "deny_secure_execution")
    )
                                                                                   
    live_execution_allowed = bool(l1_live_execution_allowed) and policy_ok
    gates.append(
        _gate(
            "execution_policy",
            live_execution_allowed,
            BLOCKED_EXECUTION_POLICY,
            (
                "L1 in_process_registered live execution permitted by caller gate."
                if live_execution_allowed
                else "Live experiment execution is unavailable (Policy A / container isolation; open D57-02 + L1 flag)."
            ),
        )
    )
    if not live_execution_allowed:
        blockers.append(
            {
                "code": BLOCKED_EXECUTION_POLICY,
                "detail": {
                    "supervised_worker": False,
                    "container": False,
                    "generated_code": False,
                    "secure_execution": False,
                    "live_execution_allowed": False,
                    "l1_live_execution_allowed": bool(l1_live_execution_allowed),
                    "forbidden_enabled": forbidden_enabled,
                    "execution_classes_blocked": execution_classes_blocked,
                    "policy_ok_local_only": policy_ok,
                },
                "policy": "execution_policy",
            }
        )

    # Evaluation mode can still mark fixture / existing-evidence outcomes.
    if evaluation_mode == EVALUATED_FIXTURE_ONLY:
        state = EVALUATED_FIXTURE_ONLY
    elif evaluation_mode == EVALUATED_WITH_EXISTING_EVIDENCE:
        state = EVALUATED_WITH_EXISTING_EVIDENCE
    elif blockers and any(item["code"] == DESIGN_INCOMPLETE for item in blockers) and not dataset_ok:
        state = DESIGN_INCOMPLETE
    elif any(item["code"] == DESIGN_INVALID for item in blockers):
        state = DESIGN_INVALID
    elif complete and dataset_ok and baseline_ok and metrics_ok and caps_ok:
        # Spec can be reviewed; authorized execution still blocked by budget/auth/policy.
        if budget_ok and auth_ok and live_execution_allowed:
            state = READY_FOR_AUTHORIZED_EXECUTION
        else:
            state = READY_FOR_REVIEW
    elif not complete:
        state = DESIGN_INCOMPLETE
    elif not dataset_ok:
        state = BLOCKED_MISSING_DATASET
    elif not baseline_ok:
        state = BLOCKED_MISSING_BASELINE
    elif missing_caps:
        state = BLOCKED_MISSING_CAPABILITY
    elif not auth_ok:
        state = BLOCKED_AUTHORIZATION
    elif not budget_ok:
        state = BLOCKED_BUDGET
    else:
        state = BLOCKED_EXECUTION_POLICY

    allows = state == READY_FOR_AUTHORIZED_EXECUTION and live_execution_allowed
    return _assessment(
        state=state,
        specification=specification,
        gates=gates,
        blockers=blockers,
        timestamp=now,
        evaluation_mode=evaluation_mode or "static",
        allows_execution=allows,
    )


def assess_design_set(
    design_set: dict[str, Any],
    *,
    experiment_budget: int = 0,
    execution_authorized: bool = False,
    enabled_capabilities: set[str] | frozenset[str] | None = None,
    security_restrictions: dict[str, Any] | None = None,
    l1_live_execution_allowed: bool = False,
) -> dict[str, Any]:
    specs = [item for item in (design_set or {}).get("specifications") or [] if isinstance(item, dict)]
    assessments = [
        assess_experiment_readiness(
            spec,
            experiment_budget=experiment_budget,
            execution_authorized=execution_authorized,
            enabled_capabilities=enabled_capabilities,
            security_restrictions=security_restrictions,
            l1_live_execution_allowed=l1_live_execution_allowed,
        )
        for spec in specs
    ]
    any_authorized = any(item.get("state") == READY_FOR_AUTHORIZED_EXECUTION for item in assessments)
    allows = any(bool(item.get("allows_execution")) for item in assessments)
    return {
        "kind": "exp_readiness_set",
        "assessments": assessments,
        "count": len(assessments),
        "any_ready_for_review": any(item.get("state") == READY_FOR_REVIEW for item in assessments),
        "any_authorized_execution": any_authorized,
        "execution_dispatcher_invoked": False,
        "experiment_budget": experiment_budget,
        "allows_execution": allows,
        "l1_live_execution_allowed": bool(l1_live_execution_allowed),
    }


def _gate(name: str, passed: bool, blocker: str | None, detail: str) -> dict[str, Any]:
    return {
        "gate": name,
        "passed": passed,
        "blocker": None if passed else blocker,
        "detail": detail,
    }


def _assessment(
    *,
    state: str,
    specification: dict[str, Any],
    gates: list[dict[str, Any]],
    blockers: list[dict[str, Any]],
    timestamp: str,
    evaluation_mode: str,
    allows_execution: bool = False,
) -> dict[str, Any]:
    body = {
        "kind": EXP_READINESS_KIND,
        "schema_version": EXP_READINESS_VERSION,
        "experiment_id": specification.get("experiment_id"),
        "specification_fingerprint": specification.get("specification_fingerprint"),
        "state": state,
        "gates": gates,
        "blockers": blockers,
        "timestamp": timestamp,
        "evaluation_mode": evaluation_mode,
        "allows_execution": allows_execution,
        "execution_dispatcher_invoked": False,
        "note": (
            "ready_for_authorized_execution is a readiness description only; "
            "this assessment never authorizes or dispatches execution."
            if state == READY_FOR_AUTHORIZED_EXECUTION
            else "Fail-closed readiness assessment."
        ),
    }
    body["assessment_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "assessment_fingerprint"}
    )
    return body
