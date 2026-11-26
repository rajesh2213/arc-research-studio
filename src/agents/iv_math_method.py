"""IV-03: bounded mathematical and methodological verification.

Uses safe expression parsing where available. Never uses eval, never executes
generated code. Static consistency is not a formal proof.
"""

from __future__ import annotations

from typing import Any

from agents.iv_independence import classify_independence
from agents.iv_protocol import (
    CONTRADICTED,
    INSUFFICIENT_EVIDENCE,
    NOT_VERIFIED,
    PARTIALLY_VERIFIED,
    VERIFICATION_BLOCKED,
    VERIFIED_WITHIN_SCOPE,
    build_verification_record,
)


def verify_mathematical_formulation(
    formulation: dict[str, Any] | None,
    *,
    target_id: str = "math-formulation",
) -> dict[str, Any]:
    """Parse/check an explicit equation or expression when tooling supports it."""
    checks: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    findings: list[str] = []
    contradictions: list[str] = []
    payload = formulation if isinstance(formulation, dict) else {}
    expression = payload.get("expression") or payload.get("equation")
    symbols = payload.get("symbols") or payload.get("variables") or []
    dimensions = payload.get("dimensions") if isinstance(payload.get("dimensions"), dict) else {}

    if not expression or not isinstance(expression, str) or not expression.strip():
        unavailable.append({"check": "expression_parse", "reason": "No expression provided."})
        return build_verification_record(
            target_id=target_id,
            target_type="mathematical_formulation",
            target_fingerprint=payload.get("fingerprint"),
            claims_under_review=["mathematical formulation"],
            verification_questions=["Is the formulation parseable and internally consistent?"],
            acceptance_criteria=["Parse succeeds; declared symbols cover free names when checkable."],
            procedure="Static formulation inspection; no code execution.",
            checks_performed=checks,
            checks_unavailable=unavailable,
            findings=["No mathematical expression available to check."],
            contradictions=[],
            assumptions=[],
            limitations=["Absence of an expression is not proof of correctness."],
            confidence_rationale="No expression to check; outcome is insufficient_evidence.",
            outcome=INSUFFICIENT_EVIDENCE,
            follow_up_actions=[{"action": "supply_mathematical_formulation", "target_id": target_id}],
            verifier_type="deterministic_local_check",
            independence=classify_independence(verifier_type="deterministic_local_check", deterministic=True),
        )

    parsed_ok = False
    free_names: set[str] = set()
    try:
        from science.expressions import Equation, free_names as _free_names, parse_expression

        parsed = parse_expression(expression.strip())
        parsed_ok = True
        free_names = set(_free_names(parsed))
        checks.append(
            {
                "check": "expression_parse",
                "passed": True,
                "detail": f"Parsed as {'equation' if isinstance(parsed, Equation) else 'expression'}.",
            }
        )
        # Degenerate / undefined-looking operators in text
        if "/0" in expression.replace(" ", "") or "undefined" in expression.lower():
            contradictions.append("Expression text contains an undefined or divide-by-zero marker.")
            checks.append({"check": "undefined_operation_marker", "passed": False, "detail": expression})
    except Exception as exc:  # ExpressionError or import/parse failures
        checks.append({"check": "expression_parse", "passed": False, "detail": str(exc)})
        findings.append(f"Parse failed: {exc}")
        return build_verification_record(
            target_id=target_id,
            target_type="mathematical_formulation",
            target_fingerprint=payload.get("fingerprint"),
            claims_under_review=[expression],
            verification_questions=["Is the formulation parseable?"],
            acceptance_criteria=["Expression parses under safe tooling."],
            procedure="Safe parse_expression only; no eval.",
            checks_performed=checks,
            checks_unavailable=unavailable,
            findings=findings,
            contradictions=[str(exc)],
            assumptions=[],
            limitations=["Parse failure is a consistency finding, not a domain proof."],
            confidence_rationale="Deterministic parse failure recorded; no numeric confidence.",
            outcome=CONTRADICTED if "malformed" in str(exc).lower() else NOT_VERIFIED,
            follow_up_actions=[{"action": "revise_method", "reason": "mathematical_parse_failure"}],
            verifier_type="deterministic_local_check",
            independence=classify_independence(verifier_type="deterministic_local_check", deterministic=True),
        )

    declared = {str(item.get("name") if isinstance(item, dict) else item) for item in symbols if item}
    if declared and free_names:
        unknown = sorted(free_names - declared)
        checks.append(
            {
                "check": "symbol_coverage",
                "passed": not unknown,
                "detail": f"undeclared={unknown}",
            }
        )
        if unknown:
            findings.append(f"Undeclared symbols: {unknown}.")
            contradictions.append("Free names are not covered by declared symbols.")
    elif free_names and not declared:
        unavailable.append(
            {
                "check": "symbol_coverage",
                "reason": "Expression has free names but no declared symbol list.",
            }
        )

    if dimensions:
        # Only check keys that are explicitly present; do not invent units.
        missing_dims = [name for name in sorted(free_names) if name not in dimensions]
        checks.append(
            {
                "check": "dimension_annotations_present",
                "passed": not missing_dims,
                "detail": f"missing_dimensions={missing_dims}",
            }
        )
        if missing_dims:
            findings.append("Not all free names have explicit dimension annotations.")
    else:
        unavailable.append(
            {
                "check": "dimensional_consistency",
                "reason": "No explicit dimensions supplied; dimensional check skipped.",
            }
        )

    # Boundary: empty domain markers
    domain = payload.get("domain") or payload.get("valid_domain")
    if domain == "empty" or domain == []:
        contradictions.append("Stated valid domain is empty.")
        checks.append({"check": "boundary_domain", "passed": False, "detail": "empty domain"})

    if contradictions:
        outcome = CONTRADICTED
    elif parsed_ok and not unavailable and not findings:
        outcome = VERIFIED_WITHIN_SCOPE
        findings.append("Static parse and symbol checks passed within declared scope.")
    elif parsed_ok:
        outcome = PARTIALLY_VERIFIED
        findings.append("Partial static checks only; not a formal proof.")
    else:
        outcome = NOT_VERIFIED

    return build_verification_record(
        target_id=target_id,
        target_type="mathematical_formulation",
        target_fingerprint=payload.get("fingerprint"),
        claims_under_review=[expression],
        verification_questions=[
            "Does the expression parse safely?",
            "Are free symbols declared?",
            "Are dimensions available for consistency checking?",
        ],
        acceptance_criteria=[
            "Parse succeeds.",
            "Declared symbols cover free names when a symbol list is provided.",
            "Dimensional checks run only when dimensions are explicit.",
        ],
        procedure="Safe expression parse + static symbol/dimension presence checks. No eval. No formal proof.",
        checks_performed=checks,
        checks_unavailable=unavailable,
        findings=findings,
        contradictions=contradictions,
        assumptions=["Declared variables are as stated by the artifact author."],
        limitations=[
            "Static consistency is not a formal proof.",
            "Dimensional consistency was not invented when annotations were absent.",
        ],
        confidence_rationale="Outcome reflects only the deterministic checks that actually ran.",
        outcome=outcome,
        follow_up_actions=(
            [{"action": "revise_method", "reason": "mathematical_inconsistency"}] if contradictions else []
        ),
        verifier_type="deterministic_local_check",
        independence=classify_independence(verifier_type="deterministic_local_check", deterministic=True),
    )


def verify_method_artifact(method: dict[str, Any] | None) -> dict[str, Any]:
    """Methodological static checks for an inert NMD method artifact."""
    method = method if isinstance(method, dict) else {}
    method_id = str(method.get("method_id") or "method-unknown")
    checks: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    findings: list[str] = []
    contradictions: list[str] = []

    steps = list(method.get("algorithm_steps") or method.get("pseudocode") or [])
    inputs = list(method.get("inputs") or [])
    outputs = list(method.get("outputs") or [])
    assumptions = list(method.get("required_assumptions") or [])
    baselines = list(method.get("baselines") or [])
    complexity = method.get("complexity_analysis")
    failure = list(method.get("failure_conditions") or [])

    checks.append({"check": "inputs_outputs", "passed": bool(inputs) and bool(outputs), "detail": f"in={len(inputs)} out={len(outputs)}"})
    checks.append({"check": "algorithm_steps", "passed": len(steps) >= 2, "detail": f"steps={len(steps)}"})
    checks.append({"check": "assumptions_recorded", "passed": bool(assumptions), "detail": f"n={len(assumptions)}"})
    checks.append({"check": "failure_conditions", "passed": bool(failure), "detail": f"n={len(failure)}"})
    checks.append(
        {
            "check": "not_executable_pseudocode",
            "passed": method.get("pseudocode_executable") is False and method.get("ready_for_code_execution") is not True,
            "detail": "Method must remain inert.",
        }
    )
    if complexity and not method.get("mathematical_definition", {}).get("expression"):
        contradictions.append("Complexity claim present without a mathematical derivation.")
        checks.append({"check": "complexity_vs_derivation", "passed": False, "detail": "complexity without expression"})
    elif complexity is None:
        unavailable.append({"check": "complexity_derivation", "reason": "No complexity analysis supplied."})

    if not baselines:
        findings.append("Baselines missing; comparison coverage incomplete.")
        unavailable.append({"check": "baseline_completeness", "reason": "No baselines declared."})
    else:
        checks.append({"check": "baseline_completeness", "passed": True, "detail": f"n={len(baselines)}"})

    # Leakage / eval coverage from attached evaluation protocol if present
    protocol = method.get("evaluation_protocol") if isinstance(method.get("evaluation_protocol"), dict) else {}
    if protocol.get("leakage_risk") is True:
        contradictions.append("Evaluation protocol marks a data-leakage risk.")
    if method.get("reproducibility", {}).get("determinism") in {None, "unspecified"}:
        findings.append("Reproducibility determinism is unspecified.")

    math = method.get("mathematical_definition") if isinstance(method.get("mathematical_definition"), dict) else {}
    math_record = None
    if math.get("expression"):
        math_record = verify_mathematical_formulation(math, target_id=f"{method_id}-math")
        if math_record.get("outcome") == CONTRADICTED:
            contradictions.extend(math_record.get("contradictions") or [])

    if method.get("ready_for_code_execution") is True or method.get("pseudocode_executable") is True:
        return build_verification_record(
            target_id=method_id,
            target_type="method_artifact",
            target_fingerprint=method.get("candidate_fingerprint") or method.get("fingerprint"),
            claims_under_review=[str(method.get("method_name") or method_id)],
            verification_questions=["Is the method inert and methodologically specified?"],
            acceptance_criteria=["Pseudocode is non-executable; required fields present."],
            procedure="Static methodological checklist.",
            checks_performed=checks,
            checks_unavailable=unavailable,
            findings=findings + ["Executable method flag set; blocked."],
            contradictions=contradictions + ["Execution-ready method is out of policy for this verifier."],
            assumptions=assumptions,
            limitations=[],
            confidence_rationale="Policy blocks execution-ready artifacts in this path.",
            outcome=VERIFICATION_BLOCKED,
            follow_up_actions=[{"action": "stop_capability_unavailable", "reason": "generated_code_disabled"}],
            verifier_type="method_static_check",
            independence=classify_independence(verifier_type="method_static_check", deterministic=True),
        )

    if contradictions:
        outcome = CONTRADICTED
    elif all(item.get("passed") for item in checks if "passed" in item) and not unavailable:
        outcome = VERIFIED_WITHIN_SCOPE
    elif any(item.get("passed") for item in checks if "passed" in item):
        outcome = PARTIALLY_VERIFIED
    else:
        outcome = NOT_VERIFIED

    follow = []
    if contradictions or outcome in {NOT_VERIFIED, PARTIALLY_VERIFIED}:
        follow.append({"action": "revise_method", "method_id": method_id})
    if unavailable:
        follow.append({"action": "gather_existing_evidence", "method_id": method_id})

    record = build_verification_record(
        target_id=method_id,
        target_type="method_artifact",
        target_fingerprint=method.get("candidate_fingerprint") or method.get("fingerprint"),
        claims_under_review=[str(method.get("problem_formulation") or method.get("method_name") or method_id)],
        verification_questions=[
            "Are inputs, outputs, steps, assumptions, and failure conditions present?",
            "Are baselines and reproducibility fields adequate?",
            "Does any mathematical formulation fail static checks?",
        ],
        acceptance_criteria=[
            "Required methodological fields present.",
            "Pseudocode remains non-executable.",
            "Complexity claims require a derivation when present.",
        ],
        procedure="Deterministic methodological checklist over the inert method artifact.",
        checks_performed=checks,
        checks_unavailable=unavailable,
        findings=findings,
        contradictions=contradictions,
        assumptions=assumptions,
        limitations=["Methodological completeness is not empirical validation."],
        confidence_rationale="Outcome derived only from fields present on the artifact.",
        outcome=outcome,
        follow_up_actions=follow,
        verifier_type="method_static_check",
        independence=classify_independence(verifier_type="method_static_check", deterministic=True),
    )
    if math_record is not None:
        record["nested_math_verification"] = math_record
    return record


def verify_experiment_artifacts(
    *,
    specifications: list[dict[str, Any]] | None = None,
    evaluations: list[dict[str, Any]] | None = None,
    comparisons: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Verify experiment specs/results without treating fixtures as live runs."""
    records: list[dict[str, Any]] = []
    for spec in specifications or []:
        if not isinstance(spec, dict):
            continue
        missing = list(spec.get("missing_information") or [])
        checks = [
            {"check": "specification_complete", "passed": bool(spec.get("complete")), "detail": missing},
            {
                "check": "not_executed_claim",
                "passed": spec.get("executed") is not True,
                "detail": "Specification must not claim execution.",
            },
        ]
        outcome = VERIFIED_WITHIN_SCOPE if spec.get("complete") and not missing else PARTIALLY_VERIFIED
        if missing and not spec.get("complete"):
            outcome = INSUFFICIENT_EVIDENCE
        records.append(
            build_verification_record(
                target_id=str(spec.get("experiment_id") or "experiment"),
                target_type="experiment_specification",
                target_fingerprint=spec.get("specification_fingerprint"),
                claims_under_review=[str(spec.get("claim_under_test") or spec.get("hypothesis_statement") or "")],
                verification_questions=["Is the experiment specification complete and non-executing?"],
                acceptance_criteria=["Complete specs have dataset and baseline requirements or typed gaps."],
                procedure="Static experiment-specification inspection.",
                checks_performed=checks,
                checks_unavailable=[],
                findings=["Experiment specification inspected; not executed."],
                contradictions=[],
                assumptions=list(spec.get("assumptions") or []),
                limitations=list(spec.get("limitations") or []),
                confidence_rationale="Completeness is structural, not empirical success.",
                outcome=outcome,
                follow_up_actions=(
                    [{"action": "revise_experiment_design", "experiment_id": spec.get("experiment_id")}]
                    if outcome != VERIFIED_WITHIN_SCOPE
                    else []
                ),
                verifier_type="deterministic_local_check",
                independence=classify_independence(verifier_type="deterministic_local_check", deterministic=True),
                target_version=spec.get("version"),
            )
        )
    for evaluation in evaluations or []:
        if not isinstance(evaluation, dict):
            continue
        evidence_class = evaluation.get("evidence_class") or evaluation.get("label")
        checks = [
            {
                "check": "evidence_class_labelled",
                "passed": evidence_class in {"evaluated_fixture_only", "evaluated_with_existing_evidence"},
                "detail": evidence_class,
            },
            {"check": "not_live_execution", "passed": evaluation.get("executed") is not True, "detail": None},
        ]
        records.append(
            build_verification_record(
                target_id=str(evaluation.get("experiment_id") or evaluation.get("result_fingerprint") or "evaluation"),
                target_type="evaluation_result",
                target_fingerprint=evaluation.get("result_fingerprint"),
                claims_under_review=[f"evaluation:{evidence_class}"],
                verification_questions=["Is the evaluation labelled fixture/existing-evidence and non-executed?"],
                acceptance_criteria=["Fixture/existing-evidence labels required; executed must be false."],
                procedure="Static evaluation-result labelling check.",
                checks_performed=checks,
                checks_unavailable=[],
                findings=[f"Evidence class={evidence_class}."],
                contradictions=[],
                assumptions=[],
                limitations=["Fixture metrics are not live experiment results."],
                confidence_rationale="Label and executed-flag inspection only.",
                outcome=VERIFIED_WITHIN_SCOPE
                if evaluation.get("executed") is not True
                and evidence_class in {"evaluated_fixture_only", "evaluated_with_existing_evidence"}
                else NOT_VERIFIED,
                follow_up_actions=[],
                verifier_type="deterministic_local_check",
                independence=classify_independence(verifier_type="deterministic_local_check", deterministic=True),
            )
        )
    for comparison in comparisons or []:
        if not isinstance(comparison, dict):
            continue
        outcome = VERIFIED_WITHIN_SCOPE
        findings = [f"Comparison status={comparison.get('overall_status')}."]
        if comparison.get("overall_winner") is not None or comparison.get("significance_claimed") is True:
            outcome = CONTRADICTED
            findings.append("Unsupported winner or significance claim present.")
        records.append(
            build_verification_record(
                target_id=str(comparison.get("comparison_fingerprint") or "comparison"),
                target_type="comparison_result",
                target_fingerprint=comparison.get("comparison_fingerprint"),
                claims_under_review=["candidate comparison"],
                verification_questions=["Does the comparison avoid unsupported winners/significance?"],
                acceptance_criteria=["overall_winner is null; significance_claimed is false."],
                procedure="Static comparison integrity check.",
                checks_performed=[
                    {
                        "check": "no_forced_winner",
                        "passed": comparison.get("overall_winner") is None,
                        "detail": comparison.get("overall_status"),
                    }
                ],
                checks_unavailable=[],
                findings=findings,
                contradictions=[] if outcome != CONTRADICTED else findings[1:],
                assumptions=[],
                limitations=list(comparison.get("limitations") or []),
                confidence_rationale="Structural comparison integrity only.",
                outcome=outcome,
                follow_up_actions=[],
                verifier_type="deterministic_local_check",
                independence=classify_independence(verifier_type="deterministic_local_check", deterministic=True),
            )
        )
    return records
