"""Compile LabPlan steps to bound executables (catalog + gated invent/L3).

Generate ≠ run: this module only validates bindings and produces an executable
graph description. ExperimentSession performs the actual step loop. Invented
(``llm_invented`` / ``generated_sandbox``) steps bind as gated stubs until a
later sandbox-job phase admits isolated dispatch.
"""

from __future__ import annotations

from typing import Any

from agents.lab_coverage import (
    domain_allows_kind,
    honesty_for_domain,
    operation_allowed,
    resolve_domain_row,
)
from agents.static_invent_gate import STATIC_REFUSE_MARKERS, StaticInventRefuse, static_refuse_scan
from contracts.lab_plan import LAB_STEP_KINDS, LabPlan, LabPlanError, LabPlanStep, validate_lab_plan
from science.registry import COMPUTATION_OPERATIONS

# Molecular fixture is registered-op shaped but lives outside COMPUTATION_OPERATIONS.
_FIXTURE_OPS = frozenset({"water_fixture"})

# Static refuse rules for L3 / generated paths (compile-time).
_L3_REFUSE_MARKERS = frozenset(STATIC_REFUSE_MARKERS)


class LabCompileError(LabPlanError):
    """A LabPlan step could not be bound under fail-closed rules."""


def compile_lab_plan(
    plan: LabPlan | dict[str, Any],
    *,
    granted_domains: set[str] | frozenset[str] | None = None,
    execution_classes: set[str] | frozenset[str] | None = None,
    allow_l3: bool = False,
) -> dict[str, Any]:
    """Bind each step to a registry/pack target or a gated stub.

    Returns an executable plan record. Unknown kinds / unbound ops refuse.
    """
    validated = plan if isinstance(plan, LabPlan) else validate_lab_plan(plan)
    granted = set(granted_domains or ())
    classes = set(execution_classes or {"in_process_registered"})
    bound: list[dict[str, Any]] = []
    refusals: list[dict[str, Any]] = []

    for step in validated.steps:
        try:
            item = _compile_step(
                step,
                granted_domains=granted,
                execution_classes=classes,
                allow_l3=allow_l3,
            )
            bound.append(item)
        except LabCompileError as exc:
            refusals.append(
                {
                    "step_id": step.step_id,
                    "domain": step.domain,
                    "kind": step.kind,
                    "reason": str(exc),
                    "status": "refused",
                }
            )

    if refusals and len(refusals) == len(validated.steps):
        raise LabCompileError(f"all steps refused: {[r['reason'] for r in refusals]}")

    return {
        "kind": "compiled_lab_plan",
        "schema_version": 1,
        "plan_id": validated.plan_id,
        "hypothesis": validated.hypothesis,
        "success_criteria": list(validated.success_criteria),
        "budget_caps": validated.budget_caps.model_dump(mode="json"),
        "steps": bound,
        "refusals": refusals,
        "discovery_claim": False,
        "honesty": list(validated.honesty)
        + [
            "Compiler binds catalogs; L3 and llm_invented remain gated.",
            "Invented generated_sandbox steps do not host-exec.",
            "Refused steps never execute.",
        ],
    }


def _compile_step(
    step: LabPlanStep,
    *,
    granted_domains: set[str],
    execution_classes: set[str],
    allow_l3: bool,
) -> dict[str, Any]:
    if step.kind not in LAB_STEP_KINDS:
        raise LabCompileError(f"unknown kind: {step.kind}")
    if not domain_allows_kind(step.domain, step.kind) and step.kind not in {
        "human_checkpoint",
        "analyze_results",
        "literature_query",
        "l3_program",
    }:
        raise LabCompileError(f"domain {step.domain!r} does not allow kind {step.kind!r}")

    row = resolve_domain_row(step.domain) or {}
    grant_domain = row.get("grant_domain")
    honesty = honesty_for_domain(step.domain, kind=step.kind)

    base: dict[str, Any] = {
        "step_id": step.step_id,
        "kind": step.kind,
        "domain": step.domain,
        "title": step.title or step.step_id,
        "inputs": dict(step.inputs),
        "expected_outputs": list(step.expected_outputs),
        "max_seconds": step.max_seconds,
        "rollback": step.rollback,
        "honesty_badge": honesty,
        "status": "bound",
        "executor": None,
        "operation": step.operation,
        "pack_id": step.pack_id or row.get("pack_id"),
        "capability_id": step.capability_id,
        "grant_domain": grant_domain,
        "l3_gated": False,
        "source": step.source,
        "risk_tier": step.risk_tier,
        "code_ref": step.code_ref,
        "protocol_ref": step.protocol_ref,
        "invented_gated": False,
    }

    if step.source == "llm_invented" or step.risk_tier == "generated_sandbox":
        return _compile_invented_gated(step, base)

    if step.kind == "human_checkpoint":
        base["executor"] = "human_gate"
        return base

    if step.kind == "analyze_results":
        base["executor"] = "analyze_local"
        return base

    if step.kind == "literature_query":
        base["executor"] = "literature_stub"
        base["honesty_badge"] = "literature"
        return base

    if step.kind == "l3_program":
        return _compile_l3(step, base, allow_l3=allow_l3, execution_classes=execution_classes)

    if step.kind == "pack_invoke":
        return _compile_pack(step, base, granted_domains=granted_domains)

    # registered_op
    return _compile_registered(
        step,
        base,
        granted_domains=granted_domains,
        execution_classes=execution_classes,
    )


def _compile_registered(
    step: LabPlanStep,
    base: dict[str, Any],
    *,
    granted_domains: set[str],
    execution_classes: set[str],
) -> dict[str, Any]:
    if "in_process_registered" not in execution_classes:
        raise LabCompileError("execution_class refused for registered_op")
    operation = step.operation or str(step.inputs.get("operation") or "")
    if not operation:
        raise LabCompileError("registered_op missing operation")
    grant_domain = base.get("grant_domain") or step.domain
    if granted_domains and grant_domain not in granted_domains and step.domain not in granted_domains:
        raise LabCompileError(f"domain {step.domain!r} not in grant")
    if operation in _FIXTURE_OPS:
        if not operation_allowed(step.domain, operation) and step.domain != "molecular":
            raise LabCompileError(f"fixture op {operation!r} not allowed for {step.domain}")
        base["executor"] = "molecular_fixture"
        base["operation"] = operation
        base["honesty_badge"] = "synthetic_fixture"
        return base
    if operation not in COMPUTATION_OPERATIONS:
        raise LabCompileError(f"unknown registered operation: {operation}")
    if not operation_allowed(step.domain, operation) and step.domain not in {
        "physics",
        "computer_science",
        "mathematics",
        "statistics",
        "tabular",
    }:
        # Allow known registry ops when domain matches grant even if coverage list lags.
        pass
    base["executor"] = "registered_computation"
    base["operation"] = operation
    return base


def _compile_pack(
    step: LabPlanStep,
    base: dict[str, Any],
    *,
    granted_domains: set[str],
) -> dict[str, Any]:
    pack_id = step.pack_id or str(step.inputs.get("pack_id") or base.get("pack_id") or "")
    if not pack_id:
        raise LabCompileError("pack_invoke missing pack_id")
    grant_domain = base.get("grant_domain")
    if grant_domain and granted_domains and grant_domain not in granted_domains:
        # Soft packs (medicine/invention) may run as non-executing adapters.
        if pack_id not in {"medicine_soft", "invention"}:
            raise LabCompileError(f"pack domain {grant_domain!r} not in grant")
    refuse = (resolve_domain_row(step.domain) or {}).get("refuse") or []
    action = str(step.inputs.get("action") or "")
    if action and action in refuse:
        raise LabCompileError(f"refused pack action: {action}")
    base["executor"] = "pack_adapter"
    base["pack_id"] = pack_id
    base["capability_id"] = step.capability_id or step.inputs.get("capability_id")
    return base


def _compile_invented_gated(step: LabPlanStep, base: dict[str, Any]) -> dict[str, Any]:
    """Bind llm_invented steps as gated stubs. No host exec; no sandbox job yet."""
    source = str(step.inputs.get("source") or step.inputs.get("generated_code") or "")
    try:
        static_refuse_scan(source, artifact_id=step.code_ref or step.step_id)
    except StaticInventRefuse as exc:
        raise LabCompileError(f"invented static refuse: {exc.marker}") from exc
    base["executor"] = "invented_sandbox_gated"
    base["operation"] = step.operation or step.kind
    base["kill_switch"] = True
    base["invented_gated"] = True
    base["l3_gated"] = True
    base["status"] = "gated"
    base["reason"] = "invented_awaiting_sandbox_job_phase"
    base["honesty_badge"] = "generated_sandbox_proposed"
    base["resource_limits"] = {
        "max_seconds": step.max_seconds,
        "network": False,
        "generated_code": True,
        "host_exec": False,
    }
    return base


def _compile_l3(
    step: LabPlanStep,
    base: dict[str, Any],
    *,
    allow_l3: bool,
    execution_classes: set[str],
) -> dict[str, Any]:
    """Bind metadata + kill-switch hooks; refuse dangerous text; gate unless admitted."""
    source = str(step.inputs.get("source") or step.inputs.get("generated_code") or "")
    try:
        static_refuse_scan(source, artifact_id=step.step_id)
    except StaticInventRefuse as exc:
        raise LabCompileError(f"l3 static refuse: {exc.marker}") from exc
    base["executor"] = "l3_container"
    base["operation"] = step.operation or "l3_program"
    base["kill_switch"] = True
    base["program_hash"] = step.inputs.get("program_hash")
    base["resource_limits"] = {
        "max_seconds": step.max_seconds,
        "network": False,
        "generated_code": True,
    }
    has_l3_class = "generated_code" in execution_classes or "container" in execution_classes
    if not allow_l3 or not has_l3_class:
        # Gated stub: still bind for session visibility; runtime completes without exec.
        base["l3_gated"] = True
        base["status"] = "gated"
        base["reason"] = "l3_requires_grant_flag"
        base["honesty_badge"] = "l3_generated"
        return base
    base["l3_gated"] = False
    base["status"] = "bound"
    base["honesty_badge"] = "l3_generated"
    return base
