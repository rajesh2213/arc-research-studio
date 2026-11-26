"""Relate a hypothesis's proposed method to what ARC can run.

``propose_method`` is deterministic and calls no model. It matches the method
against registered operations and retrieval modes by exact name only. A method
that matches nothing stays a typed proposal with unknowns, required evidence,
falsification conditions, validation requirements, and a recovery path. Nothing
here generates, registers, approves, or runs code.
"""

from __future__ import annotations

import re
from typing import Any

from agents.experiment_registry import METHODS
from agents.research_schemas import METHOD_PROPOSAL_VERSION, Hypothesis, MethodProposal, MethodRecoveryStep
from science.experiment_templates import TEMPLATES
from science.operation_contract import CONTRACTS_BY_OPERATION

_TEMPLATES = {template["operation"]: template for template in TEMPLATES.values()}
_RETRIEVAL_NAMES = frozenset(METHODS) - {"vector"}
_IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)+")
_NOT_EVIDENCE = "Running an implementation would not by itself make it scientifically valid."


def propose_method(
    hypothesis: Hypothesis,
    *,
    plan: dict[str, Any] | None = None,
    critique: dict[str, Any] | None = None,
    domains: frozenset[str] = frozenset(),
) -> MethodProposal:
    """Classify ``hypothesis.proposed_method`` and describe what is still needed to test it."""
    if not isinstance(hypothesis, Hypothesis):
        raise ValueError("hypothesis must be a Hypothesis")
    method = hypothesis.proposed_method
    independent = ", ".join(hypothesis.variables.independent)
    unknowns = [f"How {name} responds to {independent}" for name in hypothesis.variables.dependent]
    required = _texts((plan or {}).get("required_evidence"))
    baselines = _texts(
        item.get("baseline") for item in (critique or {}).get("missing_baselines") or [] if isinstance(item, dict)
    )
    issues = _issues(hypothesis)
    fields: dict[str, Any] = {
        "version": METHOD_PROPOSAL_VERSION,
        "method": method,
        "predictions": list(hypothesis.predictions),
        "falsification": list(hypothesis.failure_conditions),
        "assumptions": list(hypothesis.assumptions),
        "baselines": baselines,
        "issues": issues,
    }

    template = _TEMPLATES.get(method)
    if template is not None:
        domain = CONTRACTS_BY_OPERATION[method].domain
        enabled = domain in domains
        recovery = [] if enabled else [
            MethodRecoveryStep(
                action="enable_domain",
                description=f"An operator must enable {domain} computation for this run.",
                requires_human=True,
            )
        ]
        fields.update(
            capability="registered_operation",
            operation=method,
            domain=domain,
            status="executable" if enabled else "not_enabled",
            unknowns=unknowns,
            required_evidence=required or [f"Evidence bearing on: {hypothesis.hypothesis}"],
            validation_requirements=[
                "The independent audit must match the computation.",
                f"Evaluation against the {template['template_id']} template baseline and tolerances.",
            ],
            recovery=recovery,
            limitations=[
                *[f"Model assumption: {text}" for text in template["assumptions"]],
                "A computed result is not empirical support.",
            ],
        )
    elif names_retrieval_mode(method):
        fields.update(
            capability="registered_retrieval_comparison",
            status="specified_not_executed",
            unknowns=unknowns,
            required_evidence=required or [f"Evidence bearing on: {hypothesis.hypothesis}"],
            validation_requirements=[
                "Compare the candidate with the baseline on the registered development split.",
                "The development split is not held out, so a result there is not held-out evidence.",
            ],
            recovery=[
                MethodRecoveryStep(
                    action="human_review",
                    description="Experiment execution needs approval, and this run's experiment budget is 0.",
                    requires_human=True,
                )
            ],
            limitations=["The retrieval comparison is specified but not executed."],
        )
    else:
        baseline_text = "; ".join(baselines) if baselines else "none named by the critique; one must be chosen"
        limitations = ["The method is a proposal. It was not validated, executed, or registered.", _NOT_EVIDENCE]
        if _IDENTIFIER.fullmatch(method):
            limitations.append(f"{method} reads as an operation name, but no such operation is registered.")
        limitations.append("No registered experiment tests this method, so the plan attaches none.")
        fields.update(
            capability="unregistered",
            status="proposed",
            unknowns=[*unknowns, "No registered operation implements this method, so nothing was computed or measured."],
            required_evidence=[*required, f"A source that describes or evaluates the method: {method}"],
            validation_requirements=[
                "Agreement with a hand-derived or published reference case.",
                f"Comparison against a baseline ({baseline_text}).",
                *[f"A test of the failure condition: {text}" for text in hypothesis.failure_conditions],
            ],
            recovery=[
                MethodRecoveryStep(
                    action="retrieve_method_evidence",
                    description=f"Retrieve sources that describe or evaluate the method: {method}",
                    requires_human=False,
                ),
                MethodRecoveryStep(
                    action="specify_operation_contract",
                    description=(
                        "Write an operation contract (inputs, units, outputs, assumptions, failure modes) "
                        "with a hand-checked reference case. Generated code is neither registered nor run."
                    ),
                    requires_human=True,
                ),
                MethodRecoveryStep(
                    action="validate_against_baseline",
                    description=f"Validate the implementation against a baseline ({baseline_text}).",
                    requires_human=True,
                ),
                MethodRecoveryStep(
                    action="human_review",
                    description="A reviewer must accept the operation before it can be registered as trusted.",
                    requires_human=True,
                ),
            ],
            limitations=limitations,
        )

    if issues:
        fields["status"] = "invalid"
        fields["recovery"] = [
            MethodRecoveryStep(
                action="revise_hypothesis",
                description="Revise the hypothesis so that its predictions and failure conditions differ.",
                requires_human=False,
            ),
            *fields["recovery"],
        ]
    fields["approval_required"] = fields["status"] != "executable"
    return MethodProposal(**fields)


def _issues(hypothesis: Hypothesis) -> list[str]:
    predictions = {_normal(text) for text in hypothesis.predictions}
    overlap = [text for text in hypothesis.failure_conditions if _normal(text) in predictions]
    return [f"The failure condition repeats a prediction, so it cannot falsify it: {text}" for text in overlap]


def names_retrieval_mode(method: str) -> bool:
    """Whether ``method`` names a registered retrieval mode, the only thing the retrieval experiment compares."""
    tokens = set(re.findall(r"[a-z0-9_]+", method.lower()))
    return bool(tokens & _RETRIEVAL_NAMES) or ("vector" in tokens and "retrieval" in tokens)


def _normal(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def _texts(values: Any) -> list[str]:
    return [value.strip() for value in values or [] if isinstance(value, str) and value.strip()]
