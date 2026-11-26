"""NMD-02: structured method artifacts from hypotheses (inert; no code execution)."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def construct_method_artifact(
    hypothesis: dict[str, Any],
    *,
    method_id: str | None = None,
    baselines: list[dict[str, Any]] | None = None,
    evaluation_criteria: list[Any] | None = None,
    required_capabilities: list[str] | None = None,
) -> dict[str, Any]:
    """Turn a hypothesis candidate into a domain-neutral method specification.

    Pseudocode is inert. Generated code is not executed. Experiment budget stays zero.
    """
    record = hypothesis.get("record") if isinstance(hypothesis.get("record"), dict) else hypothesis
    hypothesis_id = str(hypothesis.get("hypothesis_id") or record.get("hypothesis_id") or "hypothesis-unknown")
    method_id = method_id or f"method-from-{hypothesis_id}"
    equation = record.get("equation") if isinstance(record.get("equation"), dict) else hypothesis.get("mathematical_formulation")
    expression = None
    symbols = []
    derivation_status = "not_a_derivation"
    if isinstance(equation, dict):
        expression = equation.get("expression")
        symbols = list(equation.get("symbols") or [])
        derivation_status = "proposed_expression_only"
    steps = [
        "State the problem formulation implied by the hypothesis.",
        f"Apply proposed mechanism: {hypothesis.get('proposed_mechanism') or record.get('proposed_method')}.",
        "Record assumptions and failure conditions before any evaluation.",
        "Compare against declared baselines when present.",
        "Hand to deterministic evaluation; do not execute generated code.",
    ]
    body: dict[str, Any] = {
        "kind": "nmd_method_artifact",
        "method_id": method_id,
        "parent_hypothesis_id": hypothesis_id,
        "method_name": str(hypothesis.get("proposed_mechanism") or record.get("proposed_method") or method_id),
        "problem_formulation": str(hypothesis.get("statement") or record.get("hypothesis") or ""),
        "mathematical_definition": {
            "expression": expression,
            "symbols": symbols,
            "status": derivation_status,
            "note": "Expression is preserved as proposed text; not a formal proof.",
        },
        "pseudocode": steps,
        "pseudocode_executable": False,
        "inputs": list((record.get("variables") or {}).get("independent") or [])
        + list((record.get("variables") or {}).get("controlled") or []),
        "outputs": list((record.get("variables") or {}).get("dependent") or []),
        "required_assumptions": list(hypothesis.get("assumptions") or record.get("assumptions") or []),
        "algorithm_steps": steps,
        "complexity_analysis": None,
        "complexity_note": "Complexity is not claimed without a supported derivation.",
        "expected_advantages": list(hypothesis.get("testable_predictions") or record.get("predictions") or [])[:3],
        "known_limitations": list(hypothesis.get("known_limitations") or [])
        + ["Method construction does not imply automatic code execution."],
        "failure_conditions": list(hypothesis.get("failure_conditions") or record.get("failure_conditions") or []),
        "required_capabilities": list(required_capabilities or ["method_development"]),
        "evaluation_criteria": list(evaluation_criteria or hypothesis.get("required_evaluation") or []),
        "baselines": list(baselines or []),
        "reproducibility": {
            "determinism": "unspecified",
            "recorded": ["parent_hypothesis_id", "candidate_fingerprint", "assumptions"],
            "experiment_execution_budget": 0,
        },
        "provenance": {
            "parent_hypothesis_id": hypothesis_id,
            "parent_fingerprint": hypothesis.get("fingerprint"),
            "source": "nmd_methods.construct_method_artifact",
        },
        "discovery_claim": False,
        "ready_for_code_execution": False,
    }
    body["candidate_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "candidate_fingerprint"}
    )
    return body


def method_seed_from_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    """A caller-seed shaped payload for the existing method-development engine when representation allows."""
    return {
        "payload": {
            "method_id": artifact.get("method_id"),
            "name": artifact.get("method_name"),
            "formulation": artifact.get("problem_formulation"),
            "steps": artifact.get("algorithm_steps"),
            "expression": (artifact.get("mathematical_definition") or {}).get("expression"),
        },
        "rationale": f"Constructed from hypothesis {artifact.get('parent_hypothesis_id')}; not model-executed code.",
        "origin": "generated",
        "source": "nmd_method_artifact",
    }
