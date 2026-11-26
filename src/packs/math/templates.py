"""L1 experiment templates for the mathematics pack ()."""

from __future__ import annotations

from typing import Any

from science.independent_validation import canonical_fingerprint


def math_relation_l1_specification(
    *,
    experiment_id: str = "math-relation-001",
    equation: str = "(x + y)^2 = x^2 + 2*x*y + y^2",
) -> dict[str, Any]:
    computation_request = {
        "equation": equation,
        "prefer_sympy": True,
        "sample_count": 3,
        "request_id": "calc-mathpack001",
    }
    body: dict[str, Any] = {
        "kind": "exp_experiment_specification",
        "experiment_id": experiment_id,
        "version": 1,
        "complete": True,
        "missing_information": [],
        "execution_class": "in_process_registered",
        "execution_level": "L1",
        "operation": "math:check_relation",
        "registered_operation": "math:check_relation",
        "computation_request": computation_request,
        "dataset_requirements": {
            "available": True,
            "dataset_id": "fixture:math_symbol_ranges",
            "version": "1",
            "provenance": {"source": "math_pack_declared_ranges"},
            "fingerprint": "fixture-math-ranges-1",
        },
        "baselines": [],
        "metrics": ["dimensional_valid", "difference_is_zero", "counterexample_status"],
        "required_capabilities": ["math:check_relation", "registered_operations:mathematics"],
        "data_split": {"seed": 0, "kind": "none"},
        "ablation_requirements": [],
        "limitations": [
            "C1 subset + optional SymPy AST bridge only; not a general CAS or theorem prover.",
            "Numeric sampling does not prove identities.",
        ],
        "question": f"Does the relation hold under dimensional/symbolic/numeric tool checks? {equation}",
    }
    body["specification_fingerprint"] = canonical_fingerprint(
        {key: value for key, value in body.items() if key != "specification_fingerprint"}
    )
    return body


def pack_experiment_templates() -> list[dict[str, Any]]:
    return [
        {
            "template_id": "math.c1_symbolic.l1",
            "operation": "registered_operations:mathematics",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
        },
        {
            "template_id": "math.relation_check.l1",
            "operation": "math:check_relation",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "specification": math_relation_l1_specification(),
        },
        {
            "template_id": "math.investigate_relation.l1",
            "operation": "math:investigate_relation",
            "execution_level": "L1",
            "execution_class": "in_process_registered",
            "payload_example": {
                "idea": "Check the binomial square identity (x+y)^2",
                "prefer_sympy": True,
            },
        },
    ]
