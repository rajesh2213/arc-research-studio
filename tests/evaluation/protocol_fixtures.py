"""SYNTHETIC TEST FIXTURES for the evaluation-protocol tooling.

Nothing here is a real preregistration, held-out set, attestation or reference verification. Every object is marked
``synthetic`` and the tooling refuses it unless a test passes ``allow_synthetic=True``. The people named are
placeholders, the held-out tasks are invented for the tests, and the "verified" values are not claims about any source.
"""

from __future__ import annotations

import copy
from typing import Any

from evaluation.discovery_protocol import (
    Attestation,
    EvaluationProtocol,
    HeldOutSet,
    ReferenceVerification,
    code_fingerprints,
)
from science.d3_problem_set import FROZEN, load_problem_set
from science.independent_validation import canonical_fingerprint

TEST_TASKS = [
    {"family": "sort", "size": 5, "max_comparisons": 9},
    {"family": "select", "size": 6, "rank": 4},
    {"family": "min_max", "size": 5, "max_comparisons": 8},
    {"family": "merge", "size": 5, "split": 1},
]
HELD_OUT_FINGERPRINT = canonical_fingerprint({"synthetic_test_fixture": TEST_TASKS})


def protocol_data(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "protocol_id": "test-fixture-protocol",
        "protocol_version": "1.0.0",
        "status": "complete",
        "synthetic": True,
        "objective": "SYNTHETIC TEST FIXTURE: exercises the protocol tooling only.",
        "hypotheses": [
            {"hypothesis_id": "H1", "statement": "Fixture: no contradictions.", "metric_id": "contradictions", "threshold_id": "T1"},
            {"hypothesis_id": "H2", "statement": "Fixture: selection rate.", "metric_id": "selection_rate", "threshold_id": "T2"},
        ],
        "questions": ["Fixture question."],
        "scope": {"capability": "comparison_program", "domain": "computer_science", "families": ["sort", "select", "min_max", "merge"], "sizes": [2, 3, 4, 5, 6]},
        "development": {
            "dataset_id": "d3-development",
            "dataset_version": "1.0.0",
            "fingerprint": FROZEN["1.0.0"]["fingerprint"],
            "baseline_result_fingerprint": "0" * 64,
            "use": "provenance_and_leakage_audit_only",
        },
        "code": {"files": code_fingerprints(), "generator": {"name": "scripted_comparison_generator", "version": "d3.0"}, "capability_version": "d3.0", "evaluator": "fixture"},
        "generation": {
            "generator": "scripted_comparison_generator",
            "strategies": ["greedy_minimax"],
            "method_budget": {"max_candidates": 10, "max_revisions": 4, "max_depth": 2},
            "random_seeds": [],
            "randomness": "none",
            "model_used": False,
        },
        "comparison": {
            "baselines": "declared_per_problem_as_data",
            "selection_rule": "fixture",
            "primary_measure": "worst_case_comparisons",
            "tie_breaks": ["mean_comparisons", "program_size"],
            "resolution": 1e-9,
            "criterion": "fixture",
        },
        "metrics": [
            {"metric_id": "selection_rate", "role": "primary", "kind": "rate", "better": "higher", "calculation": "generated_selection_rate", "definition": "fixture", "scored_against": "baselines"},
            {"metric_id": "optimum_rate", "role": "secondary", "kind": "rate", "better": "higher", "calculation": "verified_optimum_rate", "definition": "fixture", "scored_against": "verified_external_reference"},
            {"metric_id": "contradictions", "role": "primary", "kind": "count", "better": "lower", "calculation": "evaluator_contradictions", "definition": "fixture", "scored_against": "exhaustive_check_and_derived_bounds"},
            {"metric_id": "cases", "role": "secondary", "kind": "count", "better": "lower", "calculation": "case_counts", "definition": "fixture", "scored_against": "none"},
        ],
        "thresholds": [
            {"threshold_id": "T1", "metric_id": "contradictions", "comparator": "<=", "value": 0, "status": "set", "rationale": "fixture"},
            {"threshold_id": "T2", "metric_id": "selection_rate", "comparator": ">=", "value": 0.5, "status": "set", "rationale": "fixture value, not a recommendation"},
        ],
        "case_rules": [
            {"case": "failed", "treatment": "in_denominator_not_success"},
            {"case": "blocked", "treatment": "in_denominator_not_success"},
            {"case": "tied", "treatment": "in_denominator_not_success"},
            {"case": "inconclusive", "treatment": "in_denominator_not_success"},
            {"case": "unsupported", "treatment": "excluded_from_denominator_with_reason"},
            {"case": "excluded", "treatment": "excluded_from_denominator_with_reason"},
        ],
        "correctness_requirements": ["fixture"],
        "independence_requirements": ["fixture"],
        "reference_policy": {
            "ground_truth": ["verified_external_reference"],
            "validity_floors": ["arc_derived_lower_bound"],
            "unverified_citations": "reported_only",
            "verification_required_for": ["held_out_scored_references"],
        },
        "held_out": {"dataset_id": "test-fixture-heldout", "dataset_version": "1.0.0", "fingerprint": HELD_OUT_FINGERPRINT},
        "held_out_requirements": {
            "required_attestations": ["authorship", "independent_verification", "access_control", "evaluation_authorization"],
            "excluded_attesters": ["coding assistant", "ARC"],
            "leakage_rule": "no_task_identical_to_a_development_task",
            "access_rule": "fixture",
        },
        "execution": {
            "permitted_operations": ["in_process_program_interpretation"],
            "network": False,
            "model_calls": False,
            "code_execution": False,
            "database": False,
            "experiment_execution_budget": 0,
            "max_wall_seconds_per_problem": 60,
        },
        "analysis": {"planned_analysis": ["fixture"], "report_format": ["fixture"], "permitted_deviations": ["documented infrastructure interruption"], "forbidden": ["fixture"]},
        "decisions": [],
        "change_record": [{"version": "1.0.0", "date": "2026-10-26", "change": "fixture", "reason": "fixture"}],
    }
    data.update(copy.deepcopy(changes))
    return data


def protocol(**changes: Any) -> EvaluationProtocol:
    return EvaluationProtocol.model_validate(protocol_data(**changes))


def held_out(**changes: Any) -> HeldOutSet:
    data = {
        "dataset_id": "test-fixture-heldout",
        "dataset_version": "1.0.0",
        "fingerprint": HELD_OUT_FINGERPRINT,
        "kind": "held_out",
        "synthetic": True,
        "tasks": copy.deepcopy(TEST_TASKS),
        "references": [{"reference_id": "fixture-ref-1", "value": 7, "origin": "published", "scored": True}],
    }
    data.update(changes)
    return HeldOutSet.model_validate(data)


def verifications() -> list[ReferenceVerification]:
    return [
        ReferenceVerification(
            reference_id="fixture-ref-1", value=7, source_id="fixture-source", locator="fixture", verified_by="Fixture Verifier",
            method="checked_against_source_text", evidence_reference="fixture", synthetic=True,
        )
    ]


def attestations(record_fingerprint: str, *, verifier: str = "Fixture Verifier") -> list[Attestation]:
    common = {"role": "fixture", "statement": "SYNTHETIC TEST FIXTURE", "date": "2026-10-26", "evidence_reference": "fixture", "synthetic": True}
    return [
        Attestation(kind="authorship", attester="Fixture Author", subject_fingerprint=HELD_OUT_FINGERPRINT, **common),
        Attestation(kind="independent_verification", attester=verifier, subject_fingerprint=HELD_OUT_FINGERPRINT, **common),
        Attestation(kind="access_control", attester="Fixture Custodian", subject_fingerprint=HELD_OUT_FINGERPRINT, **common),
        Attestation(kind="evaluation_authorization", attester="Fixture Owner", subject_fingerprint=record_fingerprint, **common),
    ]


def development_task() -> dict[str, Any]:
    return dict(load_problem_set().problems[0].task)
