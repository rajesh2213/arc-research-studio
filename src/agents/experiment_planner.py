"""Deterministic experiment planning.

``plan_experiment`` copies a validated hypothesis into an ``ExperimentSpec``
using the registered research-eval development split and the retrieval modes
already implemented in ARC. It does not call a model, read a prompt, or run
the comparison. A returned spec is a plan, not an executed result.
"""

from __future__ import annotations

from agents.research_schemas import ExperimentSpec, Hypothesis


def plan_experiment(hypothesis: Hypothesis) -> ExperimentSpec:
    """Build one offline retrieval comparison for ``hypothesis``."""
    if not isinstance(hypothesis, Hypothesis):
        raise ValueError("hypothesis must be a Hypothesis")
    return ExperimentSpec.model_validate(
        {
            "hypothesis": hypothesis.hypothesis,
            "objective": hypothesis.hypothesis,
            "dataset_id": "research_eval",
            "split": "development",
            "baseline": {"name": "bm25", "parameters": {"final_k": 5}},
            "candidate": {
                "name": "hybrid_rrf_rerank",
                "parameters": {
                    "final_k": 5,
                    "pre_fusion_k": 30,
                    "rerank_pool": 20,
                    "k0": 60,
                    "bm25_weight": 1.0,
                    "vector_weight": 1.0,
                    "expand": False,
                },
            },
            "variables": hypothesis.variables.model_dump(),
            "metrics": ["recall_at_k", "precision_at_k", "reciprocal_rank"],
            "seed": 0,
            "expected_outputs": ["retrieved_ids", "metric_summary"],
            "comparison": "Compare the candidate with the baseline on the listed metrics.",
            "constraints": {
                "network_access": False,
                "code_execution": "none",
                "live_model": False,
                "max_queries": 32,
            },
            "evidence_references": list(hypothesis.evidence_references),
        }
    )


def validate_experiment_spec(spec: ExperimentSpec, hypothesis: Hypothesis) -> ExperimentSpec:
    """Reject a spec that does not refer to this hypothesis and its evidence.

    The spec must already have passed ``ExperimentSpec`` validation.
    """
    if not isinstance(spec, ExperimentSpec) or not isinstance(hypothesis, Hypothesis):
        raise ValueError("spec and hypothesis are required")
    if spec.hypothesis != hypothesis.hypothesis:
        raise ValueError("Incompatible hypothesis reference")
    if spec.variables.model_dump() != hypothesis.variables.model_dump():
        raise ValueError("Incompatible hypothesis reference")
    if any(reference not in hypothesis.evidence_references for reference in spec.evidence_references):
        raise ValueError("Incompatible hypothesis reference")
    return spec
