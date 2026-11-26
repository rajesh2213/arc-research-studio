"""Intervention intents and lineage node contracts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

INTERVENTION_INTENTS = frozenset(
    {
        "revise_hypothesis",
        "change_parameter",
        "focus_source",
        "request_experiment",
        "challenge_claim",
        "spawn_branch",
        "cancel_subtree",
        "answer_clarification",
                                                     
        "replace_step",
        "skip_step",
        "insert_step",
        "reroute_to_registered_op",
        "downgrade_to_l1",
        "raise_budget",
        "revise_tail",
    }
)

InterventionIntent = Literal[
    "revise_hypothesis",
    "change_parameter",
    "focus_source",
    "request_experiment",
    "challenge_claim",
    "spawn_branch",
    "cancel_subtree",
    "answer_clarification",
    "replace_step",
    "skip_step",
    "insert_step",
    "reroute_to_registered_op",
    "downgrade_to_l1",
    "raise_budget",
    "revise_tail",
]

SESSION_TWEAK_INTENTS = frozenset(
    {
        "replace_step",
        "skip_step",
        "insert_step",
        "reroute_to_registered_op",
        "downgrade_to_l1",
        "raise_budget",
        "change_parameter",
        "revise_tail",
    }
)

                                                                  
LINEAGE_STAGES = (
    "intake",
    "plan",
    "gather",
    "evidence",
    "hypothesis",
    "experiment",
    "synthesis",
    "report",
    "assess",
)

                                                                             
_INVALIDATE_FROM: dict[str, str | None] = {
    "revise_hypothesis": "hypothesis",
    "change_parameter": "experiment",
    "focus_source": "gather",
    "request_experiment": None,                             
    "challenge_claim": "synthesis",
    "spawn_branch": None,                                    
    "cancel_subtree": None,                     
    "answer_clarification": None,
    "replace_step": "experiment",
    "skip_step": "experiment",
    "insert_step": "experiment",
    "reroute_to_registered_op": "experiment",
    "downgrade_to_l1": "experiment",
    "raise_budget": None,
    "revise_tail": "experiment",
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class InterventionSpec(_Model):
    intent: InterventionIntent
    note: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


def invalidate_from_stage(intent: str) -> str | None:
    if intent not in INTERVENTION_INTENTS:
        raise ValueError(f"unknown intervention intent: {intent}")
    return _INVALIDATE_FROM[intent]


def stages_invalidated_by(intent: str) -> list[str]:
    start = invalidate_from_stage(intent)
    if start is None:
        return []
    index = LINEAGE_STAGES.index(start)
    return list(LINEAGE_STAGES[index:])


def stages_preserved_by(intent: str) -> list[str]:
    doomed = set(stages_invalidated_by(intent))
    return [stage for stage in LINEAGE_STAGES if stage not in doomed]
