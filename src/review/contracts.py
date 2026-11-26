"""Reviewer role contracts and evidence views (RV-01).

Each role has its own evidence view, output schema, permitted capabilities and
routing role. Different role prompts on the same model with the same evidence
are recorded as not independent; independence is never inferred from the role
name alone.
"""

from __future__ import annotations

from typing import Any, Literal

from agents.decision_record import Dependency, reviewer_entry
from pydantic import BaseModel, ConfigDict, Field

ReviewRoleId = Literal[
    "prior_art_investigator",
    "candidate_generator",
    "methodological_critic",
    "correctness_analyst",
    "performance_analyst",
    "evidence_auditor",
]

ROLE_IDS: tuple[ReviewRoleId, ...] = (
    "prior_art_investigator",
    "candidate_generator",
    "methodological_critic",
    "correctness_analyst",
    "performance_analyst",
    "evidence_auditor",
)

_VIEW_KEYS: dict[ReviewRoleId, frozenset[str]] = {
    "prior_art_investigator": frozenset({"question", "evidence", "citations"}),
    "candidate_generator": frozenset({"question", "evidence", "gaps"}),
    "methodological_critic": frozenset({"question", "candidates", "baselines", "assumptions"}),
    "correctness_analyst": frozenset({"question", "candidates", "checks", "counterexamples"}),
    "performance_analyst": frozenset({"question", "candidates", "metrics", "baselines"}),
    "evidence_auditor": frozenset({"question", "evidence", "citations", "claims"}),
}

_ROUTING: dict[ReviewRoleId, str] = {
    "prior_art_investigator": "default",
    "candidate_generator": "default",
    "methodological_critic": "default",
    "correctness_analyst": "default",
    "performance_analyst": "default",
    "evidence_auditor": "default",
}

_LEDGER_ROLE = {
    "prior_art_investigator": "evidence",
    "candidate_generator": "feasibility",
    "methodological_critic": "adversarial",
    "correctness_analyst": "validation",
    "performance_analyst": "validation",
    "evidence_auditor": "evidence",
}


class RoleContract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role_id: ReviewRoleId
    title: str
    evidence_view: list[str] = Field(min_length=1)
    output_schema: dict[str, Any]
    permitted_capabilities: list[str] = Field(default_factory=list)
    routing_role: str
    limitations: list[str] = Field(min_length=1)


def role_contract(role_id: ReviewRoleId) -> RoleContract:
    view = sorted(_VIEW_KEYS[role_id])
    return RoleContract(
        role_id=role_id,
        title=role_id.replace("_", " "),
        evidence_view=view,
        output_schema={
            "type": "object",
            "required": ["findings", "objections", "limitations"],
            "properties": {
                "findings": {"type": "array"},
                "objections": {"type": "array"},
                "limitations": {"type": "array"},
            },
        },
        permitted_capabilities=[],
        routing_role=_ROUTING[role_id],
        limitations=[
            "This role sees only its declared evidence view.",
            "A shared model and shared evidence view with the generator are not independent review.",
        ],
    )


def apply_evidence_view(role_id: ReviewRoleId, bundle: dict[str, Any]) -> dict[str, Any]:
    """Project ``bundle`` to the keys this role is allowed to see."""
    allowed = _VIEW_KEYS[role_id]
    return {key: bundle[key] for key in sorted(bundle) if key in allowed}


def role_ledger_entry(
    *,
    role_id: ReviewRoleId,
    generator: list[Dependency] | list[dict[str, Any]],
    model_identity: str,
    provider: str | None,
    findings: list[str],
    outcome: str,
    artifacts_reviewed: list[str] | None = None,
) -> Any:
    """Ledger entry for one role. Same-model same-view work is not independent."""
    contract = role_contract(role_id)
    view_id = f"role:{role_id}:{','.join(contract.evidence_view)}"
    model_label = f"{provider}/{model_identity}" if provider else model_identity
    dependencies = [
        Dependency(kind="model", identity=model_label),
        Dependency(kind="evidence_view", identity=view_id),
    ]
    return reviewer_entry(
        generator=generator,
        reviewer_id=f"role:{role_id}",
        role=_LEDGER_ROLE[role_id],
        method="model",
        implementation=f"review.role:{role_id}",
        artifacts_reviewed=list(artifacts_reviewed or []),
        findings=list(findings),
        outcome=outcome,
        dependencies=dependencies,
    )
