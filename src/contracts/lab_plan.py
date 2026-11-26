"""LabPlan DSL: LLM proposes structured labs; compiler refuses unknown kinds.

A LabPlan is not executable code. Steps bind to registered ops / pack adapters
under an ExecutionGrant. Unknown ``kind`` values fail closed at validate time.

Invented fields (``source``, ``risk_tier``, refs, ``job_hint``) are
metadata only. They do not execute model-written code.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LAB_PLAN_SCHEMA_VERSION = 1

LabStepKind = Literal[
    "registered_op",
    "literature_query",
    "pack_invoke",
    "l3_program",
    "human_checkpoint",
    "analyze_results",
]

LAB_STEP_KINDS = frozenset(
    {
        "registered_op",
        "literature_query",
        "pack_invoke",
        "l3_program",
        "human_checkpoint",
        "analyze_results",
    }
)

LabStepSource = Literal["catalog", "llm_invented"]
LabRiskTier = Literal["catalog", "generated_sandbox"]

LAB_STEP_SOURCES = frozenset({"catalog", "llm_invented"})
LAB_RISK_TIERS = frozenset({"catalog", "generated_sandbox"})


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class LabBudgetCaps(_Model):
    """Soft ceilings the session decrements; hard stop uses ExecutionGrant budget."""

    max_steps: int = Field(default=16, ge=1, le=100)
    max_seconds_total: int = Field(default=300, ge=1, le=86_400)
    max_adaptive_revises: int = Field(default=2, ge=0, le=8)


class LabPlanStep(_Model):
    step_id: str = Field(min_length=1, max_length=64)
    kind: LabStepKind
    domain: str = Field(min_length=1, max_length=64)
    title: str = Field(default="", max_length=200)
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_outputs: list[str] = Field(default_factory=list)
    max_seconds: int = Field(default=30, ge=1, le=3600)
    rollback: str | None = Field(default=None, max_length=200)
    operation: str | None = Field(default=None, max_length=120)
    pack_id: str | None = Field(default=None, max_length=120)
    capability_id: str | None = Field(default=None, max_length=120)
    source: LabStepSource = "catalog"
    risk_tier: LabRiskTier = "catalog"
    code_ref: str | None = Field(default=None, max_length=200)
    protocol_ref: str | None = Field(default=None, max_length=200)
    job_hint: str | None = Field(default=None, max_length=200)

    @field_validator("step_id", "domain")
    @classmethod
    def _token(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("must be non-empty")
        return text

    @field_validator("source")
    @classmethod
    def _source(cls, value: str) -> str:
        if value not in LAB_STEP_SOURCES:
            raise ValueError(f"unknown step source: {value}")
        return value

    @field_validator("risk_tier")
    @classmethod
    def _risk_tier(cls, value: str) -> str:
        if value not in LAB_RISK_TIERS:
            raise ValueError(f"unknown risk_tier: {value}")
        return value

    @field_validator("code_ref", "protocol_ref")
    @classmethod
    def _artifact_ref(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("must be non-empty when set")
        if ".." in text or "\\" in text or text.startswith("/"):
            raise ValueError("ref must be a relative token")
        return text

    @field_validator("job_hint")
    @classmethod
    def _job_hint(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        if not text:
            raise ValueError("job_hint must be non-empty when set")
        return text

    @model_validator(mode="after")
    def _kind_requirements(self) -> LabPlanStep:
        if self.kind == "registered_op" and not (self.operation or self.inputs.get("operation")):
            raise ValueError("registered_op steps require operation")
        if self.kind == "pack_invoke" and not (self.pack_id or self.capability_id or self.inputs.get("pack_id")):
            raise ValueError("pack_invoke steps require pack_id or capability_id")
        if self.kind == "l3_program" and not (self.inputs.get("program_hash") or self.inputs.get("source_ref")):
                                                                             
            pass
        if self.source == "catalog" and self.risk_tier != "catalog":
            raise ValueError("catalog steps must use risk_tier catalog")
        if self.source == "llm_invented":
            if self.risk_tier != "generated_sandbox":
                raise ValueError("llm_invented steps must use risk_tier generated_sandbox")
            if not (self.code_ref or self.protocol_ref):
                raise ValueError("llm_invented steps require code_ref or protocol_ref")
        elif self.risk_tier == "generated_sandbox":
            raise ValueError("generated_sandbox risk_tier requires source llm_invented")
        return self


class LabPlan(_Model):
    schema_version: int = LAB_PLAN_SCHEMA_VERSION
    kind: Literal["lab_plan"] = "lab_plan"
    plan_id: str = Field(min_length=1, max_length=64)
    hypothesis: str = Field(min_length=1, max_length=4000)
    success_criteria: list[str] = Field(default_factory=list, max_length=32)
    variables: dict[str, Any] = Field(default_factory=dict)
    budget_caps: LabBudgetCaps = Field(default_factory=LabBudgetCaps)
    steps: list[LabPlanStep] = Field(min_length=1, max_length=100)
    domains: list[str] = Field(default_factory=list)
    honesty: list[str] = Field(default_factory=list)
    discovery_claim: bool = False

    @field_validator("plan_id")
    @classmethod
    def _plan_id(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("plan_id must be non-empty")
        return text

    @model_validator(mode="after")
    def _unique_steps(self) -> LabPlan:
        seen: set[str] = set()
        for step in self.steps:
            if step.step_id in seen:
                raise ValueError(f"duplicate step_id: {step.step_id}")
            seen.add(step.step_id)
            if step.kind not in LAB_STEP_KINDS:
                raise ValueError(f"unknown step kind: {step.kind}")
        if self.discovery_claim:
            raise ValueError("LabPlan must not claim discovery")
        return self

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class LabPlanError(ValueError):
    """LabPlan document is missing, malformed, or refused."""


def validate_lab_plan(data: Any) -> LabPlan:
    """Validate a LabPlan document. Raises LabPlanError on failure."""
    try:
        plan = LabPlan.model_validate(data)
    except Exception as exc:  # noqa: BLE001 — normalize pydantic + value errors
        raise LabPlanError(str(exc)) from exc
    return plan


def default_lab_plan(
    *,
    plan_id: str,
    hypothesis: str,
    domains: list[str],
) -> LabPlan:
    """Build a minimal multi-domain Profile A plan for Approve→session demos."""
    steps: list[dict[str, Any]] = []
    for domain in domains:
        if domain == "physics":
            steps.append(
                {
                    "step_id": "step-physics-accel",
                    "kind": "registered_op",
                    "domain": "physics",
                    "title": "Constant acceleration kinematics",
                    "operation": "simulate_constant_acceleration",
                    "inputs": {
                        "request_id": "sim-labplan01",
                        "x0": 0.0,
                        "v0": 0.0,
                        "acceleration": 2.0,
                        "duration": 1.0,
                        "sample_count": 2,
                        "assumptions": ["LabPlan registered kinematics fixture."],
                        "task_id": "step-physics-accel",
                    },
                    "expected_outputs": ["samples", "metrics"],
                    "max_seconds": 10,
                }
            )
        elif domain == "computer_science":
            steps.append(
                {
                    "step_id": "step-cs-sort",
                    "kind": "registered_op",
                    "domain": "computer_science",
                    "title": "Sorting comparison counts",
                    "operation": "count_sorting_comparisons",
                    "inputs": {
                        "request_id": "sim-labplan01",
                        "input_size": 8,
                        "reversed_prefix": 4,
                    },
                    "expected_outputs": ["counts"],
                    "max_seconds": 10,
                }
            )
        elif domain == "molecular":
            steps.append(
                {
                    "step_id": "step-mol-water",
                    "kind": "registered_op",
                    "domain": "molecular",
                    "title": "Water synthetic fixture",
                    "operation": "water_fixture",
                    "inputs": {"fixture": "water"},
                    "expected_outputs": ["structure"],
                    "max_seconds": 10,
                }
            )
        elif domain == "mathematics":
            steps.append(
                {
                    "step_id": "step-math-verify",
                    "kind": "registered_op",
                    "domain": "mathematics",
                    "title": "Verify mathematics",
                    "operation": "verify_mathematics",
                    "inputs": {
                        "request_id": "calc-labplan01",
                        "expression": "2 + 2",
                        "operations": ["simplify"],
                        "variables": [],
                        "assumptions": ["LabPlan mathematics fixture."],
                    },
                    "expected_outputs": ["status"],
                    "max_seconds": 10,
                }
            )
        else:
            steps.append(
                {
                    "step_id": f"step-{domain}-checkpoint",
                    "kind": "human_checkpoint",
                    "domain": domain,
                    "title": f"Human gate for {domain}",
                    "inputs": {"reason": "domain_requires_human_or_adapter"},
                    "expected_outputs": ["decision"],
                    "max_seconds": 60,
                }
            )
    if not steps:
        steps.append(
            {
                "step_id": "step-human-gate",
                "kind": "human_checkpoint",
                "domain": "general",
                "title": "Human checkpoint",
                "inputs": {},
                "expected_outputs": ["decision"],
            }
        )
    return validate_lab_plan(
        {
            "schema_version": LAB_PLAN_SCHEMA_VERSION,
            "plan_id": plan_id,
            "hypothesis": hypothesis,
            "success_criteria": ["All granted registered steps complete with honesty labels."],
            "variables": {},
            "budget_caps": {"max_steps": max(len(steps), 1), "max_seconds_total": 120, "max_adaptive_revises": 1},
            "steps": steps,
            "domains": list(domains),
            "honesty": [
                "LabPlan binds only registered ops and pack adapters.",
                "Synthetic fixtures and simulations are not empirical discovery.",
            ],
            "discovery_claim": False,
        }
    )
