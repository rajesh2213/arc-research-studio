"""Capability maturity constants and checklist helpers ( → 79)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from contracts.enums import MATURITY_LEVELS, MaturityLevel
from contracts.versions import MATURITY_CHECKLIST_SCHEMA_VERSION


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class MaturityEntry(_Model):
    capability_id: str
    title: str
    level: MaturityLevel
    plan_phase: str
    notes: str = ""
    evidence_refs: list[str] = Field(default_factory=list)

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class MaturityChecklist(_Model):
    schema_version: int = MATURITY_CHECKLIST_SCHEMA_VERSION
    kind: str = "universal_engine_maturity_checklist"
    prompt: int = 81
    entries: list[MaturityEntry] = Field(min_length=1)

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def default_maturity_checklist() -> MaturityChecklist:
    """Checklist after  release gate — deferred_owner rows stay deferred."""
    entries = [
        MaturityEntry(
            capability_id="foundation_contracts",
            title="Universal engine foundation contracts",
            level="implemented",
            plan_phase="A",
            notes="Enums, evidence models, pack extension, runner contracts, cost modes, flags.",
            evidence_refs=["src/contracts/", "src/contracts/"],
        ),
        MaturityEntry(
            capability_id="entry_modes",
            title="Idea / gap entry modes",
            level="implemented",
            plan_phase="A",
            notes="ResearchProblem entry_mode + idea/gap/hybrid; chat interpret; shared graph.",
            evidence_refs=["agents.research_intake", "agents.research_intake", "agents.chat_research"],
        ),
        MaturityEntry(
            capability_id="evidence_store",
            title="EvidenceStore and claim graph",
            level="implemented",
            plan_phase="A",
            notes="Hit→document→parsed→span→claim/inference; literature tools emit spans; report refuses inference-as-published.",
            evidence_refs=["src/evidence/", "src/evidence/"],
        ),
        MaturityEntry(
            capability_id="live_scholarly",
            title="Live scholarly connectors",
            level="implemented",
            plan_phase="B",
            notes=(
                "arXiv + OpenAlex + Crossref fabric behind grants; recorded fixtures; "
                "federated dedupe; live probe ARC_SCHOLARLY_LIVE=1 / ARC_ARXIV_LIVE=1. "
                "D57-03 approved;  live scholarly smoke recorded "
                "(docs/audits/prior gated work_live_scholarly.json)."
            ),
            evidence_refs=[
                "connectors",
                "connectors",
                "docs/audits/prior gated work_live_scholarly.json",
                "contracts.owner_decisions",
                "src/connectors/",
            ],
        ),
        MaturityEntry(
            capability_id="chat_workspace",
            title="Chat-first research workspace",
            level="implemented",
            plan_phase="D",
            notes="Conversation API + chat UI; NL start → formalise → run; SSE activity; interventions.",
            evidence_refs=[
                "conversations",
                "lineage",
                "observability",
            ],
        ),
        MaturityEntry(
            capability_id="l1_experiment_execution",
            title="L1 authorized experiment execution",
            level="implemented",
            plan_phase="E",
            notes=(
                "D57-02 + D81-02: L1 and L2 local scientific authorized. "
                "L3+/secure/generated-code remain denied (D81-03)."
            ),
            evidence_refs=[
                "execution.l1_runner.AuthorizedL1ExperimentRunner",
                "execution.l2_runner.AuthorizedL2ExperimentRunner",
                "execution.l1_runner",
                "execution.l2_runner",
                "contracts.owner_decisions",
            ],
        ),
        MaturityEntry(
            capability_id="domain_packs",
            title="Domain pack SDK and priority packs",
            level="implemented",
            plan_phase="F",
            notes=(
                "Pack SDK + CS/physics/molecular/AI-ML/math/invention. Flag domain_packs_enabled "
                "remains false for product advertising until operator opts in."
            ),
            evidence_refs=[
                "packs",
                "packs",
                "packs",
                "packs",
                "packs",
                "packs",
                "packs.invention",
            ],
        ),
        MaturityEntry(
            capability_id="interactive_lab_3d",
            title="Interactive / 3D laboratory visualizations",
            level="implemented",
            plan_phase="G",
            notes=(
                "Unified lab shell + physics live/replay + molecular 3D from compute artifacts. "
                "Flag interactive_lab_enabled remains false for product advertising until operator opts in. "
                "RDKit optional (D57-05)."
            ),
            evidence_refs=[
                "lab",
                "packs",
                "packs",
                "lab.demo",
            ],
        ),
        MaturityEntry(
            capability_id="token_efficiency_cost_modes",
            title="Cost modes and token efficiency",
            level="implemented",
            plan_phase="C",
            notes="Cost modes + assembler + Scenarios 1–7 offline metrics. Live $ meters await D57-01.",
            evidence_refs=[
                "efficiency",
                "efficiency",
                "docs/audits/efficiency_metrics.json",
            ],
        ),
        MaturityEntry(
            capability_id="scientific_honesty",
            title="Verification honesty enforcement",
            level="implemented",
            plan_phase="H",
            notes="Independence labels enforced; same-model critique cannot advertise as independent verification.",
            evidence_refs=["verification"],
        ),
        MaturityEntry(
            capability_id="independent_verification_claims",
            title="Independent verification advertising",
            level="implemented",
            plan_phase="H",
            notes=(
                "D57-04 approved : flag on; advertising still requires second_provider "
                "or human_attestation. Same-model critique stays non-independent."
            ),
            evidence_refs=[
                "contracts.owner_decisions",
                "docs/audits/universal_engine_owner_decisions.json",
            ],
        ),
        MaturityEntry(
            capability_id="release_gate",
            title="Universal engine release gate",
            level="implemented",
            plan_phase="Release",
            notes=" re-records universal engine gate as GO (plan-faithful) with D81 scope exclusions.",
            evidence_refs=[
                "contracts.maturity",
                "contracts.maturity",
                "docs/UNIVERSAL_ENGINE_RELEASE_NOTES.md",
                "contracts.maturity",
            ],
        ),
    ]
    for entry in entries:
        if entry.level not in MATURITY_LEVELS:
            raise RuntimeError(f"invalid maturity level in default checklist: {entry.level}")
    return MaturityChecklist(prompt=81, entries=entries)
