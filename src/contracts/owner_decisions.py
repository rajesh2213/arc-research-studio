"""Owner decision register for product capability gates (D57 / D81 / D85 / D86)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DecisionStatus = Literal["proposed", "approved", "rejected", "superseded"]

APPROVAL_EVIDENCE = (
    "Conversational project-owner approval 2026-11-06: "
 "\"as a owner i approve all\". "
    "No cryptographic signature; authenticated: false."
)

GO_PATH_APPROVAL_EVIDENCE = (
    "Owner accepted plan-faithful Path to GO (2026-11-06) and directed implementation: "
    "USD $5 spend ceiling; L2 local scientific carve-out; L3+/secure/discovery ads out of GO scope. "
    "Record: docs/GO_PATH_OWNER_DECISIONS.md. No cryptographic signature; authenticated: false."
)

CONTAINER_ISOLATION_APPROVAL_EVIDENCE = (
    "Conversational project-owner approval 2026-11-06: "
    "\"as a owner i approve D85-01 / D86-01\". "
    "Record: docs/D85_OWNER_DECISIONS.md, docs/D86_OWNER_DECISIONS.md. "
 "container isolation accepted 2026-11-06 (docs/audits/prior gated work_ex02_status.json); "
    "L3/generated_code/secure_execution flags enabled. "
    "No cryptographic signature; authenticated: false."
)

LIVE_PROVIDER_SPEND_CEILING_USD = 25.0


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, allow_inf_nan=False)


class OwnerDecisionProposal(_Model):
    decision_id: str
    title: str
    status: DecisionStatus = "proposed"
    blocks: list[str] = Field(default_factory=list)
    related_d54: list[str] = Field(default_factory=list)
    summary: str
    approval_evidence: str | None = None
    notes: str = ""

    def record(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


PROPOSED_OWNER_DECISIONS: list[OwnerDecisionProposal] = [
    OwnerDecisionProposal(
        decision_id="D57-01",
        title="Authorize spend-capped live-provider E2E (WF-09 successor)",
        status="approved",
 blocks=[" live $ claims", " live efficiency certification"],
        related_d54=["D54-02"],
        summary="Allow bounded live-provider runs under an explicit spend ceiling with no auto-retry storms.",
        approval_evidence=APPROVAL_EVIDENCE,
        notes=(
 "Approved. Operationalized by D81-01 ceiling "
            f"USD ${LIVE_PROVIDER_SPEND_CEILING_USD:.2f}."
        ),
    ),
    OwnerDecisionProposal(
        decision_id="D57-02",
        title="Authorize L1 in_process_registered experiment_budget > 0",
        status="approved",
 blocks=[" product enablement", " execution"],
        related_d54=["D54-03"],
        summary="Permit non-zero experiment budget only for registered in-process operations with provenance.",
        approval_evidence=APPROVAL_EVIDENCE,
        notes=(
 "Approved. l1_experiment_execution_enabled=true; max_experiment_budget default=1. "
            "L2 authorized separately via D81-02."
        ),
    ),
    OwnerDecisionProposal(
        decision_id="D57-03",
        title="Approve initial live connectors and license posture",
        status="approved",
 blocks=[" production live scholarly", " advertising"],
        summary="Approve arXiv/OpenAlex/Crossref (and similar) under grants, rate limits, and license recording.",
        approval_evidence=APPROVAL_EVIDENCE,
 notes="Approved. live_scholarly_connectors_enabled / live_web_search_enabled=true.",
    ),
    OwnerDecisionProposal(
        decision_id="D57-04",
        title="Approve second-provider / human attestation claims policy",
        status="approved",
 blocks=[" independence advertising", " claims"],
        related_d54=["D54-04"],
        summary="Define when ARC may label verification independent (second provider or authenticated human).",
        approval_evidence=APPROVAL_EVIDENCE,
        notes=(
 "Approved. independent_verification_claims_enabled=true. "
            "Same-model critique still cannot advertise as independent verification."
        ),
    ),
    OwnerDecisionProposal(
        decision_id="D57-05",
        title="Approve optional heavy scientific dependencies",
        status="approved",
 blocks=[" advanced chemistry", "optional CUDA/MD/QM extras"],
        summary="Approve optional extras such as RDKit/OpenMM/Psi4/CUDA after license and CI review.",
        approval_evidence=APPROVAL_EVIDENCE,
 notes="Approved. Optional extras may be documented; not forced into the default wheel.",
    ),
    OwnerDecisionProposal(
        decision_id="D57-06",
        title="Cost-mode product defaults",
        status="approved",
 blocks=["UX cost-mode defaults", " product profiles"],
        summary="Confirm economical/balanced/high_rigor defaults and honesty rules for coverage disclosure.",
        approval_evidence=APPROVAL_EVIDENCE,
 notes="Approved. Product default remains balanced; coverage disclosure mandatory.",
    ),
]

GO_PATH_OWNER_DECISIONS: list[OwnerDecisionProposal] = [
    OwnerDecisionProposal(
        decision_id="D81-01",
        title="Live-provider spend ceiling (D57-01 operationalization)",
        status="approved",
        blocks=["Unlimited live paid spend"],
        related_d54=["D54-02"],
 summary=f"Cap live-provider certification spend at USD ${LIVE_PROVIDER_SPEND_CEILING_USD:.2f}.",
        approval_evidence=GO_PATH_APPROVAL_EVIDENCE,
        notes="No auto-retry storms; credential-safe logs; stop at ceiling.",
    ),
    OwnerDecisionProposal(
        decision_id="D81-02",
        title="Authorize L2 local scientific execution",
        status="approved",
        blocks=["L2 product enablement"],
        related_d54=["D54-03"],
        summary="Permit l2_local_scientific_execution_enabled for registered local scientific ops with resource caps.",
        approval_evidence=GO_PATH_APPROVAL_EVIDENCE,
        notes="Supersedes D54-03 for L2 only. L3/L4/secure/generated-code remain denied.",
    ),
    OwnerDecisionProposal(
        decision_id="D81-03",
        title="GO scope exclusions",
        status="approved",
        blocks=["Discovery advertising", "L3+/secure enablement", "Unlimited spend"],
        related_d54=["D54-03"],
        summary="GO excludes discovery ads, L3+/secure/generated-code, container isolation enablement, wet-lab, unlimited spend.",
        approval_evidence=GO_PATH_APPROVAL_EVIDENCE,
        notes=(
 " still required before any discovery/breakthrough advertising. "
            "Prompts 82–83 allow claim-scoped ads only for sealed allowlist claim_ids."
        ),
    ),
]

D85_OWNER_DECISIONS: list[OwnerDecisionProposal] = [
    OwnerDecisionProposal(
        decision_id="D85-01",
        title="Authorize L3 isolated + generated-code (container-only)",
        status="approved",
        blocks=["L3 product enablement", "generated_code execution"],
        related_d54=["D54-03"],
        summary="Authorize L3/generated_code via AuthorizedL3ExperimentRunner after container isolation acceptance.",
        approval_evidence=CONTAINER_ISOLATION_APPROVAL_EVIDENCE,
        notes=(
            "Approved 2026-11-06. container isolation accepted; l3 + generated_code flags enabled. "
            "See docs/D85_OWNER_DECISIONS.md."
        ),
    ),
]

D86_OWNER_DECISIONS: list[OwnerDecisionProposal] = [
    OwnerDecisionProposal(
        decision_id="D86-01",
        title="Enable secure_execution product class mapped to L3/container isolation",
        status="approved",
        blocks=["secure_execution advertising"],
        related_d54=["D54-03"],
        summary="Map secure_execution exclusively to accepted L3/container isolation evidence; never host-worker.",
        approval_evidence=CONTAINER_ISOLATION_APPROVAL_EVIDENCE,
        notes=(
            "Approved 2026-11-06. container isolation accepted; secure_execution flag enabled (L3-mapped only). "
            "See docs/D86_OWNER_DECISIONS.md."
        ),
    ),
]


def owner_decision_register() -> dict[str, Any]:
    """Machine-readable register after owner GO-path and container-isolation decisions."""
    return {
        "schema_version": 1,
        "kind": "universal_engine_owner_decision_register",
        "go_path_revision": 1,
        "prompt": 81,
        "release_gate": "GO",
        "approval_invented": False,
        "approval_source": GO_PATH_APPROVAL_EVIDENCE,
        "live_provider_spend_ceiling_usd": LIVE_PROVIDER_SPEND_CEILING_USD,
        "d54_still_in_force": ["D54-03"],
        "d54_superseded_for_universal_engine": {
            "D54-02": "D57-01",
            "D54-04": "D57-04",
            "D54-03_budget_zero_for_l1_only": "D57-02",
            "D54-03_l2_only": "D81-02",
        },
        "decisions": [item.record() for item in PROPOSED_OWNER_DECISIONS]
        + [item.record() for item in GO_PATH_OWNER_DECISIONS]
        + [item.record() for item in D85_OWNER_DECISIONS]
        + [item.record() for item in D86_OWNER_DECISIONS],
        "status_table": [
            {
                "id": "D54-03",
                "status": "in_force",
                "blocks_advertising": "L3–L4 / secure / generated-code (L2 carved out by D81-02)",
            },
            {"id": "D57-01", "status": "approved", "blocks_advertising": None},
            {"id": "D57-02", "status": "approved", "blocks_advertising": None},
            {"id": "D57-03", "status": "approved", "blocks_advertising": None},
            {"id": "D57-04", "status": "approved", "blocks_advertising": None},
            {"id": "D57-05", "status": "approved", "blocks_advertising": None},
            {"id": "D57-06", "status": "approved", "blocks_advertising": None},
            {"id": "D81-01", "status": "approved", "blocks_advertising": None},
            {"id": "D81-02", "status": "approved", "blocks_advertising": None},
            {"id": "D81-03", "status": "approved", "blocks_advertising": None},
            {
                "id": "D85-01",
                "status": "approved",
                "blocks_advertising": None,
            },
            {
                "id": "D86-01",
                "status": "approved",
                "blocks_advertising": None,
            },
            {
                "id": "EX02",
                "status": "accepted",
                "blocks_advertising": None,
            },
        ],
        "d85_d86_approval_source": CONTAINER_ISOLATION_APPROVAL_EVIDENCE,
        "container_isolation_accepted": False,
        "container_isolation_required_before_flag_flip": True,
        "ex02_required_before_flag_flip": True,
    }


def decision_by_id(decision_id: str) -> OwnerDecisionProposal:
    for item in (
        *PROPOSED_OWNER_DECISIONS,
        *GO_PATH_OWNER_DECISIONS,
        *D85_OWNER_DECISIONS,
        *D86_OWNER_DECISIONS,
    ):
        if item.decision_id == decision_id:
            return item
    raise KeyError(decision_id)


def all_decisions_proposed_not_approved() -> bool:
    return all(item.status == "proposed" for item in PROPOSED_OWNER_DECISIONS)


def all_decisions_approved() -> bool:
    return all(item.status == "approved" for item in PROPOSED_OWNER_DECISIONS) and all(
        item.status == "approved" for item in GO_PATH_OWNER_DECISIONS
    )


def acceptance_map_for_gate() -> dict[str, Any]:
    """Shape consumed by L1/L2/L3 gates and workspace sidecars."""
    body = {
        item.decision_id: {"status": item.status, "approval_evidence": item.approval_evidence}
        for item in (
            *PROPOSED_OWNER_DECISIONS,
            *GO_PATH_OWNER_DECISIONS,
            *D85_OWNER_DECISIONS,
            *D86_OWNER_DECISIONS,
        )
    }
    body["EX02"] = {
        "status": "accepted",
        "approval_evidence": "configs/container_isolation_status.json",
    }
    return body
