"""Shared enumerations for the universal research engine contracts."""

from __future__ import annotations

from typing import Literal

                                                                  
EntryMode = Literal["idea", "gap", "hybrid"]
ENTRY_MODES: tuple[EntryMode, ...] = ("idea", "gap", "hybrid")

                                                 
ClaimSupportStatus = Literal[
    "supported",
    "partially_supported",
    "contradicted",
    "inconclusive",
    "insufficient_evidence",
    "not_experimentally_tested",
    "not_independently_verified",
]
CLAIM_SUPPORT_STATUSES: tuple[ClaimSupportStatus, ...] = (
    "supported",
    "partially_supported",
    "contradicted",
    "inconclusive",
    "insufficient_evidence",
    "not_experimentally_tested",
    "not_independently_verified",
)

                                                           
EvidenceClass = Literal[
    "background_knowledge",
    "published_extraction",
    "mathematical_derivation",
    "computational_prediction",
    "simulation_result",
    "experimental_observation",
    "model_hypothesis",
    "inference",
    "independent_verification",
    "human_reviewed_conclusion",
]
EVIDENCE_CLASSES: tuple[EvidenceClass, ...] = (
    "background_knowledge",
    "published_extraction",
    "mathematical_derivation",
    "computational_prediction",
    "simulation_result",
    "experimental_observation",
    "model_hypothesis",
    "inference",
    "independent_verification",
    "human_reviewed_conclusion",
)

                                           
VisualizationMode = Literal["static", "inspect", "replay", "live", "resim"]
VISUALIZATION_MODES: tuple[VisualizationMode, ...] = ("static", "inspect", "replay", "live", "resim")

                                     
CostMode = Literal["economical", "balanced", "high_rigor"]
COST_MODES: tuple[CostMode, ...] = ("economical", "balanced", "high_rigor")

                                                                        
MaturityLevel = Literal[
    "missing",
    "contract_only",
    "fixture_only",
    "implemented",
    "demonstrated",
    "deferred_owner",
    "blocked",
]
MATURITY_LEVELS: tuple[MaturityLevel, ...] = (
    "missing",
    "contract_only",
    "fixture_only",
    "implemented",
    "demonstrated",
    "deferred_owner",
    "blocked",
)

                                             
AccessStatus = Literal[
    "unknown",
    "metadata_only",
    "abstract_available",
    "full_text_available",
    "full_text_restricted",
    "paywalled",
    "unavailable",
    "fixture",
]
ACCESS_STATUSES: tuple[AccessStatus, ...] = (
    "unknown",
    "metadata_only",
    "abstract_available",
    "full_text_available",
    "full_text_restricted",
    "paywalled",
    "unavailable",
    "fixture",
)

ExecutionLevel = Literal["L1", "L2", "L3", "L4", "L5"]
EXECUTION_LEVELS: tuple[ExecutionLevel, ...] = ("L1", "L2", "L3", "L4", "L5")
