"""Universal research engine foundation contracts.

Importable schemas and fail-closed stubs. Importing this package does not enable
live network, paid providers, experiment execution, or secure execution.
"""

from __future__ import annotations

from contracts.cost_modes import COST_MODE_PROFILES, DEFAULT_COST_MODE, CostModeProfile, get_cost_mode_profile
from contracts.domain_pack import DomainPackManifest, validate_domain_pack_manifest
from contracts.enums import (
    ACCESS_STATUSES,
    CLAIM_SUPPORT_STATUSES,
    COST_MODES,
    ENTRY_MODES,
    EVIDENCE_CLASSES,
    EXECUTION_LEVELS,
    MATURITY_LEVELS,
    VISUALIZATION_MODES,
)
from contracts.evidence import (
    Claim,
    ContradictionSet,
    EvidenceSpan,
    Inference,
    ParsedDocument,
    SourceDocument,
    SourceHit,
    claim_is_traceable,
)
from contracts.experiment_runner import (
    DEFAULT_EXPERIMENT_RUNNER,
    BlockedExperimentRunner,
    ExperimentExecutionRequest,
    ExperimentExecutionResult,
)
from contracts.feature_flags import (
    DEFAULT_UNIVERSAL_ENGINE_FLAGS,
    PROPOSED_WORKSPACE_SECTION,
    SIDECAR_FILENAME,
    UniversalEngineFlags,
    assert_release1_safe_defaults,
    load_flags_from_mapping,
    load_flags_sidecar,
    release1_safe_violations,
    validate_universal_engine_flags,
)
from contracts.maturity import MaturityChecklist, default_maturity_checklist
from contracts.owner_decisions import (
    PROPOSED_OWNER_DECISIONS,
    acceptance_map_for_gate,
    all_decisions_approved,
    all_decisions_proposed_not_approved,
    owner_decision_register,
)
from contracts.versions import CONTRACTS_SCHEMA_VERSION

__all__ = [
    "ACCESS_STATUSES",
    "CLAIM_SUPPORT_STATUSES",
    "CONTRACTS_SCHEMA_VERSION",
    "COST_MODES",
    "COST_MODE_PROFILES",
    "DEFAULT_COST_MODE",
    "DEFAULT_EXPERIMENT_RUNNER",
    "DEFAULT_UNIVERSAL_ENGINE_FLAGS",
    "ENTRY_MODES",
    "EVIDENCE_CLASSES",
    "EXECUTION_LEVELS",
    "MATURITY_LEVELS",
    "PROPOSED_OWNER_DECISIONS",
    "PROPOSED_WORKSPACE_SECTION",
    "SIDECAR_FILENAME",
    "VISUALIZATION_MODES",
    "BlockedExperimentRunner",
    "Claim",
    "ContradictionSet",
    "CostModeProfile",
    "DomainPackManifest",
    "EvidenceSpan",
    "ExperimentExecutionRequest",
    "ExperimentExecutionResult",
    "Inference",
    "MaturityChecklist",
    "ParsedDocument",
    "SourceDocument",
    "SourceHit",
    "UniversalEngineFlags",
    "acceptance_map_for_gate",
    "all_decisions_approved",
    "all_decisions_proposed_not_approved",
    "assert_release1_safe_defaults",
    "claim_is_traceable",
    "default_maturity_checklist",
    "get_cost_mode_profile",
    "load_flags_from_mapping",
    "load_flags_sidecar",
    "owner_decision_register",
    "release1_safe_violations",
    "validate_domain_pack_manifest",
    "validate_universal_engine_flags",
]
