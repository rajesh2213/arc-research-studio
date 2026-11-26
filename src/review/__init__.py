"""Independent review contracts, checkable critiques and disagreement records (RV-01..RV-03).

``human_verification`` adds declared-name human action records for ED workflows.
It is not an identity provider and does not complete RV-04/RV-05 independence claims.
"""

from review.contracts import ROLE_IDS, RoleContract, apply_evidence_view, role_contract, role_ledger_entry
from review.critiques import CritiqueResult, check_critique, proposed_counterexample
from review.disagreement import DisagreementRecord, record_disagreement, unresolved_disagreements
from review.human_verification import (
    DeclaredHumanReviewer,
    HumanVerificationAction,
    independence_class_for_human_action,
    record_human_action,
)

__all__ = [
    "ROLE_IDS",
    "RoleContract",
    "apply_evidence_view",
    "role_contract",
    "role_ledger_entry",
    "CritiqueResult",
    "check_critique",
    "proposed_counterexample",
    "DisagreementRecord",
    "record_disagreement",
    "unresolved_disagreements",
    "DeclaredHumanReviewer",
    "HumanVerificationAction",
    "independence_class_for_human_action",
    "record_human_action",
]
