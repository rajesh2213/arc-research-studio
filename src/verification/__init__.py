"""Scientific honesty and independence enforcement ( / independent verification)."""

from verification.chat_summary import chat_honesty_summary, first_class_outcome_paths
from verification.discovery_ads import (
    enforce_no_discovery_claim,
    may_advertise_discovery,
    may_advertise_independence,
)
from verification.honesty import (
    HonestyViolation,
    assert_no_mislabelled_independence,
    enforce_conclusion_status,
    enforce_evidence_class,
    enforce_independence_honesty,
    enforce_report_honesty,
)
from verification.independence_gate import (
    assert_independence_labels,
    gate_independence,
    labels_match_mechanism,
    mechanism_for_classification,
)
from verification.report_enforce import stamp_report_honesty

__all__ = [
    "HonestyViolation",
    "assert_independence_labels",
    "assert_no_mislabelled_independence",
    "chat_honesty_summary",
    "enforce_conclusion_status",
    "enforce_evidence_class",
    "enforce_independence_honesty",
    "enforce_no_discovery_claim",
    "enforce_report_honesty",
    "first_class_outcome_paths",
    "gate_independence",
    "labels_match_mechanism",
    "may_advertise_discovery",
    "may_advertise_independence",
    "mechanism_for_classification",
    "stamp_report_honesty",
]
