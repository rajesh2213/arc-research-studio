"""Claim-policy checks for the release capability evidence map."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAP_PATH = ROOT / "configs" / "release_capability_evidence.json"

EVIDENCE_CLASSES = {
    "scripted",
    "synthetic",
    "development",
    "human-labelled held-out",
    "empirical",
}


def _map() -> dict:
    return json.loads(MAP_PATH.read_text(encoding="utf-8"))


def test_evidence_map_exists() -> None:
    assert MAP_PATH.is_file()
    data = _map()
    assert data["kind"] == "arc_release_capability_evidence_map"
    assert "held_out_evaluation_success" in data["forbidden_claims_while_gates_open"]


def test_every_capability_has_evidence_or_explicit_gap() -> None:
    data = _map()
    assert set(data["evidence_classes"]) == EVIDENCE_CLASSES
    for row in data["capabilities"]:
        assert row["capability_id"]
        assert row["advertised_claim"]
        assert row["evidence_class"] in EVIDENCE_CLASSES
        assert row["evidence_reference"].strip()
        assert row["claim_permitted"].strip()
        assert row["status"] in {
            "supported_with_limits",
            "partial",
            "blocked_or_unavailable",
        }


def test_evidence_references_resolve_or_name_validation_entries() -> None:
    data = _map()
    missing: list[str] = []
    for row in data["capabilities"]:
        for part in row["evidence_reference"].split(";"):
            token = part.strip()
            if not token:
                continue
            if token.startswith("docs/") or token.startswith("experiments/") or token.startswith("tests/") or token.startswith("src/") or token.startswith("datasets/"):
                path_token = token.split()[0].rstrip(",")
                if path_token.endswith(".md"):
                    continue
                path = ROOT / path_token
                if not path.exists():
                    missing.append(f"{row['capability_id']}: {path_token}")
    assert missing == [], missing


def test_scripted_capabilities_are_not_labelled_empirical() -> None:
    for row in _map()["capabilities"]:
        if row["evidence_class"] == "scripted":
            assert "empirical" not in row["claim_permitted"].lower()
            assert "independently verified discovery" not in row["claim_permitted"].lower()


def test_human_verification_cannot_claim_authenticated() -> None:
    row = next(item for item in _map()["capabilities"] if item["capability_id"] == "human_verification_declared")
    assert "authenticated" not in row["claim_permitted"].lower() or "not" in row["claim_permitted"].lower()
    assert row["status"] == "partial"
    from review.human_verification import record_human_action, independence_class_for_human_action

    action = record_human_action(
        action="annotate",
        declared_name="Example",
        role="annotator",
        subject_kind="ground_truth",
        subject_id="x",
        subject_fingerprint="d" * 64,
        reason="note",
        synthetic=True,
    )
    assert action.reviewer.authenticated is False
    assert independence_class_for_human_action(action) == "not_independent"


def test_held_out_success_forbidden_while_ed_incomplete() -> None:
    data = _map()
    assert "held_out_evaluation_success" in data["forbidden_claims_while_gates_open"]
    from evaluation.discovery_protocol import load_protocol

    proto = load_protocol("experiments/evaluation/protocols/d3_e5_heldout_v1.json")
    assert proto.status == "draft"
    assert proto.held_out is None


def test_live_model_and_secure_execution_forbidden_flags() -> None:
    data = _map()
    forbidden = set(data["forbidden_claims_while_gates_open"])
    assert "wf09_live_model_complete" in forbidden
    assert "secure_execution_verified_on_this_checkout" in forbidden
    live = next(item for item in data["capabilities"] if item["capability_id"] == "live_model_end_to_end")
    assert live["status"] == "blocked_or_unavailable"
    container = next(item for item in data["capabilities"] if item["capability_id"] == "container_isolation")
    assert container["status"] == "blocked_or_unavailable"


def test_historical_protocol_fingerprint_untouched() -> None:
    path = ROOT / "experiments" / "evaluation" / "protocols" / "d3_e5_heldout_v1.json"
    raw = path.read_text(encoding="utf-8")
    assert '"protocol_version": "1.1.0"' in raw
    assert '"supersedes": "1.0.0"' in raw
    assert '"status": "draft"' in raw
    assert "b3e9f57a5279fc12d5a0d6e7d915670593872dd2ec00444a561e70f5640082e5" in raw


def test_forbidden_claims_cover_open_gates() -> None:
    data = _map()
    forbidden = set(data["forbidden_claims_while_gates_open"])
    assert "wf09_live_model_complete" in forbidden
    assert "held_out_evaluation_success" in forbidden
    assert "secure_execution_verified_on_this_checkout" in forbidden
